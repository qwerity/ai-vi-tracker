import json
from pathlib import Path

import httpx
import pytest

from vi_tracker.describe import ChatDescriber
from vi_tracker.describe_events import (
    EventDescription,
    build_event_messages,
    expand_records,
    parse_event,
    shift_timestamp,
)
from vi_tracker.detect import Detection, overlap
from vi_tracker.events import build_events, gate_units, is_active
from vi_tracker.frames import Frame, SecondUnit
from vi_tracker.pipeline import describe_by_event
from vi_tracker.shots import Shot

PERSON = Detection("person", 0.8, (0.4, 0.4, 0.5, 0.6))
PARKED = Detection("truck", 0.9, (0.1, 0.1, 0.5, 0.5))
MOVED = Detection("truck", 0.9, (0.3, 0.3, 0.7, 0.7))
FAR_CAR = Detection("car", 0.9, (0.9, 0.0, 0.95, 0.05))


def _units(tmp_path: Path, seconds: range, shot: Shot) -> list[SecondUnit]:
    units = []
    for second in seconds:
        path = tmp_path / f"s{shot.index}_{second}.jpg"
        path.write_bytes(b"x")
        units.append(SecondUnit(second, shot, (Frame(float(second), path),)))
    return units


class ScriptedDetector:
    """Returns the detections scripted for each second."""

    def __init__(self, by_second: dict[int, list[Detection]]) -> None:
        self.by_second = by_second

    def detect(self, frame: Frame) -> list[Detection]:
        return self.by_second.get(int(frame.time), [])


def _entry(second: int, stamp: str | None = None) -> dict:
    return {
        "second": second,
        "caption": f"Person walks at {second}.",
        "actors": ["person in red"],
        "actions": ["walking"],
        "objects": [],
        "change": "",
        "environment_change": "",
        "overlay_timestamp": stamp,
    }


def _description(seconds: list[int], left: list[str] | None = None) -> EventDescription:
    return EventDescription(
        summary="A person walks through.",
        environment="A paved yard.",
        lighting="day",
        camera_name="cam 1",
        left_behind=left or [],
        removed=[],
        seconds=[_entry(s, f"01/01/2026 10:00:{s:02d} THU") for s in seconds],
    )


def test_overlap_of_identical_and_disjoint_boxes():
    assert overlap(PARKED, PARKED) == pytest.approx(1.0)
    assert overlap(PERSON, FAR_CAR) == 0.0


def test_is_active_for_person_and_moving_vehicle_only():
    assert is_active(None, [PERSON])
    assert not is_active(None, [PARKED])
    assert not is_active([PARKED], [PARKED])
    assert is_active([PARKED], [MOVED])
    assert not is_active([], [FAR_CAR])


def test_events_bridge_gaps_pad_and_stay_inside_a_shot(tmp_path):
    shot_a, shot_b = Shot(0, 0.0, 10.0), Shot(1, 10.0, 14.0)
    units = _units(tmp_path, range(10), shot_a) + _units(tmp_path, range(10, 14), shot_b)
    detector = ScriptedDetector({3: [PERSON], 5: [PERSON]})
    events = build_events(gate_units(units, detector))
    assert [[u.second for u in e.units] for e in events] == [[2, 3, 4, 5, 6, 7], [10]]
    assert [e.shot for e in events] == [0, 1]


def test_long_events_are_split(tmp_path):
    units = _units(tmp_path, range(7), Shot(0, 0.0, 7.0))
    detector = ScriptedDetector({s: [PERSON] for s in range(7)})
    events = build_events(gate_units(units, detector), max_units=3)
    assert [len(e.units) for e in events] == [3, 3, 1]


def test_gate_picks_the_frame_with_the_clearest_person(tmp_path):
    frames = tuple(Frame(1 + i / 3, tmp_path / f"f{i}.jpg") for i in range(3))

    class ByFrame:
        def detect(self, frame):
            confidence = {frames[0]: 0.2, frames[2]: 0.9}.get(frame)
            return [Detection("person", confidence, PERSON.box)] if confidence else []

    verdict = gate_units([SecondUnit(1, Shot(0, 0.0, 5.0), frames)], ByFrame())[0]
    assert verdict.active and verdict.frame == frames[2]


def test_shift_timestamp_rolls_over_and_rejects_other_formats():
    assert shift_timestamp("28/05/2026 16:03:59 THU", 2) == "28/05/2026 16:04:01 THU"
    assert shift_timestamp("31/12/2026 23:59:59 THU", 1) == "01/01/2027 00:00:00 FRI"
    assert shift_timestamp("2026-05-28 16:03", 1) is None
    assert shift_timestamp(None, 1) is None


def test_expand_fills_idle_seconds_with_setting_clock_and_left_objects(tmp_path):
    units = _units(tmp_path, range(6), Shot(0, 0.0, 6.0))
    events = build_events(gate_units(units, ScriptedDetector({2: [PERSON]})), 0, 0, 0)
    described = [(events[0], _description([2], left=["black bag by the wall"]))]
    records = expand_records(units, described, "m")
    before, active, after = records[0].description, records[2].description, records[5].description
    assert active.caption == "Person walks at 2."
    assert before.caption == "No activity." and before.objects == []
    assert before.overlay_timestamp == "01/01/2026 10:00:00 THU"
    assert "black bag by the wall" in after.caption and after.objects == ["black bag by the wall"]
    assert after.overlay_timestamp == "01/01/2026 10:00:05 THU"
    assert after.environment == "A paved yard." and after.camera_name == "cam 1"


def test_expand_requires_an_event_for_every_shot(tmp_path):
    units = _units(tmp_path, range(2), Shot(0, 0.0, 2.0))
    with pytest.raises(ValueError):
        expand_records(units, [], "m")


def test_parse_event_and_messages_label_each_second(tmp_path):
    units = _units(tmp_path, range(4, 6), Shot(0, 0.0, 6.0))
    event = build_events(gate_units(units, ScriptedDetector({4: [PERSON], 5: [PERSON]})))[0]
    content = build_event_messages(event)[1]["content"]
    assert [part["text"] for part in content if part["type"] == "text"] == [
        "Second 4:",
        "Second 5:",
    ]
    parsed = parse_event("```json\n" + _description([4, 5]).model_dump_json() + "\n```")
    assert [entry.second for entry in parsed.seconds] == [4, 5]


def test_describe_by_event_calls_the_model_once_per_event(tmp_path):
    units = _units(tmp_path, range(8), Shot(0, 0.0, 8.0))
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        content = _description([2, 3, 4, 5]).model_dump_json()
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    describer = ChatDescriber("m", "k", client=httpx.Client(transport=httpx.MockTransport(handler)))
    records, described = describe_by_event(units, ScriptedDetector({3: [PERSON]}), describer)
    assert len(calls) == 1 and len(described) == 1
    assert len(records) == 8
    assert [r.description.caption for r in records[:2]] == ["No activity."] * 2
    assert records[3].description.actors == ["person in red"]


def test_first_unit_after_a_cut_is_marked_in_environment_change(tmp_path):
    first = _units(tmp_path, range(2), Shot(0, 0.0, 2.0))
    second = _units(tmp_path, range(2, 4), Shot(1, 2.0, 4.0))
    events = build_events(gate_units(first + second, ScriptedDetector({})))
    described = [(events[0], _description([0])), (events[1], _description([2]))]
    changes = [
        r.description.environment_change for r in expand_records(first + second, described, "m")
    ]
    assert changes[0] == "" and changes[3] == ""
    assert changes[2].startswith("Cut to a different recording")
