import json
from pathlib import Path

import httpx
import pytest

from vi_tracker import describe as describe_module
from vi_tracker.describe import (
    ChatDescriber,
    DescribeError,
    FatalDescribeError,
    build_messages,
    parse_description,
)
from vi_tracker.frames import Frame, SecondUnit
from vi_tracker.pipeline import describe_units
from vi_tracker.shots import Shot

VALID = {
    "caption": "A person in a red top walks past a bin.",
    "actors": ["person in red top"],
    "actions": ["walking"],
    "objects": ["wheelie bin"],
    "change": "",
    "environment": "Paved yard with a brown fence and a grey utility cabinet.",
    "environment_change": "",
    "lighting": "day",
    "overlay_timestamp": "28/05/2026 16:03:14 THU",
    "camera_name": "20 Marion place cam",
}


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(describe_module.time, "sleep", lambda _: None)


def _unit(tmp_path: Path, second: int = 0, shot: int = 0) -> SecondUnit:
    frame = tmp_path / f"f_{second}.jpg"
    frame.write_bytes(b"\xff\xd8jpeg")
    return SecondUnit(second, Shot(shot, 0.0, 10.0), (Frame(float(second), frame),))


def _describer(handler) -> ChatDescriber:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return ChatDescriber("test/model", "key", client=client)


def _reply(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_build_messages_attaches_frames_and_previous(tmp_path):
    previous = parse_description(json.dumps(VALID))
    messages = build_messages(_unit(tmp_path), previous)
    content = messages[1]["content"]
    assert "red top" in content[0]["text"]
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_parse_description_accepts_fenced_json():
    parsed = parse_description(f"```json\n{json.dumps(VALID)}\n```")
    assert parsed.camera_name == "20 Marion place cam"


@pytest.mark.parametrize("text", ["no json here", "{}", '{"caption": 1}'])
def test_parse_description_rejects_bad_replies(text):
    with pytest.raises(DescribeError):
        parse_description(text)


def test_describe_retries_transient_failures(tmp_path):
    replies = iter([httpx.Response(429), _reply("garbage"), _reply(json.dumps(VALID))])
    describer = _describer(lambda request: next(replies))
    assert describer.describe(_unit(tmp_path), None).lighting == "day"
    assert describer.usage["calls"] == 2


def test_describe_does_not_retry_fatal_errors(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(401, text="bad key")

    with pytest.raises(FatalDescribeError):
        _describer(handler).describe(_unit(tmp_path), None)
    assert len(calls) == 1


def test_reasoning_can_be_switched_off(tmp_path):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return _reply(json.dumps(VALID))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ChatDescriber("m", "k", client=client, reasoning=False).describe(_unit(tmp_path), None)
    ChatDescriber("m", "k", client=client).describe(_unit(tmp_path), None)
    assert bodies[0]["reasoning"] == {"enabled": False}
    assert "reasoning" not in bodies[1]


def test_describe_gives_up_after_max_attempts(tmp_path):
    with pytest.raises(DescribeError):
        _describer(lambda request: httpx.Response(503)).describe(_unit(tmp_path), None)


def test_previous_second_is_flagged_as_after_cut_at_shot_boundary(tmp_path):
    seen = []

    class Recorder:
        model = "recorder"

        def describe(self, unit, previous, after_cut=False):
            seen.append((previous is not None, after_cut))
            return parse_description(json.dumps(VALID))

    units = [_unit(tmp_path, 0, 0), _unit(tmp_path, 1, 0), _unit(tmp_path, 2, 1)]
    records = list(describe_units(units, Recorder()))
    assert [r.shot for r in records] == [0, 0, 1]
    assert seen == [(False, False), (True, False), (True, True)]


def test_build_messages_tells_the_model_about_a_cut(tmp_path):
    previous = parse_description(json.dumps(VALID))
    text = build_messages(_unit(tmp_path), previous, after_cut=True)[1]["content"][0]["text"]
    assert "cut separates" in text and "Paved yard" in text
    assert "start of the video" in build_messages(_unit(tmp_path), None)[1]["content"][0]["text"]
