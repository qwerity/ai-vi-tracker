"""Describe a whole event in one model call and expand it into per-second records."""

import base64
import re
from datetime import datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from vi_tracker.describe import ChatDescriber, DescribeError
from vi_tracker.events import Event
from vi_tracker.frames import SecondUnit
from vi_tracker.models import SecondDescription, SecondRecord

EVENT_PROMPT = (
    "You describe CCTV footage for a searchable timeline. You receive one frame per second of "
    "a short event, in time order; each frame is labelled with its second of the video. Write "
    "one entry for every labelled second. Report only what is visible. Describe people by "
    "clothing and appearance; never guess identity. Describe the environment once: where we "
    "are, the background and the fixed objects. Compare the first and the last frame "
    "carefully: list in left_behind every object that is in the scene at the end but was not "
    "there at the start (bags, waste, furniture, anything put down or uncovered), and in "
    "removed everything that was there at the start and is gone at the end. In each entry's "
    "environment_change say what in the setting changed in that second (an object left or "
    "uncovered, the camera moving, lighting) or leave it empty. Read each frame's burned-in "
    "timestamp verbatim, and the camera label. Reply with a single JSON object matching the "
    "schema."
)
CUT_NOTE = "Cut to a different recording or camera view."
_STAMP = re.compile(r"(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2})")


class EventSecond(BaseModel):
    """What happens in one second of an event."""

    model_config = ConfigDict(extra="forbid")

    second: int
    caption: str = Field(description="One or two factual sentences on what happens this second.")
    actors: list[str] = Field(description="People, animals and vehicles, by appearance only.")
    actions: list[str] = Field(description="Short verb phrases for what the actors do.")
    objects: list[str] = Field(description="Other relevant objects in view.")
    change: str = Field(description="What changed since the previous second; empty if nothing.")
    environment_change: str = Field(description="How the setting changed this second; or empty.")
    overlay_timestamp: str | None = Field(description="Burned-in date/time of this frame.")


class EventDescription(BaseModel):
    """A model's account of one event."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(description="Two or three sentences on what happened in the event.")
    environment: str = Field(description="Where we are: setting, background, fixed objects.")
    lighting: Literal["day", "night_ir", "low_light", "unknown"]
    camera_name: str | None = Field(description="Burned-in camera label, verbatim.")
    left_behind: list[str] = Field(description="Objects present at the end but not at the start.")
    removed: list[str] = Field(description="Objects present at the start but gone at the end.")
    seconds: list[EventSecond]


def build_event_messages(event: Event) -> list[dict[str, Any]]:
    """Build the chat messages for one event: a label and an image per second."""
    content: list[dict[str, Any]] = []
    for unit, frame in zip(event.units, event.frames, strict=True):
        encoded = base64.b64encode(frame.path.read_bytes()).decode("ascii")
        content.append({"type": "text", "text": f"Second {unit.second}:"})
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}
        )
    return [{"role": "system", "content": EVENT_PROMPT}, {"role": "user", "content": content}]


def parse_event(text: str) -> EventDescription:
    """Parse a model reply into an EventDescription.

    Raises:
        DescribeError: If no valid object matching the schema is found.
    """
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise DescribeError(f"no JSON object in model reply: {text[:200]!r}")
    try:
        return EventDescription.model_validate_json(text[start : end + 1])
    except ValidationError as exc:
        raise DescribeError(f"model reply does not match schema: {exc}") from exc


def describe_event(describer: ChatDescriber, event: Event) -> EventDescription:
    """Ask the model to describe one event.

    Raises:
        DescribeError: If the call fails or the reply is unusable.
    """
    first, last = event.units[0].second, event.units[-1].second
    return describer.complete(
        build_event_messages(event),
        "event_description",
        EventDescription.model_json_schema(),
        parse_event,
        f"event {event.index} (seconds {first}-{last})",
    )


def shift_timestamp(stamp: str | None, seconds: int) -> str | None:
    """Move a burned-in `DD/MM/YYYY HH:MM:SS` timestamp by whole seconds.

    Used to give idle seconds a clock value from the nearest described second.
    Returns None when the text holds no timestamp in that format.

    Example:
        >>> shift_timestamp("28/05/2026 16:03:59 THU", 2)
        '28/05/2026 16:04:01 THU'
    """
    match = _STAMP.search(stamp or "")
    if not match:
        return None
    try:
        moment = datetime.strptime(match[1], "%d/%m/%Y %H:%M:%S") + timedelta(seconds=seconds)
    except ValueError:
        return None
    return moment.strftime("%d/%m/%Y %H:%M:%S %a").upper()


def _entry_for(description: EventDescription, second: int) -> EventSecond | None:
    entries = sorted(description.seconds, key=lambda entry: abs(entry.second - second))
    return entries[0] if entries else None


def _active_record(unit: SecondUnit, description: EventDescription) -> SecondDescription:
    entry = _entry_for(description, unit.second)
    if entry is None:
        return _idle_record(unit, description, unit.second, at_end=False)
    stamp = entry.overlay_timestamp
    if entry.second != unit.second:
        stamp = shift_timestamp(stamp, unit.second - entry.second)
    return SecondDescription(
        caption=entry.caption,
        actors=entry.actors,
        actions=entry.actions,
        objects=entry.objects,
        change=entry.change,
        environment=description.environment,
        environment_change=entry.environment_change,
        lighting=description.lighting,
        overlay_timestamp=stamp,
        camera_name=description.camera_name,
    )


def _idle_record(
    unit: SecondUnit, description: EventDescription, anchor_second: int, at_end: bool
) -> SecondDescription:
    left = description.left_behind if at_end else []
    anchor = _entry_for(description, anchor_second)
    stamp = None
    if anchor is not None:
        stamp = shift_timestamp(anchor.overlay_timestamp, unit.second - anchor.second)
    caption = "No activity."
    if left:
        caption += " Left in the scene: " + "; ".join(left) + "."
    return SecondDescription(
        caption=caption,
        actors=[],
        actions=[],
        objects=list(left),
        change="",
        environment=description.environment,
        environment_change="",
        lighting=description.lighting,
        overlay_timestamp=stamp,
        camera_name=description.camera_name,
    )


def expand_records(
    units: list[SecondUnit], described: list[tuple[Event, EventDescription]], model: str
) -> list[SecondRecord]:
    """Produce one record per unit from event descriptions.

    Units inside an event take that event's entry for their second. Idle
    units borrow the setting from the nearest event of the same shot; idle
    units after an event also carry what that event left behind, and their
    timestamp is extrapolated from the event's clock. The first unit of every
    shot after the first is marked as following a cut, which the cut detector
    knows and a model describing a single event cannot.

    Args:
        units: Every second-unit of the video, in time order.
        described: Events with their descriptions; every shot must have one.
        model: Name recorded on each record.

    Raises:
        ValueError: If a shot has units but no described event.
    """
    in_event = {id(unit): pair for pair in described for unit in pair[0].units}
    by_shot: dict[int, list[tuple[Event, EventDescription]]] = {}
    for pair in described:
        by_shot.setdefault(pair[0].shot, []).append(pair)
    records = []
    previous_shot: int | None = None
    for unit in units:
        starts_new_shot = previous_shot is not None and unit.shot.index != previous_shot
        previous_shot = unit.shot.index
        if id(unit) in in_event:
            description = _active_record(unit, in_event[id(unit)][1])
        else:
            candidates = by_shot.get(unit.shot.index)
            if not candidates:
                raise ValueError(f"shot {unit.shot.index} has no described event")
            earlier = [p for p in candidates if p[0].units[-1].second <= unit.second]
            event, source = earlier[-1] if earlier else candidates[0]
            anchor = event.units[-1].second if earlier else event.units[0].second
            description = _idle_record(unit, source, anchor, at_end=bool(earlier))
        if starts_new_shot:
            note = f"{CUT_NOTE} {description.environment_change}".strip()
            description = description.model_copy(update={"environment_change": note})
        records.append(
            SecondRecord(
                second=unit.second,
                shot=unit.shot.index,
                t_start=max(float(unit.second), unit.shot.start),
                t_end=min(float(unit.second + 1), unit.shot.end),
                frames=[str(frame.path) for frame in unit.frames],
                model=model,
                description=description,
            )
        )
    return records
