"""End-to-end run: video file to a per-second JSONL timeline."""

from collections.abc import Iterator
from pathlib import Path

from vi_tracker.describe import ChatDescriber, Describer
from vi_tracker.describe_events import EventDescription, describe_event, expand_records
from vi_tracker.detect import FrameDetector
from vi_tracker.events import Event, build_events, gate_units
from vi_tracker.frames import SecondUnit, extract_frames, group_by_second
from vi_tracker.models import SecondDescription, SecondRecord, TagRecord
from vi_tracker.sage import Tagger
from vi_tracker.shots import build_shots, detect_cuts
from vi_tracker.video import probe


def prepare_units(
    video: Path,
    frames_dir: Path,
    per_second: int = 3,
    cut_threshold: float = 0.3,
    max_width: int = 768,
) -> list[SecondUnit]:
    """Probe a video, split it into shots and sample frames for every second.

    Args:
        video: Video file to process.
        frames_dir: Where sampled JPEG frames are written.
        per_second: Frames sampled for each second.
        cut_threshold: Scene-change sensitivity, see `detect_cuts`.
        max_width: Frames wider than this are downscaled before being sent to a model.

    Returns:
        Per-second units in time order, each tied to one shot.
    """
    info = probe(video)
    shots = build_shots(info.duration, detect_cuts(video, cut_threshold))
    frames = extract_frames(video, frames_dir, per_second, max_width)
    return group_by_second(frames, shots)


def describe_units(units: list[SecondUnit], describer: Describer) -> Iterator[SecondRecord]:
    """Describe units in order, passing each the previous second as context.

    Across a shot boundary the previous second is still passed, flagged as
    separated by a cut, so the model can report how the environment changed.

    Args:
        units: Output of `prepare_units`.
        describer: Model client used for each second.

    Yields:
        One SecondRecord per unit.
    """
    previous: SecondDescription | None = None
    previous_shot: int | None = None
    for unit in units:
        after_cut = previous is not None and unit.shot.index != previous_shot
        description = describer.describe(unit, previous, after_cut)
        yield SecondRecord(
            second=unit.second,
            shot=unit.shot.index,
            t_start=max(float(unit.second), unit.shot.start),
            t_end=min(float(unit.second + 1), unit.shot.end),
            frames=[str(frame.path) for frame in unit.frames],
            model=describer.model,
            description=description,
        )
        previous, previous_shot = description, unit.shot.index


def describe_by_event(
    units: list[SecondUnit], detector: FrameDetector, describer: ChatDescriber
) -> tuple[list[SecondRecord], list[tuple[Event, EventDescription]]]:
    """Gate units with a local detector and describe only the events found.

    Args:
        units: Output of `prepare_units`.
        detector: Local detector that decides which seconds show activity.
        describer: Model client; called once per event.

    Returns:
        One record per unit (idle units are filled in without a model call),
        and the events with their descriptions.
    """
    events = build_events(gate_units(units, detector))
    described = [(event, describe_event(describer, event)) for event in events]
    return expand_records(units, described, describer.model), described


def tag_units(units: list[SecondUnit], tagger: Tagger) -> Iterator[TagRecord]:
    """Tag every unit with a decision model.

    Args:
        units: Output of `prepare_units`.
        tagger: Sage or Clef client.

    Yields:
        One TagRecord per unit.
    """
    for unit in units:
        frame = unit.frames[len(unit.frames) // 2]
        result = tagger.tag(unit.frames)
        yield TagRecord(
            second=unit.second,
            shot=unit.shot.index,
            frame=str(frame.path),
            model=tagger.model,
            input_tokens=result.input_tokens,
            tags={verdict.id: verdict.applies for verdict in result.verdicts},
            probabilities={verdict.id: verdict.probability for verdict in result.verdicts},
        )


def write_timeline(records: Iterator[SecondRecord] | Iterator[TagRecord], out_path: Path) -> int:
    """Write records to a JSONL file, flushing after each so a crash keeps progress.

    Returns:
        Number of records written.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")
            handle.flush()
            count += 1
    return count
