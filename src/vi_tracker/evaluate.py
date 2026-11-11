"""Score a model timeline against a ground-truth timeline.

Two measures are reported: exact-match accuracy on the structured fields
(timestamp, camera name, lighting) and recall of hand-written facts, each a
keyword pattern that must appear in a record's text inside a time window.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from vi_tracker.models import SecondRecord

EXACT_FIELDS = ("overlay_timestamp", "camera_name", "lighting")


class Fact(BaseModel):
    """Something that must be reported in the seconds [start, end].

    With mode "every", recall is the share of seconds in the window that
    mention it. With mode "any", one mention anywhere in the window is a
    full hit, for one-off events whose exact second is a judgement call.
    """

    name: str
    start: int
    end: int
    pattern: str
    mode: Literal["every", "any"] = "every"
    fields: list[str] = ["caption", "actors", "actions", "objects", "change"]


@dataclass(frozen=True)
class Score:
    """Evaluation result; rates are in [0, 1]."""

    matched: int
    missing: int
    field_accuracy: dict[str, float]
    fact_recall: dict[str, float]

    @property
    def overall_fact_recall(self) -> float:
        """Mean recall over all facts, or 0.0 when there are none."""
        values = list(self.fact_recall.values())
        return sum(values) / len(values) if values else 0.0


def load_timeline(path: Path) -> list[SecondRecord]:
    """Read a JSONL timeline written by the pipeline."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [SecondRecord.model_validate_json(line) for line in lines if line.strip()]


def _normalise(value: object) -> str:
    return " ".join(str(value).split()).casefold() if value is not None else ""


_STAMP = re.compile(r"(\d{2}/\d{2}/\d{4}) (\d{2}):(\d{2}):(\d{2})")


def timestamps_agree(truth: str | None, predicted: str | None, tolerance: int = 1) -> bool:
    """Compare burned-in timestamps, allowing a small difference in seconds.

    A second of video usually shows two consecutive clock values, so either
    is accepted. Both absent counts as agreement; text without a recognisable
    `DD/MM/YYYY HH:MM:SS` stamp falls back to a normalised string comparison.

    Example:
        >>> timestamps_agree("28/05/2026 16:03:16 THU", "28/05/2026 16:03:17 THU")
        True
    """
    if not truth or not predicted:
        return not truth and not predicted
    a, b = _STAMP.search(truth), _STAMP.search(predicted)
    if not a or not b:
        return _normalise(truth) == _normalise(predicted)
    seconds = [int(m[2]) * 3600 + int(m[3]) * 60 + int(m[4]) for m in (a, b)]
    return a[1] == b[1] and abs(seconds[0] - seconds[1]) <= tolerance


def _field_matches(name: str, truth: SecondRecord, predicted: SecondRecord) -> bool:
    expected = getattr(truth.description, name)
    actual = getattr(predicted.description, name)
    if name == "overlay_timestamp":
        return timestamps_agree(expected, actual)
    return _normalise(expected) == _normalise(actual)


def _text(record: SecondRecord, fields: list[str]) -> str:
    data = record.description.model_dump()
    parts = [" ".join(v) if isinstance(v, list) else str(v or "") for v in map(data.get, fields)]
    return " ".join(parts)


def _fact_recall(fact: Fact, records: list[SecondRecord]) -> float:
    pattern = re.compile(fact.pattern, re.IGNORECASE)
    by_second: dict[int, bool] = {}
    for record in records:
        if fact.start <= record.second <= fact.end:
            hit = bool(pattern.search(_text(record, fact.fields)))
            by_second[record.second] = by_second.get(record.second, False) or hit
    if fact.mode == "any":
        return float(any(by_second.values()))
    expected = fact.end - fact.start + 1
    return sum(by_second.values()) / expected


def _partner(truth: SecondRecord, predicted: list[SecondRecord]) -> SecondRecord | None:
    """Predicted record of the same second that overlaps `truth` most in time, if any."""
    best, best_overlap = None, 0.0
    for candidate in predicted:
        if candidate.second != truth.second:
            continue
        overlap = min(truth.t_end, candidate.t_end) - max(truth.t_start, candidate.t_start)
        if overlap > best_overlap:
            best, best_overlap = candidate, overlap
    return best


def score(truth: list[SecondRecord], predicted: list[SecondRecord], facts: list[Fact]) -> Score:
    """Compare a predicted timeline with the ground truth.

    Records are paired by second and time overlap, so runs that split shots
    differently can still be compared. Timestamps may differ by one second
    (see `timestamps_agree`). Field accuracy is computed over
    paired records only; ground-truth records without a partner are counted
    in `missing`, and seconds a fact covers but the prediction lacks count
    as misses for that fact.

    Args:
        truth: Ground-truth records.
        predicted: Records produced by a model for the same video.
        facts: Facts to look for in the predicted text.

    Returns:
        A Score with per-field accuracy and per-fact recall.
    """
    pairs = [(t, p) for t in truth if (p := _partner(t, predicted)) is not None]
    accuracy = {}
    for name in EXACT_FIELDS:
        hits = sum(_field_matches(name, t, p) for t, p in pairs)
        accuracy[name] = hits / len(pairs) if pairs else 0.0
    recall = {fact.name: _fact_recall(fact, predicted) for fact in facts}
    return Score(len(pairs), len(truth) - len(pairs), accuracy, recall)
