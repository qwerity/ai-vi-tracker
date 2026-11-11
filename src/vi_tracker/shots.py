"""Shot segmentation: split a video at hard cuts."""

import re
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from vi_tracker.video import run_tool

_PTS_TIME = re.compile(r"pts_time:([0-9.]+)")
MIN_SHOT_SECONDS = 0.5


@dataclass(frozen=True)
class Shot:
    """A continuous camera segment, covering [start, end) seconds."""

    index: int
    start: float
    end: float

    def contains(self, time: float) -> bool:
        """Return True if `time` (seconds) falls inside this shot."""
        return self.start <= time < self.end


def detect_cuts(path: Path, threshold: float = 0.3) -> list[float]:
    """Find timestamps of hard cuts using ffmpeg's scene-change score.

    Args:
        path: Video file to analyse.
        threshold: Scene score in (0, 1); lower values report more cuts.

    Returns:
        Sorted cut times in seconds; each is the first frame of a new shot.

    Raises:
        ValueError: If threshold is outside (0, 1).
        VideoError: If ffmpeg fails.
    """
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    result = run_tool(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-i",
            str(path),
            "-filter:v",
            f"select='gt(scene,{threshold})',showinfo",
            "-an",
            "-f",
            "null",
            "-",
        ]
    )
    return sorted(float(m) for m in _PTS_TIME.findall(result.stderr))


def build_shots(duration: float, cuts: list[float]) -> list[Shot]:
    """Turn cut timestamps into consecutive shots covering the whole video.

    Cuts closer than MIN_SHOT_SECONDS to the previous boundary or to the end
    are dropped, so flashes and fades do not create sliver shots.

    Args:
        duration: Video length in seconds.
        cuts: Cut times in seconds, in any order.

    Returns:
        Shots indexed from 0, contiguous from 0.0 to `duration`.

    Example:
        >>> [(s.start, s.end) for s in build_shots(10.0, [4.0])]
        [(0.0, 4.0), (4.0, 10.0)]
    """
    if duration <= 0:
        raise ValueError("duration must be positive")
    boundaries = [0.0]
    for cut in sorted(cuts):
        if cut - boundaries[-1] >= MIN_SHOT_SECONDS and duration - cut >= MIN_SHOT_SECONDS:
            boundaries.append(cut)
    boundaries.append(duration)
    return [Shot(i, start, end) for i, (start, end) in enumerate(pairwise(boundaries))]
