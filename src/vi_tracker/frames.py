"""Frame sampling and grouping into per-second units."""

from dataclasses import dataclass
from pathlib import Path

from vi_tracker.shots import Shot
from vi_tracker.video import VideoError, probe, run_tool


@dataclass(frozen=True)
class Frame:
    """A sampled frame and its position in the video, in seconds."""

    time: float
    path: Path


@dataclass(frozen=True)
class SecondUnit:
    """The frames of one second of video that belong to a single shot."""

    second: int
    shot: Shot
    frames: tuple[Frame, ...]


def extract_frames(
    path: Path, out_dir: Path, per_second: int = 3, max_width: int = 768
) -> list[Frame]:
    """Sample frames at a fixed rate and save them as JPEG files.

    Frames are picked by source frame index, so each reported time is the
    exact position of that frame. Resampling by time instead can return a
    frame from the far side of a cut.

    Args:
        path: Video file to sample; assumed to have a constant frame rate.
        out_dir: Directory for the JPEGs; created if missing.
        per_second: Target frames for each second of video (>= 1). The actual
            rate is the source rate divided by a whole number.
        max_width: Frames wider than this are downscaled, keeping aspect ratio.

    Returns:
        Frames in time order with exact timestamps.

    Raises:
        ValueError: If per_second or max_width is not positive.
        VideoError: If ffmpeg fails or produces no frames.
    """
    if per_second < 1 or max_width < 1:
        raise ValueError("per_second and max_width must be positive")
    fps = probe(path).fps
    step = max(1, round(fps / per_second))
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("f_*.jpg"):
        stale.unlink()
    run_tool(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(path),
            "-vf", f"select='not(mod(n\\,{step}))',scale='min({max_width},iw)':-2",
            "-fps_mode", "vfr", "-q:v", "3", str(out_dir / "f_%06d.jpg"),
        ]
    )  # fmt: skip
    files = sorted(out_dir.glob("f_*.jpg"))
    if not files:
        raise VideoError(f"no frames extracted from {path}")
    return [Frame(time=i * step / fps, path=file) for i, file in enumerate(files)]


def group_by_second(frames: list[Frame], shots: list[Shot]) -> list[SecondUnit]:
    """Group frames into (second, shot) units.

    A second that straddles a cut yields two units, one per shot, so a
    description never mixes two cameras.

    Args:
        frames: Sampled frames in time order.
        shots: Contiguous shots covering the video.

    Returns:
        Units ordered by time. Frames outside every shot are skipped.
    """
    grouped: dict[tuple[int, int], list[Frame]] = {}
    shot_by_index = {shot.index: shot for shot in shots}
    for frame in frames:
        shot = next((s for s in shots if s.contains(frame.time)), None)
        if shot is not None:
            grouped.setdefault((int(frame.time), shot.index), []).append(frame)
    return [
        SecondUnit(second, shot_by_index[shot_index], tuple(items))
        for (second, shot_index), items in sorted(grouped.items())
    ]
