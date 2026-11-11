"""Video metadata probing via ffprobe."""

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


class VideoError(RuntimeError):
    """Raised when a video cannot be read or processed by ffmpeg/ffprobe."""


@dataclass(frozen=True)
class VideoInfo:
    """Basic properties of a video file's first video stream."""

    path: Path
    duration: float
    fps: float
    width: int
    height: int


def run_tool(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run an ffmpeg/ffprobe command and return the completed process.

    Args:
        args: Full command line, starting with the binary name.

    Returns:
        The completed process with captured text stdout/stderr.

    Raises:
        VideoError: If the binary is missing or exits with a non-zero status.
    """
    try:
        result = subprocess.run(args, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise VideoError(f"{args[0]} is not installed or not on PATH") from exc
    if result.returncode != 0:
        raise VideoError(f"{args[0]} failed: {result.stderr.strip()[-500:]}")
    return result


def probe(path: Path) -> VideoInfo:
    """Read duration, frame rate and resolution of a video.

    Args:
        path: Video file to inspect.

    Returns:
        A VideoInfo for the first video stream.

    Raises:
        VideoError: If the file is missing, unreadable or has no video stream.

    Example:
        >>> probe(Path("tests/fixtures/1_360p_sd.mp4")).height
        360
    """
    if not path.is_file():
        raise VideoError(f"video not found: {path}")
    result = run_tool(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate:format=duration",
            "-of",
            "json",
            str(path),
        ]
    )
    data = json.loads(result.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise VideoError(f"no video stream in {path}")
    stream = streams[0]
    try:
        return VideoInfo(
            path=path,
            duration=float(data["format"]["duration"]),
            fps=float(Fraction(stream["r_frame_rate"])),
            width=int(stream["width"]),
            height=int(stream["height"]),
        )
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        raise VideoError(f"incomplete metadata for {path}") from exc
