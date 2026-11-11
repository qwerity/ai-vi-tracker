import shutil
from pathlib import Path

import pytest

from vi_tracker.cli import main
from vi_tracker.pipeline import prepare_units
from vi_tracker.video import VideoError, probe

FIXTURE = Path(__file__).parent / "fixtures" / "1_360p_sd.mp4"

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or not FIXTURE.is_file(),
    reason="needs ffmpeg and the 360p fixture",
)


def test_probe_reads_fixture_metadata():
    info = probe(FIXTURE)
    assert (info.width, info.height) == (640, 360)
    assert info.duration == pytest.approx(49.4, abs=0.5)


def test_probe_missing_file_raises(tmp_path):
    with pytest.raises(VideoError):
        probe(tmp_path / "missing.mp4")


def test_prepare_units_covers_every_second_in_several_shots(tmp_path):
    units = prepare_units(FIXTURE, tmp_path / "frames", per_second=2)
    assert {u.second for u in units} == set(range(50))
    assert len({u.shot.index for u in units}) >= 5
    assert all(frame.path.is_file() for u in units for frame in u.frames)


def test_cli_describe_without_key_fails_cleanly(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    code = main(["describe", str(FIXTURE), "--out", str(tmp_path), "--model", "x/y"])
    assert code == 1
    assert "OPENROUTER_API_KEY" in capsys.readouterr().err


def test_sampled_frames_have_exact_times_and_stay_inside_their_shot(tmp_path):
    units = prepare_units(FIXTURE, tmp_path / "frames", per_second=3)
    times = [frame.time for u in units for frame in u.frames]
    assert times[:4] == pytest.approx([0.0, 1 / 3, 2 / 3, 1.0])
    assert all(u.shot.contains(frame.time) for u in units for frame in u.frames)
