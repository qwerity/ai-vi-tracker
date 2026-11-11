import pytest

from vi_tracker.shots import build_shots


def test_build_shots_covers_whole_video():
    shots = build_shots(10.0, [7.0, 4.0])
    assert [(s.index, s.start, s.end) for s in shots] == [
        (0, 0.0, 4.0),
        (1, 4.0, 7.0),
        (2, 7.0, 10.0),
    ]


def test_build_shots_without_cuts_is_single_shot():
    assert [(s.start, s.end) for s in build_shots(5.0, [])] == [(0.0, 5.0)]


def test_build_shots_drops_sliver_shots():
    shots = build_shots(10.0, [0.2, 4.0, 4.1, 9.9])
    assert [(s.start, s.end) for s in shots] == [(0.0, 4.0), (4.0, 10.0)]


def test_build_shots_rejects_non_positive_duration():
    with pytest.raises(ValueError):
        build_shots(0.0, [])
