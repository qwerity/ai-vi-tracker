from pathlib import Path

from vi_tracker.frames import Frame, group_by_second
from vi_tracker.shots import build_shots


def _frames(count: int, per_second: int) -> list[Frame]:
    return [Frame(i / per_second, Path(f"f_{i}.jpg")) for i in range(count)]


def test_group_by_second_groups_frames_of_each_second():
    units = group_by_second(_frames(4, 2), build_shots(2.0, []))
    assert [(u.second, len(u.frames)) for u in units] == [(0, 2), (1, 2)]


def test_second_straddling_a_cut_is_split_per_shot():
    units = group_by_second(_frames(8, 4), build_shots(2.0, [1.5]))
    assert [(u.second, u.shot.index, len(u.frames)) for u in units] == [
        (0, 0, 4),
        (1, 0, 2),
        (1, 1, 2),
    ]


def test_frames_past_the_end_are_skipped():
    units = group_by_second(_frames(3, 1), build_shots(2.0, []))
    assert [u.second for u in units] == [0, 1]
