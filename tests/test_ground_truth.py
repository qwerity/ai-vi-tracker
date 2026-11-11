from pathlib import Path

import pytest

from vi_tracker.models import SecondRecord

GROUND_TRUTH = Path(__file__).parent / "fixtures" / "1_ground_truth.jsonl"

pytestmark = pytest.mark.skipif(not GROUND_TRUTH.is_file(), reason="needs the ground truth file")


def test_ground_truth_is_valid_and_covers_every_second():
    lines = GROUND_TRUTH.read_text(encoding="utf-8").splitlines()
    records = [SecondRecord.model_validate_json(line) for line in lines]
    assert {r.second for r in records} == set(range(50))
    assert all(r.t_start < r.t_end for r in records)
    assert [(r.t_start, r.shot) for r in records] == sorted((r.t_start, r.shot) for r in records)
