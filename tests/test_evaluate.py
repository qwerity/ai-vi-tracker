import json
from pathlib import Path

from vi_tracker.evaluate import Fact, load_timeline, score, timestamps_agree
from vi_tracker.models import SecondDescription, SecondRecord

FIXTURES = Path(__file__).parent / "fixtures"


def _record(second: int, shot: int = 0, caption: str = "empty yard", **overrides) -> SecondRecord:
    fields = {
        "caption": caption,
        "actors": [],
        "actions": [],
        "objects": [],
        "change": "",
        "environment": "a paved yard",
        "environment_change": "",
        "lighting": "day",
        "overlay_timestamp": "01/01/2026 10:00:00 THU",
        "camera_name": "cam",
    }
    fields.update(overrides)
    return SecondRecord(
        second=second,
        shot=shot,
        t_start=float(second),
        t_end=second + 1.0,
        frames=[],
        model="test",
        description=SecondDescription(**fields),
    )


def test_field_accuracy_ignores_case_and_spacing_and_counts_missing():
    truth = [_record(0), _record(1), _record(2)]
    predicted = [
        _record(0, overlay_timestamp="01/01/2026  10:00:00 thu"),
        _record(1, lighting="night_ir", camera_name=None),
    ]
    result = score(truth, predicted, [])
    assert (result.matched, result.missing) == (2, 1)
    assert result.field_accuracy == {"overlay_timestamp": 1.0, "camera_name": 0.5, "lighting": 0.5}


def test_fact_recall_counts_seconds_in_window_and_missing_seconds_as_misses():
    fact = Fact(name="truck", start=0, end=3, pattern="truck|lorry")
    predicted = [_record(0, caption="A Truck is parked"), _record(1), _record(2, objects=["lorry"])]
    result = score([_record(i) for i in range(4)], predicted, [fact])
    assert result.fact_recall == {"truck": 0.5}
    assert result.overall_fact_recall == 0.5
    once = fact.model_copy(update={"mode": "any"})
    assert score([], predicted, [once]).fact_recall == {"truck": 1.0}


def test_ground_truth_satisfies_its_own_facts():
    truth = load_timeline(FIXTURES / "1_ground_truth.jsonl")
    facts = [Fact(**item) for item in json.loads((FIXTURES / "1_facts.json").read_text())]
    result = score(truth, truth, facts)
    assert result.missing == 0
    assert all(value == 1.0 for value in result.field_accuracy.values())
    assert {name: value for name, value in result.fact_recall.items() if value < 1.0} == {}


def test_timestamps_agree_allows_one_second_but_not_other_dates_or_invented_values():
    truth = "28/05/2026 16:03:16 THU"
    assert timestamps_agree(truth, "28/05/2026 16:03:17 THU to 16:03:18 THU")
    assert not timestamps_agree(truth, "28/05/2026 16:03:18 THU")
    assert not timestamps_agree(truth, "27/05/2026 16:03:16 WED")
    assert not timestamps_agree(truth, None)
    assert timestamps_agree(None, None) and timestamps_agree(None, "")


def test_records_pair_by_time_overlap_when_shot_numbering_differs():
    truth = [_record(5, shot=3, lighting="day")]
    predicted = [_record(5, shot=1, lighting="day")]
    result = score(truth, predicted, [])
    assert (result.matched, result.missing) == (1, 0)
    assert result.field_accuracy["lighting"] == 1.0
