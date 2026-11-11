"""Score exported timelines against a fixture's ground truth and facts.

Usage: uv run python scripts/score_runs.py FIXTURE_NUMBER TIMELINE.jsonl...
"""

import json
import sys
from pathlib import Path

from vi_tracker.evaluate import Fact, load_timeline, score

FIXTURES = Path("tests/fixtures")


def gate_note(truth: list, active_truth: set, described: set) -> str:
    """Report missed active seconds, when the ground truth marks idle seconds at all."""
    if len(active_truth) == len({r.second for r in truth}):
        return "ground truth has no idle seconds"
    return f"{len(active_truth - described)} of {len(active_truth)} active seconds missed"


def main() -> None:
    number, paths = sys.argv[1], sys.argv[2:]
    truth = load_timeline(FIXTURES / f"{number}_ground_truth.jsonl")
    facts = [Fact(**item) for item in json.loads((FIXTURES / f"{number}_facts.json").read_text())]
    active_truth = {r.second for r in truth if r.description.caption != "No activity."}
    for path in paths:
        predicted = load_timeline(Path(path))
        result = score(truth, predicted, facts)
        described = {
            r.second for r in predicted if not r.description.caption.startswith("No activity.")
        }
        missed = {name: round(value, 2) for name, value in result.fact_recall.items() if value < 1}
        fields = {name: round(value, 2) for name, value in result.field_accuracy.items()}
        print(
            f"{path}: facts {result.overall_fact_recall:.1%} | fields {fields} | described "
            f"{len(described)} of {len({r.second for r in predicted})} seconds, "
            f"{gate_note(truth, active_truth, described)} | not fully found: {missed}"
        )


if __name__ == "__main__":
    main()
