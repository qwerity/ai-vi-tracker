"""Score every finished describer run against the ground truth and print a comparison."""

import json
import sys
from pathlib import Path

from vi_tracker.evaluate import Fact, load_timeline, score

PRICES = {  # USD per 1M tokens (input, output), from OpenRouter's catalogue
    "meta_muse-ember": (0.10, 0.50),
    "anthropic_claude-haiku-5.5": (0.10, 0.50),
    "openai_gpt-6-luna": (0.10, 0.50),
    "google_gemini-2.5-flash-lite": (0.10, 0.40),
    "google_gemini-3.1-flash-lite": (0.25, 1.50),
    "qwen_qwen3.7-flash": (0.03, 0.13),
    "google_gemma-4-26b-a4b-it": (0.08, 0.10),
    "qwen_qwen3.6-35b-a3b": (0.10, 0.90),
    "x-ai_grok-4.3": (1.25, 2.50),
}
fixtures = Path("tests/fixtures")
truth = load_timeline(fixtures / "1_ground_truth.jsonl")
facts = [Fact(**item) for item in json.loads((fixtures / "1_facts.json").read_text())]
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out/runs")
detail = len(sys.argv) > 2
rows = []
for run in sorted(root.iterdir()):
    files = list(run.glob("*/timeline.*.jsonl"))
    if not files:
        continue
    predicted = load_timeline(files[0])
    result = score(truth, predicted, facts)
    usage_file = files[0].with_suffix(".usage.json")
    usage = json.loads(usage_file.read_text()) if usage_file.exists() else None
    rows.append((run.name, len(predicted), result, usage))
print(f"{'model':30} recs facts  time  cam  light | in_tok out_tok  s/call  $/run  $/day@100%")
for name, count, result, usage in sorted(rows, key=lambda r: -r[2].overall_fact_recall):
    acc = result.field_accuracy
    line = (
        f"{name:30} {count:4} {result.overall_fact_recall:5.2f} {acc['overlay_timestamp']:5.2f} "
        f"{acc['camera_name']:4.2f} {acc['lighting']:5.2f} | "
    )
    if usage and usage["calls"]:
        price_in, price_out = PRICES[name]
        cost = (usage["input_tokens"] * price_in + usage["output_tokens"] * price_out) / 1e6
        per_call = cost / usage["calls"]
        line += (
            f"{usage['input_tokens']:6} {usage['output_tokens']:7} "
            f"{usage['seconds'] / usage['calls']:6.1f} {cost:6.3f} {per_call * 86400:9.0f}"
        )
    else:
        line += "(still running)"
    print(line)
if detail:
    for name, _, result, _ in rows:
        low = {k: round(v, 2) for k, v in result.fact_recall.items() if v < 1}
        print(f"\n{name}: missed/partial facts: {low}")
