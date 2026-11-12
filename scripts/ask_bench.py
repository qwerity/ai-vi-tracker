"""Ask the same questions about processed videos with several models and compare the answers.

Usage: uv run python scripts/ask_bench.py VIDEO1_ID VIDEO2_ID MODEL...
VIDEO1_ID is a processed run of fixture 1 (fly-tipping), VIDEO2_ID of fixture 2 (street camera).
Each answer is printed with its time and cost; a summary per model follows. Answers are judged by
reading them: `expect` lists what a correct answer says.
"""

import re
import subprocess
import sys

BINARY = "target/release/vi-tracker"
QUESTIONS = [
    (0, "Who left a mattress and when?", "person in black top, about 41-47 s"),
    (0, "Did any vehicle leave rubbish, and what did it do afterwards?", "truck tips waste, drives away, 0-8 s"),
    (0, "What happened at night, and what was left behind?", "pale-coat person leaves a white bag ~33-35 s; mattress"),
    (1, "When does the refuse lorry empty a bin?", "one time range with the lorry"),
    (1, "How many times does someone walk a dog, and at what times?", "several dog walkers with times"),
    (1, "Does anyone ride a horse in the video?", "no"),
]
USAGE = re.compile(r"time: ([\d.]+)s, input tokens: (\d+), output tokens: (\d+), cost: \$([\d.]+)")


def ask(model: str, video: str, question: str) -> tuple[str, float, float]:
    """Returns the answer text, seconds and dollars; the text starts with FAILED on an error."""
    try:
        done = subprocess.run(
            [BINARY, "ask", "--ask-model", model, video, question], capture_output=True, text=True, timeout=240
        )
    except subprocess.TimeoutExpired:
        return "FAILED: no answer within 240 s", 240.0, 0.0
    if done.returncode != 0:
        return "FAILED: " + done.stderr.strip().replace("\n", " ")[-300:], 0.0, 0.0
    found = USAGE.search(done.stdout)
    seconds, dollars = (float(found[1]), float(found[4])) if found else (0.0, 0.0)
    answer = done.stdout.split("\nmodel: ")[0].strip()
    return answer, seconds, dollars


def main() -> None:
    videos, models = sys.argv[1:3], sys.argv[3:]
    summary = []
    for model in models:
        print(f"\n===== {model}")
        total_seconds = total_dollars = 0.0
        failed = 0
        for which, question, expect in QUESTIONS:
            answer, seconds, dollars = ask(model, videos[which], question)
            failed += answer.startswith("FAILED")
            total_seconds += seconds
            total_dollars += dollars
            print(f"\nQ: {question}   [expect: {expect}]   {seconds:.1f}s ${dollars:.6f}")
            print("\n".join("   " + line for line in answer.splitlines()[:9])[:900])
        summary.append((model, failed, total_seconds / len(QUESTIONS), total_dollars / len(QUESTIONS)))
    print("\nmodel | failed | seconds per question | dollars per question")
    for model, failed, seconds, dollars in summary:
        print(f"{model} | {failed} | {seconds:.1f} | {dollars:.6f}")


if __name__ == "__main__":
    main()
