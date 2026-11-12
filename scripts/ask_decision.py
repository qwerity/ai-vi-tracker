"""Can a decision model (Clef, Sage2 in the Jev-compatible format) find the events that answer a question?

Decision models return yes/no probabilities, not text, so they cannot write an answer. This test
gives one the list of a video's events and asks, per event, "does this event help answer the
question?", plus "is the answer yes?". One call per question.

Usage: uv run --env-file .env python scripts/ask_decision.py VIDEO1_ID VIDEO2_ID [--server URL]
The videos must be processed and the web server running (events are read from its API).
"""

import argparse
import json
import os
import time
import urllib.request

import httpx

QUESTIONS = [
    (0, "Who left a mattress and when?", {7}, set(), None),
    (0, "Did any vehicle leave rubbish, and what did it do afterwards?", {0}, set(), True),
    (0, "What happened at night, and what was left behind?", {6}, set(), None),
    (1, "When does the refuse lorry empty a bin?", {24, 25}, set(), None),
    (1, "How many times does someone walk a dog, and at what times?", {6, 8, 9, 10, 13}, {7, 11}, None),
    (1, "Does anyone ride a horse in the video?", set(), set(), False),
]


def events_of(server: str, video: str) -> list[dict]:
    with urllib.request.urlopen(f"{server}/api/videos/{video}") as reply:
        return json.load(reply)["events"]


def build(events: list[dict], question: str) -> tuple[str, dict]:
    state = "Events seen by a street or yard camera:\n" + "\n".join(
        f"Event {e['index']} [{e['t_start']:.0f}-{e['t_end']:.0f} s]: {e['summary']}" for e in events
    )
    questions = {
        f"e{e['index']}": {
            "type": "noul",
            "instructions": f"Is event {e['index']} needed to answer this question: {question}",
        }
        for e in events
    }
    questions["yes"] = {"type": "noul", "instructions": f"According to the events, is the answer yes? {question}"}
    return state, questions


def find_answers(body: object, key: str) -> dict | None:
    """Finds the dict holding the per-question answers, wherever the provider nests it."""
    if isinstance(body, dict):
        if key in body and isinstance(body[key], dict):
            return body
        for value in body.values():
            found = find_answers(value, key)
            if found:
                return found
    return None


def find_number(body: object, name: str) -> float:
    if isinstance(body, dict):
        if isinstance(body.get(name), (int, float)):
            return float(body[name])
        return max((find_number(value, name) for value in body.values()), default=0.0)
    return 0.0


def providers() -> dict[str, tuple[str, dict, str]]:
    found = {}
    account, token = os.environ.get("CLOUDFLARE_ACCOUNT_ID"), os.environ.get("CLOUDFLARE_AUTH_TOKEN")
    if account and token:
        for model in ("clef-omni", "clef"):
            url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/@cf/cloudflare/{model}"
            found[model] = (url, {"Authorization": f"Bearer {token}"}, model)
    if os.environ.get("SAGE_API_KEY"):
        headers = {"Authorization": f"Bearer {os.environ['SAGE_API_KEY']}"}
        found["sage-2"] = ("https://sage.levanto.ai/v1/systemone", headers, "levanto-sage-2")
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs=2)
    parser.add_argument("--server", default="http://127.0.0.1:8765")
    args = parser.parse_args()
    events = [events_of(args.server, video) for video in args.videos]
    client = httpx.Client(timeout=120)
    for name, (url, headers, model) in providers().items():
        print(f"\n===== {name}")
        totals = {"hit": 0, "want": 0, "extra": 0, "seconds": 0.0, "tokens": 0.0, "failed": 0}
        for which, question, required, optional, yes in QUESTIONS:
            state, questions = build(events[which], question)
            started = time.monotonic()
            try:
                reply = client.post(url, headers=headers, json={"model": model, "state": state, "questions": questions})
            except httpx.HTTPError as error:
                print(f"Q: {question}\n   FAILED: {type(error).__name__}")
                totals["failed"] += 1
                continue
            seconds = time.monotonic() - started
            answers = find_answers(reply.json(), "yes") if reply.status_code < 400 else None
            if not answers:
                print(f"Q: {question}\n   FAILED: HTTP {reply.status_code} {reply.text[:240]}")
                totals["failed"] += 1
                continue
            chance = {key: find_number(value, "noul") for key, value in answers.items()}
            picked = {int(key[1:]) for key, value in chance.items() if key != "yes" and value > 0.5}
            extra = picked - required - optional
            tokens = find_number(reply.json(), "input_tokens")
            totals["hit"] += len(picked & required)
            totals["want"] += len(required)
            totals["extra"] += len(extra)
            totals["seconds"] += seconds
            totals["tokens"] += tokens
            verdict = "" if yes is None else f" | answer yes: {chance['yes']:.2f} (expected {'yes' if yes else 'no'})"
            print(
                f"Q: {question}\n   picked {sorted(picked)} | wanted {sorted(required)}"
                f" | missed {sorted(required - picked)} | wrong {sorted(extra)}{verdict} | {seconds:.1f}s, {tokens:.0f} tokens"
            )
        asked = len(QUESTIONS) - totals["failed"]
        if asked:
            print(
                f"SUMMARY {name}: needed events found {totals['hit']} of {totals['want']}, wrong events {totals['extra']},"
                f" failed {totals['failed']}, {totals['seconds'] / asked:.1f}s and {totals['tokens'] / asked:.0f} input tokens per question"
            )


if __name__ == "__main__":
    main()
