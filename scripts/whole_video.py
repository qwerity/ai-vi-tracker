"""Experiment: give a model the whole video file in one call and ask for a per-second timeline.

Usage: whole_video.py VIDEO UNITS_JSON OUT_ROOT [--no-reasoning] MODEL...
"""

import base64
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from vi_tracker.describe import OPENROUTER_URL
from vi_tracker.models import SecondDescription, SecondRecord

args = sys.argv[1:]
no_reasoning = "--no-reasoning" in args
args = [a for a in args if a != "--no-reasoning"]
video, units_path, out_root, models = Path(args[0]), Path(args[1]), Path(args[2]), args[3:]
units = json.loads(units_path.read_text())
last_second = max(u["second"] for u in units)

item_schema = SecondDescription.model_json_schema()
item_schema["properties"] = {"second": {"type": "integer"}, **item_schema["properties"]}
item_schema["required"] = ["second", *item_schema["required"]]
schema = {
    "type": "object",
    "additionalProperties": False,
    "required": ["seconds"],
    "properties": {"seconds": {"type": "array", "items": item_schema}},
}
PROMPT = (
    "You describe CCTV footage for a searchable timeline. Watch the attached video and report "
    f"what happens in EVERY second from 0 to {last_second}: one entry per second, in order, "
    "none skipped. Report only what is visible. Describe people by clothing and appearance; "
    "never guess identity. In each entry always describe the environment (where we are, the "
    "background and fixed objects). In environment_change say what in the setting differs from "
    "the previous second (something left behind, removed or moved, the camera panning, a cut "
    "to another recording, lighting) or leave it empty. Read the burned-in timestamp and camera "
    'label verbatim for that second. Reply with one JSON object: {"seconds": [...]}.'
)
media = "data:video/mp4;base64," + base64.b64encode(video.read_bytes()).decode("ascii")


def run(model: str) -> str:
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 40000,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "video_url", "video_url": {"url": media}},
                ],
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "timeline", "strict": True, "schema": schema},
        },
    }
    if no_reasoning:
        payload["reasoning"] = {"enabled": False}
    out_dir = out_root / model.replace("/", "_") / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        response = httpx.post(
            f"{OPENROUTER_URL}/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
            json=payload,
            timeout=600,
        )
        body = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return f"{model}: FAILED {type(exc).__name__}: {exc}"
    elapsed = time.monotonic() - started
    (out_dir / "raw.json").write_text(json.dumps(body)[:2_000_000])
    if response.status_code != 200 or "error" in body:
        return f"{model}: HTTP {response.status_code} {json.dumps(body.get('error', body))[:300]}"
    text = body["choices"][0]["message"].get("content") or ""
    try:
        entries = json.loads(text[text.find("{") : text.rfind("}") + 1])["seconds"]
    except (ValueError, KeyError, TypeError) as exc:
        return f"{model}: unparseable reply ({exc}) in {elapsed:.0f}s: {text[:200]!r}"
    by_second, bad = {}, 0
    for entry in entries:
        try:
            second = int(entry.pop("second"))
            by_second[second] = SecondDescription.model_validate(entry)
        except (ValueError, KeyError, TypeError):
            bad += 1
    name = model.replace("/", "_")
    with (out_dir / f"timeline.{name}.jsonl").open("w", encoding="utf-8") as handle:
        for unit in units:
            if unit["second"] in by_second:
                record = SecondRecord(
                    second=unit["second"],
                    shot=unit["shot"],
                    t_start=unit["t_start"],
                    t_end=unit["t_end"],
                    frames=[],
                    model=f"{model} (whole video)",
                    description=by_second[unit["second"]],
                )
                handle.write(record.model_dump_json() + "\n")
    usage = body.get("usage") or {}
    summary = {
        "calls": 1,
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "seconds": elapsed,
        "cost": usage.get("cost"),
        "provider": body.get("provider"),
        "seconds_described": len(by_second),
        "invalid_entries": bad,
    }
    (out_dir / f"timeline.{name}.usage.json").write_text(json.dumps(summary))
    return f"{model}: {json.dumps(summary)}"


with ThreadPoolExecutor(max_workers=len(models)) as pool:
    for line in pool.map(run, models):
        print(line, flush=True)
