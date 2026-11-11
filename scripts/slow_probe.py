"""Time one raw describe call per model and show provider, status and token usage."""

import json
import os
import sys
import time
from pathlib import Path

import httpx

from vi_tracker.describe import OPENROUTER_URL, build_messages
from vi_tracker.frames import Frame, SecondUnit
from vi_tracker.models import SecondDescription
from vi_tracker.shots import Shot

frames_dir = Path(sys.argv[1])
files = sorted(frames_dir.glob("f_*.jpg"))[:3]
unit = SecondUnit(0, Shot(0, 0.0, 9.9), tuple(Frame(i / 3, f) for i, f in enumerate(files)))
for model in sys.argv[2:]:
    payload = {
        "model": model,
        "messages": build_messages(unit, None),
        "temperature": 0,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "second_description",
                "strict": True,
                "schema": SecondDescription.model_json_schema(),
            },
        },
    }
    started = time.monotonic()
    try:
        response = httpx.post(
            f"{OPENROUTER_URL}/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
            json=payload,
            timeout=180,
        )
    except httpx.HTTPError as exc:
        print(f"{model}: {type(exc).__name__} after {time.monotonic() - started:.1f}s")
        continue
    elapsed = time.monotonic() - started
    try:
        body = response.json()
    except ValueError:
        body = {"raw": response.text[:300]}
    content = (body.get("choices") or [{}])[0].get("message", {}).get("content")
    print(
        f"{model}: HTTP {response.status_code} in {elapsed:.1f}s provider={body.get('provider')} "
        f"usage={json.dumps(body.get('usage'))[:260]}"
    )
    if response.status_code != 200 or "error" in body:
        print("   error:", json.dumps(body.get("error") or body)[:400])
    else:
        print("   content starts:", repr((content or "")[:120]))
