"""Benchmark local detectors on fixture 1: person and vehicle presence per second, and speed.

Usage: uv run --group cv python scripts/cv_bench.py [--imgsz 1280] MODEL...
Detections are cached in out/cv/dets/<model>_<imgsz>.json.
"""

import argparse
import json
import time
from pathlib import Path

from ultralytics import RTDETR, YOLO

from vi_tracker.frames import extract_frames

VIDEO = Path("tests/fixtures/1_1080p_5001k.mp4")
OUT = Path("out/cv")
FPS = 10
# Per-second truth from the ground truth timeline. Seconds where the person is hidden or
# fading (24-25, 39-40, 45) are left out of both sets.
PERSON_YES = {0, *range(10, 24), *range(26, 39), *range(41, 45)}
PERSON_NO = {*range(1, 10), *range(46, 50)}
CLIPS = {
    "truck": range(0, 10),
    "day walk": range(10, 26),
    "night": range(26, 41),
    "mattress": range(41, 50),
}
TRUCK_YES = set(range(0, 7))
VEHICLES = {"car", "truck", "bus"}


def frames() -> list:
    """Sample the video at FPS frames per second, reusing frames already on disk."""
    folder = OUT / "frames"
    existing = sorted(folder.glob("f_*.jpg"))
    if existing:
        return [(i / FPS, path) for i, path in enumerate(existing)]
    return [(f.time, f.path) for f in extract_frames(VIDEO, folder, per_second=FPS, max_width=1920)]


def detect(name: str, imgsz: int, items: list, conf: float = 0.1) -> dict:
    """Run a model over all frames; return per-frame detections and mean latency."""
    cache = OUT / "dets" / f"{name}_{imgsz}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    model = (RTDETR if name.startswith("rtdetr") else YOLO)(f"{name}.pt")
    model.predict(str(items[0][1]), imgsz=imgsz, device="mps", verbose=False)  # warm-up
    rows, started = [], time.monotonic()
    for when, path in items:
        result = model.predict(str(path), imgsz=imgsz, device="mps", conf=conf, verbose=False)[0]
        height, width = result.orig_shape
        rows.append(
            {
                "t": when,
                "dets": [
                    {
                        "cls": result.names[int(c)],
                        "conf": round(float(p), 3),
                        "area": round(float((b[2] - b[0]) * (b[3] - b[1]) / (width * height)), 4),
                        "box": [round(float(v)) for v in b],
                    }
                    for c, p, b in zip(result.boxes.cls, result.boxes.conf, result.boxes.xyxy)
                ],
            }
        )
    data = {
        "model": name,
        "imgsz": imgsz,
        "ms": (time.monotonic() - started) / len(items) * 1000,
        "frames": rows,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    return data


def seconds_with(data: dict, classes: set, conf: float, min_area: float = 0.0) -> set:
    """Seconds in which at least one frame has a matching detection."""
    return {
        int(row["t"])
        for row in data["frames"]
        if any(
            d["cls"] in classes and d["conf"] >= conf and d["area"] >= min_area for d in row["dets"]
        )
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    items = frames()
    print(f"{len(items)} frames at {FPS} fps, imgsz {args.imgsz}, conf {args.conf}")
    header = "  ".join(f"{clip:>9}" for clip in CLIPS)
    print(
        f"{'model':12} ms/frame  person recall  false alarms  truck 0-6s | recall by clip: {header}"
    )
    for name in args.models:
        data = detect(name, args.imgsz, items)
        seen = seconds_with(data, {"person"}, args.conf)
        recall = len(seen & PERSON_YES) / len(PERSON_YES)
        alarms = len(seen & PERSON_NO)
        truck = len(seconds_with(data, VEHICLES, args.conf, min_area=0.03) & TRUCK_YES)
        by_clip = []
        for seconds in CLIPS.values():
            wanted = PERSON_YES & set(seconds)
            by_clip.append(f"{len(seen & wanted):>4}/{len(wanted):<4}")
        print(
            f"{name:12} {data['ms']:8.1f} {recall:13.0%} {alarms:9}/{len(PERSON_NO):<3} "
            f"{truck:7}/7   | {'  '.join(by_clip)}"
        )


if __name__ == "__main__":
    main()
