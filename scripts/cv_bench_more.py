"""Benchmark non-Ultralytics detectors on fixture 1 with the same scoring as cv_bench.py.

Usage: uv run --group cv python scripts/cv_bench_more.py [--conf 0.25] SPEC...
SPEC is hf:<org>__<repo> (Hugging Face object-detection model) or rfdetr:<Nano|Small|Medium|Large>.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from cv_bench import CLIPS, OUT, PERSON_NO, PERSON_YES, TRUCK_YES, VEHICLES, frames, seconds_with


def run_hf(repo: str, items: list) -> list:
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    processor = AutoImageProcessor.from_pretrained(repo)
    model = AutoModelForObjectDetection.from_pretrained(repo).to("mps").eval()
    rows = []
    for when, path in items:
        image = Image.open(path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to("mps")
        with torch.no_grad():
            outputs = model(**inputs)
        found = processor.post_process_object_detection(
            outputs, target_sizes=torch.tensor([image.size[::-1]]), threshold=0.1
        )[0]
        area = image.size[0] * image.size[1]
        rows.append(
            {
                "t": when,
                "dets": [
                    {
                        "cls": model.config.id2label[int(label)].lower(),
                        "conf": round(float(score), 3),
                        "area": round(float((box[2] - box[0]) * (box[3] - box[1]) / area), 4),
                    }
                    for label, score, box in zip(found["labels"], found["scores"], found["boxes"])
                ],
            }
        )
    return rows


def run_rfdetr(size: str, items: list) -> list:
    import rfdetr
    from rfdetr.assets.coco_classes import COCO_CLASSES

    model = getattr(rfdetr, f"RFDETR{size}")()
    rows = []
    for when, path in items:
        image = Image.open(path).convert("RGB")
        found = model.predict(image, threshold=0.1)
        area = image.size[0] * image.size[1]
        rows.append(
            {
                "t": when,
                "dets": [
                    {
                        "cls": COCO_CLASSES[int(label)],
                        "conf": round(float(score), 3),
                        "area": round(float((box[2] - box[0]) * (box[3] - box[1]) / area), 4),
                    }
                    for label, score, box in zip(found.class_id, found.confidence, found.xyxy)
                ],
            }
        )
    return rows


def detect(spec: str, items: list) -> dict:
    kind, name = spec.split(":", 1)
    cache = OUT / "dets" / f"{kind}_{name}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    started = time.monotonic()
    rows = run_hf(name.replace("__", "/"), items) if kind == "hf" else run_rfdetr(name, items)
    data = {"model": spec, "ms": (time.monotonic() - started) / len(items) * 1000, "frames": rows}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("specs", nargs="+")
    args = parser.parse_args()
    items = frames()
    print(f"{len(items)} frames, conf {args.conf}")
    print(f"{'model':44} ms/frame  person  false alarms  truck | " + "  ".join(f"{c:>9}" for c in CLIPS))
    for spec in args.specs:
        try:
            data = detect(spec, items)
        except Exception as exc:  # report and continue with the other models
            print(f"{spec:44} FAILED: {type(exc).__name__}: {str(exc)[:160]}")
            continue
        seen = seconds_with(data, {"person"}, args.conf)
        cells = []
        for seconds in CLIPS.values():
            wanted = PERSON_YES & set(seconds)
            cells.append(f"{len(seen & wanted):>4}/{len(wanted):<4}")
        truck = len(seconds_with(data, VEHICLES, args.conf, 0.03) & TRUCK_YES)
        print(
            f"{spec:44} {data['ms']:8.1f} {len(seen & PERSON_YES) / len(PERSON_YES):6.0%} "
            f"{len(seen & PERSON_NO):9}/{len(PERSON_NO):<3} {truck:4}/7 | {'  '.join(cells)}"
        )


if __name__ == "__main__":
    main()
