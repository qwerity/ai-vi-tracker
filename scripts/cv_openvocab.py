"""Benchmark text-prompted (open-vocabulary) detectors on fixture 1.

Usage: uv run --group cv python scripts/cv_openvocab.py [--conf 0.25] BACKEND:WEIGHTS...
Backends: yoloe, world (Ultralytics), gdino, owlv2 (Hugging Face transformers).
Detections are cached in out/cv/ov/<backend>_<weights>.json at 2 frames per second.
"""

import argparse
import json
import time
from pathlib import Path

PROMPTS = [
    "person",
    "mattress",
    "pile of rubbish",
    "garbage bag",
    "plastic bag",
    "shopping trolley",
    "truck",
]
# target -> (prompts that count, seconds it must be found in, seconds it must not be found in)
TARGETS = {
    "mattress": ({"mattress"}, set(range(42, 50)), set(range(0, 41))),
    "waste/rubbish pile": (
        {"pile of rubbish", "garbage bag"},
        set(range(6, 16)),
        set(range(1, 4)) | set(range(44, 50)),
    ),
    "trolley": ({"shopping trolley"}, set(range(11, 24)), set(range(0, 10)) | set(range(27, 50))),
    "bag on ground (night)": ({"garbage bag", "plastic bag"}, set(range(36, 41)), set(range(1, 4))),
    "person": (
        {"person"},
        {0, *range(10, 24), *range(26, 39), *range(41, 45)},
        {*range(1, 10), *range(46, 50)},
    ),
    "truck": ({"truck"}, set(range(0, 6)), set(range(8, 50))),
}
OUT = Path("out/cv")
STEP = 5  # every 5th frame of the 10 fps set = 2 fps


def frames() -> list:
    files = sorted((OUT / "frames").glob("f_*.jpg"))
    if not files:
        raise SystemExit("run scripts/cv_bench.py first to extract frames")
    return [(i / 10, path) for i, path in enumerate(files)][::STEP]


def run_ultralytics(backend: str, weights: str, items: list) -> list:
    from ultralytics import YOLOE, YOLOWorld

    if backend == "yoloe":
        model = YOLOE(f"{weights}.pt")
        model.set_classes(PROMPTS, model.get_text_pe(PROMPTS))
    else:
        model = YOLOWorld(f"{weights}.pt")
        model.set_classes(PROMPTS)
    rows = []
    for when, path in items:
        result = model.predict(str(path), imgsz=1280, device="mps", conf=0.05, verbose=False)[0]
        rows.append(
            {
                "t": when,
                "dets": [
                    {"cls": PROMPTS[int(c)], "conf": round(float(p), 3)}
                    for c, p in zip(result.boxes.cls, result.boxes.conf)
                ],
            }
        )
    return rows


def run_transformers(backend: str, weights: str, items: list) -> list:
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    repo = weights.replace("__", "/")
    processor = AutoProcessor.from_pretrained(repo)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(repo).to("mps").eval()
    rows = []
    for when, path in items:
        image = Image.open(path).convert("RGB")
        if backend == "gdino":
            inputs = processor(images=image, text=". ".join(PROMPTS) + ".", return_tensors="pt").to(
                "mps"
            )
        else:
            inputs = processor(images=image, text=[PROMPTS], return_tensors="pt").to("mps")
        with torch.no_grad():
            outputs = model(**inputs)
        size = [image.size[::-1]]
        if backend == "gdino":
            found = processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=0.05, text_threshold=0.05, target_sizes=size
            )[0]
            labels = found.get("text_labels", found["labels"])
        else:
            found = processor.post_process_grounded_object_detection(
                outputs, threshold=0.05, target_sizes=size, text_labels=[PROMPTS]
            )[0]
            labels = found["text_labels"]
        rows.append(
            {
                "t": when,
                "dets": [
                    {"cls": str(label), "conf": round(float(p), 3)}
                    for label, p in zip(labels, found["scores"])
                ],
            }
        )
    return rows


def detect(spec: str, items: list) -> dict:
    backend, weights = spec.split(":")
    cache = OUT / "ov" / f"{backend}_{weights}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    started = time.monotonic()
    runner = run_ultralytics if backend in ("yoloe", "world") else run_transformers
    rows = runner(backend, weights, items)
    data = {"model": spec, "ms": (time.monotonic() - started) / len(items) * 1000, "frames": rows}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    items = frames()
    print(
        f"{len(items)} frames at 2 fps, conf {args.conf}; cells are found/expected seconds (+false-alarm seconds)"
    )
    print(f"{'model':34} ms/frame  " + "  ".join(f"{name[:14]:>14}" for name in TARGETS))
    for spec in args.models:
        try:
            data = detect(spec, items)
        except Exception as exc:  # report and continue with the other models
            print(f"{spec:34} FAILED: {type(exc).__name__}: {str(exc)[:150]}")
            continue
        cells = []
        for prompts, yes, no in TARGETS.values():
            seen = {
                int(row["t"])
                for row in data["frames"]
                if any(
                    d["conf"] >= args.conf and any(p in d["cls"] for p in prompts)
                    for d in row["dets"]
                )
            }
            cells.append(f"{len(seen & yes):>3}/{len(yes):<2} (+{len(seen & no):>2})".rjust(14))
        print(f"{spec:34} {data['ms']:8.0f}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
