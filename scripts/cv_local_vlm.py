"""Try small local vision models on six key frames of fixture 1: can they name the objects?

Usage: uv run --group cv python scripts/cv_local_vlm.py [florence] [moondream]
Key frames (seconds): truck, waste pile, rubbish heap + trolley, pale bag, night bag, mattress.
"""

import sys
import time
from pathlib import Path

import torch
from PIL import Image

FRAMES = Path("out/cv/frames")
KEY = {"truck": 2.0, "waste pile": 8.0, "heap+trolley": 12.0, "pale bag": 25.5, "night bag": 40.0, "mattress": 46.0}
WORDS = ("mattress", "bag", "trolley", "cart", "rubbish", "garbage", "trash", "waste", "branch", "debris", "pile", "truck", "van", "litter")


def image_at(second: float) -> Image.Image:
    return Image.open(FRAMES / f"f_{round(second * 10) + 1:06d}.jpg").convert("RGB")


def hits(text: str) -> str:
    low = text.lower()
    return ", ".join(word for word in WORDS if word in low) or "-"


def florence() -> None:
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    repo = "florence-community/Florence-2-large"
    processor = AutoProcessor.from_pretrained(repo)
    model = Florence2ForConditionalGeneration.from_pretrained(repo).to("mps").eval()
    for name, second in KEY.items():
        image = image_at(second)
        for task in ("<OD>", "<DENSE_REGION_CAPTION>", "<MORE_DETAILED_CAPTION>"):
            started = time.monotonic()
            inputs = processor(text=task, images=image, return_tensors="pt").to("mps")
            with torch.no_grad():
                ids = model.generate(**inputs, max_new_tokens=512, num_beams=3)
            raw = processor.batch_decode(ids, skip_special_tokens=False)[0]
            parsed = processor.post_process_generation(raw, task=task, image_size=image.size)[task]
            text = " | ".join(sorted(set(parsed["labels"]))) if isinstance(parsed, dict) else str(parsed)
            print(f"florence {name:13} {task:24} {time.monotonic() - started:4.1f}s keywords[{hits(text)}] {text[:230]}")


def moondream() -> None:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        "vikhyatk/moondream2", revision="2025-06-21", trust_remote_code=True, device_map={"": "mps"}
    )
    for name, second in KEY.items():
        image = image_at(second)
        started = time.monotonic()
        caption = model.caption(image, length="normal")["caption"]
        found = {
            word: len(model.detect(image, word)["objects"])
            for word in ("mattress", "garbage bag", "pile of rubbish", "shopping trolley", "truck")
        }
        answer = model.query(image, "Is there any dumped rubbish, bag, mattress or waste on the ground? Name it.")["answer"]
        print(f"moondream {name:13} {time.monotonic() - started:4.1f}s detect={found}\n   caption[{hits(caption)}]: {caption[:260]}\n   answer: {answer[:200]}")


if __name__ == "__main__":
    for which in sys.argv[1:] or ["florence", "moondream"]:
        try:
            {"florence": florence, "moondream": moondream}[which]()
        except Exception as exc:  # report and continue with the other model
            print(f"{which} FAILED: {type(exc).__name__}: {str(exc)[:300]}")
