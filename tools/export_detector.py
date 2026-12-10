# /// script
# dependencies = ["ultralytics", "onnx", "onnxslim", "onnxruntime"]
# ///
"""Exports the detector used to pick the active seconds.

Downloads the Ultralytics yolo26s weights and writes them as an ONNX model with a fixed
1920x1088 input. The export runs in a temporary folder, so the downloaded weights and any
partial file never land in models/.

Usage (from the repository root):
    uv run tools/export_detector.py
"""
import shutil
import tempfile
from pathlib import Path

from ultralytics import YOLO

WEIGHTS = "yolo26s.pt"
OUT_MODEL = Path("models/yolo26s.onnx").resolve()


def main() -> None:
    with tempfile.TemporaryDirectory() as work:
        exported = YOLO(str(Path(work) / WEIGHTS)).export(
            format="onnx", imgsz=[1088, 1920], opset=17, simplify=True
        )
        OUT_MODEL.parent.mkdir(exist_ok=True)
        shutil.move(exported, OUT_MODEL)
    print(f"wrote {OUT_MODEL.relative_to(Path.cwd())} ({OUT_MODEL.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
