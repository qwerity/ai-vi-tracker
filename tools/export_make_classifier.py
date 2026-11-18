"""Exports the vehicle-make classifier used after the detector.

Writes the image half of SigLIP 2 as an ONNX model and, next to it, the text embeddings of
one prompt per make, so the program needs neither Python nor the text half at run time.

Usage (from the repository root):
    uvx --with torch --with transformers --with pillow --with sentencepiece --with protobuf \
        --with onnx --with onnxruntime python tools/export_make_classifier.py
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from transformers import AutoModel, AutoProcessor

MODEL = "google/siglip2-so400m-patch14-384"
SIZE = 384
PROMPT = "a photo of a {} car"
MAKES = [
    "Audi", "BMW", "Mercedes-Benz", "Volkswagen", "Toyota", "Honda", "Nissan", "Hyundai", "Kia",
    "Ford", "Chevrolet", "GMC", "Dodge", "Ram", "Jeep", "Chrysler", "Subaru", "Mazda",
    "Mitsubishi", "Lexus", "Acura", "Infiniti", "Volvo", "Tesla", "Buick", "Cadillac",
    "Lincoln", "Porsche", "Land Rover", "Mini", "Fiat", "Peugeot", "Renault", "Skoda",
]
OUT_MODEL = Path("models/siglip2-so400m-vision.onnx")
OUT_MAKES = Path("models/siglip2-makes.json")


class ImageEmbedding(torch.nn.Module):
    def __init__(self, vision: torch.nn.Module) -> None:
        super().__init__()
        self.vision = vision

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.vision(pixel_values=pixels).pooler_output


def pooled(output) -> torch.Tensor:
    return output if isinstance(output, torch.Tensor) else output.pooler_output


def main() -> None:
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, use_safetensors=True).eval()
    with torch.no_grad():
        # SigLIP 2 was trained on lower-case text padded to 64 tokens.
        text = processor(
            text=[PROMPT.format(make).lower() for make in MAKES],
            padding="max_length",
            max_length=64,
            return_tensors="pt",
        )
        embeddings = pooled(model.get_text_features(**text))
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        wrapper = ImageEmbedding(model.vision_model).eval()
        sample = torch.rand(1, 3, SIZE, SIZE) * 2 - 1
        expected = wrapper(sample).numpy()
        OUT_MODEL.parent.mkdir(exist_ok=True)
        torch.onnx.export(
            wrapper,
            (sample,),
            str(OUT_MODEL),
            input_names=["pixels"],
            output_names=["embedding"],
            opset_version=17,
            dynamo=False,
        )
    session = onnxruntime.InferenceSession(str(OUT_MODEL), providers=["CPUExecutionProvider"])
    exported = session.run(None, {"pixels": sample.numpy()})[0]
    print(f"largest difference between the exported and the original model: {np.abs(exported - expected).max():.6f}")
    OUT_MAKES.write_text(
        json.dumps(
            {
                "model": MODEL,
                "size": SIZE,
                "scale": round(model.logit_scale.exp().item(), 4),
                "labels": MAKES,
                "embeddings": [[round(value, 5) for value in row] for row in embeddings.tolist()],
            }
        )
        + "\n"
    )
    print(f"wrote {OUT_MODEL} ({OUT_MODEL.stat().st_size / 1e6:.0f} MB) and {OUT_MAKES}")


if __name__ == "__main__":
    main()
