"""Local object detection used to decide which seconds are worth describing."""

from dataclasses import dataclass
from typing import Any, Protocol

from vi_tracker.frames import Frame


class DetectError(RuntimeError):
    """Raised when the local detector cannot be loaded or run."""


@dataclass(frozen=True)
class Detection:
    """One detected object; `box` is (x1, y1, x2, y2) as fractions of the frame size."""

    label: str
    confidence: float
    box: tuple[float, float, float, float]

    @property
    def area(self) -> float:
        """Share of the frame the box covers, in [0, 1]."""
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


class FrameDetector(Protocol):
    """Anything that can list the objects in a frame."""

    def detect(self, frame: Frame) -> list[Detection]:
        """Return the detections for one frame."""
        ...


def overlap(a: Detection, b: Detection) -> float:
    """Intersection over union of two boxes, in [0, 1]."""
    width = min(a.box[2], b.box[2]) - max(a.box[0], b.box[0])
    height = min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / (a.area + b.area - shared)


class YoloDetector:
    """Ultralytics detector running locally (needs the `cv` dependency group)."""

    def __init__(
        self,
        weights: str = "yolo26s.pt",
        image_size: int = 1920,
        confidence: float = 0.10,
        device: str | None = None,
    ) -> None:
        """Load the model.

        Args:
            weights: Ultralytics weights name or path; downloaded on first use.
            image_size: Longest side the frame is resized to before detection.
            confidence: Minimum score to keep a detection. 0.10 is deliberately low:
                on night infrared footage the usual 0.25 misses most people.
            device: Torch device; chosen automatically when None.

        Raises:
            DetectError: If ultralytics is not installed or the weights cannot load.
        """
        try:
            from ultralytics import RTDETR, YOLO
        except ImportError as exc:
            raise DetectError("ultralytics is not installed; run with `uv run --group cv`") from exc
        try:
            loader = RTDETR if "rtdetr" in weights else YOLO
            self._model: Any = loader(weights)
        except Exception as exc:
            raise DetectError(f"cannot load detector weights {weights}: {exc}") from exc
        self._image_size = image_size
        self._confidence = confidence
        self._device = device

    def detect(self, frame: Frame) -> list[Detection]:
        """Detect objects in a frame.

        Raises:
            DetectError: If inference fails.
        """
        try:
            result = self._model.predict(
                str(frame.path),
                imgsz=self._image_size,
                conf=self._confidence,
                device=self._device,
                verbose=False,
            )[0]
        except Exception as exc:
            raise DetectError(f"detection failed on {frame.path}: {exc}") from exc
        names = result.names
        return [
            Detection(names[int(label)], float(score), tuple(float(v) for v in box))
            for label, score, box in zip(
                result.boxes.cls, result.boxes.conf, result.boxes.xyxyn, strict=True
            )
        ]
