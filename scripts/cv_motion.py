"""Test classical motion gating and left-object detection on fixture 1 (frames from cv_bench).

Usage: uv run --group cv python scripts/cv_motion.py
Writes left-object overlays to out/cv/left/.
"""

from pathlib import Path

import cv2
import numpy as np

OUT = Path("out/cv")
FPS = 10
# Seconds with real activity (a person or the truck moving) and clearly idle seconds.
ACTIVE = {0, *range(4, 7), *range(10, 24), *range(26, 39), *range(41, 45)}
IDLE = {1, 2, 3, 8, 9, 46, 47, 48, 49}
# Stationary-camera spans to test for objects left behind: (name, before span, after span) in seconds.
LEFT_TESTS = [
    ("night_bag", (27.0, 31.0), (39.5, 41.0)),
    ("day_bag", (21.0, 22.5), (25.0, 26.4)),
    ("truck_pile", (1.0, 3.5), (8.0, 9.9)),
]


def load(index: int, width: int = 640) -> np.ndarray:
    image = cv2.imread(str(OUT / "frames" / f"f_{index + 1:06d}.jpg"))
    scale = width / image.shape[1]
    return cv2.resize(image, (width, round(image.shape[0] * scale)))


def aligned_difference(previous: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """Return (share of pixels that changed after aligning the frames, camera shift in pixels)."""
    a = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(a, 400, 0.01, 8)
    shift, warped = 0.0, a
    if points is not None:
        moved, status, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
        good = status.ravel() == 1
        if good.sum() >= 12:
            matrix, _ = cv2.estimateAffinePartial2D(points[good], moved[good], method=cv2.RANSAC)
            if matrix is not None:
                shift = float(np.hypot(matrix[0, 2], matrix[1, 2]))
                warped = cv2.warpAffine(
                    a, matrix, (a.shape[1], a.shape[0]), borderMode=cv2.BORDER_REPLICATE
                )
    difference = cv2.absdiff(cv2.GaussianBlur(warped, (5, 5), 0), cv2.GaussianBlur(b, (5, 5), 0))
    mask = cv2.morphologyEx(
        (difference > 25).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    mask[int(mask.shape[0] * 0.9) :] = 0  # ignore the burned-in overlay strip
    return float(mask.mean()), shift


def motion_gate(total: int) -> None:
    per_second: dict[int, list[float]] = {}
    shifts: dict[int, list[float]] = {}
    previous = load(0)
    for index in range(1, total):
        current = load(index)
        changed, shift = aligned_difference(previous, current)
        per_second.setdefault(index // FPS, []).append(changed)
        shifts.setdefault(index // FPS, []).append(shift)
        previous = current
    score = {second: float(np.median(values)) * 100 for second, values in per_second.items()}
    pan = {second: float(np.median(values)) for second, values in shifts.items()}
    print("second: changed-pixel % (median over the second) | camera shift px/frame")
    for second in sorted(score):
        kind = "ACTIVE" if second in ACTIVE else "idle" if second in IDLE else "unclear"
        print(f"{second:3} {score[second]:6.2f}% {pan[second]:6.1f}px  {kind}")
    active = [score[s] for s in ACTIVE if s in score]
    idle = [score[s] for s in IDLE if s in score]
    print(
        f"\nactive: min {min(active):.2f}% median {np.median(active):.2f}% | idle: max {max(idle):.2f}% median {np.median(idle):.2f}%"
    )
    for threshold in (0.05, 0.1, 0.2, 0.4):
        hit = sum(v >= threshold for v in active)
        false = sum(v >= threshold for v in idle)
        print(
            f"threshold {threshold:.2f}%: active caught {hit}/{len(active)}, idle wrongly kept {false}/{len(idle)}"
        )
    print("pan seconds (median shift > 1.5 px/frame):", [s for s in sorted(pan) if pan[s] > 1.5])


def left_objects() -> None:
    folder = OUT / "left"
    folder.mkdir(parents=True, exist_ok=True)
    for name, before, after in LEFT_TESTS:
        stacks = []
        for start, end in (before, after):
            indices = range(round(start * FPS), round(end * FPS))
            stacks.append(
                np.median(np.stack([load(i, 960) for i in indices]), axis=0).astype(np.uint8)
            )
        gray = [cv2.GaussianBlur(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), (7, 7), 0) for s in stacks]
        mask = (cv2.absdiff(gray[0], gray[1]) > 30).astype(np.uint8)
        mask[int(mask.shape[0] * 0.9) :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        boxes = [tuple(int(v) for v in stats[i][:4]) for i in range(1, count) if stats[i][4] >= 250]
        canvas = np.hstack(stacks)
        for x, y, w, h in boxes:
            cv2.rectangle(canvas, (x + 960, y), (x + 960 + w, y + h), (0, 0, 255), 2)
        cv2.imwrite(str(folder / f"{name}.jpg"), canvas)
        print(f"{name}: {len(boxes)} changed regions (x, y, w, h at 960 px width): {boxes}")


if __name__ == "__main__":
    total_frames = len(list((OUT / "frames").glob("f_*.jpg")))
    motion_gate(total_frames)
    print()
    left_objects()
