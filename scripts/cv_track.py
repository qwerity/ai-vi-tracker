"""Compare trackers on fixture 1: how many track ids does the single person in each clip get?

Usage: uv run --group cv python scripts/cv_track.py [MODEL] [IMGSZ]
One id for the whole clip is ideal; more ids mean the track broke and restarted.
"""

import sys
from collections import Counter
from pathlib import Path

from ultralytics import RTDETR, YOLO

FRAMES = Path("out/cv/frames")
FPS = 10
CLIPS = {
    "day walk with pan (10-24 s)": (10.0, 24.0),
    "night (26.5-39 s)": (26.5, 39.0),
    "mattress (41.1-45 s)": (41.1, 45.0),
}
model_name = sys.argv[1] if len(sys.argv) > 1 else "yolo26s"
imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 1920

print(f"{model_name} at imgsz {imgsz}, conf 0.1, person class only")
for tracker in ("bytetrack", "botsort"):
    for clip, (start, end) in CLIPS.items():
        model = (RTDETR if model_name.startswith("rtdetr") else YOLO)(f"{model_name}.pt")
        ids: Counter = Counter()
        indices = range(round(start * FPS), round(end * FPS))
        covered = 0
        for index in indices:
            result = model.track(
                str(FRAMES / f"f_{index + 1:06d}.jpg"),
                persist=True,
                tracker=f"{tracker}.yaml",
                imgsz=imgsz,
                conf=0.1,
                classes=[0],
                device="mps",
                verbose=False,
            )[0]
            if result.boxes.id is not None and len(result.boxes.id):
                covered += 1
                ids.update(int(i) for i in result.boxes.id)
        stable = {track: count for track, count in ids.items() if count >= 3}
        longest = max(stable.values(), default=0)
        print(
            f"{tracker:9} | {clip:28} | tracked {covered:3}/{len(indices)} frames | "
            f"ids with 3+ frames: {len(stable)} | longest track {longest} frames"
        )
