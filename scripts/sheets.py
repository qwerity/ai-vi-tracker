"""Build labelled contact sheets: one row per second-unit, for in-session ground truth."""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from vi_tracker.frames import extract_frames, group_by_second
from vi_tracker.shots import build_shots, detect_cuts
from vi_tracker.video import probe

video, out = Path(sys.argv[1]), Path(sys.argv[2])
info = probe(video)
shots = build_shots(info.duration, detect_cuts(video))
frames = extract_frames(video, out / "frames", per_second=3, max_width=1920)
units = group_by_second(frames, shots)
W, H, ROWS = 640, 360, 4
for start in range(0, len(units), ROWS):
    chunk = units[start : start + ROWS]
    sheet = Image.new("RGB", (W * 3, H * len(chunk)), "black")
    draw = ImageDraw.Draw(sheet)
    for row, unit in enumerate(chunk):
        for col, frame in enumerate(unit.frames[:3]):
            sheet.paste(Image.open(frame.path).resize((W, H)), (col * W, row * H))
            label = (
                f"unit {start + row} | sec {unit.second} shot {unit.shot.index} t={frame.time:.2f}"
            )
            draw.rectangle((col * W, row * H, col * W + 250, row * H + 14), fill="black")
            draw.text((col * W + 3, row * H + 2), label, fill="yellow")
    sheet.save(out / f"sheet_{start // ROWS:02d}.jpg", quality=90)
index = [
    {
        "unit": i,
        "second": u.second,
        "shot": u.shot.index,
        "t_start": max(float(u.second), u.shot.start),
        "t_end": min(float(u.second + 1), u.shot.end),
        "frames": [f.path.name for f in u.frames],
    }
    for i, u in enumerate(units)
]
(out / "units.json").write_text(json.dumps(index, indent=1))
print(len(units), "units;", [(s.index, round(s.start, 2), round(s.end, 2)) for s in shots])
