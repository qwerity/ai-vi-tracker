# vi-tracker

Understand what happens in a video second by second, store it as a searchable timeline, and
ask questions about it. A local detector decides which seconds matter; a vision-language model
describes only those; idle time costs nothing.

## Run the web UI

```
cargo build --release
./target/release/vi-tracker serve            # then open http://127.0.0.1:8080
```

Add a video in the page, wait for it to be analysed, then browse the events and timeline or
ask questions. Answers come with time ranges you can click to jump to in the video.
"Find" is the fast alternative to "Ask": a decision model (Cloudflare Clef-omni or Levanto
Sage2) lists the events that match the question in under a second, without a written answer.
It appears when `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_AUTH_TOKEN`, or `SAGE_API_KEY`, are set.

The "Workflow & usage" page (top right, or `/#usage`) shows the processing steps with the
models and settings in use, the total cost, and for each video how long every step took and
what it cost, plus the cost of each question. The model that answers questions is chosen
there too (step 6 of the flow); the choice is saved. Videos processed before this page existed have
no usage recorded.

The "Investigations" page (`/#investigations`) lists what was tested while building this
(models, frame sizes, detectors, the activity gate and so on), what was chosen and why. Its
content is `crates/store/investigations.json`, loaded into the database at start-up.

Requirements: `ffmpeg` and `ffprobe` on `PATH`, the detector model at `models/yolo26s.onnx`,
and `OPENROUTER_API_KEY` in the environment or in `.env`.

## Command line

```
vi-tracker process VIDEO [--export timeline.jsonl]   # analyse one file, print its events
vi-tracker ask VIDEO_ID "What was left by the cabinet?"
vi-tracker find VIDEO_ID "Is there a propane truck?" [--finder clef-omni|sage-2]
vi-tracker serve [--address 127.0.0.1:8080]
vi-tracker score --fixture 1 timeline.jsonl...        # facts found against the ground truth
vi-tracker bench VIDEO --fixture 1 [--runs 3]         # process N times: facts, time and cost per run
vi-tracker plan VIDEO --out DIR                       # gate only: seconds and close-ups that would be sent, no model calls
```

Options for every command: `--data-dir` (default `data`), `--detector`, `--describe-model`
and `--ask-model` (default `anthropic/claude-haiku-5.5`), `--api-key-name`, `--env-file`.

## What the describing model is shown

`--describe-mode` (or the "Describe from" menu when adding a video in the UI):

| Mode | What happens | Model |
|---|---|---|
| `details` (default) | As `frames`, but the model lists every person, vehicle and animal of the event once with typed details (clothing, colours, carried items, vehicle type, make, plate), and is also shown enlarged close-ups the detector cut out (`--close-ups`, default 6 per event, 0 for none) | `--describe-model`, any vision model |
| `frames` | The detector picks the active seconds; each event is sent as one full-size frame per second | `--describe-model`, any vision model |
| `event-clips` | Same detector step; each event is sent as a short video clip | `--video-model` (default `meta/muse-ember`), must accept video |
| `whole-video` | No detector: the whole video is sent as consecutive clips of up to 20 seconds | `--video-model` |

Clips are re-encoded before sending (`--clip-fps`, default 5; `--clip-width`, default 1920), which
makes a camera file about seven times smaller at the same picture size. A request cannot carry
a long recording in one piece, which is why the whole-video mode sends clips.

## Detector model

`models/yolo26s.onnx` is exported once from the Ultralytics weights with a fixed 1920x1088 input.
This is the only step that needs Python (through `uv`), and only when the file has to be made again:

```
uvx --from ultralytics --with onnx --with onnxslim --with onnxruntime python -c "from ultralytics import YOLO; YOLO('yolo26s.pt').export(format='onnx', imgsz=[1088, 1920], opset=17, simplify=True)"
mv yolo26s.onnx models/
```

To compare another detector without porting it, save its boxes to a JSON file and pass
`--detections FILE` to `plan`, `process` or `bench`: the boxes are replayed through the same
activity gate and close-up rules in place of the YOLO model. The file is
`{"frames": {"f_000001.jpg": [{"label": "person", "confidence": 0.8, "bbox": [x1, y1, x2, y2]}]}}`,
keyed by the frame file names that `plan --out DIR` writes to `DIR/frames`, with boxes as
fractions of the frame size and COCO class names as labels.

To test a classifier the same way, pass `--hints FILE`: a JSON object from close-up file name
(as written by `plan --out DIR` to `DIR/closeups`) to a suggestion such as
`"the make is probably Audi"`. The describing model is shown the suggestion with that close-up
and told it can be wrong.

## Vehicle make classifier (optional)

`--make-classifier models/siglip2-so400m-vision.onnx` adds a local step after the detector: the
image half of SigLIP 2 scores each vehicle close-up against a list of makes, and a confident
answer on a whole view (0.85 or more) is passed to the describing model as a suggestion it may
overrule. It costs no model calls and about 0.2 s per vehicle close-up. The model (1.7 GB, not
in git) and its labels file `models/siglip2-makes.json` are written by:

```
uvx --with torch --with transformers --with pillow --with sentencepiece --with protobuf --with onnx --with onnxruntime python tools/export_make_classifier.py
```

The list of makes is in that script; exporting again after changing it rewrites both files.

## Layout

| Crate | Role |
|---|---|
| `crates/core` (`vit-core`) | Shared types: frames, shots, per-second records |
| `crates/video` (`vit-video`) | ffmpeg probing, cut detection, exact-frame sampling |
| `crates/detect` (`vit-detect`) | YOLO through ONNX Runtime (CoreML on Apple hardware), close-ups, the make classifier |
| `crates/events` (`vit-events`) | Activity gate and grouping of seconds into events |
| `crates/llm` (`vit-llm`) | Model client, event description, expansion to per-second rows |
| `crates/store` (`vit-store`) | SQLite knowledge base with full-text search |
| `crates/ask` (`vit-ask`) | Question answering over a stored timeline |
| `crates/find` (`vit-find`) | Finding the events that match a question with a decision model |
| `crates/score` (`vit-score`) | Scoring a timeline against a ground truth and fact list |
| `crates/pipeline` (`vit-pipeline`) | End-to-end processing of one video |
| `crates/server` (`vit-server`) | Web server and the browser UI (`ui/index.html`) |
| `crates/cli` (`vi-tracker`) | The binary |

The test videos and the detector model are not in git (size). `tests/fixtures/1_1080p_5001k.mp4` comes from
the Facebook video named in `HANDOFF.md` via `yt-dlp`; `2_1080p.mp4` was supplied separately.

## Measuring changes

`tests/fixtures/` holds a hand-written ground truth and a list of facts for each test video.
A fact is a keyword pattern that must appear in the description of given seconds.

```
vi-tracker process VIDEO --export run.jsonl && vi-tracker score --fixture 1 run.jsonl
vi-tracker bench tests/fixtures/1_1080p_5001k.mp4 --fixture 1 --runs 5
vi-tracker bench tests/fixtures/1_1080p_5001k.mp4 --fixture 1 --describe-model google/gemma-4-26b-a4b-it
```

`score` prints the share of facts found, the accuracy of timestamp, camera name and lighting,
how many active seconds the gate missed, and the facts not fully found. `bench` processes the
video several times without storing it and adds time per step and cost per run, then the
average, lowest and highest score. Results vary between runs (87% to 100% on the first video),
so compare averages of several runs, not single runs. For your own video, pass `--truth` and
`--facts` instead of `--fixture`.

Both also report a second figure, "details", when `tests/fixtures/<N>_details.json` exists (or
`--details FILE` is given): finer facts about each person and vehicle, such as clothing,
colours, carried items, vehicle type and make. A fact with `"mode": "none"` is the opposite
check: it is a hit only if nothing in its window matches, for details that cannot be seen in
the video (no number plate is legible in either test video) and so must not be reported.

## Development

```
cargo fmt && cargo clippy --all-targets -- -D warnings && cargo test
```
