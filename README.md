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
```

Options for every command: `--data-dir` (default `data`), `--detector`, `--describe-model`
and `--ask-model` (default `anthropic/claude-haiku-5.5`), `--api-key-name`, `--env-file`.

## Detector model

`models/yolo26s.onnx` is exported once from the Ultralytics weights with a fixed 1920x1088 input:

```
uv run --group cv python -c "from ultralytics import YOLO; YOLO('yolo26s.pt').export(format='onnx', imgsz=[1088, 1920], opset=17, simplify=True)"
mv yolo26s.onnx models/
```

## Layout

| Crate | Role |
|---|---|
| `crates/core` (`vit-core`) | Shared types: frames, shots, per-second records |
| `crates/video` (`vit-video`) | ffmpeg probing, cut detection, exact-frame sampling |
| `crates/detect` (`vit-detect`) | YOLO through ONNX Runtime (CoreML on Apple hardware) |
| `crates/events` (`vit-events`) | Activity gate and grouping of seconds into events |
| `crates/llm` (`vit-llm`) | Model client, event description, expansion to per-second rows |
| `crates/store` (`vit-store`) | SQLite knowledge base with full-text search |
| `crates/ask` (`vit-ask`) | Question answering over a stored timeline |
| `crates/find` (`vit-find`) | Finding the events that match a question with a decision model |
| `crates/pipeline` (`vit-pipeline`) | End-to-end processing of one video |
| `crates/server` (`vit-server`) | Web server and the browser UI (`ui/index.html`) |
| `crates/cli` (`vi-tracker`) | The binary |

The test videos and the detector model are not in git (size). `tests/fixtures/1_*.mp4` come from
the Facebook video named in `HANDOFF.md` via `yt-dlp`; `2_1080p.mp4` was supplied separately.
Score an exported timeline with `uv run python scripts/score_runs.py 1 timeline.jsonl`.

`src/vi_tracker`, `tests/` and `scripts/` hold the Python reference implementation, the scorer,
the ground truth and the model benchmarks. See `HANDOFF.md` for measurements and history.

## Development

```
cargo fmt && cargo clippy --all-targets -- -D warnings && cargo test
```
