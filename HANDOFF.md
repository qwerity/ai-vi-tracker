# ai-vi-tracker — handoff

State as of 2026-11-12. `README.md` says how to build and run. This file covers what the
project is for, where its results live, what is weak and what is left.

## Goal

Understand what happens in each second of CCTV / webcam footage and store it as a knowledge
base that can be searched and asked questions. The target is recorded webcam streams, so the
cost per second of video must be low.

## What exists

A Rust workspace (`crates/`, see the crate table in `README.md`) with one binary,
`vi-tracker`, that serves a browser UI and has `process`, `ask` and `find` commands.

How a video is processed:

1. **Sampling frames** (ffmpeg): finds cuts and saves 5 frames per second at up to 1920 px.
2. **Detecting activity** (YOLO26s, local): a second is active if a person or moving vehicle
   is seen, or a large compact area of the picture changes. Active seconds are grouped into
   events of at most 20 seconds.
3. **Describing events** (Claude Haiku 5.5 through OpenRouter): one call per event with one
   frame per second. This is the only paid step.
4. **Building and saving the timeline** (local, SQLite with full-text search): one record
   per second; idle seconds are filled in for free.

Step 3 has two alternatives, chosen per video (`--describe-mode`, or the "Describe from" menu):
a short video clip of each event instead of frames, or the whole video as consecutive clips
with no detector step. Both use a model that accepts video (Muse Ember by default). Frames
is the default; see "Frames or video clips?" on the Investigations page for the comparison.

Questions about a processed video have two modes: **Ask** gives a written answer with time
ranges (the model is chosen on the Workflow & usage page); **Find** uses a decision model
(Clef-omni or Sage2) to list the matching events in under a second, without text.

## Where the results are

- **Investigations page** (`/#investigations`): what was tested and why each option was
  chosen. Fourteen entries: describer model, frame size, whole video against frames, taggers,
  local detector, naming objects locally, SAM 3.1, the activity gate, per-second against
  per-event calls, frames against video clips, cut detection, accuracy of the finished pipeline, the model that answers questions,
  and decision models for questions. The text is `crates/store/investigations.json`; it is
  copied into the database each time it is opened. To add or correct one, edit the file and
  rebuild.
- **Workflow & usage page** (`/#usage`): the steps with the models and settings in use, and
  the measured time and cost of every step and question, per video.

Current figures, for orientation: about 96% of expected facts on the first test video and
98% on the second, at $0.023 and $0.144 per run. A single run can land between 87% and 100%.

## Test videos and ground truth

| Fixture | What it is | Ground truth |
|---|---|---|
| `tests/fixtures/1_1080p_5001k.mp4` | Newport City Council fly-tipping video from Facebook (`yt-dlp`), 49 s: four incidents at one utility cabinet, one of them at night | `1_ground_truth.jsonl` (54 records), `1_facts.json` (21 facts) |
| `tests/fixtures/2_1080p.mp4` | Street camera compilation supplied by the user, 467 s, about 21 clips | `2_ground_truth.jsonl` (467 records, segment level), `2_facts.json` (44 facts) |

Only `1_360p_sd.mp4` is in git; the other videos are too large. The other `1_*.mp4` files are
lower-quality versions of the first video used for the frame-size test.

Both ground truths were written in a Claude Code session by viewing frames, not through an
API. They come from the same model family that is scored and the fact lists were adjusted
while reading model output, so the scores are not an independent measurement.

## Decisions made by the user

- Ground truth is written in a Claude Code session, not through an API.
- Every record describes the environment and flags the moment it changes and what changed.
- Licences were set aside when choosing the detector (Ultralytics YOLO is AGPL).
- The Meta key variable is named `META_API_KEY`.
- The model that answers questions is chosen in the UI, from the tested models only.
- The database keeps one run of each of the two test videos.

## Keys (`.env`, template in `.env.example`)

| Variable | Used for |
|---|---|
| `OPENROUTER_API_KEY` | describing events and written answers (required) |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_AUTH_TOKEN` | Find with Clef-omni |
| `SAGE_API_KEY` | Find with Sage2 |
| `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `XAI_API_KEY`, `OPENAI_API_KEY`, `META_API_KEY` | not used by the Rust program |

## Measuring and comparing

Everything is in the Rust binary; the earlier Python code was removed on 2026-11-12.

- `vi-tracker score --fixture N timeline.jsonl` scores an exported timeline against
  `tests/fixtures/N_ground_truth.jsonl` and `N_facts.json`. It was checked against the old
  Python scorer on both stored runs and gave identical results.
- `vi-tracker bench VIDEO --fixture N --runs K` processes a video K times without storing it
  and reports facts found, time per step and cost per run, plus the average and range. Add
  `--describe-model` to compare models.
- `vi-tracker ask` and `find` print time, tokens and cost, for comparing question models.

Not ported, because they were one-off experiments whose conclusions are on the Investigations
page: the detector benchmarks, the text-prompted detector tests, the tagger tests, whole-video
input, the scripts that generated the ground truth files, and the six-question model
comparison. The ground truth and fact files themselves are kept. They are in git history
before the removal if needed.

One step still needs Python: re-exporting `models/yolo26s.onnx` (command in `README.md`). The
file already exists.

## Known weak points

- **Cut detection does not generalise.** No threshold is right for both test videos; 0.3 is
  a compromise (see the Investigations page).
- **The gate keeps about 105 idle seconds on the street video**, mostly padding around events.
- **Run-to-run spread is about 13 points** on the first video, from the model's wording.
- **The detector step is the slowest part** (about 90 ms per frame, over half the total time).
- **Find sees only event summaries**, so it cannot find a detail a summary leaves out.
- **The overlay timestamp is only extrapolated in `DD/MM/YYYY HH:MM:SS` format.**
- **Privacy:** the footage shows identifiable people. Descriptions use appearance only; there
  is no face recognition.

## Not done

- Speed: describing each shot's events while later shots are still being checked (estimated
  30–40% less wall time); one ffmpeg process for cuts and frames; loading the detector while
  frames are sampled.
- Deleting a video or cancelling a run from the UI.
- Automated tests for the HTTP handlers and for the detector on real frames.
- Long, mostly idle footage has not been measured, so the saving from the gate on a normal
  camera is unknown.
- Not tested: Moondream (blocked), Jev itself (waitlist), Gemini's direct video API, SAM 3.1's
  video tracking mode (single frames were tested).
- The clip modes were run once each on the street video; three runs each are needed before
  changing the default mode.
- Larger refactors set aside during the cleanup reviews: the whole activity verdict in
  `vit-events`; typed per-second facts instead of notes in `environment_change`; gate and
  motion thresholds as options; moving `expand.rs` out of `vit-llm`; one detector session
  across videos; removing the write-only `shots` table.

## Things learned that are easy to trip over

- **The order of fields in the answer format matters.** `serde_json` must keep written order
  (`preserve_order`); when `left_behind` came before the per-second entries the model returned
  it empty for every event.
- The exported ONNX model is not the end-to-end variant: its output is `[1, 84, 42840]`, so
  score filtering and non-maximum suppression are done in `vit-detect`.
- `ort` 2.0.0-rc.15 needs an explicit environment and allows only one per process, so
  `vit-detect` creates it once and shares it. Before that fix a second video in the same
  process failed to load the detector.
- OpenRouter reports the cost of each call in `usage.cost`; that is what the usage page shows.
  Clef-omni and Sage2 costs are worked out from their listed input prices.
- Pixel-change motion detection fails on outdoor footage: wind in foliage changes more pixels
  than a distant person.
