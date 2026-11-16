# vi-tracker

Turns CCTV / webcam video into a per-second timeline stored in SQLite, and answers questions
about it. Rust only. `README.md` covers usage; `HANDOFF.md` covers state, weak points and
what is left.

## Commands

```
cargo build --release
cargo fmt && cargo clippy --all-targets -- -D warnings && cargo test   # required before finishing any change
./target/release/vi-tracker serve --address 127.0.0.1:8765             # web UI
./target/release/vi-tracker bench tests/fixtures/1_1080p_5001k.mp4 --fixture 1 --runs 3
./target/release/vi-tracker score --fixture 1 run.jsonl
```

The toolchain is pinned in `rust-toolchain.toml`. The server embeds `crates/server/ui/index.html`
and `crates/store/investigations.json` at build time: rebuild and restart it to see changes.

## Layout

One crate per stage, in pipeline order: `video` (ffmpeg sampling, cuts) → `detect` (YOLO via
ONNX Runtime) → `events` (activity gate, grouping) → `llm` (model client, event description)
→ `store` (SQLite, usage, settings, investigations) → `pipeline` (runs it all). On top:
`ask` (written answers), `find` (decision models), `score` (ground-truth scoring), `server`
(axum API and the single-file UI), `cli` (the `vi-tracker` binary). Shared types are in `core`.

## Conventions

- Library crates use `thiserror` enums; only `cli` uses `anyhow`. No `unwrap()` (denied by
  lint); `expect` only in tests. `unsafe` is forbidden.
- Dependencies are declared once in the workspace `Cargo.toml` with `default-features = false`.
- Public items have doc comments. Comments explain why, not what.
- Blocking work (ffmpeg, detector, SQLite) runs in `spawn_blocking`, never on the async runtime.
- The UI is plain HTML, CSS and JavaScript in one file: no framework, no build step, no
  browser dialogs. Check UI changes in a browser, not only by building.
- New user-visible text is plain English; numbers shown to the user come from measurements.

## Measuring a change

Any change to the prompt, the gate, sampling or a model must be measured with `bench` on both
fixtures before and after. Scores vary by up to 13 points between runs of the same build, so
compare averages of at least three runs, never single runs. Record what was tested and what
was chosen as an entry in `crates/store/investigations.json` (question, tested, decision,
why, tables, notes); that file is the project's decision log and is shown in the UI.

## Things that are easy to break

- The order of fields in a JSON schema sent to a model is the order the model fills them;
  `serde_json` has `preserve_order` on for that reason. Keep `seconds` before `left_behind`.
- ONNX Runtime allows one environment per process; `vit-detect` creates it once.
- Model cost comes from `usage.cost` in the OpenRouter reply; decision-model cost is worked
  out from listed prices in `vit-find`.
- The frame prompt (`EVENT_PROMPT`), the clip prompt (`CLIP_PROMPT`) and the details prompt
  (`DETAIL_PROMPT`) are separate on purpose: changing one must not change the others'
  measured results.
- A video's work folder is `data/videos/<id>`; `bench` uses `data/bench` and removes it.

## Not in git

`.env` (API keys: never print or log their values), `data/`, `target/`, the detector model
`models/yolo26s.onnx`, and the test videos except `tests/fixtures/1_360p_sd.mp4`. The ground
truth and fact files in `tests/fixtures/` are in git and are what `score` and `bench` use.
