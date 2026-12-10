#!/usr/bin/env bash
# Builds vi-tracker and makes any missing model in models/ (see README.md).
#
# Usage: ./build.sh
#
# Models are not in git. A missing one is downloaded and exported to ONNX by a script in tools/,
# run with `uv`. A model is made only when its file is missing: delete it to make it again.
#   models/yolo26s.onnx                  detector (tools/export_detector.py)
#   models/siglip2-so400m-vision.onnx    make classifier (tools/export_make_classifier.py)
#   models/siglip2-makes.json            (written together with the make classifier)
set -euo pipefail

cd "$(dirname "$0")"

DETECTOR=models/yolo26s.onnx
CLASSIFIER=models/siglip2-so400m-vision.onnx
CLASSIFIER_LABELS=models/siglip2-makes.json

die() {
  echo "error: $*" >&2
  exit 1
}

have() {
  command -v "$1" >/dev/null 2>&1
}

require() {
  have "$1" || die "$1 not found on PATH. $2"
}

detector_ready() {
  [[ -s "$DETECTOR" ]]
}

# The labels file is written last, after the exported model is checked, so it marks a finished export.
classifier_ready() {
  [[ -s "$CLASSIFIER" && -s "$CLASSIFIER_LABELS" ]]
}

# Runs one export script in tools/ and checks that its files were written.
export_model() {
  local script=$1 ready=$2 what=$3
  require uv "Install uv from https://docs.astral.sh/uv/ to make the models"
  echo "==> Making $what"
  uv run "tools/$script"
  $ready || die "tools/$script did not write $what"
}

main() {
  require cargo "Install Rust from https://rustup.rs"
  have ffmpeg && have ffprobe || echo "warning: ffmpeg and ffprobe must be on PATH to run vi-tracker" >&2

  echo "==> Building vi-tracker"
  cargo build --release

  detector_ready || export_model export_detector.py detector_ready "$DETECTOR (downloads about 20 MB)"
  classifier_ready || export_model export_make_classifier.py classifier_ready \
    "$CLASSIFIER and $CLASSIFIER_LABELS (downloads about 4.5 GB)"

  echo "==> Done: ./target/release/vi-tracker"
}

main
