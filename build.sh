#!/usr/bin/env bash
# Builds vi-tracker, makes any missing model in models/ (see README.md) and puts what the
# server runs from in dist/, which ecosystem.config.cjs starts:
#   dist/vi-tracker     the program, with the web interface built in
#   dist/models/        the models, hard-linked to models/ so they take no extra space
#   dist/data, dist/.env links to data/ and .env in the project folder, so rebuilding dist/
#                       never touches videos, the database or API keys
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
DIST=dist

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

# Writes a temporary file with `how` (cp or "ln -f") and renames it, so a server running from
# dist/ keeps its old file.
replace_file() {
  local how=$1 from=$2 to=$3
  $how "$from" "$to.tmp"
  mv -f "$to.tmp" "$to"
}

# Links a project-folder path into dist/ unless dist/ already has something there.
link_into_dist() {
  local name=$1
  [[ -e "$DIST/$name" || -L "$DIST/$name" ]] || ln -s "../$name" "$DIST/$name"
}

assemble_dist() {
  echo "==> Putting the program and models in $DIST/"
  mkdir -p "$DIST/models" data
  # Copied, not linked: the next cargo build may rewrite its own file in place.
  replace_file cp target/release/vi-tracker "$DIST/vi-tracker"
  local model
  for model in "$DETECTOR" "$CLASSIFIER" "$CLASSIFIER_LABELS"; do
    replace_file "ln -f" "$model" "$DIST/$model"
  done
  link_into_dist data
  [[ -e .env ]] || echo "warning: no .env in the project folder: set OPENROUTER_API_KEY there or in the environment" >&2
  link_into_dist .env
}

main() {
  require cargo "Install Rust from https://rustup.rs"
  have ffmpeg && have ffprobe || echo "warning: ffmpeg and ffprobe must be on PATH to run vi-tracker" >&2

  echo "==> Building vi-tracker"
  cargo build --release

  detector_ready || export_model export_detector.py detector_ready "$DETECTOR (downloads about 20 MB)"
  classifier_ready || export_model export_make_classifier.py classifier_ready \
    "$CLASSIFIER and $CLASSIFIER_LABELS (downloads about 4.5 GB)"

  assemble_dist

  echo "==> Done: $DIST/vi-tracker (start it with: pm2 start ecosystem.config.cjs)"
}

main
