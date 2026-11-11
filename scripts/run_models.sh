#!/bin/sh
# Run describer candidates on one fixture in parallel, each in its own output folder.
# Usage: run_models.sh OUT_ROOT VIDEO "EXTRA ARGS" model...
set -u
ROOT="$1"; VIDEO="$2"; EXTRA="$3"
shift 3
for model in "$@"; do
  dir="$ROOT/$(echo "$model" | tr / _)"
  mkdir -p "$dir"
  (
    uv run --env-file .env vi-tracker describe "$VIDEO" --model "$model" --out "$dir" $EXTRA >"$dir/log.txt" 2>&1
    echo "$model exit=$?"
  ) &
done
wait
