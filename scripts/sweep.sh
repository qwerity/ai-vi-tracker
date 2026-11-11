#!/bin/sh
# Run one model over several fixture/frame-size combinations in parallel.
# Each line of the list is: LABEL FIXTURE MAX_WIDTH
set -u
MODEL="$1"
while read -r label fixture width; do
  dir="out/sweep/$label"
  mkdir -p "$dir"
  (
    uv run --env-file .env vi-tracker describe "tests/fixtures/$fixture" --model "$MODEL" \
      --out "$dir" --max-width "$width" >"$dir/log.txt" 2>&1
    echo "$label exit=$?"
  ) &
done <<EOF
1080p_src_1280w 1_1080p_5001k.mp4 1280
720p_3651k 1_720p_3651k.mp4 1280
720p_1948k 1_720p_1948k.mp4 1280
540p_1416k 1_540p_1416k.mp4 960
540p_771k 1_540p_771k.mp4 960
360p_sd 1_360p_sd.mp4 640
EOF
wait
