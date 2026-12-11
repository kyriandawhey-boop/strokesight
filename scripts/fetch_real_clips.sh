#!/usr/bin/env bash
# Download the free stock clips used to test StrokeSight on real erg footage.
#
# The clips are NOT stored in this repo: the Pexels and Mixkit licenses allow
# free use and editing, but not redistributing the files as they are. Fetch
# them yourself, then run:
#
#   ./scripts/fetch_real_clips.sh clips/real
#   python -m strokesight clips/real --out runs/real
#
# Sources and licenses (checked 2026-12-11):
#   Pexels  https://www.pexels.com/license/   (free to use, no attribution needed)
#   Mixkit  https://mixkit.co/license/#videoFree  (Mixkit Stock Video Free License)
set -euo pipefail
out="${1:-clips/real}"
mkdir -p "$out"

# name | url | camera view | page
clips=(
  "pexels_4920820|https://videos.pexels.com/video-files/4920820/4920820-hd_1280_720_50fps.mp4|side, slightly from the feet|https://www.pexels.com/video/a-man-working-out-in-the-gym-4920820/"
  "pexels_6547819|https://videos.pexels.com/video-files/6547819/6547819-hd_1280_720_24fps.mp4|side|https://www.pexels.com/video/man-doing-exercise-6547819/"
  "pexels_6388400|https://videos.pexels.com/video-files/6388400/6388400-hd_1280_720_25fps.mp4|three-quarter front, dark, moving camera|https://www.pexels.com/video/a-woman-using-a-rowing-machine-to-exercise-6388400/"
  "pexels_6388420|https://videos.pexels.com/video-files/6388420/6388420-hd_1280_720_25fps.mp4|three-quarter front, dark, moving camera|https://www.pexels.com/video/man-doing-rowing-workout-6388420/"
  "pexels_6388866|https://videos.pexels.com/video-files/6388866/6388866-hd_720_1280_25fps.mp4|three-quarter front, portrait, small|https://www.pexels.com/video/woman-exercising-on-rowing-machine-6388866/"
  "pexels_6390155|https://videos.pexels.com/video-files/6390155/6390155-hd_720_1280_25fps.mp4|three-quarter front, portrait|https://www.pexels.com/video/woman-exercising-in-rowing-machine-6390155/"
  "pexels_6547818|https://videos.pexels.com/video-files/6547818/6547818-hd_720_1280_24fps.mp4|three-quarter front, portrait|https://www.pexels.com/video/man-pulling-a-rowing-machine-6547818/"
  "pexels_6547816|https://videos.pexels.com/video-files/6547816/6547816-hd_720_1280_24fps.mp4|head on (hard negative)|https://www.pexels.com/video/man-doing-exercise-6547816/"
  "pexels_6389052|https://videos.pexels.com/video-files/6389052/6389052-hd_1280_720_25fps.mp4|close-up, legs cut off (hard negative)|https://www.pexels.com/video/woman-exercising-on-rowing-machine-6389052/"
  "mixkit_16300|https://assets.mixkit.co/videos/16300/16300-720.mp4|three-quarter front|https://mixkit.co/free-stock-video/woman-using-a-rowing-machine-16300/"
)

for row in "${clips[@]}"; do
  IFS='|' read -r name url view page <<<"$row"
  dest="$out/$name.mp4"
  if [[ -s "$dest" ]]; then echo "have  $name"; continue; fi
  echo "fetch $name ($view)"
  curl -fsSL --retry 3 -o "$dest" "$url"
done
echo "Done: $(ls "$out"/*.mp4 | wc -l) clips in $out"
