# Collecting real clips for calibration

StrokeSight is tuned on a simulated rower. To trust it on real footage we need real side-view erg clips, ideally with PM5 data from the same piece. This is the recipe.

## What to film

- **Camera**: level with the seat, square to the erg, 3 to 4 m away, landscape, on a tripod or propped up. 30 fps is fine, 60 fps is better.
- **Framing**: the whole rower and the handle in frame at both the catch and the finish (head, hands, feet).
- **Length**: 20 to 60 seconds of steady rowing. Start recording before the first stroke; idle time at the start is fine.
- **Variety** helps more than volume: different body types and heights, rates from 18 to 32, clean rowers and beginners, both sides of the erg, a few awkward camera angles on purpose.

## PM5 data (optional but very useful)

Anything that records the PM5's per-stroke force curve works, as long as it can export one stroke per line (comma or space separated numbers) or a CSV with a force-curve column. A Concept2 Logbook stroke-data CSV (watts and stroke rate per stroke) is also useful, because it checks the video power estimate.

## Folder layout for the batch analyzer

```
clips/
  anna_r24.mp4
  anna_r24_pm5.csv        # optional, same name + _pm5.csv (or .pm5.csv / .pm5.txt)
  ben_r30.mov
  heights.csv             # optional: file,height_cm[,drag_factor]
```

`heights.csv`:

```
file,height_cm,drag_factor
anna_r24.mp4,172,115
ben_r30.mov,188,130
```

Then:

```bash
python -m strokesight clips/ --out runs/ --no-video
```

Each clip gets `runs/<name>/result.json`, and `runs/summary.csv` has one row per clip: tracking grade, score, rate, ratio, power, peak force, body angles, and, where PM5 data was supplied, `video_power_error_pct` and `video_peak_error_pct`. That summary is what we use to calibrate the energy-balance constant, the force prior and the scoring thresholds.

## What to look at first

1. Clips graded C or D: read the `quality.issues` in their result.json. If most are tracking problems, the filming guide needs work; if tracking looks fine but the grade is low, the checks need tuning.
2. `video_power_error_pct`: if it's consistently off in one direction, adjust `C_EB` in `analysis.py`.
3. Body angles that look wrong on the annotated video (drop `--no-video` for those clips).
