# StrokeSight

AI rowing stroke analysis from a side-view video of someone on an erg. Upload a clip and get:

- an annotated video (skeleton, handle path, drive and recovery phases, live angles)
- your **typical stroke** (outlier-filtered average, in the spirit of RowingInMotion's typical-stroke analysis)
- an **estimated force curve** from an erg physics model, compared with the ideal curve
- phase timing, stroke rate, recovery:drive ratio, stroke length, est. power and pace
- legs → back → arms **sequencing**, body angles at catch and finish
- a 0 to 100 score across six areas, your top three fixes, and a drill for each
- a **tracking grade** (A to D) that says how far to trust the numbers, with filming tips for next time
- optional **PM5 force data**: attach your real force curves (or a Concept2 Logbook stroke CSV) and see them next to the video estimate; the real curve then drives the score
- a history of your recent analyses in the browser, with a score trend, plus shareable report links and print/PDF

There's also a built-in demo (a simulated rower, with a clean preset and a "common faults" preset), so the site works without a video.

## Run it

```bash
./run.sh            # creates .venv, installs deps, downloads the pose model, serves on :8000
# or
docker build -t strokesight . && docker run -p 8000:8000 strokesight
```

Then open http://localhost:8000. `/?demo=good` or `/?demo=needs-work` runs a demo straight away.

Needs Python 3.10+ and ffmpeg (for browser-friendly H.264 output; falls back to OpenCV's mp4v otherwise). On a headless Linux box MediaPipe needs `libegl1 libgles2 libgl1`.

Tests run on the simulated rower, so they need no video: `pip install -r requirements-dev.txt && pytest`.

## Command line and batch analysis

```bash
python -m strokesight clip.mp4 --height 183 --drag 120          # one clip
python -m strokesight clip.mp4 --pm5 clip_forcecurves.csv        # with PM5 data
python -m strokesight clips/ --out runs/ --no-video              # a whole folder -> runs/summary.csv
```

For a folder, PM5 files named `<clip>_pm5.csv` are picked up automatically and per-clip heights can go in `heights.csv`. See [docs/COLLECTING_CLIPS.md](docs/COLLECTING_CLIPS.md) for how to film and organise clips for calibration. Results from the first test on real stock footage, and how to re-run it (`scripts/fetch_real_clips.sh`), are in [docs/REAL_FOOTAGE.md](docs/REAL_FOOTAGE.md).

## Stress test

```bash
python -m strokesight.stress
```

Runs the analysis on the simulated rower under 15 realistic pose-detector failure modes (hands lost over the knees, lost frames, a bystander stealing the detection, left/right swaps, odd camera angles, 25/60 fps, small in frame, short clips, all at once) and prints how far each headline metric moves, plus the simulator's true force and power.

## How it works (short version)

| Step | Football pipeline idea | Rowing version here |
|---|---|---|
| Detection | Detector at two resolutions + NMS | MediaPipe Pose on the full frame **and** an upsampled crop around the rower; best candidate per frame wins, with a continuity bonus. Left/right labels are fused because pose models swap them in side views. |
| Perspective | Vanishing point from yard lines | The seat runs along the rail, so the hip's path gives the rail direction (camera tilt). Thigh-vs-shank apparent length gives the camera's off-square angle (horizontal foreshortening). |
| Coordinates | Homography to field yards | Pixels → metres along the rail, scaled from rower height using anthropometric segment ratios (Winter). Origin at the feet, +x toward the flywheel. |
| Tracking | Ball class + trajectory | Handle = wrists; seat = hip. Stroke cycles are found on the seat (stable), then catch/finish refined on the handle. |
| Model | Bayesian ensemble | Force curve fitted by least squares to the handle path through a flywheel + air-drag + one-way-clutch model, with a weak Bayesian prior centred on the ideal shape. |

Full details, formulas and sources: [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Project layout

```
strokesight/
  pose.py        two-pass MediaPipe pose tracking
  geometry.py    side fusion, cleaning, rail/tilt/perspective calibration, metres
  analysis.py    stroke segmentation, per-stroke metrics, typical stroke
  forcefit.py    erg physics model + force-curve fit
  reference.py   the ideal stroke model (all target ranges + sources)
  scoring.py     scoring, coaching cues and drills
  render.py      annotated video
  synthetic.py   simulated rower (tests + demo)
  pipeline.py    end to end
  quality.py     capture-quality grade and filming tips
  pm5.py         PM5 force-curve / Concept2 stroke-data import and comparison
  degrade.py     realistic pose-detector failure modes (for the stress test)
  stress.py      robustness report across failure scenarios
  __main__.py    command line / batch analyzer
app/main.py      FastAPI server (upload, job progress, results, video, PM5 attach)
web/             the website (no build step, no external JS)
tests/
```

## Honest limits (MVP)

- **Not yet validated on real erg footage.** Everything is tested end to end on the simulated rower, and MediaPipe runs on rendered video, but accuracy on real clips needs a batch of real videos (ideally with PM5 force curves alongside) to tune thresholds.
- **Force curve is an estimate.** Power comes from a flywheel energy balance (about ±10% in simulation, even with bad tracking) and peak force from the fitted shape (about ±10–20%). Fine detail of the curve shape isn't observable at 30 fps, so the fitted curve is deliberately smooth and the force-shape metrics carry less weight in the score. Attach PM5 data for the real curve.
- Single rower, side view, air-braked erg (Concept2-style constants). Slides and dynamic ergs aren't modelled.
- Jobs are processed one at a time in memory; fine for a demo, not for many users.

## Next steps

1. Collect 20 to 50 real side-view clips (various body types, cameras, rates), plus PM5 force-curve exports, run the batch analyzer and calibrate the energy-balance constant, force prior and thresholds against them.
2. Read PM5 force curves live over Bluetooth instead of from a file.
3. Track the handle directly (small detector) instead of the wrists, for cleaner timing.
4. Accounts, session history and progress over time; coach sharing.
5. On-the-water mode (boat speed from video is a much harder problem).
