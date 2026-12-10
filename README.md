# StrokeSight

AI rowing stroke analysis from a side-view video of someone on an erg. Upload a clip and get:

- an annotated video (skeleton, handle path, drive and recovery phases, live angles)
- your **typical stroke** (outlier-filtered average, in the spirit of RowingInMotion's typical-stroke analysis)
- an **estimated force curve** from an erg physics model, compared with the ideal curve
- phase timing, stroke rate, recovery:drive ratio, stroke length, est. power and pace
- legs → back → arms **sequencing**, body angles at catch and finish
- a 0 to 100 score across six areas, your top three fixes, and a drill for each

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
app/main.py      FastAPI server (upload, job progress, results, video)
web/             the website (no build step, no external JS)
tests/
```

## Honest limits (MVP)

- **Not yet validated on real erg footage.** Everything is tested end to end on the simulated rower, and MediaPipe runs on rendered video, but accuracy on real clips needs a batch of real videos (ideally with PM5 force curves alongside) to tune thresholds.
- **Force curve is an estimate.** 30 fps video can pin down peak force, work and power reasonably well, but fine detail of the curve shape isn't observable, so the fitted curve is deliberately smooth. The force-shape metrics carry less weight in the score for that reason.
- Single rower, side view, air-braked erg (Concept2-style constants). Slides and dynamic ergs aren't modelled.
- Jobs are processed one at a time in memory; fine for a demo, not for many users.

## Next steps

1. Collect 20 to 50 real side-view clips (various body types, cameras, rates), plus PM5 force-curve exports, and calibrate thresholds and the force model against them.
2. Import PM5 / ErgData force curves to overlay real force on the video analysis.
3. Track the handle directly (small detector) instead of the wrists, for cleaner timing.
4. Accounts, session history and progress over time; coach sharing.
5. On-the-water mode (boat speed from video is a much harder problem).
