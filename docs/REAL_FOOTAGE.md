# First test on real erg footage (2026-12-11)

Until now StrokeSight had only seen a simulated rower. This is the first run on real video: 10 free stock clips of people on indoor rowers, from Pexels and Mixkit. None of them come with PM5 data, so this checks tracking, timing and body angles, not force accuracy.

Get the same clips with `./scripts/fetch_real_clips.sh clips/real`, then run `python -m strokesight clips/real --out runs/real`. The video files aren't in the repo because the stock licenses don't allow passing the files on as they are.

## What the clips are like

Stock footage is shot to look good, not to be analysed, so most of it breaks the filming rules on purpose:

| Clip | Camera | Notes |
|---|---|---|
| pexels_4920820 | side on (about 15° toward the feet) | Concept2, 50 fps, slow dolly move, 12 s |
| pexels_6547819 | side on | 24 fps, steady, 10 s, fast rate (about 39 spm) |
| mixkit_16300 | three-quarter front | 25 fps, 15 s |
| pexels_6388400, 6388420 | three-quarter front, wide | dark, moving camera, rower small |
| pexels_6388866, 6390155, 6547818 | three-quarter front, portrait | |
| pexels_6547816 | head on | hard negative |
| pexels_6389052 | close-up, legs out of frame | hard negative |

Only 2 of the 10 are real side views. That was the best available from the free sites the environment can reach: almost all free rowing-machine footage is shot from the front or at an angle.

## What worked

- **Pose tracking holds up on real people.** MediaPipe found the rower in 100% of frames in every clip, including dark and portrait ones. The left/right fusing and spike rejection kept the skeleton on the body.
- **The two side views give believable numbers.** Stroke rate, drive/recovery timing and trunk angles match what you see in the video. 4920820: 21 spm, catch +20°, finish -18°, grade A. 6547819: 39 spm, rushed drive, trunk stays upright to slightly back at the catch (which is what the rower actually does), grade B.
- **The existing foreshortening check measured the angled shots correctly** (43° to 53° off square).
- **The head-on clip fails cleanly** with "no complete strokes" and filming tips, instead of making up numbers.

## What broke, and the fixes in this round

1. **Angled shots were graded A/B and produced garbage.** Three-quarter front clips got tracking grade A or B because every joint was tracked cleanly, but the body angles were nonsense (for example a catch angle of -42°, a ratio of 2.9, and a peak force of 1,160 N). Clean keypoints from the wrong viewpoint still give wrong numbers.
   *Fix:* a new camera-angle check (`estimate_view_angle` in `geometry.py`) that measures how far apart the two shoulders and the two hips appear. In a side view they overlap; turned toward the front, they separate by about sin(angle) times body width. On these clips it splits cleanly: side views 12° to 15°, angled views 44° to 53°, head on about 60°. It also works when the legs never reach horizontal/vertical, which the old check needs. Anything past 35° gets a high-severity "This isn't a side view" issue and a grade no better than C, and past 40° a D. `quality.view_angle_deg` and `quality.side_view` are in the result, and `view_angle_deg` is a new column in `summary.csv`.

2. **A moving camera corrupted positions and stroke detection.** Several clips have a slow dolly or hand-held drift. Positions were measured in image pixels against a fixed origin, so camera motion leaked straight into seat and handle travel. In a simulated pan the stroke rate halved (27 to 13.5 spm) and peak force nearly doubled.
   *Fix:* the feet are strapped to the footplate, so slow drift of the ankle means the camera moved. A running median over about two strokes separates that drift from the normal per-stroke ankle wobble, and positions are then measured relative to it. It only kicks in when the drift is bigger than about 12% of torso length, so a steady clip (6547819) isn't touched. On the simulated pan, rate, length, force and power come back to within tolerance of the still camera. On real clips it found 9 strokes instead of 3 in 6388866 (the rate went from an impossible 12 to 23 spm), and 10 instead of 7 in 6388400.

New stress scenario `camera-pan` and tests for both fixes are in `tests/test_robustness.py`.

## Still open

- **No force or power check yet.** The stock clips have no PM5 data, and the actors are clearly paddling lightly (the video estimate is about 40 to 50 W). Real calibration still needs clips filmed with a PM5 force-curve export, as in [COLLECTING_CLIPS.md](COLLECTING_CLIPS.md).
- **Short clips.** Stock clips are 10 to 15 s, so only 3 to 5 strokes each. The typical-stroke averaging wants 8 or more.
- **Angled views are flagged, not fixed.** Correcting a three-quarter view properly would need 3D pose or a calibration step. For now the app tells the rower to refilm from the side.
- **Camera zoom isn't compensated**, only pans and drift.
