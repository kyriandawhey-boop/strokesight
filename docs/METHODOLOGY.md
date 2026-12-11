# StrokeSight methodology

## 1. Pose tracking (`pose.py`)

MediaPipe Pose Landmarker (BlazePose, 33 landmarks, "full" model) runs twice per frame:

1. **Full frame**, VIDEO mode (temporal tracking), up to 2 people.
2. **Region of interest**: a padded square around the rower's last box, upsampled to 512 px, IMAGE mode. This recovers small joints (wrists, ankles) when the rower is small in the frame.

Each candidate gets `quality = mean confidence of the 12 rowing joints − 0.6 × (distance from last centre / frame diagonal)`, and the best one is kept. The continuity term stops a person walking past from stealing the track.

## 2. Cleaning and calibration (`geometry.py`)

**Side fusion.** In a side view left and right joints project almost on top of each other, and pose models often swap their labels from frame to frame. For each joint: if both sides are confident and within 0.35 × torso length of each other, take the confidence-weighted average; otherwise keep the one that continues the previous position.

**Glitch removal.** A Hampel filter (window ≈ ±0.12 s, 3 MAD) marks single-frame jumps as missing. Gaps are linearly interpolated, a short median filter removes leftovers, then a zero-phase 2nd-order Butterworth low-pass (6 Hz for body joints, 12 Hz for the wrists, which carry the timing).

**Camera tilt (roll).** The seat runs along the monorail, so the hip's trajectory is a line parallel to the rail. Its principal axis (PCA) gives the tilt angle, which is removed. It's only trusted when the path is clearly elongated (axis ratio ≥ 6) and the tilt is ≤ 10°; otherwise the camera is assumed level and the report says so.

**Off-square camera (yaw).** Horizontal lengths shrink by cos(yaw); vertical ones don't. The shank is near vertical at the catch and the thigh near horizontal at the finish, and the two segments are almost the same length (0.245 vs 0.246 of height, Winter). So `x_correction = (thigh length when horizontal / shank length when vertical) / (0.245/0.246)`, clipped to 0.6–1.0.

**Scale.** Metres per pixel = (segment ratio × rower height) / (90th-percentile pixel length), using the median of shank and thigh. 90th percentile because a segment can look shorter than it is (foreshortening) but rarely longer. A reference length on the erg can be used instead (API option).

**Frame.** Origin at the median ankle position; +x toward the flywheel, +y up.

## 3. Strokes and phases (`analysis.py`)

- Stroke period from the autocorrelation of the seat track (searched over 16–60 spm).
- Seat front-stops (peaks of seat x) mark each cycle; the **catch** is the handle's most forward point within ±18% of a period of that; the **finish** is the handle's rearmost point before the next catch.
- **Drive** = catch → finish; **recovery** = finish → next catch. Strokes with implausible timings or < 0.4 m of handle travel are dropped.

Per stroke we compute: rate, drive/recovery time, ratio, handle travel, seat travel; trunk angle from vertical at catch and finish; shin angle at the catch; knee and elbow angles; the split of handle travel into **legs** (seat travel), **trunk** (shoulder relative to hip) and **arms** (handle relative to shoulder), which add up exactly to the handle travel; the time (% of drive) at which each segment's speed peaks; when the elbows first bend (seat travel already done at that moment); "shooting the slide" (seat travel minus shoulder travel over the first 30% of the drive); catch slip (time to reach 75% of peak handle speed); and on the recovery, how much of the slide is already used when the hands pass back over the knees.

**Typical stroke.** Strokes more than 3.5 robust SDs (MAD) from the median rate, length or drive time, or whose handle-speed profile correlates < 0.9 with the median, are excluded (never more than half). Curves are resampled to 0–100% and averaged; metrics use the median.

## 4. Force curve (`forcefit.py`)

Differentiating video positions twice doesn't work: the flywheel's inertia reflected to the handle is I/r² ≈ 0.1001 / 0.0175² ≈ 330 kg, so a few millimetres of wrist jitter turn into hundreds of newtons. Instead we solve the inverse problem on the averaged drive, in the position domain.

Forward model (air-braked erg, Concept2 constants: I = 0.1001 kg·m², effective sprocket radius r = 0.0175 m, drag k = drag factor × 10⁻⁶ N·m·s²):

- **Take-up**: for `t_take` seconds after the catch the handle accelerates (sine ramp) up to the flywheel's surface speed; the flywheel decays freely, `I dω/dt = −kω²`.
- **Loaded drive**: `I dω/dt = F(s)·r − kω²`, handle speed `v = ωr`, where `s` is normalised handle position.
- `F(s) = F_peak · shape(s; peak, concentration)` with `shape = (s+0.02)^(peak·c) (1−s+0.01)^((1−peak)·c)` normalised to 1.

Unknowns: F_peak, peak, c, ω at the catch, t_take. They're fitted by bounded least squares (3 starting points) to the observed handle displacement up to where the handle starts to slow for the finish (the clutch disengages there). A Gaussian prior centres the shape on the reference template (peak 0.40 ± 0.12, c 2.85 ± 1.5). Its weight starts at "2 mm of position error equals one prior SD", and if the first fit leaves more residual than that, the fit is redone with the prior scaled to twice the actual residual (empirical Bayes). Noisy tracks therefore lean on the template instead of chasing noise.

**Averaging the drives.** Each stroke's handle displacement is normalised to its own length (0 at the catch, 1 at the finish) and resampled to a common grid. Samples where the hands weren't actually tracked (gap-filled by interpolation, plus one frame either side) are left out, and the typical drive is the mean of the tracked samples at each point. Gaps land at different phases in different strokes, so the whole drive stays covered without the straight-line gap fills that would look like changes of handle speed.

**Magnitude from an energy balance.** The fit leans on handle acceleration, which is the noisiest thing video gives. So the size of the curve comes from a second, more robust route: at steady state the work per stroke equals what air drag takes out of the flywheel, P = k·ω̄³, and the cycle-mean flywheel speed is ω̄ ≈ C·v_peak / r, where v_peak is the peak handle speed (one derivative, taken as the max of a 0.2 s Savitzky–Golay fit so single-frame wobble doesn't inflate it). C = 0.89 ± 0.02 across stroke rates 14–48 and peak forces 180–850 N in the simulator, about ±7% in power. The fitted curve is scaled to that power; the fit itself only sets the shape. If the two disagree by more than 30–40%, the force quality is downgraded. Power = k·ω̄³, pace = 500·(2.8/P)^(1/3) s per 500 m (Concept2's formula).

On the simulated rower, across the 15 detector-failure scenarios in `python -m strokesight.stress`, peak force lands within about 10% of the true value (worst case +10%) and power within about 10%. The peak location is only weakly identifiable from 30 fps video, so the three force-shape metrics carry half weight and are labelled "est." in the UI, or "PM5" when real data is attached.

## 4b. Robustness to real detector failures (`degrade.py`, `stress.py`)

Real pose output on erg footage fails in a few recurring ways, and `degrade.py` reproduces each on the simulated rower: keypoint jitter, left/right label swaps, hands lost over the knees, lost frames, a bystander stealing the detection ("ghosts"), an idle lead-in, clips cut mid-stroke, a rower facing left, a camera 30° off square, 25 and 60 fps, a rower small in the frame, short clips, and all of these at once. `python -m strokesight.stress` prints how far each headline metric moves from the clean run, plus the simulator's true force and power. Defences that came out of it:

- **Ghost rejection** (`geometry._reject_ghosts`): the rower's centre moves smoothly, so a frame whose skeleton centre sits more than 0.9 torso lengths from the rolling 0.8 s median belongs to someone else and is blanked before cleaning.
- **Gap-aware typical drive** (above).
- **Outlier scoring that never resets**: each stroke gets an anomaly score (robust z on rate, length and drive time with a 3%-of-median floor on the spread, a penalty for an odd handle-speed curve, and a large penalty if the catch or finish fell inside a hand-tracking gap longer than 0.1 s). At least half the strokes, the most typical ones, are always kept. The old rule reset everything to "keep" when more than half were flagged, which let bad strokes back in.

## 4c. Capture quality (`quality.py`)

Every result carries a tracking grade (A to D) with per-joint coverage, so the rower knows how far to trust the numbers. It checks the share of frames with a detection, hand and leg coverage, the rower's size in the frame, limbs leaving the frame, frame rate, camera tilt and off-square angle, stroke count and the share of strokes dropped as outliers. Each problem comes with a concrete fix for next time ("film from the handle side at handle height", "move the camera to 3–4 m", ...).

## 4d. PM5 data (`pm5.py`)

Rowers can attach PM5 data from the same piece. Accepted: one force curve per line (PM5 force-curve values in lbf, or newtons), a CSV with a force-curve column, or a Concept2 Logbook stroke-data CSV (watts and rate, no curves). Curves are outlier-filtered and averaged like the video strokes, then (a) replace the video estimate for peak position, fullness and match-to-ideal, (b) are drawn next to the video estimate, and (c) produce `video_peak_error_pct` / `video_power_error_pct`. Those error columns, collected over real clips with `python -m strokesight <folder>`, are how C, the prior and the thresholds get calibrated.

## 5. The ideal stroke and scoring (`reference.py`, `scoring.py`)

Each metric has an ideal band `[lo, hi]` and a tolerance. Inside the band scores 100; outside, `100·exp(−2.5·(d/tol)²)`, where d is the distance to the nearest edge (½ tol ≈ 54, 1 tol ≈ 8).

| Area (weight) | Metrics and targets |
|---|---|
| Power application (20%) | catch slip ≤ 170 ms; peak force at 32–48% of drive; avg/peak 52–68%; correlation with template ≥ 0.94 |
| Sequencing (25%) | segment speed peaks: legs 15–45%, trunk 40–75%, arms 65–95% of drive; elbows still straight until ≥ 65% of slide; shooting the slide ≤ 12%; travel share legs 38–55%, trunk 20–36%, arms 18–32% |
| Catch (15%) | trunk 18–32° forward; shin −6 to +8° from vertical |
| Finish (10%) | layback 8–22°; elbows drawn to 35–100° |
| Rhythm (15%) | recovery:drive ratio band that depends on rate (2.0 ± 0.25 at 22 spm down to 1.2 ± 0.25 at 38 spm); hands past knees before ≤ 15% of slide is used |
| Consistency (15%) | CV of stroke length ≤ 3%, drive time ≤ 5%, peak handle speed ≤ 4% |

Category score = weighted mean pulled 35% of the way toward its worst metric; overall = weighted mean of categories pulled 20% toward the worst category. That way one big fault isn't averaged away. Coaching cues are ranked by points lost (`(100 − score) × metric weight × category weight`); the top three become priorities, each with a drill.

## Sources

- V. Kleshnev, *Rowing Biomechanics Newsletter* (2001/12): average/maximum force ratio ranges (≈ 40–62%), classical vs simultaneous styles and their curve shapes.
- Concept2, "Working with the Force Curve" / "Improving your rows with the force curve": a smooth, broad arch with no sharp peaks or wobbles.
- RowPerfect, "What % of the stroke is legs, back or arms": Kleshnev 46/31/23% (water), Hoefsloot erg 44/29/27%.
- Journal of Sports Science and Medicine 10:267 (2011), static vs dynamic erg force profiles and stroke ratio.
- D. A. Winter, *Biomechanics and Motor Control of Human Movement*: segment length ratios.
- A. Dudhia, "The Physics of Ergometers": flywheel + drag model; Concept2's drag factor definition.
- RowingInMotion docs, "Typical stroke analysis": stroke normalisation and outlier-filtered averaging.
