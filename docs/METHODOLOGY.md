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

Unknowns: F_peak, peak, c, ω at the catch, t_take. They're fitted by bounded least squares (3 starting points) to the observed handle displacement up to where the handle starts to slow for the finish (the clutch disengages there). A weak Gaussian prior centres the shape on the reference template (peak 0.40 ± 0.12, c 2.85 ± 1.5, weighted so 2 mm of position error equals one prior SD), so the data must clearly demand a different shape before the estimate moves. Work = ∫F dx, power = work / stroke period, pace = 500·(2.8/P)^(1/3) s per 500 m (Concept2's formula).

On the simulated rower the fit recovers peak force within about 15–20%. The peak location is only weakly identifiable from 30 fps video, so the three force-shape metrics carry half weight and are labelled "est." in the UI.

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
