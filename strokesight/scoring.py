"""Compare a typical stroke with the reference model; score it and coach it."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .reference import IDEAL, SCORE_WEIGHTS, Band, ReferenceModel

CATEGORY_LABELS = {
    "force_curve": "Power application",
    "sequencing": "Sequencing",
    "catch": "Catch position",
    "finish": "Finish position",
    "rhythm": "Rhythm & ratio",
    "consistency": "Consistency",
}


@dataclass(frozen=True)
class MetricSpec:
    key: str
    label: str
    category: str
    band_attr: str
    weight: float
    low_cue: str          # value below the ideal range
    high_cue: str         # value above the ideal range
    drill: str
    fmt: str = "{:.0f}"


SPECS: list[MetricSpec] = [
    # Force curve
    MetricSpec("catch_slip_ms", "Catch pick-up (slip)", "force_curve", "catch_slip_ms", 1.4,
               "", "You're slow to pick up the handle after the catch. There's slack before the load comes on, so you lose length.",
               "Catch-and-hold drill: from the catch position, take 5 short, sharp 'quarter-slide' strokes focusing on loading the handle the instant the legs move.", "{:.0f}"),
    MetricSpec("peak_position_pct", "Peak force position (est.)", "force_curve", "peak_position_pct", 0.5,
               "Your force peaks very early, then fades. You hit the catch hard but don't carry the pressure through the middle of the drive.",
               "Your force peaks late. The front of the stroke is soft, so you're building pressure too slowly off the catch.",
               "Pause drill at half-slide: row with a 1-second pause at half slide, then focus on hanging your weight off the handle as the legs push."),
    MetricSpec("force_ratio_pct", "Curve fullness (est.)", "force_curve", "force_ratio_pct", 0.5,
               "Your curve is spiky and triangular. Hold pressure longer so the curve gets fuller and flatter on top.",
               "Your curve is very flat, which can mean you're holding back peak effort.",
               "Legs-only and legs+body strokes at low rate, aiming for a smooth 'hill' on the PM5 force curve."),
    MetricSpec("curve_similarity", "Match to ideal curve (est.)", "force_curve", "curve_similarity", 0.5,
               "The overall shape of your force curve is off from the ideal single broad arch.",
               "", "Watch the force curve screen live and row 10 strokes trying to draw the same smooth arch every time."),
    # Sequencing
    MetricSpec("legs_peak_pct", "Leg drive timing", "sequencing", "legs_peak_pct", 0.7,
               "", "Your legs reach top speed late in the drive. Start the stroke with the legs, not the back.",
               "Legs-only rowing: arms long, body locked at 1 o'clock, push with the legs only."),
    MetricSpec("trunk_peak_pct", "Back swing timing", "sequencing", "trunk_peak_pct", 0.7,
               "Your back opens too early, at the same time as the legs. Let the legs lead.",
               "Your back swing comes very late, almost after the legs are done.",
               "Legs+body drill: arms stay straight, open the back as the legs finish their push."),
    MetricSpec("arms_peak_pct", "Arm draw timing", "sequencing", "arms_peak_pct", 0.7,
               "Your arms are pulling too early in the drive.", "",
               "Pick drill: arms only, then arms+body, then half slide, then full slide."),
    MetricSpec("arm_break_seat_pct", "Elbows long until legs are down", "sequencing", "arm_break_seat_pct", 1.0,
               "Your elbows bend before the legs have finished. Keep the arms long like ropes until the legs are mostly down.",
               "", "Straight-arm rowing: 10 strokes with the arms locked straight to feel the legs and back connect to the handle."),
    MetricSpec("shoot_slide_pct", "Shooting the slide", "sequencing", "shoot_slide_pct", 1.0,
               "", "Your seat moves before the handle does ('shooting the slide'). Your legs push, but the power isn't reaching the handle.",
               "Hang drill: at the catch, feel your body weight suspended between the handle and the footplate before you push."),
    MetricSpec("legs_share_pct", "Leg contribution", "sequencing", "legs_share_pct", 0.6,
               "Your legs make too small a share of the stroke length. Use more of the slide.",
               "Almost all of your stroke comes from the legs. You're missing body swing and arm finish.",
               "Full-slide reach: start each catch with shins vertical, then push."),
    MetricSpec("trunk_share_pct", "Back contribution", "sequencing", "trunk_share_pct", 0.6,
               "Not enough body swing. Swing from about 1 o'clock to 11 o'clock.",
               "You're swinging the back too much. That's often over-reaching or laying back too far.",
               "Arms-and-body drill to grove a consistent swing."),
    MetricSpec("arms_share_pct", "Arm contribution", "sequencing", "arms_share_pct", 0.5,
               "Your arm draw is short. Finish the handle into the lower ribs.",
               "Your arms do too much of the work.",
               "Arms-only strokes, pulling the handle all the way to the body."),
    # Catch
    MetricSpec("catch_trunk_deg", "Forward body angle at catch", "catch", "catch_trunk_deg", 1.0,
               "You're too upright at the catch. Rock over from the hips, to about 1 o'clock, before the knees come up.",
               "You're over-reaching at the catch. Leaning too far forward makes it hard to connect.",
               "Body-over drill: arms away, body over, pause, then slide."),
    MetricSpec("catch_shin_deg", "Shin angle at catch", "catch", "catch_shin_deg", 1.0,
               "You're over-compressed: your knees move past your ankles. Stop the slide when your shins are vertical.",
               "You aren't reaching full compression. Come up the slide until your shins are vertical.",
               "Catch-position holds: pause for 2 seconds at the catch with shins vertical, then drive."),
    # Finish
    MetricSpec("finish_trunk_deg", "Layback at finish", "finish", "finish_trunk_deg", 1.0,
               "You lay back too far at the finish. Aim for about 11 o'clock.",
               "You don't swing past vertical at the finish. Lean back slightly, to about 11 o'clock.",
               "Finish holds: pause at the finish, legs flat, body at 11 o'clock, handle at lower ribs."),
    MetricSpec("finish_elbow_deg", "Arms drawn in at finish", "finish", "finish_elbow_deg", 0.6,
               "", "Your arms don't finish the stroke. Draw the handle into the body with elbows past the torso.",
               "Arms-only strokes, then add body."),
    # Rhythm
    MetricSpec("ratio", "Recovery : drive ratio", "rhythm", "_ratio", 1.2,
               "You're rushing the slide. Slow the recovery so it takes about twice as long as the drive.",
               "Your recovery is very slow compared with the drive at this rate.",
               "Ratio work: 'one count drive, two count recovery'. Keep your rate but slow the slide.", "{:.1f}"),
    MetricSpec("hands_clear_knees_seat_pct", "Hands away before knees", "rhythm", "hands_clear_knees_seat_pct", 1.0,
               "", "Your knees come up before your hands have cleared them. Recovery order is arms, body, then slide.",
               "Recovery sequence drill: arms, pause; body, pause; then slide."),
    # Consistency
    MetricSpec("cv_stroke_length", "Stroke length consistency", "consistency", "cv_stroke_length", 1.0,
               "", "Your stroke length changes a lot from stroke to stroke.",
               "Mark your catch point on the monorail with tape and hit it every stroke.", "{:.1f}"),
    MetricSpec("cv_drive_time", "Drive timing consistency", "consistency", "cv_drive_time", 1.0,
               "", "Your drive timing is uneven. Settle into a rhythm.",
               "Row to a metronome at a fixed rate.", "{:.1f}"),
    MetricSpec("cv_handle_speed", "Power consistency", "consistency", "cv_handle_speed", 1.0,
               "", "Your handle speed (and so your power) jumps around from stroke to stroke.",
               "Hold a fixed split for 20 strokes, watching the force curve.", "{:.1f}"),
]


def _band(spec: MetricSpec, model: ReferenceModel, metrics: dict) -> Band:
    if spec.band_attr == "_ratio":
        return model.ratio_band(metrics.get("stroke_rate", 24))
    return getattr(model, spec.band_attr)


def score(typical: dict, model: ReferenceModel = IDEAL) -> dict:
    m = typical.get("metrics", {})
    rows = []
    cat_scores: dict[str, list[tuple[float, float]]] = {c: [] for c in SCORE_WEIGHTS}
    for spec in SPECS:
        band = _band(spec, model, m)
        val = m.get(spec.key)
        s = band.score(val)
        status = "missing"
        direction = None
        if s is not None:
            cat_scores[spec.category].append((s, spec.weight))
            if s >= 85:
                status = "good"
            elif s >= 55:
                status = "fair"
            else:
                status = "poor"
            if val < band.lo:
                direction = "low"
            elif val > band.hi:
                direction = "high"
        rows.append({
            "key": spec.key,
            "label": spec.label,
            "category": spec.category,
            "value": None if val is None or not np.isfinite(val) else round(float(val), 2),
            "display": "n/a" if val is None or not np.isfinite(val) else spec.fmt.format(val) + (" : 1" if band.unit == ":1" else band.unit),
            "ideal": band.describe(),
            "ideal_lo": band.lo,
            "ideal_hi": band.hi,
            "score": None if s is None else round(s, 1),
            "status": status,
            "direction": direction,
            "weight": spec.weight,
        })

    # A single big fault matters more than an average hides, so each score
    # is pulled toward its weakest component ("weakest link" blend).
    categories = {}
    for cat, items in cat_scores.items():
        if items:
            w = sum(x[1] for x in items)
            mean = sum(x[0] * x[1] for x in items) / w
            worst = min(x[0] for x in items)
            categories[cat] = round(mean - 0.35 * (mean - worst), 1)
    total_w = sum(SCORE_WEIGHTS[c] for c in categories)
    overall = None
    if total_w:
        mean = sum(categories[c] * SCORE_WEIGHTS[c] for c in categories) / total_w
        worst = min(categories.values())
        overall = round(mean - 0.2 * (mean - worst), 1)

    return {
        "overall": overall,
        "grade": _grade(overall),
        "categories": [
            {"key": c, "label": CATEGORY_LABELS[c], "score": categories.get(c), "weight": SCORE_WEIGHTS[c]}
            for c in SCORE_WEIGHTS
        ],
        "metrics": rows,
        "feedback": feedback(rows),
    }


def _grade(s: float | None) -> str:
    if s is None:
        return "n/a"
    for cut, g in ((90, "Elite"), (80, "Advanced"), (68, "Solid"), (55, "Developing")):
        if s >= cut:
            return g
    return "Needs work"


def feedback(rows: list[dict]) -> dict:
    """Coaching cues ranked by how many points each fault costs."""
    by_key = {s.key: s for s in SPECS}
    items = []
    for r in rows:
        if r["score"] is None or r["status"] == "good" or not r["direction"]:
            continue
        spec = by_key[r["key"]]
        cue = spec.low_cue if r["direction"] == "low" else spec.high_cue
        if not cue:
            continue
        loss = (100 - r["score"]) * spec.weight * SCORE_WEIGHTS[spec.category]
        items.append({
            "key": r["key"],
            "title": r["label"],
            "category": CATEGORY_LABELS[spec.category],
            "severity": "high" if r["score"] < 55 else "medium",
            "message": cue,
            "drill": spec.drill,
            "value": r["display"],
            "ideal": r["ideal"],
            "impact": round(loss, 2),
        })
    items.sort(key=lambda x: -x["impact"])
    strengths = [
        {"title": r["label"], "value": r["display"], "category": CATEGORY_LABELS[r["category"]]}
        for r in sorted(rows, key=lambda r: -(r["score"] or 0) * r["weight"])
        if r["status"] == "good"
    ][:4]
    return {"priorities": items[:3], "all": items, "strengths": strengths}
