"""Capture-quality check: how much should the rower trust this analysis?

Looks at the raw keypoints and the calibrated body and returns a grade
(A to D), a 0-100 tracking score, per-joint coverage, and a list of concrete
issues, each with a fix the rower can act on next time they film.
"""
from __future__ import annotations

import warnings

import numpy as np

from .pose import LM, PoseTrack

# Camera angle away from side on (degrees) where results stop being trustworthy.
VIEW_MEDIUM_DEG = 25.0
VIEW_HIGH_DEG = 35.0
VIEW_POOR_DEG = 40.0

KEY_JOINTS = {
    "shoulder": ("l_shoulder", "r_shoulder"),
    "elbow": ("l_elbow", "r_elbow"),
    "hands": ("l_wrist", "r_wrist"),
    "hip": ("l_hip", "r_hip"),
    "knee": ("l_knee", "r_knee"),
    "ankle": ("l_ankle", "r_ankle"),
}


def _coverage(kp: np.ndarray, names: tuple[str, str], thr: float = 0.35) -> float:
    c = np.nan_to_num(kp[:, [LM[n] for n in names], 2], nan=0.0).max(axis=1)
    return float(np.mean(c >= thr))


def assess(track: PoseTrack, body=None, strokes=None) -> dict:
    kp = track.keypoints
    n = len(kp)
    issues: list[dict] = []

    def add(severity: str, title: str, fix: str):
        issues.append({"severity": severity, "title": title, "fix": fix})

    coverage = {k: round(100 * _coverage(kp, v), 1) for k, v in KEY_JOINTS.items()}
    detected = float(np.mean(np.isfinite(kp[:, LM["l_hip"], 0]) | np.isfinite(kp[:, LM["r_hip"], 0])))

    if detected < 0.9:
        add("high", f"The rower was only found in {100 * detected:.0f}% of frames.",
            "Keep the whole rower in frame for the full clip and avoid people walking between the camera and the erg.")
    if coverage["hands"] < 85:
        add("high" if coverage["hands"] < 65 else "medium",
            f"Hands were tracked in {coverage['hands']:.0f}% of frames.",
            "Film from the side the handle is on, at about handle height, so the hands aren't hidden by the knees "
            "or the monitor arm. Contrasting sleeves help.")
    low = [k for k in ("shoulder", "hip", "knee", "ankle") if coverage[k] < 85]
    if low:
        add("medium", f"Tracking was patchy for: {', '.join(low)}.",
            "Use even lighting from the camera side (not a bright window behind the rower) and fitted clothing.")

    # Size in frame and edges.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames with no detection
        hip = np.nanmedian(kp[:, [LM["l_hip"], LM["r_hip"]], :2], axis=1)
        sh = np.nanmedian(kp[:, [LM["l_shoulder"], LM["r_shoulder"]], :2], axis=1)
        torso = np.nanmedian(np.linalg.norm(sh - hip, axis=1)) if np.isfinite(hip).any() else np.nan
    size_frac = float(torso / track.height) if np.isfinite(torso) else 0.0
    if size_frac and size_frac < 0.12:
        add("medium", "The rower is small in the frame.",
            "Move the camera closer (about 3 to 4 m away) so the rower and erg fill most of the frame width.")
    pts = kp[:, [LM[j] for j in ("l_wrist", "r_wrist", "l_ankle", "r_ankle", "l_hip", "r_hip", "nose")], :]
    good = np.nan_to_num(pts[..., 2]) > 0.35
    xs, ys = pts[..., 0][good], pts[..., 1][good]
    margin = 0.01
    if len(xs) and (np.mean((xs < margin * track.width) | (xs > (1 - margin) * track.width)) > 0.01
                    or np.mean((ys < margin * track.height) | (ys > (1 - margin) * track.height)) > 0.01):
        add("medium", "Parts of the rower go out of frame.",
            "Zoom out a little so the head at the finish and the hands at the catch stay inside the picture.")

    if track.fps < 24:
        add("medium", f"The video is {track.fps:.0f} fps.",
            "Record at 30 or 60 fps. Higher frame rates give much better catch timing and force-curve detail.")

    view = None
    if body is not None:
        view = body.calibration.view_angle_deg
    else:
        from .geometry import estimate_view_angle
        view = estimate_view_angle(kp)
    view_issue = view is not None and view > VIEW_MEDIUM_DEG
    if view_issue:
        add("high" if view > VIEW_HIGH_DEG else "medium",
            f"This isn't a side view: the camera is about {view:.0f} degrees round from side on.",
            "Put the camera level with the seat, square to the side of the erg, so you see one shoulder and one "
            "hip. From an angle the body lean, stroke length and force numbers are distorted.")

    if body is not None:
        cal = body.calibration
        if abs(cal.rail_angle_deg) > 6:
            add("low", f"The camera was tilted about {abs(cal.rail_angle_deg):.0f} degrees.",
                "It was corrected, but a level camera (or a phone on a tripod) gives cleaner angles.")
        if cal.x_foreshortening < 0.9 and not view_issue:
            ang = float(np.degrees(np.arccos(cal.x_foreshortening)))
            add("medium" if ang > 30 else "low", f"The camera was about {ang:.0f} degrees off square to the erg.",
                "Place the camera level with the seat, pointing straight across at the middle of the slide.")

    n_strokes = len(strokes or [])
    used = sum(1 for s in (strokes or []) if not s.outlier)
    if n_strokes and n_strokes < 6:
        add("medium", f"Only {n_strokes} complete strokes were found.",
            "Film at least 20 seconds of steady rowing (8 or more strokes) for a reliable typical stroke.")
    if n_strokes and used < 0.6 * n_strokes:
        add("medium", f"{n_strokes - used} of {n_strokes} strokes were dropped as outliers.",
            "Row at a steady rate during the clip, or trim warm-up and wind-down strokes.")

    # Score: weighted coverage, minus issue penalties.
    cov_score = 100 * (0.3 * detected + 0.3 * coverage["hands"] / 100 +
                       0.4 * np.mean([coverage[k] for k in ("shoulder", "hip", "knee", "ankle")]) / 100)
    pen = sum({"high": 20, "medium": 8, "low": 3}[i["severity"]] for i in issues)
    tracking_score = float(np.clip(cov_score - pen, 0, 100))
    grade = "A" if tracking_score >= 85 else "B" if tracking_score >= 70 else "C" if tracking_score >= 50 else "D"
    # Clean keypoints from the wrong angle still give wrong numbers, so the
    # camera angle caps the grade however well the joints were tracked.
    if view is not None and view > VIEW_POOR_DEG:
        grade, tracking_score = "D", min(tracking_score, 45.0)
    elif view is not None and view > VIEW_HIGH_DEG and grade in ("A", "B"):
        grade, tracking_score = "C", min(tracking_score, 65.0)
    order = {"high": 0, "medium": 1, "low": 2}
    issues.sort(key=lambda i: order[i["severity"]])
    return {
        "grade": grade,
        "score": round(tracking_score, 1),
        "frames": n,
        "detected_pct": round(100 * detected, 1),
        "coverage_pct": coverage,
        "rower_size_pct": round(100 * size_frac, 1),
        "view_angle_deg": None if view is None else round(view, 1),
        "side_view": None if view is None else bool(view <= VIEW_HIGH_DEG),
        "strokes_found": n_strokes,
        "strokes_used": used,
        "issues": issues,
        "summary": {
            "A": "Clean tracking. The numbers below are as reliable as video allows.",
            "B": "Good tracking with a few gaps. Main numbers are reliable; treat fine detail with some care.",
            "C": "Patchy tracking. Use the trends, not the exact numbers, and see the tips to film a better clip.",
            "D": "Poor tracking. These results are rough; refilming with the tips below will help a lot.",
        }[grade],
    }
