"""From raw pixel keypoints to clean, calibrated body coordinates in metres.

Steps:
  1. Side selection: pick the body side facing the camera (higher confidence).
  2. Cleaning: drop low-confidence points, interpolate gaps, remove spikes with
     a median filter, then a zero-phase Butterworth low-pass.
  3. Rail alignment: the hip rides on the seat, and the seat runs along the
     monorail, so the principal axis of the hip trajectory *is* the rail.
     Rotating by that angle removes camera roll (analogous to using yard lines
     for a vanishing point in field sports).
  4. Direction: flip x so +x points toward the feet / flywheel.
  5. Perspective: if the camera is not square to the erg, horizontal lengths
     shrink by cos(yaw) while vertical lengths do not. The shank is near
     vertical at the catch and the thigh near horizontal at the finish, and
     the two segments are almost equal in length (Winter), so their apparent
     length ratio estimates the horizontal foreshortening factor.
  6. Scale: metres-per-pixel from the athlete's height and anthropometric
     segment ratios (or from a user-supplied reference length on the erg).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt

from .pose import LM, PoseTrack
from .reference import SEGMENT_RATIOS

JOINTS = ["shoulder", "elbow", "wrist", "hip", "knee", "ankle", "ear", "heel", "foot"]


@dataclass
class Calibration:
    side: str                 # "left" or "right" body side used
    rail_angle_deg: float     # camera roll that was removed
    direction: int            # +1 if feet were to the right of hips in image
    m_per_px: float
    x_foreshortening: float   # horizontal correction factor applied (<=1 means stretched back)
    method: str
    confidence: float         # mean keypoint confidence on the chosen side
    notes: list[str] = field(default_factory=list)
    view_angle_deg: float | None = None  # how far the camera is turned away from a pure side view

    def to_dict(self) -> dict:
        return {
            "side": self.side,
            "rail_angle_deg": round(self.rail_angle_deg, 2),
            "direction": self.direction,
            "m_per_px": self.m_per_px,
            "x_foreshortening": round(self.x_foreshortening, 3),
            "method": self.method,
            "confidence": round(self.confidence, 3),
            "view_angle_deg": None if self.view_angle_deg is None else round(self.view_angle_deg, 1),
            "notes": self.notes,
        }


@dataclass
class Body:
    """Calibrated joint trajectories. Each joint is a (T, 2) array in metres."""

    fps: float
    joints: dict[str, np.ndarray]
    pixel_joints: dict[str, np.ndarray]  # smoothed pixel coords, for overlays
    calibration: Calibration
    valid: np.ndarray                    # (T,) bool, frame had real detections
    joint_valid: dict[str, np.ndarray] = field(default_factory=dict)  # per joint: real (not interpolated)

    @property
    def n(self) -> int:
        return len(self.valid)

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.n) / self.fps


def _choose_side(kp: np.ndarray) -> str:
    left = [LM["l_shoulder"], LM["l_elbow"], LM["l_wrist"], LM["l_hip"], LM["l_knee"], LM["l_ankle"]]
    right = [LM["r_shoulder"], LM["r_elbow"], LM["r_wrist"], LM["r_hip"], LM["r_knee"], LM["r_ankle"]]
    cl = np.nanmean(kp[:, left, 2])
    cr = np.nanmean(kp[:, right, 2])
    return "left" if cl >= cr else "right"


# Apparent left-right width over shoulder-to-hip length when the camera faces
# the rower square on. Measured on real clips with MediaPipe's landmarks
# (which sit wider than the joint centres), not taken from anthropometry.
FRONT_SHOULDER_WIDTH = 0.85
FRONT_HIP_WIDTH = 0.55


def estimate_view_angle(kp: np.ndarray, min_conf: float = 0.3) -> float | None:
    """Degrees between the camera axis and a pure side view (0 = side on, 90 = head on).

    From the side the two shoulders (and the two hips) sit almost on top of
    each other. As the camera swings round toward the front or back of the
    erg they separate, by roughly sin(angle) times the body's width. This
    does not depend on leg positions, so it still works when the catch/finish
    based foreshortening check below can't run, and it catches stock-style
    three-quarter shots that would otherwise be graded as clean tracking.
    """
    idx = [LM["l_shoulder"], LM["r_shoulder"], LM["l_hip"], LM["r_hip"]]
    c = np.nan_to_num(kp[:, idx, 2], nan=0.0)
    ok = (c >= min_conf).all(axis=1) & np.isfinite(kp[:, idx, :2]).all(axis=(1, 2))
    if ok.sum() < 10:
        # The far side is hidden most of the time, which only happens side on.
        return 0.0 if len(kp) else None
    k = kp[ok]
    ls, rs, lh, rh = (k[:, i, :2] for i in idx)
    torso = np.linalg.norm((ls + rs) / 2 - (lh + rh) / 2, axis=1)
    good = torso > 1
    if good.sum() < 10:
        return None
    sh = float(np.median(np.linalg.norm(ls - rs, axis=1)[good] / torso[good]))
    hp = float(np.median(np.linalg.norm(lh - rh, axis=1)[good] / torso[good]))
    a_sh = np.degrees(np.arcsin(np.clip(sh / FRONT_SHOULDER_WIDTH, 0, 1)))
    a_hp = np.degrees(np.arcsin(np.clip(hp / FRONT_HIP_WIDTH, 0, 1)))
    return float((a_sh + a_hp) / 2)


def _camera_drift(ankle_px: np.ndarray, fps: float, scale_px: float) -> np.ndarray | None:
    """Slow camera movement (pans, a hand-held phone drifting), in pixels per frame.

    The feet are strapped to the footplate, so in a still shot the ankle only
    wobbles a little with each stroke. A slow drift of the ankle means the
    camera moved. A running median over about two strokes removes the
    per-stroke wobble and keeps the drift. Returns None when the camera was
    steady, so steady clips are not touched.
    """
    if len(ankle_px) < fps:
        return None
    k = max(3, int(round(2.5 * fps)) | 1)
    med = median_filter(ankle_px, size=(k, 1), mode="nearest")
    drift = med - np.median(med, axis=0)
    spread = np.linalg.norm(np.percentile(drift, 95, axis=0) - np.percentile(drift, 5, axis=0))
    if spread < 0.12 * scale_px:
        return None
    return drift


def _clean_series(xy: np.ndarray, conf: np.ndarray, fps: float, cutoff_hz: float, min_conf: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate low-confidence gaps, de-spike and low-pass a (T, 2) series."""
    xy = xy.astype(float).copy()
    bad = ~np.isfinite(xy).all(axis=1) | ~(conf >= min_conf)
    good = ~bad
    t = np.arange(len(xy))
    if good.sum() < 2:
        return np.full_like(xy, np.nan), good
    for d in range(2):
        xy[bad, d] = np.interp(t[bad], t[good], xy[good, d])
    k = max(3, int(round(fps * 0.1)) | 1)
    xy = median_filter(xy, size=(k, 1), mode="nearest")
    wn = min(0.95, cutoff_hz / (fps / 2.0))
    if len(xy) > 15:
        b, a = butter(2, wn)
        xy = filtfilt(b, a, xy, axis=0, padlen=min(len(xy) - 1, 3 * max(len(a), len(b))))
    return xy, good


def _seg_len(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - b, axis=1)


def _fuse_sides(near: np.ndarray, far: np.ndarray, scale_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Combine left/right detections of one joint, robust to label swaps.

    From the side, left and right joints project almost on top of each other
    (both hands are on the handle, both feet on the footplate), and pose
    models often swap left/right labels between frames. So when both sides
    agree we average them (confidence-weighted); when they disagree we keep
    the one that continues the previous frame's track.
    """
    n = len(near)
    out = np.full((n, 2), np.nan)
    conf = np.zeros(n)
    prev = None
    gate = 0.35 * scale_px
    for i in range(n):
        a, b = near[i], far[i]
        ca = float(a[2]) if np.isfinite(a[2]) else 0.0
        cb = float(b[2]) if np.isfinite(b[2]) else 0.0
        oka = ca >= 0.2 and np.isfinite(a[:2]).all()
        okb = cb >= 0.2 and np.isfinite(b[:2]).all()
        if oka and okb and np.linalg.norm(a[:2] - b[:2]) < gate:
            out[i] = (a[:2] * ca + b[:2] * cb) / (ca + cb)
            conf[i] = max(ca, cb)
        elif oka or okb:
            cands = [(a[:2], ca)] if oka else []
            cands += [(b[:2], cb)] if okb else []
            if prev is not None and len(cands) == 2:
                pick = min(cands, key=lambda t: np.linalg.norm(t[0] - prev) - 0.1 * gate * t[1])
            else:
                pick = max(cands, key=lambda t: t[1])
            out[i], conf[i] = pick
        if np.isfinite(out[i]).all():
            prev = out[i]
    return out, conf


def _hampel(xy: np.ndarray, conf: np.ndarray, k: int = 4, n_sigma: float = 3.0) -> np.ndarray:
    """Flag single-frame jumps (detector glitches) by marking them low-confidence."""
    xy = xy.copy()
    n = len(xy)
    for d in range(2):
        x = xy[:, d]
        for i in range(n):
            lo, hi = max(0, i - k), min(n, i + k + 1)
            w = x[lo:hi]
            w = w[np.isfinite(w)]
            if len(w) < 3 or not np.isfinite(x[i]):
                continue
            med = np.median(w)
            mad = 1.4826 * np.median(np.abs(w - med)) + 1e-6
            if abs(x[i] - med) > n_sigma * mad + 2.0:
                conf[i] = 0.0
    return xy


def _reject_ghosts(kp: np.ndarray, fps: float, scale_px: float) -> tuple[np.ndarray, int]:
    """Blank out frames where the whole skeleton jumps somewhere else.

    A coach walking past, or a second rower, can steal the detection for a
    few frames. The rower's centre moves smoothly (the hip travels well under
    one torso length in half a second), so a frame whose centre sits far
    from the rolling median of its neighbours belongs to someone else.
    """
    from .pose import ROWING_JOINTS

    c = np.nan_to_num(kp[:, ROWING_JOINTS, 2], nan=0.0)
    w = c + 1e-6
    xy = np.nan_to_num(kp[:, ROWING_JOINTS, :2])
    ok = (c > 0.2).sum(axis=1) >= 4
    centre = np.full((len(kp), 2), np.nan)
    centre[ok] = (xy[ok] * w[ok, :, None]).sum(axis=1) / w[ok].sum(axis=1, keepdims=True)
    half = max(3, int(round(0.4 * fps)))
    kp = kp.copy()
    n_bad = 0
    for i in np.flatnonzero(ok):
        lo, hi = max(0, i - half), min(len(kp), i + half + 1)
        win = centre[lo:hi]
        win = win[np.isfinite(win).all(axis=1)]
        if len(win) < 5:
            continue
        if np.linalg.norm(centre[i] - np.median(win, axis=0)) > 0.9 * scale_px:
            kp[i, :, 2] = 0.0
            n_bad += 1
    return kp, n_bad


def build_body(
    track: PoseTrack,
    rower_height_m: float = 1.80,
    cutoff_hz: float = 6.0,
    handle_cutoff_hz: float = 12.0,
    reference_px: tuple[tuple[float, float], tuple[float, float]] | None = None,
    reference_m: float | None = None,
) -> Body:
    kp = track.keypoints
    fps = track.fps
    side = _choose_side(kp)
    p = "l_" if side == "left" else "r_"
    o = "r_" if side == "left" else "l_"
    notes: list[str] = []

    pix: dict[str, np.ndarray] = {}
    jvalid: dict[str, np.ndarray] = {}
    valid_any = np.zeros(len(kp), dtype=bool)
    conf_used = []
    # Body scale in pixels (median shoulder-hip distance) for gating.
    sh_hip = np.linalg.norm(kp[:, LM[p + "shoulder"], :2] - kp[:, LM[p + "hip"], :2], axis=1)
    scale_px = float(np.nanmedian(sh_hip)) if np.isfinite(sh_hip).any() else 100.0
    kp, n_ghost = _reject_ghosts(kp, fps, scale_px)
    if n_ghost > 0.01 * len(kp):
        notes.append(f"Ignored {n_ghost} frames where the detector jumped to someone else in the shot.")
    for j in JOINTS:
        xy, c = _fuse_sides(kp[:, LM[p + j]], kp[:, LM[o + j]], scale_px)
        xy = _hampel(xy, c, k=max(3, int(round(fps * 0.12))), n_sigma=3.0)
        fc = handle_cutoff_hz if j == "wrist" else cutoff_hz
        cleaned, good = _clean_series(xy, c, fps, fc)
        pix[j] = cleaned
        jvalid[j] = good
        if j in ("shoulder", "wrist", "hip", "knee", "ankle"):
            valid_any |= good
            conf_used.append(float(np.mean(c)))

    if any(not np.isfinite(pix[j]).all() for j in ("shoulder", "wrist", "hip", "knee", "ankle")):
        raise ValueError("Could not find the rower's body reliably. Film from the side with the whole body in frame.")

    # Camera movement: measure everything relative to the feet.
    drift = _camera_drift(pix["ankle"], fps, scale_px)
    rel = pix
    if drift is not None:
        rel = {j: v - drift for j, v in pix.items()}
        notes.append("The camera moved during the clip; positions were measured relative to the rower's feet.")

    # Image coords have y down; switch to y up.
    pts = {j: np.column_stack([v[:, 0], -v[:, 1]]) for j, v in rel.items()}

    # --- Rail alignment from the hip path (PCA) -------------------------
    hip = pts["hip"]
    centred = hip - hip.mean(axis=0)
    cov = np.cov(centred.T)
    evals, evecs = np.linalg.eigh(cov)
    axis = evecs[:, np.argmax(evals)]
    if axis[0] < 0:
        axis = -axis
    angle = float(np.degrees(np.arctan2(axis[1], axis[0])))
    # Only trust it if the hip actually travels mostly in one direction and
    # the implied roll is plausible; otherwise assume the camera is level.
    elong = float(np.sqrt(evals.max() / max(evals.min(), 1e-9)))
    if elong < 6.0 or abs(angle) > 10:
        if abs(angle) > 1.0:
            notes.append("Seat path was too noisy to measure camera tilt reliably; assumed a level camera.")
        angle = 0.0
    th = np.radians(-angle)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pts = {j: v @ R.T for j, v in pts.items()}

    # --- Direction: +x toward the feet ---------------------------------
    direction = 1 if np.median(pts["ankle"][:, 0] - pts["hip"][:, 0]) > 0 else -1
    if direction < 0:
        pts = {j: np.column_stack([-v[:, 0], v[:, 1]]) for j, v in pts.items()}

    # --- Perspective (horizontal foreshortening) ------------------------
    thigh_v = pts["knee"] - pts["hip"]
    shank_v = pts["knee"] - pts["ankle"]
    thigh_ang = np.degrees(np.arctan2(np.abs(thigh_v[:, 1]), np.abs(thigh_v[:, 0])))  # 0 = horizontal
    shank_ang = np.degrees(np.arctan2(np.abs(shank_v[:, 0]), np.abs(shank_v[:, 1])))  # 0 = vertical
    thigh_len = np.linalg.norm(thigh_v, axis=1)
    shank_len = np.linalg.norm(shank_v, axis=1)
    horiz = thigh_ang < 15
    vert = shank_ang < 15
    fx = 1.0
    if horiz.sum() >= 5 and vert.sum() >= 5:
        ratio = float(np.median(thigh_len[horiz]) / np.median(shank_len[vert]))
        expected = SEGMENT_RATIOS["thigh"] / SEGMENT_RATIOS["shank"]
        fx = float(np.clip(ratio / expected, 0.6, 1.0))
        if fx < 0.97:
            notes.append(f"Camera looks about {np.degrees(np.arccos(fx)):.0f}° off square; horizontal distances were corrected.")
            pts = {j: np.column_stack([v[:, 0] / fx, v[:, 1]]) for j, v in pts.items()}
        else:
            fx = 1.0
    else:
        notes.append("Could not check camera angle (legs never fully horizontal/vertical); assumed camera square to the erg.")

    # --- Scale ----------------------------------------------------------
    if reference_px is not None and reference_m:
        (x0, y0), (x1, y1) = reference_px
        m_per_px = float(reference_m / max(1e-6, np.hypot(x1 - x0, y1 - y0)))
        method = "reference length"
        # Reference was measured in the original (uncorrected) image frame.
    else:
        # Use the 90th percentile of each segment length: segments are rarely
        # longer than their true length, but often look shorter.
        est = []
        for a, b, key in (("knee", "ankle", "shank"), ("hip", "knee", "thigh"), ("shoulder", "elbow", "upper_arm"), ("elbow", "wrist", "forearm")):
            L = _seg_len(pts[a], pts[b])
            px = float(np.nanpercentile(L, 90))
            if px > 1:
                est.append(SEGMENT_RATIOS[key] * rower_height_m / px)
        if not est:
            raise ValueError("Could not size the rower from the video.")
        est = np.array(est)
        m_per_px = float(np.median(est[:2]) if len(est) >= 2 else est[0])
        method = f"anthropometric (height {rower_height_m:.2f} m)"

    # --- Origin at the feet ---------------------------------------------
    origin = np.array([np.median(pts["ankle"][:, 0]), np.median(pts["ankle"][:, 1])])
    world = {j: (v - origin) * m_per_px for j, v in pts.items()}

    view = estimate_view_angle(track.keypoints)
    if view is not None and view > 35:
        notes.append(f"This doesn't look like a side view (camera about {view:.0f}° round from side on). "
                     "Body angles and handle distances will be off.")

    cal = Calibration(
        side=side,
        rail_angle_deg=angle,
        direction=direction,
        m_per_px=m_per_px,
        x_foreshortening=fx,
        method=method,
        confidence=float(np.mean(conf_used)) if conf_used else 0.0,
        notes=notes,
        view_angle_deg=view,
    )
    return Body(fps=fps, joints=world, pixel_joints=pix, calibration=cal, valid=valid_any,
                joint_valid=jvalid)
