"""Stroke segmentation, kinematics, force-curve estimation and typical stroke.

Phase definitions (all from handle motion along the rail):
  * Catch  = handle closest to the flywheel (local max of handle x).
  * Finish = handle furthest from the flywheel (local min of handle x).
  * Drive  = catch -> finish.  Recovery = finish -> next catch.

Force curve: see forcefit.py. It is fitted once, to the typical (averaged)
drive, with an erg physics model, because double-differentiating noisy video
positions per frame does not give a usable force signal.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from .forcefit import fit_typical_drive
from .geometry import Body
from .reference import DEFAULT_DRAG_FACTOR, IDEAL

N_NORM = 101  # samples in a normalised drive / stroke


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Included angle at b (degrees) for (T,2) arrays."""
    v1 = a - b
    v2 = c - b
    cos = np.sum(v1 * v2, axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _from_vertical_deg(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """Signed angle of bottom->top from vertical, + toward the feet (+x)."""
    v = top - bottom
    return np.degrees(np.arctan2(v[:, 0], v[:, 1]))


def _deriv(x: np.ndarray, fps: float, order: int = 1) -> np.ndarray:
    """Savitzky-Golay derivative over a ~0.2 s window."""
    n = len(x)
    win = max(5, int(round(fps * 0.2)) | 1)
    if win > n:
        win = n if n % 2 == 1 else n - 1
    if win < 5:
        g = np.gradient(x, 1 / fps)
        return g if order == 1 else np.gradient(g, 1 / fps)
    return savgol_filter(x, win, 3, deriv=order, delta=1.0 / fps)


def _resample(y: np.ndarray, n: int = N_NORM) -> np.ndarray:
    if len(y) < 2:
        return np.full(n, np.nan)
    return np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y)


def _first_cross(y: np.ndarray, level: float, below: bool = True) -> int | None:
    idx = np.where(y < level)[0] if below else np.where(y > level)[0]
    return int(idx[0]) if len(idx) else None


def _cv(x) -> float | None:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    if len(x) < 3 or abs(np.mean(x)) < 1e-9:
        return None
    return float(100 * np.std(x, ddof=1) / abs(np.mean(x)))


def _r(x, nd=2):
    if x is None:
        return None
    try:
        if not np.isfinite(x):
            return None
    except TypeError:
        return x
    return round(float(x), nd)


# ---------------------------------------------------------------------------
# Per-frame signals
# ---------------------------------------------------------------------------
@dataclass
class Signals:
    t: np.ndarray
    handle_x: np.ndarray
    handle_v: np.ndarray       # + toward feet; drive is negative
    handle_a: np.ndarray
    seat_x: np.ndarray
    shoulder_x: np.ndarray
    trunk_deg: np.ndarray
    knee_deg: np.ndarray
    hip_deg: np.ndarray
    elbow_deg: np.ndarray
    shin_deg: np.ndarray
    legs_v: np.ndarray         # seat velocity
    trunk_v: np.ndarray        # shoulder relative to hip
    arms_v: np.ndarray         # handle relative to shoulder
    handle_ok: np.ndarray = None  # (T,) bool, hands actually tracked (not gap-filled)


def compute_signals(body: Body) -> Signals:
    J = body.joints
    fps = body.fps
    handle = J["wrist"]
    hx = handle[:, 0]
    hv = _deriv(hx, fps, 1)
    ha = _deriv(hx, fps, 2)
    seat = J["hip"][:, 0]
    sh = J["shoulder"][:, 0]
    trunk = _from_vertical_deg(J["shoulder"], J["hip"])
    knee = _angle_deg(J["hip"], J["knee"], J["ankle"])
    hipang = _angle_deg(J["shoulder"], J["hip"], J["knee"])
    elbow = _angle_deg(J["shoulder"], J["elbow"], J["wrist"])
    shin = _from_vertical_deg(J["knee"], J["ankle"])  # + = knee toward flywheel... flip below
    # For shins, positive should mean knees *behind* the ankles (toward the
    # seat). The knee leaning past the ankle toward the flywheel is negative.
    shin = -shin

    legs_v = _deriv(seat, fps)
    trunk_v = _deriv(sh - seat, fps)
    arms_v = _deriv(hx - sh, fps)
    return Signals(
        t=body.t, handle_x=hx, handle_v=hv, handle_a=ha, seat_x=seat, shoulder_x=sh,
        trunk_deg=trunk, knee_deg=knee, hip_deg=hipang, elbow_deg=elbow, shin_deg=shin,
        legs_v=legs_v, trunk_v=trunk_v, arms_v=arms_v,
        handle_ok=_dilate_ok(body.joint_valid.get("wrist", np.ones(body.n, bool)), int(round(0.034 * fps))),
    )


def _dilate_ok(ok: np.ndarray, k: int) -> np.ndarray:
    """Also distrust a few frames either side of a gap (filter edge effects)."""
    bad = ~ok
    if k <= 0 or not bad.any():
        return ok.copy()
    out = bad.copy()
    for s in range(1, k + 1):
        out[s:] |= bad[:-s]
        out[:-s] |= bad[s:]
    return ~out


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
def estimate_period(x: np.ndarray, fps: float) -> float | None:
    """Stroke period (s) from autocorrelation, searched over 16-60 spm."""
    x = x - np.mean(x)
    if len(x) < fps * 2.5 or np.std(x) < 1e-6:
        return None
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    ac /= ac[0]
    lo, hi = int(fps * 1.0), int(min(len(ac) - 1, fps * 3.75))
    if hi <= lo + 2:
        return None
    seg = ac[lo:hi]
    peaks, _ = find_peaks(seg)
    if not len(peaks):
        return None
    best = peaks[np.argmax(seg[peaks])]
    if seg[best] < 0.2:
        return None
    return (lo + best) / fps


@dataclass
class Stroke:
    index: int
    catch: int
    finish: int
    next_catch: int
    metrics: dict = field(default_factory=dict)
    curves: dict = field(default_factory=dict)
    outlier: bool = False


def segment_strokes(sig: Signals, fps: float) -> list[Stroke]:
    """Find catch / finish frames.

    The seat (hip) track is the most stable signal a pose model gives on an
    erg, so stroke cycles are found on the seat first (front stop = catch
    region). Catch and finish are then refined on the handle: the catch is
    the handle's most forward point near the seat's front stop, the finish
    is the handle's rearmost point between catches.
    """
    hx, seat = sig.handle_x, sig.seat_x
    period = estimate_period(seat, fps) or estimate_period(hx, fps)
    dist = int(fps * (0.6 * period if period else 1.0))
    srng = float(np.percentile(seat, 95) - np.percentile(seat, 5))
    seat_catch, _ = find_peaks(seat, distance=dist, prominence=max(0.3 * srng, 0.05))
    if len(seat_catch) < 2:  # fall back to the handle alone
        hrng = float(np.percentile(hx, 95) - np.percentile(hx, 5))
        seat_catch, _ = find_peaks(hx, distance=dist, prominence=max(0.25 * hrng, 0.08))
    win = int(0.18 * (period or 2.0) * fps)
    catches = []
    for c0 in seat_catch:
        lo, hi = max(0, c0 - win), min(len(hx), c0 + win + 1)
        catches.append(lo + int(np.argmax(hx[lo:hi])))
    catches = np.unique(catches)
    strokes: list[Stroke] = []
    for i in range(len(catches) - 1):
        c, nc = int(catches[i]), int(catches[i + 1])
        if nc - c < 4:
            continue
        f = c + int(np.argmin(hx[c:nc + 1]))
        drive = (f - c) / fps
        rec = (nc - f) / fps
        if not (0.4 <= drive <= 2.0 and 0.3 <= rec <= 4.5):
            continue
        if hx[c] - hx[f] < 0.4:  # not a real stroke (handle barely moved)
            continue
        strokes.append(Stroke(index=len(strokes), catch=c, finish=f, next_catch=nc))
    return strokes


# ---------------------------------------------------------------------------
# Per-stroke metrics
# ---------------------------------------------------------------------------
def _robust_peak(v: np.ndarray, fps: float) -> float:
    """Peak of a noisy speed trace: max of a local quadratic (Savitzky-Golay)
    fit over ~0.2 s, so single-frame wobble doesn't inflate it."""
    from scipy.signal import savgol_filter
    win = max(5, int(round(0.2 * fps)) | 1)
    if len(v) <= win:
        return float(np.max(v))
    return float(np.max(savgol_filter(v, win, 2)))


def stroke_metrics(st: Stroke, sig: Signals, fps: float) -> None:
    c, f, nc = st.catch, st.finish, st.next_catch
    d = slice(c, f + 1)
    drive_t = (f - c) / fps
    rec_t = (nc - f) / fps
    period = (nc - c) / fps
    seat_c, seat_f = sig.seat_x[c], sig.seat_x[f]
    slide = seat_c - seat_f
    handle_len = sig.handle_x[c] - sig.handle_x[f]

    # Decomposition of handle travel: legs + trunk + arms (exact identity).
    legs = slide
    trunk = (sig.shoulder_x[c] - sig.seat_x[c]) - (sig.shoulder_x[f] - sig.seat_x[f])
    arms = (sig.handle_x[c] - sig.shoulder_x[c]) - (sig.handle_x[f] - sig.shoulder_x[f])
    tot = legs + trunk + arms if abs(legs + trunk + arms) > 1e-6 else np.nan

    # Segment velocity peaks (drive pulls toward -x, so look at minima).
    def peak_pct(v):
        seg = -v[d]
        return 100.0 * int(np.argmax(seg)) / max(1, len(seg) - 1)

    # Elbow break relative to leg drive.
    el = sig.elbow_deg[d]
    seat_prog = (seat_c - sig.seat_x[d]) / slide if slide > 1e-3 else np.zeros(len(el))
    brk = _first_cross(el, 160.0, below=True)
    if el[0] < 160:  # already bent at the catch: measure first further 15 degree drop
        brk = _first_cross(el, el[0] - 15.0, below=True)
    arm_break_seat = 100.0 * float(seat_prog[brk]) if brk is not None else 100.0

    # Shooting the slide over the first 30% of the drive.
    k30 = c + max(1, int(round(0.3 * (f - c))))
    seat_mv = seat_c - sig.seat_x[k30]
    sh_mv = sig.shoulder_x[c] - sig.shoulder_x[k30]
    shoot = 100.0 * (seat_mv - sh_mv) / slide if slide > 1e-3 else np.nan

    # Catch slip: time from the catch until the handle reaches 75% of its
    # peak drive speed. Quick = the rower picks up the load straight away
    # (the video analogue of RowingInMotion's catch duration / catch slope).
    vdrive = -sig.handle_v[d]
    i75 = _first_cross(vdrive, 0.75 * float(vdrive.max()), below=False)
    catch_slip_ms = 1000.0 * i75 / fps if i75 is not None else np.nan

    st.metrics = {
        "stroke_rate": 60.0 / period,
        "drive_time": drive_t,
        "recovery_time": rec_t,
        "ratio": rec_t / drive_t if drive_t > 0 else np.nan,
        "drive_pct": 100 * drive_t / period,
        "stroke_length": handle_len,
        "slide_length": slide,
        "catch_trunk_deg": float(sig.trunk_deg[c]),
        "finish_trunk_deg": float(sig.trunk_deg[f]),
        "trunk_swing_deg": float(sig.trunk_deg[c] - sig.trunk_deg[f]),
        "catch_shin_deg": float(sig.shin_deg[c]),
        "catch_knee_deg": float(sig.knee_deg[c]),
        "finish_knee_deg": float(sig.knee_deg[f]),
        "finish_elbow_deg": float(np.min(sig.elbow_deg[max(c, f - int(0.15 * fps)): min(len(sig.t), f + int(0.15 * fps)) + 1])),
        "legs_share_pct": 100 * legs / tot if np.isfinite(tot) else np.nan,
        "trunk_share_pct": 100 * trunk / tot if np.isfinite(tot) else np.nan,
        "arms_share_pct": 100 * arms / tot if np.isfinite(tot) else np.nan,
        "legs_peak_pct": peak_pct(sig.legs_v),
        "trunk_peak_pct": peak_pct(sig.trunk_v),
        "arms_peak_pct": peak_pct(sig.arms_v),
        "arm_break_seat_pct": arm_break_seat,
        "shoot_slide_pct": shoot,
        "peak_handle_speed": _robust_peak(-sig.handle_v[d], fps),
        "catch_slip_ms": catch_slip_ms,
    }
    st.curves.update({
        "legs_v": _resample(-sig.legs_v[d]),
        "trunk_v": _resample(-sig.trunk_v[d]),
        "arms_v": _resample(-sig.arms_v[d]),
        "handle_v": _resample(-sig.handle_v[d]),
        "trunk_cycle": _resample(sig.trunk_deg[c:nc + 1]),
        "handle_cycle": _resample(sig.handle_x[c:nc + 1]),
        "seat_cycle": _resample(sig.seat_x[c:nc + 1]),
        "handle_disp": sig.handle_x[c] - sig.handle_x[d],   # raw, per frame
        "handle_ok": sig.handle_ok[d].astype(float),          # 1 = tracked, 0 = interpolated gap
    })


def recovery_sequence(st: Stroke, body: Body, sig: Signals) -> None:
    """Seat travel already used when the hands pass back over the knees."""
    f, nc, c = st.finish, st.next_catch, st.catch
    knee_x = body.joints["knee"][:, 0]
    hx = sig.handle_x
    slide = st.metrics.get("slide_length") or 0
    idx = None
    for i in range(f, nc + 1):
        if hx[i] >= knee_x[i]:
            idx = i
            break
    if idx is None or slide < 1e-3:
        st.metrics["hands_clear_knees_seat_pct"] = np.nan
        return
    seat_f = sig.seat_x[f]
    st.metrics["hands_clear_knees_seat_pct"] = float(100 * (sig.seat_x[idx] - seat_f) / slide)


# ---------------------------------------------------------------------------
# Typical stroke (RowingInMotion-style statistical average)
# ---------------------------------------------------------------------------
def _gap_at(ok: np.ndarray, i: int) -> int:
    """Length (frames) of the tracking gap containing frame i (0 if tracked)."""
    if ok[i]:
        return 0
    lo = i
    while lo > 0 and not ok[lo - 1]:
        lo -= 1
    hi = i
    while hi < len(ok) - 1 and not ok[hi + 1]:
        hi += 1
    return hi - lo + 1


def flag_outliers(strokes: list[Stroke], handle_raw_ok: np.ndarray | None = None, fps: float = 30.0) -> None:
    """Reject strokes whose rate, length or curve shape is far from the rest.

    Each stroke gets an anomaly score (worst robust z-score over rate,
    length and drive time, plus penalties for an odd handle-speed curve or
    for a catch/finish that fell inside a hand-tracking gap). Strokes over
    the threshold are dropped, but at least half are always kept: the most
    typical ones.
    """
    if len(strokes) < 4:
        return
    score = np.zeros(len(strokes))
    for k in ("stroke_rate", "stroke_length", "drive_time"):
        v = np.array([s.metrics.get(k, np.nan) for s in strokes], dtype=float)
        med = np.nanmedian(v)
        # Floor the spread at 3% of the median: a very steady rower would
        # otherwise have a MAD near zero and every stroke would look odd.
        mad = max(np.nanmedian(np.abs(v - med)) * 1.4826, 0.03 * abs(med)) + 1e-9
        z = np.where(np.isfinite(v), np.abs(v - med) / mad, 99.0)
        score = np.maximum(score, z)
    curves = np.array([s.curves["handle_v"] for s in strokes])
    if np.isfinite(curves).all():
        med_curve = np.median(curves, axis=0)
        for i, cv in enumerate(curves):
            if np.corrcoef(cv, med_curve)[0, 1] < 0.9:
                score[i] += 4.0
    # Catch or finish inside a hand-tracking gap longer than 0.1 s: the
    # timing of that stroke is a guess.
    if handle_raw_ok is not None:
        max_gap = max(2, int(round(0.1 * fps)))
        for i, s in enumerate(strokes):
            if _gap_at(handle_raw_ok, s.catch) >= max_gap or _gap_at(handle_raw_ok, s.finish) >= max_gap:
                score[i] += 10.0
    flagged = score > 3.5
    keep_min = (len(strokes) + 1) // 2
    if (~flagged).sum() < keep_min:
        flagged[:] = True
        flagged[np.argsort(score)[:keep_min]] = False
    for s, f in zip(strokes, flagged):
        s.outlier = bool(f)


# Mean flywheel speed over a stroke cycle relative to the speed implied by
# peak handle speed. From the erg model (flywheel speeds up through the drive
# and decays through the recovery). 0.89 +/- 0.02 across stroke rates 14-48
# and peak forces 180-850 N in the simulator (about +/-7% in power).
# Needs checking against PM5 power on real clips.
C_EB = 0.89


def _energy_balance_power(peak_handle_speed: float | None, drag_factor: float) -> float | None:
    from .reference import SPROCKET_RADIUS
    if not peak_handle_speed or peak_handle_speed <= 0.3:
        return None
    w = C_EB * peak_handle_speed / SPROCKET_RADIUS
    return float(drag_factor * 1e-6 * w ** 3)


def typical_stroke(strokes: list[Stroke], fps: float, drag_factor: float = DEFAULT_DRAG_FACTOR) -> dict:
    use = [s for s in strokes if not s.outlier] or strokes
    out: dict = {"n_strokes": len(use), "n_rejected": len(strokes) - len(use)}
    for key in ("legs_v", "trunk_v", "arms_v", "handle_v", "trunk_cycle", "handle_cycle", "seat_cycle"):
        arr = np.array([s.curves[key] for s in use if key in s.curves])
        if not len(arr) or not np.isfinite(arr).all():
            continue
        out[key] = {
            "mean": np.round(np.mean(arr, axis=0), 4).tolist(),
            "sd": np.round(np.std(arr, axis=0), 4).tolist(),
        }
    metrics: dict = {}
    for k in use[0].metrics:
        v = np.array([s.metrics.get(k, np.nan) for s in use], dtype=float)
        v = v[np.isfinite(v)]
        if len(v):
            metrics[k] = float(np.median(v))
    metrics["cv_stroke_length"] = _cv([s.metrics.get("stroke_length") for s in use])
    metrics["cv_drive_time"] = _cv([s.metrics.get("drive_time") for s in use])
    metrics["cv_handle_speed"] = _cv([s.metrics.get("peak_handle_speed") for s in use])

    # ---- Force curve: fit the erg model to the averaged drive ----------
    T = float(np.mean([s.metrics["drive_time"] for s in use]))
    n = int(round(T * fps)) + 1
    # Average the drives sample by sample, skipping frames where the hands
    # were not actually tracked: a gap-filled straight line through a drive
    # looks like a change of handle speed and would distort the force fit.
    # Gaps fall at different places in different strokes, so the mean of the
    # tracked samples still covers the whole drive.
    # Each drive is first normalised to its own length (0 at the catch, 1 at
    # the finish) so that strokes of slightly different length don't create
    # steps where one of them drops out of the average.
    grid = np.linspace(0, 1, n)
    disp = np.full((len(use), n), np.nan)
    lengths = []
    for i, s in enumerate(use):
        hd = s.curves["handle_disp"]
        L = float(hd[-1]) if hd[-1] > 1e-3 else float(np.max(hd))
        lengths.append(L)
        src = np.linspace(0, 1, len(hd))
        d_i = np.interp(grid, src, hd) / L
        ok_i = np.interp(grid, src, s.curves.get("handle_ok", np.ones(len(src)))) > 0.99
        d_i[~ok_i] = np.nan
        disp[i] = d_i
    have = np.isfinite(disp).sum(axis=0)
    frac = np.where(have > 0, np.nansum(disp, axis=0) / np.maximum(have, 1), np.nan)
    frac[0], frac[-1] = 0.0, 1.0  # catch and finish are defined by the segmentation
    good = np.isfinite(frac)
    if good.sum() < 0.6 * n:  # hands lost too often: fall back to the gap-filled track
        frac = np.mean([np.interp(grid, np.linspace(0, 1, len(s.curves["handle_disp"])), s.curves["handle_disp"]) / L
                        for s, L in zip(use, lengths)], axis=0)
    else:
        frac = np.interp(np.arange(n), np.flatnonzero(good), frac[good])
    mean_disp = frac * float(np.mean(lengths))
    out["handle_tracked_pct"] = round(100.0 * float(np.mean(np.isfinite(disp))), 1)
    fit = fit_typical_drive(mean_disp, fps, drag_factor) if n >= 8 else None
    if fit is not None:
        curve = fit["force_pos"]
        period = 60.0 / metrics["stroke_rate"]
        power_fit = fit["work_j"] / period
        # Cross-check the magnitude with an energy balance, which only needs
        # handle *speed* (one derivative, so far less sensitive to tracking
        # noise than the fit, which leans on acceleration). At steady state
        # the work put in per stroke equals what air drag takes out of the
        # flywheel: P = k * w_mean^3, and w_mean is about C_EB times the
        # flywheel speed implied by the peak handle speed.
        power_eb = _energy_balance_power(metrics.get("peak_handle_speed"), drag_factor)
        quality = fit["quality"]
        check = "fit only (no energy balance)"
        power = power_fit
        if power_eb:
            # The energy balance sets the size of the curve; the fit sets its
            # shape. A big disagreement means the fit was struggling.
            r_ = power_fit / power_eb
            check = f"fit within {abs(r_ - 1) * 100:.0f}% of energy balance"
            if not 0.7 <= r_ <= 1.4:
                quality = "fair" if quality == "good" else "low"
            power = power_eb
            curve = curve * (power / power_fit)
        work = power * period
        # Stroke-to-stroke spread: scale the curve by each stroke's own
        # peak handle speed squared (drag force ~ v^2) for an honest band.
        spd = np.array([s.metrics["peak_handle_speed"] for s in use])
        rel = (spd / spd.mean()) ** 2
        band = np.std(rel) * curve
        template = IDEAL.force_template(N_NORM)
        norm = curve / curve.max()
        out["force"] = {
            "curve": np.round(curve, 1).tolist(),
            "sd": np.round(band, 1).tolist(),
            "ideal": np.round(template * curve.max(), 1).tolist(),
            "fit_rms_mm": round(fit["fit_rms_mm"], 2),
            "quality": quality,
            "take_up_pct": round(fit["take_up_pct"], 1),
            "power_fit_w": round(power_fit, 1),
            "power_energy_balance_w": round(power_eb, 1) if power_eb else None,
            "magnitude_check": check,
        }
        metrics.update({
            "peak_force": float(curve.max()),
            "peak_position_pct": 100.0 * float(np.argmax(norm)) / (N_NORM - 1),
            "force_ratio_pct": 100.0 * float(np.mean(norm)),
            "curve_similarity": 100.0 * float(np.corrcoef(norm, template)[0, 1]),
            "work_j": work,
            "power_w": power,
            "pace_500m_s": 500.0 * (2.8 / power) ** (1 / 3) if power > 1 else None,
            "catch_flywheel_rpm": fit["catch_flywheel_rpm"],
            "take_up_pct": fit["take_up_pct"],
        })
    out["metrics"] = metrics
    return out


def analyze_body(body: Body, drag_factor: float = DEFAULT_DRAG_FACTOR):
    sig = compute_signals(body)
    strokes = segment_strokes(sig, body.fps)
    for st in strokes:
        stroke_metrics(st, sig, body.fps)
        recovery_sequence(st, body, sig)
    flag_outliers(strokes, body.joint_valid.get("wrist"), body.fps)
    typ = typical_stroke(strokes, body.fps, drag_factor) if strokes else None
    return sig, strokes, typ
