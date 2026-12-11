"""Model-based handle force estimation for the typical stroke.

Why not just differentiate? The flywheel's inertia reflected to the handle is
I / r^2 ~ 330 kg. A 5 mm wobble in a wrist track becomes hundreds of newtons
of fake force once you take two derivatives of video positions. So instead we
solve the inverse problem in the *position* domain, where video is accurate,
and we do it on the typical (averaged) drive, which cancels most pixel noise.

Forward model of an air-braked erg (Concept2 style):
  * Take-up: right after the catch the handle accelerates up to the flywheel's
    surface speed (chain slack, no load on the flywheel).
  * Loaded drive: I dw/dt = F(s) r - k w^2, handle speed v = w r.
  * F(s) is a smooth single-peaked curve over normalised handle position s,
    parameterised by peak force, peak location and fullness.

We fit (peak force, peak location, fullness, flywheel speed at catch, take-up
time) by least squares between simulated and observed handle displacement,
with several starting points. Validated on the synthetic rower in tests/.

Limits: fine detail (small humps) is not observable from 30 fps video, so the
shape is deliberately smooth. Pair with PM5 force data for exact curves.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .reference import FLYWHEEL_INERTIA, SPROCKET_RADIUS

_GRID = np.linspace(0, 1, 401)


def curve_shape(s: np.ndarray, peak: float, conc: float) -> np.ndarray:
    """Skewed single-peak curve on [0, 1], normalised to max 1."""
    a = max(0.05, peak * conc)
    b = max(0.05, (1 - peak) * conc)
    s = np.asarray(s, dtype=float)
    y = (s + 0.02) ** a * (1 - s + 0.01) ** b
    return y / y.max()


def _simulate(p, n: int, fps: float, length: float, k: float, sub: int = 10) -> np.ndarray:
    I, r = FLYWHEEL_INERTIA, SPROCKET_RADIUS
    fpk, peak, conc, w0, t_take = p
    fgrid = fpk * curve_shape(_GRID, peak, conc)
    dt = 1.0 / (fps * sub)
    w, x, t = w0, 0.0, 0.0
    xs = np.zeros(n)
    for i in range(1, n):
        for _ in range(sub):
            if t < t_take:
                v = np.sin(0.5 * np.pi * t / t_take) * w * r
                w -= k * w * w / I * dt
            else:
                f = fgrid[int(min(1.0, x / length) * 400)]
                w = max(1.0, w + (f * r - k * w * w) / I * dt)
                v = w * r
            x += v * dt
            t += dt
        xs[i] = x
    return xs


# Weak Bayesian prior on the curve shape, centred on the reference template
# (peak ~40% of loaded drive). Video can only move the estimate away from it
# when the handle trajectory really demands it. Scale: 2 mm of position error
# is worth one prior standard deviation.
PRIOR_PEAK, PRIOR_PEAK_SD = 0.40, 0.12
PRIOR_CONC, PRIOR_CONC_SD = 2.85, 1.5
PRIOR_SCALE_M = 0.002


def _residual(p, n, fps, length, k, xo, prior_scale=PRIOR_SCALE_M):
    r = _simulate(p, n, fps, length, k) - xo
    prior = prior_scale * np.array([(p[1] - PRIOR_PEAK) / PRIOR_PEAK_SD, (p[2] - PRIOR_CONC) / PRIOR_CONC_SD])
    return np.concatenate([r, prior])


def fit_typical_drive(x_obs: np.ndarray, fps: float, drag_factor: float) -> dict | None:
    """Fit the force model to a typical drive.

    x_obs: handle displacement from the catch (m, increasing) sampled at the
    video frame rate, from the catch to the finish.
    """
    n = len(x_obs)
    if n < 8 or x_obs[-1] <= 0.2:
        return None
    k = drag_factor * 1e-6
    r = SPROCKET_RADIUS
    length = float(x_obs[-1])
    v = np.gradient(x_obs, 1 / fps)
    vmax = float(v.max())
    vi = int(np.argmax(v))
    # Fit until the handle slows for the finish (the clutch disengages there).
    end = n
    for i in range(vi, n):
        if v[i] < 0.85 * vmax:
            end = i
            break
    end = max(end, 8)
    xo = x_obs[:end]

    lb = [50, 0.12, 1.2, 0.3 * vmax / r, 0.02]
    ub = [3000, 0.85, 12, 1.3 * vmax / r, 0.4]
    def solve(prior_scale, starts):
        best = None
        for p0 in starts:
            try:
                sol = least_squares(lambda p: _residual(p, end, fps, length, k, xo, prior_scale), p0,
                                    bounds=(lb, ub), diff_step=1e-3, max_nfev=120)
            except Exception:
                continue
            if best is None or sol.cost < best.cost:
                best = sol
        return best

    best = solve(PRIOR_SCALE_M, [[400, pk, 3.0, 0.8 * vmax / r, 0.1] for pk in (0.3, 0.45, 0.6)])
    if best is None:
        return None
    # Empirical Bayes: if the track is noisier than the prior assumed, the
    # shape parameters are chasing noise. Re-weight the prior by the actual
    # residual level and refit from the first solution.
    rms0 = float(np.sqrt(np.mean((_simulate(best.x, end, fps, length, k) - xo) ** 2)))
    if rms0 > PRIOR_SCALE_M:
        refit = solve(2.0 * rms0, [best.x, [best.x[0], PRIOR_PEAK, PRIOR_CONC, best.x[3], best.x[4]]])
        if refit is not None:
            best = refit
    fpk, peak, conc, w0, t_take = best.x
    rms_mm = float(np.sqrt(np.mean((_simulate(best.x, end, fps, length, k) - xo) ** 2)) * 1000)

    xs = _simulate(best.x, end, fps, length, k)
    take_pos = float(np.interp(t_take, np.arange(end) / fps, xs) / length)
    # Force over the whole drive (0 = catch, 100% = finish). During take-up
    # the chain tension builds from zero, so ramp smoothly into the loaded
    # curve instead of jumping.
    s = np.linspace(0, 1, 101)
    curve = fpk * curve_shape(s, peak, conc)
    if take_pos > 0.01:
        f_take = float(np.interp(take_pos, s, curve))
        u = np.clip(s / take_pos, 0, 1)
        ramp = f_take * (u * u * (3 - 2 * u))
        curve = np.where(s < take_pos, ramp, curve)
    work = float(np.trapezoid(curve, s) * length)
    return {
        "force_pos": curve,           # N over 0..100% of handle travel
        "peak_force": float(curve.max()),
        "work_j": work,
        "catch_flywheel_rpm": float(w0 * 60 / (2 * np.pi)),
        "take_up_s": float(t_take),
        "take_up_pct": 100 * take_pos,
        "fit_rms_mm": rms_mm,
        "quality": "good" if rms_mm < 4 else ("fair" if rms_mm < 9 else "low"),
    }
