"""A kinematic rower model.

Generates realistic keypoint trajectories for a rower on an erg, with
optional technique faults, camera roll, perspective and detector noise. Used
for the tests and for the website's demo mode (no upload needed), and it can
render a simple video of the figure so the overlay renderer has something to
draw on.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .pose import LM, NUM_LANDMARKS, PoseTrack
from .reference import SEGMENT_RATIOS


@dataclass
class RowerParams:
    height_m: float = 1.83
    peak_force: float = 800.0       # N, sets drive speed (stroke rate follows from ratio)
    ratio: float = 2.0            # recovery / drive
    catch_trunk_deg: float = 25.0
    finish_trunk_deg: float = -14.0
    # Drive sequencing windows (fraction of drive) for legs / trunk / arms.
    legs_window: tuple[float, float] = (0.0, 0.68)
    trunk_window: tuple[float, float] = (0.22, 0.88)
    arms_window: tuple[float, float] = (0.58, 1.0)
    # Faults
    shoot_slide: float = 0.0      # 0..1, trunk opens late and closes first
    early_arms: float = 0.0       # 0..1, arms start bending at the catch
    rush_slide: float = 0.0       # 0..1, legs come up early on the recovery
    over_compress_deg: float = 0.0
    stroke_jitter: float = 0.02   # stroke-to-stroke variation
    peak_pos: float = 0.40        # where the force curve peaks (fraction of drive)


def _smooth(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def _win(s: np.ndarray, w: tuple[float, float]) -> np.ndarray:
    return _smooth((s - w[0]) / max(1e-6, w[1] - w[0]))


def _two_link(base: np.ndarray, tip: np.ndarray, l1: float, l2: float, bend_up: bool) -> np.ndarray:
    """Middle joint for a 2-link chain from base to tip."""
    d = tip - base
    dist = np.linalg.norm(d, axis=1, keepdims=True)
    dist_c = np.clip(dist, 1e-6, l1 + l2 - 1e-6)
    a = (l1 ** 2 - l2 ** 2 + dist_c ** 2) / (2 * dist_c)
    h = np.sqrt(np.clip(l1 ** 2 - a ** 2, 0, None))
    u = d / dist
    perp = np.column_stack([-u[:, 1], u[:, 0]])
    sign = 1.0 if bend_up else -1.0
    return base + u * a + sign * perp * h


_LAST_F = [np.zeros(1)]


def _drive_profile(fps: float, length: float, w0: float, drag_factor: float, peak_force: float,
                   peak_pos: float = 0.40) -> tuple[np.ndarray, float]:
    """Handle displacement fraction per frame over one drive, and end flywheel speed.

    Forward-simulates the erg: an ideal-shaped force F(s) drives the flywheel
    (I dw/dt = F r - k w^2) and the handle moves at v = w r once the chain is
    loaded. A short take-up at the catch accelerates the handle up to the
    flywheel's speed. The drive ends when the handle has covered `length`,
    so drive time comes out of the physics. The force shape is laid out over
    handle position (as on the PM5 force curve).
    """
    from .reference import FLYWHEEL_INERTIA as I, SPROCKET_RADIUS as r
    k = drag_factor * 1e-6
    sub = 20
    dt = 1.0 / (fps * sub)
    a, b = 1.15 * (peak_pos / 0.40), 1.7
    take_t = 0.09
    w, x, t = w0, 0.0, 0.0
    xs = []
    fs = []
    while x < length and t < 3.0:
        if t < take_t:
            v = np.sin(0.5 * np.pi * t / take_t) * w * r
            w -= k * w * w / I * dt
            f = 0.0
        else:
            s = min(1.0, x / length)
            f = peak_force * ((s + 0.02) ** a * (1.0 - s + 0.01) ** b) / _shape_max(a, b)
            w = max(1.0, w + (f * r - k * w * w) / I * dt)
            v = w * r
        x += v * dt
        t += dt
        xs.append(x)
        fs.append(f)
    fs = np.array(fs[sub - 1::sub])
    xs = np.array(xs[sub - 1::sub])
    if len(xs) == 0 or xs[-1] < length:
        xs = np.append(xs, length)
        fs = np.append(fs, 0.0)
    _LAST_F[0] = np.concatenate([[0.0], fs])
    return np.clip(np.concatenate([[0.0], xs]) / length, 0, 1), w


def _shape_max(a: float, b: float) -> float:
    s = np.linspace(0, 1, 501)
    return float(((s + 0.02) ** a * (1.0 - s + 0.01) ** b).max())


def _retime(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """For each target progress p, the sample position where q reaches it."""
    q = np.maximum.accumulate(q)
    q = q + np.linspace(0, 1e-6, len(q))
    return np.interp(p, q, np.linspace(0, 1, len(q)))


def simulate_world(p: RowerParams, seconds: float, fps: float, seed: int = 0) -> dict[str, np.ndarray]:
    """Joint trajectories in metres (x toward the feet, y up)."""
    rng = np.random.default_rng(seed)
    H = p.height_m
    thigh, shank = SEGMENT_RATIOS["thigh"] * H, SEGMENT_RATIOS["shank"] * H
    uarm, farm = SEGMENT_RATIOS["upper_arm"] * H, SEGMENT_RATIOS["forearm"] * H
    trunk_len = SEGMENT_RATIOS["trunk"] * H
    ankle = np.array([0.0, 0.10])
    hip_y = 0.30
    handle_y = hip_y + 0.38
    drawn_ext = 0.18

    def _handle_x(hipx, trunk_deg, arm_e):
        th_ = np.radians(trunk_deg)
        sx = hipx + trunk_len * np.sin(th_)
        sy = hip_y + trunk_len * np.cos(th_)
        full_ = np.sqrt(np.clip((uarm + farm) ** 2 * 0.995 - (sy - handle_y) ** 2, 1e-6, None))
        return sx + drawn_ext + (full_ - drawn_ext) * arm_e

    n = int(seconds * fps)
    t = np.arange(n) / fps
    # Build a per-frame phase description stroke by stroke.
    hip_x = np.zeros(n)
    trunk = np.zeros(n)
    arm_ext = np.zeros(n)  # 1 = arms straight, 0 = fully drawn in
    true_force = np.zeros(n)
    i = 0
    w0 = 110.0
    while i < n:
        # Catch / finish geometry with a bit of variation.
        shin_c = np.radians(p.over_compress_deg * -1 + rng.normal(0, 1.0))
        knee_c = ankle + shank * np.array([-np.sin(shin_c), np.cos(shin_c)])
        dy = hip_y - knee_c[1]
        hx_c = knee_c[0] - np.sqrt(max(thigh ** 2 - dy ** 2, 1e-6))
        reach = np.hypot(thigh + shank, hip_y - ankle[1]) * 0.985
        hx_f = ankle[0] - np.sqrt(reach ** 2 - (hip_y - ankle[1]) ** 2)
        tc = p.catch_trunk_deg + rng.normal(0, 1.0)
        tf = p.finish_trunk_deg + rng.normal(0, 1.0)

        # Fine parametrisation of the drive by "sequence time" u in [0, 1].
        u = np.linspace(0, 1, 400)
        aw = p.arms_window
        if p.early_arms > 0:
            aw = (aw[0] * (1 - p.early_arms), aw[1])
        legs0, tr0, arms0 = _win(u, p.legs_window), _win(u, p.trunk_window), _win(u, aw)
        if p.shoot_slide > 0:
            tr0 = tr0 - p.shoot_slide * 0.35 * np.sin(np.pi * np.clip(u / 0.45, 0, 1))
        hx_u = _handle_x(hx_c + (hx_f - hx_c) * legs0, tc + (tf - tc) * tr0, 1 - arms0)
        q = (hx_u[0] - hx_u) / (hx_u[0] - hx_u[-1])
        length = float(hx_u[0] - hx_u[-1])
        # Physics: drive time comes from force + flywheel. The flywheel speed
        # at the catch is what is left after the previous drive's end speed
        # decays through the recovery (iterate to a periodic steady state).
        fpk = p.peak_force * (1 + rng.normal(0, p.stroke_jitter * 1.5))
        k_dr = 120e-6
        for _ in range(12):
            prog, w_end = _drive_profile(fps, length, w0, 120, fpk, p.peak_pos)
            drive = (len(prog) - 1) / fps
            rec = drive * p.ratio * (1 + rng.normal(0, p.stroke_jitter * 0.5))
            w0_new = 1.0 / (1.0 / w_end + k_dr / 0.1001 * rec)
            if abs(w0_new - w0) < 0.05:
                w0 = w0_new
                break
            w0 = w0_new
        nd = len(prog)
        nr = max(4, int(rec * fps))
        u_eff = _retime(q, prog)
        legs = np.interp(u_eff, u, legs0)
        tr = np.interp(u_eff, u, tr0)
        arms = np.interp(u_eff, u, arms0)
        seg_hip = hx_c + (hx_f - hx_c) * legs
        seg_trunk = tc + (tf - tc) * tr
        seg_arm = 1 - arms

        s2 = np.linspace(0, 1, nr, endpoint=False)
        ra = _win(s2, (0.0, 0.25))
        rb = _win(s2, (0.12, 0.45))
        legs_start = 0.35 * (1 - p.rush_slide)
        rl = _win(s2, (legs_start, 1.0))
        rec_hip = hx_f + (hx_c - hx_f) * rl
        rec_trunk = tf + (tc - tf) * rb
        rec_arm = ra

        chunk_hip = np.concatenate([seg_hip, rec_hip])
        chunk_tr = np.concatenate([seg_trunk, rec_trunk])
        chunk_arm = np.concatenate([seg_arm, rec_arm])
        m = min(len(chunk_hip), n - i)
        hip_x[i:i + m] = chunk_hip[:m]
        trunk[i:i + m] = chunk_tr[:m]
        arm_ext[i:i + m] = chunk_arm[:m]
        chunk_f = np.concatenate([_LAST_F[0][:nd], np.zeros(nr)])
        true_force[i:i + m] = chunk_f[:m]
        i += m

    hip = np.column_stack([hip_x, np.full(n, hip_y)])
    th = np.radians(trunk)
    shoulder = hip + trunk_len * np.column_stack([np.sin(th), np.cos(th)])
    # Handle: on a horizontal line; distance from shoulder set by arm extension.
    dy = shoulder[:, 1] - handle_y
    full = np.sqrt(np.clip((uarm + farm) ** 2 * 0.995 - dy ** 2, 1e-6, None))
    drawn = np.full(n, drawn_ext)
    ext = drawn + (full - drawn) * arm_ext
    handle = np.column_stack([shoulder[:, 0] + ext, np.full(n, handle_y)])
    elbow = _two_link(shoulder, handle, uarm, farm, bend_up=False)
    knee = _two_link(hip, np.tile(ankle, (n, 1)), thigh, shank, bend_up=True)
    head = shoulder + 0.22 * np.column_stack([np.sin(th) * 0.6 + 0.08, np.cos(th)])
    ankle_arr = np.tile(ankle, (n, 1))
    return {
        "shoulder": shoulder, "elbow": elbow, "wrist": handle, "hip": hip, "knee": knee,
        "ankle": ankle_arr, "heel": ankle_arr + [-0.04, -0.04], "foot": ankle_arr + [0.16, 0.02],
        "ear": head, "nose": head + [0.08, -0.02],
        "force": true_force,
    }


def project(world: dict[str, np.ndarray], width: int, height: int, px_per_m: float,
            roll_deg: float = 0.0, x_scale: float = 1.0, facing_right: bool = True,
            noise_px: float = 1.5, dropout: float = 0.01, seed: int = 0) -> np.ndarray:
    """World coordinates -> (T, 33, 3) MediaPipe-style keypoints."""
    rng = np.random.default_rng(seed)
    n = len(world["hip"])
    kp = np.zeros((n, NUM_LANDMARKS, 3), dtype=np.float32)
    kp[:, :, 2] = 0.2
    th = np.radians(roll_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    cx, cy = width * 0.62, height * 0.80

    def to_px(v):
        x = v[:, 0] * x_scale * (1 if facing_right else -1)
        y = v[:, 1]
        xy = np.column_stack([x, y]) @ R.T
        return np.column_stack([cx + xy[:, 0] * px_per_m - (0 if facing_right else 0), cy - xy[:, 1] * px_per_m])

    near = "l_" if facing_right else "r_"
    far = "r_" if facing_right else "l_"
    for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "foot", "ear"):
        pxy = to_px(world[j])
        kp[:, LM[near + j], :2] = pxy + rng.normal(0, noise_px, pxy.shape)
        kp[:, LM[near + j], 2] = rng.uniform(0.85, 0.99, n)
        kp[:, LM[far + j], :2] = pxy + [6, -3] + rng.normal(0, noise_px * 2.5, pxy.shape)
        kp[:, LM[far + j], 2] = rng.uniform(0.3, 0.6, n)
    kp[:, LM["nose"], :2] = to_px(world["nose"])
    kp[:, LM["nose"], 2] = 0.9
    drop = rng.random((n, NUM_LANDMARKS)) < dropout
    kp[drop, 2] = 0.05
    return kp


def synthetic_track(params: RowerParams | None = None, seconds: float = 20.0, fps: float = 30.0,
                    width: int = 1280, height: int = 720, roll_deg: float = 2.0, x_scale: float = 0.94,
                    seed: int = 7, facing_right: bool = True, px_scale: float = 1.0) -> tuple[PoseTrack, dict]:
    params = params or RowerParams()
    world = simulate_world(params, seconds, fps, seed)
    kp = project(world, width, height, px_per_m=height / 2.6 * px_scale, roll_deg=roll_deg, x_scale=x_scale,
                 facing_right=facing_right, seed=seed)
    return PoseTrack(keypoints=kp, fps=fps, width=width, height=height, source="synthetic"), world


# ---------------------------------------------------------------------------
# Render a plain video of the synthetic rower, for demo playback.
# ---------------------------------------------------------------------------
def render_synthetic_frames(track: PoseTrack):
    """Yield BGR frames showing a simple erg and a filled-in figure."""
    w, h = track.width, track.height
    kp = track.keypoints
    base = np.full((h, w, 3), (246, 242, 238), dtype=np.uint8)
    # Floor gradient
    for y in range(int(h * 0.82), h):
        base[y, :] = (226, 221, 214)
    ank = np.nanmedian(kp[:, LM["l_ankle"], :2], axis=0)
    hip = kp[:, LM["l_hip"], :2]
    rail_y = int(np.nanmedian(hip[:, 1]) + h * 0.035)
    x_min = int(np.nanmin(hip[:, 0]) - w * 0.08)
    x_max = int(ank[0] + w * 0.16)
    cv2.line(base, (x_min, rail_y), (x_max, rail_y), (90, 90, 96), 10, cv2.LINE_AA)
    cv2.line(base, (x_min + 20, rail_y), (x_min + 20, int(h * 0.86)), (70, 70, 76), 8, cv2.LINE_AA)
    fly_c = (int(ank[0] + w * 0.12), int(rail_y - h * 0.10))
    cv2.circle(base, fly_c, int(h * 0.11), (60, 60, 66), -1, cv2.LINE_AA)
    cv2.circle(base, fly_c, int(h * 0.11), (40, 40, 44), 4, cv2.LINE_AA)
    cv2.line(base, (fly_c[0], fly_c[1] + int(h * 0.1)), (fly_c[0] + 10, int(h * 0.86)), (70, 70, 76), 8, cv2.LINE_AA)
    foot_px = (int(ank[0]), int(ank[1]))
    cv2.rectangle(base, (foot_px[0] - 30, foot_px[1] - 50), (foot_px[0] + 50, foot_px[1] + 20), (110, 110, 118), -1)

    skin, shirt, shorts = (150, 175, 210), (170, 90, 40), (60, 50, 45)
    for i in range(track.n_frames):
        f = base.copy()
        P = {k: tuple(int(v) for v in kp[i, LM["l_" + k], :2]) for k in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "ear")}
        seat = (P["hip"][0], rail_y - 12)
        cv2.rectangle(f, (seat[0] - 40, seat[1] - 10), (seat[0] + 40, seat[1] + 8), (50, 50, 56), -1)
        # chain to flywheel
        cv2.line(f, P["wrist"], (fly_c[0] - 20, fly_c[1]), (40, 40, 40), 2, cv2.LINE_AA)
        t = max(8, int(h * 0.028))
        cv2.line(f, P["hip"], P["knee"], shorts, int(t * 1.8), cv2.LINE_AA)
        cv2.line(f, P["knee"], P["ankle"], skin, int(t * 1.3), cv2.LINE_AA)
        cv2.line(f, P["hip"], P["shoulder"], shirt, int(t * 2.4), cv2.LINE_AA)
        cv2.line(f, P["shoulder"], P["elbow"], shirt, int(t * 1.1), cv2.LINE_AA)
        cv2.line(f, P["elbow"], P["wrist"], skin, int(t * 0.9), cv2.LINE_AA)
        cv2.circle(f, P["ear"], int(t * 1.6), skin, -1, cv2.LINE_AA)
        cv2.line(f, (P["wrist"][0] - 4, P["wrist"][1] - 14), (P["wrist"][0] + 4, P["wrist"][1] + 14), (30, 30, 30), 6, cv2.LINE_AA)
        yield f
