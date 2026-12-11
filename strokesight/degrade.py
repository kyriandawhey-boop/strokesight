"""Realistic pose-detector failure modes, applied to clean keypoints.

Real MediaPipe output on erg footage goes wrong in a handful of recurring
ways. This module reproduces them on top of the synthetic rower so the rest
of the pipeline can be stress-tested without real clips:

  - jitter            keypoints wobble by ~1% of body size every frame
  - left/right swaps  in a side view the near and far limbs overlap, and the
                      model swaps their labels for a few frames at a time
  - wrist dropouts    the hands vanish as they pass the knees, or behind the
                      erg's monitor arm, for a few tenths of a second
  - lost frames       the detector returns nothing for a short burst
  - ghosts            a coach or a second rower briefly steals the track
  - idle lead-in      the clip starts with the rower sitting still
  - partial strokes   the clip starts and ends mid-stroke

Each failure is a function (T, 33, 3) -> (T, 33, 3) with an rng, so they can
be stacked. `SCENARIOS` lists named combinations used by the stress test.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .pose import LM, PoseTrack

PAIRS = [(LM["l_" + j], LM["r_" + j]) for j in
         ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "foot", "ear")]


def _body_scale(kp: np.ndarray) -> float:
    d = np.linalg.norm(kp[:, LM["l_shoulder"], :2] - kp[:, LM["l_hip"], :2], axis=1)
    return float(np.nanmedian(d)) if np.isfinite(d).any() else 100.0


def _bursts(n: int, rate_per_s: float, fps: float, min_len: int, max_len: int,
            rng: np.random.Generator) -> list[tuple[int, int]]:
    out = []
    i = 0
    p = rate_per_s / fps
    while i < n:
        if rng.random() < p:
            L = int(rng.integers(min_len, max_len + 1))
            out.append((i, min(n, i + L)))
            i += L
        i += 1
    return out


def jitter(kp, fps, rng, frac: float = 0.012):
    kp = kp.copy()
    s = _body_scale(kp) * frac
    kp[:, :, :2] += rng.normal(0, s, kp[:, :, :2].shape)
    return kp


def lr_swaps(kp, fps, rng, rate: float = 0.5, max_len_s: float = 0.4):
    kp = kp.copy()
    for a, b in _bursts(len(kp), rate, fps, 2, max(3, int(max_len_s * fps)), rng):
        for l, r in PAIRS:
            kp[a:b, [l, r]] = kp[a:b, [r, l]]
    return kp


def wrist_dropouts(kp, fps, rng, rate: float = 0.35, max_len_s: float = 0.35):
    """Hands vanish (low confidence, position drifts) in short bursts.

    Biased toward the moment the hands pass over the knees, which is when the
    model most often loses them on real footage.
    """
    kp = kp.copy()
    w, k = LM["l_wrist"], LM["l_knee"]
    near_knee = np.abs(kp[:, w, 0] - kp[:, k, 0]) < 0.5 * _body_scale(kp)
    spans = _bursts(len(kp), rate, fps, 2, max(3, int(max_len_s * fps)), rng)
    idx = np.flatnonzero(near_knee)
    if len(idx):
        for _ in range(int(rate * len(kp) / fps * 0.5)):
            c = int(rng.choice(idx))
            spans.append((c, min(len(kp), c + int(rng.integers(2, max(3, int(max_len_s * fps)))))))
    for a, b in spans:
        for j in (LM["l_wrist"], LM["r_wrist"], LM["l_elbow"], LM["r_elbow"]):
            kp[a:b, j, 2] = rng.uniform(0.02, 0.25, b - a)
            kp[a:b, j, :2] += rng.normal(0, 0.3 * _body_scale(kp), (b - a, 2))
    return kp


def lost_frames(kp, fps, rng, rate: float = 0.15, max_len_s: float = 0.5):
    kp = kp.copy()
    for a, b in _bursts(len(kp), rate, fps, 1, max(2, int(max_len_s * fps)), rng):
        kp[a:b] = np.nan
    return kp


def ghosts(kp, fps, rng, rate: float = 0.1, max_len_s: float = 0.2):
    """Another person's skeleton replaces the rower for a few frames."""
    kp = kp.copy()
    s = _body_scale(kp)
    for a, b in _bursts(len(kp), rate, fps, 1, max(2, int(max_len_s * fps)), rng):
        off = np.array([rng.choice([-1, 1]) * rng.uniform(1.5, 3.0) * s, rng.uniform(-1.0, 0.2) * s])
        kp[a:b, :, :2] += off
        kp[a:b, :, 2] = np.minimum(kp[a:b, :, 2], 0.7)
    return kp


def idle_lead_in(kp, fps, rng, seconds: float = 3.0):
    """Rower sits still at the finish-ish position before starting."""
    n0 = int(seconds * fps)
    first = kp[:1].repeat(n0, axis=0).copy()
    first[:, :, :2] += rng.normal(0, 0.8, first[:, :, :2].shape)
    return np.concatenate([first, kp], axis=0)


def trim(kp, fps, rng, start_s: float = 0.7, end_s: float = 0.9):
    a, b = int(start_s * fps), len(kp) - int(end_s * fps)
    return kp[a:b].copy()


def camera_pan(kp, fps, rng, amp_frac: float = 0.8, period_s: float = 9.0):
    """Slow camera drift, like a hand-held phone or a dolly shot in stock footage.

    Every keypoint shifts by the same slowly varying offset (up to ~0.8 torso
    lengths sideways and a third of that vertically).
    """
    kp = kp.copy()
    s = _body_scale(kp)
    t = np.arange(len(kp)) / fps
    dx = amp_frac * s * np.sin(2 * np.pi * t / period_s)
    dy = 0.3 * amp_frac * s * np.sin(2 * np.pi * t / (1.7 * period_s) + 1.0)
    kp[:, :, 0] += dx[:, None]
    kp[:, :, 1] += dy[:, None]
    return kp


def angled_view(kp, fps, rng, width_frac: float = 0.55):
    """Camera swung round toward the front: the far shoulder and hip separate
    from the near ones, as in three-quarter stock shots."""
    kp = kp.copy()
    s = _body_scale(kp)
    for near, far in ((LM["l_shoulder"], LM["r_shoulder"]), (LM["l_hip"], LM["r_hip"])):
        frac = width_frac if near == LM["l_shoulder"] else width_frac * 0.65
        kp[:, far, 0] = kp[:, near, 0] - frac * s
        kp[:, far, 2] = np.maximum(kp[:, far, 2], 0.8)
        kp[:, near, 2] = np.maximum(kp[:, near, 2], 0.8)
    return kp


Failure = Callable[[np.ndarray, float, np.random.Generator], np.ndarray]


@dataclass
class Scenario:
    name: str
    description: str
    failures: list[Failure] = field(default_factory=list)
    track_kw: dict = field(default_factory=dict)   # passed to synthetic_track
    seconds: float = 24.0


def apply(track: PoseTrack, failures: list[Failure], seed: int = 0) -> PoseTrack:
    rng = np.random.default_rng(seed)
    kp = track.keypoints.astype(np.float32)
    for f in failures:
        kp = f(kp, track.fps, rng)
    return PoseTrack(keypoints=kp.astype(np.float32), fps=track.fps, width=track.width,
                     height=track.height, source=track.source + "+degraded")


SCENARIOS: list[Scenario] = [
    Scenario("clean", "Synthetic rower, light noise (baseline)"),
    Scenario("jitter", "Keypoints wobble ~1.5% of body size", [lambda k, f, r: jitter(k, f, r, 0.015)]),
    Scenario("lr-swaps", "Near/far limb labels swap in bursts", [lr_swaps]),
    Scenario("wrist-dropouts", "Hands lost over the knees and at random", [wrist_dropouts]),
    Scenario("lost-frames", "Detector returns nothing for short bursts", [lost_frames]),
    Scenario("ghosts", "Another person briefly steals the track", [ghosts]),
    Scenario("idle-start", "3 s sitting still before rowing", [idle_lead_in]),
    Scenario("mid-stroke-cut", "Clip starts and ends mid-stroke", [trim]),
    Scenario("facing-left", "Rower faces left, camera tilted -4 deg",
             track_kw={"facing_right": False, "roll_deg": -4.0}),
    Scenario("off-square", "Camera ~30 deg off square", track_kw={"x_scale": 0.87}),
    Scenario("25fps", "PAL phone footage at 25 fps", track_kw={"fps": 25.0}),
    Scenario("60fps", "60 fps slow-mo capable phone", track_kw={"fps": 60.0}),
    Scenario("small-in-frame", "Rower only ~1/3 of frame height, noisier",
             [lambda k, f, r: jitter(k, f, r, 0.02)], track_kw={"px_scale": 0.45}),
    Scenario("camera-pan", "Hand-held camera drifting sideways and up/down", [camera_pan]),
    Scenario("short-clip", "Only ~10 s of rowing", seconds=10.0),
    Scenario("everything", "All of the above failure modes at once",
             [lambda k, f, r: jitter(k, f, r, 0.012), lr_swaps, wrist_dropouts, lost_frames, ghosts,
              idle_lead_in, trim], track_kw={"roll_deg": 3.0, "x_scale": 0.92}),
]
