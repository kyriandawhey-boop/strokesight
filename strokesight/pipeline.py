"""End-to-end pipeline: video (or synthetic demo) -> results JSON + annotated video."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import __version__
from .analysis import N_NORM, analyze_body
from .geometry import build_body
from .pose import PoseEstimator, PoseTrack, iter_frames
from .quality import assess
from .reference import DEFAULT_DRAG_FACTOR, IDEAL
from .render import draw_overlay, phase_array, write_video
from .scoring import score
from .synthetic import RowerParams, render_synthetic_frames, synthetic_track

Progress = Callable[[str, float], None]


@dataclass
class Options:
    rower_height_m: float = 1.80
    drag_factor: float = DEFAULT_DRAG_FACTOR
    render_video: bool = True
    max_side: int = 1280


def _clean(o):
    """Make numpy-heavy structures JSON-safe (NaN -> None)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not math.isfinite(f) else round(f, 4)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def analyze_track(track: PoseTrack, opts: Options, out_dir: Path, progress: Progress,
                  frames_factory: Callable[[], object] | None = None) -> dict:
    progress("Calibrating camera & body", 0.0)
    body = build_body(track, rower_height_m=opts.rower_height_m)
    progress("Calibrating camera & body", 1.0)

    progress("Segmenting strokes & fitting force model", 0.0)
    sig, strokes, typ = analyze_body(body, opts.drag_factor)
    if not strokes or typ is None:
        q = assess(track, body, strokes)
        tips = " ".join(i["fix"] for i in q["issues"][:2])
        raise ValueError(
            "No complete strokes were found. Make sure the clip shows at least 3 full strokes, "
            "filmed from the side with the rower's whole body and the handle in view." + (f" {tips}" if tips else "")
        )
    progress("Segmenting strokes & fitting force model", 1.0)

    progress("Scoring against the ideal stroke", 0.0)
    sc = score(typ)
    progress("Scoring against the ideal stroke", 1.0)

    video_name = None
    if opts.render_video and frames_factory is not None:
        progress("Rendering annotated video", 0.0)
        phase, sidx = phase_array(body.n, strokes)

        def gen():
            for i, fr in enumerate(frames_factory()):
                if i >= body.n:
                    break
                yield draw_overlay(fr, i, body, sig, phase, sidx, strokes)
                if i % 10 == 0:
                    progress("Rendering annotated video", i / max(1, body.n))

        video_name = "annotated.mp4"
        write_video(gen(), out_dir / video_name, track.fps)
        progress("Rendering annotated video", 1.0)

    phase, _ = phase_array(body.n, strokes)
    step = max(1, int(round(track.fps / 15)))  # ~15 Hz series for charts
    series = {
        "t": body.t[::step],
        "handle_x": sig.handle_x[::step],
        "seat_x": sig.seat_x[::step],
        "trunk_deg": sig.trunk_deg[::step],
        "knee_deg": sig.knee_deg[::step],
        "handle_v": -sig.handle_v[::step],
        "phase": phase[::step],
    }
    stroke_rows = []
    for s in strokes:
        m = s.metrics
        stroke_rows.append({
            "index": s.index + 1,
            "t_catch": s.catch / track.fps,
            "rate": m.get("stroke_rate"),
            "drive_time": m.get("drive_time"),
            "recovery_time": m.get("recovery_time"),
            "ratio": m.get("ratio"),
            "length": m.get("stroke_length"),
            "catch_trunk": m.get("catch_trunk_deg"),
            "finish_trunk": m.get("finish_trunk_deg"),
            "peak_speed": m.get("peak_handle_speed"),
            "outlier": s.outlier,
        })

    result = {
        "version": __version__,
        "source": track.source,
        "video": {"fps": track.fps, "frames": track.n_frames, "width": track.width, "height": track.height,
                  "duration_s": track.n_frames / track.fps},
        "annotated_video": video_name,
        "settings": {"rower_height_m": opts.rower_height_m, "drag_factor": opts.drag_factor},
        "calibration": body.calibration.to_dict(),
        "quality": assess(track, body, strokes),
        "summary": {
            "strokes_detected": len(strokes),
            "strokes_used": typ["n_strokes"],
            "stroke_rate": typ["metrics"].get("stroke_rate"),
            "ratio": typ["metrics"].get("ratio"),
            "drive_time": typ["metrics"].get("drive_time"),
            "recovery_time": typ["metrics"].get("recovery_time"),
            "stroke_length": typ["metrics"].get("stroke_length"),
            "power_w": typ["metrics"].get("power_w"),
            "pace_500m_s": typ["metrics"].get("pace_500m_s"),
            "peak_force": typ["metrics"].get("peak_force"),
            "work_j": typ["metrics"].get("work_j"),
            "peak_handle_speed": typ["metrics"].get("peak_handle_speed"),
        },
        "score": sc,
        "typical": typ,
        "ideal": {
            "force_template": IDEAL.force_template(N_NORM),
            "ratio_band": IDEAL.ratio_band(typ["metrics"].get("stroke_rate", 24)).__dict__,
        },
        "strokes": stroke_rows,
        "series": series,
    }
    result = _clean(result)
    (out_dir / "result.json").write_text(json.dumps(result))
    return result


def analyze_video(path: str | Path, out_dir: str | Path, opts: Options | None = None,
                  progress: Progress | None = None) -> dict:
    opts = opts or Options()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress = progress or (lambda *_: None)
    progress("Detecting body keypoints", 0.0)
    with PoseEstimator() as est:
        track = est.process(path, progress=lambda f: progress("Detecting body keypoints", f), max_side=opts.max_side)
    np.save(out_dir / "keypoints.npy", track.keypoints)
    return analyze_track(track, opts, out_dir, progress, lambda: iter_frames(path, opts.max_side))


DEMO_PRESETS = {
    "good": RowerParams(peak_force=470, ratio=2.1),
    "needs-work": RowerParams(peak_force=180, ratio=1.2, early_arms=0.9, shoot_slide=0.9, rush_slide=0.9,
                              catch_trunk_deg=9, finish_trunk_deg=-31, over_compress_deg=9, peak_pos=0.22,
                              stroke_jitter=0.05),
}


def analyze_demo(preset: str, out_dir: str | Path, opts: Options | None = None,
                 progress: Progress | None = None) -> dict:
    opts = opts or Options(rower_height_m=1.83)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress = progress or (lambda *_: None)
    params = DEMO_PRESETS.get(preset, DEMO_PRESETS["good"])
    progress("Detecting body keypoints", 0.0)
    track, _ = synthetic_track(params, seconds=24, fps=30, width=1280, height=720)
    progress("Detecting body keypoints", 1.0)
    return analyze_track(track, opts, out_dir, progress, lambda: render_synthetic_frames(track))
