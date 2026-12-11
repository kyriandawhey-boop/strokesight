"""Stress test: run the analysis on the synthetic rower under realistic
detector failures and report how far each headline metric moves.

    python -m strokesight.stress            # table to stdout
    python -m strokesight.stress --json out.json

"Truth" is the clean synthetic run with the same rower, so the numbers show
robustness of the tracking/geometry/segmentation chain, not the accuracy of
the underlying model (that needs real clips with PM5 data).
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from .analysis import analyze_body
from .degrade import SCENARIOS, Scenario, apply
from .geometry import build_body
from .pipeline import DEMO_PRESETS
from .quality import assess
from .scoring import score
from .synthetic import synthetic_track

KEYS = [
    ("stroke_rate", "spm", 1.0),
    ("ratio", "", 0.25),
    ("stroke_length", "m", 0.06),
    ("catch_trunk_deg", "deg", 4.0),
    ("finish_trunk_deg", "deg", 4.0),
    ("peak_force", "N", 70.0),
    ("power_w", "W", 15.0),
    ("arm_break_seat_pct", "%", 15.0),
]


def run_scenario(sc: Scenario, preset: str = "good", seed: int = 3) -> dict:
    params = DEMO_PRESETS[preset]
    kw = {"seconds": sc.seconds, **sc.track_kw}
    track, world = synthetic_track(params, seed=seed, **kw)
    track = apply(track, sc.failures, seed=seed)
    out: dict = {"scenario": sc.name, "description": sc.description}
    # Ground truth from the simulator: true handle force and power.
    v = -np.gradient(world["wrist"][:, 0]) * track.fps
    out["truth"] = {"peak_force": float(np.percentile(world["force"], 99.5)),
                    "power_w": float(np.mean(world["force"] * np.clip(v, 0, None)))}
    try:
        body = build_body(track, rower_height_m=params.height_m)
        _, strokes, typ = analyze_body(body)
        if typ is None:
            raise ValueError("no strokes")
        out["strokes"] = len(strokes)
        out["metrics"] = {k: typ["metrics"].get(k) for k, *_ in KEYS}
        out["score"] = score(typ)["overall"]
        out["quality"] = assess(track, body, strokes)["grade"]
    except ValueError as e:
        out["error"] = str(e)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", default="good", choices=list(DEMO_PRESETS))
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    rows = [run_scenario(sc, a.preset, a.seed) for sc in SCENARIOS]
    base = rows[0]["metrics"]
    fails = 0
    hdr = f"{'scenario':16s} {'n':>3s} {'score':>5s} {'qual':>5s} " + " ".join(f"{k[:14]:>14s}" for k, *_ in KEYS)
    print(hdr)
    for r in rows:
        if "error" in r:
            print(f"{r['scenario']:16s} ERROR: {r['error']}")
            fails += 1
            continue
        cells = []
        for k, _, tol in KEYS:
            v, b = r["metrics"].get(k), base.get(k)
            if v is None or b is None:
                cells.append(f"{'-':>14s}")
                continue
            d = v - b
            bad = abs(d) > tol
            fails += bad
            cells.append(f"{v:7.1f}{'!' if bad else ' '}{d:+6.1f}")
        r["ok"] = not any(
            r["metrics"].get(k) is not None and base.get(k) is not None and abs(r["metrics"][k] - base[k]) > tol
            for k, _, tol in KEYS)
        print(f"{r['scenario']:16s} {r['strokes']:3d} {r['score'] or 0:5.0f} {r['quality']:>5s} " + " ".join(cells))
    print(f"\n{fails} metric(s) differ from the clean run by more than their tolerance ('!' marks them).")
    t = rows[0]["truth"]
    print(f"Simulator truth: peak force {t['peak_force']:.0f} N, power {t['power_w']:.0f} W.")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=1, default=lambda o: None if isinstance(o, float) and not math.isfinite(o) else o)
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
