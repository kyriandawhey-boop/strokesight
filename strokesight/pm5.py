"""Import real force data from a Concept2 PM5 and compare it with the video.

Video can pin down timing, body positions and power well, but the fine shape
of the force curve is not observable at 30 fps. The PM5 measures it
directly. When a rower supplies PM5 data for the same piece, we:

  1. use the real curve for the force-shape metrics (peak position, fullness,
     match to ideal) instead of the video estimate,
  2. show the real curve next to the video estimate, and
  3. report how far the video estimate was off (this is also what we need
     to calibrate the video model once enough clips come in).

Accepted inputs (forgiving on purpose, because every app exports
differently):

  * Force curves, one stroke per line, numbers separated by commas, spaces,
    semicolons or tabs. This is how PM5 force-curve data comes off the
    Bluetooth "force curve" characteristic and how most apps that record it
    (ErgData-style exports, custom loggers) write it. A header row is fine.
  * A CSV with a column whose name contains "force curve" / "forcecurve" /
    "curve", where each cell holds the list of numbers for one stroke.
  * A Concept2 Logbook stroke-data CSV (columns like "Watts", "Stroke Rate",
    "Pace (seconds)"). That has no curves, but gives real power and rate to
    check the video numbers against.

Force values from the PM5 are in pounds-force; pass units="N" if your file
is already in newtons. Points are treated as evenly spaced over the drive,
which is how the PM5 draws its force plot.
"""
from __future__ import annotations

import csv
import io
import re

import numpy as np

from .reference import IDEAL

LBF_TO_N = 4.4482216
N_NORM = 101
_NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _numbers(cell: str) -> list[float]:
    return [float(x) for x in _NUM.findall(cell)]


def _norm_header(h: str) -> str:
    return re.sub(r"[^a-z]", "", h.lower())


def parse(text: str, units: str = "lbf") -> dict:
    """Parse PM5 data. Returns {"curves": [np.ndarray...], "strokes": [...], "format": str}."""
    text = text.lstrip("﻿").strip()
    if not text:
        raise ValueError("The PM5 file is empty.")
    scale = LBF_TO_N if units.lower().startswith("lb") else 1.0
    lines = [ln for ln in text.splitlines() if ln.strip()]
    first = lines[0]
    out: dict = {"curves": [], "strokes": [], "format": "", "units_in": "lbf" if scale != 1.0 else "N"}

    # CSV with headers?
    has_header = bool(re.search(r"[A-Za-z]", first))
    if has_header:
        dialect = csv.Sniffer().sniff(first, delimiters=",;\t") if any(d in first for d in ",;\t") else csv.excel
        rows = list(csv.reader(io.StringIO("\n".join(lines)), dialect))
        hdr = [_norm_header(h) for h in rows[0]]
        body = rows[1:]
        curve_col = next((i for i, h in enumerate(hdr) if "forcecurve" in h or h in ("curve", "forceplot", "force")), None)
        col = {k: next((i for i, h in enumerate(hdr) if h.startswith(k)), None)
               for k in ("watts", "strokerate", "pace", "time", "distance", "spm", "power")}
        if curve_col is not None:
            for r in body:
                if curve_col < len(r):
                    # Curve written unquoted with the same delimiter: it
                    # spills over into the following cells.
                    spill = len(r) > len(rows[0]) and curve_col == len(rows[0]) - 1
                    vals = _numbers(" ".join(r[curve_col:]) if spill else r[curve_col])
                    if len(vals) >= 6:
                        out["curves"].append(np.array(vals) * scale)
            out["format"] = "csv with force-curve column"
        watts_i = col["watts"] if col["watts"] is not None else col["power"]
        rate_i = col["strokerate"] if col["strokerate"] is not None else col["spm"]
        if watts_i is not None or rate_i is not None:
            for r in body:
                try:
                    w = float(r[watts_i]) if watts_i is not None and r[watts_i].strip() else None
                    s = float(r[rate_i]) if rate_i is not None and r[rate_i].strip() else None
                except (ValueError, IndexError):
                    continue
                out["strokes"].append({"watts": w, "rate": s})
            if not out["format"]:
                out["format"] = "concept2 stroke data"
        if not out["format"]:
            # Header row followed by plain number rows: treat as curves.
            lines = lines[1:]
            has_header = False
    if not has_header:
        for ln in lines:
            vals = _numbers(ln)
            if len(vals) >= 6:
                out["curves"].append(np.array(vals) * scale)
        out["format"] = "force curve per line"

    if not out["curves"] and not out["strokes"]:
        raise ValueError("Couldn't find force curves or stroke data in that file. Expected one force curve per line, "
                         "a CSV with a force-curve column, or a Concept2 Logbook stroke-data CSV.")
    return out


def _resample(y: np.ndarray, n: int = N_NORM) -> np.ndarray:
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(y)), y)


def typical_curve(curves: list[np.ndarray]) -> dict:
    """Outlier-filtered average of PM5 curves (same idea as the video typical stroke)."""
    arr = np.array([_resample(c) for c in curves])
    peaks = arr.max(axis=1)
    med = np.median(peaks)
    mad = max(1.4826 * np.median(np.abs(peaks - med)), 0.05 * med)
    keep = np.abs(peaks - med) / mad <= 3.5
    if keep.sum() >= 2:
        m = np.median(arr[keep], axis=0)
        corr = np.array([np.corrcoef(a, m)[0, 1] for a in arr])
        keep &= corr >= 0.85
    if keep.sum() < max(1, len(arr) // 2):
        keep[:] = True
    use = arr[keep]
    mean = use.mean(axis=0)
    return {"mean": mean, "sd": use.std(axis=0), "n": int(keep.sum()), "n_total": len(arr)}


def shape_metrics(curve: np.ndarray) -> dict:
    template = IDEAL.force_template(N_NORM)
    norm = curve / max(curve.max(), 1e-9)
    return {
        "peak_force": float(curve.max()),
        "peak_position_pct": 100.0 * float(np.argmax(norm)) / (N_NORM - 1),
        "force_ratio_pct": 100.0 * float(np.mean(norm)),
        "curve_similarity": 100.0 * float(np.corrcoef(norm, template)[0, 1]),
    }


def merge_into_result(result: dict, pm5: dict) -> dict:
    """Add PM5 data to an analysis result and re-score with the real curve."""
    from .scoring import score

    typ = result["typical"]
    m = typ["metrics"]
    video = {k: m.get(k) for k in ("peak_force", "peak_position_pct", "force_ratio_pct", "curve_similarity",
                                   "power_w", "stroke_rate")}
    section: dict = {"format": pm5["format"], "units_in": pm5["units_in"], "video_estimate": video}

    if pm5["curves"]:
        tc = typical_curve(pm5["curves"])
        sm = shape_metrics(tc["mean"])
        section.update({
            "strokes": tc["n_total"],
            "strokes_used": tc["n"],
            "curve": np.round(tc["mean"], 1).tolist(),
            "sd": np.round(tc["sd"], 1).tolist(),
            "metrics": sm,
        })
        if video.get("peak_force"):
            section["video_peak_error_pct"] = round(100.0 * (video["peak_force"] / sm["peak_force"] - 1.0), 1)
        # Real curve replaces the estimate for the shape metrics.
        m.update({k: sm[k] for k in ("peak_position_pct", "force_ratio_pct", "curve_similarity")})
        m["peak_force"] = sm["peak_force"]
        typ.setdefault("force", {})["source"] = "pm5"

    if pm5["strokes"]:
        w = np.array([s["watts"] for s in pm5["strokes"] if s.get("watts")], dtype=float)
        r = np.array([s["rate"] for s in pm5["strokes"] if s.get("rate")], dtype=float)
        if len(w):
            section["pm5_power_w"] = round(float(np.median(w)), 1)
            if video.get("power_w"):
                section["video_power_error_pct"] = round(100.0 * (video["power_w"] / float(np.median(w)) - 1.0), 1)
            m["power_w"] = float(np.median(w))
            m["pace_500m_s"] = 500.0 * (2.8 / m["power_w"]) ** (1 / 3)
        if len(r):
            section["pm5_stroke_rate"] = round(float(np.median(r)), 1)

    result["pm5"] = section
    result["score"] = score(typ)
    s = result["summary"]
    for k in ("peak_force", "power_w", "pace_500m_s"):
        if m.get(k) is not None:
            s[k] = round(float(m[k]), 4)
    return result
