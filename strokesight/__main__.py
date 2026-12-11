"""Command line: analyse one clip or a whole folder of clips.

    python -m strokesight clip.mp4 --height 183 --drag 120
    python -m strokesight clips/ --out runs/ --no-video
    python -m strokesight clip.mp4 --pm5 clip_forcecurves.csv

For a folder, every video is analysed and a summary.csv is written with one
row per clip (score, rate, ratio, power, tracking grade, ...). If a file with
the same name as the clip plus "_pm5.csv" / ".pm5.csv" / ".pm5.txt" sits
next to it, it is merged automatically, and the summary gets video-vs-PM5
error columns. That table is what we need to calibrate the model on real
footage.

Per-clip heights can be given in a heights.csv in the folder
(columns: file,height_cm[,drag_factor]).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")       # quieten MediaPipe's native logging
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from .pipeline import Options, _clean, analyze_video  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
SUMMARY_COLS = [
    "file", "status", "seconds", "tracking_grade", "tracking_score", "view_angle_deg", "strokes", "score", "grade",
    "stroke_rate", "ratio", "stroke_length", "power_w", "peak_force", "catch_trunk_deg", "finish_trunk_deg",
    "pm5_power_w", "video_power_error_pct", "video_peak_error_pct", "error",
]


def _find_pm5(video: Path) -> Path | None:
    for suffix in ("_pm5.csv", ".pm5.csv", ".pm5.txt", "_pm5.txt"):
        p = video.with_name(video.stem + suffix)
        if p.exists():
            return p
    return None


def _heights(folder: Path) -> dict[str, dict]:
    p = folder / "heights.csv"
    if not p.exists():
        return {}
    out = {}
    with p.open() as fh:
        for row in csv.DictReader(fh):
            out[row["file"].strip()] = row
    return out


def run_one(video: Path, out_dir: Path, opts: Options, pm5_path: Path | None, pm5_units: str, quiet: bool) -> dict:
    t0 = time.time()
    last = [""]

    def progress(stage: str, frac: float):
        if quiet:
            return
        msg = f"  {stage}: {frac * 100:3.0f}%"
        if msg != last[0]:
            print("\r" + msg.ljust(60), end="", file=sys.stderr, flush=True)
            last[0] = msg

    row: dict = {"file": video.name}
    try:
        res = analyze_video(video, out_dir, opts, progress)
        if pm5_path:
            from .pm5 import merge_into_result, parse
            res = merge_into_result(res, parse(pm5_path.read_text(errors="replace"), pm5_units))
            (out_dir / "result.json").write_text(json.dumps(_clean(res)))
        s, q = res["summary"], res.get("quality", {})
        m = res["typical"]["metrics"]
        pm = res.get("pm5", {})
        row.update({
            "status": "ok", "tracking_grade": q.get("grade"), "tracking_score": q.get("score"),
            "view_angle_deg": q.get("view_angle_deg"),
            "strokes": s.get("strokes_used"), "score": res["score"].get("overall"), "grade": res["score"].get("grade"),
            "stroke_rate": s.get("stroke_rate"), "ratio": s.get("ratio"), "stroke_length": s.get("stroke_length"),
            "power_w": pm.get("video_estimate", {}).get("power_w", s.get("power_w")),
            "peak_force": pm.get("video_estimate", {}).get("peak_force", s.get("peak_force")),
            "catch_trunk_deg": m.get("catch_trunk_deg"), "finish_trunk_deg": m.get("finish_trunk_deg"),
            "pm5_power_w": pm.get("pm5_power_w"), "video_power_error_pct": pm.get("video_power_error_pct"),
            "video_peak_error_pct": pm.get("video_peak_error_pct"),
        })
    except Exception as e:  # keep going through a batch
        row.update({"status": "error", "error": str(e)})
    row["seconds"] = round(time.time() - t0, 1)
    if not quiet:
        print("\r".ljust(62), end="\r", file=sys.stderr)
    return row


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.2f}"
    return "" if v is None else str(v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokesight", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="a video file or a folder of videos")
    ap.add_argument("--out", default="runs", help="output folder (default: runs/)")
    ap.add_argument("--height", type=float, default=180, help="rower height in cm (default 180)")
    ap.add_argument("--drag", type=float, default=120, help="PM5 drag factor (default 120)")
    ap.add_argument("--pm5", help="PM5 force-curve / stroke-data file (single clip only)")
    ap.add_argument("--pm5-units", default="lbf", choices=["lbf", "N"], help="units of PM5 force values")
    ap.add_argument("--no-video", action="store_true", help="skip rendering the annotated video (much faster)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    src = Path(a.path)
    out_root = Path(a.out)
    if src.is_dir():
        videos = sorted(p for p in src.iterdir() if p.suffix.lower() in VIDEO_EXT)
        if not videos:
            print(f"No videos found in {src}", file=sys.stderr)
            return 2
        heights = _heights(src)
    elif src.exists():
        videos, heights = [src], {}
    else:
        print(f"Not found: {src}", file=sys.stderr)
        return 2

    rows = []
    for i, v in enumerate(videos, 1):
        h = heights.get(v.name, {})
        opts = Options(rower_height_m=float(h.get("height_cm") or a.height) / 100.0,
                       drag_factor=float(h.get("drag_factor") or a.drag), render_video=not a.no_video)
        pm5 = Path(a.pm5) if a.pm5 and len(videos) == 1 else _find_pm5(v)
        if not a.quiet:
            print(f"[{i}/{len(videos)}] {v.name}" + (f"  (+ PM5: {pm5.name})" if pm5 else ""), file=sys.stderr)
        row = run_one(v, out_root / v.stem, opts, pm5, a.pm5_units, a.quiet)
        rows.append(row)
        if row["status"] == "ok":
            print(f"  score {_fmt(row['score'])} ({row['grade']}), tracking {row['tracking_grade']}, "
                  f"{_fmt(row['stroke_rate'])} spm, ratio {_fmt(row['ratio'])}, {_fmt(row['power_w'])} W"
                  f"  -> {out_root / v.stem}/result.json")
        else:
            print(f"  failed: {row['error']}")

    out_root.mkdir(parents=True, exist_ok=True)
    summary = out_root / "summary.csv"
    with summary.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in SUMMARY_COLS})
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"\n{ok}/{len(rows)} clips analysed. Summary: {summary}")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
