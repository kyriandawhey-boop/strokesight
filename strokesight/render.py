"""Annotated video: skeleton overlay, handle path, phase badge and live angles."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .analysis import Signals, Stroke
from .geometry import Body

BONES = [("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle"), ("shoulder", "ear")]
# BGR
C_DRIVE = (60, 150, 255)    # warm orange
C_RECOV = (235, 160, 60)    # blue
C_BONE = (255, 255, 255)
C_JOINT = (40, 200, 120)
C_PANEL = (28, 22, 18)


def phase_array(n: int, strokes: list[Stroke]) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: 0 = unknown, 1 = drive, 2 = recovery; and stroke index."""
    ph = np.zeros(n, dtype=np.int8)
    idx = np.full(n, -1, dtype=np.int32)
    for s in strokes:
        ph[s.catch:s.finish] = 1
        ph[s.finish:s.next_catch] = 2
        idx[s.catch:s.next_catch] = s.index
    return ph, idx


FONT = cv2.FONT_HERSHEY_DUPLEX


def _text(img, txt, org, scale=0.6, color=(255, 255, 255), thick=1, outline=False):
    if outline:
        cv2.putText(img, txt, org, FONT, scale, (20, 20, 20), thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_overlay(frame: np.ndarray, i: int, body: Body, sig: Signals, phase: np.ndarray, sidx: np.ndarray,
                 strokes: list[Stroke], trail: int = 45) -> np.ndarray:
    h, w = frame.shape[:2]
    P = {k: v[i] for k, v in body.pixel_joints.items()}
    s = max(1.0, h / 720)
    ph = phase[i]
    col = C_DRIVE if ph == 1 else C_RECOV if ph == 2 else (200, 200, 200)

    # Handle path (last ~1.5 s)
    wr = body.pixel_joints["wrist"]
    lo = max(0, i - trail)
    for j in range(lo + 1, i + 1):
        a = tuple(int(v) for v in wr[j - 1])
        b = tuple(int(v) for v in wr[j])
        c = C_DRIVE if phase[j] == 1 else C_RECOV
        alpha = (j - lo) / max(1, i - lo)
        cv2.line(frame, a, b, tuple(int(cc * alpha + 40 * (1 - alpha)) for cc in c), max(1, int(2 * s)), cv2.LINE_AA)

    # Seat rail reference (horizontal through hips, rotated by calibration)
    # Skeleton
    for a, b in BONES:
        pa, pb = P.get(a), P.get(b)
        if pa is None or pb is None or not (np.isfinite(pa).all() and np.isfinite(pb).all()):
            continue
        cv2.line(frame, tuple(int(v) for v in pa), tuple(int(v) for v in pb), (0, 0, 0), int(6 * s), cv2.LINE_AA)
        cv2.line(frame, tuple(int(v) for v in pa), tuple(int(v) for v in pb), col, int(3 * s), cv2.LINE_AA)
    for k in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
        p = P[k]
        if np.isfinite(p).all():
            cv2.circle(frame, tuple(int(v) for v in p), int(5 * s), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(int(v) for v in p), int(5 * s), (0, 0, 0), 1, cv2.LINE_AA)

    # Trunk angle arc label near the hip
    hip = P["hip"]
    _text(frame, f"trunk {sig.trunk_deg[i]:+.0f} deg", (int(hip[0] + 14 * s), int(hip[1] - 14 * s)), 0.5 * s, outline=True)

    # Top-left panel
    pw, phh = int(300 * s), int(98 * s)
    over = frame.copy()
    cv2.rectangle(over, (int(12 * s), int(12 * s)), (int(12 * s) + pw, int(12 * s) + phh), C_PANEL, -1)
    frame[:] = cv2.addWeighted(over, 0.8, frame, 0.2, 0)
    label = "DRIVE" if ph == 1 else "RECOVERY" if ph == 2 else "--"
    cv2.rectangle(frame, (int(24 * s), int(24 * s)), (int(24 * s) + int(120 * s), int(52 * s)), col, -1)
    _text(frame, label, (int(32 * s), int(45 * s)), 0.55 * s, (20, 20, 20) if ph else (255, 255, 255), 1)
    k = sidx[i]
    if k >= 0:
        st = strokes[k]
        _text(frame, f"Stroke {k + 1}   {st.metrics.get('stroke_rate', 0):.0f} spm", (int(156 * s), int(45 * s)), 0.55 * s)
        _text(frame, f"Ratio 1:{st.metrics.get('ratio', 0):.1f}   Length {st.metrics.get('stroke_length', 0):.2f} m",
              (int(24 * s), int(78 * s)), 0.5 * s, (220, 220, 220))
    _text(frame, f"Handle {abs(sig.handle_v[i]):.1f} m/s   Knee {sig.knee_deg[i]:.0f} deg",
          (int(24 * s), int(100 * s)), 0.5 * s, (220, 220, 220))
    return frame


def write_video(frames: Iterable[np.ndarray], out_path: Path, fps: float) -> Path:
    """Write frames to a browser-friendly H.264 MP4 (falls back to mp4v)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    it = iter(frames)
    first = next(it)
    h, w = first.shape[:2]
    w2, h2 = w - (w % 2), h - (h % 2)
    if ffmpeg:
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w2}x{h2}",
               "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for f in [first] if first is not None else []:
                proc.stdin.write(np.ascontiguousarray(f[:h2, :w2]).tobytes())
            for f in it:
                proc.stdin.write(np.ascontiguousarray(f[:h2, :w2]).tobytes())
        finally:
            proc.stdin.close()
            proc.wait()
        if proc.returncode == 0:
            return out_path
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w2, h2))
    vw.write(first[:h2, :w2])
    for f in it:
        vw.write(f[:h2, :w2])
    vw.release()
    return out_path
