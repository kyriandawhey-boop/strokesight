"""Pose estimation: video frames -> 33 body keypoints per frame.

Uses MediaPipe Pose Landmarker (BlazePose, 33 landmarks). Two passes run on
every frame and get merged:

  1. Full-frame pass (VIDEO mode, temporal tracking on). Finds the rower
     anywhere in the shot and can return up to two people, so a coach walking
     through the frame does not hijack the track.
  2. Region-of-interest pass (IMAGE mode). Crops a padded box around the
     rower's last known position and upsamples it, which recovers wrists and
     ankles when the athlete is small in a wide shot.

Per frame the candidate with the best confidence on the joints that matter
for rowing wins, with a continuity bonus for staying near the previous
position. This is the rowing equivalent of running a detector at two
resolutions and merging with NMS.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

# MediaPipe landmark indices we use.
LM = {
    "nose": 0,
    "l_ear": 7, "r_ear": 8,
    "l_shoulder": 11, "r_shoulder": 12,
    "l_elbow": 13, "r_elbow": 14,
    "l_wrist": 15, "r_wrist": 16,
    "l_hip": 23, "r_hip": 24,
    "l_knee": 25, "r_knee": 26,
    "l_ankle": 27, "r_ankle": 28,
    "l_heel": 29, "r_heel": 30,
    "l_foot": 31, "r_foot": 32,
}
ROWING_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
NUM_LANDMARKS = 33

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_full.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)


@dataclass
class PoseTrack:
    """Raw keypoints for a clip.

    keypoints: (T, 33, 3) array of pixel x, pixel y, confidence (0..1).
    """

    keypoints: np.ndarray
    fps: float
    width: int
    height: int
    source: str = "mediapipe"

    @property
    def n_frames(self) -> int:
        return int(self.keypoints.shape[0])


def iter_frames(path: str | Path, max_side: int = 1280) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield _limit_size(frame, max_side)
    finally:
        cap.release()


def _limit_size(frame: np.ndarray, max_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    s = max_side / max(h, w)
    if s < 1.0:
        frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return frame


def video_info(path: str | Path, max_side: int = 1280) -> tuple[float, int, int, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not np.isfinite(fps) or fps < 5 or fps > 480:
        fps = 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    s = min(1.0, max_side / max(h, w))
    return float(fps), n, int(w * s), int(h * s)


class PoseEstimator:
    def __init__(self, model_path: str | Path | None = None, roi_size: int = 512):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        model_path = Path(model_path or DEFAULT_MODEL)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Pose model not found at {model_path}. Run `python -m strokesight.download_model` "
                f"or download it from {MODEL_URL}"
            )
        self._mp = mp
        base = mp_python.BaseOptions(model_asset_path=str(model_path))
        self._full = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=base,
                running_mode=vision.RunningMode.VIDEO,
                num_poses=2,
                min_pose_detection_confidence=0.4,
                min_pose_presence_confidence=0.4,
                min_tracking_confidence=0.4,
            )
        )
        self._roi = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=base,
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.3,
                min_pose_presence_confidence=0.3,
            )
        )
        self.roi_size = roi_size

    def close(self) -> None:
        self._full.close()
        self._roi.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------
    def _to_array(self, landmarks, w: int, h: int, ox: float = 0, oy: float = 0, sx: float = 1, sy: float = 1):
        arr = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
        for i, lm in enumerate(landmarks[:NUM_LANDMARKS]):
            vis = getattr(lm, "visibility", None)
            pres = getattr(lm, "presence", None)
            conf = float(vis if vis is not None else 1.0)
            if pres is not None:
                conf = min(conf, float(pres))
            arr[i] = (ox + lm.x * w * sx, oy + lm.y * h * sy, conf)
        return arr

    @staticmethod
    def _quality(arr: np.ndarray, prev_center: np.ndarray | None, diag: float) -> float:
        q = float(np.mean(arr[ROWING_JOINTS, 2]))
        if prev_center is not None:
            c = np.average(arr[ROWING_JOINTS, :2], axis=0, weights=arr[ROWING_JOINTS, 2] + 1e-3)
            q -= 0.6 * float(np.linalg.norm(c - prev_center)) / diag
        return q

    def process(
        self,
        path: str | Path,
        progress: Callable[[float], None] | None = None,
        max_side: int = 1280,
        max_seconds: float = 90.0,
    ) -> PoseTrack:
        fps, n_est, w, h = video_info(path, max_side)
        diag = float(np.hypot(w, h))
        out: list[np.ndarray] = []
        prev_center: np.ndarray | None = None
        prev_box: tuple[int, int, int, int] | None = None
        mp = self._mp

        max_frames = int(max_seconds * fps)
        if n_est:
            n_est = min(n_est, max_frames)
        for idx, frame in enumerate(iter_frames(path, max_side)):
            if idx >= max_frames:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = int(round(idx * 1000.0 / fps))
            candidates: list[np.ndarray] = []

            res = self._full.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            for lms in res.pose_landmarks or []:
                candidates.append(self._to_array(lms, w, h))

            # Region-of-interest pass around the previous (or best current) box.
            box = prev_box
            if candidates:
                best0 = max(candidates, key=lambda a: self._quality(a, prev_center, diag))
                box = _bbox(best0, w, h)
            if box is not None:
                x0, y0, x1, y1 = box
                crop = rgb[y0:y1, x0:x1]
                if crop.size > 0:
                    cw, ch = x1 - x0, y1 - y0
                    scale = self.roi_size / max(cw, ch)
                    if scale > 1.05:  # only worth it when it actually upsamples
                        crop_rs = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_CUBIC)
                        r2 = self._roi.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop_rs)))
                        for lms in r2.pose_landmarks or []:
                            candidates.append(self._to_array(lms, cw, ch, ox=x0, oy=y0))

            if candidates:
                best = max(candidates, key=lambda a: self._quality(a, prev_center, diag))
                out.append(best)
                good = best[ROWING_JOINTS, 2] > 0.3
                if good.sum() >= 4:
                    prev_center = np.average(best[ROWING_JOINTS, :2], axis=0, weights=best[ROWING_JOINTS, 2] + 1e-3)
                    prev_box = _bbox(best, w, h)
            else:
                out.append(np.full((NUM_LANDMARKS, 3), np.nan, dtype=np.float32))

            if progress and n_est:
                progress(min(1.0, (idx + 1) / n_est))

        if not out:
            raise ValueError("The video has no readable frames.")
        kp = np.stack(out)
        return PoseTrack(keypoints=kp, fps=fps, width=w, height=h)


def _bbox(arr: np.ndarray, w: int, h: int, pad: float = 0.25) -> tuple[int, int, int, int] | None:
    pts = arr[(arr[:, 2] > 0.2) & np.isfinite(arr[:, 0])][:, :2]
    if len(pts) < 4:
        return None
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    bw, bh = x1 - x0, y1 - y0
    side = max(bw, bh) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bx0 = int(max(0, cx - side / 2))
    by0 = int(max(0, cy - side / 2))
    bx1 = int(min(w, cx + side / 2))
    by1 = int(min(h, cy + side / 2))
    if bx1 - bx0 < 16 or by1 - by0 < 16:
        return None
    return bx0, by0, bx1, by1
