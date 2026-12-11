"""StrokeSight web server: upload a rowing video, get a stroke analysis."""
from __future__ import annotations

import json
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from strokesight.pipeline import Options, analyze_demo, analyze_video

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "jobs"
WEB = ROOT / "web"
DATA.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_MB = 400
ALLOWED = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
STAGES = [
    "Uploading",
    "Detecting body keypoints",
    "Calibrating camera & body",
    "Segmenting strokes & fitting force model",
    "Scoring against the ideal stroke",
    "Rendering annotated video",
]

app = FastAPI(title="StrokeSight", version="0.2.0")
executor = ThreadPoolExecutor(max_workers=1)
jobs: dict[str, dict] = {}
lock = threading.Lock()


def _set(job_id: str, **kw):
    with lock:
        jobs[job_id].update(kw)
        jobs[job_id]["updated"] = time.time()


def _progress(job_id: str):
    def cb(stage: str, frac: float):
        _set(job_id, stage=stage, stage_progress=round(float(frac), 3))
    return cb


def _run(job_id: str, fn, *args):
    try:
        _set(job_id, status="running")
        result = fn(*args, progress=_progress(job_id))
        _set(job_id, status="done", stage="Done", stage_progress=1.0)
        (DATA / job_id / "status.json").write_text(json.dumps({"status": "done"}))
    except Exception as e:  # surface a clean message to the UI
        traceback.print_exc()
        msg = str(e) if isinstance(e, (ValueError, FileNotFoundError)) else f"Analysis failed: {e}"
        _set(job_id, status="error", error=msg)


def _new_job(kind: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    (DATA / job_id).mkdir(parents=True, exist_ok=True)
    with lock:
        jobs[job_id] = {"id": job_id, "kind": kind, "status": "queued", "stage": "Queued",
                        "stage_progress": 0.0, "created": time.time(), "stages": STAGES}
    return job_id


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), height_cm: float = Form(180), drag_factor: float = Form(120)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Use MP4, MOV, AVI, MKV or WebM.")
    if not (120 <= height_cm <= 230):
        raise HTTPException(400, "Height should be between 120 and 230 cm.")
    if not (60 <= drag_factor <= 250):
        raise HTTPException(400, "Drag factor should be between 60 and 250.")
    job_id = _new_job("upload")
    dest = DATA / job_id / f"input{ext}"
    size = 0
    with dest.open("wb") as fh:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * (1 << 20):
                fh.close()
                shutil.rmtree(DATA / job_id, ignore_errors=True)
                raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
            fh.write(chunk)
    opts = Options(rower_height_m=height_cm / 100.0, drag_factor=drag_factor)
    executor.submit(_run, job_id, analyze_video, dest, DATA / job_id, opts)
    return {"job_id": job_id}


class DemoRequest(BaseModel):
    preset: str = "good"


@app.post("/api/demo")
def demo(req: DemoRequest):
    job_id = _new_job("demo")
    executor.submit(_run, job_id, analyze_demo, req.preset, DATA / job_id, None)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if not job_id.isalnum():
        raise HTTPException(404, "Job not found")
    job = jobs.get(job_id)
    res_path = DATA / job_id / "result.json"
    if job is None and res_path.exists():
        job = {"id": job_id, "status": "done"}
    if job is None:
        raise HTTPException(404, "Job not found")
    out = dict(job)
    if out.get("status") == "done" and res_path.exists():
        out["result"] = json.loads(res_path.read_text())
    return JSONResponse(out)


@app.get("/api/jobs/{job_id}/video")
def job_video(job_id: str):
    if not job_id.isalnum():
        raise HTTPException(404, "Job not found")
    p = DATA / job_id / "annotated.mp4"
    if not p.exists():
        raise HTTPException(404, "No annotated video for this job")
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/jobs/{job_id}/report.json")
def job_report(job_id: str):
    if not job_id.isalnum():
        raise HTTPException(404, "Job not found")
    p = DATA / job_id / "result.json"
    if not p.exists():
        raise HTTPException(404, "No report yet")
    return FileResponse(p, media_type="application/json", filename=f"strokesight-{job_id}.json")


MAX_PM5_KB = 2048


@app.post("/api/jobs/{job_id}/pm5")
async def attach_pm5(job_id: str, file: UploadFile = File(...), units: str = Form("lbf")):
    """Attach PM5 force curves / stroke data to a finished analysis and re-score."""
    from strokesight.pm5 import merge_into_result, parse

    if not job_id.isalnum():
        raise HTTPException(404, "Job not found")
    res_path = DATA / job_id / "result.json"
    if not res_path.exists():
        raise HTTPException(404, "No finished analysis for this job")
    raw = await file.read(MAX_PM5_KB * 1024 + 1)
    if len(raw) > MAX_PM5_KB * 1024:
        raise HTTPException(413, f"PM5 file is larger than {MAX_PM5_KB // 1024} MB.")
    if units not in ("lbf", "N"):
        raise HTTPException(400, "Units must be lbf or N.")
    # Always merge into the original video-only result, so re-uploads don't stack.
    base_path = DATA / job_id / "result_video.json"
    if not base_path.exists():
        shutil.copy(res_path, base_path)
    try:
        pm5 = parse(raw.decode("utf-8", errors="replace"), units)
        result = merge_into_result(json.loads(base_path.read_text()), pm5)
    except ValueError as e:
        raise HTTPException(400, str(e))
    from strokesight.pipeline import _clean
    result = _clean(result)
    res_path.write_text(json.dumps(result))
    return {"ok": True, "result": result}


@app.delete("/api/jobs/{job_id}/pm5")
def detach_pm5(job_id: str):
    if not job_id.isalnum():
        raise HTTPException(404, "Job not found")
    base_path = DATA / job_id / "result_video.json"
    res_path = DATA / job_id / "result.json"
    if base_path.exists():
        shutil.copy(base_path, res_path)
    if not res_path.exists():
        raise HTTPException(404, "No finished analysis for this job")
    return {"ok": True, "result": json.loads(res_path.read_text())}


@app.get("/api/health")
def health():
    return {"ok": True}


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
