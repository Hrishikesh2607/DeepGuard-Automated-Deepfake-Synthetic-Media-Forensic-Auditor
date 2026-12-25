import logging
import mimetypes
import os
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse
from sqlalchemy import select, update

load_dotenv()

from src.agents.report import generate_report, render_markdown
from src.api.db import Base, Frame, Report, SessionLocal, Video, engine, utcnow
from src.core import storage

log = logging.getLogger("deepguard")
STORAGE = Path(os.getenv("STORAGE_DIR", "storage"))
UPLOADS, OUTPUTS = STORAGE / "uploads", STORAGE / "outputs"
ALLOWED = {".mp4", ".avi", ".mov"}
MAX_BYTES = int(os.getenv("MAX_UPLOAD_MB", "200")) * 1024 * 1024
executor = ThreadPoolExecutor(max_workers=1)        

@asynccontextmanager
async def lifespan(app: FastAPI):
    UPLOADS.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)
    with SessionLocal() as db:                  
        db.execute(update(Video).where(Video.status.in_(["queued", "processing"]))
                   .values(status="failed", error="Server restarted before the job finished"))
        db.commit()
    if os.getenv("DEEPGUARD_SKIP_WARMUP") != "1":  
        from src.ml.pipeline import load_models
        load_models()
    yield

app = FastAPI(title="DeepGuard", version="0.1.0", lifespan=lifespan)

def readable_video(path: Path) -> bool:
    cap = cv2.VideoCapture(str(path))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    return bool(ok)

def offload(task_id, video_path):
    if not storage.enabled():
        return
    try:
        out = OUTPUTS / str(task_id)
        vp = Path(video_path)
        storage.put(vp, f"uploads/{vp.name}", mimetypes.guess_type(vp.name)[0])
        for p in out.glob("heatmap_*.jpg"):
            storage.put(p, f"outputs/{task_id}/{p.name}", "image/jpeg")
        vp.unlink(missing_ok=True)                  
        shutil.rmtree(out, ignore_errors=True)
    except Exception:
        log.exception("S3 offload failed; keeping files locally")

def s3_redirect(key):
    url = storage.presigned_if_exists(key)
    if not url:
        raise HTTPException(404, "Not found")
    return RedirectResponse(url, status_code=307)

def run_job(task_id: uuid.UUID):
    from src.ml.pipeline import analyze_video
    with SessionLocal() as db:
        video = db.get(Video, task_id)
        if not video:
            return
        video.status = "processing"
        db.commit()
        try:
            result = analyze_video(video.file_path, OUTPUTS / str(task_id))
            video.result = result
            if result["status"] == "ok":
                video.manipulation_score = result["manipulation_score"]
                video.verdict = result["verdict"]
                db.add_all([
                    Frame(video_id=task_id, frame_index=f["frame_index"],timestamp_s=f["timestamp_s"],
                        manipulation_confidence=f["cnn_prob"],heatmap_path=f["heatmap_path"])
                    for f in result["frames"]])
            else:
                video.verdict = result["status"]
            rep = generate_report(result)
            db.add(
                Report(video_id=task_id, executive_summary=rep["summary"],
                    content=rep,generated_by=rep["generated_by"]))
            video.status = "completed"
            video.finished_at = utcnow()
            db.commit()
        except Exception as e:
            log.exception("job %s failed", task_id)
            db.rollback()
            with SessionLocal() as err_db:
                v = err_db.get(Video, task_id)
                if v:
                    v.status = "failed"
                    v.error = f"{type(e).__name__}: {e}"[:500]
                    v.finished_at = utcnow()
                    err_db.commit()
        if video.status == "completed":
            offload(task_id, video.file_path)

def public_result(task_id, result: dict) -> dict:   
    out = dict(result)
    frames = []
    for f in result.get("frames", []):
        f = dict(f)
        p = f.pop("heatmap_path", None)
        f["heatmap_url"] = f"/v1/report/{task_id}/heatmaps/{Path(p).name}" if p else None
        frames.append(f)
    if "frames" in out:
        out["frames"] = frames
    return out

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/v1/analyze", status_code=202)
def analyze(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED))}")
    task_id = uuid.uuid4()
    dest = UPLOADS / f"{task_id}{ext}"              
    size = 0
    try:
        with open(dest, "wb") as out:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, f"File too large (limit {MAX_BYTES // 2**20} MB)")
                out.write(chunk)
        if size == 0 or not readable_video(dest):
            raise HTTPException(400, "File is empty or not a readable video")
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    with SessionLocal() as db:
        db.add(Video(id=task_id, filename=(file.filename or "video")[:255], file_path=str(dest)))
        db.commit()
    executor.submit(run_job, task_id)
    return {"task_id": str(task_id), "status": "queued", "status_url": f"/v1/report/{task_id}"}

@app.get("/v1/report/{task_id}")
def report(task_id: uuid.UUID):
    with SessionLocal() as db:
        v = db.get(Video, task_id)
        rep = db.scalar(select(Report).where(Report.video_id == task_id)) if v else None
    if v is None:
        raise HTTPException(404, "Unknown task id")
    base = {"task_id": str(v.id), "status": v.status, "filename": v.filename}
    if v.status == "failed":
        return {**base, "error": "Analysis failed. See the server logs for details."}
    if v.status != "completed":
        return base
    return {
        **base,
        "result": public_result(v.id, v.result),
        "forensic_report": rep.content if rep else None,
    }

@app.get("/v1/report/{task_id}/dossier.md")
def dossier(task_id: uuid.UUID):
    with SessionLocal() as db:
        v = db.get(Video, task_id)
        rep = db.scalar(select(Report).where(Report.video_id == task_id)) if v else None
    if v is None or v.status != "completed" or rep is None:
        raise HTTPException(404, "Report not available")
    return PlainTextResponse(render_markdown(rep.content, v.result, v.filename), media_type="text/markdown")

@app.get("/v1/report/{task_id}/heatmaps/{name}")
def heatmap(task_id: uuid.UUID, name: str):
    if name != Path(name).name or not (name.startswith("heatmap_") and name.endswith(".jpg")):
        raise HTTPException(404, "Not found")
    path = OUTPUTS / str(task_id) / name
    if path.is_file():
        return FileResponse(path, media_type="image/jpeg")
    return s3_redirect(f"outputs/{task_id}/{name}")

@app.get("/v1/report/{task_id}/video")
def source_video(task_id: uuid.UUID):
    with SessionLocal() as db:
        v = db.get(Video, task_id)
    if v is None:
        raise HTTPException(404, "Not found")
    path = Path(v.file_path)
    if path.is_file():
        mt = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return FileResponse(path, media_type=mt)
    return s3_redirect(f"uploads/{path.name}")