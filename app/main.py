import logging
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.config import ROOT, Settings
from app.inference import Detector
from app.media import MediaError, export_report, process_image, process_video
from app.taxonomy import CLASSES

logger = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
ACTIVE = {"uploading", "queued", "processing"}


def create_app(settings=None, detector=None):
    settings = settings or Settings()
    detector = detector or Detector(settings)
    inputs = settings.storage / "inputs"
    outputs = settings.storage / "outputs"
    inputs.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    jobs = {}
    lock = threading.Lock()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="road-detect")

    @asynccontextmanager
    async def lifespan(app):
        await run_in_threadpool(detector.load)
        yield
        await run_in_threadpool(executor.shutdown, wait=True)

    app = FastAPI(title="RoadLens · Phát hiện hư hỏng mặt đường", version="1.0.0", lifespan=lifespan)
    app.state.detector = detector
    app.state.jobs = jobs

    @app.get("/api/health")
    def health():
        return {
            "status": "ok", "model_ready": detector.ready, "message": detector.error,
            "model": settings.model_path.name, "device": settings.device, "classes": CLASSES,
            "limits": {"image_mb": settings.max_image_bytes // 1024**2,
                       "video_mb": settings.max_video_bytes // 1024**2,
                       "video_seconds": settings.max_video_seconds},
        }

    def process(job_id, source, output, kind, confidence, iou):
        started = perf_counter()
        with lock:
            jobs[job_id]["status"] = "processing"

        def progress(current, total):
            with lock:
                jobs[job_id].update(frames_processed=current, total_frames=total)

        try:
            processor = process_image if kind == "image" else process_video
            result = processor(source, output, detector, settings, confidence, iou, progress)
            result.update(confidence_threshold=confidence, iou_threshold=iou,
                          model=settings.model_path.name, elapsed_seconds=round(perf_counter() - started, 3))
            export_report(output, result)
            # Keep API responses small; full frame-level results are in JSON/CSV.
            result["detections"] = result["detections"][:200]
            result["detections_preview_limit"] = 200
            for key in ("result_file", "original_file", "poster_file"):
                if key in result:
                    result[key.replace("_file", "_url")] = f"/outputs/{job_id}/{result.pop(key)}"
            result.update(json_url=f"/outputs/{job_id}/report.json", csv_url=f"/outputs/{job_id}/detections.csv")
            with lock:
                jobs[job_id].update(status="completed", result=result)
        except Exception as exc:
            logger.exception("Job %s failed", job_id)
            message = str(exc) if isinstance(exc, (MediaError, ValueError)) else "Xử lý thất bại. Hãy kiểm tra tệp, bộ nhớ và nhật ký máy chủ."
            with lock:
                jobs[job_id].update(status="failed", error=message)
            # output is a server-generated child of outputs, never a user path.
            shutil.rmtree(output, ignore_errors=True)
        finally:
            source.unlink(missing_ok=True)

    @app.post("/api/jobs", status_code=202)
    async def submit(
        file: UploadFile = File(...),
        confidence: float = Form(0.25, ge=0.05, le=0.95),
        iou: float = Form(0.45, ge=0.1, le=0.9),
    ):
        if not detector.ready:
            await file.close()
            raise HTTPException(503, detector.error)
        extension = Path(file.filename or "").suffix.lower()
        if extension not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
            await file.close()
            raise HTTPException(415, "Định dạng không hỗ trợ. Dùng JPG, PNG, WebP, MP4, MOV, AVI, MKV hoặc WebM.")
        kind = "image" if extension in IMAGE_EXTENSIONS else "video"
        limit = settings.max_image_bytes if kind == "image" else settings.max_video_bytes
        job_id = uuid.uuid4().hex
        source = inputs / f"{job_id}{extension}"
        output = outputs / job_id
        with lock:
            if sum(job["status"] in ACTIVE for job in jobs.values()) >= settings.max_pending_jobs:
                raise HTTPException(429, "Hàng đợi đã đầy. Hãy thử lại sau.")
            if len(jobs) >= settings.max_jobs:
                raise HTTPException(429, "Đã đạt giới hạn phiên. Hãy xóa các kết quả cũ trước khi tải thêm.")
            jobs[job_id] = {"id": job_id, "status": "uploading", "kind": kind,
                            "filename": Path((file.filename or "upload").replace("\\", "/")).name[:180],
                            "created_at": datetime.now(timezone.utc).isoformat(),
                            "frames_processed": 0, "total_frames": 0}
        try:
            size = 0
            with source.open("wb") as handle:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, f"Tệp vượt giới hạn {limit // 1024**2} MB.")
                    handle.write(chunk)
            if size == 0:
                raise HTTPException(400, "Tệp rỗng. Hãy chọn tệp khác.")
            output.mkdir()
            with lock:
                jobs[job_id]["status"] = "queued"
            executor.submit(process, job_id, source, output, kind, confidence, iou)
        except BaseException:
            source.unlink(missing_ok=True)
            shutil.rmtree(output, ignore_errors=True)
            with lock:
                jobs.pop(job_id, None)
            raise
        finally:
            await file.close()
        return {"id": job_id, "status": "queued", "status_url": f"/api/jobs/{job_id}"}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        with lock:
            if job_id not in jobs:
                raise HTTPException(404, "Không tìm thấy tác vụ trong phiên này.")
            return dict(jobs[job_id])

    @app.delete("/api/jobs/{job_id}", status_code=204)
    def delete_job(job_id: str):
        with lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(404, "Không tìm thấy tác vụ.")
            if job["status"] in ACTIVE:
                raise HTTPException(409, "Tác vụ đang xử lý; hãy chờ hoàn tất trước khi xóa.")
            # Only IDs previously generated by this process reach the filesystem.
            shutil.rmtree(outputs / job_id, ignore_errors=True)
            jobs.pop(job_id)

    @app.get("/")
    def home():
        return FileResponse(ROOT / "app/static/index.html")

    app.mount("/static", StaticFiles(directory=ROOT / "app/static"), name="static")
    app.mount("/outputs", StaticFiles(directory=outputs), name="outputs")
    return app


app = create_app()
