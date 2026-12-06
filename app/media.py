import csv
import json
import math
import shutil
import subprocess
import warnings
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.taxonomy import CLASSES


class MediaError(ValueError):
    pass


def read_image(path, max_pixels):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                if image.width * image.height > max_pixels:
                    raise MediaError("Ảnh vượt quá giới hạn 24 megapixel.")
                image = ImageOps.exif_transpose(image).convert("RGB")
                return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise MediaError("Không đọc được ảnh. Hãy chọn ảnh JPG, PNG hoặc WebP hợp lệ.") from exc


def annotate(image, detections):
    canvas = image.copy()
    h, w = image.shape[:2]
    thickness = max(2, round(min(h, w) / 400))
    scale = max(0.45, min(1.1, min(h, w) / 1000))
    for item in detections:
        color_hex = CLASSES[item["class_id"]]["color"].lstrip("#")
        color = tuple(int(color_hex[i:i + 2], 16) for i in (4, 2, 0))
        x1, y1, x2, y2 = [int(v) for v in item["bbox_xyxy"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label = f'{item["code"]} {item["confidence"]:.0%}'
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        tx = min(x1, max(0, w - tw - 10))
        ty = max(th + 10, y1)
        cv2.rectangle(canvas, (tx, ty - th - 10), (tx + tw + 10, ty + baseline), color, -1)
        cv2.putText(canvas, label, (tx + 5, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, scale, (15, 23, 42), thickness)
    return canvas


def write_image(path, image):
    success, encoded = cv2.imencode(".jpg", image)
    if not success:
        raise MediaError("Không thể ghi ảnh kết quả.")
    encoded.tofile(str(path))


def process_image(path, output, detector, settings, confidence, iou, progress):
    image = read_image(path, settings.max_pixels)
    started = perf_counter()
    detections = detector.predict(image, confidence, iou)
    inference_seconds = perf_counter() - started
    write_image(output / "original.jpg", image)
    write_image(output / "annotated.jpg", annotate(image, detections))
    progress(1, 1)
    for detection in detections:
        detection.update(frame_index=0, timestamp_seconds=0.0)
    return {
        "kind": "image", "width": image.shape[1], "height": image.shape[0],
        "frames_processed": 1, "inference_seconds": round(inference_seconds, 3),
        "original_file": "original.jpg", "result_file": "annotated.jpg", "preview_playable": True,
        "detections": detections,
    }


def process_video(path, output, detector, settings, confidence, iou, progress):
    cap = cv2.VideoCapture(str(path))
    writer = None
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or not math.isfinite(fps) or not 1 <= fps <= 120:
        cap.release()
        raise MediaError("Không đọc được video hoặc FPS không được hỗ trợ (1–120).")
    if reported_frames > min(settings.max_video_frames, math.ceil(fps * settings.max_video_seconds)):
        cap.release()
        raise MediaError("Video quá dài. Hãy dùng đoạn tối đa 120 giây, không quá 7.200 khung hình.")
    raw = output / "annotated.avi"
    detections = []
    count = 0
    inference_seconds = 0.0
    width = height = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if count >= settings.max_video_frames or count / fps >= settings.max_video_seconds:
                raise MediaError("Video vượt giới hạn thời lượng hoặc số khung hình.")
            h, w = frame.shape[:2]
            if w * h > settings.max_pixels:
                raise MediaError("Độ phân giải video quá lớn.")
            # MJPEG is an intermediate file; FFmpeg makes browser-compatible H.264.
            # Even dimensions also avoid codec truncation.
            frame = frame[:h - h % 2, :w - w % 2]
            if count == 0:
                height, width = frame.shape[:2]
                if min(width, height) < 2:
                    raise MediaError("Kích thước video không hợp lệ.")
                writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
                if not writer.isOpened():
                    raise MediaError("Không tạo được video đầu ra.")
            elif frame.shape[:2] != (height, width):
                raise MediaError("Video thay đổi độ phân giải giữa các khung hình.")
            started = perf_counter()
            found = detector.predict(frame, confidence, iou)
            inference_seconds += perf_counter() - started
            annotated = annotate(frame, found)
            if count == 0:
                write_image(output / "poster.jpg", annotated)
            writer.write(annotated)
            for item in found:
                item.update(frame_index=count, timestamp_seconds=round(count / fps, 3))
            detections.extend(found)
            count += 1
            progress(count, max(count, reported_frames))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if not count:
        raise MediaError("Video không có khung hình đọc được.")
    progress(count, count)
    ffmpeg = shutil.which("ffmpeg")
    playable = False
    warning = "Video AVI cần tải xuống để xem bằng VLC. Cài FFmpeg và khởi động lại ứng dụng để xuất MP4 H.264."
    if ffmpeg:
        try:
            subprocess.run([
                ffmpeg, "-y", "-loglevel", "error", "-i", str(raw), "-an", "-c:v", "libx264",
                "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(output / "annotated.mp4"),
            ], check=True, capture_output=True, timeout=300)
            playable = True
            raw.unlink()
        except (subprocess.SubprocessError, OSError):
            (output / "annotated.mp4").unlink(missing_ok=True)
    return {
        "kind": "video", "width": width, "height": height, "fps": round(fps, 3),
        "frames_processed": count, "duration_seconds": round(count / fps, 3),
        "inference_seconds": round(inference_seconds, 3), "preview_playable": playable,
        "result_file": "annotated.mp4" if playable else "annotated.avi", "poster_file": "poster.jpg",
        "warning": None if playable else warning, "detections": detections,
    }


def export_report(output: Path, result):
    counts = Counter(item["code"] for item in result["detections"])
    result["counts"] = {item["code"]: counts[item["code"]] for item in CLASSES}
    result["total_detections"] = len(result["detections"])
    result["counting_note"] = (
        "Số lượt phát hiện qua các khung hình; cùng một hư hỏng có thể được đếm nhiều lần."
        if result["kind"] == "video" else "Số bounding box phát hiện trong ảnh."
    )
    (output / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "detections.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_index", "timestamp_seconds", "code", "class_name", "confidence", "x1", "y1", "x2", "y2"])
        for item in result["detections"]:
            writer.writerow([item["frame_index"], item["timestamp_seconds"], item["code"], item["name"], item["confidence"], *item["bbox_xyxy"]])
