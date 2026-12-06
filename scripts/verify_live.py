"""Verify the running HTTP service with real image/video files and model weights."""
import argparse
import csv
import io
import json
import time
from pathlib import Path

import cv2
import requests

from app.config import ROOT


def wait_for_result(session, base_url, task, timeout=600):
    deadline = time.monotonic() + timeout
    previous = None
    while time.monotonic() < deadline:
        response = session.get(base_url + task["status_url"], timeout=15)
        response.raise_for_status()
        job = response.json()
        if job["status"] == "failed":
            raise RuntimeError(job.get("error", "Job failed"))
        if job["status"] == "completed":
            return job
        current = (job["status"], job.get("frames_processed", 0))
        if current != previous:
            print(f"{task['id']}: {current}", flush=True)
            previous = current
        time.sleep(0.5)
    raise TimeoutError(f"Job {task['id']} did not finish within {timeout} seconds")


def submit_file(session, base_url, path, filename=None, confidence=0.25):
    with path.open("rb") as handle:
        response = session.post(base_url + "/api/jobs", files={"file": (filename or path.name, handle)},
                                data={"confidence": str(confidence), "iou": "0.45"}, timeout=60)
    assert response.status_code == 202, response.text
    return wait_for_result(session, base_url, response.json())


def verify_outputs(session, base_url, job, output):
    result = job["result"]
    report = session.get(base_url + result["json_url"], timeout=30)
    report.raise_for_status()
    full = report.json()
    assert full["total_detections"] == sum(full["counts"].values()) == len(full["detections"])
    for item in full["detections"]:
        x1, y1, x2, y2 = item["bbox_xyxy"]
        assert 0 <= x1 < x2 <= full["width"]
        assert 0 <= y1 < y2 <= full["height"]
        assert item["code"] in {"D00", "D10", "D20", "D40"}
        assert 0 <= item["confidence"] <= 1
    csv_response = session.get(base_url + result["csv_url"], timeout=30)
    csv_response.raise_for_status()
    rows = list(csv.reader(io.StringIO(csv_response.content.decode("utf-8-sig"))))
    assert len(rows) == full["total_detections"] + 1
    media = session.get(base_url + result["result_url"], timeout=60)
    media.raise_for_status()
    suffix = Path(result["result_url"]).suffix
    target = output / f"{job['id']}{suffix}"
    target.write_bytes(media.content)
    (output / f"{job['id']}.json").write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    if result["kind"] == "video":
        cap = cv2.VideoCapture(str(target))
        decoded = 0
        while cap.read()[0]:
            decoded += 1
        cap.release()
        assert decoded == result["frames_processed"], (decoded, result["frames_processed"])
        assert result["preview_playable"], "FFmpeg/H.264 preview was not produced"
    else:
        image = cv2.imread(str(target))
        assert image is not None and image.shape[:2] == (result["height"], result["width"])
    return {"job_id": job["id"], "kind": result["kind"], "counts": result["counts"],
            "frames_processed": result["frames_processed"], "elapsed_seconds": result["elapsed_seconds"],
            "media_file": str(target)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/verification/live")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    url = args.url.rstrip("/")
    health = session.get(url + "/api/health", timeout=30).json()
    assert health["model_ready"], health
    assert session.get(url + "/", timeout=15).status_code == 200
    assert session.get(url + "/docs", timeout=15).status_code == 200
    checks = []
    for file in (args.image, args.video):
        job = submit_file(session, url, file)
        checks.append(verify_outputs(session, url, job, output))
    # Exercise filenames a Vietnamese student may upload and successful reruns.
    unicode_job = submit_file(session, url, args.image, filename="ảnh mặt đường.jpg", confidence=0.95)
    checks.append(verify_outputs(session, url, unicode_job, output))
    assert unicode_job["filename"] == "ảnh mặt đường.jpg"
    assert session.post(url + "/api/jobs", files={"file": ("invalid.exe", b"data")}, timeout=15).status_code == 415
    assert session.post(url + "/api/jobs", files={"file": ("empty.jpg", b"")}, timeout=15).status_code == 400
    assert session.get(url + "/api/jobs/does-not-exist", timeout=15).status_code == 404
    old_url = unicode_job["result"]["result_url"]
    assert session.delete(url + f"/api/jobs/{unicode_job['id']}", timeout=15).status_code == 204
    assert session.get(url + old_url, timeout=15).status_code == 404
    summary = {"passed": True, "model": health, "checks": checks,
               "note": "Real trained detector via live HTTP; this report verifies software behavior, not model accuracy."}
    (output / "verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
