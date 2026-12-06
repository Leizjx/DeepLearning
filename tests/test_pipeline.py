import csv
import io
import json
import shutil
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.inference import Detector
from app.main import create_app
from app.taxonomy import validate_names
from scripts.download_dataset import safe_extract
from scripts.prepare_dataset import parse_annotation, prepare_dataset


class StubDetector:
    """Deterministic test double, never enabled by the real application."""
    ready = True
    error = None

    def load(self):
        pass

    def predict(self, image, confidence, iou):
        return [{"class_id": 3, "code": "D40", "name": "Ổ gà", "confidence": 0.9,
                 "bbox_xyxy": [10, 10, 40, 40]}] if confidence <= 0.9 else []


@pytest.fixture
def client(tmp_path):
    settings = Settings(storage=tmp_path / "storage", model_path=tmp_path / "best.pt")
    with TestClient(create_app(settings, StubDetector())) as client:
        yield client


def image_bytes():
    data = io.BytesIO()
    Image.new("RGB", (64, 48), (60, 70, 80)).save(data, format="PNG")
    return data.getvalue()


def wait_job(client, job_id):
    for _ in range(150):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"completed", "failed"}:
            return job
        time.sleep(0.04)
    pytest.fail("Job did not complete")


def test_image_upload_inference_exports_and_deletion(client):
    response = client.post("/api/jobs", files={"file": ("../road.png", image_bytes(), "image/png")})
    assert response.status_code == 202
    job_id = response.json()["id"]
    job = wait_job(client, job_id)
    assert job["status"] == "completed", job
    assert job["filename"] == "road.png"
    result = job["result"]
    assert result["counts"] == {"D00": 0, "D10": 0, "D20": 0, "D40": 1}
    assert client.get(result["result_url"]).headers["content-type"] == "image/jpeg"
    assert client.get(result["json_url"]).json()["detections"][0]["bbox_xyxy"] == [10, 10, 40, 40]
    report = list(csv.reader(io.StringIO(client.get(result["csv_url"]).content.decode("utf-8-sig"))))
    assert report[1][2:4] == ["D40", "Ổ gà"]
    assert client.delete(f"/api/jobs/{job_id}").status_code == 204
    assert client.get(result["result_url"]).status_code == 404
    assert client.get(f"/api/jobs/{job_id}").status_code == 404


def test_zero_detections_is_success(client):
    response = client.post("/api/jobs", files={"file": ("road.png", image_bytes())}, data={"confidence": "0.95"})
    result = wait_job(client, response.json()["id"])["result"]
    assert result["total_detections"] == 0
    assert result["detections"] == []


def test_invalid_files_and_parameters(client):
    assert client.post("/api/jobs", files={"file": ("road.exe", b"x")}).status_code == 415
    assert client.post("/api/jobs", files={"file": ("road.png", b"")}).status_code == 400
    assert client.post("/api/jobs", files={"file": ("road.png", image_bytes())}, data={"confidence": "NaN"}).status_code == 422
    assert client.post("/api/jobs", files={"file": ("road.png", image_bytes())}, data={"iou": "1.0"}).status_code == 422
    response = client.post("/api/jobs", files={"file": ("road.png", b"not an image")})
    job = wait_job(client, response.json()["id"])
    assert job["status"] == "failed"
    assert "Không đọc được ảnh" in job["error"]


def test_upload_limit(tmp_path):
    settings = Settings(storage=tmp_path, max_image_bytes=5)
    with TestClient(create_app(settings, StubDetector())) as client:
        assert client.post("/api/jobs", files={"file": ("road.png", image_bytes())}).status_code == 413
        assert list((tmp_path / "inputs").iterdir()) == []
        assert client.app.state.jobs == {}


def test_missing_model_does_not_fake_detections(tmp_path):
    settings = Settings(storage=tmp_path / "store", model_path=tmp_path / "missing.pt")
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/health").json()["model_ready"] is False
        assert client.post("/api/jobs", files={"file": ("road.png", image_bytes())}).status_code == 503
        assert client.get("/").status_code == 200


def test_class_order_validation():
    validate_names({0: "D00", 1: "D10", 2: "D20", 3: "D40"})
    with pytest.raises(ValueError):
        validate_names({0: "D40", 1: "D00", 2: "D10", 3: "D20"})
    with pytest.raises(ValueError):
        validate_names(["person", "car", "cat", "dog"])


@pytest.mark.parametrize("without_ffmpeg", [False, True])
def test_video_full_pipeline(client, tmp_path, monkeypatch, without_ffmpeg):
    encoder_available = shutil.which("ffmpeg") is not None
    if without_ffmpeg:
        monkeypatch.setattr("app.media.shutil.which", lambda name: None)
    video = tmp_path / "road.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (64, 48))
    assert writer.isOpened()
    for index in range(4):
        writer.write(np.full((48, 64, 3), 50 + index * 10, dtype=np.uint8))
    writer.release()
    response = client.post("/api/jobs", files={"file": ("road.avi", video.read_bytes(), "video/x-msvideo")})
    job = wait_job(client, response.json()["id"])
    assert job["status"] == "completed", job
    result = job["result"]
    assert result["frames_processed"] == 4
    assert result["counts"]["D40"] == 4
    assert result["detections"][-1]["timestamp_seconds"] == 0.6
    assert "nhiều lần" in result["counting_note"]
    assert client.get(result["result_url"]).status_code == 200
    if without_ffmpeg:
        assert result["preview_playable"] is False
        assert result["result_url"].endswith(".avi")
    elif encoder_available:
        assert result["preview_playable"] is True
        assert result["result_url"].endswith(".mp4")
    encoded = tmp_path / ("result.mp4" if result["preview_playable"] else "result.avi")
    encoded.write_bytes(client.get(result["result_url"]).content)
    cap = cv2.VideoCapture(str(encoded))
    decoded = 0
    while cap.read()[0]:
        decoded += 1
    cap.release()
    assert decoded == 4


def test_detector_uses_yolo_boxes_and_clips_coordinates(tmp_path):
    class Tensor:
        def __init__(self, values): self.values = values
        def cpu(self): return self
        def tolist(self): return self.values

    captured = {}

    def predict(**kwargs):
        captured.update(kwargs)
        return [SimpleNamespace(boxes=SimpleNamespace(
            xyxy=Tensor([[-5, 2, 90, 55], [30, 30, 10, 10]]),
            conf=Tensor([0.92718, 0.8]), cls=Tensor([3, 0]),
        ))]

    detector = Detector(Settings(model_path=tmp_path / "best.pt"))
    detector.model = SimpleNamespace(predict=predict)
    found = detector.predict(np.zeros((48, 64, 3), dtype=np.uint8), 0.35, 0.5)
    assert len(found) == 1
    assert found[0]["code"] == "D40"
    assert found[0]["bbox_xyxy"] == [0, 2, 64, 48]
    assert found[0]["confidence"] == 0.9272
    assert (captured["conf"], captured["iou"], captured["imgsz"]) == (0.35, 0.5, 640)


def test_queue_capacity_and_active_job_deletion(tmp_path):
    started, release = threading.Event(), threading.Event()

    class WaitingDetector(StubDetector):
        def predict(self, *args):
            started.set()
            release.wait(timeout=5)
            return super().predict(*args)

    settings = Settings(storage=tmp_path, max_pending_jobs=1)
    with TestClient(create_app(settings, WaitingDetector())) as client:
        try:
            first = client.post("/api/jobs", files={"file": ("road.png", image_bytes())})
            job_id = first.json()["id"]
            assert started.wait(timeout=2)
            assert client.post("/api/jobs", files={"file": ("road.png", image_bytes())}).status_code == 429
            assert client.delete(f"/api/jobs/{job_id}").status_code == 409
        finally:
            release.set()
        assert wait_job(client, job_id)["status"] == "completed"


def make_pair(root, number, code="D40"):
    images = root / "India/train/images"
    xmls = root / "India/train/annotations/xmls"
    images.mkdir(parents=True, exist_ok=True); xmls.mkdir(parents=True, exist_ok=True)
    name = f"India_{number:06}"
    image = images / f"{name}.png"
    Image.new("RGB", (100, 80), (number % 251, number // 251, 30)).save(image)
    xml = xmls / f"{name}.xml"
    obj = f"<object><name>{code}</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>100</xmax><ymax>80</ymax></bndbox></object>" if code else ""
    xml.write_text(f"<annotation><filename>{image.name}</filename><size><width>100</width><height>80</height></size>{obj}</annotation>")
    return xml, image


def test_voc_coordinate_conversion_and_negative_images(tmp_path):
    xml, image = make_pair(tmp_path, 1)
    lines, counts, _ = parse_annotation(xml, image)
    assert lines == ["3 0.50000000 0.50000000 1.00000000 1.00000000"]
    assert counts["D40"] == 1
    xml, image = make_pair(tmp_path, 2, None)
    assert parse_annotation(xml, image)[0] == []


@pytest.mark.parametrize("orientation", [6, 8])
def test_empty_exif_images_are_normalized_and_retained(tmp_path, orientation):
    source, output = tmp_path / "raw", tmp_path / "converted"
    for group in range(3):
        for offset, code in enumerate(["D00", "D10", "D20", "D40"]):
            make_pair(source, group * 100 + offset, code)
    xml, image_path = make_pair(source, 50, None)
    with Image.open(image_path) as image:
        exif = image.getexif()
        exif[274] = orientation
        image.save(image_path, exif=exif)
    report = prepare_dataset(source, output)
    rows = list(csv.DictReader((output / "manifest.csv").open()))
    row = next(row for row in rows if row["source_xml"].endswith(xml.name))
    assert report["preprocessing"]["empty_images_exif_normalized"] == 1
    with Image.open(output / "images" / row["split"] / row["image"]) as image:
        assert image.size == (80, 100)
        assert image.getexif().get(274, 1) == 1
    assert (output / "labels" / row["split"] / (Path(row["image"]).stem + ".txt")).read_text() == ""
    with Image.open(image_path) as original:
        assert original.getexif()[274] == orientation


def test_zero_minimum_edge_box_is_valid_but_negative_is_rejected(tmp_path):
    xml, image = make_pair(tmp_path, 1)
    xml.write_text(xml.read_text().replace("<xmin>1</xmin>", "<xmin>0</xmin>"))
    quality = {}
    lines, _, _ = parse_annotation(xml, image, quality)
    assert lines == ["3 0.50000000 0.50000000 1.00000000 1.00000000"]
    assert quality["zero_minimum_boxes"] == 1
    xml.write_text(xml.read_text().replace("<xmin>0</xmin>", "<xmin>-1</xmin>"))
    with pytest.raises(ValueError, match="Bounding box"):
        parse_annotation(xml, image)


def test_oriented_positive_image_does_not_silently_misalign_boxes(tmp_path):
    xml, image_path = make_pair(tmp_path, 1)
    with Image.open(image_path) as image:
        exif = image.getexif(); exif[274] = 8
        image.save(image_path, exif=exif)
    with pytest.raises(ValueError, match="hệ tọa độ nhãn"):
        parse_annotation(xml, image_path)


def test_grouped_split_reproducible_without_hash_leakage(tmp_path):
    source = tmp_path / "raw"
    for group in range(10):
        for offset in range(4):
            make_pair(source, group * 100 + offset, ["D00", "D10", "D20", "D40"][offset])
    output = tmp_path / "converted"
    report = prepare_dataset(source, output)
    assert sum(s["images"] for s in report["splits"].values()) == 40
    rows = list(csv.DictReader((output / "manifest.csv").open()))
    group_splits = {}
    for row in rows:
        assert group_splits.setdefault(row["group"], row["split"]) == row["split"]
    hashes = {split: {row["sha256"] for row in rows if row["split"] == split} for split in ("train", "val", "test")}
    assert not (hashes["train"] & hashes["val"] | hashes["val"] & hashes["test"] | hashes["train"] & hashes["test"])
    output2 = tmp_path / "converted2"
    assert prepare_dataset(source, output2) == report
    assert (output / "manifest.csv").read_bytes() == (output2 / "manifest.csv").read_bytes()
    with pytest.raises(ValueError, match="đã có dữ liệu"):
        prepare_dataset(source, output)


def test_conflicting_duplicate_annotations_rejected(tmp_path):
    source = tmp_path / "raw"
    _, image1 = make_pair(source, 1, "D00")
    _, image2 = make_pair(source, 200, "D40")
    image2.write_bytes(image1.read_bytes())
    with pytest.raises(ValueError, match="nhãn khác nhau"):
        prepare_dataset(source, tmp_path / "out")


def test_zip_traversal_rejected(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.txt", "bad")
    with pytest.raises(ValueError):
        safe_extract(archive, tmp_path / "extracted")
    assert not (tmp_path / "escape.txt").exists()


def test_notebook_code_cells_compile():
    notebook = json.loads((Path(__file__).resolve().parents[1] / "notebooks/train_yolo11_colab_kaggle.ipynb").read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"cell-{index}", "exec")


@pytest.mark.parametrize("runtime,upload_name", [("colab", "roadlens-source.zip"),
                         ("colab", "roadlens-source (1).zip"), ("kaggle", "roadlens-source.zip")])
def test_notebook_upload_uses_selected_runtime(tmp_path, monkeypatch, runtime, upload_name):
    notebook_path = Path(__file__).resolve().parents[1] / "notebooks/train_yolo11_colab_kaggle.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = next("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    # Run the actual upload/setup section without installing packages or starting training.
    import ast
    module = ast.parse(source)
    stop = next(i for i, node in enumerate(module.body) if isinstance(node, ast.If)
                and ast.unparse(node.test) == "RUNTIME != 'local'")
    setup = ast.unparse(ast.Module(body=module.body[:stop], type_ignores=[]))
    setup = setup.replace("RUNTIME = 'colab'", f"RUNTIME = '{runtime}'")
    for original, local in [("/content/roadlens", tmp_path / "colab"),
                            ("/kaggle/working/roadlens", tmp_path / "kaggle"),
                            ("/kaggle/input", tmp_path / "input")]:
        setup = setup.replace(repr(original), repr(local.as_posix()))
    # The Kaggle input directory exists on both platforms, reproducing the user's failure.
    (tmp_path / "input").mkdir()
    (tmp_path / "input/roadlens-source.zip").touch()
    monkeypatch.chdir(tmp_path)
    uploads = []
    colab = ModuleType("google.colab")
    def upload():
        uploads.append(True)
        return {upload_name: b"current source bundle"}
    colab.files = SimpleNamespace(upload=upload)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    namespace = {}
    exec(compile(setup, "notebook-upload", "exec"), namespace)
    assert namespace["IS_KAGGLE"] is (runtime == "kaggle")
    assert bool(uploads) is (runtime == "colab")
    if runtime == "kaggle":
        assert namespace["archive"] == tmp_path / "input/roadlens-source.zip"
    else:
        assert namespace["archive"].read() == b"current source bundle"
