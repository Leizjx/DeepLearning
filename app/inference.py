import math
import threading

from app.taxonomy import CLASSES, validate_names


class Detector:
    def __init__(self, settings):
        self.settings = settings
        self.model = None
        self.error = "Chưa có weights/best.pt. Hãy huấn luyện bằng notebook rồi chép trọng số vào thư mục weights."
        self.lock = threading.Lock()

    def load(self):
        if not self.settings.model_path.is_file():
            return
        try:
            from ultralytics import YOLO

            model = YOLO(str(self.settings.model_path))
            if model.task != "detect":
                raise ValueError("Cần mô hình Object Detection.")
            validate_names(model.names)
            self.model = model
            self.error = None
        except Exception as exc:
            self.error = f"Không tải được mô hình: {exc}"

    @property
    def ready(self):
        return self.model is not None

    def predict(self, image, confidence, iou):
        if not self.ready:
            raise RuntimeError(self.error)
        with self.lock:
            result = self.model.predict(
                source=image, conf=confidence, iou=iou, imgsz=self.settings.image_size,
                device=self.settings.device, verbose=False, max_det=100,
            )[0]
        detections = []
        h, w = image.shape[:2]
        if result.boxes is None:
            return detections
        for xyxy, score, category in zip(
            result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(), result.boxes.cls.cpu().tolist()
        ):
            cid = int(category)
            if cid not in range(4) or not all(math.isfinite(v) for v in [*xyxy, score]):
                continue
            x1, y1, x2, y2 = xyxy
            box = [max(0, min(w, x1)), max(0, min(h, y1)), max(0, min(w, x2)), max(0, min(h, y2))]
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            item = CLASSES[cid]
            detections.append({
                "class_id": cid, "code": item["code"], "name": item["name"],
                "confidence": round(score, 4), "bbox_xyxy": [round(v, 2) for v in box],
            })
        return detections
