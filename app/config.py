import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Settings:
    model_path: Path = field(default_factory=lambda: Path(os.getenv("MODEL_PATH", str(ROOT / "weights/best.pt"))))
    storage: Path = field(default_factory=lambda: Path(os.getenv("STORAGE_DIR", str(ROOT / "storage"))))
    device: str = field(default_factory=lambda: os.getenv("YOLO_DEVICE", "cpu"))
    image_size: int = 640
    max_image_bytes: int = 20 * 1024 * 1024
    max_video_bytes: int = 100 * 1024 * 1024
    max_pixels: int = 24_000_000
    max_video_seconds: int = 120
    max_video_frames: int = 7200
    max_pending_jobs: int = 4
    # Completed results are available for the current server session, up to 100 jobs.
    max_jobs: int = 100
