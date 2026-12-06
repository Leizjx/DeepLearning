import argparse
import json
import platform
from pathlib import Path

import yaml

from app.taxonomy import validate_names


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11 on the four RDD classes.")
    parser.add_argument("--data", default="data/road_damage/data.yaml")
    parser.add_argument("--model", choices=["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"], default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="runs/road_damage")
    parser.add_argument("--name", default="yolo11n_baseline")
    parser.add_argument("--resume", help="Path to last.pt from an interrupted run.")
    parser.add_argument("--result-json", help="Write the exact completed run/checkpoint paths for notebook consumers.")
    args = parser.parse_args()
    data_path = Path(args.data).resolve()
    config = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    validate_names(config["names"])
    # Absolute path in data.yaml must be regenerated/updated after moving the dataset.
    dataset_root = Path(config.get("path", data_path.parent))
    if not dataset_root.is_absolute():
        dataset_root = (data_path.parent / dataset_root).resolve()
    for split in ("train", "val", "test"):
        if not (dataset_root / config[split]).is_dir():
            raise ValueError(f"Không tìm thấy split {split}: {dataset_root / config[split]}")
    import torch
    import ultralytics
    from ultralytics import YOLO

    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("Chưa bật GPU. Trong Colab chọn Runtime > Change runtime type > GPU; hoặc dùng --device cpu để thử pipeline.")
    if args.resume:
        if not Path(args.resume).is_file():
            raise FileNotFoundError(args.resume)
        model = YOLO(args.resume)
        model.train(resume=True, device=args.device)
    else:
        model = YOLO(args.model)
        model.train(
            data=str(data_path), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
            device=args.device, workers=args.workers, seed=args.seed, deterministic=True,
            project=args.project, name=args.name, patience=15, optimizer="auto", cache=False,
            # Vertical flips/large rotations could change longitudinal vs transverse semantics.
            degrees=0.0, flipud=0.0, fliplr=0.5, close_mosaic=10, plots=True, exist_ok=False,
        )
    run = Path(model.trainer.save_dir)
    metadata = {"arguments": vars(args), "ultralytics": ultralytics.__version__, "torch": torch.__version__,
                "python": platform.python_version(), "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    (run / "environment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if args.result_json:
        destination = Path(args.result_json)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({"completed": True, "save_dir": str(run.resolve()),
            "best": str((run / "weights/best.pt").resolve()),
            "last": str((run / "weights/last.pt").resolve()), "environment": metadata}, indent=2), encoding="utf-8")
    print(f"Huấn luyện xong. Trọng số tốt nhất: {run / 'weights/best.pt'}")
    print("Dùng scripts.evaluate để đánh giá riêng trên test; không dùng test để chọn siêu tham số.")


if __name__ == "__main__":
    main()
