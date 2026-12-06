import argparse
import json
from pathlib import Path

from app.taxonomy import CLASSES, validate_names


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint on held-out data.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default="data/road_damage/data.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", default="runs/evaluate")
    args = parser.parse_args()
    if not Path(args.weights).is_file():
        raise FileNotFoundError(args.weights)
    from ultralytics import YOLO

    model = YOLO(args.weights)
    validate_names(model.names)
    metrics = model.val(data=str(Path(args.data).resolve()), split=args.split, device=args.device,
                        imgsz=args.imgsz, batch=args.batch, conf=0.001, iou=0.7,
                        project=args.project, name=args.split, plots=True, workers=2)
    present = [int(i) for i in metrics.box.ap_class_index]
    per_class = []
    for index, item in enumerate(CLASSES):
        row = {"code": item["code"], "name": item["name"], "evaluated": index in present}
        if index in present:
            position = present.index(index)
            p, r, ap50, ap = metrics.box.class_result(position)
            row.update(precision=float(p), recall=float(r), map50=float(ap50), map50_95=float(ap))
        per_class.append(row)
    report = {"split": args.split, "weights": str(args.weights),
              "metrics": {key: float(value) for key, value in metrics.results_dict.items()},
              "per_class": per_class, "speed_ms_per_image": metrics.speed,
              "note": "Precision/recall mặc định được tổng hợp tại ngưỡng F1 tốt nhất; không đồng nhất với ngưỡng giao diện 0.25."}
    output = Path(metrics.save_dir) / "evaluation.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
