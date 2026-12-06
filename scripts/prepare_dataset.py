"""Convert labelled RDD2022 Pascal VOC images to a reproducible YOLO dataset.

Only XML-labelled images are included. Official unlabelled test images are never
silently treated as negatives. Existing nonempty output directories are refused.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import warnings
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps
import yaml

from app.taxonomy import CLASSES, CODE_TO_ID

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_annotation(xml_path, image_path, quality=None):
    root = ET.parse(xml_path).getroot()
    quality = {} if quality is None else quality
    target_objects = [obj for obj in root.findall("object")
                      if (obj.findtext("name") or "").strip() in CODE_TO_ID]
    with Image.open(image_path) as image:
        width, height = image.size
        orientation = image.getexif().get(274, 1) or 1
        normalize_exif = orientation != 1
        if normalize_exif and target_objects:
            # An oriented image with boxes can use raw or displayed coordinates.
            # Reject ambiguity rather than rotating just the image or guessing.
            raise ValueError(f"{image_path}: ảnh EXIF có bounding box; cần xác định hệ tọa độ nhãn trước khi xoay ảnh.")
        display_size = ImageOps.exif_transpose(image).size if normalize_exif else image.size
    quality.update(exif_orientation=orientation, exif_normalized=normalize_exif, zero_minimum_boxes=0)
    if width < 1 or height < 1:
        raise ValueError(f"Kích thước ảnh không hợp lệ: {image_path}")
    xml_width = root.findtext("size/width")
    xml_height = root.findtext("size/height")
    xml_size = (int(xml_width) if xml_width else width, int(xml_height) if xml_height else height)
    if xml_size != (width, height) and (target_objects or xml_size != display_size):
        raise ValueError(f"Kích thước XML không khớp ảnh: {xml_path}")
    lines, counts, ignored = [], Counter(), Counter()
    for obj in root.findall("object"):
        code = (obj.findtext("name") or "").strip()
        if code not in CODE_TO_ID:
            ignored[code or "<empty>"] += 1
            continue
        box = obj.find("bndbox")
        if box is None:
            raise ValueError(f"Thiếu bounding box: {xml_path}")
        # Pascal VOC: inclusive 1-based coordinates -> 0-based edge coordinates.
        xmin = float(box.findtext("xmin"))
        ymin = float(box.findtext("ymin"))
        # RDD2022 contains a few boxes touching the edge with xmin/ymin=0.
        # Keep that edge at 0 instead of creating a negative YOLO coordinate.
        x1 = max(0, xmin - 1)
        y1 = max(0, ymin - 1)
        x2 = float(box.findtext("xmax"))
        y2 = float(box.findtext("ymax"))
        if not (xmin >= 0 and ymin >= 0 and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Bounding box ngoài ảnh/không hợp lệ: {xml_path}: {(x1, y1, x2, y2)}")
        values = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height)
        lines.append(f"{CODE_TO_ID[code]} " + " ".join(f"{value:.8f}" for value in values))
        counts[code] += 1
        quality["zero_minimum_boxes"] += xmin == 0 or ymin == 0
    # Sorting makes duplicate annotation comparison independent of XML object order.
    return sorted(lines), counts, ignored


def default_group(xml_relative, block_size):
    match = re.match(r"^(.*?)(\d+)$", xml_relative.stem)
    if match:
        return f"{xml_relative.parent.as_posix()}/{match[1]}block_{int(match[2]) // block_size}"
    return xml_relative.with_suffix("").as_posix()


def prepare_dataset(source, output, seed=42, val_ratio=0.15, test_ratio=0.15, block_size=100, groups_csv=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_dir():
        raise ValueError(f"Thư mục dữ liệu không tồn tại: {source}")
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Đầu ra phải nằm ngoài cây thư mục dữ liệu gốc.")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Thư mục đầu ra đã có dữ liệu. Chọn thư mục mới để tránh ghi đè.")
    if not 0 < val_ratio < 1 or not 0 < test_ratio < 1 or val_ratio + test_ratio >= 1:
        raise ValueError("Tỉ lệ val/test phải lớn hơn 0 và tổng nhỏ hơn 1.")
    if block_size < 1:
        raise ValueError("block-size phải >= 1.")
    groups_map = {}
    if groups_csv:
        with Path(groups_csv).open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if not row.get("xml_path") or not row.get("group"):
                    raise ValueError("CSV nhóm cần hai cột xml_path,group; đường dẫn tương đối từ source.")
                groups_map[row["xml_path"].replace("\\", "/")] = row["group"]
    images_by_stem = defaultdict(list)
    for image in sorted(source.rglob("*")):
        if image.suffix.lower() in IMAGE_EXTENSIONS:
            images_by_stem[image.stem].append(image)
    records, seen_hashes = [], {}
    duplicates = 0
    ignored_total = Counter()
    for xml_path in sorted(source.rglob("*.xml")):
        annotation = ET.parse(xml_path).getroot()
        filename = Path((annotation.findtext("filename") or f"{xml_path.stem}.jpg").replace("\\", "/")).name
        # In RDD2022: country/train/annotations/xmls/*.xml and country/train/images/*.jpg.
        candidates = images_by_stem.get(Path(filename).stem, [])
        if not candidates:
            candidates = images_by_stem.get(xml_path.stem, [])
        local = [image for image in candidates if xml_path.parent.parent.parent in image.parents]
        candidates = local or candidates
        if len(candidates) != 1:
            raise ValueError(f"Không tìm thấy ảnh duy nhất cho {xml_path}; tìm thấy {len(candidates)}.")
        image_path = candidates[0]
        quality = {}
        lines, counts, ignored = parse_annotation(xml_path, image_path, quality)
        ignored_total.update(ignored)
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        if digest in seen_hashes:
            if seen_hashes[digest] != lines:
                raise ValueError(f"Hai ảnh trùng nội dung nhưng nhãn khác nhau: {xml_path}")
            duplicates += 1
            continue
        seen_hashes[digest] = lines
        relative = xml_path.relative_to(source)
        if groups_csv and relative.as_posix() not in groups_map:
            raise ValueError(f"Thiếu nhóm trong CSV: {relative.as_posix()}")
        group = groups_map[relative.as_posix()] if groups_csv else default_group(relative, block_size)
        records.append({"xml": xml_path, "image": image_path, "lines": lines, "counts": counts,
                        "hash": digest, "group": group, "source": relative.as_posix(), "quality": quality})
    if not records:
        raise ValueError("Không tìm thấy cặp ảnh/XML. Hãy giải nén phần train có nhãn của RDD2022.")
    grouped = defaultdict(list)
    for record in records:
        grouped[record["group"]].append(record)
    group_ids = sorted(grouped)
    if len(group_ids) < 3:
        raise ValueError("Cần ít nhất 3 nhóm để chia train/val/test. Thêm dữ liệu hoặc giảm block-size cho thử nghiệm.")
    random.Random(seed).shuffle(group_ids)
    n_val = max(1, round(len(group_ids) * val_ratio))
    n_test = max(1, round(len(group_ids) * test_ratio))
    if n_val + n_test >= len(group_ids):
        raise ValueError("Không còn nhóm cho train. Hãy thêm dữ liệu hoặc giảm tỉ lệ val/test.")
    assignments = {group: "val" if i < n_val else "test" if i < n_val + n_test else "train"
                   for i, group in enumerate(group_ids)}
    stats = {split: {"images": 0, "negative_images": 0, "boxes": {item["code"]: 0 for item in CLASSES}, "groups": 0}
             for split in ("train", "val", "test")}
    for group, split in assignments.items():
        stats[split]["groups"] += 1
    output.mkdir(parents=True, exist_ok=True)
    for split in stats:
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
    manifest = []
    for record in records:
        split = assignments[record["group"]]
        key = record["hash"][:24]
        image_name = key + record["image"].suffix.lower()
        destination = output / "images" / split / image_name
        if record["quality"]["exif_normalized"]:
            # Only empty target annotations reach this branch, so there are no
            # boxes to transform. Keep the negative sample upright and strip EXIF.
            with Image.open(record["image"]) as image:
                ImageOps.exif_transpose(image).convert("RGB").save(destination, quality=95, exif=b"")
        else:
            shutil.copy2(record["image"], destination)
        (output / "labels" / split / f"{key}.txt").write_text("\n".join(record["lines"]) + ("\n" if record["lines"] else ""), encoding="utf-8")
        stats[split]["images"] += 1
        stats[split]["negative_images"] += not bool(record["lines"])
        for code, count in record["counts"].items():
            stats[split]["boxes"][code] += count
        manifest.append({"source_xml": record["source"], "group": record["group"], "sha256": record["hash"],
                         "split": split, "image": image_name,
                         "source_exif_orientation": record["quality"]["exif_orientation"]})
    config = {"path": str(output), "train": "images/train", "val": "images/val", "test": "images/test",
              "names": {item["id"]: item["code"] for item in CLASSES}}
    (output / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    report = {"seed": seed, "grouping": "csv" if groups_csv else f"filename blocks of {block_size} (heuristic)",
              "duplicates_removed": duplicates, "ignored_labels": dict(ignored_total), "splits": stats,
              "preprocessing": {
                  "empty_images_exif_normalized": sum(r["quality"]["exif_normalized"] for r in records),
                  "boxes_with_zero_minimum": sum(r["quality"]["zero_minimum_boxes"] for r in records),
                  "positive_exif_policy": "reject until label coordinate convention is known",
              }}
    (output / "stats.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    for split, values in stats.items():
        absent = [code for code, count in values["boxes"].items() if not count]
        if absent:
            warnings.warn(f"{split} thiếu lớp {absent}; không dùng bộ chia này cho kết luận về đủ 4 lớp.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", default="data/road_damage")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--block-size", type=int, default=100)
    parser.add_argument("--groups-csv")
    args = parser.parse_args()
    report = prepare_dataset(args.source, args.output, args.seed, args.val_ratio, args.test_ratio, args.block_size, args.groups_csv)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
