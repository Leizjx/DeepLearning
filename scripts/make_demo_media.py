"""Build reproducible UI test media from held-out RDD images, with provenance."""
import csv
import json
import shutil
import subprocess
from pathlib import Path

import cv2

from app.config import ROOT
from app.taxonomy import CLASSES


def main():
    dataset = ROOT / "data/road_damage"
    output = ROOT / "samples"
    output.mkdir(exist_ok=True)
    sources = {row["image"]: row["source_xml"] for row in csv.DictReader(
        (dataset / "manifest.csv").open(encoding="utf-8"))}
    candidates = {item["id"]: [] for item in CLASSES}
    negatives = []
    for label in sorted((dataset / "labels/test").glob("*.txt")):
        lines = label.read_text().splitlines()
        image = next((dataset / "images/test").glob(label.stem + ".*"))
        if not lines:
            negatives.append(image)
        for line in lines:
            cid, _, _, width, height = map(float, line.split())
            candidates[int(cid)].append((width * height, image))
    manifest, images = [], []
    for item in CLASSES:
        _, source = max(candidates[item["id"]], key=lambda pair: (pair[0], pair[1].name))
        target = output / f"{item['slug']}.jpg"
        shutil.copy2(source, target)
        images.append(target)
        manifest.append({"file": target.name, "class": item["code"], "split": "test",
                         "source_xml": sources[source.name], "source_image": source.name,
                         "selection": "largest ground-truth box for this class; not selected by model predictions"})
    shutil.copy2(negatives[0], output / "no_target_damage.jpg")
    manifest.append({"file": "no_target_damage.jpg", "split": "test", "source_xml": sources[negatives[0].name]})
    raw = output / "road_test.avi"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), 6, (720, 720))
    if not writer.isOpened():
        raise RuntimeError("Cannot create test video")
    try:
        for path in images:
            frame = cv2.resize(cv2.imread(str(path)), (720, 720))
            for _ in range(6):
                writer.write(frame)
    finally:
        writer.release()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output / "road_test.mp4")], check=True)
    (output / "manifest.json").write_text(json.dumps({"images": manifest,
        "video": {"frames": 24, "fps": 6, "note": "Software test slideshow made from four held-out still images; not an independent driving video."},
        "source": "https://figshare.com/articles/dataset/21431547"}, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "ATTRIBUTION.txt").write_text(
        "RDD2022 by Deeksha Arya et al. Official Figshare: https://doi.org/10.6084/m9.figshare.21431547\n"
        "License on the Figshare item: CC BY 4.0.\n"
        "The test video is a derived slideshow of the four listed still images, resized to 720x720.\n"
        "See manifest.json for original XML/image identifiers. These samples do not replace aggregate test evaluation.\n",
        encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
