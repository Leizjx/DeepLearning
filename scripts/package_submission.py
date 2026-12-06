"""Package the verified source, trained model, and experiment evidence for submission."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=ROOT / "runs/colab")
    parser.add_argument("--output", type=Path, default=ROOT / "roadlens-submission.zip")
    args = parser.parse_args()
    training = args.training_dir.resolve()
    training.relative_to(ROOT)
    weights = ROOT / "weights/best.pt"
    live_report = ROOT / "runs/verification/live/verification.json"
    executed = ROOT / "notebooks/train_yolo11_executed.ipynb"
    for required in (weights, live_report, training / "training_run.json"):
        if not required.is_file():
            raise FileNotFoundError(f"Chưa đủ bằng chứng kiểm thử: {required}")
    if not json.loads(live_report.read_text(encoding="utf-8"))["passed"]:
        raise ValueError("Kiểm thử HTTP với mô hình thật chưa đạt.")
    evaluations = list(training.glob("evaluation/test*/evaluation.json"))
    if not evaluations:
        raise FileNotFoundError("Chưa có đánh giá trên tập test Colab.")
    trained_weights = training / "best.pt"
    if not trained_weights.is_file() or weights.read_bytes() != trained_weights.read_bytes():
        raise ValueError("Trọng số triển khai khác trọng số xuất từ Colab.")
    files = set()
    for folder in ("app", "scripts", "configs", "notebooks", "docs", "tests", "samples"):
        files.update(path for path in (ROOT / folder).rglob("*")
                     if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc")
    files.update(path for folder in (training, ROOT / "runs/verification/live")
                 for path in folder.rglob("*") if path.is_file())
    files.update(ROOT / "runs/verification" / name for name in ("unit_tests.txt", "browser.json"))
    files.update(ROOT / name for name in ("README.md", "requirements.txt", "requirements-ml.txt",
                 "requirements-dev.txt", ".gitignore", "start.bat", "weights/best.pt"))
    files = sorted(files)
    manifest = {"description": "RoadLens: source, Colab training evidence and live HTTP verification",
                "executed_notebook_included": executed.is_file(),
                "training_evidence": "runs/colab contains original Colab logs, metrics, checkpoints and figures; notebooks contains the reproducible training notebook",
                "files": {path.relative_to(ROOT).as_posix(): {
                    "bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                    for path in files}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("SUBMISSION_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    with ZipFile(args.output) as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise ValueError(f"ZIP checksum failed: {bad_member}")
    print(f"{args.output.resolve()} ({args.output.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
