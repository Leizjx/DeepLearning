"""Rebuild the included notebook without depending on Jupyter locally."""
import json
from pathlib import Path


def main():
    cells = []

    def markdown(source):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)})

    def code(source):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source.splitlines(keepends=True)})

    markdown("""# RoadLens — Huấn luyện YOLO11 phát hiện hư hỏng mặt đường

Chạy lần lượt từng ô. Đây là notebook huấn luyện thật; chưa có kết quả mAP hay trọng số được tạo sẵn.

**Bốn lớp cố định:** 0=D00 nứt dọc, 1=D10 nứt ngang, 2=D20 nứt mạng lưới, 3=D40 ổ gà.

**Colab:** chọn Runtime → Change runtime type → GPU. Tải `roadlens-source.zip` ở dự án lên khi được yêu cầu.
**Kaggle:** tạo Notebook, bật GPU và Internet; thêm `roadlens-source.zip` dưới dạng một Dataset đầu vào. Không cần nhập API key.
Trong ô code đầu tiên, giữ `RUNTIME = "colab"` khi dùng Colab; đổi thành `"kaggle"` khi dùng Kaggle. Nền tảng được chọn rõ ràng để tránh nhận nhầm khi thư mục `/kaggle/input` tồn tại trên Colab.

Dữ liệu: [RDD2022 của tác giả](https://github.com/sekilab/RoadDamageDetector). Mặc định tải India (khoảng 502 MB tệp nén); có thể thêm Japan (khoảng 1 GB). Cần thêm dung lượng giải nén và chuyển đổi.
""")
    code('''from pathlib import Path
import io, os, sys, zipfile, subprocess, shutil

RUNTIME = "colab"  # Trên Kaggle đổi thành "kaggle"; terminal/Jupyter trên máy dùng "local".
if RUNTIME not in ("colab", "kaggle", "local"):
    raise ValueError('RUNTIME phải là "colab", "kaggle" hoặc "local".')
IS_KAGGLE = RUNTIME == "kaggle"
WORKDIR = (Path.cwd().resolve() if RUNTIME == "local" else
           Path("/kaggle/working/roadlens" if IS_KAGGLE else "/content/roadlens"))
WORKDIR.mkdir(parents=True, exist_ok=True)
if IS_KAGGLE:
    candidates = list(Path("/kaggle/input").rglob("roadlens-source.zip"))
    if len(candidates) != 1:
        raise RuntimeError("Hãy thêm đúng một roadlens-source.zip vào Kaggle Input.")
    archive = candidates[0]
elif RUNTIME == "colab":
    from google.colab import files
    print("Chọn roadlens-source.zip được cung cấp cùng dự án.")
    uploaded = files.upload()
    archives = [data for name, data in uploaded.items() if name.lower().endswith(".zip")]
    if len(archives) != 1:
        raise RuntimeError("Hãy chọn đúng một gói mã nguồn ZIP vừa tải lên.")
    # Colab can rename uploads to '(1).zip'. Use uploaded bytes, never an old file.
    archive = io.BytesIO(archives[0])
if RUNTIME != "local":
    with zipfile.ZipFile(archive) as zf:
        for item in zf.infolist():
            target = (WORKDIR / item.filename.replace("\\\\", "/")).resolve()
            if WORKDIR != target and WORKDIR not in target.parents:
                raise ValueError("Đường dẫn ZIP không hợp lệ.")
        required = {"requirements-ml.txt", "scripts/train.py", "app/taxonomy.py"}
        if not required.issubset(set(zf.namelist())):
            raise RuntimeError("ZIP không chứa mã nguồn RoadLens. Hãy chọn roadlens-source.zip.")
        zf.extractall(WORKDIR)
os.chdir(WORKDIR)
if str(WORKDIR) not in sys.path:
    sys.path.insert(0, str(WORKDIR))

import importlib
import scripts.notebook_runtime as notebook_runtime
run_command = importlib.reload(notebook_runtime).run_command

def run(*args):
    return run_command(args, cwd=WORKDIR)

run("-m", "pip", "install", "-q", "-r", "requirements-ml.txt")
import torch, ultralytics
print("PyTorch:", torch.__version__, "Ultralytics:", ultralytics.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CHƯA BẬT GPU")
assert torch.cuda.is_available(), "Hãy bật GPU trước khi huấn luyện."
''')
    markdown("""## Lưu kết quả và cấu hình
Trong Colab nên bật `SAVE_TO_DRIVE=True` để lưu checkpoint vào Google Drive. Kaggle lưu vào `/kaggle/working`; hãy Save Version với output và tải kết quả trước khi phiên kết thúc. Việc cấp quyền Drive được thực hiện trực tiếp trong Colab.

Chạy YOLO11n trước, giữ nguyên bộ chia dữ liệu và seed khi so sánh YOLO11s. Nếu hết VRAM, giảm `BATCH` xuống 8 hoặc 4. Không có thời gian huấn luyện cố định vì tùy GPU và dữ liệu.
""")
    code('''SAVE_TO_DRIVE = False  # Đổi thành True trên Colab để giữ checkpoint khi ngắt phiên.
if SAVE_TO_DRIVE and RUNTIME == "colab":
    from google.colab import drive
    drive.mount("/content/drive")
    OUTPUT_ROOT = Path("/content/drive/MyDrive/RoadLens")
else:
    OUTPUT_ROOT = (WORKDIR / "runs/notebook_outputs" if RUNTIME == "local" else
                   Path("/kaggle/working/roadlens_outputs" if IS_KAGGLE else "/content/roadlens_outputs"))
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
COUNTRIES = ["India"]  # Có thể thêm "Japan", "Czech".
MODEL = "yolo11n.pt"
RESUME = None  # Nếu khôi phục, đặt đường dẫn đầy đủ tới last.pt đã lưu.
EPOCHS, BATCH, IMGSZ, SEED = 60, 16, 640, 42
RUN_NAME = Path(MODEL).stem + "_baseline"
PROJECT = OUTPUT_ROOT / "runs"
DATASET = WORKDIR / "data/road_damage"
''')
    markdown("""## Tải dữ liệu chính thức và chuyển nhãn
Nếu đường tải S3 trả lỗi, script chuyển sang Figshare chính thức và chỉ lấy ZIP của quốc gia đã chọn bằng HTTP Range, không tải cả gói 12 GB. Tiến độ và lỗi gốc được hiển thị ngay dưới ô chạy.
Script giữ ảnh âm tính có EXIF xoay và chuẩn hóa chiều ảnh, xử lý box chạm mép có xmin/ymin=0, đồng thời ghi thống kê trong `preprocessing`. Ảnh có box và EXIF xoay cần xác định hệ tọa độ trước khi xử lý; script không tự đoán.
Chỉ ảnh có XML được sử dụng. Test chính thức của RDD2022 không có nhãn công khai, vì vậy notebook tạo một tập test nội bộ từ phần train có nhãn.

Mặc định nhóm các số thứ tự ảnh theo khối 100 rồi chia nhóm khoảng 70/15/15. Đây là **heuristic**, không chứng minh các tuyến đường độc lập. Khi có thông tin tuyến/chuỗi, truyền `--groups-csv` (xem README). Ảnh trùng nội dung được loại bằng SHA-256. Không chia lại tập test để cải thiện điểm số.
""")
    code('''run("-m", "scripts.download_dataset", "--countries", *COUNTRIES, "--output", "data/raw")
if not (DATASET / "data.yaml").exists():
    run("-m", "scripts.prepare_dataset", "--source", "data/raw/extracted", "--output", DATASET,
        "--seed", SEED, "--block-size", 100)
else:
    print("Dùng lại dataset đã chia; không ghi đè.")
import json
stats = json.loads((DATASET / "stats.json").read_text())
print(json.dumps(stats, indent=2))
for split, values in stats["splits"].items():
    assert all(v > 0 for v in values["boxes"].values()), f"{split} thiếu lớp: cần xem lại dữ liệu trước khi train."
shutil.copy2(DATASET / "manifest.csv", OUTPUT_ROOT / "manifest.csv")
shutil.copy2(DATASET / "stats.json", OUTPUT_ROOT / "stats.json")
run("-m", "pip", "freeze")  # Ghi lại log phiên; môi trường cụ thể cũng nằm ở environment.json.
''')
    markdown("""## Kiểm tra ảnh và bounding box trước khi train
Xem cả ảnh nứt, ổ gà và ảnh âm tính. Nếu khung bị lệch hoặc sai lớp, sửa bước dữ liệu trước khi huấn luyện.
""")
    code('''import random
import cv2
import matplotlib.pyplot as plt
from app.media import annotate
from app.taxonomy import CLASSES
paths = sorted((DATASET / "images/train").glob("*"))
sample = random.Random(SEED).sample(paths, min(6, len(paths)))
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, path in zip(axes.flat, sample):
    image = cv2.imread(str(path)); h, w = image.shape[:2]
    boxes = []
    for line in (DATASET / "labels/train" / (path.stem + ".txt")).read_text().splitlines():
        cid, xc, yc, bw, bh = map(float, line.split()); cid = int(cid)
        boxes.append({"class_id": cid, "code": CLASSES[cid]["code"], "confidence": 1.0,
                      "bbox_xyxy": [(xc-bw/2)*w, (yc-bh/2)*h, (xc+bw/2)*w, (yc+bh/2)*h]})
    ax.imshow(cv2.cvtColor(annotate(image, boxes), cv2.COLOR_BGR2RGB)); ax.set_title(f"Nhãn gốc · {len(boxes)} box")
for ax in axes.flat: ax.axis("off")
plt.tight_layout()
''')
    markdown("""## Fine-tune YOLO11
Trọng số COCO là điểm khởi tạo transfer learning; mô hình đó chưa biết bốn lớp hư hỏng. `best.pt` được chọn theo validation. Giữ test riêng đến khi chốt mô hình.
""")
    code('''TRAINING_MANIFEST = OUTPUT_ROOT / "training_run.json"
if RESUME:
    run("-m", "scripts.train", "--data", DATASET / "data.yaml", "--resume", RESUME,
        "--device", "0", "--result-json", TRAINING_MANIFEST)
else:
    run("-m", "scripts.train", "--data", DATASET / "data.yaml", "--model", MODEL,
        "--epochs", EPOCHS, "--batch", BATCH, "--imgsz", IMGSZ, "--device", "0",
        "--seed", SEED, "--project", PROJECT, "--name", RUN_NAME,
        "--result-json", TRAINING_MANIFEST)
training_run = json.loads(TRAINING_MANIFEST.read_text(encoding="utf-8"))
RUN_DIR = Path(training_run["save_dir"])
BEST = Path(training_run["best"])
assert BEST.is_file(), "Chưa tìm thấy best.pt của lần huấn luyện vừa hoàn tất."
print("BEST:", BEST)
''')
    markdown("""Nếu bị ngắt phiên: chuẩn bị lại môi trường/dataset ở cùng đường dẫn, rồi dùng `python -m scripts.train --data ... --resume /đường/dẫn/last.pt --device 0`. Cần checkpoint đã được lưu trên Drive/Kaggle Output. Không chạy ô resume nếu muốn bắt đầu thí nghiệm mới.

## Đánh giá trên tập test nội bộ
Đọc Precision, Recall, mAP@0.5 và mAP@0.5:0.95 theo từng lớp; kiểm tra confusion matrix và các trường hợp sai. Không dùng điểm test để chọn ngưỡng hay siêu tham số.
""")
    code('''run("-m", "scripts.evaluate", "--weights", BEST, "--data", DATASET / "data.yaml",
    "--split", "test", "--device", "0", "--batch", BATCH, "--imgsz", IMGSZ,
    "--project", OUTPUT_ROOT / "evaluation")
from IPython.display import display, Image as DisplayImage
if (RUN_DIR / "results.png").exists():
    display(DisplayImage(filename=str(RUN_DIR / "results.png")))
reports = sorted((OUTPUT_ROOT / "evaluation").glob("test*/evaluation.json"), key=lambda p: p.stat().st_mtime)
print(reports[-1].read_text())
''')
    markdown("""## Xuất mô hình và kết quả
Tải `best.pt`, chép vào `weights/best.pt` trên máy cá nhân, cài `requirements-ml.txt`, khởi động lại web. Gói kết quả gồm checkpoint, biểu đồ, metrics và manifest bộ chia. Không chứa toàn bộ ảnh dữ liệu.
""")
    code('''shutil.copy2(BEST, OUTPUT_ROOT / "best.pt")
run("-m", "pip", "freeze")
if (WORKDIR / "runs/notebook_logs").exists():
    shutil.copytree(WORKDIR / "runs/notebook_logs", OUTPUT_ROOT / "command_logs", dirs_exist_ok=True)
archive_path = shutil.make_archive(str(OUTPUT_ROOT.parent / "roadlens-training-results"), "zip", OUTPUT_ROOT)
print("Gói kết quả:", archive_path)
if RUNTIME == "colab":
    from google.colab import files
    files.download(str(OUTPUT_ROOT / "best.pt"))
    # Tải thêm gói đầy đủ nếu cần (có thể lớn): files.download(archive_path)
elif RUNTIME == "kaggle":
    print("Save Version và tải best.pt / roadlens-training-results.zip từ Output của Kaggle.")
else:
    print("Trọng số và gói kết quả đã được lưu trên máy tại", OUTPUT_ROOT)
''')
    markdown("""## Nội dung cần đưa vào báo cáo
- Nguồn dữ liệu, giấy phép/trích dẫn, số ảnh và số box từng lớp ở mỗi split.
- Cách nhóm dữ liệu, loại trùng, seed và giới hạn về tuyến đường/miền dữ liệu.
- Cấu hình GPU, phiên bản thư viện, epochs, batch, kích thước ảnh; so sánh YOLO11n và YOLO11s trên cùng split nếu đủ thời gian.
- Kết quả test thật, confusion matrix, ví dụ đúng/sai, tốc độ và phần cứng đo.
- Thử nghiệm ảnh/video Việt Nam chưa xuất hiện trong train; thảo luận khác biệt thời tiết, góc chụp và ánh sáng.
- Web chỉ định vị trong ảnh bằng bounding box; chưa có GPS, đo kích thước vật lý hay chấm mức độ nguy hiểm.
""")
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
    for index, cell in enumerate(cells):
        cell["id"] = f"roadlens-{index:02}"
    target = Path(__file__).resolve().parents[1] / "notebooks/train_yolo11_colab_kaggle.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
