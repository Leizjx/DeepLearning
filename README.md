# RoadLens — Phát hiện ổ gà và vết nứt bằng YOLO11

Dự án cuối kỳ học sâu: ứng dụng web tiếng Việt cho phép tải ảnh/video mặt đường, phát hiện hư hỏng bằng YOLO11 Object Detection, vẽ bounding box và xuất kết quả.

**Trạng thái:** đã huấn luyện YOLO11n đủ 60 epoch trực tiếp trên Google Colab GPU Tesla T4, đã có `weights/best.pt` và đã kiểm tra web với mô hình thật. Test nội bộ 1.183 ảnh: Precision 44,39%, Recall 38,07%, mAP50 36,65%, mAP50–95 15,28%. Đây là baseline còn nhiều bỏ sót/báo nhầm; D10 đặc biệt ít dữ liệu. Chi tiết và bằng chứng ở [kết quả thực nghiệm](docs/KET_QUA_THUC_NGHIEM.md) và [kiểm thử](docs/KIEM_THU.md).

Trên máy hiện tại, mở `start.bat` rồi truy cập [http://127.0.0.1:8000](http://127.0.0.1:8000). Nếu máy chủ đã chạy, truy cập trực tiếp. Gói `roadlens-submission.zip` gồm mã nguồn, trọng số, mẫu thử, log và kết quả; không chứa môi trường Python hoặc toàn bộ dữ liệu.

## 1. Phạm vi và nhãn

| ID YOLO | Mã RDD | Tiếng Việt | Ý nghĩa |
| --- | --- | --- | --- |
| 0 | D00 | Nứt dọc | Vết nứt theo hướng dọc đường |
| 1 | D10 | Nứt ngang | Vết nứt theo hướng ngang đường |
| 2 | D20 | Nứt mạng lưới | Nứt dạng da cá sấu / alligator |
| 3 | D40 | Ổ gà | Pothole |

Giữ nguyên thứ tự này trong toàn bộ dữ liệu, huấn luyện và triển khai. Mô hình COCO gốc `yolo11n.pt` chưa phát hiện được bốn lớp này; đó chỉ là điểm khởi tạo transfer learning. Backend từ chối mô hình có sai nhãn/thứ tự.

Vị trí là tọa độ pixel trên ảnh, **chưa phải GPS**. Dự án dùng bounding box, chưa đo diện tích thực, chiều sâu hoặc phân đoạn từng pixel. Với video, thống kê là **số lượt phát hiện qua các khung hình**, không phải số ổ gà/vết nứt duy nhất. Video đầu ra không giữ âm thanh.

## 2. Chạy giao diện trên Windows

Khuyến nghị Python 3.11 hoặc 3.12; phần web đã được kiểm thử trên Python 3.13. Trong PowerShell, từ thư mục dự án:

```powershell
cd "D:\Deep Learning"
```

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
```

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Mở [http://127.0.0.1:8000](http://127.0.0.1:8000). Tài liệu API tại [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Dùng `Ctrl+C` để dừng. Có thể xem giao diện/chọn tệp trước khi có mô hình; nút phân tích chỉ bật khi mô hình hợp lệ đã được nạp.

Nếu đã có `.venv` do Codex tạo trong phiên làm việc này, dùng trực tiếp `.venv\Scripts\python.exe`; không cần tạo lại môi trường.

## 3. Huấn luyện trên Google Colab hoặc Kaggle

1. Mở `notebooks/train_yolo11_colab_kaggle.ipynb` trong Colab hoặc Kaggle.
2. Bật GPU. Với Kaggle, bật Internet và thêm `roadlens-source.zip` dưới dạng một Dataset đầu vào.
3. Trong ô đầu giữ `RUNTIME = "colab"` nếu dùng Colab, hoặc đổi thành `"kaggle"` nếu dùng Kaggle. Chạy từng ô; trên Colab chọn `roadlens-source.zip` khi notebook yêu cầu. Gói mã nguồn đã được tạo sẵn; sau khi chỉnh code, tạo lại bằng `python -m scripts.package_source`.
4. Trên Colab, nên đặt `SAVE_TO_DRIVE=True` để giữ checkpoint khi phiên bị ngắt. Trên Kaggle, lưu Notebook Version cùng output.
5. Mặc định dùng phần India của RDD2022, YOLO11n, ảnh 640, batch 16, 60 epochs, seed 42, early stopping patience 15. Đây là cấu hình khởi đầu, không phải cam kết độ chính xác/thời gian chạy. Hết VRAM thì giảm batch về 8 hoặc 4.
6. Kiểm tra `stats.json`, ảnh gán nhãn và bộ chia trước khi train. Chỉ đánh giá test sau khi chọn mô hình/tham số bằng validation.
7. Tải `best.pt`, biểu đồ huấn luyện, confusion matrix, `evaluation.json`, `manifest.csv`, `stats.json`, `environment.json` để viết báo cáo.

Nguồn dữ liệu: [kho chính thức RDD2022](https://github.com/sekilab/RoadDamageDetector), [Figshare RDD2022](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547). Tệp India nén khoảng 502 MB, Japan khoảng 1 GB; cần thêm dung lượng giải nén và bản YOLO. Phần India đã được tải và chuyển đổi thử thành công tại `data/road_damage` trên máy hiện tại; notebook trên Colab/Kaggle tải dữ liệu vào phiên GPU của bạn.

Nếu đường tải S3 trả lỗi (hiện đã quan sát 403), script tự chuyển sang Figshare chính thức. Gói Figshare đầy đủ khoảng 12,36 GB, nhưng script dùng HTTP Range để chỉ đọc danh mục và tải ZIP của quốc gia được chọn; không tải toàn bộ gói. Nếu máy chủ bỏ qua Range, script dừng trước khi đọc thân phản hồi. Notebook hiển thị tiến độ và cả stderr của lệnh con để dễ xác định lỗi.

**Cách chia dữ liệu:** test chính thức của RDD2022 không có nhãn công khai. Script lấy phần ảnh có XML, giữ cả ảnh âm tính có XML rỗng, loại ảnh trùng SHA-256 và chia thành train/val/test nội bộ. Không tự gán ảnh không có XML thành ảnh âm tính.

Mặc định chia nhóm theo khối 100 số thứ tự trong tên ảnh, khoảng 70/15/15 theo số nhóm; tỷ lệ ảnh thực tế có thể khác. Cách này chỉ là heuristic để giữ ảnh gần nhau trong cùng nhóm; **không chứng minh độc lập theo tuyến đường**. Nếu có thông tin tuyến/chuyến quay, tạo CSV có cột `xml_path,group` (đường dẫn XML tương đối từ `--source`) và dùng `--groups-csv`:

```csv
xml_path,group
India/train/annotations/xmls/India_000001.xml,india_route_A
India/train/annotations/xmls/India_000002.xml,india_route_A
```

CSV cần chứa tất cả ảnh có nhãn được sử dụng. Nhóm phải có ít nhất ba giá trị để chia ba tập. Đánh giá riêng dữ liệu Việt Nam chưa xuất hiện khi train sẽ giúp kiểm tra khả năng tổng quát hóa.

## 4. Chuyển dữ liệu và huấn luyện bằng dòng lệnh

Chạy các lệnh dưới đây từ thư mục gốc dự án trên Colab/Kaggle hoặc máy có GPU:

```bash
python -m pip install -r requirements-ml.txt
```

```bash
python -m scripts.download_dataset --countries India Japan --output data/raw
```

```bash
python -m scripts.prepare_dataset --source data/raw/extracted --output data/road_damage --seed 42
```

```bash
python -m scripts.train --data data/road_damage/data.yaml --model yolo11n.pt --epochs 60 --batch 16 --device 0 --name yolo11n_baseline
```

```bash
python -m scripts.evaluate --weights runs/road_damage/yolo11n_baseline/weights/best.pt --data data/road_damage/data.yaml --split test --device 0
```

Script chuyển dữ liệu từ chối ghi đè thư mục đầu ra không rỗng; muốn thí nghiệm bộ chia khác hãy chọn thư mục khác. `data.yaml` chứa đường dẫn tuyệt đối; khi chuyển máy cần cập nhật trường `path` hoặc tạo lại dữ liệu. Tọa độ VOC được đọc theo quy ước 1-based inclusive và chuyển sang YOLO chuẩn hóa; xem ảnh kiểm tra trong notebook để phát hiện nhãn nguồn bất thường.

Ngoại lệ dữ liệu RDD2022: xmin/ymin bằng 0 tại mép ảnh được giữ tại mép 0 khi chuyển đổi. Ảnh âm tính có EXIF xoay được xoay đúng chiều và loại metadata xoay trong bản đầu ra; không xóa ảnh nguồn. Các trường hợp này được thống kê trong `stats.json > preprocessing` và hướng EXIF nguồn trong manifest. Nếu ảnh có bounding box và EXIF xoay, script vẫn báo lỗi để yêu cầu xác định nhãn dùng tọa độ ảnh gốc hay ảnh hiển thị, tránh tự xoay sai box. Phần India đã kiểm tra có hai ảnh EXIF xoay, cả hai đều là ảnh âm tính.

Nếu bị ngắt huấn luyện, khôi phục môi trường và dữ liệu tại cùng đường dẫn rồi chạy:

```bash
python -m scripts.train --data data/road_damage/data.yaml --resume /path/to/last.pt --device 0
```

Ultralytics tự tăng hậu tố tên run nếu thư mục đã tồn tại. Dùng đường dẫn `best.pt` được in ra sau mỗi lần huấn luyện.

## 5. Gắn mô hình vào web

Chép mô hình đã fine-tune vào `weights/best.pt`, dừng máy chủ, cài phần học sâu rồi chạy lại:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
```

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Mặc định web suy luận trên CPU để dùng được trên máy không có GPU. Nếu PyTorch CUDA đã được cài phù hợp và có GPU NVIDIA:

```powershell
$env:YOLO_DEVICE = "0"
```

```powershell
$env:MODEL_PATH = "D:\Deep Learning\weights\best.pt"
```

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

`MODEL_PATH`, `YOLO_DEVICE`, `STORAGE_DIR` là biến môi trường tùy chọn. Nút “Kiểm tra lại” chỉ đọc trạng thái; **sau khi đổi trọng số phải khởi động lại máy chủ**.

FFmpeg có trong PATH sẽ chuyển video sang MP4/H.264 để xem trên trình duyệt. Nếu thiếu FFmpeg hoặc encoder thất bại, web hiển thị khung hình đầu có đánh dấu và cung cấp AVI để tải, kèm thông báo. Có thể xem AVI bằng VLC. Máy hiện tại đã có FFmpeg.

## 6. Sử dụng và giới hạn

- Ảnh: JPG/JPEG, PNG, WebP; tối đa 20 MB, 24 megapixel. EXIF được chuẩn hóa trước khi suy luận.
- Video: MP4, MOV, AVI, MKV, WebM; tối đa 100 MB, 120 giây, 7.200 khung hình; FPS từ 1 đến 120. Xử lý từng khung hình, không tải cả video vào RAM. Video có kích thước lẻ được cắt tối đa một hàng/cột để mã hóa.
- Chỉnh confidence và IoU trước khi phân tích. Không phát hiện vượt ngưỡng không đồng nghĩa mặt đường chắc chắn không có hư hỏng.
- Kết quả gồm ảnh/video có khung, số box theo lớp, bảng tọa độ, CSV UTF-8 và JSON. Giao diện hiển thị tối đa 200 lượt đầu; tệp xuất chứa toàn bộ.
- CSV ghi `frame_index` bắt đầu từ 0, `timestamp_seconds`, mã lớp, tên, confidence và `x1,y1,x2,y2`. Tọa độ tính trên ảnh/video đã chuẩn hóa.
- Một tiến trình xử lý lần lượt các tác vụ; tối đa 4 tác vụ đang chờ/xử lý và 100 tác vụ trong một phiên. **Chạy một worker**, không dùng `--workers` lớn hơn 1: hàng đợi/trạng thái đang lưu trong RAM.
- Tệp tải lên bị xóa sau khi xử lý. Kết quả nằm tại `storage/outputs/<job_id>` đến khi bấm xóa hoặc dọn thủ công khi máy chủ đã dừng. Danh sách tác vụ không được khôi phục sau khi khởi động lại; tệp kết quả cũ vẫn còn trên đĩa.
- Bản này phục vụ demo cục bộ. Trước khi đưa lên Internet cần bổ sung xác thực, giới hạn request body ở reverse proxy, quota đĩa, lưu hàng đợi bền vững và dọn dữ liệu theo thời hạn.

## 7. API

| Endpoint | Chức năng |
| --- | --- |
| `GET /api/health` | Trạng thái mô hình và giới hạn |
| `POST /api/jobs` | Multipart `file`, `confidence` (0.05–0.95), `iou` (0.10–0.90); trả 202 và ID |
| `GET /api/jobs/{id}` | `queued`, `processing`, `completed` hoặc `failed` |
| `DELETE /api/jobs/{id}` | Xóa kết quả đã hoàn tất/thất bại |

Thiếu mô hình trả 503; định dạng sai 415; quá kích thước 413; tham số sai 422; hàng đợi đầy 429. Tệp đúng phần mở rộng nhưng nội dung hỏng sẽ được đánh dấu `failed` sau khi kiểm tra giải mã.

## 8. Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

```powershell
node --check app/static/app.js
```

29 kiểm thử dùng detector giả **chỉ trong tests** để xác minh luồng API → ảnh/video → khung → xuất báo cáo; không chứng minh chất lượng YOLO. Có kiểm tra chuyển tọa độ VOC, bộ chia theo nhóm, không trùng hash giữa các split, lỗi nhãn trùng mâu thuẫn, ZIP traversal, thiếu mô hình và notebook. Colab đã chạy thực tế và có bằng chứng trong `runs/colab`; Kaggle chưa được chạy trực tiếp.

Kiểm tra máy chủ đang chạy bằng mô hình thật:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.verify_live --image samples/pothole.jpg --video samples/road_test.mp4
```

Video mẫu là slideshow 4 giây tạo từ ảnh test, phục vụ kiểm tra phần mềm; không phải video lái xe độc lập để đo độ chính xác. Nguồn và cách chọn mẫu có trong `samples/ATTRIBUTION.txt` và `samples/manifest.json`.

## 9. Cấu trúc

```text
app/                  FastAPI, detector, media, giao diện HTML/CSS/JS
configs/              Ví dụ data.yaml
scripts/              Download, chuyển dữ liệu, train, evaluate, đóng gói
notebooks/            Notebook Colab/Kaggle
tests/                Kiểm thử pipeline và dữ liệu
docs/                 Kế hoạch thực nghiệm và khung báo cáo
weights/best.pt       Trọng số đã fine-tune trên Colab, dùng cho web
data/                 Dữ liệu (tự tạo, không đóng gói)
runs/                 Kết quả huấn luyện/đánh giá
storage/              Tệp xử lý của web
```

## 10. Tài liệu nguồn

- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) — các biến thể YOLO11 và API.
- [Train](https://docs.ultralytics.com/modes/train/), [Validation](https://docs.ultralytics.com/modes/val/), [Predict](https://docs.ultralytics.com/modes/predict/) — huấn luyện, đánh giá và suy luận.
- [RDD2022](https://github.com/sekilab/RoadDamageDetector) — dữ liệu, nhãn và yêu cầu trích dẫn. Ghi nhận tác giả và kiểm tra điều khoản tại nguồn khi sử dụng/phân phối dữ liệu.

Trích dẫn học thuật nên có: Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2024). *RDD2022: A multi-national image dataset for automatic road damage detection*. Geoscience Data Journal, 11(4), 846–862.
