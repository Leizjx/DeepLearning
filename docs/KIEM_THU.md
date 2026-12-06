# Kết quả kiểm tra mã nguồn — 06/12/2026

Môi trường web: Windows, Python 3.13.3, PyTorch 2.11.0+cu128, Ultralytics 8.4.228. CUDA trên RTX 3050 Laptop đã kiểm tra hoạt động. Mô hình đã huấn luyện đủ 60 epoch trực tiếp trên Google Colab qua Chrome, GPU Tesla T4; không huấn luyện trên máy Windows. Máy chủ cuối dùng `weights/best.pt` trên CPU, tại cổng 8000.

**Kết quả cuối:** 29/29 kiểm thử đạt; kiểm tra HTTP bằng mô hình cuối đạt cho ảnh, video H.264, CSV/JSON, tên Unicode, ngưỡng cao không có box, đầu vào sai/rỗng và xóa kết quả. Video kết quả phát tới 0:04/0:04 trong Chrome. Số liệu chất lượng mô hình nằm ở [kết quả thực nghiệm](KET_QUA_THUC_NGHIEM.md), không suy ra từ số test phần mềm.

## Kiểm tra đã thực hiện

- `python -m pytest -q -o faulthandler_timeout=30`: **29 passed trong 28,88 giây**, 1 cảnh báo deprecation từ Starlette về test adapter httpx; không có lỗi kiểm thử. Trên môi trường Codex Windows, chạy kiểm thử API ngoài sandbox vì sandbox chặn socket nội bộ dùng bởi asyncio.
- Đã sửa nhận nhầm Colab thành Kaggle: notebook chọn nền tảng rõ ràng bằng `RUNTIME`. Kiểm thử xác minh cả nhánh tải tệp Colab và nhánh Kaggle khi thư mục input cùng tồn tại.
- Đã quan sát HTTP 403 từ đường S3 India. Đã tải `RDD2022/India.zip` 526.709.145 byte qua HTTP Range từ Figshare và giải nén thành công, không tải cả gói nhiều quốc gia.
- Kiểm thử nguồn Figshare bằng ZIP lồng nhau: chỉ tải quốc gia đã chọn, kiểm tra giải nén và SHA-256; từ chối máy chủ bỏ qua hoặc trả sai HTTP Range trước khi đọc thân phản hồi. Kiểm tra stdout/stderr của tiến trình con xuất hiện trong output notebook khi lệnh lỗi.
- `python -m compileall -q app scripts`: thành công.
- `node --check app/static/app.js`: thành công.
- Notebook: mọi code cell biên dịch được. Đã chạy trực tiếp trên Colab: tải nguồn, cài thư viện, tải India, chuyển dữ liệu, kiểm tra nhãn và bắt đầu huấn luyện trên GPU T4. Sau khi giảm log giao diện, đã kiểm tra checkpoint epoch 9 và resume từ epoch 10, giữ nguyên mục tiêu 60 epochs.
- Nhật ký notebook: giữ đầy đủ stdout/stderr trong tệp, giảm tần suất hiển thị tiến độ; đã kiểm thử log đầy đủ, thông báo lỗi và kết thúc tiến trình con khi ngắt ô. Notebook dùng manifest đường dẫn checkpoint của chính lần train vừa hoàn tất.
- Trình duyệt: trang chủ hiển thị đúng, trạng thái thiếu trọng số rõ ràng, nút phân tích bị khóa khi chưa có mô hình, thanh confidence cập nhật, nút kiểm tra trạng thái và điều hướng hướng dẫn hoạt động; không ghi nhận lỗi console trong các thao tác này.
- Pipeline kiểm thử dùng detector giả chỉ trong tests. Kiểm tra cả ảnh, video H.264 khi có FFmpeg, AVI dự phòng khi thiếu FFmpeg, báo cáo CSV/JSON, xóa kết quả, giới hạn tải lên/hàng đợi và các trường hợp lỗi.
- Dữ liệu: kiểm tra quy đổi VOC, ảnh âm tính, thứ tự bốn lớp, bộ chia nhóm tái lập, hash không trùng giữa các split, từ chối nhãn trùng mâu thuẫn và ZIP traversal.
- EXIF: giữ và chuẩn hóa ảnh âm tính xoay 90°/270°; không sửa ảnh nguồn; từ chối ảnh có box nếu chưa biết hệ tọa độ nhãn. Chấp nhận xmin/ymin=0 tại mép ảnh nhưng vẫn từ chối tọa độ âm.

## Kết quả chuyển đổi India thực tế

Lệnh: `python -X utf8 -m scripts.prepare_dataset --source data/raw/extracted --output data/road_damage --seed 42`.

| Split | Ảnh | D00 | D10 | D20 | D40 |
| --- | --- | --- | --- | --- | --- |
| Train | 5348 | 1096 | 51 | 1388 | 2221 |
| Val | 1175 | 204 | 8 | 299 | 508 |
| Test nội bộ | 1183 | 255 | 9 | 334 | 458 |

Tổng 7706 ảnh có XML, 6831 box thuộc bốn lớp, 4483 ảnh không có box thuộc bốn lớp. Không có ảnh trùng SHA-256. Hai ảnh EXIF xoay (đều là ảnh âm tính) được chuẩn hóa; hai box xmin=0 được xử lý tại mép ảnh. Các nhãn ngoài D00/D10/D20/D40 bị bỏ qua và được ghi số lượng trong stats.json. Bộ chia là heuristic theo nhóm tên ảnh; D10 rất ít nên cần thảo luận hạn chế hoặc bổ sung quốc gia trong thí nghiệm tiếp theo.

![Phân bố ảnh và bounding box thực tế](figures/data_distribution.png)

Biểu đồ tạo từ `data/road_damage/stats.json` bằng `python -m scripts.make_dataset_figure`. “Without target boxes” chỉ có nghĩa không có box thuộc bốn lớp mục tiêu; không khẳng định ảnh hoàn toàn không có hư hỏng khác.

## Kiểm tra mô hình Colab tạm trong lúc train

Đã tải checkpoint `best.pt` trực tiếp qua giao diện tệp Colab trong Chrome và lưu riêng thành `weights/colab_interim.pt`. Checkpoint chứa epoch 14 theo chỉ số bắt đầu từ 0, tức hoàn tất epoch 15; xác minh task `detect` và đúng thứ tự D00/D10/D20/D40.

- Máy chủ thử tạm ở cổng 8001, CPU, tách khỏi máy chủ chính cổng 8000.
- `scripts.verify_live` đạt với ảnh thật, video MP4 thử nghiệm 24 frame, xuất CSV/JSON, ràng buộc tọa độ box, tên tệp tiếng Việt, ngưỡng 0,95 không có box, từ chối tệp rỗng/sai định dạng và xóa kết quả. Video H.264 giải mã đủ 24 frame. Bằng chứng: `runs/verification/interim/verification.json`.
- Trên Chrome: chọn ảnh, chạy suy luận, hiển thị box và thống kê, chuyển về bản gốc, mở bảng tọa độ và tải CSV hoạt động. Tệp CSV tải về khớp D20, confidence 0,3734, box [2,68; 511,10; 482,98; 716,36] trên ảnh 720×720.
- Video thử là slideshow tạo từ ảnh test, không phải video lái xe độc lập. Những kiểm tra này xác minh chức năng phần mềm; chưa chứng minh chất lượng mô hình hoặc thay thế đánh giá tập test.
- Chưa đóng gói checkpoint tạm thành mô hình nộp bài. Cần lặp lại kiểm tra bằng checkpoint cuối cùng sau khi train và đánh giá xong.

## Kết quả Colab và kiểm tra cuối

[Notebook Colab của phiên chạy](https://colab.research.google.com/drive/1TzW92xRh_2lm3a2666UjuJM3_7YV1dzv) thuộc tài khoản người dùng, không tự thay đổi quyền chia sẻ. Môi trường: Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130, Ultralytics 8.4.228. `training_run.json` xác nhận hoàn tất; `results.csv` có đủ epoch 1–60. `evaluation/test/evaluation.json` và log gốc xác nhận 1.183 ảnh, 1.056 box test. Gói kết quả được tải trực tiếp từ Colab qua Chrome; kiểm tra ZIP CRC thành công và đã chép đúng `best.pt` vào web.

- HTTP cuối: `runs/verification/live/verification.json` có `passed: true`, `model: best.pt`, CPU. Ảnh mẫu có 2 box D40 ở confidence 0,25; ảnh cùng loại với confidence 0,95 không có box. Đây là quan sát đầu ra, không phải khẳng định hai box đều khớp ground truth.
- Video thử: giải mã đủ 24 frame, MP4/H.264 xem được trên Chrome. Thống kê D00=24, D10=0, D20=6, D40=42, tổng 72 lượt, khớp JSON tải từ nút trên giao diện. Chuyển bản gốc và xóa kết quả hoạt động.
- Thời gian HTTP CPU đo một lượt: ảnh đầu 2,458 giây gồm warm-up, video 24 frame 2,274 giây, ảnh ngưỡng cao sau warm-up 0,088 giây. Không dùng ba số này như benchmark ổn định hoặc tốc độ T4.
- Tệp notebook trong gói là bản tái chạy; không gắn nhãn giả là notebook đã lưu output. Log thực thi đầy đủ, biểu đồ, cấu hình, manifest và metrics gốc được đóng kèm ở `runs/colab`. Việc tải riêng notebook có output gặp lỗi công cụ đọc giao diện tab Colab; không ảnh hưởng các tệp thực nghiệm đã tải và xác minh.
- Kaggle và video lái xe thực độc lập chưa được kiểm tra trực tiếp.

## Phiên bản thư viện đã dùng cho kiểm thử web

| Thư viện | Phiên bản |
| --- | --- |
| fastapi | 0.165.2 |
| uvicorn | 0.55.0 |
| python-multipart | 0.0.34 |
| numpy | 2.2.6 |
| opencv-python | 4.13.0.92 |
| Pillow | 11.2.1 |
| PyYAML | 6.0.4 |
| pytest | 9.2.0 |
| httpx | 0.29.0 |

Các tệp requirements khai báo khoảng phiên bản. Khi huấn luyện, lưu environment.json và log pip của phiên GPU để tái lập đúng môi trường.
