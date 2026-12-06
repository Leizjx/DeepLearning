# RoadLens — Kết quả thực nghiệm ngày 06/12/2026

## Sản phẩm đã thực hiện

Ứng dụng web tiếng Việt nhận ảnh/video mặt đường, dùng YOLO11n Object Detection để định vị và phân loại bốn dạng hư hỏng: D00 nứt dọc, D10 nứt ngang, D20 nứt mạng lưới và D40 ổ gà. Kết quả gồm bounding box, confidence, số lượt theo lớp, bảng tọa độ và tệp ảnh/video, CSV, JSON.

```mermaid
flowchart LR
    A[Ảnh hoặc video] --> B[Web trên Chrome]
    B --> C[FastAPI và hàng đợi]
    C --> D[Giải mã và chuẩn hóa ảnh]
    D --> E[YOLO11n đã fine-tune]
    E --> F[Lọc confidence và NMS]
    F --> G[Vẽ box và xuất báo cáo]
    G --> B
```

Với video, hệ thống suy luận từng frame và xuất MP4/H.264 khi có FFmpeg. Một hư hỏng xuất hiện ở nhiều frame được đếm nhiều lần. Hệ thống chưa có tracking, GPS, phân đoạn pixel, đo chiều sâu hoặc mức độ nguy hiểm.

## Dữ liệu và bộ chia

Nguồn: [RDD2022 của tác giả](https://github.com/sekilab/RoadDamageDetector), [bản phát hành Figshare](https://figshare.com/articles/dataset/21431547), phần India. Giữ ảnh có XML, kể cả ảnh không có box thuộc bốn lớp mục tiêu; không tự xem ảnh thiếu XML là âm tính. Các nhãn khác được bỏ qua và thống kê trong `stats.json`.

| Split | Ảnh | Không có box mục tiêu | D00 | D10 | D20 | D40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 5.348 | 3.107 | 1.096 | 51 | 1.388 | 2.221 |
| Validation | 1.175 | 691 | 204 | 8 | 299 | 508 |
| Test nội bộ | 1.183 | 685 | 255 | 9 | 334 | 458 |

Tổng 7.706 ảnh, 6.831 box mục tiêu; không phát hiện ảnh trùng SHA-256. Seed 42, chia theo nhóm khối 100 số thứ tự trong tên ảnh. Đây là heuristic, chưa bảo đảm độc lập theo tuyến đường. Test nội bộ khác với tập test chính thức không có nhãn công khai của RDD2022.

![Phân bố dữ liệu thực tế](figures/data_distribution.png)

Hai ảnh âm tính có EXIF xoay được chuẩn hóa trong bản chuyển đổi; ảnh nguồn được giữ nguyên. Hai box có tọa độ mép bằng 0 được xử lý tại mép ảnh. Nhãn VOC chuyển thành tọa độ YOLO chuẩn hóa; bản chuyển đổi có manifest để truy vết.

## Thiết lập huấn luyện

YOLO11n khởi tạo từ trọng số COCO `yolo11n.pt`, thay đầu ra thành bốn lớp và fine-tune. Tham số: ảnh 640, batch 16, 60 epochs, seed 42, deterministic=True, workers=2, optimizer tự động chọn AdamW, patience=15, close_mosaic=10. Không lật dọc hoặc xoay lớn vì có thể làm sai ý nghĩa hướng nứt. Cấu hình chính xác ở `runs/colab/runs/yolo11n_baseline/args.yaml`.

Đã thao tác trực tiếp qua Chrome trên Google Colab: Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130, Ultralytics 8.4.228. Sau epoch 9, phiên được tiếp tục từ `last.pt` để giảm log làm nặng giao diện. `results.csv` ghi liên tục đủ epoch 1–60; cột time được đặt lại sau resume, không lấy riêng dòng cuối làm tổng thời gian toàn bộ thí nghiệm.

Chọn `best.pt` theo validation; sau khi hoàn tất mới chạy đánh giá test. Không thay cấu hình dựa trên kết quả test. `training_run.json` ghi đường dẫn chính xác của lần chạy đã hoàn tất. Mô hình triển khai là bản sao đúng của checkpoint xuất từ Colab.

![Loss và chỉ số validation qua 60 epoch](../runs/colab/runs/yolo11n_baseline/results.png)

Loss train giảm qua quá trình học. mAP validation tăng nhưng vẫn thấp; việc chạy đủ epoch không đồng nghĩa mô hình đã đạt chất lượng triển khai thực tế.

## Kết quả trên test nội bộ

Nguồn số liệu gốc: `runs/colab/evaluation/test/evaluation.json` và nhật ký đánh giá trong `runs/colab/command_logs`. Đánh giá 1.183 ảnh, 1.056 box; device=0, batch=16, imgsz=640, conf=0.001, NMS IoU=0.7.

| Lớp | Precision (%) | Recall (%) | AP50 (%) | AP50–95 (%) |
| --- | ---: | ---: | ---: | ---: |
| D00 — Nứt dọc | 39,69 | 28,24 | 24,82 | 11,26 |
| D10 — Nứt ngang | 36,31 | 22,22 | 21,11 | 7,97 |
| D20 — Nứt mạng lưới | 53,13 | 60,78 | 59,84 | 25,64 |
| D40 — Ổ gà | 48,42 | 41,05 | 40,85 | 16,26 |
| Trung bình bốn lớp | **44,39** | **38,07** | **36,65** | **15,28** |

Precision/Recall do evaluator tổng hợp ở ngưỡng F1 tốt nhất; không tương đương kết quả tại confidence giao diện 0,25. mAP50–95 đánh giá định vị ở nhiều ngưỡng IoU, chặt hơn mAP50. Không gọi mAP50 là “độ chính xác phân loại” hoặc diễn giải các chỉ số này thành cam kết phát hiện mọi hư hỏng.

Thời gian trung bình evaluator báo trên T4: tiền xử lý 1,394 ms/ảnh, suy luận 4,065 ms/ảnh, hậu xử lý 1,701 ms/ảnh. Đây là điều kiện batch của evaluator, không phải độ trễ web trên CPU hoặc FPS video thực tế.

![Confusion matrix test](../runs/colab/evaluation/test/confusion_matrix_normalized.png)

Ma trận sử dụng ngưỡng của lần đánh giá, khác ngưỡng giao diện. Giá trị đường chéo không phải độ chính xác chung của sản phẩm và không thay thế bảng AP/Recall. Ví dụ nhãn và dự đoán của các batch test có trong cùng thư mục để đối chiếu cả bỏ sót và báo nhầm.

## Kiểm tra ứng dụng

Đã chạy 29 kiểm thử mã nguồn, tất cả đạt; có một cảnh báo deprecation từ test adapter Starlette/httpx. Python compileall và JavaScript syntax check thành công.

Đã kiểm tra HTTP với chính `weights/best.pt` cuối trên Windows/CPU: tải ảnh và video, box nằm trong kích thước ảnh, thống kê khớp CSV/JSON, tên tệp tiếng Việt, kết quả không có box tại ngưỡng cao, đầu vào rỗng/sai định dạng, và xóa kết quả. Báo cáo máy đọc được: `runs/verification/live/verification.json`.

Trên Chrome, video MP4 kết quả phát hết 4 giây, chuyển về bản gốc được; JSON tải qua nút giao diện khớp 72 lượt của lần thử (D00=24, D10=0, D20=6, D40=42). Xóa kết quả đưa giao diện về trạng thái chưa có kết quả. Ảnh kết quả, bảng tọa độ và nút CSV cũng đã được kiểm tra trong phiên dùng checkpoint tạm trước đó.

Video mẫu là slideshow 24 frame, 6 FPS từ bốn ảnh test; không phải video lái xe độc lập. Nguồn ảnh và cách chọn theo ground truth được ghi ở `samples/manifest.json` và `samples/ATTRIBUTION.txt`. Kết quả kiểm thử chức năng không phải phép đo độ chính xác video ngoài thực địa.

## Hạn chế và phạm vi kết luận

- Chất lượng baseline còn hạn chế: mAP50 36,65%, mAP50–95 15,28%; vẫn có bỏ sót, báo nhầm và box định vị chưa khít.
- D10 chỉ có 51 box train, 8 validation, 9 test; kết quả của lớp này biến động mạnh, chưa đủ cơ sở kết luận tổng quát.
- Chưa đánh giá độc lập trên đường Việt Nam, các tuyến đường xác minh độc lập hoặc video lái xe thực. Không suy rộng số liệu India thành độ chính xác tại Việt Nam.
- Chưa chạy YOLO11s hoặc nhiều seed để so sánh; chưa có ablation hoặc khoảng tin cậy. Hướng tiếp theo là bổ sung dữ liệu nứt ngang, chia theo tuyến khi có metadata, kiểm tra nhãn và so sánh mô hình trên cùng validation trước một lần đánh giá test mới.

Gói nộp có mã nguồn, notebook tái chạy, mô hình, dữ liệu thống kê/manifest, log gốc, metrics, biểu đồ và mẫu thử. Bản notebook đã thực thi vẫn ở tài khoản Colab; không tạo hoặc gán nhãn giả notebook có output. Không cần huấn luyện lại để chạy bản web đã kèm trọng số.

Trích dẫn dữ liệu: Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2024). *RDD2022: A multi-national image dataset for automatic road damage detection*. Geoscience Data Journal, 11(4), 846–862. Tài liệu mô hình: [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/).
