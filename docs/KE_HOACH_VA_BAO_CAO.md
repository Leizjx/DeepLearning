# Kế hoạch thực nghiệm và khung báo cáo

## Mục tiêu và câu hỏi nghiên cứu

Xây dựng hệ thống định vị và phân loại ổ gà, nứt dọc, nứt ngang, nứt mạng lưới trong ảnh/video. Kiểm tra YOLO11 có phát hiện đủ bốn loại hư hỏng trên tập test chưa xuất hiện khi train hay không; phân tích đánh đổi giữa tốc độ và độ chính xác.

Sản phẩm cần nộp: mã nguồn, notebook có kết quả thật, mô hình `best.pt`, bộ chia dữ liệu/seed, báo cáo, slide và video demo. Làm rõ đây là hỗ trợ kiểm tra bằng ảnh, chưa thay thế đánh giá hiện trường.

## Lộ trình gợi ý bốn tuần

| Giai đoạn | Việc làm | Điều kiện hoàn thành |
| --- | --- | --- |
| Tuần 1 | Tải RDD2022, khảo sát nhãn, chia nhóm, kiểm tra box | Có stats/manifest; đủ bốn lớp ở các split; xem ảnh và nhãn đúng |
| Tuần 2 | Train YOLO11n; xem loss, ví dụ lỗi; chỉnh bằng validation | Có checkpoint baseline, log cấu hình, biểu đồ |
| Tuần 3 | Nếu đủ GPU: YOLO11s cùng split; chốt mô hình và đánh giá test | Có metrics test, confusion matrix, kết quả theo lớp |
| Tuần 4 | Gắn best.pt vào web, thử ảnh/video mới, hoàn thiện báo cáo/demo | Chạy được tải tệp → phát hiện → vẽ box → tải kết quả |

Thời gian trên là kế hoạch công việc, không phải thời lượng huấn luyện. Nếu thời hạn ngắn, ưu tiên một baseline YOLO11n đã kiểm chứng và báo cáo trung thực.

## Thiết kế thí nghiệm

1. Chốt dữ liệu và manifest trước. Tập test giữ nguyên. Nếu có tuyến/chuyến quay, chia theo tuyến/chuyến; mặc định nhóm tên ảnh chỉ là heuristic.
2. Thống kê số ảnh, số box, số ảnh âm tính, phân bố kích thước box từng lớp; xem ví dụ nhãn lỗi và mất cân bằng dữ liệu. Không loại ảnh chỉ vì mô hình dự đoán sai.
3. Train YOLO11n từ COCO: 640, seed 42, batch 16 (giảm nếu thiếu VRAM), tối đa 60 epochs, patience 15. Ghi GPU, phiên bản thư viện, thời gian train thực tế và epoch dừng.
4. Dùng validation để so sánh cấu hình và chọn confidence. Có thể so sánh YOLO11n/YOLO11s trên cùng split; không cần chạy nhiều mô hình khi tài nguyên hạn chế.
5. Sau khi chốt, chạy đánh giá test và giữ nguyên kết quả. Precision/Recall tổng hợp của Ultralytics có thể ở ngưỡng F1 tốt nhất, khác với ngưỡng giao diện.
6. Đo tốc độ trên cùng phần cứng, kích thước ảnh, batch; phân biệt thời gian suy luận với tổng thời gian giải mã/vẽ/xuất tệp. Đo sau vài lượt warm-up; báo trung vị và điều kiện đo. Độ trễ web trong báo cáo JSON là thời gian từng tác vụ, chưa phải benchmark chuẩn.
7. Kiểm tra ảnh/video đường Việt Nam chưa có trong train. Nếu tự gán nhãn để đánh giá, mô tả quy tắc nhãn và số lượng; không trộn vào tập train sau khi đã đo test mà giữ kết quả cũ.

Các yếu tố dễ gây sai: bóng cây/vạch sơn giống vết nứt; ổ gà có nước; hư hỏng nhỏ ở xa; chuyển động nhòe; ánh sáng yếu; nhầm nứt dọc/ngang do phối cảnh; nứt mạng lưới và vết vá. Lưu cả ví dụ đúng, bỏ sót và báo nhầm.

## Bảng kết quả để điền sau huấn luyện

Không điền số ước lượng vào kết quả thực nghiệm. Để “Chưa đo” cho đến khi có đầu ra thật.

| Mô hình | Split | Precision | Recall | mAP50 | mAP50–95 | ms/ảnh | Phần cứng |
| --- | --- | --- | --- | --- | --- | --- | --- |
| YOLO11n | Test nội bộ | 0,4439 | 0,3807 | 0,3665 | 0,1528 | 4,065 (inference evaluator, batch 16) | Tesla T4 |
| YOLO11s (tùy chọn) | Cùng test | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa ghi |

Thêm bảng theo D00/D10/D20/D40. Nếu lớp vắng mặt trong tập đánh giá, ghi “Không đánh giá được”, không diễn giải giá trị mAP mặc định thành kết quả của lớp đó.

Đã thực hiện baseline YOLO11n ngày 06/12/2026. Bảng theo lớp, biểu đồ và phân tích giới hạn đã điền trong [KET_QUA_THUC_NGHIEM.md](KET_QUA_THUC_NGHIEM.md); YOLO11s là hướng mở rộng chưa chạy.

## Dàn ý báo cáo

1. **Giới thiệu:** bài toán, lý do, mục tiêu, đầu vào/đầu ra, giới hạn phạm vi.
2. **Cơ sở lý thuyết:** Object Detection, bounding box, IoU, NMS, transfer learning; kiến trúc YOLO11 theo tài liệu gốc. Giải thích confidence không tương đương độ chính xác chung.
3. **Dữ liệu:** nguồn/trích dẫn, taxonomy, ví dụ nhãn, quy đổi VOC→YOLO, bộ chia theo nhóm, loại trùng, mất cân bằng, augmentation. Không dùng xoay lớn hoặc lật dọc dễ làm sai ý nghĩa hướng nứt.
4. **Phương pháp:** cấu hình mô hình, loss/thành phần theo phiên bản Ultralytics thực dùng, optimizer thực tế trong `args.yaml`, seed, GPU, chọn best theo validation.
5. **Thiết kế hệ thống:** trình duyệt → FastAPI → hàng đợi → detector → vẽ box → JSON/CSV/video; cách xử lý video theo từng frame; trạng thái lỗi.
6. **Thực nghiệm:** số liệu test thật, biểu đồ train/val, confusion matrix, per-class, tốc độ, ví dụ sai và phân tích nguyên nhân.
7. **Demo:** giao diện, luồng ảnh/video, thay confidence, tải báo cáo; phân biệt số lượt video và số hư hỏng độc lập.
8. **Kết luận:** mức hoàn thành, hạn chế miền dữ liệu, chưa có GPS/phân đoạn/ước lượng chiều sâu; hướng cải tiến có cơ sở.
9. **Tài liệu tham khảo và phụ lục:** nguồn RDD2022, YOLO11, lệnh tái lập, manifest, phiên bản môi trường.

## Kịch bản demo khoảng 3–5 phút

- Giới thiệu bốn loại hư hỏng và mô hình đã fine-tune.
- Tải một ảnh test chưa dùng train; trình bày nhãn, confidence và tọa độ.
- Chỉnh ngưỡng và chạy lại, giải thích thay đổi số box; không hứa luôn cải thiện kết quả.
- Tải video ngắn, xem khung phát hiện và xuất CSV/JSON. Nói rõ đếm lặp giữa các frame.
- Cho thấy một ví dụ bỏ sót/báo nhầm và một hướng cải tiến.
- Kết thúc bằng metrics test đã đo và giới hạn hệ thống.

## Những câu hỏi nên tự giải thích được khi bảo vệ

- Vì sao dùng detection thay vì classification? Vì cần biết vị trí và có nhiều loại hư hỏng trong một ảnh.
- Vì sao fine-tune thay vì train từ đầu? Khởi tạo đặc trưng đã học giúp phù hợp hơn với dữ liệu/chi phí của đồ án; vẫn phải đánh giá thật.
- mAP50 khác mAP50–95 thế nào? Ngưỡng IoU đánh giá chặt chẽ khác nhau; trình bày chính xác theo định nghĩa trong báo cáo.
- Làm sao tránh leakage? Chia nhóm trước huấn luyện, giữ test, loại trùng; thừa nhận heuristic tên ảnh chưa bảo đảm tuyến độc lập.
- Có đếm được số ổ gà duy nhất trong video không? Chưa; hiện là detection từng frame. Muốn đếm duy nhất cần thêm tracking/liên kết không gian và đánh giá riêng.
- Có đo mức độ nguy hiểm hay vị trí GPS không? Chưa nằm trong phạm vi dữ liệu và hệ thống hiện tại.
