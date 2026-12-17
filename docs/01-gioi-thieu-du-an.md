# Giới thiệu dự án: Cải tiến YOLOv8 cho nhận diện biển báo giao thông Việt Nam

## 1. Bối cảnh và động lực

Nhận diện biển báo giao thông (Traffic Sign Detection and Recognition - TSDR) là bài toán cốt lõi trong xe tự lái và hệ thống hỗ trợ người lái (ADAS). Ở Việt Nam, hệ thống biển báo có 52 lớp theo tiêu chuẩn QCVN 41:2019/BGTVT, bao gồm biển báo cấm, biển báo nguy hiểm, biển báo hiệu lệnh, biển báo chỉ dẫn, biển biển báo phụ và các biển báo đặc biệt. Đặc thách chính:

- **Vật thể nhỏ**: Nhiều biển báo xuất hiện ở xa, chiếm diện tích bbox < 32×32 pixel.
- **Đa dạng điều kiện**: Ánh sáng thay đổi, che khuất, mờ chuyển động, nhiễu thời tiết.
- **Mất cân bằng lớp**: Một số biển báo hiếm (P.117*, B.8a) chỉ có vài mẫu trong tập test.

YOLOv8n (nano) là mô hình phát hiện một giai đoạn (single-stage) nhẹ, phù hợp triển khai real-time. Tuy nhiên, kiến trúc gốc chỉ có 3 đầu phát hiện (P3, P4, P5) ứng với bước nhảy 8, 16, 32 pixel, làm giảm độ nhạy với vật thể rất nhỏ. Đề tài này nghiên cứu việc thêm tầng P2 (bước nhảy 4) và các kỹ thuật tăng cường độ bền (robustness) để cải thiện hiệu năng trên bài toán biển báo Việt Nam.

## 2. Mục tiêu nghiên cứu

1. **Xây dựng pipeline dữ liệu chuẩn**: EDA, loại lỗi nhãn, chia train/val/test không rò rỉ (near-duplicate removal bằng pHash).
2. **Thiết lập baseline**: YOLOv8n tại imgsz=640 và 1024.
3. **Cải tiến kiến trúc**: YOLOv8n-P2 (thêm tầng P2 head) cho phát hiện vật thể nhỏ.
4. **Ablation study**: Đánh giá đóng góp của Gaussian blur augmentation và Wise-IoU v3 loss.
5. **Đánh giá toàn diện**: Test, small32 (vật thể < 32×32 px), OOD (motion blur 15 px), so sánh mAP, Precision, Recall, latency, tham số, FLOPs.
6. **Triển khai demo**: Ứng dụng Streamlit cho ảnh, video, camera real-time.

## 3. Câu hỏi nghiên cứu (RQ)

| RQ | Câu hỏi | Giả thuyết |
|---|---|---|
| RQ1 | Thêm tầng P2 có cải thiện phát hiện vật thể nhỏ không? | P2 cải thiện mAP trên small32 so với baseline ở cùng imgsz=1024. |
| RQ2 | Blur augmentation có giúp mô hình chịu được ảnh mờ OOD không? | Train với Gaussian blur làm giảm mức sụt giảm hiệu năng trên motion blur OOD. |
| RQ3 | Cấu hình nào đạt trade-off tốt nhất giữa độ chính xác và chi phí tính toán? | Có một cấu hình cân bằng mAP50-95 / latency / FLOPs cho thiết bị triển khai. |

## 4. Đóng góp chính

- Pipeline dữ liệu 52 lớp Việt Nam với split near-duplicate-free (SHA-256 cố định).
- Thí nghiệm có kiểm soát: 5 cấu hình (Exp 1–5), 3 seed cho P2, ablation đầy đủ.
- Kết quả thực nghiệm: Baseline 1024 vượt trội hơn P2 trên test, small32, OOD và tốc độ.
- Mã nguồn tái lập được: train, eval, tạo tập small32/OOD, Streamlit demo.
- Tài liệu báo cáo: kết quả chi tiết, phân tích RQ, hạn chế, hướng phát triển.

## 5. Phạm vi và giới hạn

- **Đã làm**: Baseline 640/1024, P2 1024 (3 seed), P2+Blur (3 seed), P2+Wise-IoU v3 (3 seed), đánh giá test/small32/OOD, Streamlit.
- **Chưa làm / Hạn chế**: Baseline chỉ 1 seed; P2 chỉ nạp 50% trọng số COCO; 50 epoch chưa hội tụ; small32 nhỏ (154 ảnh); OOD chỉ 1 mức mờ; không có baseline phân loại (ResNet-18/MobileNetV3); latency đo batch 8 không phải end-to-end.

## 6. Môi trường và tái lập

| Thành phần | Huấn luyện (Kaggle) | Local (Windows CPU) |
|---|---|---|
| Python | 3.13.16 | 3.12.7 |
| PyTorch | 2.11.0+cu130 | 2.14.0+cpu |
| Ultralytics | 8.4.244 | 8.4.183 |
| GPU | Tesla T4 (1-2 GPU) | CPU only |
| Batch P2 | 8 (1 GPU) / 16 (2 GPU) | 4-8 |

Checkpoint và log đã lưu tại `runs/detect/` và `results/logs/`. Xem `README.md` để biết lệnh cài đặt và chạy lại.