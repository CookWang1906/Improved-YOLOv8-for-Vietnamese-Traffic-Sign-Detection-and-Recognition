# Nghiên cứu và cải tiến YOLOv8 trong phát hiện và nhận diện biển báo giao thông Việt Nam

Repository nghiên cứu YOLOv8n cho 52 lớp biển báo giao thông Việt Nam, gồm tiền xử lý dữ liệu, huấn luyện baseline, đánh giá và lộ trình triển khai ứng dụng demo.

- Sinh viên thực hiện: Trần Quốc Hoàng - 3123580015
- Năm thực hiện: 2026-2027
- Môi trường kiểm chứng: Windows, Python 3.12.7
- Thư viện chính: PyTorch CPU/CUDA, Ultralytics, OpenCV, Streamlit

## Trạng thái triển khai

| Hạng mục | Trạng thái | Ghi chú |
|---|---|---|
| EDA dữ liệu | Đã có | 3,216 ảnh, 3,216 nhãn, 52 lớp, 8,334 đối tượng |
| Chuẩn bị dữ liệu | Đã có | Chia train/val/test và loại bỏ nhãn rỗng, ảnh trùng, ảnh mờ |
| Baseline YOLOv8n 640 | Đã huấn luyện | Có trọng số `best.pt`, log và kết quả eval |
| YOLOv8n 1024 | Đã huấn luyện | Có trọng số `best.pt`, log và kết quả eval |
| P2 Head | Chưa triển khai | Chưa có mô hình/mã huấn luyện riêng |
| Blur/augmentation ablation | Chưa triển khai | Chưa có cấu hình thí nghiệm hoàn chỉnh |
| Wise-IoU loss | Chưa triển khai | Chưa có mã loss hoặc ablation |
| Robustness/OOD test | Chưa triển khai | Chưa có bộ dữ liệu nhiễu tiêu chuẩn |
| Streamlit demo | Chưa hoàn thiện | `app/main.py` hiện chưa có mã ứng dụng |
| Unit test tiền xử lý | Đã đạt | 8/8 test data preparation đang pass |

### Kết quả đã có

Hai lần đánh giá baseline dùng cùng tập test gồm 477 ảnh và 1,289 đối tượng:

| Mô hình | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| YOLOv8n, 640 | 0.8794 | 0.9025 | 0.9495 | 0.7354 |
| YOLOv8n, 1024 | 0.9471 | 0.9093 | 0.9654 | 0.7586 |

Mô hình 1024 cải thiện tổng thể, nhất là Precision (+0.0677) và mAP@50-95 (+0.0232). Kết luận chi tiết trong [docs/model-comparison-yolov8n.md](docs/model-comparison-yolov8n.md).

## Cấu trúc thư mục

```text
.
├── app/                 # Streamlit demo; đang chờ triển khai
├── configs/             # Cấu hình dataset YOLO
├── data/
│   ├── raw-data/        # Dataset gốc
│   └── processed-data/  # train/val/test đã chuẩn hóa
├── docs/                # Tài liệu nghiên cứu và báo cáo
├── exps/                # Dự trữ thí nghiệm
├── notebooks/           # EDA và data preparation
├── results/
│   ├── eda/             # Kết quả kiểm tra và thống kê dữ liệu
│   ├── logs/            # Log huấn luyện/đánh giá
│   └── figures/tables/  # Biểu đồ và bảng kết quả
├── runs/
│   ├── detect/          # Trọng số và output huấn luyện
│   └── eval/            # Output đánh giá trên test
├── src/
│   ├── data_preparation.py
│   └── training/        # Train/eval baseline
└── tests/               # Unit test dữ liệu và mô hình
```

## Cài đặt

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python versions.py
```

Tải dataset từ Kaggle, giải nén vào `data/raw-data/` và giữ cấu trúc `images/`, `labels/`, `classes.txt`.

## Chuẩn bị dữ liệu

Các notebook sau mô tả quy trình EDA và tiền xử lý:

- `notebooks/01_eda_check.ipynb`
- `notebooks/01_eda_statistics.ipynb`
- `notebooks/02_data_preparation.ipynb`

Mã tiền xử lý trong `src/data_preparation.py` hỗ trợ kiểm tra EDA, loại lỗi nhãn, phát hiện ảnh trùng/gần trùng, đo độ mờ và tạo dữ liệu train/val/test. Luồng này chưa được bọc thành CLI đầy đủ; hiện nên chạy qua notebook hoặc import các hàm trong mã nguồn.

Cấu hình dataset được viết tại [configs/dataset.yaml](configs/dataset.yaml), trỏ đến `data/processed-data/`.

## Huấn luyện và đánh giá baseline

```powershell
# Huấn luyện YOLOv8n 640
python src/training/train_baseline.py

# Đánh giá trọng số baseline 640
python src/training/eval_baseline.py --weights "runs/detect/baseline_yolov8n/weights/best.pt"

# Đánh giá mô hình 1024
python src/training/eval_baseline.py --weights "runs/detect/baseline_yolov8n_1024/weights/best.pt" --imgsz 1024
```

Script huấn luyện hiện chỉ cung cấp cấu hình baseline 640. Việc huấn luyện 1024 nên được chuyển sang script/cấu hình CLI riêng để tái lập thí nghiệm.

## Kiểm tra

```powershell
python -m unittest discover -s tests -v
python -m compileall -q src app tests
```

Kết quả hiện tại: 8 test tiền xử lý pass. `tests/test_baseline_model.py` chỉ kiểm tra tải/khởi tạo mô hình và hiện xóa `yolov8n.pt` sau kiểm thử; cần thay bằng test không tải trọng số mạng hoặc dùng fixture cố định.

## Thí nghiệm chưa hoàn thiện

- Triển khai P2 Head và kiểm tra tham số/FLOPs/FPS.
- Ablation P2, blur augmentation và Wise-IoU.
- Chia nhỏ đánh giá theo kích thước bounding box và nhóm lớp hiếm.
- Chạy lặp nhiều seed và báo độ lệch.
- Benchmark cùng `imgsz`, batch, thiết bị và số lần lặp.
- Xây dựng Streamlit: tải ảnh/video, chọn checkpoint, webcam, hiển thị confidence.
- Thêm test cấu hình, CLI, smoke test mô hình và test ứng dụng.

Danh sách công việc chi tiết và thứ tự ưu tiên trong [tasks.md](tasks.md).
