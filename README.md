# Nghiên cứu và cải tiến YOLOv8 trong phát hiện và nhận diện biển báo giao thông Việt Nam

## Mô tả dự án
Dự án nghiên cứu và triển khai các phương pháp cải tiến kiến trúc YOLOv8 cho bài toán phát hiện và nhận diện biển báo giao thông trên dữ liệu thực tế tại Việt Nam.

- **Thành viên:** Trần Quốc Hoàng (3123580015)
- **Thời gian thực hiện:** 2026 - 2027
- **Môi trường:** Python 3.12.7, chạy trên CPU (không có GPU NVIDIA)

## Mục tiêu nghiên cứu
- Khảo sát và cải tiến kiến trúc YOLOv8 để tăng khả năng nhận diện vật thể nhỏ (biển báo giao thông) trong các điều kiện phức tạp.
- Đánh giá tác động của tầng P2 Head, Augmentation (Blur) và hàm loss Wise-IoU đến hiệu năng mô hình.
- Triển khai ứng dụng demo Streamlit cho phép tải ảnh/video và thực hiện nhận diện trực tiếp.

## Quy trình thực thi tổng thể
```text
Dataset (Kaggle VN Traffic Signs)
      |
      v
Data Inspection & Preprocessing (EDA, chia train/val/test 70/15/15)
      |
      v
Huấn luyện YOLOv8n Baseline (imgsz=640, CPU)
      |
      v
Huấn luyện YOLOv8n (imgsz=1024)
      |
      v
Xây dựng YOLOv8n-P2 (thêm P2 Head)
      |
      v
Ablation Study (đánh giá P2, Augmentation, Loss)
      |
      v
Đánh giá hiệu năng (mAP, Precision, Recall, FPS, Parameters)
      |
      v
Triển khai ứng dụng Streamlit (Image / Video / Webcam)
      |
      v
Kết quả và Báo cáo nghiên cứu
```

## Cách chạy dự án (Step-by-step)

### 1. Khởi tạo môi trường
```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics opencv-python numpy pandas matplotlib seaborn scikit-learn streamlit pillow pyyaml tqdm
```

### 2. Chuẩn bị dữ liệu
- Tải dataset từ: https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs/data
- Giải nén vào thư mục `data/raw-data/`
- Chạy preprocessing để tạo cấu trúc `data/processed-data/` (train/val/test).

### 3. Huấn luyện mô hình (trên CPU)
```bash
# Baseline (imgsz=640)
python src/training/train_baseline.py

# Đánh giá baseline trên tập test sau khi huấn luyện hoàn tất
python src/training/eval_baseline.py --weights "runs/detect/baseline_yolov8n/weights/best.pt"

# Imgsz=1024
yolo detect train model=yolov8n.pt data=configs/dataset.yaml imgsz=1024 epochs=50 batch=8 device=cpu

# P2 Head (Mô hình cải tiến)
yolo detect train model=yolov8n.pt data=configs/dataset.yaml imgsz=1024 epochs=50 batch=8 device=cpu
```

### 4. Chạy ứng dụng Streamlit
```bash
streamlit run app/main.py
```

## Kết quả dự kiến
- **Mô hình Baseline:** mAP@50 trên tập test phù hợp với mức tham chiếu.
- **Mô hình P2 Head:** Meningkat mAP trên nhóm vật thể nhỏ (~+4-5% tương so với Baseline).
- **Mô hình Full (P2 + Augmentation + Wise-IoU):** Tối ưu cân bằng giữa độ chính xác và chi phí tính toán.
- **Ứng dụng Streamlit:** Hỗ trợ nhận diện trên ảnh, video và webcam kèm thông tin bounding box.

## Cấu trúc thư mục quan trọng
- `src/` - Mã nguồn xử lý dữ liệu và huấn luyện.
- `app/` - Ứng dụng Streamlit (`main.py`).
- `configs/` - Cấu hình dataset (`dataset.yaml`).
- `data/raw-data/` - Dữ liệu thô (tải từ Kaggle).
- `data/processed-data/` - Dữ liệu đã chuẩn hóa (train/val/test).
- `runs/` - Trọng số, log và biểu đồ do Ultralytics tạo khi train/eval.
- `results/` - Log và bảng tổng hợp của dự án.
- `notebooks/` - Jupyter Notebook EDA & Preparation.

---
*Dự án hoàn thành khi: Dataset chuẩn hóa, các thí nghiệm ablation thực hiện, ứng dụng Streamlit hoạt động, báo cáo nộp.*
