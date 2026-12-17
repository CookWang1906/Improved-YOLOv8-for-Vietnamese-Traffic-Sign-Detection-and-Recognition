# Phương pháp thực thi: Pipeline dữ liệu, Huấn luyện và Đánh giá

## 1. Chuẩn bị dữ liệu

### 1.1 Nguồn dữ liệu
- Dataset: Kaggle `maitam/vietnamese-traffic-signs` (3.216 ảnh gốc, 52 lớp, 8.334 bbox).
- Format: YOLO (ảnh + file .txt nhãn normalized xywh, class ID 0..51).

### 1.2 Pipeline tiền xử lý (`src/data_preparation.py`, notebooks `01_eda_*.ipynb`, `02_data_preparation.ipynb`)

| Bước | Mô tả |
|---|---|
| Kiểm tra EDA | Thống kê số ảnh/label, phân phối lớp, kích thước bbox, tỷ lệ vật thể nhỏ. |
| Loại lỗi nhãn | Bỏ ảnh không có label, bbox ngoài [0,1], class ID ngoài [0,51]. |
| Phát hiện trùng/gần trùng | pHash (Hamming ≤ 4) gom nhóm; chia split theo nhóm để tránh leakage. |
| Đo độ mờ | Laplacian variance; ghi log cho tham khảo. |
| Chia split | Train 70% (2.228 ảnh), Val 15% (477 ảnh), Test 15% (477 ảnh). Không có ảnh nền trong test. |
| Hash split | SHA-256 của split: `9e1d...d32` (cố định mọi run). |

### 1.3 Cấu trúc sau xử lý
```
data/processed-data/
├── train/images/  train/labels/   # 2.228 ảnh
├── val/images/    val/labels/     # 477 ảnh
└── test/images/   test/labels/    # 477 ảnh, 1.289 đối tượng
```

### 1.4 Cấu hình dataset (`configs/dataset.yaml`)
```yaml
path: ../data/processed-data
train: train/images
val: val/images
test: test/images
names:
  0: W.224
  1: W.205c
  ...
  51: W.246c
```

## 2. Tạo tập đánh giá chuyên biệt (`src/evaluation/make_test_partitions.py`)

Chạy sau khi có `data/processed-data/test/`:
```powershell
python src/evaluation/make_test_partitions.py
```

Tạo 3 tập con trong `data/eval-partitions/` với YAML tương ứng trong `configs/`:

| Tập | Tiêu chí | Số ảnh | Số đối tượng | YAML |
|---|---|---|---|---|
| **small32** (RQ1) | Mọi bbox < 32×32 px (pixel thật) | 154 | 341 | `dataset_small32_test.yaml` |
| **small** (tham khảo) | Mọi bbox diện tích < 1,5% ảnh | 447 | 1.201 | `dataset_small_test.yaml` |
| **OOD** (RQ2) | Motion blur ngang kernel 15 px, giữ nhãn | 477 | 1.289 | `dataset_ood_test.yaml` |

> Lưu ý: Tập `small` gần như trùng test (447/477 ảnh), **không** dùng cho RQ1. Chỉ `small32` là tập vật thể nhỏ thật.

## 3. Kiến trúc mô hình

### 3.1 Baseline YOLOv8n
- Ultralytics `yolov8n.pt` (COCO pretrained).
- 3 đầu phát hiện: P3 (stride 8), P4 (stride 16), P5 (stride 32).
- 3.145.100 tham số, 8,7 GFLOPs.

### 3.2 YOLOv8n-P2 (`configs/yolov8n-p2.yaml`)
- Thêm đầu P2 (stride 4) sau stage 2 của backbone.
- Head: P2→P3→P4→P5 (4 đầu phát hiện).
- 3.079.104 tham số (-2%), 13,9 GFLOPs (+60%).
- Khởi tạo: `model.load(baseline_checkpoint)` → nạp 219/437 layer (≈50% từ COCO).

### 3.3 Ablation components
| Thành phần | File | Mô tả |
|---|---|---|
| Gaussian Blur | `src/training/augmentations.py` | `BlurAugmentationTrainerMixin`: random Gaussian blur (kernel 5, σ 0.5–1.5) khi train. |
| Wise-IoU v3 | `src/training/wise_iou.py` | `WiseIoUV3DetectionTrainer`: dynamic IoU loss, giảm gradient cho bbox nhiễu. |

## 4. Thiết lập huấn luyện

| Tham số | Giá trị |
|---|---|
| Epochs | 50 |
| Optimizer | AdamW, lr0=0.01, momentum=0.937 |
| Seed | 0 (Exp 1,2); 0,1,2 (Exp 3,4,5) |
| Checkpoint chọn | `best.pt` theo fitness = 0.1·mAP50 + 0.9·mAP50-95 trên **validation** |
| Device | Kaggle T4: baseline 1 GPU, P2 batch 8 (1 GPU) / batch 16 (2 GPU) |
| Img size | Baseline: 640, 1024; P2: 1024 |
| Workers | 0 (Windows), 8 (Linux) |
| Deterministic | True |

### 4.1 Lệnh huấn luyện
```powershell
# Baseline 640
python src/training/train_baseline.py --seed 0

# Baseline 1024 (cần sửa imgsz trong code hoặc dùng train_p2.py với config baseline)
python src/training/train_baseline.py --seed 0  # mặc định imgsz=640

# P2-only (Exp 3)
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 0
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 1
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 2

# P2 + Blur (Exp 4)
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 0 --blur
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 1 --blur
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 2 --blur

# P2 + Wise-IoU v3 (Exp 5)
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 0 --wise-iou
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 1 --wise-iou
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 2 --wise-iou
```

### 4.2 Manifest
Mỗi run ghi `run_manifest.json` chứa: commit hash, dataset hash, split hash, seed, hyperparameters, device, checkpoint path.

## 5. Đánh giá

### 5.1 Đánh giá baseline (`src/training/eval_baseline.py`)
```powershell
python src/training/eval_baseline.py --weights "runs/detect/baseline_yolov8n_seed0/weights/best.pt"
python src/training/eval_baseline.py --weights "runs/detect/baseline_yolov8n_1024_seed0/weights/best.pt" --imgsz 1024
python src/training/eval_baseline.py --weights "runs/detect/yolov8n_p2_1024_seed0/weights/best.pt" --imgsz 1024
```

### 5.2 Đánh giá toàn bộ (`src/evaluation/eval_models.py`, `eval_images.py`)
```powershell
python src/evaluation/eval_models.py
python src/evaluation/eval_images.py
```
- Chạy `model.val(split="test")` trên 4 tập: test, small, small32, OOD.
- Lưu `runs/eval/summary_all_runs_all_sets.csv` và log chi tiết `results/logs/eval/`.

### 5.3 Metric chính
- **Primary**: mAP@50:95 (mAP50-95) trên validation để chọn checkpoint, trên test để báo cáo cuối.
- **Secondary**: Precision, Recall, mAP@50, per-class Recall.
- **Efficiency**: Params, GFLOPs, ms/ảnh (inference trong `val`, batch 8, T4).

## 6. Ứng dụng Streamlit (`app/main.py`)

```powershell
streamlit run app/main.py
```

Tính năng:
- Image Detection: upload nhiều ảnh, chọn checkpoint, confidence threshold, device.
- Video Detection: xử lý frame, sampling, hiển thị FPS.
- Webcam/Camera: real-time từ trình duyệt (cần HTTPS cho camera).
- Sidebar: load `.pt` checkpoint, chọn 52 tên lớp từ `app/components/class_names.py`.

## 7. Kiểm thử tự động

```powershell
python -m unittest discover -s tests\app -v
python -m unittest discover -s tests\data -v
python -m unittest discover -s tests\model -v
python -m unittest discover -s tests\training -v
python -m compileall -q src app tests
```
49 tests pass (app, data, model, training) + compile check.

## 8. Quy trình tái lập đầy đủ

1. Clone repo, tạo venv, `pip install -r requirements.txt`.
2. Tải dataset Kaggle → `data/raw-data/`.
3. `python src/data_preparation.py` → tạo `data/processed-data/` + `configs/dataset.yaml`.
4. `python src/evaluation/make_test_partitions.py` → tạo `data/eval-partitions/` + 3 YAML.
5. Huấn luyện Exp 1–5 theo lệnh trên (cần GPU).
6. `python src/evaluation/eval_models.py` + `eval_images.py` → bảng kết quả.
7. `streamlit run app/main.py` → demo.