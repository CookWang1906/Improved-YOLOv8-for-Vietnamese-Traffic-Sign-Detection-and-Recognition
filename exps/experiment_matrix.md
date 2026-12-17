# Ma trận thí nghiệm — Improved-YOLOv8 (Việt Nam traffic signs)

Nguồn: `ket_qua_thuc_nghiem.md`. Tài liệu này khóa thiết kế thí nghiệm và ghi nhận kết quả cuối cùng. Không được thay đổi split/sau khi chạy để "làm đẹp" kết quả.

## 1. Ma trận chi tiết (đã hoàn thành)

| Exp ID | Kiến trúc | Imgsz | Blur | Wise-IoU v3 | Seed | Batch | Device | Epochs | Optimizer | Checkpoint | Split | Metric chính | RQ liên quan |
|---|---|---:|---|---|---:|---:|---|---:|---|---|---|---|---|
| Exp 1 | YOLOv8n baseline | 640 | Không | Không | 0 | 16* | 0 | 50 | AdamW | `runs/detect/baseline_yolov8n_seed0/weights/best.pt` | train/val/test | mAP@50-95 (validation) | RQ3 (baseline tham chiếu) |
| Exp 2 | YOLOv8n baseline | 1024 | Không | Không | 0 | 16* | 0 | 50 | AdamW | `runs/detect/baseline_yolov8n_1024_seed0/weights/best.pt` | train/val/test | mAP@50-95 (validation) | RQ1/RQ3 (tác động độ phân giải) |
| Exp 3 | YOLOv8n-P2 | 1024 | Không | Không | 0,1,2 | 8 | 0 | 50 | AdamW | `runs/detect/yolov8n_p2_1024_seed{0,1,2}/weights/best.pt` | train/val/test | mAP@50-95 (validation) | RQ1 (P2 Head, vật thể nhỏ) |
| Exp 4 | YOLOv8n-P2 | 1024 | Có | Không | 0,1,2 | 8 | 0 | 50 | AdamW | `runs/detect/yolov8n_p2_blur_1024_seed{0,1,2}/weights/best.pt` | train/val/test | mAP@50-95 (validation) | RQ2 (Blur OOD, sạch vs OOD) |
| Exp 5 | YOLOv8n-P2 | 1024 | Không | Có | 0,1,2 | 8 | 0 | 50 | AdamW | `runs/detect/yolov8n_p2_wiou_v3_1024_seed{0,1,2}/weights/best.pt` | train/val/test | mAP@50-95 (validation) | RQ2/RQ3 (Wise-IoU v3) |

\* Batch baseline mặc định được điều khiển tự động bởi script khi CUDA có sẵn (`batch=-1`), nếu CPU thì `batch=8`. Ghi lại batch thực tế sau mỗi run trong manifest.

## 2. Cấu hình bắt buộc (đối chứng)

| Exp | Kiến trúc | Imgsz | Blur | Wise-IoU | Đối chứng |
|---|---|---:|---|---|---|
| Exp 1 | YOLOv8n baseline | 640 | Không | Không | Mốc chuẩn proposal |
| Exp 2 | YOLOv8n baseline | 1024 | Không | Không | Đánh giá tác động độ phân giải |
| Exp 3 | YOLOv8n-P2 | 1024 | Không | Không | Đánh giá P2 Head |
| Exp 4 | YOLOv8n-P2 | 1024 | Có | Không | Ablation Blur |
| Exp 5 | YOLOv8n-P2 | 1024 | Không | Có | Ablation Wise-IoU |

## 3. Quy tắc khóa

- Exp 1–5 giữ nguyên dataset (`configs/dataset.yaml`), seed, epoch, optimizer và batch khi tài nguyên cho phép.
- Với batch hoặc GPU khác nhau, ghi khác biệt và **không ghép vào một kết luận so sánh ngắn gọn**.
- Tối thiểu chạy một seed chính (`seed=0`); khuyến khích ba seed `0, 1, 2`. Không ghi mean ± std nếu chỉ có một run.
- Chọn checkpoint bằng validation `results.csv`, không dùng test để tinh chỉnh epoch/seed/threshold/batch/augmentation.
- Test chỉ chạy một lần cuối sau khi checkpoint được khóa bằng validation.

## 4. Kết quả thực nghiệm cuối cùng

### 4.1 Bảng tổng hợp (mAP50-95 trên test, small32, OOD; trung bình ± độ lệch chuẩn theo seed)

| Mô hình | Số seed | Test | small32 | OOD | Recall small32 | ms/ảnh (suy luận) | Tham số | GFLOPs |
|---|---|---|---|---|---|---|---|---|
| Baseline 640 | 1 | 0,736 | 0,644 | 0,480 | 0,839 | ≈3 | 3.145.100 | 8,7 |
| Baseline 1024 | 1 | **0,762** | **0,681** | 0,364 | **0,869** | ≈7,5 | 3.145.100 | 8,7 |
| P2 1024 (Exp 3) | 3 | 0,744 ± 0,004 | 0,664 ± 0,006 | 0,263 ± 0,029 | 0,820 | ≈15,4 | 3.079.104 | 13,9 |
| P2 + blur (Exp 4) | 3 | 0,751 ± 0,004 | 0,675 ± 0,008 | 0,279 ± 0,023 | 0,878 | ≈15,4 | 3.079.104 | 13,9 |
| P2 + Wise-IoU (Exp 5) | 3 | 0,749 ± 0,001 | 0,675 ± 0,010 | 0,305 ± 0,016 | 0,858 | ≈15,2 | 3.079.104 | 13,9 |

### 4.2 Kết quả chi tiết theo từng seed

| Exp | Seed | Test mAP50-95 | Test mAP50 | Test P | Test R | small32 mAP50-95 | small32 R | OOD mAP50-95 | OOD mAP50 |
|---|---|---|---|---|---|---|---|---|---|
| 1 Baseline 640 | 0 | 0,7358 | 0,9522 | 0,9265 | 0,8994 | 0,6439 | 0,8394 | 0,4796 | 0,6478 |
| 2 Baseline 1024 | 0 | 0,7621 | 0,9586 | 0,9149 | 0,9199 | 0,6814 | 0,8688 | 0,3641 | 0,5034 |
| 3 P2 | 0 | 0,7428 | 0,9420 | 0,9146 | 0,8738 | 0,6641 | 0,8339 | 0,2556 | 0,3400 |
| 3 P2 | 1 | 0,7411 | 0,9539 | 0,9108 | 0,8560 | 0,6588 | 0,8467 | 0,2941 | 0,3986 |
| 3 P2 | 2 | 0,7484 | 0,9427 | 0,8920 | 0,8487 | 0,6699 | 0,7795 | 0,2377 | 0,3194 |
| 4 P2+blur | 0 | 0,7497 | 0,9637 | 0,8656 | 0,9302 | 0,6677 | 0,9145 | 0,2624 | 0,3538 |
| 4 P2+blur | 1 | 0,7477 | 0,9404 | 0,9255 | 0,8646 | 0,6751 | 0,8115 | 0,3054 | 0,4141 |
| 4 P2+blur | 2 | 0,7558 | 0,9508 | 0,8553 | 0,9218 | 0,6833 | 0,9064 | 0,2702 | 0,3601 |
| 5 P2+WIoU | 0 | 0,7479 | 0,9412 | 0,8884 | 0,8848 | 0,6849 | 0,8444 | 0,3218 | 0,4308 |
| 5 P2+WIoU | 1 | 0,7499 | 0,9428 | 0,9078 | 0,8520 | 0,6644 | 0,8973 | 0,3048 | 0,4023 |
| 5 P2+WIoU | 2 | 0,7498 | 0,9512 | 0,9256 | 0,8755 | 0,6753 | 0,8313 | 0,2896 | 0,4029 |

### 4.3 Validation (chọn checkpoint)

| Mô hình | Best epoch | Val mAP50-95 |
|---|---|---|
| Baseline 640 | 50 | 0,726 |
| Baseline 1024 | 50 | 0,754 |
| P2 (3 seed) | 46, 48, 50 | 0,742 / 0,731 / 0,727 (trung bình 0,733 ± 0,008) |
| P2 + blur (3 seed) | 50, 50, 48 | trung bình 0,743 ± 0,005 |
| P2 + Wise-IoU (3 seed) | 50, 49, 48 | trung bình 0,741 ± 0,012 |

### 4.4 Thông số độ phức tạp
- Baseline (cả 640 và 1024): 3.145.100 tham số, 8,7 GFLOPs.
- P2: 3.079.104 tham số, 13,9 GFLOPs.
- P2 có ít tham số hơn khoảng 2% nhưng nhiều FLOPs hơn khoảng 60%.

## 5. Trạng thái thực hiện

| Exp | Trạng thái | Checkpoint | Log test | Lưu ý |
|---|---|---|---|---|
| Exp 1 | Đã hoàn thành | `runs/detect/baseline_yolov8n_seed0/weights/best.pt` | `results/logs/eval/baseline_yolov8n_640_adamw_test_log.txt` | Test: P=0.9265, R=0.8994, mAP50=0.9522, mAP50-95=0.7358 |
| Exp 2 | Đã hoàn thành | `runs/detect/baseline_yolov8n_1024_seed0/weights/best.pt` | `results/logs/eval/baseline_yolov8n_1024_adamw_test_log.txt` | Test: P=0.9149, R=0.9199, mAP50=0.9586, mAP50-95=0.7621 |
| Exp 3 | Đã hoàn thành (3 seed) | `runs/detect/yolov8n_p2_1024_seed{0,1,2}/weights/best.pt` | `results/logs/eval/yolov8n_p2_1024_seed*_test_log.txt` | 3 seed: 0, 1, 2 |
| Exp 4 | Đã hoàn thành (3 seed) | `runs/detect/yolov8n_p2_blur_1024_seed{0,1,2}/weights/best.pt` | `results/logs/eval/yolov8n_p2_blur_1024_seed*_test_log.txt` | 3 seed: 0, 1, 2 |
| Exp 5 | Đã hoàn thành (3 seed) | `runs/detect/yolov8n_p2_wiou_v3_1024_seed{0,1,2}/weights/best.pt` | `results/logs/eval/yolov8n_p2_wiou_v3_1024_seed*_test_log.txt` | 3 seed: 0, 1, 2 (bổ sung, không có trong proposal) |

## 6. Lệnh huấn luyện (chạy bởi người dùng trên GPU, không chạy bởi agent)

```powershell
# Exp 1: Baseline 640
python src/training/train_baseline.py --seed 0

# Exp 2: Baseline 1024
python src/training/train_baseline.py --seed 0  # script mặc định imgsz=640, cần sửa code hoặc dùng train_p2.py với baseline config

# Exp 3: P2-only
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 0
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 1
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 2

# Exp 4: P2 + Blur
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 0 --blur
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 1 --blur
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 2 --blur

# Exp 5: P2 + Wise-IoU v3
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 0 --wise-iou
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 1 --wise-iou
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 2 --wise-iou
```

## 7. Đánh giá toàn bộ (test, small32, OOD)

```powershell
python src/evaluation/eval_models.py
python src/evaluation/eval_images.py
```

Kết quả lưu tại: `runs/eval/`, `results/logs/eval/`, `runs/eval/summary_all_runs_all_sets.csv`.

## 8. Tham chiếu

- Cấu hình dataset: `configs/dataset.yaml` (52 lớp, ID 0..51).
- Cấu hình P2: `configs/yolov8n-p2.yaml` (nc=52, nano scale).
- Huấn luyện baseline: `src/training/train_baseline.py`.
- Huấn luyện P2/ablation: `src/training/train_p2.py` (mixins: `BlurAugmentationTrainerMixin`, `WiseIoUV3DetectionTrainer`).
- Đánh giá baseline: `src/training/eval_baseline.py --weights "<checkpoint>" --imgsz 1024`.
- Tạo tập đánh giá: `src/evaluation/make_test_partitions.py`.
- Kết quả lưu tại: `runs/detect/`, `results/logs/`, `runs/eval/`.
- Báo cáo chi tiết: `ket_qua_thuc_nghiem.md`.