# Ma trận thí nghiệm — Improved-YOLOv8 (Viêt Nam traffic signs)

Nguồn: `tasks.md` Ngày 1, mục B. Ma trận này khóa thiết kế thí nghiệm trước khi huấn luyện; không được thay đổi split/sau khi chạy để "làm đẹp" kết quả.

## 1. Ma trận chi tiết

| Exp ID | Kiến trúc | Imgsz | Blur | Wise-IoU v3 | Seed | Batch | Device | Epochs | Optimizer | Checkpoint (dự kiến) | Split train/val/test | Metric chính | RQ liên quan |
|---|---|---:|---|---|---:|---:|---|---:|---|---|---|---|---|
| Exp 1 | YOLOv8n baseline | 640 | Không | Không | 0 | 16* | 0 | 50 | AdamW | `runs/detect/baseline_yolov8n/weights/best.pt` | train/val/test | mAP@50-95 (validation) | RQ3 (baseline tham chiếu) |
| Exp 2 | YOLOv8n baseline | 1024 | Không | Không | 0 | 16* | 0 | 50 | AdamW | `runs/detect/baseline_yolov8n_1024/weights/best.pt` | train/val/test | mAP@50-95 (validation) | RQ1/RQ3 (tác động độ phân giải) |
| Exp 3 | YOLOv8n-P2 | 1024 | Không | Không | 0 | 8 | 0 | 50 | AdamW | `runs/detect/yolov8n_p2_1024_batch8_1/weights/best.pt` | train/val/test | mAP@50-95 (validation) | RQ1 (P2 Head, vật thể nhỏ) |
| Exp 4 | YOLOv8n-P2 | 1024 | Có | Không | 0 | 8 | 0 | 50 | AdamW | `runs/detect/yolov8n_p2_1024_batch8_blur_*/weights/best.pt` | train/val/test | mAP@50-95 (validation) | RQ2 (Blur OOD, sạch vs OOD) |
| Exp 5 | YOLOv8n-P2 | 1024 | Không | Có | 0 | 8 | 0 | 50 | AdamW | `runs/detect/yolov8n_p2_1024_batch8_wiou_v3_*/weights/best.pt` | train/val/test | mAP@50-95 (validation) | RQ2/RQ3 (Wise-IoU v3) |
| Exp 6 | YOLOv8n-P2 | 1024 | Có | Có | 0 | 8 | 0 | 50 | AdamW | `runs/detect/yolov8n_p2_1024_batch8_blur_wiou_v3_*/weights/best.pt` | train/val/test | mAP@50-95 (validation) | RQ1/RQ2/RQ3 (mô hình đề xuất đầy đủ) |

\* Batch baseline mặc định được điều khiển tự động bởi script khi CUDA có sẵn (`batch=-1`), nếu CPU thì `batch=8`. Ghi lại batch thực tế sau mỗi run trong manifest.

## 2. Cấu hình bắt buộc (đối chứng)

| Exp | Kiến trúc | Imgsz | Blur | Wise-IoU | Đối chứng |
|---|---|---:|---|---|---|
| Exp 1 | YOLOv8n baseline | 640 | Không | Không | Mốc chuẩn proposal |
| Exp 2 | YOLOv8n baseline | 1024 | Không | Không | Đánh giá tác động độ phân giải |
| Exp 3 | YOLOv8n-P2 | 1024 | Không | Không | Đánh giá P2 Head |
| Exp 4 | YOLOv8n-P2 | 1024 | Có | Không | Ablation Blur |
| Exp 5 | YOLOv8n-P2 | 1024 | Không | Có | Ablation Wise-IoU |
| Exp 6 | YOLOv8n-P2 | 1024 | Có | Có | Full proposed model |

## 3. Quy tắc khóa

- Exp 1–6 giữ nguyên dataset (`configs/dataset.yaml`), seed, epoch, optimizer và batch khi tài nguyên cho phép.
- Với batch hoặc GPU khác nhau (ví dụ Exp 3 đã chạy batch 8 trên GPU 0 và batch 16 trên GPU 0,1), ghi khác biệt và **không ghép vào một kết luận so sánh ngắn gọn**.
- Tối thiểu chạy một seed chính (`seed=0`); khuyến khích ba seed `0, 1, 2`. Không ghi mean ± std nếu chỉ có một run.
- Chọn checkpoint bằng validation `results.csv`, không dùng test để tinh chỉnh epoch/seed/threshold/batch/augmentation.
- Test chỉ chạy một lần cuối sau khi checkpoint được khóa bằng validation.

## 4. Trạng thái thực hiện hiện tại

| Exp | Trạng thái | Checkpoint | Log test | Lưu ý |
|---|---|---|---|---|
| Exp 1 | Đã hoàn thành | `runs/detect/baseline_yolov8n/weights/best.pt` | `results/logs/eval_yolov8n_baseline_log.txt` | Test: P=0.8794, R=0.9025, mAP50=0.9495, mAP50-95=0.7354 |
| Exp 2 | Đã hoàn thành | `runs/detect/baseline_yolov8n_1024/weights/best.pt` | `results/logs/eval_yolov8n_1024_log.txt` | Test: P=0.9471, R=0.9093, mAP50=0.9654, mAP50-95=0.7586 |
| Exp 3 | Đã hoàn thành (2 run) | batch 8: `runs/detect/yolov8n_p2_1024_batch8_1/weights/best.pt`<br>batch 16: `runs/detect/yolov8n_p2_1024_batch16_2/weights/best.pt` | `results/logs/eval_yolov8n_p2_batch8_1_log.txt`<br>`results/logs/eval_yolov8n_p2_batch16_2_log.txt` | Hai run khác batch và số GPU; không kết luận batch 16 tốt hơn batch 8 một cách chắc chắn. |
| Exp 4 | Chưa chạy | — | — | Cần người dùng chạy trên Kaggle GPU T4 x2. |
| Exp 5 | Chưa chạy | — | — | Cần người dùng chạy trên Kaggle GPU T4 x2. |
| Exp 6 | Chưa chạy | — | — | Cần người dùng chạy trên Kaggle GPU T4 x2. |

## 5. Lệnh huấn luyện (chạy bởi người dùng trên GPU, không chạy bởi agent)

```powershell
# Exp 4: P2 + Blur
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 0 --blur

# Exp 5: P2 + Wise-IoU v3
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 0 --wise-iou

# Exp 6: P2 + Blur + Wise-IoU v3
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 0 --blur --wise-iou
```

Tùy chọn thêm seed 1 và 2 bằng `--seed 1` / `--seed 2` nếu GPU cho phép, sau đó tính mean ± std.

## 6. Tham chiếu

- Cấu hình dataset: `configs/dataset.yaml` (52 lớp, ID 0..51).
- Cấu hình P2: `configs/yolov8n-p2.yaml` (nc=52, nano scale).
- Huấn luyện baseline: `src/training/train_baseline.py`.
- Huấn luyện P2/ablation: `src/training/train_p2.py` (mixins: `BlurAugmentationTrainerMixin`, `WiseIoUV3DetectionTrainer`).
- Đánh giá: `src/training/eval_baseline.py --weights "<checkpoint>" --imgsz 1024`.
- Kết quả lưu tại: `runs/detect/`, `results/logs/`, `results/tables/`, `results/figures/`.
