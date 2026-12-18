# Thư mục Experiments (exps/)

Thư mục này chứa toàn bộ cấu hình, manifest và tóm tắt cho 5 thực nghiệm (Exp 1-5) trong đề tài **"Improved YOLOv8 for Vietnamese Traffic Sign Detection and Recognition"**.

## Cấu trúc thư mục

```
exps/
├── experiment_matrix.md          # Ma trận thí nghiệm chi tiết (đã có)
├── README.md                     # File này
├── configs/                      # Cấu hình từng experiment (YAML)
│   ├── exp1_baseline_640.yaml
│   ├── exp2_baseline_1024.yaml
│   ├── exp3_p2_1024.yaml
│   ├── exp4_p2_blur.yaml
│   └── exp5_p2_wiseiou.yaml
├── manifests/                    # Manifest/training args từ từng run
│   ├── baseline_yolov8n_640_adamw_args.yaml
│   ├── baseline_yolov8n_1024_adamw_args.yaml
│   ├── baseline_yolov8n_args.yaml
│   ├── yolov8n_p2_1024_seed0_manifest.json
│   ├── yolov8n_p2_1024_seed1_manifest.json
│   ├── yolov8n_p2_1024_seed2_manifest.json
│   ├── yolov8n_p2_blur_1024_seed0_manifest.json
│   ├── yolov8n_p2_blur_1024_seed1_manifest.json
│   ├── yolov8n_p2_blur_1024_seed2_manifest.json
│   ├── yolov8n_p2_wiou_v3_1024_seed0_manifest.json
│   ├── yolov8n_p2_wiou_v3_1024_seed1_manifest.json
│   └── yolov8n_p2_wiou_v3_1024_seed2_manifest.json
└── summaries/                    # Tóm tắt kết quả (sẽ tạo thêm)
    ├── experiment_summary.csv
    ├── experiment_summary.md
    └── ablation_summary.csv
```

## Tổng quan 5 thực nghiệm

| Exp ID | Tên | Kiến trúc | ImgSz | P2 Head | Blur | Wise-IoU v3 | Seeds | Trạng thái |
|--------|-----|-----------|-------|---------|------|-------------|-------|------------|
| Exp 1 | Baseline 640 | YOLOv8n | 640 | ❌ | ❌ | ❌ | 1 (seed 0) | ✅ Hoàn thành |
| Exp 2 | Baseline 1024 | YOLOv8n | 1024 | ❌ | ❌ | ❌ | 1 (seed 0) | ✅ Hoàn thành |
| Exp 3 | P2 1024 | YOLOv8n-P2 | 1024 | ✅ | ❌ | ❌ | 3 (0,1,2) | ✅ Hoàn thành |
| Exp 4 | P2 + Blur | YOLOv8n-P2 | 1024 | ✅ | ✅ | ❌ | 3 (0,1,2) | ✅ Hoàn thành |
| Exp 5 | P2 + Wise-IoU v3 | YOLOv8n-P2 | 1024 | ✅ | ❌ | ✅ | 3 (0,1,2) | ✅ Hoàn thành |

## Cấu hình chung

- **Dataset**: `configs/dataset.yaml` (52 classes, ID 0..51)
- **Split**: Train 2,228 / Val 477 / Test 477 (near-deduplicated, group-wise)
- **Epochs**: 50
- **Optimizer**: AdamW, lr0=0.01, momentum=0.937
- **Pretrained**: `yolov8n.pt` (COCO)
- **Checkpoint selection**: `best.pt` theo fitness = 0.1×mAP50 + 0.9×mAP50-95 trên **validation**
- **Hardware**: Kaggle, GPU Tesla T4 (2 GPU cho P2 batch 16, 1 GPU cho baseline)
- **Phiên bản**: Python 3.13.16, PyTorch 2.11.0+cu130, Ultralytics 8.4.244

## Kết quả chính (mAP@50-95 trên Test)

| Mô hình | Seeds | Test | Small32 | OOD | Recall Small32 | Latency (ms) | Params (M) | GFLOPs |
|---------|-------|------|---------|-----|----------------|--------------|------------|--------|
| Baseline 640 | 1 | **0.736** | 0.644 | 0.480 | 0.839 | ~3.2 | 3.15 | 8.7 |
| Baseline 1024 | 1 | **0.762** | **0.681** | 0.364 | **0.869** | ~7.4 | 3.15 | 8.7 |
| P2 1024 | 3 | 0.744 ± 0.004 | 0.664 ± 0.006 | 0.263 ± 0.029 | 0.820 | ~15.4 | 3.08 | 13.9 |
| P2 + Blur | 3 | 0.751 ± 0.004 | 0.675 ± 0.008 | 0.279 ± 0.023 | 0.878 | ~15.4 | 3.08 | 13.9 |
| P2 + Wise-IoU | 3 | 0.749 ± 0.001 | 0.675 ± 0.010 | 0.305 ± 0.016 | 0.858 | ~15.2 | 3.08 | 13.9 |

## Research Questions & Kết luận

- **RQ1**: P2 Head có cải thiện vật thể nhỏ không? → **Không**. Baseline 1024 (0.681) > P2 (0.664 ± 0.006) trên small32.
- **RQ2**: Blur augmentation có giúp OOD không? → **Xu hướng nhỏ** (+0.017 OOD mAP50-95) nhưng std lớn (0.02-0.03) → không đủ bằng chứng.
- **RQ3**: Trade-off accuracy vs cost → **Baseline 1024 thắng P2** ở cả độ chính xác (0.762 > 0.744) và tốc độ (7.4 vs 15.4 ms).

## File dữ liệu liên quan

- **Training logs**: `results/logs/train/train_*.txt`
- **Eval logs**: `results/logs/eval/*_test_log.txt`
- **Eval summary**: `results/logs/eval/eval_summary_log.txt`
- **Checkpoints**: `runs/detect/<run_name>/weights/best.pt`
- **Results CSV**: `runs/detect/<run_name>/results.csv`
- **Biểu đồ/Figures**: `results/figures/` (từ notebook `03_experiment_analysis.ipynb`)

## Tái lập thực nghiệm

```bash
# Exp 1: Baseline 640
python src/training/train_baseline.py --seed 0

# Exp 2: Baseline 1024
python src/training/train_baseline.py --seed 0  # script mặc định imgsz=640, cần sửa code

# Exp 3: P2-only (3 seeds)
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 0
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 1
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 2

# Exp 4: P2 + Blur (3 seeds)
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 0 --blur
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 1 --blur
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 2 --blur

# Exp 5: P2 + Wise-IoU v3 (3 seeds)
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 0 --wise-iou
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 1 --wise-iou
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --seed 2 --wise-iou
```

## Tham chiếu

- Báo cáo chi tiết: `docs/04-ket-qua-thi-nghiem.md`
- Ma trận thí nghiệm: `exps/experiment_matrix.md`
- Notebook phân tích: `notebooks/03_experiment_analysis.ipynb`
- Figures: `results/figures/`