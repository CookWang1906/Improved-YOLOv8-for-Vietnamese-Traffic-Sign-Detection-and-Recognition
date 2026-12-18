# Nghiên cứu và cải tiến YOLOv8 trong phát hiện và nhận diện biển báo giao thông Việt Nam

Đồ án nghiên cứu YOLOv8n cho 52 lớp biển báo giao thông Việt Nam. Repository có pipeline chuẩn bị dữ liệu, các run baseline và YOLOv8n-P2 (có ablation Blur và Wise-IoU v3), mã đánh giá trên test/small32/OOD, một ứng dụng Streamlit và kết quả thực nghiệm hoàn chỉnh.

<div align="center">
  <img src="assets/hero.png" alt="YOLOv8 Vietnamese Traffic Sign Detection" width="100%">
</div>

## Demo

<div align="center">
  <img src="assets/demo.gif" alt="Demo ứng dụng phát hiện biển báo" width="100%">
</div>

---

## Mục lục

- [Trạng thái triển khai](#trạng-thái-triển-khai)
- [Kết quả thực nghiệm chính](#kết-quả-thực-nghiệm-chính)
- [Trả lời các câu hỏi nghiên cứu](#trả-lời-các-câu-hỏi-nghiên-cứu)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Cài đặt](#cài-đặt)
- [Chuẩn bị dữ liệu](#chuẩn-bị-dữ-liệu)
- [Huấn luyện và đánh giá](#huấn-luyện-và-đánh-giá)
- [Đánh giá toàn bộ trên test, small32, OOD](#đánh-giá-toàn-bộ-trên-test-small32-ood)
- [Streamlit demo](#streamlit-demo)
- [Kiểm tra](#kiểm-tra)
- [Hạn chế](#hạn-chế)

---

## Trạng thái triển khai

| Hạng mục | Trạng thái hiện tại |
|---|---|
| Dữ liệu | EDA và pipeline train/val/test; 3.182 ảnh sau tiền xử lý (train 2.228, val 477, test 477), 52 lớp, split theo nhóm gần trùng (pHash Hamming ≤ 4) |
| Baseline YOLOv8n | Đã huấn luyện 640 và 1024 (seed 0); có checkpoint và đánh giá test |
| YOLOv8n-P2 | Đã huấn luyện 1024, 3 seed (0,1,2); có checkpoint và log test |
| P2 + Gaussian Blur | Đã huấn luyện 1024, 3 seed; có checkpoint và log test |
| P2 + Wise-IoU v3 | Đã huấn luyện 1024, 3 seed; có checkpoint và log test |
| Streamlit | Xử lý ảnh và video; demo được với checkpoint P2 |
| Kiểm thử | 49 kiểm thử trong bốn thư mục test pass; `compileall` pass |

---

## Kết quả thực nghiệm chính

### Bảng tổng hợp (mAP50-95 trên test, small32, OOD; trung bình ± độ lệch chuẩn theo seed)

| Mô hình | Số seed | Test | small32 | OOD | Recall small32 | ms/ảnh (suy luận) | Tham số | GFLOPs |
|---|---|---|---|---|---|---|---|---|
| Baseline 640 | 1 | 0,736 | 0,644 | 0,480 | 0,839 | ≈3 | 3.145.100 | 8,7 |
| Baseline 1024 | 1 | **0,762** | **0,681** | 0,364 | **0,869** | ≈7,5 | 3.145.100 | 8,7 |
| P2 1024 (Exp 3) | 3 | 0,744 ± 0,004 | 0,664 ± 0,006 | 0,263 ± 0,029 | 0,820 | ≈15,4 | 3.079.104 | 13,9 |
| P2 + blur (Exp 4) | 3 | 0,751 ± 0,004 | 0,675 ± 0,008 | 0,279 ± 0,023 | 0,878 | ≈15,4 | 3.079.104 | 13,9 |
| P2 + Wise-IoU (Exp 5) | 3 | 0,749 ± 0,001 | 0,675 ± 0,010 | 0,305 ± 0,016 | 0,858 | ≈15,2 | 3.079.104 | 13,9 |

### Kết quả chi tiết theo từng seed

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

### Validation (chọn checkpoint)

| Mô hình | Best epoch | Val mAP50-95 |
|---|---|---|
| Baseline 640 | 50 | 0,726 |
| Baseline 1024 | 50 | 0,754 |
| P2 (3 seed) | 46, 48, 50 | 0,742 / 0,731 / 0,727 (trung bình 0,733 ± 0,008) |
| P2 + blur (3 seed) | 50, 50, 48 | trung bình 0,743 ± 0,005 |
| P2 + Wise-IoU (3 seed) | 50, 49, 48 | trung bình 0,741 ± 0,012 |

### Thông số độ phức tạp

- Baseline (cả 640 và 1024): 3.145.100 tham số, 8,7 GFLOPs.
- P2: 3.079.104 tham số, 13,9 GFLOPs.
- P2 có ít tham số hơn khoảng 2% nhưng nhiều FLOPs hơn khoảng 60%.

---

## Trả lời các câu hỏi nghiên cứu

### RQ1: Thêm tầng P2 có cải thiện phát hiện vật thể nhỏ không?

**Kết luận:** Không có bằng chứng P2 cải thiện vật thể nhỏ ở cùng độ phân giải 1024.

- Baseline 1024: mAP50-95 = 0,681; recall = 0,869.
- P2 (3 seed): mAP50-95 = 0,664 ± 0,006; recall = 0,820.
- P2 thấp hơn khoảng 0,017 mAP50-95 và 0,05 recall. Chênh lệch lớn hơn độ lệch chuẩn của P2 (0,006) khoảng 2–3 lần, nhưng baseline chỉ có một seed nên chưa khẳng định chắc chắn.

### RQ2: Blur augmentation có giúp mô hình chịu được ảnh mờ OOD không?

**Kết luận:** Có xu hướng nhỏ theo hướng có lợi, nhưng chưa đủ bằng chứng thống kê với 3 seed.

- P2: test 0,744 → OOD 0,263 (giảm 65%).
- P2 + blur: test 0,751 → OOD 0,279 (giảm 63%).
- Chênh lệch trên OOD: blur cao hơn 0,017, độ lệch chuẩn khoảng 0,02–0,03.

### RQ3: Đánh đổi giữa độ chính xác và chi phí tính toán

**Kết luận:** Trong các cấu hình đã đo, baseline YOLOv8n ở 1024 chiếm ưu thế so với P2 và các biến thể P2 ở cả độ chính xác và tốc độ. P2 không đem lại lợi ích đủ để bù chi phí tăng gấp đôi latency. Baseline 640 là điểm nhanh nhất.

---

## Cấu trúc thư mục

```text
.
├── app/                 # Streamlit app và inference components
├── configs/             # Cấu hình dataset YOLO (dataset.yaml, dataset_small32_test.yaml, dataset_ood_test.yaml, yolov8n-p2.yaml)
├── data/
│   ├── raw-data/        # Dataset gốc
│   ├── processed-data/  # train/val/test đã chuẩn hóa
│   └── eval-partitions/ # small32, small, OOD (tạo bởi make_test_partitions.py)
├── docs/                # Tài liệu nghiên cứu và báo cáo
├── exps/                # Thí nghiệm: ma trận, configs, manifests, summaries
│   ├── experiment_matrix.md
│   ├── README.md
│   ├── configs/         # Cấu hình YAML từng experiment (Exp 1-5)
│   ├── manifests/       # run_manifest.json & args.yaml từng run
│   └── summaries/       # experiment_summary.csv/.md, ablation_summary.csv/.md
├── notebooks/           # EDA, data preparation, experiment analysis
│   ├── 01_eda_check.ipynb
│   ├── 01_eda_statistics.ipynb
│   ├── 02_data_preparation.ipynb
│   └── 03_experiment_analysis.ipynb   # Biểu đồ, bảng, so sánh mô hình
├── results/
│   ├── eda/             # Kết quả kiểm tra và thống kê dữ liệu
│   ├── logs/            # Log huấn luyện/đánh giá
│   └── figures/         # Biểu đồ & bảng kết quả (12+ biểu đồ PNG/PDF + CSV/MD)
├── runs/
│   ├── detect/          # Trọng số và output huấn luyện
│   └── eval/            # Output đánh giá trên test/small32/OOD
├── src/
│   ├── data_preparation.py
│   ├── evaluation/      # Mã đánh giá (make_test_partitions.py, eval_models.py, eval_images.py)
│   └── training/        # Train/eval baseline và YOLOv8n-P2
├── tests/               # Tests cho app, data, model và training
```

---

## Cài đặt

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python versions.py
```

Môi trường `.venv` đã kiểm chứng trên Windows dùng Python 3.12.7, PyTorch 2.14.0+cpu và Ultralytics 8.4.183. `requirements.txt` cài PyTorch CPU; để huấn luyện hoặc benchmark bằng CUDA, cần dùng wheel PyTorch phù hợp với CUDA/driver của môi trường. Các run Kaggle được ghi bằng Python 3.13, PyTorch CUDA và Ultralytics 8.4.244.

Tải dataset từ Kaggle, giải nén vào `data/raw-data/` với cấu trúc `images/`, `labels/`, `classes.txt`. Cấu hình đã xử lý nằm ở `data/processed-data/` và được tham chiếu từ [configs/dataset.yaml](configs/dataset.yaml).

---

## Chuẩn bị dữ liệu

Các notebook mô tả quy trình EDA và tiền xử lý:

- `notebooks/01_eda_check.ipynb`
- `notebooks/01_eda_statistics.ipynb`
- `notebooks/02_data_preparation.ipynb`

Mã tiền xử lý trong `src/data_preparation.py` hỗ trợ kiểm tra EDA, loại lỗi nhãn, phát hiện ảnh trùng/gần trùng, đo độ mờ và tạo dữ liệu train/val/test. Luồng có thể chạy bằng CLI:

```powershell
python src/data_preparation.py
```

Tạo các tập đánh giá chuyên biệt (small32, small, OOD) từ test:

```powershell
python src/evaluation/make_test_partitions.py
```

Cấu hình dataset được viết tại [configs/dataset.yaml](configs/dataset.yaml), trỏ đến `data/processed-data/`.

---

## Huấn luyện và đánh giá

```powershell
# Huấn luyện YOLOv8n baseline 640 (CUDA tự chọn batch; CPU dùng batch 8)
python src/training/train_baseline.py

# Huấn luyện P2 1024, batch 8 trên GPU 0
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0

# Huấn luyện P2 1024, batch 16 trên GPU 0 và 1
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 16 --device 0,1

# P2 + Gaussian blur
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --blur

# P2 + Wise-IoU v3
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --wise-iou

# P2 + Gaussian blur + Wise-IoU v3
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --blur --wise-iou

# Đánh giá trên test (script dùng batch 8)
python src/training/eval_baseline.py --weights "runs/detect/baseline_yolov8n_seed0/weights/best.pt"
python src/training/eval_baseline.py --weights "runs/detect/baseline_yolov8n_1024_seed0/weights/best.pt" --imgsz 1024
python src/training/eval_baseline.py --weights "runs/detect/yolov8n_p2_1024_seed0/weights/best.pt" --imgsz 1024
```

Mặc định script dùng seed 0; truyền `--seed` để chạy thêm seed.

---

## Đánh giá toàn bộ trên test, small32, OOD

```powershell
# Chạy đánh giá tất cả các mô hình trên mọi tập (test, small32, OOD)
python src/evaluation/eval_models.py
python src/evaluation/eval_images.py
```

Kết quả lưu tại: `runs/eval/`, `results/logs/eval/`, `runs/eval/summary_all_runs_all_sets.csv`.

---

## Tạo biểu đồ & bảng kết quả (Notebook 03)

```powershell
# Chạy notebook phân tích thực nghiệm để sinh figures vào results/figures/
jupyter nbconvert --to notebook --execute notebooks/03_experiment_analysis.ipynb --output notebooks/03_experiment_analysis_executed.ipynb
```

---

## Streamlit demo

```powershell
streamlit run app/main.py
```

Ứng dụng hỗ trợ xử lý nhiều ảnh và video. Mô hình mặc định là `runs/detect/baseline_yolov8n_seed0/weights/best.pt`; tải checkpoint P2 `.pt` trong sidebar để demo P2. Xem [app/README.md](app/README.md) để biết thêm về checkpoint và triển khai.

---

## Kiểm tra

```powershell
# Chạy unittest riêng theo từng thư mục test
python -m unittest discover -s tests\app -v
python -m unittest discover -s tests\data -v
python -m unittest discover -s tests\model -v
python -m unittest discover -s tests\training -v
python -m compileall -q src app tests
```

Các lệnh trên đã pass trong môi trường `.venv`: 49 tests và compile check.

---

## Hạn chế

1. Baseline chỉ có một seed, không tính được độ lệch chuẩn.
2. Khởi tạo P2 từ COCO chỉ nạp được ≈50% tham số (baseline ≈98%).
3. 50 epoch, nhiều run chưa hội tụ hoàn toàn.
4. Tập small32 nhỏ (154 ảnh, 341 đối tượng), một số lớp rất ít mẫu.
5. Tập OOD chỉ có một mức mờ (motion blur 15 px).
6. Tập test đã được xem trong quá trình tuyển chọn run khám phá trước đó.
7. Không có baseline phân loại ResNet-18/MobileNetV3 (theo proposal "Baseline 1").
8. Latency đo bằng bước validate (batch 8), không phải latency đầu-cuối từng ảnh trên thiết bị triển khai.
9. Tập `small` (1,5%) không phân biệt được vật thể nhỏ trong dataset này.
