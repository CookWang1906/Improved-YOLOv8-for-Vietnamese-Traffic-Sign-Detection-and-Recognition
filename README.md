# Nghiên cứu và cải tiến YOLOv8 trong phát hiện và nhận diện biển báo giao thông Việt Nam

Đồ án nghiên cứu YOLOv8n cho 52 lớp biển báo giao thông Việt Nam. Repository hiện có pipeline chuẩn bị dữ liệu, các run baseline và YOLOv8n-P2, mã ablation, một ứng dụng Streamlit và kết quả đánh giá ban đầu.

- Sinh viên thực hiện: Trần Quốc Hoàng - 3123580015
- Năm thực hiện: 2026-2027
- Môi trường kiểm chứng: Windows, Python 3.12.7
- Thư viện chính: PyTorch CPU/CUDA, Ultralytics, OpenCV, Streamlit

## Trạng thái triển khai

| Hạng mục | Trạng thái hiện tại |
|---|---|
| Dữ liệu | EDA và pipeline train/val/test; thống kê dự án ghi nhận 3.216 ảnh, 52 lớp, 8.334 đối tượng |
| Baseline YOLOv8n | Đã huấn luyện 640 và 1024; đã có checkpoint và đánh giá test |
| YOLOv8n-P2, `imgsz=1024` | Đã huấn luyện batch 8 trên GPU 0 và batch 16 trên GPU 0,1; đã có checkpoint và log test |
| Blur và Wise-IoU v3 | Có mã và kiểm thử thành phần; chưa có các run ablation được đánh giá |
| Streamlit | Có xử lý ảnh, video, chụp ảnh và camera thời gian thực; cần nghiệm thu với checkpoint P2 dự định demo |
| Kiểm thử | 49 kiểm thử trong bốn thư mục test pass; `compileall` pass |
| Việc còn lại chính | Chọn checkpoint bằng validation, benchmark latency trên thiết bị triển khai, hoàn tất ablation/OOD và báo cáo |

### Kết quả test hiện có

Các log dưới đây đánh giá cùng tập test gồm **477 ảnh, 1.289 đối tượng**:

| Mô hình | Cấu hình huấn luyện | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---:|---:|---:|---:|
| YOLOv8n baseline | 640 | 0.8794 | 0.9025 | 0.9495 | 0.7354 |
| YOLOv8n baseline | 1024 | **0.9471** | **0.9093** | **0.9654** | 0.7586 |
| YOLOv8n-P2 | 1024, batch 8, GPU 0 | 0.9323 | 0.8851 | 0.9609 | 0.7633 |
| YOLOv8n-P2 | 1024, batch 16, GPU 0,1 | 0.9188 | 0.9019 | 0.9583 | **0.7700** |

Trong hai run P2, batch 16 có mAP@50-95 cao hơn 0.0067, nhưng đây mới là một run cho mỗi cấu hình và cả batch lẫn số GPU đều khác nhau. Không thể kết luận batch 16 luôn tốt hơn từ kết quả này. Dùng validation để chọn mô hình; xem test hiện tại là kết quả đã khảo sát, không tiếp tục tinh chỉnh theo test.

Trong `results.csv` của hai run P2, mAP@50-95 validation cao nhất lần lượt là 0.73791 (batch 8, epoch 49) và 0.74521 (batch 16, epoch 50). Dùng kết quả validation và hiệu năng theo lớp để chọn ứng viên; xác nhận checkpoint `best.pt` trước khi demo.

- Chi tiết baseline: [so sánh YOLOv8n 640/1024](docs/model-comparison-yolov8n.md)
- Giải thích metric và latency cho ứng dụng: [chọn metric đánh giá](docs/model-metric-selection.md)
- Log P2: [batch 8](results/logs/eval_yolov8n_p2_batch8_1_log.txt), [batch 16](results/logs/eval_yolov8n_p2_batch16_2_log.txt)

## Cấu trúc thư mục

```text
.
├── app/                 # Streamlit app và inference components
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
│   └── training/        # Train/eval baseline và YOLOv8n-P2
└── tests/               # Tests cho app, data, model và training
```

## Cài đặt

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python versions.py
```

Môi trường `.venv` đã kiểm chứng trên Windows dùng Python 3.12.7, PyTorch 2.14.0+cpu và Ultralytics 8.4.183. `requirements.txt` cài PyTorch CPU; để huấn luyện hoặc benchmark bằng CUDA, cần dùng wheel PyTorch phù hợp với CUDA/driver của môi trường. Các run Kaggle được ghi bằng Python 3.13, PyTorch CUDA và Ultralytics 8.4.230, nên hãy lưu phiên bản môi trường khi tái lập kết quả.

Tải dataset từ Kaggle, giải nén vào `data/raw-data/` với cấu trúc `images/`, `labels/`, `classes.txt`. Cấu hình đã xử lý nằm ở `data/processed-data/` và được tham chiếu từ [configs/dataset.yaml](configs/dataset.yaml).

## Chuẩn bị dữ liệu

Các notebook sau mô tả quy trình EDA và tiền xử lý:

- `notebooks/01_eda_check.ipynb`
- `notebooks/01_eda_statistics.ipynb`
- `notebooks/02_data_preparation.ipynb`

Mã tiền xử lý trong `src/data_preparation.py` hỗ trợ kiểm tra EDA, loại lỗi nhãn, phát hiện ảnh trùng/gần trùng, đo độ mờ và tạo dữ liệu train/val/test. Luồng có thể chạy bằng CLI:

```powershell
python src/data_preparation.py
```

Cấu hình dataset được viết tại [configs/dataset.yaml](configs/dataset.yaml), trỏ đến `data/processed-data/`.

## Huấn luyện và đánh giá

```powershell
# Huấn luyện YOLOv8n baseline 640 (CUDA tự chọn batch; CPU dùng batch 8)
python src/training/train_baseline.py

# Huấn luyện P2 1024, batch 8 trên GPU 0
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0

# Huấn luyện P2 1024, batch 16 trên GPU 0 và 1
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 16 --device 0,1

# Đánh giá baseline hoặc P2 trên test (script dùng batch 8)
python src/training/eval_baseline.py --weights "runs/detect/baseline_yolov8n/weights/best.pt"
python src/training/eval_baseline.py --weights "runs/detect/baseline_yolov8n_1024/weights/best.pt" --imgsz 1024
python src/training/eval_baseline.py --weights "runs/detect/yolov8n_p2_1024_batch8_1/weights/best.pt" --imgsz 1024
```

`train_p2.py` khởi tạo P2 từ checkpoint baseline cục bộ; có thể truyền đường dẫn khác bằng `--weights`. Để chạy các ablation đã có mã:

```powershell
# P2 + Gaussian blur
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --blur

# P2 + Wise-IoU v3
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --wise-iou

# P2 + Gaussian blur + Wise-IoU v3
python src/training/train_p2.py --imgsz 1024 --epochs 50 --batch 8 --device 0 --blur --wise-iou
```

Hai run P2-only đã hoàn thành; các biến thể blur/Wise-IoU ở trên là thí nghiệm tiếp theo, chưa có kết quả huấn luyện. Mặc định script dùng seed 0; truyền `--seed` để chạy thêm seed.

## Streamlit demo

```powershell
streamlit run app/main.py
```

Ứng dụng hỗ trợ xử lý nhiều ảnh, video, chụp ảnh và camera thời gian thực. Mô hình mặc định là `runs/detect/baseline_yolov8n/weights/best.pt`; tải checkpoint P2 `.pt` trong sidebar để demo P2. Xem [app/README.md](app/README.md) để biết thêm về checkpoint và triển khai.

## Kiểm tra

```powershell
# Chạy unittest riêng theo từng thư mục test
python -m unittest discover -s tests\app -v
python -m unittest discover -s tests\data -v
python -m unittest discover -s tests\model -v
python -m unittest discover -s tests\training -v
python -m compileall -q src app tests
```

Các lệnh trên đã pass trong môi trường `.venv`: 49 tests và compile check. Chạy `unittest discover` tại thư mục `tests` hiện không tự tìm các test nằm trong thư mục con. `tests/model/test_baseline_model.py` là smoke script độc lập, không nằm trong 49 test tự động.

## Việc nên làm tiếp theo

1. **Chọn checkpoint bằng validation.** So sánh các run qua `results.csv`/validation, không chọn mô hình dựa vào test. Test P2 hiện tại đã được xem cho cả hai run; nếu cần kết quả cuối hoàn toàn độc lập sau khi chọn mô hình, cần tạo một tập holdout mới.
2. **Đo tốc độ trên thiết bị mục tiêu.** Với ảnh đơn, dùng batch 1, warm-up và `imgsz` cố định; đo thời gian xử lý từ đầu đến cuối cùng tỷ lệ request hoàn thành trong 5 giây. Với video/camera, đo FPS hoặc thời gian mỗi frame. So sánh baseline và P2 trên cùng thiết bị.
3. **Nghiệm thu app với checkpoint đã chọn.** Kiểm tra upload checkpoint P2, tên 52 lớp, ảnh/video/camera và trường hợp không có detection; chỉ đổi checkpoint mặc định sau khi xác nhận.
4. **Hoàn tất ablation.** Huấn luyện P2 + blur, P2 + Wise-IoU và kết hợp cả hai với cùng dữ liệu/splits; chạy thêm seed nếu tài nguyên cho phép.
5. **Đánh giá các trường hợp yếu.** Báo cáo precision/recall theo lớp, lớp hiếm và vật thể nhỏ; xây test robustness/OOD riêng, không dùng lại test hiện tại để tinh chỉnh.
6. **Đồng bộ tài liệu.** `guide.md` vẫn mô tả môi trường CPU-only và P2/app như công việc tương lai; `tasks.md` chưa đánh dấu các run P2 hiện có. Cập nhật chúng và hoàn thiện báo cáo sau khi chốt benchmark/ablation.

Danh sách công việc chi tiết hiện nằm trong [tasks.md](tasks.md), nhưng cần đồng bộ lại với các run P2 và app hiện có.
