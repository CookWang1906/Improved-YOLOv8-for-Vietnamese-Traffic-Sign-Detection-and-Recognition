
# HƯỚNG DẪN TRIỂN KHAI DỰ ÁN

## 1. Giới thiệu

Tài liệu này hướng dẫn triển khai dự án:

**Improved YOLOv8 for Vietnamese Traffic Sign Detection and Recognition**

Các bước chính:

1. Chuẩn bị môi trường Python.
2. Tải và chuẩn bị dataset.
3. Phân tích và tiền xử lý dữ liệu.
4. Xây dựng Data Augmentation.
5. Huấn luyện YOLOv8n Baseline.
6. Xây dựng YOLOv8n-P2.
7. Huấn luyện các mô hình cải tiến.
8. Thực hiện Ablation Study.
9. Đánh giá hiệu năng và độ bền vững.
10. Phân tích kết quả.
11. Chạy ứng dụng Streamlit.

## 2. Yêu cầu hệ thống

### Phần mềm

- Python 3.10 hoặc phiên bản tương thích với các thư viện được sử dụng.
- PyTorch.
- Ultralytics.
- OpenCV.
- Streamlit.
- Git.

### Phần cứng

Khuyến nghị:

- GPU NVIDIA hỗ trợ CUDA để tăng tốc huấn luyện.
- RAM đủ để xử lý dataset.
- Dung lượng lưu trữ đủ cho dữ liệu, model weights và training logs.

Nếu không có GPU, có thể chạy thử trên CPU nhưng thời gian huấn luyện sẽ lâu hơn đáng kể.

## 3. Clone Repository

```bash
git clone https://github.com/CookWang1906/Improved-YOLOv8-for-Vietnamese-Traffic-Sign-Detection-and-Recognition.git

cd Improved-YOLOv8-for-Vietnamese-Traffic-Sign-Detection-and-Recognition
```

Lưu ý: Đường dẫn repository cần được cập nhật theo tên repository thực tế trên GitHub.

## 4. Tạo môi trường Python

### Windows

```bash
python -m venv .venv
```

Kích hoạt môi trường:

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Nâng cấp pip:

```bash
python -m pip install --upgrade pip
```

## 5. Cài đặt thư viện

Cài đặt PyTorch theo phiên bản CUDA hoặc CPU phù hợp với máy tính từ trang chính thức:

https://pytorch.org/get-started/locally/

Sau đó cài đặt các thư viện của dự án:

```bash
pip install ultralytics
pip install opencv-python
pip install numpy pandas matplotlib seaborn
pip install scikit-learn
pip install streamlit
pip install pillow pyyaml tqdm
```

Kiểm tra PyTorch:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Kiểm tra Ultralytics:

```bash
yolo version
```

Nếu `torch.cuda.is_available()` trả về `True`, PyTorch có thể nhận diện CUDA trong môi trường hiện tại.

Sau khi xác định phiên bản thư viện sử dụng thực tế, cập nhật `requirements.txt`:

```bash
pip freeze > requirements.txt
```

## 6. Chuẩn bị Dataset

### 6.1. Tải dữ liệu

Nguồn dataset:

https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs/data

Tải dataset và giải nén vào thư mục:

```text
data/raw/
```

Không đưa toàn bộ dataset lên GitHub nếu dung lượng quá lớn hoặc giấy phép dữ liệu không cho phép.

### 6.2. Kiểm tra cấu trúc dữ liệu

Cần xác định:

- Thư mục chứa ảnh.
- Thư mục chứa annotation.
- Tên các class.
- Số lượng ảnh.
- Số lượng bounding box.
- Định dạng annotation.

Mỗi ảnh cần có annotation tương ứng nếu ảnh đó chứa biển báo cần huấn luyện.

### 6.3. Chuẩn hóa định dạng YOLO

Annotation YOLO có cấu trúc:

```text
class_id x_center y_center width height
```

Trong đó:

- class_id: ID của lớp biển báo.
- x_center: Tọa độ tâm theo chiều ngang.
- y_center: Tọa độ tâm theo chiều dọc.
- width: Chiều rộng bounding box.
- height: Chiều cao bounding box.

Các tọa độ được chuẩn hóa về [0, 1].

Kiểm tra:

- Class ID phải nằm trong phạm vi class đã khai báo.
- Bounding box không vượt quá giới hạn ảnh.
- Width và height phải lớn hơn 0.
- File annotation không bị lỗi.
- Ảnh và annotation phải khớp nhau.

### 6.4. Chia dữ liệu

Chia dataset thành:

```text
data/
├── train/
│   ├── images/
│   └── labels/
│
├── val/
│   ├── images/
│   └── labels/
│
└── test/
    ├── images/
    └── labels/
```

Tỷ lệ dự kiến:

- Train: 70%.
- Validation: 15%.
- Test: 15%.

Nên sử dụng random seed cố định để có thể tái lập kết quả.

Nếu dữ liệu có nhiều ảnh gần trùng lặp hoặc lấy từ cùng video, cần chia theo nhóm nguồn ảnh hoặc video trước khi chia Train / Validation / Test để tránh data leakage.

## 7. Tạo file cấu hình Dataset

Tạo file:

```text
configs/dataset.yaml
```

Nội dung mẫu:

```yaml
path: ../data

train: train/images
val: val/images
test: test/images

names:
  0: class_name_0
  1: class_name_1
  2: class_name_2
```

Thay `class_name_0`, `class_name_1`... bằng tên lớp thực tế trong dataset.

Số lượng và tên class phải khớp với annotation.

Đường dẫn `path` cần được kiểm tra theo vị trí file cấu hình và thư mục dataset trên máy tính.

## 8. Phân tích dữ liệu

Trước khi huấn luyện, thực hiện các bước EDA:

1. Thống kê số lượng ảnh.
2. Thống kê số lượng bounding box.
3. Thống kê số lượng mẫu của từng class.
4. Vẽ biểu đồ phân phối class.
5. Phân tích chiều rộng và chiều cao bounding box.
6. Phân tích diện tích bounding box.
7. Hiển thị một số ảnh mẫu kèm annotation.
8. Kiểm tra các ảnh có chất lượng thấp.

Mục tiêu:

- Phát hiện mất cân bằng dữ liệu.
- Phát hiện annotation không hợp lệ.
- Xác định nhóm biển báo nhỏ.
- Xác định các vấn đề có thể ảnh hưởng đến huấn luyện.

Các kết quả EDA được lưu trong:

```text
results/figures/
```

## 9. Xây dựng Data Augmentation

Các kỹ thuật chính:

### 9.1. Color Jitter

Thay đổi một số đặc điểm màu sắc của ảnh:

- Brightness.
- Contrast.
- Saturation.
- Hue.

Mục tiêu là giúp mô hình thích nghi với điều kiện ánh sáng khác nhau.

### 9.2. Gaussian Blur

Áp dụng Gaussian Blur nhằm mô phỏng hiện tượng nhòe ảnh.

### 9.3. Motion Blur

Áp dụng Motion Blur để mô phỏng hiện tượng nhòe do chuyển động.

### 9.4. Nguyên tắc áp dụng

- Chỉ áp dụng augmentation ngẫu nhiên cho Train.
- Không làm thay đổi bounding box đối với phép biến đổi chỉ tác động đến màu sắc hoặc độ mờ.
- Nếu có phép biến đổi hình học, phải cập nhật bounding box tương ứng.
- Không sử dụng ảnh Test để huấn luyện.
- Lưu lại cấu hình augmentation để có thể tái lập thí nghiệm.

Cần phân biệt augmentation trong quá trình huấn luyện với việc tạo các nhóm ảnh nhiễu độc lập để kiểm thử robustness.

## 10. Huấn luyện YOLOv8n Baseline

Mục tiêu: Xây dựng mô hình đối chứng ban đầu.

Cấu hình:

- Model: YOLOv8n.
- Input size: 640.
- Epochs: 100.
- Batch size: 16.
- Optimizer: AdamW.
- Learning Rate Scheduler: Cosine Annealing.
- Pretrained weights: COCO.

Lệnh huấn luyện mẫu bằng Ultralytics:

```bash
yolo detect train model=yolov8n.pt data=configs/dataset.yaml imgsz=640 epochs=100 batch=16 optimizer=AdamW
```

Cấu hình learning rate scheduler, seed và các tham số còn lại cần được kiểm tra và thiết lập rõ trong script huấn luyện nếu muốn tái lập chính xác thí nghiệm.

Kết quả được lưu trong thư mục `runs/detect/`.

## 11. Huấn luyện YOLOv8n với Input Size 1024

Mục tiêu: Đánh giá tác động của độ phân giải ảnh đầu vào.

```bash
yolo detect train model=yolov8n.pt data=configs/dataset.yaml imgsz=1024 epochs=100 batch=16 optimizer=AdamW
```

Cần ghi lại:

- mAP.
- Precision.
- Recall.
- Training time.
- Inference time.
- FPS.
- GPU Memory.

Khi so sánh với baseline, cần giữ các yếu tố khác giống nhau.

## 12. Xây dựng YOLOv8n-P2

Mục tiêu: Bổ sung P2 Detection Head vào kiến trúc YOLOv8.

### Các công việc

1. Nghiên cứu cấu trúc YAML của YOLOv8n.
2. Xác định các tầng backbone và neck.
3. Bổ sung đường truyền feature map P2.
4. Tích hợp P2 vào các tầng neck phù hợp.
5. Bổ sung nhánh detection P2.
6. Cập nhật cấu hình số lượng detection scales.
7. Kiểm tra kích thước feature map.
8. Kiểm tra quá trình forward.
9. Kiểm tra loss và backward.
10. Kiểm tra khả năng huấn luyện với dataset thực tế.

P2 sử dụng feature map có độ phân giải cao hơn để hỗ trợ phát hiện vật thể nhỏ.

Với input 640 × 640, feature map P2 có kích thước 160 × 160.

Với input 1024 × 1024, feature map P2 có kích thước 256 × 256.

Lưu ý:

- YOLOv8-P2 là kiến trúc được tùy biến, không phải chỉ đổi tên file YOLOv8n.
- Cần đảm bảo cấu trúc YAML, detection head và số lượng feature maps tương thích.
- Trọng số pretrained của YOLOv8n không nhất thiết khớp hoàn toàn với kiến trúc P2. Cần xử lý việc nạp các trọng số tương thích và kiểm tra log.
- Cần xác nhận mô hình có thể forward, tính loss và backward trước khi chạy huấn luyện dài.

## 13. Huấn luyện YOLOv8n-P2

Sau khi xây dựng và kiểm tra cấu hình:

```bash
yolo detect train model=configs/yolov8n-p2.yaml data=configs/dataset.yaml imgsz=1024 epochs=100 batch=16 optimizer=AdamW
```

Đây là lệnh mẫu. Cấu hình P2 phải được xây dựng đúng định dạng Ultralytics và tương thích với phiên bản thư viện đang cài đặt.

Nếu cần custom training loop hoặc xử lý riêng cho augmentation, triển khai thông qua script Python trong `src/training/`.

## 14. Thực hiện Ablation Study

Mục tiêu: Đánh giá ảnh hưởng của từng thành phần cải tiến.

Các cấu hình:

| Experiment | P2 | Color Jitter | Blur |
|---|---|---|---|
| A | OFF | OFF | OFF |
| B | ON | OFF | OFF |
| C | OFF | ON | OFF |
| D | OFF | OFF | ON |
| E | ON | ON | ON |

Với mỗi cấu hình:

1. Thiết lập model.
2. Thiết lập augmentation.
3. Huấn luyện.
4. Lưu checkpoint.
5. Đánh giá trên cùng Test Set.
6. Ghi nhận các metrics.
7. So sánh kết quả.

Không thay đổi đồng thời quá nhiều yếu tố nếu mục tiêu là xác định tác động của một thành phần cụ thể.

## 15. Đánh giá mô hình

### 15.1. Detection Evaluation

Đánh giá trên Test Set:

- Precision.
- Recall.
- mAP@50.
- mAP@50:95.
- AP theo class.
- AP theo kích thước đối tượng.

### 15.2. Small Object Evaluation

Phân nhóm đối tượng theo kích thước bounding box.

Có thể tham khảo quy ước:

- Small: diện tích bounding box nhỏ hơn 32 × 32 pixel.
- Normal/Large: các nhóm còn lại, cần định nghĩa rõ ràng.

Phải xác định cách tính kích thước trên ảnh gốc hay ảnh sau resize và sử dụng nhất quán.

Không chỉ đánh giá mAP toàn bộ dataset. Cần báo cáo riêng hiệu năng trên nhóm biển báo nhỏ.

### 15.3. Robustness Evaluation

Tạo các nhóm ảnh kiểm thử:

- Clean.
- Brightness Variation.
- Gaussian Blur.
- Motion Blur.
- Noise.

Chạy mô hình trên từng nhóm và ghi nhận:

- Precision.
- Recall.
- mAP@50.
- mAP@50:95.

Tính mức suy giảm so với Clean Test Set.

Các ảnh nhiễu được tạo từ Test Set không được đưa trở lại quá trình huấn luyện.

Nếu muốn tuyên bố đánh giá OOD, cần có nguồn dữ liệu độc lập hoặc nguồn ảnh khác với dữ liệu huấn luyện. Ảnh bị làm mờ nhân tạo từ Test Set nên được gọi là corruption robustness test, không mặc định là OOD thực sự.

### 15.4. Computational Evaluation

Đo:

- Parameters.
- FLOPs.
- Inference Latency.
- FPS.
- GPU Memory.

Ghi lại:

- GPU/CPU sử dụng.
- Input size.
- Batch size.
- Precision mode.
- Thời gian warm-up.
- Cách tính FPS.

Các mô hình phải được đo trong điều kiện tương đương.

## 16. Position Estimation

Sau khi phát hiện biển báo, lấy bounding box:

```text
x1, y1, x2, y2
```

Tính tâm bounding box:

```python
center_x = (x1 + x2) / 2
```

Dựa trên chiều rộng ảnh và các ngưỡng đã định nghĩa để phân loại:

- Left.
- Center.
- Right.

Ví dụ:

```python
def estimate_position(center_x, image_width):
    ratio = center_x / image_width

    if ratio < 1 / 3:
        return "Left"
    elif ratio < 2 / 3:
        return "Center"
    else:
        return "Right"
```

Đây là cách chia ảnh thành ba vùng bằng nhau. Có thể điều chỉnh ngưỡng trong cấu hình ứng dụng.

Vị trí được tính theo góc nhìn của camera/ảnh, không phải vị trí tuyệt đối ngoài đời thực.

## 17. Relative Distance Estimation

Tính kích thước bounding box:

```python
bbox_width = x2 - x1
bbox_height = y2 - y1
bbox_area = bbox_width * bbox_height
```

Có thể sử dụng tỷ lệ diện tích bounding box so với diện tích ảnh:

```python
area_ratio = bbox_area / (image_width * image_height)
```

Sau đó phân loại:

- Near.
- Mid.
- Far.

Các ngưỡng phải được xác định từ dữ liệu tham chiếu và kiểm tra trên tập đánh giá.

Không nên sử dụng một ngưỡng kích thước chung cho mọi class nếu kích thước thực tế của các loại biển báo khác nhau đáng kể.

Nếu không có nhãn khoảng cách tham chiếu, chỉ nên mô tả đây là heuristic estimate hoặc relative size-based estimate, không báo cáo Accuracy như một kết quả đã được kiểm chứng.

## 18. Chạy thử mô hình trên ảnh

Sử dụng Ultralytics:

```bash
yolo detect predict model=weights/best.pt source=path/to/image.jpg imgsz=1024 conf=0.25
```

Trong đó:

- `model`: đường dẫn đến checkpoint.
- `source`: đường dẫn ảnh cần dự đoán.
- `imgsz`: kích thước đầu vào.
- `conf`: confidence threshold.

Thay `weights/best.pt` bằng đường dẫn checkpoint thực tế.

## 19. Chạy Streamlit Application

Sau khi hoàn thành phần inference và post-processing:

```bash
streamlit run app/streamlit_app.py
```

Ứng dụng cần có các chức năng:

### Image Detection

- Upload ảnh.
- Chọn mô hình.
- Chạy detection.
- Hiển thị ảnh kết quả.
- Hiển thị bounding box.
- Hiển thị class name và confidence.
- Hiển thị Left / Center / Right.
- Hiển thị Near / Mid / Far.

### Video Detection

- Upload video.
- Đọc từng frame bằng OpenCV.
- Chạy mô hình trên frame.
- Vẽ bounding box.
- Hiển thị thông tin biển báo.
- Đo inference time và FPS.

FPS cần được tính dựa trên thời gian xử lý thực tế, không sử dụng confidence score để thay thế.

## 20. Lưu trữ kết quả

Các kết quả nên được tổ chức:

```text
results/
├── figures/
│   ├── class_distribution.png
│   ├── bbox_distribution.png
│   ├── training_loss.png
│   ├── confusion_matrix.png
│   ├── precision_recall_curve.png
│   ├── map_comparison.png
│   └── fps_comparison.png
│
├── tables/
│   ├── model_comparison.csv
│   ├── ablation_results.csv
│   └── robustness_results.csv
│
└── logs/
    ├── baseline.log
    ├── p2.log
    └── full_model.log
```

Mỗi thí nghiệm cần lưu:

- Cấu hình huấn luyện.
- Random seed.
- Model checkpoint.
- Training log.
- Validation metrics.
- Test metrics.
- Thời gian huấn luyện.
- Thông tin phần cứng.

## 21. Tái lập thí nghiệm

Để đảm bảo kết quả có thể tái lập:

1. Cố định random seed.
2. Ghi lại phiên bản thư viện.
3. Ghi lại cấu hình dataset.
4. Ghi lại cấu hình model.
5. Ghi lại input size.
6. Ghi lại batch size.
7. Ghi lại optimizer và learning rate.
8. Lưu checkpoint tốt nhất.
9. Lưu log huấn luyện.
10. Sử dụng cùng Test Set khi so sánh mô hình.

Không lựa chọn mô hình cuối cùng chỉ dựa trên kết quả Validation rồi báo cáo Validation như kết quả Test.

## 22. GitHub Guidelines

Không nên đưa các thành phần sau lên GitHub nếu dung lượng quá lớn:

- Dataset gốc.
- Dataset đã xử lý.
- Model checkpoints lớn.
- Training cache.
- File tạm.
- Các thư mục output không cần thiết.

Sử dụng `.gitignore` để loại trừ:

```gitignore
.venv/
venv/
__pycache__/
*.pyc

data/raw/
data/processed/
data/train/
data/val/
data/test/

runs/
weights/*.pt
*.onnx

.ipynb_checkpoints/
.DS_Store
Thumbs.db
```

Có thể giữ các thư mục rỗng bằng `.gitkeep`.

Các file kết quả quan trọng như bảng metrics, biểu đồ và cấu hình thí nghiệm có thể đưa lên repository.

## 23. Quy trình thực hiện tổng thể

```text
Dataset
   |
   v
Data Inspection
   |
   v
Data Preprocessing
   |
   v
Train / Validation / Test Split
   |
   v
Data Augmentation
   |
   v
YOLOv8n Baseline
   |
   v
YOLOv8n - Input 1024
   |
   v
YOLOv8n-P2
   |
   v
Full Improved Model
   |
   v
Ablation Study
   |
   v
Detection Evaluation
   |
   v
Robustness Evaluation
   |
   v
Computational Benchmark
   |
   v
Position & Relative Distance Estimation
   |
   v
Streamlit Application
   |
   v
Result Analysis and Final Report
```

## 24. Hoàn thành dự án

Dự án được xem là hoàn thành khi:

- [ ] Dataset được kiểm tra và chuẩn hóa.
- [ ] Có thống kê và trực quan hóa dữ liệu.
- [ ] YOLOv8n Baseline được huấn luyện.
- [ ] YOLOv8n với input 1024 được đánh giá.
- [ ] YOLOv8n-P2 được xây dựng và huấn luyện.
- [ ] Color Jitter và Blur Augmentation được triển khai.
- [ ] Hoàn thành các thí nghiệm Ablation.
- [ ] Đánh giá trên nhóm ảnh sạch và ảnh nhiễu.
- [ ] So sánh mAP, Precision, Recall.
- [ ] Đánh giá Parameters, FLOPs, FPS và Latency.
- [ ] Phân tích khả năng phát hiện biển báo nhỏ.
- [ ] Xây dựng Position Estimation.
- [ ] Xây dựng Relative Distance Estimation.
- [ ] Hoàn thiện Streamlit Application.
- [ ] Lưu kết quả thực nghiệm và biểu đồ.
- [ ] Hoàn thiện báo cáo nghiên cứu.
- [ ] Cập nhật README và hướng dẫn triển khai.

---

**End of Guide**
