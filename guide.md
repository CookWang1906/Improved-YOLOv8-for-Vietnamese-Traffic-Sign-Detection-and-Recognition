# HƯỚNG DẪN TRIỂN KHAI DỰ ÁN

## 1. Giới thiệu

Tài liệu này hướng dẫn triển khai đề tài cuối kỳ môn học sâu:

**Nghiên cứu và cải tiến YOLOv8 trong phát hiện và nhận diện biển báo giao thông Việt Nam**

Các bước chính:
1. Chuẩn bị môi trường Python (Python 3.12.7, chạy trên CPU).
2. Tải và chuẩn bị dataset (Dataset biển báo giao thông Việt Nam từ Kaggle).
3. Phân tích khám phá dữ liệu (EDA) và tiền xử lý, phân chia dữ liệu.
4. Xây dựng Data Augmentation (Blur Augmentation, Color Jitter).
5. Huấn luyện YOLOv8n Baseline (với `imgsz=640`).
6. Huấn luyện YOLOv8n với kích thước ảnh `imgsz=1024`.
7. Xây dựng và Huấn luyện kiến trúc cải tiến YOLOv8n-P2 (tích hợp tầng phát hiện vật thể nhỏ P2 Head).
8. Thực hiện Ablation Study đánh giá đóng góp của từng thành phần.
9. Đánh giá hiệu năng (mAP, Precision, Recall) và độ bền vững trước nhiễu (Robustness/OOD).
10. Triển khai ứng dụng Streamlit (hỗ trợ Image Detection, Video Detection, và Webcam Detection).

---

## 2. Yêu cầu hệ thống

### Phần mềm
- Python **3.12.7**
- PyTorch (phiên bản tương thích CPU)
- Ultralytics
- OpenCV
- Streamlit
- Git

### Phần cứng
- Hệ thống chạy trên **CPU** (do tài nguyên hạn chế, cần lưu ý cấu hình `batch=8` hoặc `batch=4` và số lượng epochs hợp lý để tối ưu thời gian chạy).
- Dung lượng RAM và ổ cứng đủ để chứa dataset và model weights.

---

## 3. Clone Repository

```bash
git clone https://github.com/CookWang1906/Improved-YOLOv8-for-Vietnamese-Traffic-Sign-Detection-and-Recognition.git
cd Improved-YOLOv8-for-Vietnamese-Traffic-Sign-Detection-and-Recognition
```

---

## 4. Tạo môi trường Python (Python 3.12.7)

### Windows
```bash
python -m venv .venv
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

---

## 5. Cài đặt thư viện

Cài đặt PyTorch phiên bản CPU:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Cài đặt các thư viện cần thiết cho dự án:
```bash
pip install ultralytics opencv-python numpy pandas matplotlib seaborn scikit-learn streamlit pillow pyyaml tqdm
```

Kiểm tra cài đặt:
```bash
python -c "import torch; print('Torch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
yolo version
```

Cập nhật `requirements.txt` (nếu cần):
```bash
pip freeze > requirements.txt
```

---

## 6. Chuẩn bị Dataset

### 6.1. Nguồn dữ liệu
- Nguồn: Dataset biển báo giao thông Việt Nam từ Kaggle:  
  [https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs/data](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs/data)
- Giải nén dữ liệu vào thư mục `data/raw-data/`.

### 6.2. Cấu trúc chuẩn hóa (YOLO format)
Chuẩn bị dữ liệu phân chia thành 3 tập:
```text
data/processed-data/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```
Tỷ lệ phân chia khuyến nghị: Train (70%), Validation (15%), Test (15%). Tập Test được phân tách độc lập để đánh giá chuyên sâu (bao gồm nhóm vật thể nhỏ $< 32 \times 32\text{px}$ và nhóm ảnh mờ OOD).

---

## 7. Tạo file cấu hình Dataset (`configs/dataset.yaml`)

Nội dung mẫu cấu hình:
```yaml
path: ../data/processed-data
train: train/images
val: val/images
test: test/images

names:
  0: W.224
  1: W.205c
  2: P.102
  # ... (liệt kê toàn bộ các class biển báo thực tế)
```

---

## 8. Phân tích dữ liệu (EDA)

Thực hiện thống kê phân phối class, phân tích kích thước bounding box và kiểm tra tỷ lệ vật thể nhỏ thông qua các notebook trong thư mục `notebooks/`:
- `notebooks/01_eda_check.ipynb`
- `notebooks/01_eda_statistics.ipynb`
- `notebooks/02_data_preparation.ipynb`

---

## 9. Huấn luyện Mô hình và Thiết kế Thực nghiệm

Thực hiện huấn luyện qua các giai đoạn:
1. **YOLOv8n Baseline:** Huấn luyện trên kích thước ảnh `imgsz=640`.
2. **YOLOv8n với Imgsz=1024:** Đánh giá tác động của việc tăng độ phân giải đầu vào.
3. **YOLOv8n-P2 (Mô hình cải tiến):** Tích hợp tầng trích xuất đặc trưng độ phân giải cao P2 Head để tăng cường khả năng nhận diện biển báo nhỏ.
4. **Ablation Study:** Khảo sát sự đóng góp của từng thành phần (Baseline, Imgsz=1024, P2 Head, Blur Augmentation).

Lệnh mẫu huấn luyện (chạy trên CPU):
```bash
yolo detect train model=yolov8n.pt data=configs/dataset.yaml imgsz=640 epochs=50 batch=8 device=cpu
```

---

## 10. Đánh giá Mô hình

Đánh giá toàn diện trên tập Test:
- Các độ đo chính xác: Precision, Recall, $mAP_{50}$, $mAP_{50:95}$.
- Đánh giá chuyên sâu trên nhóm vật thể nhỏ ($< 32 \times 32\text{px}$).
- Đánh giá độ bền vững (Robustness) trước các tác nhân nhiễu (ảnh mờ, OOD).
- Đánh giá chi phí tính toán: Số lượng tham số (Parameters), FLOPs và tốc độ suy luận (FPS).

---

## 11. Triển khai Ứng dụng Streamlit

Ứng dụng Streamlit được thiết kế để phục vụ việc demo kết quả trực quan (có thể deploy lên Streamlit Cloud), bao gồm 3 tính năng chính:
1. **Image Detection:** Tải ảnh lên, chọn model checkpoint (`.pt`), chạy nhận diện và hiển thị bounding box cùng độ tin cậy (Confidence).
2. **Video Detection:** Tải video lên, xử lý từng frame qua mô hình, vẽ bounding box và hiển thị thông tin biển báo cùng FPS thực tế.
3. **Webcam Detection:** Sử dụng camera trực tiếp từ trình duyệt người dùng để nhận diện biển báo thời gian thực.

Khởi chạy ứng dụng cục bộ:
```bash
streamlit run app/main.py
```

---

## 12. Cấu trúc kết quả và GitHub Repository
- Lưu trữ log huấn luyện, biểu đồ so sánh, và bảng metrics trong thư mục `results/`.
- Đảm bảo mã nguồn Python, requirements.txt, hướng dẫn cấu hình và link demo Streamlit được cập nhật đầy đủ lên GitHub Repository.

---
**End of Guide**
