# Kết quả thí nghiệm chi tiết

Tài liệu này trích dẫn và tóm tắt từ `ket_qua_thuc_nghiem.md` (file gốc chứa toàn bộ số liệu, log và phân tích). Các con số dưới đây **giữ nguyên** từ file gốc, không tự tính lại.

---

## 1. Bối cảnh dữ liệu

| Thông số | Giá trị |
|---|---|
| Bài toán | Phát hiện & phân loại 52 lớp biển báo giao thông Việt Nam (ID 0..51) |
| Dataset | Kaggle `maitam/vietnamese-traffic-signs` |
| Tổng ảnh sau xử lý | 3.182 (train 2.228, val 477, test 477) |
| Đối tượng test | 1.289 |
| Split method | Near-duplicate removal (pHash Hamming ≤ 4), group-wise split |
| Split SHA-256 | `9e1d...d32` (cố định mọi run) |

---

## 2. Thiết lập thực nghiệm chung

| Mục | Giá trị |
|---|---|
| Phần cứng | Kaggle, GPU Tesla T4 (2 GPU cho P2 batch 16, 1 GPU cho baseline) |
| Phiên bản | Python 3.13.16, PyTorch 2.11.0+cu130, Ultralytics 8.4.244 |
| Epochs | 50 |
| Batch | 16 (tổng; P2 chia đều cho 2 GPU) |
| Optimizer | AdamW, lr0 = 0.01, momentum 0.937 |
| Khởi tạo | `yolov8n.pt` (COCO) cho cả baseline và P2 |
| Seed | 0 (Exp 1, 2), 0 / 1 / 2 (Exp 3, 4, 5) |
| Chọn checkpoint | `best.pt` theo fitness = 0.1·mAP50 + 0.9·mAP50-95 trên **validation** |
| Đánh giá | `model.val(split="test")` trên test, small32, OOD |

### Các tập đánh giá
| Tên | Mô tả | Số ảnh | Số đối tượng | Dùng cho |
|---|---|---|---|---|
| **test** | Toàn bộ test | 477 | 1.289 | RQ1, RQ2, RQ3 |
| **small** | Mọi bbox diện tích < 1,5% ảnh | 447 | 1.201 | Tham khảo (gần trùng test) |
| **small32** | Mọi bbox < 32×32 px (pixel thật) | 154 | 341 | **RQ1** |
| **OOD** | Motion blur ngang kernel 15 px | 477 | 1.289 | **RQ2** |

---

## 3. Các cấu hình (Exp 1–5)

| Ký hiệu | Cấu hình | Tên thư mục run |
|---|---|---|
| Exp 1 | YOLOv8n, imgsz 640 | `baseline_yolov8n_640_adamw` |
| Exp 2 | YOLOv8n, imgsz 1024 | `baseline_yolov8n_1024_adamw` |
| Exp 3 | YOLOv8n-P2, imgsz 1024 (3 seed) | `yolov8n_p2_1024_seed{0,1,2}` |
| Exp 4 | YOLOv8n-P2 + Gaussian blur, imgsz 1024 (3 seed) | `yolov8n_p2_blur_1024_seed{0,1,2}` |
| Exp 5 | YOLOv8n-P2 + Wise-IoU v3, imgsz 1024 (3 seed) | `yolov8n_p2_wiou_v3_1024_seed{0,1,2}` |

> Ghi chú: `yolov8n_p2_1024_seed0` là tên đúng của run seed 0. Kaggle có thư mục trùng `yolov8n_p2_1024_seed0-2` do Ultralytics tự thêm hậu tố. Số liệu eval trên cùng checkpoint khớp nhau (mAP50-95 ≈ 0,743).

### Chi tiết khởi tạo COCO (từ log train)
- Baseline: `Transferred 349/355 items` (≈98% tham số được nạp).
- P2: `Transferred 219/437 items` (≈50%). Dòng `437/437` là trainer nạp lại model đã nạp một phần, **không phải** thêm trọng số COCO.
- Dòng `Baseline checkpoint:` trong log P2 là nhãn cũ của code. Đường dẫn thật là `yolov8n.pt` (COCO).

---

## 4. Kết quả

### 4.1 Bảng tổng hợp (mAP50-95; trung bình ± std theo seed)

| Mô hình | Số seed | Test | small32 | OOD | Recall small32 | ms/ảnh | Tham số | GFLOPs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline 640 | 1 | 0,736 | 0,644 | 0,480 | 0,839 | ≈3 | 3.145.100 | 8,7 |
| Baseline 1024 | 1 | **0,762** | **0,681** | 0,364 | **0,869** | ≈7,5 | 3.145.100 | 8,7 |
| P2 1024 (Exp 3) | 3 | 0,744 ± 0,004 | 0,664 ± 0,006 | 0,263 ± 0,029 | 0,820 | ≈15,4 | 3.079.104 | 13,9 |
| P2 + blur (Exp 4) | 3 | 0,751 ± 0,004 | 0,675 ± 0,008 | 0,279 ± 0,023 | 0,878 | ≈15,4 | 3.079.104 | 13,9 |
| P2 + Wise-IoU (Exp 5) | 3 | 0,749 ± 0,001 | 0,675 ± 0,010 | 0,305 ± 0,016 | 0,858 | ≈15,2 | 3.079.104 | 13,9 |

### 4.2 Kết quả chi tiết theo từng seed

| Exp | Seed | Test mAP50-95 | Test mAP50 | Test P | Test R | small32 mAP50-95 | small32 R | OOD mAP50-95 | OOD mAP50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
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
| P2 (3 seed) | 46, 48, 50 | 0,742 / 0,731 / 0,727 (TB 0,733 ± 0,008) |
| P2 + blur (3 seed) | 50, 50, 48 | TB 0,743 ± 0,005 |
| P2 + Wise-IoU (3 seed) | 50, 49, 48 | TB 0,741 ± 0,012 |

> Nhiều run vẫn tăng ở epoch cuối (chưa hội tụ hoàn toàn ở 50 epoch).

### 4.4 Thông số độ phức tạp
- Baseline (cả 640 và 1024): 3.145.100 tham số, 8,7 GFLOPs.
- P2: 3.079.104 tham số, 13,9 GFLOPs.
- P2 ít tham số hơn ~2% nhưng nhiều FLOPs hơn ~60%.

---

## 5. Phân tích RQ (tóm tắt từ ket_qua_thuc_nghiem.md)

### RQ1: P2 cải thiện vật thể nhỏ?
- **Kết quả**: Không. Baseline 1024 (0,681) > P2 (0,664 ± 0,006) trên small32.
- Chênh lệch 0,017 > 2–3× std P2 (0,006), nhưng baseline 1 seed → chưa khẳng định chắc chắn.
- Recall: Baseline 1024 (0,869) > P2 (0,820).
- **Giải thích khả thi**: P2 nạp 50% COCO weights; 50 epoch chưa đủ; train data 2.228 ảnh có thể ít cho tầng P2 thêm.

### RQ2: Blur giúp OOD?
- **Kết quả**: Xu hướng nhỏ (+0,017 OOD mAP50-95), nhưng std 0,02–0,03 → không đủ bằng chứng.
- P2: giảm 65% (0,744→0,263); P2+Blur: giảm 63% (0,751→0,279).
- Blur tăng recall small32 (0,878 vs 0,820) nhưng giảm precision nhẹ.
- **Giải thích**: Train Gaussian blur (kernel 5, σ 0.5–1.5) ≠ OOD motion blur 15 px.

### RQ3: Trade-off accuracy vs cost
- **Kết luận**: Baseline 1024 thắng P2 ở cả độ chính xác (0,762 > 0,744) và tốc độ (7,5 vs 15,4 ms).
- Pareto: Baseline 640 (nhanh nhất), Baseline 1024 (cân bằng), P2 (dưới biên Pareto).
- Blur/Wise-IoU không tăng chi phí suy luận (chỉ train).

---

## 6. File log và dữ liệu liên quan

| Loại | Đường dẫn |
|---|---|
| Log train | `results/logs/train/train_*.txt` |
| Log eval test | `results/logs/eval/*_test_log.txt` |
| Log eval small32 | `results/logs/eval/*_small32_log.txt` |
| Log eval OOD | `results/logs/eval/*_ood_log.txt` |
| Log eval all sets | `results/logs/eval/eval_summany_images_log.txt` |
| Checkpoint | `runs/detect/<run_name>/weights/best.pt` |
| Eval output | `runs/eval/<run_name>_<set>/` |
| Summary CSV | `runs/eval/summary_all_runs_all_sets.csv` |
| Manifest | `runs/detect/<run_name>/run_manifest.json` |

---

## 7. Bảng so sánh nhanh cho slide/poster

### 7.1 mAP50-95 test
```
Baseline 640    ████████████ 0.736
Baseline 1024   ████████████████ 0.762  ← BEST
P2              █████████████ 0.744
P2+Blur         ██████████████ 0.751
P2+WiseIoU      ██████████████ 0.749
```

### 7.2 small32 (vật thể nhỏ)
```
Baseline 640    ██████████ 0.644
Baseline 1024   ████████████ 0.681  ← BEST
P2              ███████████ 0.664
P2+Blur         ████████████ 0.675
P2+WiseIoU      ████████████ 0.675
```

### 7.3 OOD (motion blur)
```
Baseline 640    ████████████████ 0.480  ← BEST OOD
Baseline 1024   ████████████ 0.364
P2              ████████ 0.263
P2+Blur         █████████ 0.279
P2+WiseIoU      ██████████ 0.305
```

### 7.4 Latency vs Accuracy (Pareto)
```
ms/ảnh ↑
16 ┤           ● P2 variants
14 ┤
12 ┤
10 ┤
 8 ┤                 ● Baseline 1024
 6 ┤
 4 ┤
 2 ┤    ● Baseline 640
 0 ┼───────────────────────── mAP50-95 →
     0.73  0.74  0.75  0.76  0.77
```

---

## 8. Tham chiếu đầy đủ

Xem file gốc: **[ket_qua_thuc_nghiem.md](ket_qua_thuc_nghiem.md)** — chứa toàn bộ log trích dẫn, phân tích chi tiết từng RQ, bảng validation, ghi chú kỹ thuật về khởi tạo COCO, kiểm tra checkpoint, và 10 hạn chế được liệt kê rõ ràng.