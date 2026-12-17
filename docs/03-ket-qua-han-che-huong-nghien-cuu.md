# Kết quả, Hạn chế và Hướng nghiên cứu tiếp theo

## 1. Tóm tắt kết quả chính

### 1.1 Bảng so sánh tổng hợp (mAP50-95)

| Mô hình | Test | small32 (RQ1) | OOD (RQ2) | Params | GFLOPs | ms/ảnh |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 640 | 0,736 | 0,644 | 0,480 | 3.15M | 8,7 | ≈3 |
| **Baseline 1024** | **0,762** | **0,681** | 0,364 | 3.15M | 8,7 | ≈7,5 |
| P2 1024 | 0,744 ± 0,004 | 0,664 ± 0,006 | 0,263 ± 0,029 | 3.08M | 13,9 | ≈15,4 |
| P2 + Blur | 0,751 ± 0,004 | 0,675 ± 0,008 | 0,279 ± 0,023 | 3.08M | 13,9 | ≈15,4 |
| P2 + Wise-IoU | 0,749 ± 0,001 | 0,675 ± 0,010 | 0,305 ± 0,016 | 3.08M | 13,9 | ≈15,2 |

### 1.2 Trả lời RQ1: P2 có cải thiện vật thể nhỏ không?
**Kết luận: KHÔNG.**
- Baseline 1024 (0,681) > P2 trung bình (0,664 ± 0,006) trên small32.
- Chênh lệch 0,017 > 2–3× độ lệch chuẩn P2 (0,006), nhưng baseline chỉ 1 seed → chưa khẳng định chắc chắn thống kê.
- Recall: Baseline 1024 (0,869) > P2 (0,820).
- **Nguyên nhân khả thi**: P2 chỉ nạp 50% trọng số COCO (vs 98% baseline); 50 epoch chưa hội tụ; tập train 2.228 ảnh có thể không đủ cho tầng P2 thêm.

### 1.3 Trả lời RQ2: Blur augmentation có giúp OOD không?
**Kết luận: Có xu hướng nhỏ, CHƯA đủ bằng chứng.**
- P2: test 0,744 → OOD 0,263 (giảm 65%).
- P2+Blur: test 0,751 → OOD 0,279 (giảm 63%).
- Chênh lệch OOD: +0,017 (blur cao hơn), nhưng độ lệch chuẩn 0,02–0,03 → không đáng kể thống kê.
- Blur tăng recall small32 (0,878 vs 0,820) nhưng giảm precision nhẹ.
- **Nguyên nhân**: Train dùng Gaussian blur (kernel 5, σ 0.5–1.5), OOD là motion blur 15 px → loại mờ khác nhau.

### 1.4 Trả lời RQ3: Trade-off độ chính xác - chi phí
**Kết luận: Baseline 1024 là lựa chọn cân bằng tốt nhất.**
- Pareto frontier: Baseline 640 (nhanh nhất), Baseline 1024 (đúng nhất, tốc độ trung bình), P2 (chậm gấp đôi, đúng kém hơn).
- P2 không mang lại lợi ích đủ để bù latency gấp 2×.
- Blur/Wise-IoU không tăng chi phí suy luận (chỉ dùng khi train).

---

## 2. Hạn chế (Limitations)

| # | Hạn chế | Tác động | Khuyến nghị khắc phục |
|---|---|---|---|
| 1 | Baseline chỉ 1 seed | Không có CI/độ lệch chuẩn cho baseline; so sánh P2 vs baseline thiếu độ tin cậy thống kê. | Chạy baseline 3 seed (0,1,2) cùng cấu hình. |
| 2 | P2 nạp 50% COCO weights | Khác biệt khởi tạo làm P2 thiệt thòi so với baseline (98%). | Pretrain P2 trên dataset lớn hơn hoặc fine-tune từng giai đoạn. |
| 3 | 50 epoch chưa hội tụ | Nhiều run vẫn tăng mAP ở epoch cuối. | Tăng epochs (100–150) hoặc early stopping patience lớn hơn. |
| 4 | small32 nhỏ (154 ảnh, 341 obj) | Phương sai lớn, một số lớp 1–2 mẫu. | Tăng cường dữ liệu vật thể nhỏ (crop, copy-paste, synthetic). |
| 5 | OOD chỉ 1 mức motion blur | Không đánh giá được robustness tổng quát. | Thêm noise, brightness, low-res, occlusion, nhiều mức blur. |
| 6 | Test đã được "xem" (data snooping) | Kết quả test không còn độc lập hoàn toàn. | Tạo holdout set mới hoàn toàn cho báo cáo cuối. |
| 7 | Thiếu baseline phân loại (ResNet-18/MobileNetV3) | Proposal đề xuất "Baseline 1" chưa làm. | Thêm pipeline detect-then-classify để so sánh end-to-end. |
| 8 | Latency đo batch 8 validate | Không phải end-to-end single-image trên thiết bị triển khai. | Benchmark batch 1, warm-up, p95 latency trên device thật. |
| 9 | Exp 5 (Wise-IoU) ngoài proposal | Không có trong đề cương gốc. | Nêu rõ là bổ sung; không tính vào đánh giá proposal chính. |
| 10 | Tập `small` (1.5%) không dùng được | 447/477 ảnh thỏa mãn → không phân biệt vật thể nhỏ. | Loại bỏ hoặc dùng ngưỡng pixel (small32) thay vì tỷ lệ diện tích. |

---

## 3. Phân tích thêm

### 3.1 Lớp hiếm (P.117*, B.8a)
- P.117*: recall ~0.2–0.4 trên mọi mô hình (5 đối tượng test).
- B.8a: recall ~0.4 (5 đối tượng test).
- Cần: oversampling, focal loss, hoặc synthetic data cho lớp hiếm.

### 3.2 Overfitting / Underfitting
- Train loss giảm đều, val mAP tăng chậm ở epoch cuối → underfitting (chưa đủ epoch).
- P2 val mAP thấp hơn baseline 1024 → P2 khó hội tụ hơn.

### 3.3 Data leakage check
- Near-duplicate removal (pHash Hamming ≤ 4) + split SHA-256 cố định → leakage thấp.
- Tuy nhiên: test đã dùng để chọn mô hình khám phá trước đó → báo cáo limitation #6.

---

## 4. Hướng nghiên cứu tiếp theo (Future Work)

### 4.1 Ngắn hạn (có thể làm trong 1–2 tháng)
1. **Chạy baseline 3 seed** để có so sánh thống kê chuẩn cho RQ1.
2. **Tăng epochs lên 100–150** với early stopping, learning rate scheduler.
3. **Pretrain P2 head**: freeze backbone, train P2 head trước, rồi fine-tune toàn mô hình.
4. **Mở rộng OOD benchmark**: tạo tập test robustness chuẩn (Corruptions benchmark style: 15 loại nhiễu × 5 mức độ).
5. **Benchmark latency đúng**: batch 1, TensorRT/ONNX, đo p50/p95/p99 trên Jetson/CPU/GPU mục tiêu.

### 4.2 Trung hạn (3–6 tháng)
6. **Data augmentation cho vật thể nhỏ**: Copy-paste, Mosaic scale jitter, Random crop around small objects.
7. **Knowledge distillation**: Baseline 1024 (teacher) → P2 (student) để bù thiếu trọng số COCO.
8. **Architecture search**: Thử P2-P3-P4 (bỏ P5), hoặc PANet/ BiFPN thay vì FPN đơn giản.
9. **Ensemble**: Kết hợp baseline 1024 + P2+Blur + P2+Wise-IoU (test-time augmentation).

### 4.3 Dài hạn (nghiên cứu mở rộng)
10. **End-to-end detect + classify**: So sánh YOLO detection + ResNet/MobileNet classification vs single-stage.
11. **Temporal consistency**: Video-based detection (track + smooth) cho camera hành trình.
12. **Domain adaptation**: Train trên dữ liệu Việt Nam, test trên dữ liệu quốc tế (Vietnam → General) hoặc ngược lại.
13. **Quantization/Pruning**: INT8 quantization, structured pruning để deploy edge (Jetson Nano, Raspberry Pi).
14. **Active learning**: Human-in-the-loop gán nhãn mẫu khó/nhầm lẫn nhất để cải thiện lớp hiếm.

---

## 5. Kết luận tổng thể

- **Baseline YOLOv8n imgsz=1024** là cấu hình tốt nhất trong phạm vi thí nghiệm: mAP50-95 test cao nhất (0,762), small32 cao nhất (0,681), OOD khả quan (0,364), tốc độ chấp nhận được (7,5 ms/ảnh),params/FLOPs thấp.
- **YOLOv8n-P2** không cải thiện được so với baseline 1024 trên bất kỳ chỉ số nào, đồng thời chậm gấp 2×. Kết quả âm này cần báo cáo trung thực.
- **Gaussian Blur** và **Wise-IoU v3** cho cải thiện nhẹ trên test/small32 nhưng không đủ ý nghĩa thống kê; không khắc phục được sụt giảm lớn trên OOD motion blur.
- **Hạn chế chính** là số seed ít, khởi tạo P2 bất lợi, epoch ít, tập small32/OOD nhỏ → cần mở rộng thí nghiệm trước khi kết luận chắc chắn.

> **Lời khuyên cho báo cáo/nộp**: Trình bày kết quả âm của P2 một cách minh bạch, nêu rõ hạn chế, tránh overclaim. Baseline 1024 là điểm mốc (anchor) mạnh mẽ cho bài toán này.