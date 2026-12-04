# So sánh YOLOv8n 640 và YOLOv8n 1024

## Phạm vi và cấu hình

Đối chiếu hai lần huấn luyện cùng kiến trúc pretrained `yolov8n.pt`, 50 epoch, batch 16 và seed 0. Khác biệt cấu hình chính là độ phân giải ảnh huấn luyện: 640 và 1024.

| Mô hình | Run | `imgsz` | Thời gian huấn luyện |
|---|---|---:|---:|
| YOLOv8n baseline | `runs/detect/baseline_yolov8n` | 640 | 1.005 giây (16 phút 45 giây) |
| YOLOv8n 1024 | `runs/detect/baseline_yolov8n_1024` | 1024 | 2.192,57 giây (36 phút 33 giây) |

Hai log đánh giá đều chạy trên tập test gồm **477 ảnh, 1.289 đối tượng**. Số tham số được log ghi nhận là **3.145.100** cho mỗi mô hình.

## Kết quả trên tập test

| Chỉ số | YOLOv8n 640 | YOLOv8n 1024 | Chênh lệch (1024 - 640) |
|---|---:|---:|---:|
| Precision | 0,8794 | **0,9471** | **+0,0677** (+6,77 điểm %) |
| Recall | 0,9025 | **0,9093** | **+0,0068** (+0,68 điểm %) |
| mAP@0.50 | 0,9495 | **0,9654** | **+0,0159** (+1,59 điểm %) |
| mAP@0.50:0.95 | 0,7354 | **0,7586** | **+0,0232** (+2,32 điểm %) |

Các số liệu trên được lấy từ phần tổng kết cuối của log eval tương ứng. Thời gian inference được ghi trong hai log là 7,8 ms/ảnh (640) và 7,5 ms/ảnh (1024). Chênh lệch nhỏ này không đủ để kết luận mô hình 1024 chạy nhanh hơn; log không ghi rõ `imgsz` dùng khi eval và phép đo thời gian có thể dao động theo môi trường.

## Huấn luyện và phân tích

Theo `results.csv`, epoch có mAP@0.50:0.95 cao nhất trên validation:

| Mô hình | Epoch tốt nhất | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
|---|---:|---:|---:|---:|---:|
| YOLOv8n 640 | 49 | 0,9121 | 0,9254 | 0,9578 | 0,7140 |
| YOLOv8n 1024 | 46 | 0,9027 | 0,9707 | 0,9842 | 0,7598 |

Biểu đồ cho thấy loss train/validation giảm và các metric tăng trong quá trình học; hai run không có dấu hiệu suy giảm rõ rệt ở các epoch cuối. Trên test, 1024 tăng mạnh nhất ở precision; recall chỉ tăng nhẹ. Ma trận nhầm lẫn của cả hai chủ yếu tập trung trên đường chéo, nhưng vẫn có một số nhầm lẫn giữa lớp và dự đoán nền.

Các lớp hiếm vẫn là điểm yếu cần theo dõi: ví dụ `P.117*` có recall khoảng 0,40 ở cả hai mô hình, `B.8a` khoảng 0,40; một số lớp chỉ có 1–5 đối tượng trong test nên số đo theo lớp biến động mạnh. Vì vậy, cải thiện tổng thể không đồng nghĩa mọi lớp đều được cải thiện.

## Kết luận

**Nếu ưu tiên độ chính xác, YOLOv8n 1024 là lựa chọn tốt hơn trong hai run này**: cả bốn chỉ số test đều cao hơn, đặc biệt precision tăng 6,77 điểm phần trăm và mAP@0.50:0.95 tăng 2,32 điểm phần trăm. Đổi lại, thời gian huấn luyện tăng khoảng **2,18 lần** (thêm khoảng 19 phút 48 giây).

Nên chọn 1024 khi ưu tiên chất lượng phát hiện và tài nguyên huấn luyện cho phép. Nếu cần tối ưu thời gian huấn luyện hoặc triển khai, cần benchmark inference lại với cùng thiết lập độ phân giải, batch, thiết bị và số lần lặp trước khi quyết định. Kết quả hiện tại chỉ gồm một run cho mỗi cấu hình; nên chạy lặp và đánh giá thêm theo từng lớp, nhất là các lớp ít mẫu, trước khi kết luận về mức cải thiện ổn định.

## Tệp kết quả liên quan

- Huấn luyện 640: [biểu đồ](../runs/detect/baseline_yolov8n/results.png), [metrics CSV](../runs/detect/baseline_yolov8n/results.csv), [cấu hình](../runs/detect/baseline_yolov8n/args.yaml), [log](logs/model_yolov8n_baseline_log.txt).
- Huấn luyện 1024: [biểu đồ](../runs/detect/baseline_yolov8n_1024/results.png), [metrics CSV](../runs/detect/baseline_yolov8n_1024/results.csv), [cấu hình](../runs/detect/baseline_yolov8n_1024/args.yaml), [log](logs/model_yolov8n_1024_log.txt).
- Eval 640: [log](logs/eval_yolov8n_baseline_log.txt), [ma trận nhầm lẫn](../runs/eval/baseline_yolov8n_test/confusion_matrix_normalized.png).
- Eval 1024: [log](logs/eval_yolov8n_1024_log.txt), [ma trận nhầm lẫn](../runs/eval/baseline_yolov8n_1024_test/confusion_matrix_normalized.png).
