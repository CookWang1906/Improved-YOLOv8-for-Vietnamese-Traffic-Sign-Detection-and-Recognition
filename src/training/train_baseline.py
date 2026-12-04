"""
Huấn luyện mô hình YOLOv8n Baseline cho bài toán nhận diện biển báo giao thông.
Hỗ trợ tự động nhận diện thiết bị (GPU hoặc CPU) và lưu kết quả vào thư mục results/runs/.
"""

from ultralytics import YOLO
import os
import torch

def main():
    # Đảm bảo thư mục lưu log tồn tại
    os.makedirs("results/logs", exist_ok=True)

    print("=== BẮT ĐẦU HUẤN LUYỆN YOLOv8n BASELINE ===")

    # Tự động chọn thiết bị: dùng GPU (0) nếu có, ngược lại dùng CPU
    device_to_use = 0 if torch.cuda.is_available() else "cpu"
    print(f"Thiết bị đang sử dụng cho huấn luyện: {'GPU (CUDA)' if device_to_use == 0 else 'CPU'}")

    # Tải mô hình YOLOv8n pre-trained gốc
    model = YOLO("yolov8n.pt")

    # Thiết lập batch size tự động: dùng 16 cho GPU và 8 cho CPU
    batch_size = 16 if device_to_use == 0 else 8

    # Tiến hành huấn luyện và lưu kết quả vào thư mục results/runs/
    results = model.train(
        data="configs/dataset.yaml",
        epochs=50,
        imgsz=640,
        batch=batch_size,
        device=device_to_use,
        optimizer="AdamW",
        lr0=0.01,
        project="results/runs",
        name="baseline_yolov8n",
        save=True,
        verbose=True
    )

    print("=== HOÀN TẤT HUẤN LUYỆN BASELINE ===")
    print("Kết quả và trọng số đã được lưu tại: results/runs/baseline_yolov8n")

if __name__ == "__main__":
    main()
