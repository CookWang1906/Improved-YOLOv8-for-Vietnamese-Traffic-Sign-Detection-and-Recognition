#!/usr/bin/env python3
"""
Evaluation Script for YOLOv8 Baseline Model on Test Set.
"""

from ultralytics import YOLO
import os

def main():
    print("=== ĐÁNH GIÁ MÔ HÌNH YOLOv8 BASELINE TRÊN TEST SET ===")

    # Path to trained baseline best weights
    weights_path = "results/runs/baseline_yolov8n/weights/best.pt"

    if not os.path.exists(weights_path):
        print(f"Không tìm thấy trọng số tại {weights_path}. Vui lòng huấn luyện baseline trước.")
        return

    model = YOLO(weights_path)

    # Validate/Test on test split defined in dataset.yaml
    metrics = model.val(
        data="configs/dataset.yaml",
        split="test",
        imgsz=640,
        batch=8,
        device="cpu"
    )

    print("=== KẾT QUẢ ĐÁNH GIÁ ===")
    print(f"mAP@50: {metrics.box.map50:.4f}")
    print(f"mAP@50:95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.p.mean():.4f}")
    print(f"Recall: {metrics.box.r.mean():.4f}")

if __name__ == "__main__":
    main()
