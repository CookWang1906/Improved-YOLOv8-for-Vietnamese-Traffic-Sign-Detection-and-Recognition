#!/usr/bin/env python3
"""
Baseline YOLOv8n Training Script for Vietnamese Traffic Sign Detection.
Running on CPU environment with Python 3.12.7.
"""

from ultralytics import YOLO
import os

def main():
    # Ensure results directory exists
    os.makedirs("results/logs", exist_ok=True)

    print("=== BẮT ĐẦU HUẤN LUYỆN YOLOv8n BASELINE ===")

    # Load YOLOv8n pretrained model
    model = YOLO("yolov8n.pt")

    # Train the model on CPU with dataset configuration
    # Note: Using batch=8 and imgsz=640 optimized for CPU training environment
    results = model.train(
        data="configs/dataset.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        device="cpu",
        optimizer="AdamW",
        lr0=0.01,
        project="results/runs",
        name="baseline_yolov8n",
        save=True,
        verbose=True
    )

    print("=== HOÀN TẤT HUẤN LUYỆN BASELINE ===")
    print("Kết quả lưu tại: results/runs/baseline_yolov8n")

if __name__ == "__main__":
    main()
