#!/usr/bin/env python3
"""
Kiểm tra khởi tạo mô hình YOLOv8n và tự động dọn dẹp tệp trọng số tạm sau khi chạy.
"""

from ultralytics import YOLO
import os
import tempfile

def main():
    original_directory = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="yolov8-smoke-") as temporary_directory:
        try:
            os.chdir(temporary_directory)
            print("Đang kiểm tra khởi tạo mô hình YOLOv8n...")
            model = YOLO("yolov8n.pt")
            print("Khởi tạo mô hình thành công!")
            print(model)
        finally:
            os.chdir(original_directory)

if __name__ == "__main__":
    main()
