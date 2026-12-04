#!/usr/bin/env python3
"""
Kiểm tra khởi tạo mô hình YOLOv8n và tự động dọn dẹp tệp trọng số tạm sau khi chạy.
"""

from ultralytics import YOLO
import os

def main():
    # Khai báo đường dẫn tệp trọng số tạm thời tải về khi kiểm thử
    weight_file = "yolov8n.pt"

    print("Đang kiểm tra khởi tạo mô hình YOLOv8n...")
    model = YOLO(weight_file)
    print("Khởi tạo mô hình thành công!")
    print(model)

    # Tự động xóa tệp trọng số tạm sau khi kiểm tra xong để giải phóng dung lượng
    if os.path.exists(weight_file):
        os.remove(weight_file)
        print(f"Đã tự động xóa tệp tạm: {weight_file}")

if __name__ == "__main__":
    main()
