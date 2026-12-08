"""Đánh giá trọng số YOLOv8 baseline trên tập test."""

import argparse
import os
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.dataset_config import resolved_dataset_yaml
DEFAULT_DATA = PROJECT_ROOT / "configs" / "dataset.yaml"
DEFAULT_WEIGHTS = (
    PROJECT_ROOT
    / "runs"
    / "detect"
    / "baseline_yolov8n"
    / "weights"
    / "best.pt"
)

def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Đường dẫn dataset YAML")
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="Đường dẫn checkpoint; mặc định dùng best.pt của baseline",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Kích thước ảnh khi đánh giá")
    args = parser.parse_args()

    data_path = project_path(args.data).resolve()
    weights_path = project_path(args.weights).resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dataset YAML: {data_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy trọng số: {weights_path}. "
            "Hãy train baseline trước hoặc truyền đúng đường dẫn bằng --weights."
        )
    if args.imgsz <= 0:
        parser.error("--imgsz must be a positive integer")

    device = 0 if torch.cuda.is_available() else "cpu"
    workers = 0 if os.name == "nt" else 8

    print("\n=== ĐÁNH GIÁ YOLOv8 BASELINE TRÊN TẬP TEST ===")
    print(f"Trọng số: {weights_path}")
    print(f"Dataset: {data_path}")
    print(f"Thiết bị: {'CUDA:0' if device == 0 else 'CPU'}")

    model = YOLO(str(weights_path))
    with resolved_dataset_yaml(data_path) as resolved_data_path:
        metrics = model.val(
            data=str(resolved_data_path),
            split="test",
            imgsz=args.imgsz,
            batch=8,
            device=device,
            workers=workers,
            project=str(PROJECT_ROOT / "runs" / "eval"),
            name=f"{weights_path.parent.parent.name}_test",
        )

    print("\n=== KẾT QUẢ TEST ===")
    print(f"mAP@50: {metrics.box.map50:.4f}")
    print(f"mAP@50:95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
