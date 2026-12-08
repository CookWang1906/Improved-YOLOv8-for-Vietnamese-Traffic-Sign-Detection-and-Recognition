"""Huấn luyện YOLOv8n baseline cho bài toán nhận diện biển báo giao thông."""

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
RUNS_DIR = PROJECT_ROOT / "runs" / "detect"

def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Đường dẫn dataset YAML")
    args = parser.parse_args()

    data_path = project_path(args.data).resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dataset YAML: {data_path}")

    device = 0 if torch.cuda.is_available() else "cpu"
    batch_size = -1 if device == 0 else 8
    workers = 0 if os.name == "nt" else 8

    pretrained_weights = PROJECT_ROOT / "yolov8n.pt"
    model_source = str(pretrained_weights) if pretrained_weights.is_file() else "yolov8n.pt"

    print("\n=== BẮT ĐẦU HUẤN LUYỆN YOLOv8n BASELINE ===")
    print(f"Dataset: {data_path}")
    print(f"Thiết bị: {'CUDA:0 (batch tự động)' if device == 0 else 'CPU (batch=8)'}")

    model = YOLO(model_source)
    with resolved_dataset_yaml(data_path) as resolved_data_path:
        model.train(
            data=str(resolved_data_path),
            epochs=50,
            imgsz=640,
            batch=batch_size,
            device=device,
            workers=workers,
            optimizer="AdamW",
            lr0=0.01,
            project=str(RUNS_DIR),
            name="baseline_yolov8n",
            save=True,
            verbose=True,
        )

    run_dir = Path(model.trainer.save_dir).resolve()
    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Huấn luyện xong nhưng không tìm thấy best.pt: {best_weights}")

    print("\n=== HUẤN LUYỆN BASELINE HOÀN TẤT ===")
    print(f"Thư mục run: {run_dir}")
    print(f"Best weights: {best_weights}")


if __name__ == "__main__":
    main()
