"""Train the YOLOv8n-P2 model from the project's baseline checkpoint."""

import argparse
import os
import sys
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.augmentations import BlurAugmentationTrainerMixin
from src.training.dataset_config import resolved_dataset_yaml
from src.training.run_manifest import write_run_manifest
from src.training.wise_iou import WiseIoUV3DetectionTrainer


class BlurP2DetectionTrainer(BlurAugmentationTrainerMixin, DetectionTrainer):
    pass


class BlurWiseIoUP2DetectionTrainer(BlurAugmentationTrainerMixin, WiseIoUV3DetectionTrainer):
    pass


DEFAULT_DATA = PROJECT_ROOT / "configs" / "dataset.yaml"
MODEL_CONFIG = PROJECT_ROOT / "configs" / "yolov8n-p2.yaml"
DEFAULT_WEIGHTS = (
    PROJECT_ROOT
    / "runs"
    / "detect"
    / "baseline_yolov8n"
    / "weights"
    / "best.pt"
)
RUNS_DIR = PROJECT_ROOT / "runs" / "detect"


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def select_trainer(*, blur: bool, wise_iou: bool):
    if blur and wise_iou:
        return BlurWiseIoUP2DetectionTrainer
    if blur:
        return BlurP2DetectionTrainer
    if wise_iou:
        return WiseIoUV3DetectionTrainer
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Dataset YAML path")
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="Local baseline checkpoint used to initialize matching layers",
    )
    parser.add_argument("--imgsz", type=int, default=1024, help="Training image size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument(
        "--device",
        default=None,
        help="Training device (for example: cpu, 0); defaults to CUDA when available",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducible runs")
    parser.add_argument("--blur", action="store_true", help="Enable random Gaussian blur augmentation")
    parser.add_argument("--wise-iou", action="store_true", help="Use Wise-IoU v3 box regression loss")
    args = parser.parse_args()

    data_path = project_path(args.data).resolve()
    weights_path = project_path(args.weights).resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
    if not MODEL_CONFIG.is_file():
        raise FileNotFoundError(f"P2 model config not found: {MODEL_CONFIG}")
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Baseline checkpoint not found: {weights_path}. "
            "Train the baseline first or provide a local checkpoint with --weights."
        )
    if args.imgsz <= 0:
        parser.error("--imgsz must be a positive integer")
    if args.epochs <= 0:
        parser.error("--epochs must be a positive integer")
    if args.batch == 0 or args.batch < -1:
        parser.error("--batch must be a positive integer or -1 for automatic sizing")

    device = args.device
    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"
    workers = 0 if os.name == "nt" else 8
    variant = "p2"
    if args.blur:
        variant += "_blur"
    if args.wise_iou:
        variant += "_wiou_v3"
    run_name = f"yolov8n_{variant}_{args.imgsz}_seed{args.seed}"
    trainer = select_trainer(blur=args.blur, wise_iou=args.wise_iou)

    hyperparameters = {
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "optimizer": "AdamW",
        "lr0": 0.01,
        "seed": args.seed,
        "device": device,
        "workers": workers,
        "blur": args.blur,
        "wise_iou": args.wise_iou,
    }

    print("\n=== BẮT ĐẦU HUẤN LUYỆN YOLOv8n-P2 ===")
    print(f"Config của mô hình: {MODEL_CONFIG}")
    print(f"Baseline checkpoint: {weights_path}")
    print(f"Dataset: {data_path}")
    print(f"Thiết bị: {device}")
    print(f"Ablation: {variant}")
    print(f"Seed: {args.seed}")

    model = YOLO(str(MODEL_CONFIG))
    model.load(str(weights_path))
    with resolved_dataset_yaml(data_path) as resolved_data_path:
        model.train(
            data=str(resolved_data_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            workers=workers,
            optimizer="AdamW",
            lr0=0.01,
            project=str(RUNS_DIR),
            name=run_name,
            seed=args.seed,
            deterministic=True,
            save=True,
            verbose=True,
            trainer=trainer,
        )

    run_dir = Path(model.trainer.save_dir).resolve()
    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Huấn luyện xong nhưng không tìm thấy best.pt: {best_weights}")

    manifest_path = write_run_manifest(
        run_dir,
        seed=args.seed,
        hyperparameters=hyperparameters,
        device=str(device),
        checkpoint_path=best_weights,
        dataset_yaml_path=data_path,
        processed_root=PROJECT_ROOT / "data" / "processed-data",
        repo_root=PROJECT_ROOT,
    )

    print("\n=== HUẤN LUYỆN BASELINE HOÀN TẤT ===")
    print(f"Thư mục run: {run_dir}")
    print(f"Best weights: {best_weights}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
