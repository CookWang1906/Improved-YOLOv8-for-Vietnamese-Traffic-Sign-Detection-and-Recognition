import sys
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
import src.training.wise_iou  # noqa: F401  (cần cho checkpoint Wise-IoU)

DATA = PROJECT_ROOT / "configs" / "dataset.yaml"
RUNS = [
    ("baseline_yolov8n_640_adamw", 640),
    ("baseline_yolov8n_1024_adamw", 1024),
    ("yolov8n_p2_1024_seed0", 1024), ("yolov8n_p2_1024_seed1", 1024), ("yolov8n_p2_1024_seed2", 1024),
    ("yolov8n_p2_blur_1024_seed0", 1024), ("yolov8n_p2_blur_1024_seed1", 1024), ("yolov8n_p2_blur_1024_seed2", 1024),
    ("yolov8n_p2_wiou_v3_1024_seed0", 1024), ("yolov8n_p2_wiou_v3_1024_seed1", 1024), ("yolov8n_p2_wiou_v3_1024_seed2", 1024),
]

for name, imgsz in RUNS:
    weights = PROJECT_ROOT / "runs" / "detect" / name / "weights" / "best.pt"
    if not weights.is_file():
        print("THIẾU:", name)
        continue
    m = YOLO(str(weights)).val(
        data=str(DATA), split="test", imgsz=imgsz, batch=8, device=0,
        project=str(PROJECT_ROOT / "runs" / "eval"), name=f"{name}_test",
    )
    print(f"{name}: mAP50={m.box.map50:.4f} mAP50-95={m.box.map:.4f} P={m.box.mp:.4f} R={m.box.mr:.4f}")