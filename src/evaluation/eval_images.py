import sys
from pathlib import Path
import pandas as pd
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
import src.training.wise_iou  # noqa: F401  (cần để load checkpoint Wise-IoU)
from src.training.dataset_config import resolved_dataset_yaml

# (tên hiển thị, tên thư mục run, imgsz)
RUNS = [
    ("Exp1_baseline640",   "baseline_yolov8n_640_adamw",       640),
    ("Exp2_baseline1024",  "baseline_yolov8n_1024_adamw",      1024),
    ("Exp3_p2_seed0",      "yolov8n_p2_1024_seed0",            1024),
    ("Exp3_p2_seed1",      "yolov8n_p2_1024_seed1",            1024),
    ("Exp3_p2_seed2",      "yolov8n_p2_1024_seed2",            1024),
    ("Exp4_blur_seed0",    "yolov8n_p2_blur_1024_seed0",       1024),
    ("Exp4_blur_seed1",    "yolov8n_p2_blur_1024_seed1",       1024),
    ("Exp4_blur_seed2",    "yolov8n_p2_blur_1024_seed2",       1024),
    ("Exp5_wiou_seed0",    "yolov8n_p2_wiou_v3_1024_seed0",    1024),
    ("Exp5_wiou_seed1",    "yolov8n_p2_wiou_v3_1024_seed1",    1024),
    ("Exp5_wiou_seed2",    "yolov8n_p2_wiou_v3_1024_seed2",    1024),
]

SETS = {
    "test":    PROJECT_ROOT / "configs/dataset.yaml",
    "small":   PROJECT_ROOT / "configs/dataset_small_test.yaml",
    "small32": PROJECT_ROOT / "configs/dataset_small32_test.yaml",
    "ood":     PROJECT_ROOT / "configs/dataset_ood_test.yaml",
}

rows = []
for exp, run, imgsz in RUNS:
    weights = PROJECT_ROOT / "runs/detect" / run / "weights/best.pt"
    if not weights.is_file():
        print("THIẾU:", exp, weights)
        continue
    model = YOLO(str(weights))
    for set_name, data in SETS.items():
        if not data.is_file():
            print("THIẾU DATASET:", data)
            continue
        with resolved_dataset_yaml(data) as resolved:
            m = model.val(
                data=str(resolved), split="test", imgsz=imgsz, batch=8, device=0,
                project=str(PROJECT_ROOT / "runs/eval"), name=f"{run}_{set_name}", verbose=False,
            )
        rows.append({
            "exp": exp, "set": set_name, "imgsz": imgsz,
            "precision": round(m.box.mp, 4), "recall": round(m.box.mr, 4),
            "mAP50": round(m.box.map50, 4), "mAP50-95": round(m.box.map, 4),
        })

df = pd.DataFrame(rows)
df.to_csv(PROJECT_ROOT / "runs/eval/summary_all_runs_all_sets.csv", index=False)
print(df.to_string(index=False))