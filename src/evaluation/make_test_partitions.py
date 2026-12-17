import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

# ================= CẤU HÌNH TẬP TRUNG =================
# Sử dụng PROJECT_ROOT để làm việc cả local và Kaggle
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_IMG = PROJECT_ROOT / "data/processed-data/test/images"
TEST_LBL = PROJECT_ROOT / "data/processed-data/test/labels"
OUT_ROOT = PROJECT_ROOT / "data/eval-partitions"
CFG_PATH = PROJECT_ROOT / "configs/dataset.yaml"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SMALL32_MAX_PX = 32      # mọi bbox có w < 32px và h < 32px (pixel thật)
SMALL_RATIO = 0.015      # diện tích bbox chuẩn hóa < 1.5% diện tích ảnh
BLUR_KERNEL = 15         # motion blur ngang, kích thước kernel 15 px
# =======================================================


def parse_boxes(text: str) -> list[list[float]]:
    boxes: list[list[float]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 5:
            _, xc, yc, w, h = parts
            boxes.append([float(xc), float(yc), float(w), float(h)])
    return boxes


def reset_partition_dirs(part_dir: Path) -> None:
    for sub in ("images", "labels"):
        shutil.rmtree(part_dir / sub, ignore_errors=True)
        (part_dir / sub).mkdir(parents=True, exist_ok=True)


def write_dataset_yaml(base_cfg: dict, part_name: str) -> Path:
    cfg = dict(base_cfg)
    cfg["path"] = f"../data/eval-partitions/{part_name}"
    cfg["train"] = cfg["val"] = cfg["test"] = "images"
    out_yaml = PROJECT_ROOT / "configs" / f"dataset_{part_name}_test.yaml"
    out_yaml.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return out_yaml


def build_motion_blur_kernel(ksize: int) -> np.ndarray:
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0 / ksize
    return kernel


def main() -> None:
    if not TEST_IMG.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh test: {TEST_IMG}")
    if not CFG_PATH.is_file():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {CFG_PATH}")

    images = sorted(p for p in TEST_IMG.iterdir() if p.suffix.lower() in IMG_EXTS)
    print(f"Tổng số ảnh test: {len(images)}")

    small32_dir = OUT_ROOT / "small32"
    small_dir = OUT_ROOT / "small"
    ood_dir = OUT_ROOT / "ood"

    for d in (small32_dir, small_dir, ood_dir):
        reset_partition_dirs(d)

    blur_kernel = build_motion_blur_kernel(BLUR_KERNEL)
    n_small32 = 0
    n_small = 0
    n_ood = 0

    for img_path in images:
        lbl_path = TEST_LBL / f"{img_path.stem}.txt"
        has_lbl = lbl_path.is_file()
        label_text = lbl_path.read_text(encoding="utf-8") if has_lbl else ""
        boxes = parse_boxes(label_text)

        # Lấy kích thước ảnh (W, H) một lần dùng chung cho cả small32 và small
        with Image.open(img_path) as im:
            img_w, img_h = im.size

        # 1) Tập small32: mọi bbox đều < 32x32 px (theo pixel thật)
        if boxes and all(
            (b[2] * img_w) < SMALL32_MAX_PX and (b[3] * img_h) < SMALL32_MAX_PX
            for b in boxes
        ):
            shutil.copy2(img_path, small32_dir / "images" / img_path.name)
            if has_lbl:
                shutil.copy2(lbl_path, small32_dir / "labels" / lbl_path.name)
            n_small32 += 1

        # 2) Tập small: mọi bbox có diện tích chuẩn hóa < SMALL_RATIO
        if boxes and all((b[2] * b[3]) < SMALL_RATIO for b in boxes):
            shutil.copy2(img_path, small_dir / "images" / img_path.name)
            if has_lbl:
                (small_dir / "labels" / f"{img_path.stem}.txt").write_text(
                    label_text, encoding="utf-8"
                )
            n_small += 1

        # 3) Tập OOD: motion blur toàn bộ ảnh test, giữ nguyên nhãn
        bgr = cv2.imdecode(
            np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if bgr is None:
            raise ValueError(f"Không đọc được ảnh: {img_path}")
        blurred = cv2.filter2D(bgr, -1, blur_kernel)
        ok, encoded = cv2.imencode(img_path.suffix, blurred)
        if not ok:
            raise ValueError(f"Không mã hóa được ảnh: {img_path}")
        encoded.tofile(str(ood_dir / "images" / img_path.name))
        if has_lbl:
            shutil.copy2(lbl_path, ood_dir / "labels" / lbl_path.name)
        n_ood += 1

    if n_small == 0:
        raise RuntimeError("Tập 'small' rỗng, kiểm tra lại nhãn test hoặc SMALL_RATIO.")

    base_cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    counts = {
        "small32": n_small32,
        "small": n_small,
        "ood": n_ood,
    }

    for part_name, count in counts.items():
        yaml_file = write_dataset_yaml(base_cfg, part_name)
        print(f"[{part_name}] {count} ảnh -> YAML: {yaml_file.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()