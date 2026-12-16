from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = ("train", "val", "test")
DATA_YAML = PROJECT_ROOT / "configs" / "dataset.yaml"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed-data"
OUTPUT_DIR = PROJECT_ROOT / "results" / "eda" / "data-split-verify"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def perceptual_hash(image_path: Path) -> int:
    with Image.open(image_path) as source:
        gray = np.asarray(
            source.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
    low_frequency = cv2.dct(gray)[:8, :8]
    median = float(np.median(low_frequency.ravel()[1:]))
    result = 0
    for value in low_frequency.ravel():
        result = (result << 1) | int(value > median)
    return result


def load_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    if not label_path.is_file():
        return boxes
    text = label_path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return boxes
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            class_id = int(parts[0])
            values = [float(part) for part in parts[1:]]
        except ValueError:
            continue
        boxes.append((class_id, *values))
    return boxes


def find_image_path(split_root: Path, stem: str) -> Path | None:
    for ext in sorted(IMAGE_EXTENSIONS):
        candidate = split_root / "images" / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def build_image_cache() -> dict[str, dict[str, dict[str, Any]]]:
    cache: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in SPLIT_NAMES}
    total = 0
    for split_name in SPLIT_NAMES:
        image_dir = PROCESSED_ROOT / split_name / "images"
        if not image_dir.is_dir():
            continue
        for path in sorted(image_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            stem = path.stem
            entry: dict[str, Any] = {
                "image_path": path,
                "stem": stem,
                "split": split_name,
                "image_hash": sha256_file(path),
                "phash": None,
                "image_valid": False,
                "boxes": [],
                "label_path": PROCESSED_ROOT / split_name / "labels" / f"{stem}.txt",
                "label_readable": True,
                "label_unicode_ok": True,
                "label_empty_or_missing": True,
            }
            try:
                phash = perceptual_hash(path)
                entry["phash"] = phash
                with Image.open(path) as image:
                    image.verify()
                entry["image_valid"] = True
            except Exception:
                entry["image_valid"] = False
            label_path = entry["label_path"]
            if label_path.is_file():
                try:
                    label_path.read_text(encoding="utf-8")
                    entry["label_unicode_ok"] = True
                except UnicodeDecodeError:
                    entry["label_unicode_ok"] = False
                boxes = load_labels(label_path)
                entry["boxes"] = boxes
                entry["label_empty_or_missing"] = len(boxes) == 0 and label_path.stat().st_size > 0
            else:
                entry["label_readable"] = False
            cache[split_name][stem] = entry
            total += 1
            if total % 500 == 0:
                print(f"cached {total} images...", flush=True)
    print(f"cached {total} images total", flush=True)
    return cache


def count_images_labels(cache: dict[str, dict[str, dict[str, Any]]]) -> dict[str, dict[str, int]]:
    result = {}
    for split_name in SPLIT_NAMES:
        images = len(cache.get(split_name, {}))
        labels = sum(1 for entry in cache.get(split_name, {}).values() if not entry["label_empty_or_missing"] and entry["label_path"].is_file())
        result[split_name] = {"images": images, "labels": labels}
    return result


def check_duplicate_images(cache: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    hash_to_locations: dict[str, list[str]] = defaultdict(list)
    phash_to_members: dict[int, list[str]] = defaultdict(list)
    for split_name in SPLIT_NAMES:
        for stem, entry in cache.get(split_name, {}).items():
            hash_to_locations[entry["image_hash"]].append(f"{split_name}/{stem}")
            if entry["phash"] is not None:
                phash_to_members[entry["phash"]].append(f"{split_name}/{stem}")
    exact: list[dict[str, Any]] = []
    for image_hash, locations in hash_to_locations.items():
        splits = {loc.split("/")[0] for loc in locations}
        if len(splits) > 1:
            exact.append({"image_hash": image_hash, "locations": locations, "splits": sorted(splits)})
    near: list[dict[str, Any]] = []
    for phash, members in phash_to_members.items():
        splits = {loc.split("/")[0] for loc in members}
        if len(splits) > 1:
            near.append({"perceptual_hash": phash, "members": members, "splits": sorted(splits)})
    return {
        "exact_duplicate_images_across_splits": exact,
        "near_duplicate_images_across_splits": near,
        "exact_duplicate_count": len(exact),
        "near_duplicate_count": len(near),
    }


def check_bounding_box_leakage(cache: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    key_to_locations: dict[str, list[str]] = defaultdict(list)
    for split_name in SPLIT_NAMES:
        for stem, entry in cache.get(split_name, {}).items():
            for class_id, xc, yc, w, h in entry["boxes"]:
                key = f"{entry['image_hash']}|{class_id}|{xc:.6f}|{yc:.6f}|{w:.6f}|{h:.6f}"
                key_to_locations[key].append(f"{split_name}/{stem}")
    leakage: list[dict[str, Any]] = []
    for key, locations in key_to_locations.items():
        splits = {loc.split("/")[0] for loc in locations}
        if len(splits) > 1:
            parts = key.split("|")
            leakage.append(
                {
                    "image_hash": parts[0],
                    "class_id": int(parts[1]),
                    "x_center": float(parts[2]),
                    "y_center": float(parts[3]),
                    "width": float(parts[4]),
                    "height": float(parts[5]),
                    "locations": locations,
                    "splits": sorted(splits),
                }
            )
    return {
        "bounding_box_leakage_across_splits": leakage,
        "leakage_count": len(leakage),
    }


def check_class_ids_and_names() -> dict[str, Any]:
    with DATA_YAML.open(encoding="utf-8") as file:
        dataset_config = yaml.safe_load(file)
    names = dataset_config.get("names", {})
    class_ids = set(names.keys())
    expected_ids = set(range(52))
    name_list = [names[i] for i in range(52)] if all(i in names for i in range(52)) else []
    return {
        "dataset_class_count": len(names),
        "class_ids_contiguous_0_to_51": class_ids == expected_ids,
        "missing_class_ids": sorted(expected_ids - class_ids),
        "extra_class_ids": sorted(class_ids - expected_ids),
        "names_match_count_52": len(name_list) == 52,
        "class_names": name_list,
    }


def check_empty_classes_per_split(cache: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    all_class_ids = set(range(52))
    result = {}
    for split_name in SPLIT_NAMES:
        present_ids = set()
        for entry in cache.get(split_name, {}).values():
            for class_id, *_ in entry["boxes"]:
                present_ids.add(class_id)
        missing = sorted(all_class_ids - present_ids)
        result[split_name] = {
            "present_class_count": len(present_ids),
            "empty_class_ids": missing,
            "empty_class_count": len(missing),
        }
    return result


def check_integrity(cache: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    corrupted: list[dict[str, str]] = []
    unreadable: list[dict[str, str]] = []
    multi_label: list[dict[str, str]] = []
    unicode_issues: list[dict[str, str]] = []
    for split_name in SPLIT_NAMES:
        for stem, entry in cache.get(split_name, {}).items():
            if not entry["image_valid"]:
                corrupted.append({"split": split_name, "stem": stem, "image": str(entry["image_path"])})
            if not entry["label_unicode_ok"]:
                unicode_issues.append({"split": split_name, "stem": stem, "label": str(entry["label_path"])})
            if entry["label_empty_or_missing"]:
                unreadable.append({"split": split_name, "stem": stem, "label": str(entry["label_path"])})
    label_dir_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for split_name in SPLIT_NAMES:
        label_dir = PROCESSED_ROOT / split_name / "labels"
        if label_dir.is_dir():
            for path in label_dir.iterdir():
                if path.is_file() and path.suffix.lower() == ".txt":
                    label_dir_counts[split_name][path.stem] += 1
    for split_name in SPLIT_NAMES:
        for stem, count in label_dir_counts.get(split_name, {}).items():
            if count > 1:
                multi_label.append({"split": split_name, "stem": stem, "count": count})
    return {
        "corrupted_images": corrupted,
        "corrupted_image_count": len(corrupted),
        "unreadable_or_empty_nonempty_labels": unreadable,
        "unreadable_label_count": len(unreadable),
        "multi_label_stems": multi_label,
        "multi_label_stem_count": len(multi_label),
        "unicode_label_issues": unicode_issues,
        "unicode_label_issue_count": len(unicode_issues),
    }


def run_all_checks() -> dict[str, Any]:
    cache = build_image_cache()
    split_counts = count_images_labels(cache)
    total_images = sum(value["images"] for value in split_counts.values())
    total_labels = sum(value["labels"] for value in split_counts.values())

    class_check = check_class_ids_and_names()
    empty_class_check = check_empty_classes_per_split(cache)
    duplicate_check = check_duplicate_images(cache)
    leakage_check = check_bounding_box_leakage(cache)
    integrity_check = check_integrity(cache)

    passed = (
        total_images == total_labels
        and class_check["class_ids_contiguous_0_to_51"]
        and class_check["names_match_count_52"]
        and duplicate_check["exact_duplicate_count"] == 0
        and duplicate_check["near_duplicate_count"] == 0
        and leakage_check["leakage_count"] == 0
        and all(value["empty_class_count"] == 0 for value in empty_class_check.values())
        and integrity_check["corrupted_image_count"] == 0
        and integrity_check["unreadable_label_count"] == 0
        and integrity_check["multi_label_stem_count"] == 0
        and integrity_check["unicode_label_issue_count"] == 0
    )

    return {
        "project_root": str(PROJECT_ROOT),
        "dataset_yaml": str(DATA_YAML),
        "processed_root": str(PROCESSED_ROOT),
        "split_counts": split_counts,
        "total_images": total_images,
        "total_labels": total_labels,
        "images_equal_labels": total_images == total_labels,
        "class_ids_and_names": class_check,
        "empty_classes_per_split": empty_class_check,
        "duplicate_images": duplicate_check,
        "bounding_box_leakage": leakage_check,
        "integrity": integrity_check,
        "all_checks_passed": bool(passed),
    }


def write_results(results: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "split_verify_summary.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    rows: list[dict[str, Any]] = []
    for split_name, counts in results["split_counts"].items():
        rows.append(
            {
                "check": "split_counts",
                "split": split_name,
                "images": counts["images"],
                "labels": counts["labels"],
                "detail": f"{split_name}: {counts['images']} images, {counts['labels']} labels",
            }
        )
    rows.append(
        {
            "check": "class_ids_contiguous_0_to_51",
            "split": "",
            "images": "",
            "labels": "",
            "detail": str(results["class_ids_and_names"]["class_ids_contiguous_0_to_51"]),
        }
    )
    rows.append(
        {
            "check": "names_match_count_52",
            "split": "",
            "images": "",
            "labels": "",
            "detail": str(results["class_ids_and_names"]["names_match_count_52"]),
        }
    )
    rows.append(
        {
            "check": "exact_duplicate_images_across_splits",
            "split": "",
            "images": "",
            "labels": "",
            "detail": str(results["duplicate_images"]["exact_duplicate_count"]),
        }
    )
    rows.append(
        {
            "check": "near_duplicate_images_across_splits",
            "split": "",
            "images": "",
            "labels": "",
            "detail": str(results["duplicate_images"]["near_duplicate_count"]),
        }
    )
    rows.append(
        {
            "check": "bounding_box_leakage_across_splits",
            "split": "",
            "images": "",
            "labels": "",
            "detail": str(results["bounding_box_leakage"]["leakage_count"]),
        }
    )
    for split_name, info in results["empty_classes_per_split"].items():
        rows.append(
            {
                "check": "empty_class_ids",
                "split": split_name,
                "images": "",
                "labels": "",
                "detail": f"empty_count={info['empty_class_count']}, ids={info['empty_class_ids']}",
            }
        )
    rows.append(
        {
            "check": "corrupted_images",
            "split": "",
            "images": "",
            "labels": "",
            "detail": str(results["integrity"]["corrupted_image_count"]),
        }
    )
    rows.append(
        {
            "check": "unreadable_labels",
            "split": "",
            "images": "",
            "labels": "",
            "detail": str(results["integrity"]["unreadable_label_count"]),
        }
    )
    rows.append(
        {
            "check": "multi_label_stems",
            "split": "",
            "images": "",
            "labels": "",
            "detail": str(results["integrity"]["multi_label_stem_count"]),
        }
    )
    rows.append(
        {
            "check": "unicode_label_issues",
            "split": "",
            "images": "",
            "labels": "",
            "detail": str(results["integrity"]["unicode_label_issue_count"]),
        }
    )
    rows.append(
        {
            "check": "all_checks_passed",
            "split": "",
            "images": "",
            "labels": "",
            "detail": str(results["all_checks_passed"]),
        }
    )

    csv_path = OUTPUT_DIR / "split_verify_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["check", "split", "images", "labels", "detail"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    results = run_all_checks()
    write_results(results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
