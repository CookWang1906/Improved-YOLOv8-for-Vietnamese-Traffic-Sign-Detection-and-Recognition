from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = ("train", "val", "test")
REPORT_FIELDS = [
    "stem",
    "image_file",
    "label_file",
    "status",
    "reason",
    "blur_score",
    "split_group",
    "split",
]

@dataclass(frozen=True)
class EDAResults:
    matched_stems: frozenset[str]
    label_problems: dict[str, tuple[str, ...]]
    classes: tuple[str, ...]
    class_distribution: dict[int, int]
    check_summary: dict[str, Any]
    statistics_summary: dict[str, Any]
    classes_file: Path

@dataclass
class SampleDecision:
    stem: str
    image_path: Path | None
    label_path: Path | None
    status: str = "keep"
    reason: str = "eligible"
    image_sha256: str = ""
    label_sha256: str = ""
    blur_score: float | None = None
    empty_label: bool = False
    split_group: str = ""
    split: str = ""

def load_eda_results(
    eda_check_dir: Path,
    eda_statistics_dir: Path,
    raw_data_root: Path,
) -> EDAResults:
    check_summary_path = eda_check_dir / "check_summary.json"
    matched_stems_path = eda_check_dir / "matched_stems.txt"
    check_classes_path = eda_check_dir / "classes.txt"
    statistics_summary_path = eda_statistics_dir / "dataset_summary.json"
    statistics_classes_path = eda_statistics_dir / "classes.txt"
    class_distribution_path = eda_statistics_dir / "class_distribution.csv"
    required_paths = (
        check_summary_path,
        matched_stems_path,
        check_classes_path,
        statistics_summary_path,
        statistics_classes_path,
        class_distribution_path,
    )
    missing_paths = [path for path in required_paths if not path.is_file()]
    if missing_paths:
        missing = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Thiếu kết quả EDA cần thiết; hãy chạy lại EDA: {missing}")

    check_summary = json.loads(check_summary_path.read_text(encoding="utf-8"))
    statistics_summary = json.loads(statistics_summary_path.read_text(encoding="utf-8"))
    result_root = Path(statistics_summary["raw_data_root"]).resolve()
    if result_root != raw_data_root.resolve():
        raise ValueError(
            f"Kết quả EDA thuộc dữ liệu khác: {result_root}; dữ liệu hiện tại: {raw_data_root}"
        )

    classes = tuple(
        line.strip()
        for line in check_classes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    statistics_classes = tuple(
        line.strip()
        for line in statistics_classes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    raw_classes_path = raw_data_root / "classes.txt"
    raw_classes = tuple(
        line.strip()
        for line in raw_classes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if not classes or classes != statistics_classes or classes != raw_classes:
        raise ValueError("Danh sách class trong EDA không khớp dữ liệu gốc.")

    with class_distribution_path.open(encoding="utf-8-sig", newline="") as file:
        class_rows = list(csv.DictReader(file))
    class_distribution: dict[int, int] = {}
    for row in class_rows:
        class_id = int(row["class_id"])
        if class_id in class_distribution:
            raise ValueError(f"Class ID bị trùng trong EDA: {class_id}")
        if not 0 <= class_id < len(classes) or row["class_name"] != classes[class_id]:
            raise ValueError(f"Phân bố class không khớp classes.txt tại ID {class_id}.")
        class_distribution[class_id] = int(row["object_count"])
    if set(class_distribution) != set(range(len(classes))):
        raise ValueError("Phân bố class trong EDA không đầy đủ hoặc không liên tục.")
    if sum(class_distribution.values()) != statistics_summary.get("object_count"):
        raise ValueError("Tổng số đối tượng trong phân bố class không khớp EDA.")

    matched_lines = [
        line.strip()
        for line in matched_stems_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    matched_stems = frozenset(matched_lines)
    if len(matched_stems) != len(matched_lines):
        raise ValueError("matched_stems.txt có tên mẫu bị trùng.")
    if len(matched_stems) != check_summary.get("matched_count"):
        raise ValueError("matched_stems.txt không khớp check_summary.json; hãy chạy lại EDA.")

    problems_path = eda_check_dir / "label_problems.csv"
    label_problems: dict[str, list[str]] = defaultdict(list)
    if problems_path.is_file():
        with problems_path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                stem = Path(row["file"]).stem.casefold()
                problem = row.get("problems", "").strip()
                if problem:
                    label_problems[stem].append(problem)

    expected_image_count = statistics_summary.get("image_count")
    expected_label_count = statistics_summary.get("label_file_count")
    if expected_image_count != check_summary.get("image_count"):
        raise ValueError("Số ảnh trong hai kết quả EDA không khớp.")
    if expected_label_count != check_summary.get("label_count"):
        raise ValueError("Số nhãn trong hai kết quả EDA không khớp.")

    return EDAResults(
        matched_stems=matched_stems,
        label_problems={key: tuple(value) for key, value in label_problems.items()},
        classes=classes,
        class_distribution=class_distribution,
        check_summary=check_summary,
        statistics_summary=statistics_summary,
        classes_file=check_classes_path,
    )

def calculate_blur_score(image_path: Path, max_side: int = 512) -> float:
    """Return Laplacian variance; lower values indicate less image detail."""
    with Image.open(image_path) as source:
        image = source.convert("L")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        gray = np.asarray(image, dtype=np.uint8)

    if min(gray.shape) < 3:
        raise ValueError(f"Ảnh quá nhỏ để đo độ nét: {image_path}")
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def _perceptual_hash(image_path: Path) -> int:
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

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def _add_reason(decision: SampleDecision, reason: str, exclude: bool = False) -> None:
    if decision.reason == "eligible":
        decision.reason = reason
    elif reason not in decision.reason.split(";"):
        decision.reason = f"{decision.reason};{reason}"
    if exclude:
        decision.status = "exclude"

def analyze_dataset(
    image_dir: Path,
    label_dir: Path,
    eda_results: EDAResults,
    blur_threshold: float,
    exclude_empty_labels: bool = True,
) -> list[SampleDecision]:
    if not math.isfinite(blur_threshold) or blur_threshold < 0:
        raise ValueError("Ngưỡng độ mờ phải là số hữu hạn không âm.")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {image_dir}")
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục nhãn: {label_dir}")

    image_groups: dict[str, list[Path]] = defaultdict(list)
    label_groups: dict[str, list[Path]] = defaultdict(list)
    for path in image_dir.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_groups[path.stem].append(path)
    for path in label_dir.glob("*.txt"):
        if path.is_file():
            label_groups[path.stem].append(path)

    decisions: list[SampleDecision] = []
    paired_decisions: list[SampleDecision] = []
    for stem in sorted(set(image_groups) | set(label_groups)):
        images = sorted(image_groups.get(stem, []), key=lambda path: path.name.casefold())
        labels = sorted(label_groups.get(stem, []), key=lambda path: path.name.casefold())

        if stem not in eda_results.matched_stems:
            if images and not labels:
                decisions.extend(
                    SampleDecision(stem, image, None, status="exclude", reason="missing_label")
                    for image in images
                )
            elif labels and not images:
                decisions.extend(
                    SampleDecision(stem, None, label, status="exclude", reason="missing_image")
                    for label in labels
                )
            else:
                decisions.append(
                    SampleDecision(
                        stem,
                        images[0] if images else None,
                        labels[0] if labels else None,
                        status="exclude",
                        reason="not_in_eda_matched_list",
                    )
                )
            continue

        if len(images) != 1 or len(labels) != 1:
            decisions.append(
                SampleDecision(
                    stem,
                    images[0] if images else None,
                    labels[0] if labels else None,
                    status="exclude",
                    reason="ambiguous_eda_pair",
                )
            )
            continue

        decision = SampleDecision(stem, images[0], labels[0])
        problems = eda_results.label_problems.get(labels[0].stem.casefold(), ())
        empty_label = labels[0].stat().st_size == 0 or (
            problems and all("rỗng" in problem.casefold() for problem in problems)
        )
        decision.empty_label = bool(empty_label)
        if problems and not empty_label:
            _add_reason(decision, "eda_label_problem", exclude=True)
        if decision.empty_label:
            if exclude_empty_labels:
                _add_reason(decision, "empty_label", exclude=True)
            else:
                _add_reason(decision, "empty_label_kept")
        paired_decisions.append(decision)
        decisions.append(decision)

    actual_matched_stems = set(image_groups) & set(label_groups)
    if actual_matched_stems != eda_results.matched_stems:
        missing_eda_stems = eda_results.matched_stems - actual_matched_stems
        new_matched_stems = actual_matched_stems - eda_results.matched_stems
        raise ValueError(
            "Kết quả EDA không còn khớp dữ liệu hiện tại; "
            f"thiếu mẫu: {', '.join(sorted(missing_eda_stems)[:10]) or 'không có'}; "
            f"mẫu mới: {', '.join(sorted(new_matched_stems)[:10]) or 'không có'}. "
            "Hãy chạy lại EDA."
        )

    for decision in paired_decisions:
        if decision.status != "keep":
            continue
        if decision.image_path is None or decision.label_path is None:
            raise RuntimeError(f"Mẫu ghép cặp không có đủ ảnh và nhãn: {decision.stem}")
        try:
            decision.image_sha256 = _sha256(decision.image_path)
            decision.label_sha256 = _sha256(decision.label_path)
            decision.blur_score = calculate_blur_score(decision.image_path)
        except (OSError, ValueError):
            _add_reason(decision, "unreadable_image_or_label", exclude=True)
            continue
        if decision.blur_score < blur_threshold:
            _add_reason(decision, "blurry_image", exclude=True)

    duplicate_groups: dict[str, list[SampleDecision]] = defaultdict(list)
    for decision in paired_decisions:
        if decision.status == "keep" and decision.image_sha256:
            duplicate_groups[decision.image_sha256].append(decision)
    for duplicate_group in duplicate_groups.values():
        if len(duplicate_group) < 2:
            continue
        duplicate_group.sort(key=lambda decision: decision.stem.casefold())
        label_hashes = {decision.label_sha256 for decision in duplicate_group}
        if len(label_hashes) == 1:
            for duplicate in duplicate_group[1:]:
                _add_reason(duplicate, "duplicate_image", exclude=True)
        else:
            for duplicate in duplicate_group:
                _add_reason(duplicate, "duplicate_image_conflicting_labels", exclude=True)

    for decision in paired_decisions:
        if decision.status == "keep" and decision.reason == "eligible":
            decision.reason = "kept"
    return decisions

def assign_splits(
    decisions: list[SampleDecision],
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    near_duplicate_threshold: int = 4,
) -> dict[str, int]:
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(not math.isfinite(ratio) or ratio <= 0 for ratio in ratios):
        raise ValueError("Tất cả tỷ lệ chia tập phải là số hữu hạn dương.")
    if not math.isclose(sum(ratios), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Tổng tỷ lệ train/val/test phải bằng 1.")
    if near_duplicate_threshold < 0:
        raise ValueError("Ngưỡng Hamming của ảnh gần trùng không được âm.")

    kept = [decision for decision in decisions if decision.status == "keep"]
    if not kept:
        raise ValueError("Không còn mẫu hợp lệ để chia tập.")
    if any(decision.image_path is None for decision in kept):
        raise RuntimeError("Mẫu được giữ lại nhưng không có ảnh để chia nhóm.")

    hashes = [_perceptual_hash(decision.image_path) for decision in kept]
    parents = list(range(len(kept)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    for first in range(len(hashes)):
        for second in range(first + 1, len(hashes)):
            if (hashes[first] ^ hashes[second]).bit_count() <= near_duplicate_threshold:
                union(first, second)

    grouped_samples: dict[int, list[SampleDecision]] = defaultdict(list)
    for index, decision in enumerate(kept):
        grouped_samples[find(index)].append(decision)
    groups = list(grouped_samples.values())
    for group in groups:
        group_id = min(decision.stem for decision in group)
        for decision in group:
            decision.split_group = group_id

    total = len(kept)
    exact_targets = [total * ratio for ratio in ratios]
    targets = [math.floor(value) for value in exact_targets]
    for index in sorted(
        range(len(ratios)),
        key=lambda item: exact_targets[item] - targets[item],
        reverse=True,
    )[: total - sum(targets)]:
        targets[index] += 1

    rng = random.Random(seed)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    current_counts = [0, 0, 0]
    for group in groups:
        group_size = len(group)

        def score(split_index: int) -> float:
            projected = current_counts.copy()
            projected[split_index] += group_size
            return sum(
                ((projected[index] - targets[index]) / max(targets[index], 1)) ** 2
                for index in range(3)
            )

        selected_split = min(range(3), key=score)
        current_counts[selected_split] += group_size
        for decision in group:
            decision.split = SPLIT_NAMES[selected_split]

    return dict(zip(SPLIT_NAMES, current_counts))

def summarize_decisions(decisions: list[SampleDecision]) -> dict[str, Any]:
    excluded_reasons: Counter[str] = Counter()
    for decision in decisions:
        if decision.status == "exclude":
            excluded_reasons.update(decision.reason.split(";"))

    split_counts = Counter(
        decision.split for decision in decisions if decision.status == "keep"
    )
    split_group_count = len(
        {
            decision.split_group
            for decision in decisions
            if decision.status == "keep" and decision.split_group
        }
    )
    return {
        "total_records": len(decisions),
        "kept_samples": sum(decision.status == "keep" for decision in decisions),
        "excluded_records": sum(decision.status == "exclude" for decision in decisions),
        "excluded_by_reason": dict(sorted(excluded_reasons.items())),
        "split_counts": {name: split_counts.get(name, 0) for name in SPLIT_NAMES},
        "split_group_count": split_group_count,
    }

def write_review_report(decisions: list[SampleDecision], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        for decision in decisions:
            writer.writerow(
                {
                    "stem": decision.stem,
                    "image_file": decision.image_path.name if decision.image_path else "",
                    "label_file": decision.label_path.name if decision.label_path else "",
                    "status": decision.status,
                    "reason": decision.reason,
                    "blur_score": decision.blur_score,
                    "split_group": decision.split_group,
                    "split": decision.split,
                }
            )

def create_split_dataset(
    decisions: list[SampleDecision],
    eda_results: EDAResults,
    output_dir: Path,
    dataset_yaml_path: Path,
    blur_threshold: float,
    exclude_empty_labels: bool,
    random_seed: int,
    split_ratios: tuple[float, float, float],
    near_duplicate_threshold: int,
) -> dict[str, Any]:
    if not eda_results.classes:
        raise ValueError("Kết quả EDA không có class để tạo cấu hình dataset.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Thư mục dữ liệu đích không rỗng: {output_dir}")
    if any(
        decision.status == "keep" and decision.split not in SPLIT_NAMES
        for decision in decisions
    ):
        raise ValueError("Có mẫu chưa được gán train/val/test.")

    for split_name in SPLIT_NAMES:
        (output_dir / split_name / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split_name / "labels").mkdir(parents=True, exist_ok=True)

    for decision in decisions:
        if decision.status != "keep":
            continue
        if decision.image_path is None or decision.label_path is None:
            raise RuntimeError(f"Mẫu được giữ lại nhưng thiếu ảnh hoặc nhãn: {decision.stem}")
        split_root = output_dir / decision.split
        shutil.copy2(decision.image_path, split_root / "images" / decision.image_path.name)
        shutil.copy2(decision.label_path, split_root / "labels" / decision.label_path.name)

    classes_text = "\n".join(eda_results.classes) + "\n"
    (output_dir / "classes.txt").write_text(classes_text, encoding="utf-8")
    write_review_report(decisions, output_dir / "preparation_manifest.csv")

    split_counts = {
        name: sum(
            decision.status == "keep" and decision.split == name
            for decision in decisions
        )
        for name in SPLIT_NAMES
    }
    for split_name, expected_count in split_counts.items():
        image_count = len(list((output_dir / split_name / "images").iterdir()))
        label_count = len(list((output_dir / split_name / "labels").glob("*.txt")))
        if image_count != expected_count or label_count != expected_count:
            raise RuntimeError(
                f"Số ảnh/nhãn trong {split_name} không khớp manifest: "
                f"{image_count}/{label_count} so với {expected_count}."
            )

    dataset_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    data_path = os.path.relpath(output_dir.resolve(), dataset_yaml_path.parent.resolve())
    dataset_config = {
        "path": data_path.replace(os.sep, "/"),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {class_id: name for class_id, name in enumerate(eda_results.classes)},
    }
    temporary_yaml_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dataset_yaml_path.parent,
            suffix=".yaml.tmp",
            delete=False,
        ) as temporary_yaml:
            temporary_yaml_path = Path(temporary_yaml.name)
            yaml.safe_dump(
                dataset_config,
                temporary_yaml,
                sort_keys=False,
                allow_unicode=True,
            )
        os.replace(temporary_yaml_path, dataset_yaml_path)
        temporary_yaml_path = None
    finally:
        if temporary_yaml_path is not None:
            temporary_yaml_path.unlink(missing_ok=True)

    summary = summarize_decisions(decisions)
    summary.update(
        {
            "data_split_performed": True,
            "augmentation_performed": False,
            "split_ratios": dict(zip(SPLIT_NAMES, split_ratios)),
            "random_seed": random_seed,
            "near_duplicate_hamming_threshold": near_duplicate_threshold,
            "blur_threshold": blur_threshold,
            "exclude_empty_labels": exclude_empty_labels,
            "eda_check_summary": eda_results.check_summary,
            "eda_dataset_summary": eda_results.statistics_summary,
            "eda_class_distribution": eda_results.class_distribution,
            "dataset_yaml": str(dataset_yaml_path),
        }
    )
    (output_dir / "preparation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    import argparse

    project_root = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(
        description="Prepare train/val/test data after EDA.",
    )
    parser.add_argument("--raw-data", type=Path, default=project_root / "data" / "raw-data")
    parser.add_argument("--eda-check", type=Path, default=project_root / "results" / "eda" / "eda-check")
    parser.add_argument("--eda-statistics", type=Path, default=project_root / "results" / "eda" / "eda-statistics")
    parser.add_argument("--output-dir", type=Path, default=project_root / "data" / "processed-data")
    parser.add_argument("--dataset-yaml", type=Path, default=project_root / "configs" / "dataset.yaml")
    parser.add_argument("--blur-threshold", type=float, default=0.0)
    parser.add_argument("--keep-empty-labels", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--near-duplicate-threshold", type=int, default=4)
    args = parser.parse_args()

    def project_path(path: Path) -> Path:
        return path if path.is_absolute() else project_root / path

    raw_data = project_path(args.raw_data).resolve()
    eda_check = project_path(args.eda_check).resolve()
    eda_statistics = project_path(args.eda_statistics).resolve()
    output_dir = project_path(args.output_dir).resolve()
    dataset_yaml = project_path(args.dataset_yaml).resolve()

    eda_results = load_eda_results(eda_check, eda_statistics, raw_data)
    decisions = analyze_dataset(
        raw_data / "images",
        raw_data / "labels",
        eda_results,
        blur_threshold=args.blur_threshold,
        exclude_empty_labels=not args.keep_empty_labels,
    )
    assign_splits(
        decisions,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        near_duplicate_threshold=args.near_duplicate_threshold,
    )
    summary = create_split_dataset(
        decisions=decisions,
        eda_results=eda_results,
        output_dir=output_dir,
        dataset_yaml_path=dataset_yaml,
        blur_threshold=args.blur_threshold,
        exclude_empty_labels=not args.keep_empty_labels,
        random_seed=args.seed,
        split_ratios=(args.train_ratio, args.val_ratio, args.test_ratio),
        near_duplicate_threshold=args.near_duplicate_threshold,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
