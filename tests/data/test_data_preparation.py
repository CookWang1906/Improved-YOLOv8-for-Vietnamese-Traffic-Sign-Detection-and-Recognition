# Chạy thử 8 test cho data_preparation.py
import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preparation import (
    SampleDecision,
    analyze_dataset,
    assign_splits,
    calculate_blur_score,
    create_split_dataset,
    load_eda_results,
)

def _write_image(path: Path, seed: int = 0, blurred: bool = False) -> None:
    pixels = np.random.default_rng(seed).integers(0, 256, (128, 128), dtype=np.uint8)
    image = Image.fromarray(pixels)
    if blurred:
        image = image.filter(ImageFilter.GaussianBlur(radius=5))
    image.save(path)

def _write_label(path: Path, content: str = "0 0.5 0.5 0.2 0.2\n") -> None:
    path.write_text(content, encoding="utf-8")

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

class DataPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.raw_root = self.root / "raw-data"
        self.image_dir = self.raw_root / "images"
        self.label_dir = self.raw_root / "labels"
        self.image_dir.mkdir(parents=True)
        self.label_dir.mkdir()
        (self.raw_root / "classes.txt").write_text("test-class\n", encoding="utf-8")
        self.eda_check_dir = self.root / "results" / "eda-check"
        self.eda_statistics_dir = self.root / "results" / "eda-statistics"

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _write_eda_results(
        self,
        matched_stems: list[str],
        label_problems: dict[str, str] | None = None,
    ):
        self.eda_check_dir.mkdir(parents=True, exist_ok=True)
        self.eda_statistics_dir.mkdir(parents=True, exist_ok=True)
        image_count = len(list(self.image_dir.glob("*")))
        label_count = len(list(self.label_dir.glob("*.txt")))

        (self.eda_check_dir / "check_summary.json").write_text(
            json.dumps(
                {
                    "image_count": image_count,
                    "label_count": label_count,
                    "matched_count": len(matched_stems),
                }
            ),
            encoding="utf-8",
        )
        (self.eda_check_dir / "matched_stems.txt").write_text(
            "\n".join(matched_stems) + "\n",
            encoding="utf-8",
        )
        (self.eda_check_dir / "classes.txt").write_text(
            "test-class\n",
            encoding="utf-8",
        )
        with (self.eda_check_dir / "label_problems.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=["file", "problems"])
            writer.writeheader()
            for stem, problem in (label_problems or {}).items():
                writer.writerow({"file": f"{stem}.txt", "problems": problem})

        (self.eda_statistics_dir / "dataset_summary.json").write_text(
            json.dumps(
                {
                    "raw_data_root": str(self.raw_root),
                    "image_count": image_count,
                    "label_file_count": label_count,
                    "object_count": 1,
                }
            ),
            encoding="utf-8",
        )
        (self.eda_statistics_dir / "classes.txt").write_text(
            "test-class\n",
            encoding="utf-8",
        )
        with (self.eda_statistics_dir / "class_distribution.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["class_id", "class_name", "object_count"],
            )
            writer.writeheader()
            writer.writerow(
                {"class_id": 0, "class_name": "test-class", "object_count": 1}
            )

        return load_eda_results(
            self.eda_check_dir,
            self.eda_statistics_dir,
            self.raw_root,
        )

    def test_loads_and_validates_eda_artifacts(self):
        _write_image(self.image_dir / "sample.png")
        _write_label(self.label_dir / "sample.txt")
        eda_results = self._write_eda_results(["sample"])

        self.assertEqual(eda_results.matched_stems, {"sample"})
        self.assertEqual(eda_results.classes, ("test-class",))
        self.assertEqual(eda_results.class_distribution, {0: 1})

    def test_missing_pairs_and_empty_labels_are_excluded(self):
        _write_image(self.image_dir / "missing-label.png")
        _write_label(self.label_dir / "missing-image.txt")
        _write_image(self.image_dir / "empty-label.png", seed=1)
        _write_label(self.label_dir / "empty-label.txt", "")
        _write_image(self.image_dir / "complete.png", seed=2)
        _write_label(self.label_dir / "complete.txt")
        eda_results = self._write_eda_results(
            ["empty-label", "complete"],
            {"empty-label": "Nhãn rỗng"},
        )

        decisions = analyze_dataset(
            self.image_dir,
            self.label_dir,
            eda_results,
            blur_threshold=0,
            exclude_empty_labels=True,
        )
        by_stem = {decision.stem: decision for decision in decisions}

        self.assertEqual(by_stem["missing-label"].reason, "missing_label")
        self.assertEqual(by_stem["missing-image"].reason, "missing_image")
        self.assertEqual(by_stem["empty-label"].reason, "empty_label")
        self.assertEqual(by_stem["complete"].status, "keep")

    def test_stale_eda_matched_stems_are_rejected(self):
        _write_image(self.image_dir / "sample.png")
        _write_label(self.label_dir / "sample.txt")
        eda_results = self._write_eda_results([])

        with self.assertRaisesRegex(ValueError, "chạy lại EDA"):
            analyze_dataset(
                self.image_dir,
                self.label_dir,
                eda_results,
                blur_threshold=0,
            )

    def test_exact_duplicate_images_keep_one_deterministically(self):
        _write_image(self.image_dir / "copy-a.png")
        (self.image_dir / "copy-b.png").write_bytes(
            (self.image_dir / "copy-a.png").read_bytes()
        )
        _write_label(self.label_dir / "copy-a.txt")
        _write_label(self.label_dir / "copy-b.txt")
        eda_results = self._write_eda_results(["copy-a", "copy-b"])

        decisions = analyze_dataset(
            self.image_dir,
            self.label_dir,
            eda_results,
            blur_threshold=0,
        )
        by_stem = {decision.stem: decision for decision in decisions}

        self.assertEqual(by_stem["copy-a"].status, "keep")
        self.assertEqual(by_stem["copy-b"].reason, "duplicate_image")

    def test_duplicate_images_with_conflicting_labels_are_excluded(self):
        _write_image(self.image_dir / "copy-a.png")
        (self.image_dir / "copy-b.png").write_bytes(
            (self.image_dir / "copy-a.png").read_bytes()
        )
        _write_label(self.label_dir / "copy-a.txt")
        _write_label(self.label_dir / "copy-b.txt", "0 0.2 0.2 0.1 0.1\n")
        eda_results = self._write_eda_results(["copy-a", "copy-b"])

        decisions = analyze_dataset(
            self.image_dir,
            self.label_dir,
            eda_results,
            blur_threshold=0,
        )

        self.assertTrue(all(decision.status == "exclude" for decision in decisions))
        self.assertTrue(
            all(
                decision.reason == "duplicate_image_conflicting_labels"
                for decision in decisions
            )
        )

    def test_blurry_images_are_excluded_at_configured_threshold(self):
        _write_image(self.image_dir / "sharp.png", seed=4)
        _write_image(self.image_dir / "blurry.png", seed=4, blurred=True)
        _write_label(self.label_dir / "sharp.txt")
        _write_label(self.label_dir / "blurry.txt")
        eda_results = self._write_eda_results(["sharp", "blurry"])
        threshold = (
            calculate_blur_score(self.image_dir / "sharp.png")
            + calculate_blur_score(self.image_dir / "blurry.png")
        ) / 2

        decisions = analyze_dataset(
            self.image_dir,
            self.label_dir,
            eda_results,
            blur_threshold=threshold,
        )
        by_stem = {decision.stem: decision for decision in decisions}

        self.assertEqual(by_stem["sharp"].status, "keep")
        self.assertEqual(by_stem["blurry"].reason, "blurry_image")

    def test_split_ratios_and_near_duplicate_group_integrity(self):
        decisions = []
        for index in range(10):
            image_path = self.image_dir / f"sample-{index}.png"
            if index == 1:
                image_path.write_bytes((self.image_dir / "sample-0.png").read_bytes())
            else:
                _write_image(image_path, seed=index)
            label_path = self.label_dir / f"sample-{index}.txt"
            _write_label(label_path)
            decisions.append(
                SampleDecision(
                    stem=f"sample-{index}",
                    image_path=image_path,
                    label_path=label_path,
                )
            )

        split_counts = assign_splits(
            decisions,
            seed=42,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            near_duplicate_threshold=0,
        )
        by_stem = {decision.stem: decision for decision in decisions}

        self.assertEqual(split_counts, {"train": 7, "val": 2, "test": 1})
        self.assertEqual(
            by_stem["sample-0"].split_group,
            by_stem["sample-1"].split_group,
        )
        self.assertEqual(by_stem["sample-0"].split, by_stem["sample-1"].split)
        self.assertEqual(
            len({decision.split_group for decision in decisions}),
            9,
        )

    def test_split_output_preserves_sources_and_writes_yaml_manifest(self):
        source_image = self.image_dir / "sample.png"
        source_label = self.label_dir / "sample.txt"
        _write_image(source_image)
        _write_label(source_label)
        image_hash = _sha256(source_image)
        label_hash = _sha256(source_label)
        eda_results = self._write_eda_results(["sample"])
        decisions = analyze_dataset(
            self.image_dir,
            self.label_dir,
            eda_results,
            blur_threshold=0,
        )
        split_counts = assign_splits(decisions, near_duplicate_threshold=0)
        output_dir = self.root / "data" / "processed-data"
        dataset_yaml_path = self.root / "configs" / "dataset.yaml"
        dataset_yaml_path.parent.mkdir(parents=True)
        dataset_yaml_path.write_text("stale: true\\n", encoding="utf-8")

        summary = create_split_dataset(
            decisions,
            eda_results,
            output_dir,
            dataset_yaml_path,
            blur_threshold=0,
            exclude_empty_labels=True,
            random_seed=42,
            split_ratios=(0.70, 0.15, 0.15),
            near_duplicate_threshold=0,
        )

        self.assertEqual(_sha256(source_image), image_hash)
        self.assertEqual(_sha256(source_label), label_hash)
        split = next(name for name, count in split_counts.items() if count)
        self.assertEqual(
            _sha256(output_dir / split / "images" / source_image.name),
            image_hash,
        )
        self.assertEqual(
            _sha256(output_dir / split / "labels" / source_label.name),
            label_hash,
        )
        self.assertEqual(summary["split_counts"], split_counts)
        self.assertFalse(summary["augmentation_performed"])
        self.assertTrue((output_dir / "classes.txt").is_file())
        self.assertTrue((output_dir / "preparation_manifest.csv").is_file())
        config = yaml.safe_load(dataset_yaml_path.read_text(encoding="utf-8"))
        self.assertEqual(config["path"], "../data/processed-data")
        self.assertEqual(config["train"], "train/images")
        self.assertEqual(config["val"], "val/images")
        self.assertEqual(config["test"], "test/images")


if __name__ == "__main__":
    unittest.main()
