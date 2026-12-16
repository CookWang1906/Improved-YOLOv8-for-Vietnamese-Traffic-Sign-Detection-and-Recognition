import unittest
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = PROJECT_ROOT / "configs" / "dataset.yaml"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed-data"
SPLIT_NAMES = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_dataset_config():
    with DATA_YAML.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def split_image_stems():
    stems = {}
    for split_name in SPLIT_NAMES:
        image_dir = PROCESSED_ROOT / split_name / "images"
        found = []
        if image_dir.is_dir():
            for path in image_dir.iterdir():
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    found.append(path.stem)
        stems[split_name] = sorted(found)
    return stems


def read_label_text(label_path: Path) -> str:
    return label_path.read_text(encoding="utf-8")


class DatasetConfigTests(unittest.TestCase):
    def test_dataset_has_52_classes_with_ids_0_to_51(self):
        config = load_dataset_config()
        names = config.get("names", {})
        self.assertEqual(len(names), 52)
        self.assertEqual(set(names.keys()), set(range(52)))

    def test_class_names_match_processed_classes_txt(self):
        config = load_dataset_config()
        names = config.get("names", {})
        processed_classes = [
            line.strip()
            for line in (PROCESSED_ROOT / "classes.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual([names[i] for i in range(52)], processed_classes)

    def test_dataset_yaml_references_processed_data(self):
        config = load_dataset_config()
        self.assertEqual(config.get("path"), "../data/processed-data")
        self.assertEqual(config.get("train"), "train/images")
        self.assertEqual(config.get("val"), "val/images")
        self.assertEqual(config.get("test"), "test/images")


class SplitNonEmptyTests(unittest.TestCase):
    def test_each_split_has_images_and_labels(self):
        stems = split_image_stems()
        for split_name in SPLIT_NAMES:
            self.assertGreater(len(stems[split_name]), 0, f"{split_name} has no images")
            label_dir = PROCESSED_ROOT / split_name / "labels"
            label_count = len(
                [path for path in label_dir.glob("*.txt") if path.is_file()]
            ) if label_dir.is_dir() else 0
            self.assertGreater(label_count, 0, f"{split_name} has no labels")

    def test_image_and_label_counts_match_per_split(self):
        stems = split_image_stems()
        for split_name in SPLIT_NAMES:
            image_count = len(stems[split_name])
            label_dir = PROCESSED_ROOT / split_name / "labels"
            label_count = len(
                [path for path in label_dir.glob("*.txt") if path.is_file()]
            ) if label_dir.is_dir() else 0
            self.assertEqual(image_count, label_count, f"{split_name} image/label count mismatch")


class LabelUnicodeEncodingTests(unittest.TestCase):
    def test_all_labels_are_valid_utf_8(self):
        for split_name in SPLIT_NAMES:
            label_dir = PROCESSED_ROOT / split_name / "labels"
            if not label_dir.is_dir():
                continue
            for path in label_dir.glob("*.txt"):
                if not path.is_file():
                    continue
                read_label_text(path)

    def test_label_rows_have_five_fields(self):
        for split_name in SPLIT_NAMES:
            label_dir = PROCESSED_ROOT / split_name / "labels"
            if not label_dir.is_dir():
                continue
            for path in label_dir.glob("*.txt"):
                if not path.is_file():
                    continue
                text = read_label_text(path).strip()
                if not text:
                    continue
                for line in text.splitlines():
                    parts = line.split()
                    if not parts:
                        continue
                    self.assertEqual(len(parts), 5, f"{path.name}: invalid label row {parts}")


if __name__ == "__main__":
    unittest.main()
