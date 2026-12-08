import tempfile
import unittest
from pathlib import Path

import yaml

from src.training.dataset_config import resolved_dataset_yaml


class DatasetConfigTests(unittest.TestCase):
    def test_relative_dataset_root_is_resolved_from_yaml_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            config_dir = project_root / "configs"
            dataset_root = project_root / "data" / "processed-data"
            config_dir.mkdir()
            dataset_root.mkdir(parents=True)
            config_path = config_dir / "dataset.yaml"
            original = {
                "path": "../data/processed-data",
                "train": "train/images",
                "val": "val/images",
                "test": "test/images",
                "names": {0: "test"},
            }
            config_path.write_text(
                yaml.safe_dump(original, sort_keys=False),
                encoding="utf-8",
            )

            with resolved_dataset_yaml(config_path) as resolved_path:
                resolved = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
                self.assertEqual(resolved["path"], str(dataset_root.resolve()))
                self.assertTrue(resolved_path.is_file())

            self.assertEqual(
                yaml.safe_load(config_path.read_text(encoding="utf-8")),
                original,
            )

    def test_absolute_dataset_root_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = root / "dataset.yaml"
            config_path.write_text(
                yaml.safe_dump({"path": str(root), "train": "train/images", "val": "val/images"}),
                encoding="utf-8",
            )

            with resolved_dataset_yaml(config_path) as resolved_path:
                resolved = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))

            self.assertEqual(resolved["path"], str(root.resolve()))


if __name__ == "__main__":
    unittest.main()
