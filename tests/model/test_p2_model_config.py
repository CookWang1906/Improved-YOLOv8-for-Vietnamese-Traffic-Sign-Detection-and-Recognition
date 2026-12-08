import unittest
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class P2ModelConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config_path = PROJECT_ROOT / "configs" / "yolov8n-p2.yaml"
        dataset_path = PROJECT_ROOT / "configs" / "dataset.yaml"
        cls.model_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        cls.dataset_config = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))

    def test_class_count_matches_dataset(self):
        self.assertEqual(self.model_config["nc"], len(self.dataset_config["names"]))
        self.assertEqual(self.model_config["nc"], 52)

    def test_nano_scale_is_configured(self):
        self.assertEqual(self.model_config["scale"], "n")
        self.assertEqual(self.model_config["scales"]["n"], [0.33, 0.25, 1024])

    def test_detect_head_uses_p2_through_p5_features(self):
        layers = self.model_config["backbone"] + self.model_config["head"]
        detect_layer = layers[-1]
        self.assertEqual(detect_layer[2], "Detect")
        self.assertEqual(detect_layer[0], [18, 21, 24, 27])
        self.assertEqual(detect_layer[3], ["nc"])
        self.assertTrue(all(0 <= source < len(layers) - 1 for source in detect_layer[0]))


if __name__ == "__main__":
    unittest.main()
