import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.components.model_loader import ModelManager


class ModelManagerTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.checkpoint_dir = self.root / "model_checkpoints"
        self.default_weights = self.root / "baseline.pt"

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_uploaded_checkpoint_is_archived_by_content_hash(self):
        checkpoint = b"valid test checkpoint bytes" * 8
        digest = hashlib.sha256(checkpoint).hexdigest()
        manager = ModelManager(self.default_weights, self.checkpoint_dir)

        with patch("app.components.model_loader.YOLO") as yolo:
            model = manager.load_model(checkpoint, "cpu")

        archived_checkpoint = self.checkpoint_dir / f"{digest}.pt"
        self.assertTrue(archived_checkpoint.is_file())
        self.assertEqual(archived_checkpoint.read_bytes(), checkpoint)
        yolo.assert_called_once_with(str(archived_checkpoint))
        self.assertIs(model, yolo.return_value)
        self.assertEqual(manager._display_name, digest[:16])

    def test_default_checkpoint_is_archived_before_loading(self):
        checkpoint = b"default test checkpoint bytes"
        self.default_weights.write_bytes(checkpoint)
        digest = hashlib.sha256(checkpoint).hexdigest()
        manager = ModelManager(self.default_weights, self.checkpoint_dir)

        with patch("app.components.model_loader.YOLO") as yolo:
            manager.load_model(None, "cpu")

        archived_checkpoint = self.checkpoint_dir / f"{digest}.pt"
        self.assertTrue(archived_checkpoint.is_file())
        self.assertEqual(archived_checkpoint.read_bytes(), checkpoint)
        yolo.assert_called_once_with(str(archived_checkpoint))
        self.assertEqual(manager._display_name, "YOLOv8n baseline")

    def test_same_checkpoint_is_stored_only_once(self):
        checkpoint = b"same checkpoint"
        manager = ModelManager(self.default_weights, self.checkpoint_dir)

        with patch("app.components.model_loader.YOLO"):
            manager.load_model(checkpoint, "cpu")
            manager.reset()
            manager.load_model(checkpoint, "cpu")

        self.assertEqual(len(list(self.checkpoint_dir.glob("*.pt"))), 1)

    def test_missing_default_checkpoint_has_clear_error(self):
        manager = ModelManager(self.default_weights, self.checkpoint_dir)

        with self.assertRaisesRegex(FileNotFoundError, "Baseline model not found"):
            manager.load_model(None, "cpu")

    def test_invalid_upload_removes_temporary_checkpoint(self):
        manager = ModelManager(self.default_weights, self.checkpoint_dir)
        temporary_paths = []

        def fail_to_load(path):
            temporary_paths.append(Path(path))
            raise ValueError("invalid checkpoint")

        with patch("app.components.model_loader.YOLO", side_effect=fail_to_load):
            is_valid, message = manager.validate_pt_file(b"\x80" + b"x" * 100)

        self.assertFalse(is_valid)
        self.assertIn("invalid checkpoint", message)
        self.assertEqual(len(temporary_paths), 1)
        self.assertFalse(temporary_paths[0].exists())


if __name__ == "__main__":
    unittest.main()
