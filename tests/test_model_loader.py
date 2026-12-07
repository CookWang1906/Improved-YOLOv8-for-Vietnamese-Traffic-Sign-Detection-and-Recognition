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

    def test_same_checkpoint_is_stored_only_once(self):
        checkpoint = b"same checkpoint"
        manager = ModelManager(self.default_weights, self.checkpoint_dir)

        with patch("app.components.model_loader.YOLO"):
            manager.load_model(checkpoint, "cpu")
            manager.reset()
            manager.load_model(checkpoint, "cpu")

        self.assertEqual(len(list(self.checkpoint_dir.glob("*.pt"))), 1)


if __name__ == "__main__":
    unittest.main()
