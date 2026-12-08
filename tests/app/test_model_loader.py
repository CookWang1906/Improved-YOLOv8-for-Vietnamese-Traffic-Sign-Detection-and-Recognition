import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.components.model_loader import (
    DEFAULT_MODEL_ASSET_NAME,
    DEFAULT_MODEL_RELEASE_TAG,
    ModelManager,
)


class FakeResponse(io.BytesIO):
    """Minimal context-manager response compatible with urllib.request.urlopen."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


class ModelManagerTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.checkpoint_dir = self.root / "model_checkpoints"
        self.default_weights = self.root / "baseline.pt"
        self.manager = ModelManager(self.default_weights, self.checkpoint_dir)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _release_metadata(self, checkpoint: bytes, digest: str | None = None):
        return {
            "assets": [
                {
                    "name": DEFAULT_MODEL_ASSET_NAME,
                    "state": "uploaded",
                    "size": len(checkpoint),
                    "digest": "sha256:" + (digest or hashlib.sha256(checkpoint).hexdigest()),
                    "browser_download_url": (
                        "https://github.com/CookWang1906/example/releases/download/"
                        + DEFAULT_MODEL_RELEASE_TAG
                        + "/"
                        + DEFAULT_MODEL_ASSET_NAME
                    ),
                }
            ]
        }

    def test_change_model_clears_previous_uploaded_checkpoint(self):
        self.manager._model = object()
        self.manager._display_name = "previous.pt"
        session_state = {"model_upload_version": 4, "weights_bytes": b"old checkpoint"}

        with (
            patch("app.components.model_loader.st.session_state", session_state),
            patch("app.components.model_loader.st.success"),
            patch("app.components.model_loader.st.button", return_value=True),
            patch("app.components.model_loader.st.rerun"),
        ):
            self.manager.render_uploader()

        self.assertIsNone(session_state["weights_bytes"])
        self.assertEqual(session_state["model_upload_version"], 5)
        self.assertFalse(self.manager.is_loaded)
        self.assertTrue(self.manager.awaiting_upload)

    def test_local_default_checkpoint_is_used_without_network(self):
        checkpoint = b"default local checkpoint bytes"
        self.default_weights.write_bytes(checkpoint)

        with patch("app.components.model_loader.urllib.request.urlopen") as urlopen, \
             patch("app.components.model_loader.YOLO") as yolo:
            model = self.manager.load_model(None, "cpu")

        urlopen.assert_not_called()
        archived = self.checkpoint_dir / (hashlib.sha256(checkpoint).hexdigest() + ".pt")
        self.assertTrue(archived.is_file())
        yolo.assert_called_once_with(str(archived))
        self.assertIs(model, yolo.return_value)
        self.assertEqual(self.manager._display_name, "YOLOv8n baseline (640)")

    def test_release_checkpoint_download_is_verified_and_cached(self):
        checkpoint = b"release checkpoint bytes " * 20
        metadata = self._release_metadata(checkpoint)
        responses = [
            FakeResponse(json.dumps(metadata).encode("utf-8")),
            FakeResponse(checkpoint),
        ]

        with patch(
            "app.components.model_loader.urllib.request.urlopen",
            side_effect=responses,
        ) as urlopen, patch("app.components.model_loader.YOLO") as yolo:
            model = self.manager.load_model(None, "cpu")
            # Repeated model load must not request release metadata or asset again.
            same_model = self.manager.load_model(None, "cpu")

        digest = hashlib.sha256(checkpoint).hexdigest()
        archived = self.checkpoint_dir / f"{digest}.pt"
        self.assertTrue(archived.is_file())
        self.assertEqual(archived.read_bytes(), checkpoint)
        self.assertEqual(urlopen.call_count, 2)
        yolo.assert_called_once_with(str(archived))
        self.assertIs(model, yolo.return_value)
        self.assertIs(same_model, model)
        self.assertEqual(self.manager._display_name, "YOLOv8n baseline (640)")
        self.assertEqual(list(self.checkpoint_dir.glob("*.download")), [])

    def test_release_download_rejects_checksum_mismatch_and_cleans_temp_file(self):
        expected_checkpoint = b"expected valid checkpoint" * 10
        downloaded_checkpoint = b"different checkpoint data" * 10
        metadata = self._release_metadata(
            downloaded_checkpoint,
            digest=hashlib.sha256(expected_checkpoint).hexdigest(),
        )
        responses = [
            FakeResponse(json.dumps(metadata).encode("utf-8")),
            FakeResponse(downloaded_checkpoint),
        ]

        with patch(
            "app.components.model_loader.urllib.request.urlopen",
            side_effect=responses,
        ):
            with self.assertRaisesRegex(RuntimeError, "SHA-256 verification"):
                self.manager._download_default_checkpoint()

        self.assertEqual(list(self.checkpoint_dir.glob("*.pt")), [])
        self.assertEqual(list(self.checkpoint_dir.glob("*.download")), [])

    def test_release_download_rejects_size_mismatch(self):
        checkpoint = b"checkpoint with unexpected size" * 5
        metadata = self._release_metadata(checkpoint)
        metadata["assets"][0]["size"] += 1
        responses = [
            FakeResponse(json.dumps(metadata).encode("utf-8")),
            FakeResponse(checkpoint),
        ]

        with patch(
            "app.components.model_loader.urllib.request.urlopen",
            side_effect=responses,
        ):
            with self.assertRaisesRegex(RuntimeError, "size does not match"):
                self.manager._download_default_checkpoint()

        self.assertEqual(list(self.checkpoint_dir.glob("*.pt")), [])
        self.assertEqual(list(self.checkpoint_dir.glob("*.download")), [])

    def test_missing_release_asset_returns_actionable_error(self):
        metadata = {"assets": []}
        with patch(
            "app.components.model_loader.urllib.request.urlopen",
            return_value=FakeResponse(json.dumps(metadata).encode("utf-8")),
        ):
            with self.assertRaisesRegex(FileNotFoundError, DEFAULT_MODEL_ASSET_NAME):
                self.manager._download_default_checkpoint()

    def test_uploaded_checkpoint_is_archived_by_content_hash(self):
        checkpoint = b"valid test checkpoint bytes" * 8
        digest = hashlib.sha256(checkpoint).hexdigest()

        with patch("app.components.model_loader.YOLO") as yolo:
            model = self.manager.load_model(checkpoint, "cpu")

        archived_checkpoint = self.checkpoint_dir / f"{digest}.pt"
        self.assertTrue(archived_checkpoint.is_file())
        self.assertEqual(archived_checkpoint.read_bytes(), checkpoint)
        yolo.assert_called_once_with(str(archived_checkpoint))
        self.assertIs(model, yolo.return_value)

    def test_same_uploaded_checkpoint_is_stored_only_once(self):
        checkpoint = b"same checkpoint"

        with patch("app.components.model_loader.YOLO"):
            self.manager.load_model(checkpoint, "cpu")
            self.manager.reset()
            self.manager.load_model(checkpoint, "cpu")

        self.assertEqual(len(list(self.checkpoint_dir.glob("*.pt"))), 1)

    def test_replacement_upload_does_not_fall_back_to_default_checkpoint(self):
        self.manager._model = None
        self.manager._display_name = None
        self.manager.reset(await_upload=True)

        with patch("app.components.model_loader.YOLO") as yolo:
            with self.assertRaisesRegex(RuntimeError, "Upload a new"):
                self.manager.load_model(None, "cpu")

        yolo.assert_not_called()
        self.assertTrue(self.manager.awaiting_upload)

    def test_uploaded_checkpoint_name_replaces_stale_baseline_label(self):
        checkpoint = b"uploaded custom checkpoint bytes" * 8
        self.manager._display_name = "YOLOv8n baseline (640)"
        self.manager._uploaded_filename = "best.pt"
        self.manager._pending_upload_bytes = checkpoint

        with patch("app.components.model_loader.YOLO") as yolo:
            self.manager.load_model(None, "cpu")

        archived = self.checkpoint_dir / (
            hashlib.sha256(checkpoint).hexdigest() + ".pt"
        )
        yolo.assert_called_once_with(str(archived))
        self.assertEqual(self.manager._display_name, "best.pt")

    def test_missing_default_and_release_raise_clear_error(self):
        metadata = {"message": "Not Found"}
        with patch(
            "app.components.model_loader.urllib.request.urlopen",
            return_value=FakeResponse(json.dumps(metadata).encode("utf-8")),
        ):
            with self.assertRaisesRegex(FileNotFoundError, DEFAULT_MODEL_RELEASE_TAG):
                self.manager.load_model(None, "cpu")

    def test_invalid_upload_removes_temporary_checkpoint(self):
        temporary_paths = []

        def fail_to_load(path):
            temporary_paths.append(Path(path))
            raise ValueError("invalid checkpoint")

        with patch("app.components.model_loader.YOLO", side_effect=fail_to_load):
            is_valid, message = self.manager.validate_pt_file(b"\x80" + b"x" * 100)

        self.assertFalse(is_valid)
        self.assertIn("invalid checkpoint", message)
        self.assertEqual(len(temporary_paths), 1)
        self.assertFalse(temporary_paths[0].exists())


if __name__ == "__main__":
    unittest.main()
