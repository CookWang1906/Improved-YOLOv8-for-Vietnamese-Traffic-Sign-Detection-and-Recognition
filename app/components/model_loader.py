"""Model loading and validation utilities."""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

import streamlit as st
from ultralytics import YOLO

DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "model_checkpoints"


class ModelManager:
    """Manages YOLO model loading, validation, and caching."""

    def __init__(
        self,
        default_weights_path: Path,
        checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    ):
        self.default_weights_path = default_weights_path
        self.checkpoint_dir = checkpoint_dir
        self._model = None
        self._current_weights_hash = None
        self._current_device = None
        self._display_name = None

    @staticmethod
    def _file_sha256(path: Path) -> str:
        hasher = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                hasher.update(block)
        return hasher.hexdigest()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def validate_pt_file(self, file_bytes: bytes) -> tuple[bool, str]:
        """Validate uploaded .pt file - check magic bytes and load test."""
        if len(file_bytes) < 100:
            return False, "File quá nhỏ để là model .pt hợp lệ"

        # Check for PyTorch pickle magic bytes
        if not (file_bytes.startswith(b'\x80') or file_bytes.startswith(b'PK')):
            return False, "Không phải file PyTorch/.pt hợp lệ (sai magic bytes)"

        # Try loading with ultralytics to verify it's a valid YOLO model
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as tmp:
                tmp.write(file_bytes)
                tmp_path = Path(tmp.name)
            YOLO(str(tmp_path))
        except Exception as e:
            return False, f"Không thể tải model: {e}"
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        return True, "OK"

    def _archive_checkpoint(self, source: bytes | Path) -> tuple[Path, str]:
        if isinstance(source, bytes):
            digest = hashlib.sha256(source).hexdigest()
        else:
            digest = self._file_sha256(source)

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        destination = self.checkpoint_dir / f"{digest}.pt"
        if destination.is_file():
            if self._file_sha256(destination) == digest:
                return destination, digest

        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.checkpoint_dir,
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                if isinstance(source, bytes):
                    temporary_file.write(source)
                else:
                    with source.open("rb") as source_file:
                        shutil.copyfileobj(source_file, temporary_file)

            os.replace(temporary_path, destination)
        except Exception:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise

        return destination, digest

    def load_model(self, weights_bytes: bytes | None, device: str) -> YOLO:
        """Load model from bytes or default path."""
        if weights_bytes:
            weights_path, digest = self._archive_checkpoint(weights_bytes)
        else:
            if not self.default_weights_path.is_file():
                raise FileNotFoundError(
                    f"Baseline model not found: {self.default_weights_path}"
                )
            weights_path, digest = self._archive_checkpoint(self.default_weights_path)
            # Don't set _display_name for baseline - only show when explicitly used

        weights_hash = digest[:16]

        # Check if we need to reload
        if (self._model is None or
            self._current_weights_hash != weights_hash or
            self._current_device != device):

            self._model = YOLO(str(weights_path))
            self._model.to(device)
            self._current_weights_hash = weights_hash
            self._current_device = device

        return self._model

    def reset(self):
        """Reset model cache."""
        self._model = None
        self._current_weights_hash = None
        self._current_device = None
        self._display_name = None

    def render_uploader(self) -> bytes | None:
        """Render model uploader in sidebar, return bytes if uploaded."""
        # If model is loaded, show info and change button - don't show uploader
        if self.is_loaded and getattr(self, "_display_name", None):
            st.success(f"✅ Model: {self._display_name}")
            if st.button("🔄 Thay đổi model", width="stretch"):
                self.reset()
                st.session_state["model_upload_version"] = (
                    st.session_state.get("model_upload_version", 0) + 1
                )
                st.rerun()
            return None

        # Show uploader only when no model loaded
        weights_file = st.file_uploader(
            "Model checkpoint (.pt)",
            type=["pt"],
            help="Upload a trained YOLOv8 .pt file. Leave empty to use baseline.",
            key=self._upload_version_key(),
        )
        if weights_file:
            file_bytes = weights_file.read()
            is_valid, msg = self.validate_pt_file(file_bytes)
            if not is_valid:
                st.error(f"❌ {msg}")
                return None
            else:
                self._display_name = weights_file.name
                st.success(f"✅ Model loaded: {weights_file.name}")
                return file_bytes
        return None

    @staticmethod
    def _upload_version_key() -> str:
        version = st.session_state.get("model_upload_version", 0)
        return f"model_uploader_{version}"