"""Model loading and validation utilities."""

import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import streamlit as st
from ultralytics import YOLO

DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "model_checkpoints"

# Keep this release tag and asset name stable. Publish the trained .pt file as
# an asset on this public GitHub Release (see app/README.md).
DEFAULT_MODEL_REPOSITORY = (
    "CookWang1906/Improved-YOLOv8-for-Vietnamese-Traffic-Sign-Detection-and-Recognition"
)
DEFAULT_MODEL_RELEASE_TAG = "model-v1.0.0"
DEFAULT_MODEL_ASSET_NAME = "yolov8n-vietnamese-traffic-signs-640-best.pt"
GITHUB_API_HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "vn-traffic-sign-detection-streamlit",
}
METADATA_TIMEOUT_SECONDS = 20
DOWNLOAD_TIMEOUT_SECONDS = 60
DOWNLOAD_CHUNK_SIZE = 1024 * 1024
MAX_CHECKPOINT_SIZE_BYTES = 2 * 1024 * 1024 * 1024 - 1


class ModelManager:
    """Manages YOLO model loading, validation, caching, and default downloads."""

    def __init__(
        self,
        default_weights_path: Path,
        checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
        repository_full_name: str = DEFAULT_MODEL_REPOSITORY,
        release_tag: str = DEFAULT_MODEL_RELEASE_TAG,
        asset_name: str = DEFAULT_MODEL_ASSET_NAME,
    ):
        self.default_weights_path = Path(default_weights_path)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.repository_full_name = repository_full_name
        self.release_tag = release_tag
        self.asset_name = asset_name
        self._model = None
        self._current_weights_hash = None
        self._current_device = None
        self._display_name = None
        self._uploaded_filename: str | None = None
        self._pending_upload_bytes: bytes | None = None
        self._awaiting_upload = False
        self._default_checkpoint_path: Path | None = None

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

    @property
    def awaiting_upload(self) -> bool:
        """Whether a model replacement was requested and a new file is required."""
        return self._awaiting_upload

    def validate_pt_file(self, file_bytes: bytes) -> tuple[bool, str]:
        """Validate uploaded .pt files using their archive signature and YOLO."""
        if len(file_bytes) < 100:
            return False, "File quá nhỏ để là model .pt hợp lệ"

        # PyTorch checkpoints saved with modern versions are ZIP archives.
        if not (file_bytes.startswith(b"\x80") or file_bytes.startswith(b"PK")):
            return False, "Không phải file PyTorch/.pt hợp lệ (sai magic bytes)"

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
                tmp.write(file_bytes)
                tmp_path = Path(tmp.name)
            YOLO(str(tmp_path))
        except Exception as exc:
            return False, f"Không thể tải model: {exc}"
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        return True, "OK"

    def _get_release_asset(self) -> tuple[str, int, str]:
        """Return (download URL, expected size, SHA-256) for the pinned asset."""
        encoded_tag = urllib.parse.quote(self.release_tag, safe="")
        api_url = (
            f"https://api.github.com/repos/{self.repository_full_name}"
            f"/releases/tags/{encoded_tag}"
        )
        request = urllib.request.Request(api_url, headers=GITHUB_API_HEADERS)

        try:
            with urllib.request.urlopen(
                request, timeout=METADATA_TIMEOUT_SECONDS
            ) as response:
                release = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise FileNotFoundError(
                    f"Default model release '{self.release_tag}' was not found. "
                    "Publish the model asset described in app/README.md."
                ) from exc
            raise RuntimeError(
                f"GitHub returned HTTP {exc.code} while looking up the default model."
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(
                f"Could not contact GitHub to locate the default model: {exc}"
            ) from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("GitHub returned invalid release metadata.") from exc

        asset = next(
            (
                item
                for item in release.get("assets", [])
                if item.get("name") == self.asset_name
            ),
            None,
        )
        if asset is None or asset.get("state") != "uploaded":
            raise FileNotFoundError(
                f"Release '{self.release_tag}' does not contain the uploaded "
                f"asset '{self.asset_name}'."
            )

        digest_value = asset.get("digest") or ""
        digest_match = re.fullmatch(r"sha256:([0-9a-fA-F]{64})", digest_value)
        if digest_match is None:
            raise RuntimeError(
                "GitHub did not provide a SHA-256 digest for the default model "
                "asset. Re-upload the checkpoint as a GitHub Release asset."
            )

        try:
            expected_size = int(asset["size"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("GitHub returned an invalid model asset size.") from exc
        if expected_size <= 0 or expected_size > MAX_CHECKPOINT_SIZE_BYTES:
            raise RuntimeError(
                f"The default model asset has an unsupported size: {expected_size} bytes."
            )

        download_url = asset.get("browser_download_url", "")
        parsed_url = urllib.parse.urlparse(download_url)
        if parsed_url.scheme != "https" or parsed_url.hostname != "github.com":
            raise RuntimeError("GitHub returned an invalid default model download URL.")

        return download_url, expected_size, digest_match.group(1).lower()

    def _download_default_checkpoint(self) -> Path:
        """Download and verify the pinned GitHub Release checkpoint atomically."""
        if self._default_checkpoint_path and self._default_checkpoint_path.is_file():
            return self._default_checkpoint_path

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        download_url, expected_size, expected_digest = self._get_release_asset()
        destination = self.checkpoint_dir / f"{expected_digest}.pt"

        # A valid local copy avoids downloading the model again in this runtime.
        if destination.is_file():
            if self._file_sha256(destination) == expected_digest:
                self._default_checkpoint_path = destination
                return destination
            destination.unlink(missing_ok=True)

        request = urllib.request.Request(
            download_url,
            headers={"User-Agent": GITHUB_API_HEADERS["User-Agent"]},
        )
        temporary_path: Path | None = None
        downloaded_size = 0

        try:
            with tempfile.NamedTemporaryFile(
                dir=self.checkpoint_dir,
                suffix=".download",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

                try:
                    with urllib.request.urlopen(
                        request, timeout=DOWNLOAD_TIMEOUT_SECONDS
                    ) as response:
                        while True:
                            chunk = response.read(DOWNLOAD_CHUNK_SIZE)
                            if not chunk:
                                break
                            downloaded_size += len(chunk)
                            if downloaded_size > expected_size:
                                raise RuntimeError(
                                    "The downloaded model is larger than the "
                                    "size reported by GitHub."
                                )
                            temporary_file.write(chunk)
                except urllib.error.HTTPError as exc:
                    raise RuntimeError(
                        f"GitHub returned HTTP {exc.code} while downloading the model."
                    ) from exc
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    raise RuntimeError(
                        f"Could not download the default model from GitHub: {exc}"
                    ) from exc

                temporary_file.flush()

            if downloaded_size != expected_size:
                raise RuntimeError(
                    "The downloaded model size does not match GitHub's release metadata."
                )

            actual_digest = self._file_sha256(temporary_path)
            if actual_digest != expected_digest:
                raise RuntimeError(
                    "The default model failed SHA-256 verification. "
                    "The downloaded file was discarded."
                )

            os.replace(temporary_path, destination)
            temporary_path = None
            self._default_checkpoint_path = destination
            return destination
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _archive_checkpoint(self, source: bytes | Path) -> tuple[Path, str]:
        """Store a checkpoint under its full content hash."""
        if isinstance(source, bytes):
            digest = hashlib.sha256(source).hexdigest()
        else:
            digest = self._file_sha256(source)

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        destination = self.checkpoint_dir / f"{digest}.pt"
        if destination.is_file() and self._file_sha256(destination) == digest:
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
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        return destination, digest

    def load_model(self, weights_bytes: bytes | None, device: str) -> YOLO:
        """Load an uploaded, local default, or verified release checkpoint."""
        # Keep the just-selected upload available even if a later Streamlit rerun
        # temporarily supplies no bytes from session state.
        if weights_bytes is None and self._pending_upload_bytes is not None:
            weights_bytes = self._pending_upload_bytes

        if weights_bytes:
            self._awaiting_upload = False
            weights_path, digest = self._archive_checkpoint(weights_bytes)
            # Always bind the visible label to the active uploaded checkpoint.
            # Do not preserve a stale baseline label from an earlier model load.
            self._display_name = (
                Path(self._uploaded_filename).name
                if self._uploaded_filename
                else "Uploaded model"
            )
        else:
            if self._awaiting_upload:
                raise RuntimeError(
                    "Upload a new .pt checkpoint before continuing with the replacement model."
                )
            source_path = self.default_weights_path
            if not source_path.is_file():
                source_path = self._download_default_checkpoint()
            weights_path, digest = self._archive_checkpoint(source_path)
            self._display_name = "YOLOv8n baseline (640)"
            self._uploaded_filename = None

        weights_hash = digest
        if (
            self._model is None
            or self._current_weights_hash != weights_hash
            or self._current_device != device
        ):
            self._model = YOLO(str(weights_path))
            self._model.to(device)
            self._current_weights_hash = weights_hash
            self._current_device = device

        return self._model

    def reset(self, await_upload: bool = False):
        """Reset the model cache, optionally waiting for a replacement upload."""
        self._awaiting_upload = bool(await_upload)
        self._model = None
        self._current_weights_hash = None
        self._current_device = None
        self._display_name = None
        self._uploaded_filename = None
        self._pending_upload_bytes = None

    def render_uploader(self) -> bytes | None:
        """Render model uploader in sidebar and return selected checkpoint bytes."""
        if self.is_loaded and self._display_name:
            st.success(f"✅ Model: {self._display_name}")
            if st.button("🔄 Thay đổi model", width="stretch"):
                self.reset(await_upload=True)
                # Clear the prior upload from AppState as well as the model cache;
                # otherwise the next rerun silently reloads the old checkpoint.
                st.session_state["weights_bytes"] = None
                st.session_state["model_upload_version"] = (
                    st.session_state.get("model_upload_version", 0) + 1
                )
                st.rerun()
            return None

        weights_file = st.file_uploader(
            "Model checkpoint (.pt)",
            type=["pt"],
            help="Upload a trained .pt file. Leave empty to use the default YOLOv8n baseline.",
            key=self._upload_version_key(),
        )
        if weights_file:
            file_bytes = weights_file.getvalue()
            is_valid, message = self.validate_pt_file(file_bytes)
            if not is_valid:
                st.error(f"❌ {message}")
                return None

            self._uploaded_filename = Path(weights_file.name).name
            self._pending_upload_bytes = file_bytes
            self._display_name = self._uploaded_filename
            st.success(f"✅ Model loaded: {self._uploaded_filename}")
            return file_bytes
        return None

    @staticmethod
    def _upload_version_key() -> str:
        version = st.session_state.get("model_upload_version", 0)
        return f"model_uploader_{version}"
