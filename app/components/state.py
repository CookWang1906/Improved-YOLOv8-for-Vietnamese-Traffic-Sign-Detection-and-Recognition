"""Session state management for the Streamlit app."""

import streamlit as st


class AppState:
    """Manages session state with typed accessors."""

    # Keys
    KEY_ALL_ROWS = "all_rows"
    KEY_PREV_ROWS = "prev_rows"
    KEY_PROCESSED_IMAGES = "processed_images"
    KEY_WEIGHTS_BYTES = "weights_bytes"
    KEY_DEVICE = "device"
    KEY_IMGSZ = "imgsz"
    KEY_CONF = "conf"
    KEY_MODE = "mode"
    KEY_IMAGE_UPLOAD_VERSION = "image_upload_version"
    KEY_VIDEO_UPLOAD_VERSION = "video_upload_version"
    KEY_MODEL_UPLOAD_VERSION = "model_upload_version"
    KEY_CAMERA_IMAGES = "camera_images"
    KEY_CAMERA_CAPTURE_VERSION = "camera_capture_version"
    KEY_CAMERA_CAPTURE_ACTIVE = "camera_capture_active"

    DEFAULTS = {
        KEY_ALL_ROWS: [],
        KEY_PREV_ROWS: [],
        KEY_PROCESSED_IMAGES: [],
        KEY_WEIGHTS_BYTES: None,
        KEY_DEVICE: "cpu",
        KEY_IMGSZ: 640,
        KEY_CONF: 0.25,
        KEY_MODE: "Images (batch)",
        KEY_IMAGE_UPLOAD_VERSION: 0,
        KEY_VIDEO_UPLOAD_VERSION: 0,
        KEY_MODEL_UPLOAD_VERSION: 0,
        KEY_CAMERA_IMAGES: [],
        KEY_CAMERA_CAPTURE_VERSION: 0,
        KEY_CAMERA_CAPTURE_ACTIVE: True,
    }

    # Explicit values for keyed Streamlit widgets. These are assigned during
    # reset (rather than deleted) so the browser-side widget state is reset too.
    WIDGET_DEFAULTS = {
        "imgsz_select": 640,
        "conf_select": 0.25,
        "mode_radio": "Images (batch)",
        "video_sample": 5,
        "camera_permission": False,
        "realtime_camera_permission": False,
        "realtime_camera_facing": "Camera trước",
    }

    @classmethod
    def init(cls):
        """Initialize all session state keys with defaults."""
        for key, default in cls.DEFAULTS.items():
            st.session_state.setdefault(key, default)

    @classmethod
    def get_all_rows(cls) -> list:
        return st.session_state.get(cls.KEY_ALL_ROWS, [])

    @classmethod
    def set_all_rows(cls, rows: list):
        st.session_state[cls.KEY_ALL_ROWS] = rows

    @classmethod
    def get_prev_rows(cls) -> list:
        return st.session_state.get(cls.KEY_PREV_ROWS, [])

    @classmethod
    def set_prev_rows(cls, rows: list):
        st.session_state[cls.KEY_PREV_ROWS] = rows

    @classmethod
    def get_processed_images(cls) -> list:
        return st.session_state.get(cls.KEY_PROCESSED_IMAGES, [])

    @classmethod
    def set_processed_images(cls, images: list):
        st.session_state[cls.KEY_PROCESSED_IMAGES] = images

    @classmethod
    def get_weights_bytes(cls) -> bytes | None:
        return st.session_state.get(cls.KEY_WEIGHTS_BYTES)

    @classmethod
    def set_weights_bytes(cls, data: bytes | None):
        st.session_state[cls.KEY_WEIGHTS_BYTES] = data

    @classmethod
    def get_device(cls) -> str:
        return st.session_state.get(cls.KEY_DEVICE, "cpu")

    @classmethod
    def set_device(cls, device: str):
        st.session_state[cls.KEY_DEVICE] = device

    @classmethod
    def get_imgsz(cls) -> int:
        return st.session_state.get(cls.KEY_IMGSZ, 640)

    @classmethod
    def set_imgsz(cls, imgsz: int):
        st.session_state[cls.KEY_IMGSZ] = imgsz

    @classmethod
    def get_conf(cls) -> float:
        return st.session_state.get(cls.KEY_CONF, 0.25)

    @classmethod
    def set_conf(cls, conf: float):
        st.session_state[cls.KEY_CONF] = conf

    @classmethod
    def get_mode(cls) -> str:
        return st.session_state.get(cls.KEY_MODE, "Images (batch)")

    @classmethod
    def set_mode(cls, mode: str):
        if mode != cls.get_mode():
            st.session_state[cls.KEY_MODE] = mode
            cls.reset_results(keep_model=True)
            st.rerun()

    @classmethod
    def reset_results(cls, keep_model: bool = True):
        """Reset result-related state, optionally keeping model settings."""
        keys_to_clear = [
            cls.KEY_ALL_ROWS,
            cls.KEY_PREV_ROWS,
            cls.KEY_PROCESSED_IMAGES,
        ]
        if not keep_model:
            keys_to_clear.extend([
                cls.KEY_WEIGHTS_BYTES,
            ])

        for key in keys_to_clear:
            default = cls.DEFAULTS[key]
            st.session_state[key] = default.copy() if isinstance(default, list) else default

    @classmethod
    def reset_all(cls):
        """Restore application defaults and invalidate uploaded-file widgets."""
        upload_versions = {
            key: st.session_state.get(key, 0) + 1
            for key in (
                cls.KEY_IMAGE_UPLOAD_VERSION,
                cls.KEY_VIDEO_UPLOAD_VERSION,
                cls.KEY_MODEL_UPLOAD_VERSION,
                cls.KEY_CAMERA_CAPTURE_VERSION,
            )
        }
        # Preserve detection result tables; reset input/settings and transient previews.
        preserved_results = {
            cls.KEY_ALL_ROWS: cls.get_all_rows(),
            cls.KEY_PREV_ROWS: cls.get_prev_rows(),
        }
        for key, default in cls.DEFAULTS.items():
            st.session_state[key] = default.copy() if isinstance(default, list) else default
        st.session_state[cls.KEY_ALL_ROWS] = preserved_results[cls.KEY_ALL_ROWS]
        st.session_state[cls.KEY_PREV_ROWS] = preserved_results[cls.KEY_PREV_ROWS]

        for key, version in upload_versions.items():
            st.session_state[key] = version

        # Set keyed widgets explicitly before Streamlit reruns the script.
        # Removing keys alone can leave the previous browser-side values active.
        for widget_key, default in cls.WIDGET_DEFAULTS.items():
            st.session_state[widget_key] = default

        # Button widgets are ephemeral and cannot be assigned a value.
        st.session_state.pop("camera_capture_again", None)

    @classmethod
    def clear_uploaded_images(cls):
        """Clear uploaded image selection and rendered image previews."""
        st.session_state[cls.KEY_IMAGE_UPLOAD_VERSION] += 1
        st.session_state[cls.KEY_PROCESSED_IMAGES] = []

    @classmethod
    def shift_results(cls):
        """Shift current results to previous, clear current (max 2 tables)."""
        current = cls.get_all_rows()
        if current:
            cls.set_prev_rows(current)
            cls.set_all_rows([])
            cls.set_processed_images([])