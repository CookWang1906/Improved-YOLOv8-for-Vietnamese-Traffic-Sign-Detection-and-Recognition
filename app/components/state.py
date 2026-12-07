"""Session state management for the Streamlit app."""

import streamlit as st


class AppState:
    """Manages session state with typed accessors."""

    # Keys
    KEY_ALL_ROWS = "all_rows"
    KEY_PREV_ROWS = "prev_rows"
    KEY_PROCESSED_IMAGES = "processed_images"
    KEY_WEIGHTS_BYTES = "weights_bytes"
    KEY_WEIGHTS_HASH = "weights_hash"
    KEY_DEVICE = "device"
    KEY_IMGSZ = "imgsz"
    KEY_CONF = "conf"
    KEY_MODE = "mode"
    KEY_MODEL_LOADED = "model_loaded"

    DEFAULTS = {
        KEY_ALL_ROWS: [],
        KEY_PREV_ROWS: [],
        KEY_PROCESSED_IMAGES: [],
        KEY_WEIGHTS_BYTES: None,
        KEY_WEIGHTS_HASH: None,
        KEY_DEVICE: "cpu",
        KEY_IMGSZ: 640,
        KEY_CONF: 0.25,
        KEY_MODE: "Images (batch)",
        KEY_MODEL_LOADED: False,
    }

    @classmethod
    def init(cls):
        """Initialize all session state keys with defaults."""
        for key, default in cls.DEFAULTS.items():
            st.session_state.setdefault(key, default)

    @classmethod
    def get(cls, key: str):
        """Get a session state value."""
        return st.session_state.get(key, cls.DEFAULTS.get(key))

    @classmethod
    def set(cls, key: str, value):
        """Set a session state value."""
        st.session_state[key] = value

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
    def get_weights_hash(cls) -> str | None:
        return st.session_state.get(cls.KEY_WEIGHTS_HASH)

    @classmethod
    def set_weights_hash(cls, hash_str: str | None):
        st.session_state[cls.KEY_WEIGHTS_HASH] = hash_str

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
    def is_model_loaded(cls) -> bool:
        return st.session_state.get(cls.KEY_MODEL_LOADED, False)

    @classmethod
    def set_model_loaded(cls, loaded: bool):
        st.session_state[cls.KEY_MODEL_LOADED] = loaded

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
                cls.KEY_WEIGHTS_HASH,
                cls.KEY_MODEL_LOADED,
            ])

        for key in keys_to_clear:
            st.session_state[key] = cls.DEFAULTS[key]

    @classmethod
    def shift_results(cls):
        """Shift current results to previous, clear current (max 2 tables)."""
        current = cls.get_all_rows()
        if current:
            cls.set_prev_rows(current)
            cls.set_all_rows([])
            cls.set_processed_images([])