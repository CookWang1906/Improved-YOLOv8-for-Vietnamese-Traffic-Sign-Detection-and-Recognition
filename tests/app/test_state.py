import unittest
from unittest.mock import patch

from app.components.state import AppState


class AppStateTests(unittest.TestCase):
    def test_clear_uploaded_video_invalidates_file_uploader(self):
        session_state = {AppState.KEY_VIDEO_UPLOAD_VERSION: 7}

        with patch("app.components.state.st.session_state", session_state):
            AppState.clear_uploaded_video()

        self.assertEqual(session_state[AppState.KEY_VIDEO_UPLOAD_VERSION], 8)

    def test_reset_all_restores_state_and_widget_defaults(self):
        session_state = {
            AppState.KEY_ALL_ROWS: [{"ID": 1}],
            AppState.KEY_PREV_ROWS: [{"ID": 2}],
            AppState.KEY_PROCESSED_IMAGES: ["preview"],
            AppState.KEY_WEIGHTS_BYTES: b"uploaded model",
            AppState.KEY_DEVICE: "cuda:0",
            AppState.KEY_IMGSZ: 1024,
            AppState.KEY_CONF: 0.8,
            AppState.KEY_MODE: "Video file",
            AppState.KEY_IMAGE_UPLOAD_VERSION: 2,
            AppState.KEY_VIDEO_UPLOAD_VERSION: 3,
            AppState.KEY_MODEL_UPLOAD_VERSION: 4,
            AppState.KEY_CAMERA_IMAGES: [{"image": "capture"}],
            AppState.KEY_CAMERA_CAPTURE_VERSION: 5,
            AppState.KEY_CAMERA_CAPTURE_ACTIVE: False,
            "imgsz_select": 1024,
            "conf_select": 0.8,
            "mode_radio": "Video",
            "camera_permission": True,
            "realtime_camera_facing": "Camera sau",
        }

        with patch("app.components.state.st.session_state", session_state):
            AppState.reset_all()

        self.assertEqual(session_state[AppState.KEY_ALL_ROWS], [])
        self.assertEqual(session_state[AppState.KEY_PREV_ROWS], [])
        self.assertEqual(session_state[AppState.KEY_PROCESSED_IMAGES], [])
        self.assertIsNone(session_state[AppState.KEY_WEIGHTS_BYTES])
        self.assertEqual(session_state[AppState.KEY_DEVICE], "cpu")
        self.assertEqual(session_state[AppState.KEY_IMGSZ], 640)
        self.assertEqual(session_state[AppState.KEY_CONF], 0.25)
        self.assertEqual(session_state[AppState.KEY_MODE], "Images (batch)")
        self.assertEqual(session_state["imgsz_select"], 640)
        self.assertEqual(session_state["conf_select"], 0.25)
        self.assertEqual(session_state["mode_radio"], "Hình ảnh")
        self.assertEqual(session_state[AppState.KEY_IMAGE_UPLOAD_VERSION], 3)
        self.assertEqual(session_state[AppState.KEY_VIDEO_UPLOAD_VERSION], 4)
        self.assertEqual(session_state[AppState.KEY_MODEL_UPLOAD_VERSION], 5)
        self.assertEqual(session_state[AppState.KEY_CAMERA_CAPTURE_VERSION], 6)
        self.assertNotIn("camera_permission", session_state)
        self.assertNotIn("realtime_camera_facing", session_state)


if __name__ == "__main__":
    unittest.main()
