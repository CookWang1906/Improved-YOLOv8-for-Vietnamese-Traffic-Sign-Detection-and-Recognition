import unittest
from unittest.mock import patch

from app.components.state import AppState


class AppStateResetTests(unittest.TestCase):
    def test_reset_all_restores_settings_and_keyed_widget_values(self):
        session_state = {
            key: value.copy() if isinstance(value, list) else value
            for key, value in AppState.DEFAULTS.items()
        }
        session_state.update(
            {
                AppState.KEY_ALL_ROWS: [{"ID": 7, "Tên biển báo": "Cấm đỗ xe"}],
                AppState.KEY_PREV_ROWS: [{"ID": 3, "Tên biển báo": "Cấm rẽ"}],
                AppState.KEY_IMGSZ: 1024,
                AppState.KEY_CONF: 0.5,
                AppState.KEY_MODE: "Video file",
                AppState.KEY_IMAGE_UPLOAD_VERSION: 2,
                AppState.KEY_VIDEO_UPLOAD_VERSION: 4,
                AppState.KEY_MODEL_UPLOAD_VERSION: 1,
                AppState.KEY_CAMERA_CAPTURE_VERSION: 8,
                "imgsz_select": 1024,
                "conf_select": 0.5,
                "mode_radio": "Video file",
                "video_sample": 10,
                "camera_permission": True,
                "realtime_camera_permission": True,
                "realtime_camera_facing": "Camera sau",
                "camera_capture_again": True,
            }
        )

        with patch("app.components.state.st.session_state", session_state):
            AppState.reset_all()

        self.assertEqual(session_state[AppState.KEY_IMGSZ], 640)
        self.assertEqual(session_state[AppState.KEY_CONF], 0.25)
        self.assertEqual(session_state[AppState.KEY_MODE], "Images (batch)")
        self.assertEqual(session_state["imgsz_select"], 640)
        self.assertEqual(session_state["conf_select"], 0.25)
        self.assertEqual(session_state["mode_radio"], "Images (batch)")
        self.assertEqual(session_state["video_sample"], 5)
        self.assertFalse(session_state["camera_permission"])
        self.assertFalse(session_state["realtime_camera_permission"])
        self.assertEqual(session_state["realtime_camera_facing"], "Camera trước")
        self.assertNotIn("camera_capture_again", session_state)

        # Reset intentionally keeps both result tables, matching existing behavior.
        self.assertEqual(
            session_state[AppState.KEY_ALL_ROWS],
            [{"ID": 7, "Tên biển báo": "Cấm đỗ xe"}],
        )
        self.assertEqual(
            session_state[AppState.KEY_PREV_ROWS],
            [{"ID": 3, "Tên biển báo": "Cấm rẽ"}],
        )

        # Version bumps invalidate the previous uploaded-file/camera widgets.
        self.assertEqual(session_state[AppState.KEY_IMAGE_UPLOAD_VERSION], 3)
        self.assertEqual(session_state[AppState.KEY_VIDEO_UPLOAD_VERSION], 5)
        self.assertEqual(session_state[AppState.KEY_MODEL_UPLOAD_VERSION], 2)
        self.assertEqual(session_state[AppState.KEY_CAMERA_CAPTURE_VERSION], 9)


if __name__ == "__main__":
    unittest.main()
