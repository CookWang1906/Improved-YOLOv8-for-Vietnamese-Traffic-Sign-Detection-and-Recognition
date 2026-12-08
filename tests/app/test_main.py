import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.main import clear_session_video_files, get_model_manager, get_session_video_path


class ModelManagerSessionTests(unittest.TestCase):
    def test_video_temp_paths_are_unique_per_session(self):
        first_session = {}
        second_session = {}

        with patch("app.main.st.session_state", first_session):
            first_path = get_session_video_path(".mp4")

        with patch("app.main.st.session_state", second_session):
            second_path = get_session_video_path(".mp4")

        self.assertNotEqual(first_path, second_path)

    def test_video_cleanup_only_removes_current_session_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            session_state = {"_video_temp_id": "session-one"}
            current_file = Path(temporary_directory) / "vn_traffic_video_session-one.mp4"
            other_file = Path(temporary_directory) / "vn_traffic_video_session-two.mp4"
            current_file.write_bytes(b"current")
            other_file.write_bytes(b"other")

            with (
                patch("app.main.st.session_state", session_state),
                patch("app.main.tempfile.gettempdir", return_value=temporary_directory),
            ):
                clear_session_video_files(reset_id=True)

            self.assertFalse(current_file.exists())
            self.assertTrue(other_file.exists())
            self.assertNotIn("_video_temp_id", session_state)

    def test_manager_is_reused_within_session_but_not_shared_between_sessions(self):
        first_session = {}
        second_session = {}

        with patch("app.main.st.session_state", first_session):
            first_manager = get_model_manager(Path("weights.pt"))
            self.assertIs(first_manager, get_model_manager(Path("weights.pt")))

        with patch("app.main.st.session_state", second_session):
            second_manager = get_model_manager(Path("weights.pt"))

        self.assertIsNot(first_manager, second_manager)


if __name__ == "__main__":
    unittest.main()
