import unittest
from pathlib import Path
from unittest.mock import patch

from app.main import get_model_manager


class ModelManagerSessionTests(unittest.TestCase):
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
