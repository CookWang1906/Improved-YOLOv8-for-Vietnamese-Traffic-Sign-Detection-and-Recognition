import unittest
from unittest.mock import Mock, patch

from app.components.ui import (
    render_mode_header,
    render_mode_selector,
    render_results_table,
    render_sidebar_settings,
)


class ResultsTableTests(unittest.TestCase):
    def test_table_cells_and_headers_are_centered(self):
        rows = [
            {
                "ID": 1,
                "Ảnh": "sample.jpg",
                "Tên biển báo": "Biển báo",
                "Độ tin cậy (%)": 98.5,
                "Khung giới hạn": "(1,2,3,4)",
                "Thời gian suy luận (ms)": 12.3,
                "Data type": "Image",
                "Loại dữ liệu": "Ảnh",
            }
        ]

        with (
            patch("app.components.ui.st.subheader"),
            patch("app.components.ui.st.html") as html,
            patch("app.components.ui.st.download_button") as download_button,
        ):
            render_results_table(rows, "Results", "Download", "test")

        rendered_table = html.call_args.args[0]
        self.assertIn("<table", rendered_table)
        self.assertIn(".results-table thead th", rendered_table)
        self.assertIn("text-align: center !important", rendered_table)
        self.assertIn("vertical-align: middle !important", rendered_table)
        self.assertIn(
            ".results-table tbody td:nth-child(3) { text-align: left; }",
            rendered_table,
        )
        self.assertIn(
            ".results-table tbody td:nth-child(6) { text-align: right; }",
            rendered_table,
        )
        self.assertNotIn("Data type", rendered_table)
        self.assertNotIn("Loại dữ liệu", rendered_table)
        downloaded_csv = download_button.call_args.args[1]
        self.assertNotIn(b"Data type", downloaded_csv)
        self.assertNotIn("Loại dữ liệu".encode("utf-8"), downloaded_csv)

    def test_mode_selector_keeps_internal_mode_values(self):
        modes = ["Images (batch)", "Video file", "Take picture", "Camera Realtime"]
        with (
            patch("app.components.ui.st.sidebar.divider"),
            patch("app.components.ui.st.sidebar.header"),
            patch(
                "app.components.ui.st.sidebar.radio",
                return_value="Video file",
            ) as radio,
        ):
            selected = render_mode_selector(modes, "Images (batch)")

        self.assertEqual(selected, "Video file")
        self.assertEqual(radio.call_args.args[1], modes)
        self.assertEqual(radio.call_args.kwargs["format_func"]("Video file"), "Video")

    def test_mode_header_renders_an_inline_svg_icon(self):
        with patch("app.components.ui.st.html") as html:
            render_mode_header("Video file")

        rendered_header = html.call_args.args[0]
        self.assertIn("<svg", rendered_header)
        self.assertIn("Input type: Video", rendered_header)
        self.assertEqual(html.call_args.kwargs["width"], "stretch")

    def test_device_and_image_size_use_clickable_radio_options(self):
        with (
            patch("app.components.ui.st.sidebar.header"),
            patch(
                "app.components.ui.st.sidebar.radio",
                return_value=640,
            ) as radio,
            patch("app.components.ui.render_device_selector", return_value="cpu"),
            patch("app.components.ui.st.sidebar.selectbox") as selectbox,
            patch("app.components.ui.st.sidebar.slider", return_value=0.25),
        ):
            settings = render_sidebar_settings(["cpu", "cuda:0"], "cpu", 640, 0.25)

        self.assertEqual(settings, ("cpu", 640, 0.25))
        self.assertEqual(radio.call_count, 1)
        selectbox.assert_not_called()
        self.assertTrue(radio.call_args.kwargs["horizontal"])

    def test_cpu_button_switches_back_from_cuda(self):
        from app.components.ui import render_device_selector

        left = Mock()
        right = Mock()
        left.button.return_value = True
        right.button.return_value = False
        session_state = {}

        with (
            patch("app.components.ui.st.sidebar.markdown"),
            patch("app.components.ui.st.sidebar.columns", return_value=(left, right)),
            patch("app.components.ui.st.sidebar.caption"),
            patch("app.components.ui.st.session_state", session_state),
        ):
            render_device_selector("cuda:0", True)
            left.button.assert_called_once()
            left.button.call_args.kwargs["on_click"]()

        self.assertEqual(session_state["device"], "cpu")

    def test_cpu_button_is_selected_but_enabled_by_default(self):
        from app.components.ui import render_device_selector

        left = Mock()
        right = Mock()
        session_state = {"device": "cpu"}

        with (
            patch("app.components.ui.st.sidebar.markdown"),
            patch("app.components.ui.st.sidebar.columns", return_value=(left, right)),
            patch("app.components.ui.st.session_state", session_state),
        ):
            render_device_selector("cpu", False)

        self.assertEqual(left.button.call_args.args[0], "✅ cpu")
        self.assertFalse(left.button.call_args.kwargs.get("disabled", False))

    def test_reset_button_has_callback(self):
        from app.components.ui import render_reset_button

        callback = Mock()
        with (
            patch("app.components.ui.st.sidebar.divider"),
            patch("app.components.ui.st.sidebar.button") as button,
        ):
            render_reset_button(on_click=callback)

        button.assert_called_once()
        self.assertIs(button.call_args.kwargs["on_click"], callback)


if __name__ == "__main__":
    unittest.main()
