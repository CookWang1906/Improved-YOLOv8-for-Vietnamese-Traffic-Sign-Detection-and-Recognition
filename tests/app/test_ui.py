import unittest
from unittest.mock import Mock, patch

from app.components.ui import render_image_grid, render_results_table, render_sidebar_settings


class ResultsTableTests(unittest.TestCase):
    def test_image_grid_warns_when_no_identifiable_sign_is_found(self):
        class FakeColumn:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

        columns = [
            [FakeColumn()],
            [FakeColumn(), FakeColumn()],
        ]
        image = object()

        with (
            patch("app.components.ui.st.subheader"),
            patch("app.components.ui.st.columns", side_effect=columns),
            patch("app.components.ui.st.markdown"),
            patch("app.components.ui.st.image"),
            patch("app.components.ui.st.warning") as warning,
        ):
            render_image_grid([{
                "idx": 1,
                "name": "no_sign.jpg",
                "original": image,
                "annotated": image,
                "unidentified": True,
            }])

        warning.assert_called_once()
        self.assertIn("tối thiểu 5%", warning.call_args.args[0])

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
        self.assertIn("text-align: center", rendered_table)
        self.assertIn("vertical-align: middle", rendered_table)
        self.assertIn("<table", rendered_table)
        self.assertNotIn("Data type", rendered_table)
        self.assertNotIn("Loại dữ liệu", rendered_table)
        downloaded_csv = download_button.call_args.args[1]
        self.assertNotIn(b"Data type", downloaded_csv)
        self.assertNotIn("Loại dữ liệu".encode("utf-8"), downloaded_csv)

    def test_undefined_confidence_and_inference_time_render_as_nan(self):
        rows = [{
            "ID": 1,
            "Ảnh": "no_sign.jpg",
            "Tên biển báo": "Undefined",
            "Độ tin cậy (%)": float("nan"),
            "Khung giới hạn": "Undefined",
            "Thời gian suy luận (ms)": float("nan"),
        }]

        with (
            patch("app.components.ui.st.subheader"),
            patch("app.components.ui.st.html") as html,
            patch("app.components.ui.st.download_button") as download_button,
        ):
            render_results_table(rows, "Results", "Download", "undefined")

        self.assertIn("NaN", html.call_args.args[0])
        csv = download_button.call_args.args[1]
        self.assertIn(b"NaN", csv)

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

    def test_invalid_saved_image_size_and_confidence_are_sanitized(self):
        with (
            patch("app.components.ui.st.sidebar.header"),
            patch(
                "app.components.ui.st.sidebar.radio",
                return_value=640,
            ) as radio,
            patch("app.components.ui.render_device_selector", return_value="cpu"),
            patch("app.components.ui.st.sidebar.slider", return_value=0.25) as slider,
        ):
            render_sidebar_settings(["cpu"], "cpu", 800, 1.5, False)

        self.assertEqual(radio.call_args.kwargs["index"], 0)
        self.assertEqual(slider.call_args.args[3], 1.0)

    def test_non_finite_saved_confidence_uses_default(self):
        with (
            patch("app.components.ui.st.sidebar.header"),
            patch("app.components.ui.st.sidebar.radio", return_value=640),
            patch("app.components.ui.render_device_selector", return_value="cpu"),
            patch("app.components.ui.st.sidebar.slider", return_value=0.25) as slider,
        ):
            render_sidebar_settings(["cpu"], "cpu", 640, float("nan"), False)

        self.assertEqual(slider.call_args.args[3], 0.25)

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
