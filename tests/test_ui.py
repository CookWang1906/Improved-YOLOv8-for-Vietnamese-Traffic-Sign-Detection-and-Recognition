import unittest
from unittest.mock import patch

from app.components.ui import render_results_table, render_sidebar_settings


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
            patch("app.components.ui.st.dataframe") as dataframe,
            patch("app.components.ui.st.download_button") as download_button,
        ):
            render_results_table(rows, "Results", "Download", "test")

        rendered_table = dataframe.call_args.args[0].to_html()
        self.assertIn("text-align: center", rendered_table)
        self.assertIn("vertical-align: middle", rendered_table)
        self.assertNotIn("Data type", rendered_table)
        self.assertNotIn("Loại dữ liệu", rendered_table)
        downloaded_csv = download_button.call_args.args[1]
        self.assertNotIn(b"Data type", downloaded_csv)
        self.assertNotIn("Loại dữ liệu".encode("utf-8"), downloaded_csv)

    def test_device_and_image_size_use_clickable_radio_options(self):
        with (
            patch("app.components.ui.st.sidebar.header"),
            patch(
                "app.components.ui.st.sidebar.radio",
                side_effect=["cpu", 640],
            ) as radio,
            patch("app.components.ui.st.sidebar.selectbox") as selectbox,
            patch("app.components.ui.st.sidebar.slider", return_value=0.25),
        ):
            settings = render_sidebar_settings(["cpu", "cuda:0"], "cpu", 640, 0.25)

        self.assertEqual(settings, ("cpu", 640, 0.25))
        self.assertEqual(radio.call_count, 2)
        selectbox.assert_not_called()
        self.assertTrue(all(call.kwargs["horizontal"] for call in radio.call_args_list))


if __name__ == "__main__":
    unittest.main()
