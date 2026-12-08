import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image

from app.components.inference import (
    MIN_DETECTION_CONFIDENCE,
    InferenceEngine,
)


def make_box(confidence: float, class_id: int = 0):
    return SimpleNamespace(
        conf=np.array([confidence], dtype=np.float32),
        cls=np.array([class_id], dtype=np.float32),
        xyxy=np.array([[1, 2, 10, 12]], dtype=np.float32),
    )


class InferenceConfidenceTests(unittest.TestCase):
    def test_prediction_threshold_never_falls_below_five_percent(self):
        result = SimpleNamespace(boxes=[])
        model = Mock()
        model.predict.return_value = [result]
        engine = InferenceEngine(model, imgsz=640, conf=0.0, device="cpu")

        engine.run_inference(Image.new("RGB", (16, 16)))

        self.assertEqual(MIN_DETECTION_CONFIDENCE, 0.05)
        self.assertEqual(model.predict.call_args.kwargs["conf"], 0.05)

    def test_detection_is_unidentified_below_five_percent(self):
        low_confidence = SimpleNamespace(boxes=[make_box(0.049)])
        at_threshold = SimpleNamespace(boxes=[make_box(0.05)])

        self.assertFalse(InferenceEngine.has_detection(low_confidence))
        self.assertTrue(InferenceEngine.has_detection(at_threshold))

    def test_unidentified_result_is_recorded_as_undefined_with_nan_values(self):
        result = SimpleNamespace(boxes=[make_box(0.04)])
        engine = InferenceEngine(Mock(), imgsz=640, conf=0.0, device="cpu")

        rows = engine.build_result_rows(result, 1, "no_sign.jpg", 10.0)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["ID"], 1)
        self.assertEqual(rows[0]["Ảnh"], "no_sign.jpg")
        self.assertEqual(rows[0]["Tên biển báo"], "Undefined")
        self.assertEqual(rows[0]["Khung giới hạn"], "Undefined")
        self.assertTrue(np.isnan(rows[0]["Độ tin cậy (%)"]))
        self.assertTrue(np.isnan(rows[0]["Thời gian suy luận (ms)"]))

    def test_empty_prediction_still_adds_a_result_row(self):
        result = SimpleNamespace(boxes=[])
        engine = InferenceEngine(Mock(), imgsz=640, conf=0.25, device="cpu")

        rows = engine.build_result_rows(result, 2, "empty.jpg", 15.0)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["Tên biển báo"], "Undefined")
        self.assertTrue(np.isnan(rows[0]["Độ tin cậy (%)"]))
        self.assertTrue(np.isnan(rows[0]["Thời gian suy luận (ms)"]))


if __name__ == "__main__":
    unittest.main()
