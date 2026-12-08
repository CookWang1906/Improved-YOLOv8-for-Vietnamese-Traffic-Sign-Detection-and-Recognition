"""Inference engine for YOLOv8 detection."""

import time
from collections import Counter
from typing import Any

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from app.components.class_names import get_class_code, get_class_name_vie

MIN_DETECTION_CONFIDENCE = 0.05


class InferenceEngine:
    """Handles YOLOv8 inference on images, video frames, and camera input."""

    def __init__(self, model: YOLO, imgsz: int, conf: float, device: str):
        self.model = model
        self.imgsz = imgsz
        self.conf = conf
        self.device = device

    def run_inference(self, image: Image.Image) -> tuple[Any, float]:
        """Run inference on a single PIL image."""
        start = time.perf_counter()
        results = self.model.predict(
            source=image,
            imgsz=self.imgsz,
            # A confidence value below 5% is never treated as an identifiable sign.
            conf=max(float(self.conf), MIN_DETECTION_CONFIDENCE),
            device=self.device,
            verbose=False,
        )
        elapsed = time.perf_counter() - start
        return results[0], elapsed

    @staticmethod
    def eligible_boxes(result) -> list:
        """Return only detections meeting the minimum 5% confidence floor."""
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []
        return [
            box for box in boxes
            if float(box.conf[0]) >= MIN_DETECTION_CONFIDENCE
        ]

    @classmethod
    def has_detection(cls, result) -> bool:
        """Whether at least one traffic-sign detection is identifiable."""
        return bool(cls.eligible_boxes(result))

    def draw_boxes(self, image: Image.Image, result) -> Image.Image:
        """Draw bounding boxes on image using class codes (e.g., P124c)."""
        img = np.array(image)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        for box in self.eligible_boxes(result):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = f"{get_class_code(cls_id)} {conf:.2f}"

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (x1, y1 - h - 4), (x1 + w, y1), (0, 255, 0), -1)
            cv2.putText(img, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(img)

    def build_result_rows(self, result, img_idx: int, img_name: str, elapsed_ms: float) -> list[dict]:
        """Convert YOLO result to table rows with required columns."""
        rows = []
        eligible_boxes = self.eligible_boxes(result)
        if not eligible_boxes:
            return [{
                "ID": img_idx,
                "Ảnh": img_name,
                "Tên biển báo": "Undefined",
                "Độ tin cậy (%)": float("nan"),
                "Khung giới hạn": "Undefined",
                "Thời gian suy luận (ms)": float("nan"),
            }]

        cls_counter = Counter(int(box.cls[0]) for box in eligible_boxes)

        for cls_id, count in cls_counter.items():
            boxes_this_cls = [
                box for box in eligible_boxes if int(box.cls[0]) == cls_id
            ]
            confs = [float(box.conf[0]) for box in boxes_this_cls]
            avg_conf = sum(confs) / len(confs) if confs else 0.0

            if boxes_this_cls:
                x1, y1, x2, y2 = map(int, boxes_this_cls[0].xyxy[0])
                bbox_str = f"({x1},{y1},{x2},{y2})"
                if len(boxes_this_cls) > 1:
                    bbox_str += f" +{len(boxes_this_cls)-1}"
            else:
                bbox_str = "—"

            rows.append({
                "ID": img_idx,
                "Ảnh": img_name,
                "Tên biển báo": get_class_name_vie(cls_id),
                "Độ tin cậy (%)": round(avg_conf * 100, 1),
                "Khung giới hạn": bbox_str,
                "Thời gian suy luận (ms)": round(elapsed_ms, 1),
            })
        return rows

    def process_video_frame(self, frame: np.ndarray) -> tuple[Image.Image, Any, float]:
        """Run inference on a single video frame (BGR numpy array)."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        result, elapsed = self.run_inference(pil_img)
        annotated = self.draw_boxes(pil_img, result)
        return annotated, result, elapsed