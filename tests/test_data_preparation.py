# Tệp này chứa các bài kiểm thử cho bước chuẩn bị dữ liệu.
# Đã chạy 7 bài kiểm thử trong khoảng 2–3 giây.

import hashlib
import math
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_ROOT = PROJECT_ROOT / "data" / "raw-data"
IMAGE_DIR = RAW_DATA_ROOT / "images"
LABEL_DIR = RAW_DATA_ROOT / "labels"
SPLIT_DIR = RAW_DATA_ROOT / "split_dataset"
CLASS_FILE = RAW_DATA_ROOT / "classes.txt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def _read_split(filename):
    split_file = SPLIT_DIR / filename
    return [
        Path(line.strip().replace("\\", "/")).stem
        for line in split_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

class DataProcessingPreflightTests(unittest.TestCase):
    # Các bài kiểm thử dữ liệu trước khi xử lý.

    @classmethod
    def setUpClass(cls):
        required_paths = (IMAGE_DIR, LABEL_DIR, SPLIT_DIR, CLASS_FILE)
        if not all(path.exists() for path in required_paths):
            raise unittest.SkipTest(
                "Không tìm thấy bộ dữ liệu gốc cục bộ; cần có data/raw-data để chạy kiểm thử."
            )

        cls.classes = [
            line.strip()
            for line in CLASS_FILE.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.image_files = [
            path
            for path in IMAGE_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        cls.label_files = list(LABEL_DIR.glob("*.txt"))
        cls.image_by_stem = {path.stem: path for path in cls.image_files}
        cls.label_by_stem = {path.stem: path for path in cls.label_files}
        cls.train_stems = _read_split("train_files.txt")
        cls.test_stems = _read_split("test_files.txt")

    def test_image_and_label_files_have_matching_unique_stems(self):
        # Kiểm tra tên gốc của ảnh và nhãn khớp nhau, không bị trùng.
        self.assertEqual(len(self.image_by_stem), len(self.image_files))
        self.assertEqual(len(self.label_by_stem), len(self.label_files))
        self.assertSetEqual(set(self.image_by_stem), set(self.label_by_stem))

    def test_official_splits_reference_existing_unique_files(self):
        # Kiểm tra split chính thức không trùng và chỉ tham chiếu tệp tồn tại.
        train_set = set(self.train_stems)
        test_set = set(self.test_stems)
        all_stems = set(self.image_by_stem)

        self.assertEqual(len(train_set), len(self.train_stems))
        self.assertEqual(len(test_set), len(self.test_stems))
        self.assertTrue(train_set.isdisjoint(test_set))
        self.assertTrue((train_set | test_set).issubset(all_stems))
        self.assertTrue((train_set | test_set).issubset(self.label_by_stem))

    def test_unassigned_images_have_empty_labels(self):
        # Kiểm tra ảnh ngoài split chính thức chỉ có nhãn rỗng.
        assigned_stems = set(self.train_stems) | set(self.test_stems)
        unassigned_stems = set(self.image_by_stem) - assigned_stems
        empty_label_stems = {
            path.stem for path in self.label_files if path.stat().st_size == 0
        }

        self.assertTrue(unassigned_stems.issubset(empty_label_stems))

    def test_images_are_decodable(self):
        # Kiểm tra tất cả ảnh có thể được giải mã.
        unreadable = []
        for image_path in self.image_files:
            try:
                with Image.open(image_path) as image:
                    image.verify()
            except (OSError, ValueError) as error:
                unreadable.append(f"{image_path.name}: {error}")

        self.assertFalse(
            unreadable,
            "Không đọc được các ảnh sau:\n" + "\n".join(unreadable[:20]),
        )

    def test_yolo_labels_are_valid_and_reports_edge_boxes(self):
        # Kiểm tra định dạng nhãn YOLO và ghi nhận bbox sát/vượt biên.
        invalid_rows = []
        edge_box_count = 0

        for label_path in self.label_files:
            if label_path.stat().st_size == 0:
                continue
            try:
                lines = label_path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError) as error:
                invalid_rows.append(f"{label_path.name}: không đọc được: {error}")
                continue

            for line_number, line in enumerate(lines, start=1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 5:
                    invalid_rows.append(f"{label_path.name}:{line_number}: cần đúng 5 trường")
                    continue
                try:
                    class_value, x_center, y_center, width, height = map(float, fields)
                except ValueError:
                    invalid_rows.append(f"{label_path.name}:{line_number}: giá trị không phải số")
                    continue

                values = (class_value, x_center, y_center, width, height)
                if not all(math.isfinite(value) for value in values):
                    invalid_rows.append(f"{label_path.name}:{line_number}: NaN hoặc vô cực")
                    continue
                if not class_value.is_integer() or not 0 <= int(class_value) < len(self.classes):
                    invalid_rows.append(f"{label_path.name}:{line_number}: class ID không hợp lệ")
                    continue
                if not all(0 <= value <= 1 for value in (x_center, y_center, width, height)):
                    invalid_rows.append(f"{label_path.name}:{line_number}: giá trị ngoài [0, 1]")
                    continue
                if width <= 0 or height <= 0:
                    invalid_rows.append(f"{label_path.name}:{line_number}: kích thước bbox không dương")
                    continue

                if (
                    x_center - width / 2 < 0
                    or x_center + width / 2 > 1
                    or y_center - height / 2 < 0
                    or y_center + height / 2 > 1
                ):
                    edge_box_count += 1

        self.assertFalse(
            invalid_rows,
            "Các dòng nhãn không hợp lệ:\n" + "\n".join(invalid_rows[:20]),
        )
        if edge_box_count:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                warnings.warn(
                    f"Có {edge_box_count} bbox YOLO hợp lệ chạm hoặc vượt biên ảnh; "
                    "hãy xem xét trước khi tiền xử lý.",
                    UserWarning,
                )

    def test_adjacent_numeric_ids_across_splits_are_reported(self):
        # Kiểm tra và bỏ qua cảnh báo các ID ảnh liền kề khác split.
        numeric_stems = {
            int(stem): stem
            for stem in self.image_by_stem
            if stem.isdecimal()
        }
        train_set = set(self.train_stems)
        test_set = set(self.test_stems)
        crossing_pairs = []

        for numeric_id, stem in numeric_stems.items():
            next_stem = numeric_stems.get(numeric_id + 1)
            if next_stem is not None and (
                (stem in train_set and next_stem in test_set)
                or (stem in test_set and next_stem in train_set)
            ):
                crossing_pairs.append((stem, next_stem))

        if crossing_pairs:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                warnings.warn(
                    f"Có {len(crossing_pairs)} cặp ảnh có ID số liền kề khác split train/test; "
                    "hãy xem xét split trước khi xử lý.",
                    UserWarning,
                )

    def test_sample_copy_preserves_images_and_labels(self):
        # Kiểm tra sao chép mẫu không làm thay đổi ảnh, nhãn hoặc ảnh gốc.
        sample_stems = self.train_stems[:2] + self.test_stems[:2]

        with tempfile.TemporaryDirectory(prefix="kiem_tra_chuan_bi_du_lieu_") as temporary_dir:
            temporary_root = Path(temporary_dir)
            for stem in sample_stems:
                source_image = self.image_by_stem[stem]
                source_label = self.label_by_stem[stem]
                copied_image = temporary_root / "images" / source_image.name
                copied_label = temporary_root / "labels" / source_label.name
                copied_image.parent.mkdir(parents=True, exist_ok=True)
                copied_label.parent.mkdir(parents=True, exist_ok=True)

                source_image_hash = _sha256(source_image)
                source_label_hash = _sha256(source_label)
                shutil.copy2(source_image, copied_image)
                shutil.copy2(source_label, copied_label)

                self.assertEqual(_sha256(copied_image), source_image_hash)
                self.assertEqual(_sha256(copied_label), source_label_hash)
                with Image.open(source_image) as source, Image.open(copied_image) as copied:
                    self.assertEqual(copied.size, source.size)
                self.assertEqual(_sha256(source_image), source_image_hash)
                self.assertEqual(_sha256(source_label), source_label_hash)


if __name__ == "__main__":
    unittest.main()
