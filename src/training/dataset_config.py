"""Helpers for resolving portable YOLO dataset configuration files."""

from contextlib import contextmanager
from pathlib import Path
import tempfile
from typing import Iterator

import yaml


@contextmanager
def resolved_dataset_yaml(config_path: Path) -> Iterator[Path]:
    """Yield a temporary YAML with its dataset root resolved from the source YAML.

    Ultralytics may resolve a missing relative dataset path against its global
    datasets directory rather than the directory containing the YAML. The
    project-generated YAML stores paths relative to configs/dataset.yaml,
    so make that root absolute before passing the config to Ultralytics.
    """
    config_path = Path(config_path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dataset YAML: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Cấu hình dataset YAML không hợp lệ: {config_path}")

    configured_root = config.get("path")
    if configured_root:
        dataset_root = Path(configured_root).expanduser()
        if not dataset_root.is_absolute():
            dataset_root = (config_path.parent / dataset_root).resolve()
    else:
        dataset_root = config_path.parent

    config["path"] = str(dataset_root)

    with tempfile.TemporaryDirectory(prefix="yolo-dataset-config-") as temp_dir:
        resolved_path = Path(temp_dir) / config_path.name
        resolved_path.write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        yield resolved_path
