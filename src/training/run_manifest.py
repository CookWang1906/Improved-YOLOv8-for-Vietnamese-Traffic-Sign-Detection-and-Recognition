from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    import torch

    TORCH_VERSION = torch.__version__
except Exception:
    TORCH_VERSION = "unknown"

try:
    import ultralytics

    ULTRALYTICS_VERSION = ultralytics.__version__
except Exception:
    ULTRALYTICS_VERSION = "unknown"


def git_commit_hash(repo_root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_hash(processed_root: Path, split_names: tuple[str, ...] = ("train", "val", "test")) -> str:
    parts: list[str] = []
    for split_name in split_names:
        image_dir = processed_root / split_name / "images"
        stems: list[str] = []
        if image_dir.is_dir():
            for path in sorted(image_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    stems.append(path.stem)
        parts.append(f"{split_name}:{','.join(stems)}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def write_run_manifest(
    run_dir: Path,
    *,
    seed: int,
    hyperparameters: dict[str, Any],
    device: str,
    checkpoint_path: Path | None,
    dataset_yaml_path: Path,
    processed_root: Path,
    repo_root: Path,
) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "commit_hash": git_commit_hash(repo_root),
        "dataset_yaml": str(dataset_yaml_path),
        "dataset_yaml_sha256": hash_file(dataset_yaml_path) if dataset_yaml_path.is_file() else None,
        "split_sha256": split_hash(processed_root),
        "seed": seed,
        "hyperparameters": hyperparameters,
        "device": device,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "checkpoint_exists": bool(checkpoint_path and checkpoint_path.is_file()),
        "python": platform.python_version(),
        "torch": TORCH_VERSION,
        "ultralytics": ULTRALYTICS_VERSION,
        "platform": platform.platform(),
    }
    manifest_path = run_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path
