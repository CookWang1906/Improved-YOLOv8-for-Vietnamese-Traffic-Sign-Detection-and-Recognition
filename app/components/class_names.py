"""Vietnamese traffic sign class name mappings - loaded from data files."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASSES_FILE = PROJECT_ROOT / "data" / "raw-data" / "classes.txt"
CLASSES_VIE_FILE = PROJECT_ROOT / "data" / "raw-data" / "classes_vie.txt"

_CLASS_CODE: dict[int, str] = {}
_CLASS_NAME_VIE: dict[int, str] = {}
_CLASS_NAME_EN: dict[int, str] = {}
_LOADED = False


def _load() -> None:
    global _LOADED, _CLASS_CODE, _CLASS_NAME_VIE, _CLASS_NAME_EN
    if _LOADED:
        return

    try:
        with open(CLASSES_FILE, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                code = line.strip()
                if code:
                    _CLASS_CODE[i - 1] = code

        with open(CLASSES_VIE_FILE, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                name = line.strip()
                if name:
                    _CLASS_NAME_VIE[i - 1] = name

        _CLASS_NAME_EN = {k: v for k, v in _CLASS_CODE.items()}
        _LOADED = True
    except FileNotFoundError:
        # Fallback to empty dicts - functions will return defaults
        _LOADED = True


def get_class_code(cls_id: int) -> str:
    """Get class code for class ID (e.g., W.224)."""
    _load()
    return _CLASS_CODE.get(cls_id, str(cls_id))


def get_class_name_vie(cls_id: int) -> str:
    """Get Vietnamese name for class ID."""
    _load()
    return _CLASS_NAME_VIE.get(cls_id, f"Class {cls_id}")


def get_class_name_en(cls_id: int) -> str:
    """Get English name for class ID."""
    _load()
    return _CLASS_NAME_EN.get(cls_id, f"Class {cls_id}")


def get_all_class_codes() -> dict[int, str]:
    _load()
    return _CLASS_CODE.copy()


def get_all_class_names_vie() -> dict[int, str]:
    _load()
    return _CLASS_NAME_VIE.copy()