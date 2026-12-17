"""Read files formerly written with the platform's default text encoding."""

from codecs import BOM_UTF8
from pathlib import Path


def read_legacy_text(path: Path) -> str:
    """Prefer UTF-8 and honor a BOM. Only old, unmarked files may use the locale."""
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        if raw.startswith(BOM_UTF8):
            raise
        return path.read_text(encoding="locale")
