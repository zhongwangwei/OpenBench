"""Small persistent user settings for OpenBench CLI behavior."""

from __future__ import annotations

import os
import re
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import yaml

from openbench.config._legacy_text import read_legacy_text

SETTINGS_FILE_NAME = "settings.yaml"
USER_CONFIG_DIR_NAME = ".openbench"
_SEED_MANIFEST_NAME = ".seeded_defaults.yaml"


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_seed_manifest(base_dir: Path) -> dict:
    path = base_dir / _SEED_MANIFEST_NAME
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    except (UnicodeError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


def resolve_home_dir() -> Path:
    """Return the user home directory, with an optional ``$OPENBENCH_HOME`` override.

    Falls back to ``Path.home()`` (which honors ``$HOME`` on POSIX and
    ``%USERPROFILE%`` on Windows), so it remains monkeypatch-friendly in tests.
    """
    override = os.environ.get("OPENBENCH_HOME")
    return Path(override) if override else Path.home()


def get_user_config_dir(user_dir: str | Path | None = None) -> Path:
    """Return the per-user OpenBench config directory."""
    return Path(user_dir).expanduser() if user_dir is not None else resolve_home_dir() / USER_CONFIG_DIR_NAME


def get_user_settings_path(user_dir: str | Path | None = None) -> Path:
    """Return the persistent settings file path."""
    return get_user_config_dir(user_dir) / SETTINGS_FILE_NAME


def _read_settings(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(read_legacy_text(path))
    except FileNotFoundError:
        return {}
    except (UnicodeError, yaml.YAMLError) as exc:
        raise OSError(f"Cannot read {path}. Check the YAML and save it as UTF-8 before updating settings.") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise OSError(f"Cannot read {path}. Expected a YAML mapping.")
    return data


def load_user_settings(user_dir: str | Path | None = None) -> dict[str, Any]:
    """Read-only callers may use defaults when settings cannot be loaded."""
    try:
        return _read_settings(get_user_settings_path(user_dir))
    except OSError:
        return {}


def save_user_settings(settings: dict[str, Any], user_dir: str | Path | None = None) -> Path:
    """Atomically save user settings."""
    path = get_user_settings_path(user_dir)
    # A read failure must never turn a partial update into destructive replacement.
    _read_settings(path)
    return _write_settings(path, settings)


def _write_settings(path: Path, settings: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(settings, sort_keys=True, allow_unicode=True)
    with NamedTemporaryFile(
        "w", encoding="utf-8", delete=False, dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    ) as tmp:
        tmp.write(text)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)
    return path


def get_persisted_reference_root(user_dir: str | Path | None = None) -> str | None:
    """Return the saved reference root without consulting process env vars."""
    value = load_user_settings(user_dir).get("reference_root")
    if not isinstance(value, str) or not value.strip():
        return None
    return str(Path(os.path.expandvars(os.path.expanduser(value))).resolve())


_REF_ROOT_TOKEN_RE = re.compile(r"\$\{OPENBENCH_REF_ROOT\}|\$OPENBENCH_REF_ROOT\b|(?i:%OPENBENCH_REF_ROOT%)")


def expand_path_with_ref_root(
    path_value: object,
    *,
    ref_root: str | None = None,
    resolve_root_fn=None,
) -> str:
    """Expand env vars and user home while normalizing relative/empty ``OPENBENCH_REF_ROOT``."""
    raw = str(path_value)
    if "$" not in raw and "~" not in raw and "%" not in raw:
        return raw
    protected: dict[str, str] = {}
    if _REF_ROOT_TOKEN_RE.search(raw):
        if ref_root is None:
            env_value = os.environ.get("OPENBENCH_REF_ROOT")
            if env_value:
                ref_root = str(Path(os.path.expandvars(os.path.expanduser(env_value))).resolve())
            else:
                ref_root = (resolve_root_fn or resolve_reference_root)()
        if ref_root:
            raw = _REF_ROOT_TOKEN_RE.sub(lambda _m: ref_root, raw)
        elif os.environ.get("OPENBENCH_REF_ROOT") == "":

            def _protect(match: re.Match[str]) -> str:
                token = f"__OPENBENCH_REF_ROOT_UNSET_{len(protected)}__"
                protected[token] = match.group(0)
                return token

            raw = _REF_ROOT_TOKEN_RE.sub(_protect, raw)
    expanded = os.path.expanduser(os.path.expandvars(raw))
    for token, original in protected.items():
        expanded = expanded.replace(token, original)
    return expanded


def resolve_reference_root(user_dir: str | Path | None = None) -> str | None:
    """Return OPENBENCH_REF_ROOT, falling back to the persisted reference root."""
    env_value = os.environ.get("OPENBENCH_REF_ROOT")
    if env_value:
        return str(Path(os.path.expandvars(os.path.expanduser(env_value))).resolve())
    return get_persisted_reference_root(user_dir)


def remember_reference_root(ref_root: str | Path, user_dir: str | Path | None = None) -> Path:
    """Persist the default reference root for later commands."""
    path = get_user_settings_path(user_dir)
    settings = _read_settings(path)
    settings["reference_root"] = str(Path(ref_root).expanduser().resolve())
    return _write_settings(path, settings)
