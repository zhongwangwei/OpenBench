"""Custom data filters for complex variable processing.

Three variable resolution mechanisms (priority high → low):
1. compute: YAML expression in model_catalog.yaml (pip/conda safe)
2. filter:  Python file in user directory (pip/conda safe)
3. direct:  ds[varname] extraction (pip/conda safe)

User extensions live in ~/.openbench/custom/ or OPENBENCH_CUSTOM_DIR.
"""

import importlib.util
import logging
import os
import re
from pathlib import Path
from types import ModuleType
from typing import Optional

logger = logging.getLogger(__name__)


def _get_user_custom_dir() -> Path:
    """Get the user custom filter directory."""
    env_dir = os.environ.get("OPENBENCH_CUSTOM_DIR")
    if env_dir:
        return Path(env_dir)
    from openbench.config.user_settings import get_user_config_dir

    return get_user_config_dir() / "custom"


def _is_user_filter(path: Path) -> bool:
    """Ignore only proven untouched copies installed by older init versions."""
    if not path.is_file():
        return False
    from openbench.config.user_settings import _file_sha256, _read_seed_manifest

    if path.parent.name != "custom":
        return True
    entry = _read_seed_manifest(path.parent.parent).get(f"custom/{path.name}")
    return not (isinstance(entry, dict) and entry.get("sha256") == _file_sha256(path))


def load_filter(name: str) -> Optional[ModuleType]:
    """Search the user's directory for an exact or versionless spelling."""
    user_dir = _get_user_custom_dir()
    for candidate in dict.fromkeys((name, re.sub(r"[\d.]+$", "", name))):
        if not candidate:
            continue
        user_file = user_dir / f"{candidate}_filter.py"
        if _is_user_filter(user_file):
            spec = importlib.util.spec_from_file_location(f"openbench_user_filter.{candidate}_filter", user_file)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load user filter: {user_file}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            logger.debug("Loaded user filter: %s", user_file)
            return mod
    return None


def _filter_candidates(name: str):
    base = re.sub(r"[\d.]+$", "", name)
    candidates = [name, base]
    if name.casefold() in {"colm", "colm2024"}:
        candidates.extend(("CoLM", "CoLM2024"))
    return tuple(dict.fromkeys(filter(None, candidates)))


def has_variable_filter(name: str) -> bool:
    """Check for a possible extension without executing it during read planning."""
    folder = _get_user_custom_dir()
    return any(_is_user_filter(folder / f"{key}_filter.py") for key in _filter_candidates(name))


def variable_filter(name: str):
    """Use the requested custom filter first, including the legacy CoLM2024 spelling."""
    module = load_filter(name)
    for candidate in _filter_candidates(name):
        if candidate != name and module is None:
            module = load_filter(candidate)
        fn = getattr(module, f"filter_{candidate}", None)
        if callable(fn):
            return module, fn
    if module is not None:
        raise AttributeError(f"No filter function for {name}")
    return None, None
