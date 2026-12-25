"""Shared CLI option helpers."""

from __future__ import annotations

import os
import re
from pathlib import Path

import click

TIM_RES_VALUES = (
    "Month",
    "Day",
    "Hour",
    "Year",
    "3Hour",
    "6Hour",
    "8Day",
    "climatology-month",
    "climatology-year",
)
_TIM_RES_CANONICAL = {value.lower(): value for value in TIM_RES_VALUES}
_MULTI_MONTH_RE = re.compile(r"[1-9]\d*month")
_MULTI_HOUR_RE = re.compile(r"([1-9]\d*)hour", re.IGNORECASE)
UNRESOLVED_ENV_RE = re.compile(r"(\$\{?[A-Za-z_][A-Za-z0-9_]*\}?|%[A-Za-z_][A-Za-z0-9_]*%)")


class TimResParamType(click.ParamType):
    name = "Month|Day|Hour|Year|3Hour|6Hour|8Day|Nhour|Nmonth|climatology-month|climatology-year"

    def convert(self, value, param, ctx):
        text = str(value).strip()
        lowered = text.lower()
        if lowered in _TIM_RES_CANONICAL:
            return _TIM_RES_CANONICAL[lowered]
        if _MULTI_MONTH_RE.fullmatch(lowered):
            return lowered
        if hour_match := _MULTI_HOUR_RE.fullmatch(text):
            return f"{int(hour_match.group(1))}Hour"
        self.fail(f"{value!r} is not a supported time resolution", param, ctx)


TIM_RES_TYPE = TimResParamType()


def pasted_path(value: str) -> str:
    """Remove one matching pair of pasted quotes without interpreting Windows backslashes."""
    text = value.strip()
    if len(text) >= 2 and text[0] in {"'", '"'} and text[-1] == text[0]:
        return text[1:-1]
    return text


def expand_path(value: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(value))))


def expand_existing_directory(value: str | Path, label: str) -> Path:
    path = expand_path(value).resolve()
    if not path.exists():
        raise click.ClickException(f"{label} does not exist: {path}")
    if not path.is_dir():
        raise click.ClickException(f"{label} must be a directory: {path}")
    return path


def reference_directory(value: str | Path) -> Path:
    """Validate the chosen location before asking to create it."""
    if not str(value).strip() or str(value) == "/path/to/reference/root":
        raise click.ClickException("Enter a reference data root directory.")
    path = expand_path(value)
    if UNRESOLVED_ENV_RE.search(str(path)):
        raise click.ClickException(f"Reference data root contains unresolved environment variable: {value}")
    if str(path).startswith("~"):
        raise click.ClickException(f"Cannot expand home directory: {value}")
    try:
        if (path.exists() or path.is_symlink()) and not path.is_dir():
            raise click.ClickException(f"Reference data root must be a directory: {path}")
        return path.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(f"Cannot access reference data root {path}: {exc}") from exc


def ensure_reference_directory(root: Path) -> bool:
    """Return False when the user declines creation."""
    from openbench.cli._wizard import confirm

    try:
        if root.is_dir():
            return True
        click.echo(f"  Reference data root does not exist: {root}")
        if not confirm("  Create this directory?", default=False):
            return False
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise click.ClickException(f"Could not create reference data root {root}: {exc}") from exc
    click.echo(f"  Created reference data root: {root}")
    return True


def remote_not_implemented_message(profile: str | None = None) -> str:
    target = f" for '{profile}'" if profile else ""
    return (
        f"Remote execution not yet implemented{target}. "
        "Remote execution is not implemented in the CLI yet. "
        "Install colm-openbench[remote] and use openbench gui for remote execution."
    )
