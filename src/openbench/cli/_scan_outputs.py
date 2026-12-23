"""Validate destinations and publish simulation scan artifacts with rollback."""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import click

_INVENTORY = ".openbench-station-files.json"


class UnmanagedStationDirectory(click.ClickException):
    """An existing output contains files that the scanner must preserve."""


def _path_key(path: Path) -> Path:
    resolved = path.resolve()
    if sys.platform == "darwin":
        return Path(unicodedata.normalize("NFD", str(resolved)).casefold())
    return resolved


def _overlap(a: Path, b: Path) -> bool:
    return a.is_relative_to(b) or b.is_relative_to(a)


def _is_link(path: Path) -> bool:
    # Directory junctions are not symlinks on Windows.
    return path.is_symlink() or (
        os.name == "nt"
        and path.exists()
        and bool(getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    )


def validate_destinations(sim: Path, report: Path | None, station: Path | None, inputs) -> None:
    """Run before creating any directory, including parents of staging areas."""
    from openbench.config.user_settings import get_user_settings_path
    from openbench.data.coordinates import is_nc_name
    from openbench.data.registry.manager import (
        get_legacy_reference_profiles_path,
        get_writable_model_catalog_path,
        get_writable_reference_catalog_path,
        get_writable_reference_profiles_path,
    )

    outputs = [sim] if report is None else [sim, report]
    output_keys = [_path_key(path) for path in outputs]
    if report is not None and (_overlap(*output_keys) or (sim.exists() and report.exists() and sim.samefile(report))):
        raise click.ClickException("--output and --report must be different files.")
    for path in outputs:
        # Case-insensitive filesystems can resolve noncanonical WRF and CHRTOUT spellings.
        data_file = is_nc_name(path.name.lower()) or is_nc_name(path.name.upper()) or path.suffix.lower() == ".bin"
        if _is_link(path) or (path.exists() and (not path.is_file() or data_file)):
            raise click.ClickException(f"Refusing to overwrite a link, directory, NetCDF or binary file: {path}")
    destinations = output_keys.copy()
    if station is not None:
        destinations.append(_path_key(station))
    for config in (
        get_writable_model_catalog_path(),
        get_writable_reference_catalog_path(),
        get_writable_reference_profiles_path(),
        get_legacy_reference_profiles_path(),
        get_user_settings_path(),
    ):
        for suffix in ("", ".bak", ".lock"):
            protected = _path_key(Path(str(config) + suffix))
            if any(_overlap(key, protected) for key in destinations):
                raise click.ClickException(
                    f"Scan output conflicts with a protected catalog, profile or settings path: {config}{suffix}"
                )
    if station is None:
        return
    key = _path_key(station)
    if _path_key(Path.cwd()).is_relative_to(key):
        raise click.ClickException("--station-output cannot replace the working directory or its parents.")
    if any(_overlap(key, _path_key(root)) for root in inputs):
        raise click.ClickException(f"--station-output must be separate from simulation input directories: {station}")
    if any(_overlap(key, output_key) for output_key in output_keys):
        raise click.ClickException("--station-output must be separate from --output and --report.")
    _check_station_directory(station)


def _inventory(root: Path) -> dict[str, list[int] | None]:
    """Only enumerate generated artifacts, never walk an input tree or follow links."""
    records: dict[str, list[int] | None] = {}
    pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                path = directory / entry.name
                info = entry.stat(follow_symlinks=False)
                if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    raise click.ClickException(f"Unsafe link inside --station-output: {path}")
                key = path.relative_to(root).as_posix()
                if stat.S_ISDIR(info.st_mode):
                    records[key] = None
                    pending.append(path)
                elif not stat.S_ISREG(info.st_mode):
                    raise click.ClickException(f"Unexpected file inside --station-output: {path}")
                elif key != _INVENTORY:
                    records[key] = [info.st_size, info.st_mtime_ns]
    return records


def mark_station_directory(root: Path) -> None:
    (root / _INVENTORY).write_text(json.dumps({"version": 1, "files": _inventory(root)}), encoding="utf-8")


def _check_station_directory(root: Path) -> None:
    if _is_link(root) or (root.exists() and not root.is_dir()):
        raise click.ClickException(f"--station-output must be a dedicated directory, not a file or link: {root}")
    if not root.exists() or not any(root.iterdir()):
        return
    marker = root / _INVENTORY
    if marker.is_file() and not marker.is_symlink():
        try:
            saved = json.loads(marker.read_bytes())
        except (ValueError, RecursionError):
            saved = None
        if saved == {"version": 1, "files": _inventory(root)}:
            return
    raise UnmanagedStationDirectory(
        f"Refusing to replace an unmanaged or changed directory: {root}. Choose a new --station-output directory."
    )


@contextmanager
def publish_artifact(source: Path, target: Path):
    """Install one staged output. Keep the previous version until the whole scan commits."""
    directory = source.is_dir()
    if directory:
        _check_station_directory(target)
    backup = None
    if target.exists():
        if not directory:
            source.chmod(target.stat().st_mode & 0o777)
        backup = target.with_name(f".{target.name}.old.{uuid4().hex}")
        os.replace(target, backup)
    try:
        os.replace(source, target)
        try:
            yield
        except BaseException:
            os.replace(target, source)
            raise
    except BaseException:
        if backup is not None:
            try:
                os.replace(backup, target)
            except OSError as error:
                raise click.ClickException(
                    f"Cannot restore {target}. Previous output kept at {backup}: {error}"
                ) from error
        raise
    if backup is not None:
        try:
            if directory:
                # Never discard files added or changed while this scan was running.
                _check_station_directory(backup)
                shutil.rmtree(backup)
            else:
                backup.unlink()
        except (OSError, click.ClickException):
            click.echo(f"Kept previous output at {backup}", err=True)
