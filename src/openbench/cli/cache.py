"""openbench cache commands."""

from __future__ import annotations

import json
import re
import stat
from pathlib import Path

import click


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} GiB"


def _locations(cache_dir, *, legacy_regrid=False):
    from openbench.config.user_settings import get_user_config_dir
    from openbench.data.regrid.methods.conservative import _weights_disk_cache_dir

    root = get_user_config_dir() / "cache"
    regrid = cache_dir or _weights_disk_cache_dir()
    weights = r"weights-.+\.npz" if legacy_regrid else r"weights-[a-f0-9]{64}\.npz"
    return {
        "regrid": (Path(regrid).expanduser() if regrid else None, weights),
        "sim-scan": (root / "sim-scan", r"[a-f0-9]{64}\.json"),
        "merged-stations": (root / "merged-stations", r"[a-f0-9]{64}\.npz"),
        "headers": (root / "headers", r"header-[a-f0-9]{3}\.json"),
    }


def _snapshot(folder, pattern):
    files: dict[Path, tuple[int, ...]] = {}
    if folder is None or folder.is_symlink() or not folder.is_dir():
        return files
    try:
        for path in folder.iterdir():
            if re.fullmatch(pattern, path.name):
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    files[path] = (info.st_size, info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
    except OSError as exc:
        raise click.ClickException(f"Cannot inspect {folder}: {exc}") from exc
    return files


def _summary(files):
    return {"files": len(files), "bytes": sum(stamp[0] for stamp in files.values())}


def _show(family, folder, summary):
    title = "Regrid weight" if family == "regrid" else family
    click.echo(f"{title} cache: {folder or '(unset)'}")
    click.echo(f"  Files: {summary['files']}")
    click.echo(f"  Size: {_format_bytes(summary['bytes'])}")


@click.group()
def cache():
    """Manage OpenBench runtime caches."""


@cache.command("status")
@click.option("--regrid", "include_regrid", is_flag=True, help="Show conservative regrid weight cache status.")
@click.option("--dir", "cache_dir", type=click.Path(file_okay=False), default=None, help="Regrid cache directory.")
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON.")
def status(include_regrid, cache_dir, as_json):
    """Show all caches without pruning. Explicit --regrid applies configured retention."""
    if cache_dir and not include_regrid:
        raise click.UsageError("--dir requires --regrid.")
    locations = _locations(cache_dir)
    if include_regrid:
        from openbench.data.regrid.methods.conservative import prune_weight_disk_cache

        summaries = {"regrid": prune_weight_disk_cache(cache_dir)}
    else:
        summaries = {family: _summary(_snapshot(*args)) for family, args in locations.items()}
    if as_json:
        click.echo(json.dumps(summaries, indent=2, sort_keys=True))
        return
    for family, summary in summaries.items():
        _show(family, locations[family][0], summary)
        if summary.get("removed_files"):
            click.echo(f"  Pruned: {summary['removed_files']} file(s), {_format_bytes(summary['removed_bytes'])}")


@cache.command("clear")
@click.option("--regrid", "clear_regrid", is_flag=True, help="Clear conservative regrid weight disk cache.")
@click.option("--dir", "cache_dir", type=click.Path(file_okay=False), default=None, help="Regrid cache directory.")
@click.option("--yes", "assume_yes", "-y", is_flag=True, help="Delete without confirmation.")
def clear(clear_regrid, cache_dir, assume_yes):
    """Choose a cache, review its location and size, and confirm deletion."""
    from openbench.cli import _wizard

    if not clear_regrid and (assume_yes or cache_dir):
        raise click.UsageError("--yes and --dir require --regrid.")

    locations = _locations(cache_dir, legacy_regrid=clear_regrid)
    family = "regrid"
    while True:
        if not clear_regrid:
            for i, key in enumerate(locations, 1):
                click.echo(f"  [{i}] {key}")
            try:
                choice = _wizard.prompt("Select cache (0 to cancel)", type=click.IntRange(0, len(locations)), default=0)
            except _wizard.BackRequested:
                return
            if not choice:
                return
            family = list(locations)[choice - 1]
        folder, pattern = locations[family]
        files = _snapshot(folder, pattern)
        if clear_regrid:
            if not assume_yes:
                click.confirm(f"Delete regrid weight cache files in {folder or '(unset)'}?", abort=True)
            break
        _show(family, folder, _summary(files))
        if not files:
            return
        try:
            if not _wizard.confirm("Delete the listed cache files?", default=False):
                return
            break
        except _wizard.BackRequested:
            continue

    # Only remove unchanged entries from the preview, even if another run
    # refreshed the cache while the user was reading the prompt.
    current = _snapshot(folder, pattern)
    removed = 0
    for path, stamp in files.items():
        if current.get(path) == stamp:
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise click.ClickException(f"Cannot remove {path}: {exc}") from exc
            removed += 1
    if family == "regrid":
        from openbench.data.regrid.methods.conservative import clear_weight_cache

        clear_weight_cache()
        if clear_regrid and removed == len(files):
            click.echo("Regrid weight cache cleared")
            return
    click.echo(f"Removed {removed} file(s). Skipped {len(files) - removed} changed or missing file(s).")
