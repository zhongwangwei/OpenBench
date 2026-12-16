"""Local receipts for automatic downloads and pins for interrupted transfers."""

from __future__ import annotations

import hashlib
import json
import logging
import stat
from pathlib import Path

from openbench.config.schema import is_simple_project_name
from openbench.util.exceptions import DataProcessingError

_PENDING = ".openbench-zenodo-pending.json"
_MAX_RECEIPT_BYTES = 16 * 1024 * 1024


def _project_dir(cfg) -> Path:
    if not is_simple_project_name(cfg.project.name):
        raise DataProcessingError("Project name must be a simple directory name")
    return Path(cfg.project.output_dir) / cfg.project.name


def _write(path: Path, data: dict) -> None:
    from openbench.util.netcdf import write_file_atomic

    payload = json.dumps(data, separators=(",", ":")).encode()
    if len(payload) > _MAX_RECEIPT_BYTES:
        raise DataProcessingError(f"Zenodo metadata too large for {path}")
    write_file_atomic(path, lambda tmp: tmp.write_bytes(payload))


def _read(path: Path) -> dict | None:
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise DataProcessingError(f"Expected a regular Zenodo metadata file: {path}")
        with path.open("rb") as stream:
            raw = stream.read(_MAX_RECEIPT_BYTES + 1)
        if len(raw) > _MAX_RECEIPT_BYTES:
            raise DataProcessingError(f"Zenodo metadata too large for {path}")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("expected a mapping")
        return data
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError) as exc:
        raise DataProcessingError(f"Cannot restore Zenodo versions from {path}: {exc}") from exc


def _manifest_sha256(path: Path) -> str | None:
    """Identify the manifest predating a transfer, even on coarse timestamp filesystems."""
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise DataProcessingError(f"Expected a regular run manifest: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise DataProcessingError(f"Cannot read run manifest {path}: {exc}") from exc


def saved_references(cfg, *, resume: bool) -> dict:
    # A render uses the completed evaluation, never a subsequent interrupted transfer.
    directory = _project_dir(cfg)
    path = directory / "run_manifest.json"
    pending_path = directory / _PENDING
    pending = None
    if resume:
        # A crash between replacing the manifest and removing the older pins
        # must not roll the next resume back. Rendering never clears a newer transfer.
        try:
            pending_time = pending_path.lstat().st_mtime_ns
            manifest_time = path.stat().st_mtime_ns if path.exists() else None
            if manifest_time is None or pending_time >= manifest_time:
                pending = _read(pending_path)
            if pending is not None and manifest_time == pending_time:
                # Only resume a tied transfer if the prior manifest is still in place.
                if "previous_manifest_sha256" not in pending:
                    logging.getLogger(__name__).warning(
                        "Legacy Zenodo pins and run manifest have the same timestamp. Using %s.", path
                    )
                    pending = None
                elif pending["previous_manifest_sha256"] != _manifest_sha256(path):
                    pending = None
        except FileNotFoundError:
            pass
    if pending is not None:
        if pending.get("project") != str(directory.resolve()):
            raise DataProcessingError(f"Zenodo transfer pins belong to another project: {directory}")
        saved = pending.get("zenodo_references")
    else:
        try:
            saved = json.loads(path.read_text(encoding="utf-8")).get("zenodo_references", {})
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, AttributeError, RecursionError) as exc:
            raise DataProcessingError(f"Cannot restore Zenodo versions from {path}: {exc}") from exc
    if not isinstance(saved, dict) or any(not isinstance(group, dict) for group in saved.values()):
        raise DataProcessingError(f"Invalid Zenodo versions in {directory}")
    return saved


def save_pending(cfg, versions: dict, automatic: dict[Path, list[tuple[str, str]]]) -> None:
    # Never treat other files mentioned in the remote manifest as downloads.
    directory = _project_dir(cfg)
    pins = {name: {var: entry.copy() for var, entry in group.items()} for name, group in versions.items()}
    for path, bindings in automatic.items():
        for dataset, variable in bindings:
            pins[dataset][variable].setdefault("_pending_files", []).append(str(path.absolute()))
    _write(
        directory / _PENDING,
        {
            "project": str(directory.resolve()),
            "previous_manifest_sha256": _manifest_sha256(directory / "run_manifest.json"),
            "zenodo_references": pins,
        },
    )


def clear_pending(output_dir: Path) -> None:
    (output_dir / _PENDING).unlink(missing_ok=True)


def _receipt_path(directory: Path, publication: str) -> Path:
    key = hashlib.sha256(publication.encode()).hexdigest()
    return directory / f".openbench-zenodo-{key}.json"


def _receipt_data(path: Path, publication: str) -> tuple[dict[str, str | dict[str, str]], dict[str, dict]]:
    data = _read(path)
    if data is None:
        return {}, {}
    installed, versions = data.get("installed"), data.get("versions")

    def valid(key):
        return (
            isinstance(key, str)
            and isinstance(versions.get(key), dict)
            and versions[key].get("manifest_dataset") == publication
        )

    if (
        data.get("dataset") != publication
        or not isinstance(installed, dict)
        or not isinstance(versions, dict)
        or not all(
            Path(name).name == name
            and name.lower().endswith((".nc", ".nc4"))
            and (
                valid(key)
                or (
                    isinstance(key, dict)
                    and key
                    and all(variable and valid(digest) for variable, digest in key.items())
                )
            )
            for name, key in installed.items()
        )
    ):
        raise DataProcessingError(f"Invalid Zenodo download receipt: {path}")
    return installed, versions


def read_receipt(directory: Path, publication: str, variable: str) -> dict[str, dict]:
    """Resolve a variable's pins, including old filename-only receipts."""
    installed, versions = _receipt_data(_receipt_path(directory, publication), publication)
    result = {}
    for name, binding in installed.items():
        key = binding.get(variable.casefold()) if isinstance(binding, dict) else binding
        # A known file without this variable is still managed. The caller
        # must not treat an unrecognised binding as an independent native file.
        entry = versions[key] if key is not None else {}
        if isinstance(binding, str) and "file" in entry:
            entry = {**entry, "_legacy_file": True}
        result[name] = entry
    return result


def record_install(destination: Path, dataset: str, variable: str, version: dict) -> None:
    """Bind the file and all its published variable ranges in one locked update."""
    from openbench.data.registry.scanner import _catalog_write_lock

    publication = version.get("manifest_dataset", dataset)
    path = _receipt_path(destination.parent, publication)
    with _catalog_write_lock(path):
        installed, versions = _receipt_data(path, publication)
        entry = {**version, "manifest_dataset": publication}

        def store(item):
            key = hashlib.sha256(json.dumps(item, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            versions[key] = item
            return key

        if "file" in entry:
            bindings = {}
            for name, span in entry.get("shared_coverage", {}).items():
                bindings[name.casefold()] = store({**entry, "file": {**entry["file"], "coverage": span}})
            bindings[variable.casefold()] = store(entry)
            installed[destination.name] = bindings
        else:
            installed[destination.name] = store(entry)
        # Other years or other variables may still need an earlier version.
        used = {
            key
            for binding in installed.values()
            for key in (binding.values() if isinstance(binding, dict) else (binding,))
        }
        versions = {key: versions[key] for key in used}
        _write(path, {"dataset": publication, "installed": installed, "versions": versions})
