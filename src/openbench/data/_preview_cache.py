"""Best-effort disk cache for bounded, file-local NetCDF previews."""

from __future__ import annotations

import json
import os
import stat
from contextvars import ContextVar
from datetime import datetime
from hashlib import blake2s

from openbench import __version__
from openbench.config.user_settings import get_user_config_dir
from openbench.data._station_match_cache import file_stamp

read_only = ContextVar("preview_read_only", default=False)
pending = ContextVar("pending_previews", default=None)
_MAX_BYTES = 64 * 1024
# A NUL cannot occur in a NetCDF field name.
_TAG = "\0"


def _encode(value):
    if isinstance(value, dict):
        return {k: _encode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_encode(v) for v in value]
    if isinstance(value, tuple):
        return {_TAG: "tuple", "v": [_encode(v) for v in value]}
    if isinstance(value, frozenset):
        return {_TAG: "fields", "v": sorted(value)}
    if isinstance(value, bytes):
        return {_TAG: "bytes", "v": value.hex()}
    if isinstance(value, datetime):
        return {_TAG: "datetime", "v": value.isoformat()}
    return value


def _scalar(value):
    import cftime
    import numpy as np

    if isinstance(value, cftime.datetime):
        parts = [value.year, value.month, value.day, value.hour, value.minute, value.second, value.microsecond]
        return {_TAG: "cf", "v": parts, "calendar": value.calendar, "zero": value.has_year_zero}
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    raise TypeError("Unsupported preview metadata")


def _decode(obj):
    if _TAG not in obj:
        return obj
    if obj[_TAG] == "cf":
        import cftime

        return cftime.datetime(*obj["v"], calendar=obj["calendar"], has_year_zero=obj["zero"])
    return {"fields": frozenset, "tuple": tuple, "bytes": bytes.fromhex, "datetime": datetime.fromisoformat}[obj[_TAG]](
        obj["v"]
    )


def _save(entry, data):
    from openbench.util.netcdf import write_file_atomic

    try:
        if not entry.parent.is_symlink() and not entry.is_symlink():
            write_file_atomic(entry, lambda tmp: tmp.write_bytes(data))
    except OSError:
        pass


def commit_previews():
    """Interactive scans publish metadata only after the user accepts the scan."""
    if entries := pending.get():
        for entry, data in entries.items():
            _save(entry, data)
        entries.clear()


def cached_preview(path, stamp, kind, read):
    """A slot collision can evict a preview, but never supply another file's metadata."""
    key = blake2s(os.fsencode(os.path.abspath(path)), person=b"preview1")
    slot = int(key.hexdigest()[:3], 16) % 1024
    family = ("station", "check", "sim-spacing", "sim-header").index(kind)
    key.update(f"\0{__version__}\0{kind}".encode())
    try:
        folder = get_user_config_dir() / "cache" / "headers"
        # Bound usage to 4096 slots without walking or pruning the directory.
        entry = folder / f"header-{family * 1024 + slot:03x}.json"
        if folder.is_symlink():
            entry = None
    except (OSError, RuntimeError):
        entry = None
    if entry is None:
        return read()
    key.update(str(stamp).encode())
    try:
        info = entry.lstat()
        if not stat.S_ISREG(info.st_mode):
            entry = None
        elif info.st_size <= _MAX_BYTES:
            with entry.open("rb") as stream:
                digest, body = json.loads(stream.read(_MAX_BYTES + 1))
            if blake2s(body.encode(), key=key.digest()).hexdigest() == digest:
                return json.loads(body, object_hook=_decode)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        pass

    result = read()
    if not result or entry is None or read_only.get():
        return result
    try:
        body = json.dumps(_encode(result), default=_scalar, allow_nan=False, separators=(",", ":"))
        digest = blake2s(body.encode(), key=key.digest()).hexdigest()
        data = json.dumps([digest, body]).encode()
        if len(data) <= _MAX_BYTES and stamp == file_stamp(path):
            entries = pending.get()
            if entries is None:
                _save(entry, data)
            elif len(entries) < 128:  # At most 8 MiB while waiting for confirmation.
                entries[entry] = data
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        pass
    return result
