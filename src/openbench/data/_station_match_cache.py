"""Short-lived station matching results shared by phases of one evaluation."""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


station_axes: ContextVar[dict | None] = ContextVar("station_axes", default=None)
_MATCHES: ContextVar[dict | None] = ContextVar("station_matches", default=None)
# A fixed entry count churns on sequential passes over many small pairs.
# Charge each row for the tuple and integers in its file identity as well.
_MAX_CACHE_BYTES = 64 * 1024**2
_STAMP_BYTES = 320


class _StationFields(dict):
    used = 0


_FIELDS: ContextVar[_StationFields | None] = ContextVar("station_fields", default=None)


@contextmanager
def station_match_session(*, reuse_fields=True):
    """Keep matches local to this run, including its Dask suitability check."""
    token = _MATCHES.set({})
    axes_token = station_axes.set({})
    fields_token = _FIELDS.set(_StationFields() if reuse_fields else None)
    try:
        yield
    finally:
        _FIELDS.reset(fields_token)
        station_axes.reset(axes_token)
        _MATCHES.reset(token)


def file_stamp(path):
    stat = os.stat(path)
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def station_field_key(path):
    if _FIELDS.get() is not None:
        try:
            return os.path.abspath(path), file_stamp(path)
        except OSError:
            pass
    return None


def remember_station_field(key, dataset):
    """Retain only small, plain station files before datum correction and alignment."""
    fields = _FIELDS.get()
    if fields is None or key is None or key in fields or len(dataset.data_vars) != 1:
        return
    # Charge xarray indexes and metadata separately from the numeric payload.
    size = dataset.nbytes + 16 * 1024
    if size > 256 * 1024 or fields.used + size > _MAX_CACHE_BYTES:
        return
    if "time" not in dataset.coords or not dataset.time.encoding.get("units"):
        return
    if any(v.dtype.kind not in "biufM" for v in dataset.variables.values()):
        return
    dataset.load()
    if station_field_key(key[0]) == key:
        fields[key] = next(iter(dataset.data_vars.values())).copy(deep=True)
        fields.used += size


def cached_station_field(path, name):
    fields = _FIELDS.get()
    if not fields:
        return None
    if isinstance(name, (list, tuple)) and len(name) == 1:
        name = name[0]
    field = fields.get(station_field_key(path))
    if field is not None and isinstance(name, str) and field.name == name:
        return field.copy(deep=True)
    return None


def _station_file_stamps(frame: pd.DataFrame):
    try:
        return tuple(file_stamp(p) for p in frame["ref_dir"].unique())
    except OSError:
        return None


def lookup_match(list_path: str, key: tuple):
    matches = _MATCHES.get()
    if matches is None or list_path not in matches:
        return None
    # Invalidate before rewriting a shared scratch directory, even if the
    # new match later fails and leaves only part of the previous output.
    previous, frame, stamps, _ = matches[list_path]
    if previous != key or stamps != _station_file_stamps(frame):
        del matches[list_path]
        return None
    return frame


def remember_match(list_path: str, key: tuple, frame: pd.DataFrame) -> None:
    matches = _MATCHES.get()
    if matches is None:
        return
    matches.pop(list_path, None)
    size = int(frame.memory_usage(index=True, deep=True).sum()) + len(frame) * _STAMP_BYTES + 1024
    # Prefer the existing working set if a new result would exceed the budget.
    # Evicting it here would make the next pass continually miss by one.
    if size + sum(entry[3] for entry in matches.values()) > _MAX_CACHE_BYTES:
        return
    stamps = _station_file_stamps(frame)
    if stamps is not None:
        matches[list_path] = key, frame, stamps, size
