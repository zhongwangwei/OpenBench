"""Short-lived station matching results shared by phases of one evaluation."""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


_MATCHES: ContextVar[dict | None] = ContextVar("station_matches", default=None)
# A fixed entry count churns on sequential passes over many small pairs.
# Charge each row for the tuple and integers in its file identity as well.
_MAX_CACHE_BYTES = 64 * 1024**2
_STAMP_BYTES = 320


@contextmanager
def station_match_session():
    """Keep matches local to this run, including its Dask suitability check."""
    token = _MATCHES.set({})
    try:
        yield
    finally:
        _MATCHES.reset(token)


def file_stamp(path):
    stat = os.stat(path)
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _station_file_stamps(frame: pd.DataFrame):
    try:
        return tuple(file_stamp(p) for p in frame["ref_dir"])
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
