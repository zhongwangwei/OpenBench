"""Bounded aggregation of regularly spaced snapshots on a Gregorian calendar."""

from __future__ import annotations

import calendar
from math import prod
from datetime import datetime, timedelta

import numpy as np

_MAX_OUTPUT_BYTES = 32 * 1024**2


class PartialMonth(list[datetime]):
    """A single midpoint label cannot reconstruct both clipped month edges."""

    def __init__(self, start: datetime, end: datetime):
        super().__init__([start + (end - start) / 2])
        self.bounds = [(start, end)]


def month_windows(year):
    """Gregorian windows shared by boundary snapshots and interval-labelled grids."""
    for month in range(1, 13):
        yield datetime(year, month, 1), calendar.monthrange(year, month)[1] * 24


def monthly_files(paths, year):
    """Propose batches only. The reader still checks every timestamp against its window."""
    from pathlib import Path

    from openbench.data.registry._filename_dates import _filename_split_match

    if len(paths) < 12:
        return None
    months: list[list[str]] = [[] for _ in range(12)]
    for path in paths:
        match = _filename_split_match(Path(path).stem)
        if not match or match["year"] != str(year) or not match["month"]:
            return None
        months[int(match["month"]) - 1].append(path)
    return months if all(months) else None


def _next_snapshot(records):
    try:
        return next(records)
    except StopIteration:
        raise ValueError("Missing snapshot before final year boundary") from None


def iter_snapshot_blocks(
    records, year, hours, target_hours, spatial_shape, fields, cumulative, increment, *, bounds=None
):
    """Yield at most one month at a time from validated, evenly spaced boundary samples.

    Readers supply (source, arrays) pairs from ``bounds[0]`` through ``bounds[1]`` inclusive
    (defaulting to Jan 1 through next Jan 1).
    Each instantaneous field has one precomputed value per sample. Running totals
    may have multiple components, each with its own reset/sign policy via
    increment(key, delta, source). Rates are expressed per day. Missing samples
    in any component propagate through the affected output intervals.
    """
    if (
        hours <= 0
        or 24 % hours
        or (target_hours is not None and (target_hours <= 0 or 24 % target_hours or target_hours % hours))
    ):
        raise ValueError("Snapshot and target intervals must divide each day into whole steps")
    records = iter(records)
    _, prev = _next_snapshot(records)
    # Budget the dense float64 outputs across all requested fields. One step is the minimum.
    block_steps = max(1, _MAX_OUTPUT_BYTES // max(1, 8 * prod(spatial_shape) * len(fields)))

    if bounds is not None and target_hours is not None:
        win_start, win_end = bounds
        total_sec = (win_end - win_start).total_seconds()
        if total_sec <= 0 or total_sec % (target_hours * 3600) != 0:
            raise ValueError(f"Snapshot bounds {win_start}..{win_end} must span whole {target_hours}h target steps")
        total_steps = int(total_sec // (target_hours * 3600))
        windows = [(win_start, total_steps * target_hours)]
    elif bounds is not None:
        win_start, win_end = bounds
        windows = []
        for m_start, month_hours in month_windows(year):
            m_end = m_start + timedelta(hours=month_hours)
            w_start = max(m_start, win_start)
            w_end = min(m_end, win_end)
            if w_end <= w_start:
                continue
            w_sec = (w_end - w_start).total_seconds()
            if w_sec % (hours * 3600) != 0:
                raise ValueError(
                    f"Monthly snapshot bounds {w_start}..{w_end} must span whole {hours}h source intervals"
                )
            windows.append((w_start, int(w_sec // 3600)))
        if not windows:
            raise ValueError(f"Monthly target requires at least one overlapping month inside {bounds}")
    else:
        windows = list(month_windows(year))

    for win_idx, (start, window_hours) in enumerate(windows):
        width = target_hours or window_hours
        count = width // hours
        steps = window_hours // width
        for offset in range(0, steps, block_steps):
            size = min(block_steps, steps - offset)
            out = {v: np.zeros((size, *spatial_shape)) for v in fields}
            if target_hours is not None:
                times = [start + timedelta(hours=(offset + i + 0.5) * width) for i in range(size)]
            elif width == calendar.monthrange(year, start.month)[1] * 24:
                times = [start.replace(day=15)]
            else:
                times = PartialMonth(start, start + timedelta(hours=width))
            for i in range(size):
                for _ in range(count):
                    path, cur = _next_snapshot(records)
                    for v, values in out.items():
                        keys = fields[v]
                        if v in cumulative:
                            for key in keys:
                                values[i] += increment(key, cur[key] - prev[key], path)
                        else:
                            values[i] += 0.5 * (prev[keys[0]] + cur[keys[0]])
                    prev = cur
            for v, values in out.items():
                values /= width / 24 if v in cumulative else count
            if win_idx == len(windows) - 1 and offset + size == steps:
                # Check for duplicate endpoints before the writer commits the final block.
                if next(records, None) is not None:
                    raise ValueError("Unexpected snapshot after final year boundary")
            yield times, out
