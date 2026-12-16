"""Simulation year coverage for check, without loading simulation fields."""

from __future__ import annotations

from pathlib import Path

from openbench.data.file_lookup import is_dated_directory, prefix_candidates
from openbench.data.registry._filename_dates import _filename_split_match, _is_year_range_endpoint


def time_years(nc, *, deep: bool) -> tuple[int, int] | None:
    """Decode CF time bounds in an already open Dataset, respecting its calendar."""
    import netCDF4
    import numpy as np

    time = nc.variables.get("time")
    if time is None or not getattr(time, "size", 0) or time.ndim > 1:
        return None
    units = str(getattr(time, "units", ""))
    if "since" not in units.lower().split():
        return None
    try:
        if deep or time.ndim == 0:
            # Read only the 1-D CF axis, with bounded memory even for sub-hourly files.
            low = high = None
            block = 65536
            for start in range(0, time.size, block):
                raw = time[start : start + block] if time.ndim else time[()]
                values = np.ma.asarray(raw).compressed()
                values = values[np.isfinite(values)]
                if values.size:
                    low = values.min() if low is None else min(low, values.min())
                    high = values.max() if high is None else max(high, values.max())
            if low is None:
                return None
            bounds = [low, high]
        else:
            first = time[0]
            last = time[-1] if time.size > 1 else first
            if np.ma.is_masked(first) or np.ma.is_masked(last) or not (np.isfinite(first) and np.isfinite(last)):
                return None
            bounds = [first, last]
        dates = netCDF4.num2date(bounds, units=units, calendar=getattr(time, "calendar", "standard"))
        return min(d.year for d in dates), max(d.year for d in dates)
    except (OSError, ValueError, TypeError, RuntimeError, IndexError, OverflowError):
        return None  # An unsupported time axis gives no evidence of a coverage error.


def _named_year(path: Path, root: Path, prefix: str, suffix: str) -> int | None:
    stem = path.stem[len(prefix) : len(path.stem) - len(suffix)]
    match = _filename_split_match(stem)
    if match and not _is_year_range_endpoint(stem, match):
        return int(match.group("year"))
    if not stem:
        try:
            folders = path.relative_to(root).parts[:-1]
        except ValueError:
            return None  # An unrelated root (including a different drive) provides no date evidence.
        for part in folders:
            if is_dated_directory(part):
                return int(part[:4])
    return None


def simulation_years(root: Path, inventory: list[str], values: dict, *, mode: str) -> list[int] | None:
    """Use dated names in quick mode and inspect each matching time axis in deep mode."""
    from openbench.cli._check_headers import read_header

    single = str(values["data_groupby"]).lower() == "single"
    suffix = values["suffix"] or ""
    prefixes = sorted(prefix_candidates(values["prefix"] or "", values.get("prefix_fallback")), key=len, reverse=True)
    matches: dict[str, int | None] = {}
    for filename in inventory:
        path = Path(filename)
        if not path.stem.endswith(suffix):
            continue
        for prefix in prefixes:
            if not path.stem.startswith(prefix):
                continue
            if single and (path.parent != root or ((prefix or suffix) and path.stem != prefix + suffix)):
                continue
            if (
                not single
                and not prefix
                and not values.get("compute")
                and path.stem != suffix
                and not path.stem[:4].isdigit()
            ):
                # A bare yearly pattern reads YYYY*, not unrelated streams with dates
                # elsewhere in their names. Computed variables may span those streams.
                continue
            matches[filename] = None if single else _named_year(path, root, prefix, suffix)
            break

    if values.get("compute"):
        # A primary stream can end before a differently named fallback starts.
        for name in inventory:
            if name not in matches:
                matches[name] = None if single else _named_year(Path(name), root, "", "")

    if mode == "quick" and sum(year is None for year in matches.values()) > 2:
        # Sampling an arbitrary subset of undated files could falsely reject the project.
        return None
    years: list[int] = []
    for filename, year in matches.items():
        if mode == "deep" or year is None:
            header = read_header(filename, mode)
            if header and header.years:
                years.extend(header.years)
                continue
        if year is not None:
            years.append(year)
        elif mode == "quick":
            return None
    return [min(years), max(years)] if years else None
