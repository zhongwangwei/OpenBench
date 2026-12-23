"""Time-coordinate summaries for simulation discovery."""

from __future__ import annotations

from datetime import datetime
import re

from openbench.data.time_coverage import canonical_calendar

CF_UNITS = re.compile(r"(days|hours|minutes|seconds) since \d{4}-\d{1,2}-\d{1,2}(?:[ T]\d{1,2}:\d{1,2}:\d{1,2})?")


def raw_time_summary(raw, units: str, calendar: str) -> dict:
    """Keep the same raw cadence estimate across native and xarray reads."""
    import numpy as np

    info = {
        "calendar": canonical_calendar(calendar),
        "readable": True,
        "has_time": True,
        "time_size": int(raw.size),
        "time_units": units,
        "raw_time_units": units,
    }
    if np.issubdtype(raw.dtype, np.number):
        diffs = np.diff(raw.astype(float))
        if 28 <= len(raw) <= 31 and CF_UNITS.fullmatch(units):
            day = {"days": 1, "hours": 24, "minutes": 1440, "seconds": 86400}[units.split()[0]]
            if np.all(diffs == day):
                info["daily"] = True
        positive = diffs[np.isfinite(diffs) & (diffs > 0)]
        if positive.size:
            middle = positive.size // 2
            info["raw_time_step"] = float(np.partition(positive, middle)[middle])
    return info


def grid_time_info(nc) -> dict | None:
    """Read a simple CF clock from an open grid, deferring unusual axes to xarray."""
    import netCDF4
    import numpy as np

    try:
        axis = nc.variables["time"]
        if axis.dimensions != ("time",) or not 0 < len(axis) <= 366 * 24:
            return None
        if axis.dtype.kind not in "iuf" or {"scale_factor", "add_offset", "_Unsigned"} & set(axis.ncattrs()):
            return None
        units = getattr(axis, "units", "")
        calendar = getattr(axis, "calendar", "standard")
        noleap = calendar in {"noleap", "365_day"}
        if not CF_UNITS.fullmatch(units) or (
            not noleap and calendar not in {"standard", "gregorian", "proleptic_gregorian"}
        ):
            return None
        raw = axis[:]
        if np.ma.is_masked(raw) or not np.isfinite(raw).all():
            return None
        raw = np.asarray(raw)
        dates = netCDF4.num2date(
            raw, units=units, calendar=calendar, only_use_cftime_datetimes=noleap, only_use_python_datetimes=not noleap
        )
        first, last = min(dates), max(dates)
        if not 1678 <= first.year <= last.year <= 2261:
            return None
        if noleap:
            # Use the detailed decoder for non-midnight cftime values.
            if any(d.hour or d.minute or d.second or d.microsecond for d in dates):
                return None
            first, last = (datetime(d.year, d.month, d.day) for d in (first, last))
        return {
            **raw_time_summary(raw, units, calendar),
            "valid_count": len(raw),
            "bounds": (first, last),
            "months": {v.month for v in dates},
        }
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError):
        return None
