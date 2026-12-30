# -*- coding: utf-8 -*-
import logging
import re
from typing import TypeVar

import numpy as np
import pandas as pd
import xarray as xr

from openbench.data.station_missing import StationDataUnavailable

CDO_ABSOLUTE_DAY_UNITS = "day as %Y%m%d.%f"
CDO_ABSOLUTE_YEAR_UNITS = "year as %Y.%f"
_TimeSeries = TypeVar("_TimeSeries", xr.DataArray, xr.Dataset)

# CF calendars that produce cftime objects when xarray decodes them.
# `proleptic_gregorian` and `gregorian` decode to numpy.datetime64 directly.
_CFTIME_CALENDARS = {
    "noleap",
    "365_day",
    "all_leap",
    "366_day",
    "360_day",
    "julian",
}


def _with_time(ds, time):
    # assign_coords drops the backend close callback. Keep the original
    # handle (and any temporary Windows name) alive through lazy reads.
    decoded = ds.assign_coords(time=time)
    decoded.set_close(ds.close)
    return decoded


def normalize_cftime_axis(
    ds: _TimeSeries,
    *,
    source_path: str | None = None,
    tim_res: str | None = None,
) -> _TimeSeries:
    """Convert a cftime time coordinate to numpy datetime64.

    Climate model output frequently uses non-Gregorian CF calendars
    (``noleap``, ``360_day``, ``julian`` …). xarray decodes these into
    ``cftime`` objects, which most of OpenBench's downstream pipeline
    cannot consume (`pd.to_datetime`, `.dt.strftime`, etc. all raise
    `TypeError` on cftime).

    Previously the pipeline silently fell back to a Gregorian
    ``pd.date_range`` so a noleap year ended up with 366 days,
    introducing a ~1 day-per-year systematic offset for monthly/daily
    climatology comparisons.

    This helper:
      1. Detects the calendar attribute.
      2. Logs which calendar was found.
      3. Uses xarray's native ``xr.coding.times.cftime_to_nptime`` to
         convert to ``datetime64[ns]`` while preserving the original
         calendar string in the time coord's attrs (for downstream
         calendar-aware unit conversion, e.g. days_in_month).

    Returns the dataset unchanged if its time axis is already
    ``datetime64`` (the common case) or has no time coord at all.
    """
    if "time" not in ds.coords:
        return ds
    time_var = ds["time"]
    if np.issubdtype(time_var.dtype, np.datetime64):
        return ds

    # cftime values present — capture the calendar before we convert
    index = ds.indexes.get("time")
    calendar = (
        time_var.encoding.get("calendar") or time_var.attrs.get("calendar") or getattr(index, "calendar", "unknown")
    )

    # Convert only when the calendar can be represented one-to-one as Gregorian
    # datetimes. Do not clamp impossible dates (for example 360_day Feb 30) —
    # that creates duplicate timestamps and silently drops samples downstream.
    try:
        from xarray.coding.times import cftime_to_nptime

        labels = time_var.values
        # A monthly value labelled February 30 still has a unique Gregorian
        # month. Never fold distinct daily samples onto the same date.
        cadence = _parse_time_res(tim_res)
        if (
            isinstance(index, xr.CFTimeIndex)
            and cadence
            and cadence[1] == "ME"
            and calendar in {"360_day", "all_leap", "366_day"}
        ):
            months = pd.Index(index.year * 12 + index.month)
            if months.is_unique:
                labels = np.array([t.replace(day=15) for t in index])
        new_values = cftime_to_nptime(labels)
    except Exception as exc:
        raise ValueError(
            f"Cannot losslessly convert CF calendar {calendar!r} time axis "
            f"for {source_path or '<dataset>'}; keep a Gregorian-compatible "
            "calendar or preprocess with an explicit calendar conversion"
        ) from exc

    new_time = xr.DataArray(
        new_values,
        dims=time_var.dims,
        attrs={**time_var.attrs, "original_calendar": calendar},
    )
    ds = _with_time(ds, new_time)

    if calendar in _CFTIME_CALENDARS:
        logging.info(
            "Converted CF calendar '%s' to datetime64 for %s "
            "(note: this may introduce small per-step offsets for non-"
            "Gregorian calendars; original calendar preserved in attrs).",
            calendar,
            source_path or "<dataset>",
        )
    return ds


def decode_nonstandard_time(ds: _TimeSeries, source_path: str | None = None) -> _TimeSeries:
    """Decode non-standard time units that xarray/cftime cannot handle.

    This function is called automatically when ``xr.open_dataset()`` falls
    back to ``decode_times=False``.  It inspects the raw time variable's
    ``units`` attribute, recognises a wide range of non-CF patterns, and
    converts the numeric offsets into proper ``datetime64[ns]`` coordinates.

    Supported patterns
    ------------------
    CF-like but rejected by xarray
        ``calendar months since 1850-01-01``
        ``calendar years since 1850-01-01``
        ``months since 1850-1-1``
        ``years since 1850-1-1 00:00:00``

    Non-CF calendar units
        ``common_years since 1850-01-01``
        ``seasons since 2000-01-01``

    CDO absolute dates
        ``day as %Y%m%d.%f`` (the fractional part is time within that day)
        ``year as %Y.%f`` (whole calendar years)

    Numeric-only time values (no units string)
        Integer/float arrays that look like ``YYYYMM`` or ``YYYYMMDD`` or ``YYYY``
        (heuristic, enabled only when no units attribute exists)

    Trailing junk in units string
        ``calendar months since 2002-01-01 00:00:00 ;``
        (semicolons, trailing whitespace, etc. are stripped)

    Parameters
    ----------
    ds : xr.Dataset
        Dataset opened with ``decode_times=False``.

    Returns
    -------
    xr.Dataset
        Dataset with decoded ``time`` coordinate, or the original dataset
        unchanged if no applicable pattern is found.
    """
    if "time" not in ds.coords:
        return ds
    time_var = ds["time"]

    # Already decoded
    if np.issubdtype(time_var.dtype, np.datetime64):
        return ds

    # ── Gather the units string ──────────────────────────────────────────
    units_str = time_var.attrs.get("units", "") or time_var.encoding.get("units", "") or ""
    # Strip trailing semicolons, whitespace, and other junk
    units_str = re.sub(r"[;\s]+$", "", units_str).strip()

    offsets = time_var.values.astype(float)

    if units_str == CDO_ABSOLUTE_DAY_UNITS:
        calendar = time_var.attrs.get("calendar") or time_var.encoding.get("calendar") or "standard"
        if str(calendar).strip().lower() not in {"standard", "gregorian", "proleptic_gregorian"}:
            raise ValueError(f"Unsupported calendar {calendar!r} for CDO absolute dates")
        if not np.isfinite(offsets).all():
            raise ValueError("CDO absolute dates must contain only finite values")
        days = offsets.astype(np.int64)
        dates = pd.to_datetime(days.astype(str), format="%Y%m%d")
        dates += pd.to_timedelta(offsets - days, unit="D")
        return _with_time(ds, dates.to_numpy(dtype="datetime64[ns]"))

    if units_str == CDO_ABSOLUTE_YEAR_UNITS:
        if not np.isfinite(offsets).all() or not np.equal(offsets, np.trunc(offsets)).all():
            raise ValueError("CDO absolute years must contain only finite, whole years")
        dates = pd.to_datetime(offsets.astype(np.int64).astype(str), format="%Y")
        return _with_time(ds, dates.to_numpy(dtype="datetime64[ns]"))

    # ── Strategy 1: "<unit> since <ref_date>" patterns ───────────────────
    if units_str:
        new_time = _decode_unit_since(units_str, offsets, source_path=source_path)
        if new_time is not None:
            ds = _with_time(ds, new_time)
            logging.info(
                "Decoded non-standard time: '%s' → %d datetime steps",
                units_str,
                len(new_time),
            )
            return ds

    # ── Strategy 2: numeric-only time values (no units) ──────────────────
    if not units_str:
        new_time = _decode_numeric_time(offsets)
        if new_time is not None:
            ds = _with_time(ds, new_time)
            logging.info(
                "Decoded numeric time values → %d datetime steps",
                len(new_time),
            )
            return ds

    return ds


# ── Internal helpers ─────────────────────────────────────────────────────

# Regex: optional qualifier + unit + "since" + reference date
_UNIT_SINCE_RE = re.compile(
    r"^(?:calendar\s+|common_?\s*)?(\w+)\s+since\s+(.+)$",
    re.IGNORECASE,
)

# Map unit tokens to a canonical form
_UNIT_MAP = {
    "month": "month",
    "months": "month",
    "mon": "month",
    "mons": "month",
    "year": "year",
    "years": "year",
    "yr": "year",
    "yrs": "year",
    "common_year": "year",
    "common_years": "year",
    "season": "season",
    "seasons": "season",
    "day": "day",
    "days": "day",
    "d": "day",
    "hour": "hour",
    "hours": "hour",
    "hr": "hour",
    "hrs": "hour",
    "h": "hour",
    "minute": "minute",
    "minutes": "minute",
    "min": "minute",
    "mins": "minute",
    "second": "second",
    "seconds": "second",
    "sec": "second",
    "secs": "second",
    "s": "second",
}


def _parse_ref_date(ref_str: str) -> np.datetime64 | None:
    """Try hard to parse a reference date string."""
    # Strip trailing junk
    ref_str = re.sub(r"[;\s]+$", "", ref_str).strip()
    # Direct numpy parse
    try:
        return np.datetime64(ref_str)
    except ValueError:
        pass
    # Try pandas (very flexible)
    try:
        return np.datetime64(pd.Timestamp(ref_str))
    except (ValueError, TypeError):
        pass
    # Common formats
    from datetime import datetime as _dt

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%Y-%m", "%Y", "%Y/%m/%d", "%d-%b-%Y"):
        try:
            return np.datetime64(_dt.strptime(ref_str, fmt))
        except ValueError:
            continue
    return None


def _require_integral_offsets(offsets: np.ndarray, unit: str, units_str: str) -> np.ndarray:
    values = np.asarray(offsets, dtype=float)
    if not np.all(np.isfinite(values)) or not np.allclose(values, np.round(values), rtol=0.0, atol=1e-9):
        raise ValueError(f"Non-integer {unit} offsets in time units {units_str!r} are ambiguous")
    return np.round(values).astype(int)


def _decode_unit_since(
    units_str: str,
    offsets: np.ndarray,
    *,
    source_path: str | None = None,
) -> np.ndarray | None:
    """Decode ``<unit> since <ref_date>`` patterns."""
    m = _UNIT_SINCE_RE.match(units_str)
    if not m:
        return None

    raw_unit, ref_str = m.group(1).lower(), m.group(2)
    canon = _UNIT_MAP.get(raw_unit)
    if canon is None:
        return None

    ref = _parse_ref_date(ref_str)
    if ref is None:
        logging.warning("Cannot parse reference date '%s' in time units '%s'", ref_str, units_str)
        return None

    ref_ts = pd.Timestamp(ref)

    if canon == "month":
        if _looks_like_scaled_annual_month_axis(offsets, ref_ts, source_path):
            offsets = np.arange(12, dtype=float)
        offsets = _require_integral_offsets(offsets, "month", units_str)
        dates = []
        for off in offsets:
            total = ref_ts.month - 1 + off
            y = ref_ts.year + total // 12
            mo = total % 12 + 1
            # Preserve the day from ref if possible, clamp to month end
            day = min(ref_ts.day, pd.Timestamp(year=y, month=mo, day=1).days_in_month)
            dates.append(pd.Timestamp(year=y, month=mo, day=day))
        return np.array(dates, dtype="datetime64[ns]")

    if canon == "year":
        offsets = _require_integral_offsets(offsets, "year", units_str)
        dates = []
        for off in offsets:
            y = ref_ts.year + off
            # Preserve month/day from ref
            mo = ref_ts.month
            day = min(ref_ts.day, pd.Timestamp(year=y, month=mo, day=1).days_in_month)
            dates.append(pd.Timestamp(year=y, month=mo, day=day))
        return np.array(dates, dtype="datetime64[ns]")

    if canon == "season":
        # 1 season = 3 months
        offsets = _require_integral_offsets(offsets, "season", units_str)
        dates = []
        for off in offsets:
            total_months = ref_ts.month - 1 + off * 3
            y = ref_ts.year + total_months // 12
            mo = total_months % 12 + 1
            dates.append(pd.Timestamp(year=y, month=mo, day=1))
        return np.array(dates, dtype="datetime64[ns]")

    # Standard CF units that xarray should handle — try pd.to_timedelta as
    # fallback (handles fractional days/hours/etc.)
    if canon in ("day", "hour", "minute", "second"):
        try:
            td_unit = {"day": "D", "hour": "h", "minute": "min", "second": "s"}[canon]
            deltas = pd.to_timedelta(offsets, unit=td_unit)
            return np.array(ref_ts + deltas, dtype="datetime64[ns]")
        except Exception:
            return None

    return None


def _looks_like_scaled_annual_month_axis(
    offsets: np.ndarray,
    ref_ts: pd.Timestamp,
    source_path: str | None,
) -> bool:
    """Detect model files that encode one monthly year as 0,3,...,33.

    These files are annual ``MYYYY`` outputs with 12 monthly slices, but the
    non-CF ``calendar months since`` coordinate is scaled by 3. Treating it
    literally expands one annual file into three years and makes consecutive
    year files overlap.
    """
    values = np.asarray(offsets, dtype=float)
    if (
        not source_path
        or values.size != 12
        or ref_ts.month != 1
        or ref_ts.day != 1
        or not re.search(r"(^|[^A-Za-z0-9])M\d{4}([^A-Za-z0-9]|$)", str(source_path))
    ):
        return False
    return bool(np.allclose(values, np.arange(12, dtype=float) * 3))


def _decode_numeric_time(offsets: np.ndarray) -> np.ndarray | None:
    """Heuristic decode for numeric-only time values (no units attribute).

    Recognises:
    * ``YYYYMMDD`` (e.g. 20040115)
    * ``YYYYMM``   (e.g. 200401)
    * ``YYYY``     (e.g. 2004)
    * ``YYYY.frac`` (e.g. 2004.5 → mid-year)
    """
    if len(offsets) == 0:
        return None

    vmin, vmax = float(np.nanmin(offsets)), float(np.nanmax(offsets))

    # YYYYMMDD  (e.g. 19800101 .. 20231231)
    if 10000101 <= vmin and vmax <= 99991231:
        try:
            dates = pd.to_datetime(offsets.astype(int).astype(str), format="%Y%m%d")
            return np.array(dates, dtype="datetime64[ns]")
        except Exception:
            pass

    # YYYYMM  (e.g. 198001 .. 202312)
    if 100001 <= vmin and vmax <= 999912:
        try:
            dates = pd.to_datetime(offsets.astype(int).astype(str), format="%Y%m")
            return np.array(dates, dtype="datetime64[ns]")
        except Exception:
            pass

    # YYYY or YYYY.frac  (e.g. 1980 .. 2023  or  1980.0 .. 2023.5)
    if 1800 <= vmin <= 2200 and 1800 <= vmax <= 2200:
        dates = []
        for v in offsets:
            year = int(v)
            frac = v - year
            base = pd.Timestamp(year=year, month=1, day=1)
            if frac > 0:
                end = pd.Timestamp(year=year + 1, month=1, day=1)
                base = base + (end - base) * frac
            dates.append(base)
        return np.array(dates, dtype="datetime64[ns]")

    return None


# Config/pandas spellings of each comparison time unit, keyed by the pandas
# alias comparison_time_freq() emits. Pandas aliases (ME/MS/YE/YS) are accepted
# because statistics and preprocessing pass their normalized frequencies here.
_TIME_UNIT_ALIASES = {
    "h": {"h", "hr", "hour", "hourly"},
    "D": {"d", "day", "daily"},
    "W": {"w", "wk", "week", "weekly"},
    "ME": {"m", "mon", "month", "monthly", "me", "ms"},
    "YE": {"y", "yr", "year", "yearly", "annual", "ye", "ys"},
}
_TIME_RES_PATTERN = re.compile(r"^(\d*)\s*([a-z]+)$")


def _parse_time_res(compare_tim_res) -> tuple[int, str] | None:
    """Return ``(multiple, pandas unit)`` for a time resolution, or None if unrecognised."""
    match = _TIME_RES_PATTERN.match(str(compare_tim_res or "").strip().lower())
    if not match:
        return None
    value, unit = match.groups()
    for alias, spellings in _TIME_UNIT_ALIASES.items():
        if unit in spellings:
            return int(value) if value else 1, alias
    return None


def comparison_time_freq(compare_tim_res) -> str:
    """Convert a configured ``compare_tim_res`` (``Month``, ``3month``, ``6hr``) to a pandas frequency."""
    parsed = _parse_time_res(compare_tim_res)
    if parsed is None:
        raise ValueError(f"Unsupported time resolution {compare_tim_res!r}. Use '3month', '6hr', etc.")
    value, unit = parsed
    return f"{value}{unit}"


def normalize_station_time(data_array, compare_tim_res):
    """
    Normalize time coordinates to the configured comparison resolution.

    Ensures reference/simulation station series use identical timestamps even when
    source files encode different daily/hourly conventions (e.g., 00 UTC vs 12 UTC).
    """
    if not hasattr(data_array, "coords") or "time" not in data_array.coords:
        return data_array

    parsed = _parse_time_res(compare_tim_res)
    if parsed is None:
        return data_array
    unit = parsed[1]

    times = data_array.indexes.get("time")
    if not isinstance(times, xr.CFTimeIndex):
        try:
            times = pd.to_datetime(data_array["time"].values)
        except Exception as err:
            logging.debug(f"Station time normalization skipped: {err}")
            return data_array

    if times.size == 0:
        return data_array

    normalized = None
    if unit == "D":
        normalized = (times.floor("D") + pd.Timedelta(hours=12)).values
    elif unit == "h" and parsed[0] > 0:
        interval = pd.Timedelta(hours=parsed[0])
        normalized = (times.floor(f"{parsed[0]}h") + interval / 2).values
    elif isinstance(times, xr.CFTimeIndex) and unit in {"ME", "YE"}:
        # Retain native calendar dates, including February 30 on a 360-day clock.
        offset = pd.Timedelta(days=14 if unit == "ME" else 182, hours=12)
        normalized = [day.replace(month=day.month if unit == "ME" else 1, day=1) + offset for day in times.floor("D")]
    elif unit == "ME":
        normalized = (times.to_period("M").to_timestamp(how="start") + pd.Timedelta(days=14, hours=12)).values
    elif unit == "YE":
        normalized = (times.to_period("Y").to_timestamp(how="start") + pd.Timedelta(days=182, hours=12)).values
    else:
        return data_array

    try:
        data_array = data_array.assign_coords(time=("time", normalized))
    except Exception as err:
        logging.debug(f"Failed to assign normalized station times: {err}")
    return data_array


def station_gap_index(clock, compare_tim_res):
    """Expand only clocks that are a subset of one configured, consistently stamped cadence."""
    parsed = _parse_time_res(compare_tim_res)
    if not parsed or parsed[0] <= 0 or len(clock) < 2 or not isinstance(clock, (pd.DatetimeIndex, xr.CFTimeIndex)):
        return None
    n, unit = parsed
    start, end = clock[0], clock[-1]
    clamp_day = None
    if unit in {"D", "h", "W"}:
        step = pd.Timedelta(hours=n * {"D": 24, "h": 1, "W": 168}[unit])
        # Most station series are complete. Avoid building a second long time axis.
        if (end - start) // step < len(clock):
            return None
        freq = f"{n * 7}D" if unit == "W" else f"{n}{unit}"
        offset = pd.Timedelta(0)
    else:
        months = n * (12 if unit == "YE" else 1)
        if (end.year - start.year) * 12 + end.month - start.month < months * len(clock):
            return None
        doy = clock.day_of_year if hasattr(clock, "day_of_year") else clock.dayofyear
        if unit == "YE" and (doy == 183).all():
            # Annual centres fall a day earlier in July during leap years.
            offset = pd.Timedelta(days=182)
            freq = f"{months}MS"
        else:
            month_end = (clock.day == clock.days_in_month).all()
            if not month_end and start.day > 28:
                # Adding a fixed Timedelta(days=start.day - 1) to Feb 1 overflows into March.
                # Clamp each generated month-start to min(start.day, days_in_month).
                clamp_day = start.day
                offset = pd.Timedelta(0)
                freq = f"{months}MS"
            else:
                offset = pd.Timedelta(days=0 if month_end else start.day - 1)
                freq = f"{months}ME" if month_end else f"{months}MS"
    if isinstance(clock, xr.CFTimeIndex):
        if hasattr(xr, "date_range"):
            target = xr.date_range(
                start.replace(day=1) if clamp_day else start - offset,
                end.replace(day=1) if clamp_day else end - offset,
                freq=freq,
                calendar=clock.calendar,
                use_cftime=True,
            )
        else:
            target = xr.cftime_range(
                start.replace(day=1) if clamp_day else start - offset,
                end.replace(day=1) if clamp_day else end - offset,
                freq=freq.replace("ME", "M"),
                calendar=clock.calendar,
            )
        if clamp_day:
            target = xr.CFTimeIndex(
                [t.replace(day=min(clamp_day, t.daysinmonth)) for t in target],
                calendar=clock.calendar,
            )
    else:
        offset_freq = pd.offsets.MonthEnd(months) if freq.endswith("ME") else freq
        target = pd.date_range(
            start.replace(day=1) if clamp_day else start - offset,
            end.replace(day=1) if clamp_day else end - offset,
            freq=offset_freq,
        )
        if clamp_day:
            target = pd.DatetimeIndex([t.replace(day=min(clamp_day, t.days_in_month)) for t in target])
    if offset:
        target = target + offset
    return (
        target
        if len(target) > len(clock) and target.is_unique and target.is_monotonic_increasing and clock.isin(target).all()
        else None
    )


def align_station_times(
    s: xr.DataArray, o: xr.DataArray, station_id, compare_tim_res=""
) -> tuple[xr.DataArray, xr.DataArray]:
    """Prefer exact matches unless unique period labels recover more pairs."""

    def complete(left, right):
        target = station_gap_index(left.indexes["time"], compare_tim_res)
        if target is None:
            return left, right
        return left.reindex(time=target), right.reindex(time=target)

    def already_aligned(left, right):
        a, b = left.indexes.get("time"), right.indexes.get("time")
        # Equal indexes need no selection or sorting only if every label
        # can be selected exactly once and the order is already canonical.
        return (
            type(a) is pd.DatetimeIndex
            and type(b) is pd.DatetimeIndex
            and a.tz is None
            and a.dtype == b.dtype
            and len(a) > 0
            and not a.hasnans
            and a.is_monotonic_increasing
            and a.is_unique
            and a.equals(b)
        )

    if already_aligned(s, o):
        return complete(s, o)

    # Keep CF calendars intact; pandas cannot represent e.g. 360-day dates.
    exact = np.intersect1d(s["time"].values, o["time"].values)
    if exact.size and (exact.size == min(s.sizes["time"], o.sizes["time"]) or not compare_tim_res):
        return complete(s.sel(time=exact).sortby("time"), o.sel(time=exact).sortby("time"))

    s_norm = normalize_station_time(s, compare_tim_res)
    o_norm = normalize_station_time(o, compare_tim_res)
    if already_aligned(s_norm, o_norm):
        return complete(s_norm, o_norm)

    common_times = np.intersect1d(s_norm["time"].values, o_norm["time"].values)
    if exact.size and (
        common_times.size <= exact.size
        or s_norm.indexes["time"].has_duplicates
        or o_norm.indexes["time"].has_duplicates
    ):
        return complete(s.sel(time=exact).sortby("time"), o.sel(time=exact).sortby("time"))
    if common_times.size:
        crowded = [
            side
            for side, data in (("simulation", s_norm), ("reference", o_norm))
            if pd.Index(data["time"].values).has_duplicates
        ]
        if crowded:
            raise StationDataUnavailable(
                f"Station {station_id}: several {' and '.join(crowded)} values fall into one "
                f"{compare_tim_res} period, so they cannot be aligned by period"
            )
        # The two paths stamp the same periods differently (e.g. month end
        # against the 15th); one value per period aligns without loss.
        logging.debug(
            "Station %s: aligned %d %s periods stamped differently by simulation and reference",
            station_id,
            common_times.size,
            compare_tim_res,
        )
        return complete(s_norm.sel(time=common_times).sortby("time"), o_norm.sel(time=common_times).sortby("time"))
    raise StationDataUnavailable(
        f"Station {station_id} has no overlapping time steps after exact or normalized alignment"
    )
