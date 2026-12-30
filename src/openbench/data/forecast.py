"""Model-agnostic rolling forecast discovery, lead slicing, and intra-init deaccumulation.

Supports four directory/dataset layouts for any forecast model (ECMWF IFS/AIFS/SEAS5,
WRF/CWRF, MPAS, ICON, GFS, AI weather models, or forecast-forced land/hydrology runs):

- ``dir_per_init``: one subdirectory per initialization time (e.g. ``2025070100/wrfout_d01_...``).
- ``file_per_init``: one multi-step NetCDF per initialization time (e.g. ``ifs_20261222_00z.nc``).
- ``file_per_init_step``: one NetCDF per ``(init_time, step)`` (e.g. ``20261222000000-24h-oper-fc.nc``).
- ``multi_init_dataset``: single/multi-file NetCDF with explicit init and step coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from fnmatch import fnmatch
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from openbench.data._processing_selection import open_field_dataset
from openbench.data._processing_transforms import _RATE_ACCUM_UNITS, _nonnegative_increment, effective_date_bounds
from openbench.data.compute import (
    compute_dependency_names,
    compute_inputs_known,
    convert_fallback,
    execute_compute,
)
from openbench.data.coordinates import (
    COORDINATE_MAP_WITH_VERTICAL,
    is_grib_name,
    is_metadata_name,
    is_nc_name,
    normalize_ecmwf_cds_coords,
    select_pressure_level,
    with_cell_coordinates,
)
from openbench.data.wrf import is_wrf_grid, normalize_clock, read_wrf_time, with_mass_coordinates
from openbench.util.names import get_mapping_key_case_insensitive, get_xarray_key_case_insensitive
from openbench.util.netcdf import write_file_atomic, write_netcdf_atomic

logger = logging.getLogger(__name__)

FORECAST_VERSION = "forecast-v3"

_INIT_STEP_PATTERNS: tuple[re.Pattern[str], ...] = (
    # ECMWF OpenData style: 20261222000000-24h-oper-fc.nc
    re.compile(r"(?P<init>\d{14})-(?P<step>\d+(?:\.\d+)?)h(?:[^A-Za-z0-9]|$)"),
    # Compact init + _f024 / -f024 / _024h
    re.compile(r"(?P<init>\d{10})[_-]f(?P<step>\d+(?:\.\d+)?)(?:[^A-Za-z0-9]|$)", re.IGNORECASE),
    re.compile(
        r"(?P<init>\d{8})[_-](?P<hh>\d{2})z?[_-](?:f|step)?(?P<step>\d+(?:\.\d+)?)h?(?:[^A-Za-z0-9]|$)", re.IGNORECASE
    ),
    re.compile(r"(?P<init>\d{10})[_-](?P<step>\d+(?:\.\d+)?)h(?:[^A-Za-z0-9]|$)", re.IGNORECASE),
)

_INIT_DIR_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(?:init_|fc_|run_)?(\d{4}-\d{2}-\d{2}[_T]\d{6})$", re.IGNORECASE), "%Y-%m-%d_%H%M%S"),
    (re.compile(r"^(?:init_|fc_|run_)?(\d{4}-\d{2}-\d{2}[_T]\d{2})$", re.IGNORECASE), "%Y-%m-%d_%H"),
    (re.compile(r"^(?:init_|fc_|run_)?(\d{8}[_T]\d{2})z?$", re.IGNORECASE), "%Y%m%d_%H"),
    (re.compile(r"^(?:init_|fc_|run_)?(\d{14})$", re.IGNORECASE), "%Y%m%d%H%M%S"),
    (re.compile(r"^(?:init_|fc_|run_)?(\d{12})$", re.IGNORECASE), "%Y%m%d%H%M"),
    (re.compile(r"^(?:init_|fc_|run_)?(\d{10})z?$", re.IGNORECASE), "%Y%m%d%H"),
    (re.compile(r"^(?:init_|fc_|run_)?(\d{4}-\d{2}-\d{2})$", re.IGNORECASE), "%Y-%m-%d"),
    (re.compile(r"^(?:init_|fc_|run_)?(\d{8})$", re.IGNORECASE), "%Y%m%d"),
)

_INIT_FILE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2}[_T]\d{2})z?(?!\d)", re.IGNORECASE), "%Y-%m-%d_%H"),
    (re.compile(r"(?<!\d)(\d{8}[_T]\d{2})z?(?!\d)", re.IGNORECASE), "%Y%m%d_%H"),
    (re.compile(r"(?<!\d)(\d{14})(?!\d)"), "%Y%m%d%H%M%S"),
    (re.compile(r"(?<!\d)(\d{12})(?!\d)"), "%Y%m%d%H%M"),
    (re.compile(r"(?<!\d)(\d{10})z?(?!\d)", re.IGNORECASE), "%Y%m%d%H"),
    (re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)"), "%Y-%m-%d"),
    (re.compile(r"(?<!\d)(\d{8})(?!\d)"), "%Y%m%d"),
)

_INIT_DIM_CANDIDATES = ("init_time", "forecast_reference_time", "reference_time", "init", "time")
_STEP_DIM_CANDIDATES = ("step", "lead_time", "prediction_timedelta", "forecast_period", "lead")
_ENSEMBLE_DIM_CANDIDATES = ("number", "member", "ensemble", "ens")


@dataclass(frozen=True)
class ForecastRun:
    init_time: pd.Timestamp
    files: tuple[Path, ...]
    step_files: dict[float, Path] | None = None
    padded: bool = False


def _is_nc_file(path: Path) -> bool:
    return (
        path.is_file()
        and not is_metadata_name(path.name)
        and (is_nc_name(path.name) or is_grib_name(path.name) or path.suffix.lower() == ".cdf")
    )


def _as_naive_timestamp(value) -> pd.Timestamp:
    """Convert numpy/python/cftime date values safely into a tz-naive pandas Timestamp."""
    if all(hasattr(value, attr) for attr in ("year", "month", "day")) and not isinstance(
        value, (pd.Timestamp, datetime)
    ):
        ts = pd.Timestamp(
            year=int(value.year),
            month=int(value.month),
            day=int(value.day),
            hour=int(getattr(value, "hour", 0)),
            minute=int(getattr(value, "minute", 0)),
            second=int(getattr(value, "second", 0)),
            microsecond=int(getattr(value, "microsecond", 0)),
        )
    else:
        ts = pd.Timestamp(value)
    return ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo is not None else ts


def _is_cftime_value(value) -> bool:
    return all(hasattr(value, attr) for attr in ("year", "month", "day", "calendar")) and not isinstance(
        value, (pd.Timestamp, datetime, np.datetime64)
    )


def _date_coord(coord: xr.DataArray) -> bool:
    return coord.dtype.kind == "M" or (
        coord.dtype.kind == "O" and coord.size > 0 and _is_cftime_value(coord.values.flat[0])
    )


def _is_non_gregorian_cftime(value) -> bool:
    return _is_cftime_value(value) and str(getattr(value, "calendar", "")).strip().lower() not in {
        "standard",
        "gregorian",
        "proleptic_gregorian",
    }


def _time_deltas_hours(raw_times, init_time: pd.Timestamp) -> np.ndarray:
    """Compute elapsed hours from ``init_time`` preserving non-Gregorian cftime calendars."""
    values = list(raw_times)
    if not values:
        return np.array([], dtype=float)
    first = values[0]
    if _is_cftime_value(first):
        cf_cls = type(first)
        init_cf = cf_cls(
            int(init_time.year),
            int(init_time.month),
            int(init_time.day),
            int(init_time.hour),
            int(init_time.minute),
            int(init_time.second),
            int(init_time.microsecond),
        )
        return np.array([(v - init_cf).total_seconds() / 3600.0 for v in values], dtype=float)
    times = pd.DatetimeIndex([_as_naive_timestamp(v) for v in values])
    return np.asarray((times - init_time) / pd.Timedelta(hours=1), dtype=float)


def _root_candidate_files(root: Path, opts: dict[str, Any]) -> tuple[Path, ...]:
    sub_dir = opts.get("sub_dir")
    target = root / sub_dir if sub_dir else root
    if not target.is_dir():
        return ()
    file_glob = opts.get("file_glob")
    return tuple(
        sorted(p for p in target.iterdir() if _is_nc_file(p) and (not file_glob or fnmatch(p.name, file_glob)))
    )


def _dir_init_files(init_dir: Path, opts: dict[str, Any]) -> tuple[Path, ...]:
    sub_dir = opts.get("sub_dir")
    target = init_dir / sub_dir if sub_dir else init_dir
    if not target.is_dir():
        return ()
    file_glob = opts.get("file_glob")
    return tuple(
        sorted(p for p in target.rglob("*") if _is_nc_file(p) and (not file_glob or fnmatch(p.name, file_glob)))
    )


def _parse_init_string(text: str, *, pattern: str | None = None, file_mode: bool = False) -> pd.Timestamp | None:
    if pattern:
        try:
            return pd.Timestamp(datetime.strptime(text, pattern))
        except ValueError:
            return None
    patterns = _INIT_FILE_PATTERNS if file_mode else _INIT_DIR_PATTERNS
    for regex, fmt in patterns:
        match = regex.search(text)
        if not match:
            continue
        token = match.group(1).replace("T", "_").replace("t", "_")
        try:
            return pd.Timestamp(datetime.strptime(token, fmt))
        except ValueError:
            continue
    return None


def _parse_init_step(filename: str) -> tuple[pd.Timestamp, float] | None:
    stem = Path(filename).stem
    for regex in _INIT_STEP_PATTERNS:
        match = regex.search(stem)
        if not match:
            continue
        raw_init = match.group("init")
        if "hh" in match.groupdict() and match.group("hh") is not None:
            raw_init = f"{raw_init}{match.group('hh')}"
        fmt = "%Y%m%d%H%M%S" if len(raw_init) == 14 else "%Y%m%d%H"
        try:
            init_ts = pd.Timestamp(datetime.strptime(raw_init, fmt))
            step_h = float(match.group("step"))
            return init_ts, step_h
        except ValueError:
            continue
    return None


def _to_step_hours(coord) -> np.ndarray:
    """Convert step/lead coordinate values (timedelta64, datetime-diff, or numeric with units attr) to float hours."""
    units = ""
    if hasattr(coord, "attrs"):
        units = str(coord.attrs.get("units") or getattr(coord, "encoding", {}).get("units") or "").strip().lower()
        arr = np.atleast_1d(np.asarray(coord.values))
    else:
        arr = np.atleast_1d(np.asarray(coord))
    if np.issubdtype(arr.dtype, np.timedelta64):
        return arr / np.timedelta64(1, "h")
    if arr.dtype == object and len(arr) and hasattr(arr[0], "total_seconds"):
        return np.array([v.total_seconds() / 3600.0 for v in arr], dtype=float)
    vals = arr.astype(float)
    if units in {"days", "day", "d"}:
        return vals * 24.0
    if units in {"minutes", "minute", "min", "m"}:
        return vals / 60.0
    if units in {"seconds", "second", "sec", "s"}:
        return vals / 3600.0
    if units in {"milliseconds", "ms"}:
        return vals / 3.6e6
    if units in {"microseconds", "us"}:
        return vals / 3.6e9
    if units in {"nanoseconds", "ns"}:
        return vals / 3.6e12
    return vals


def _forecast_steps(
    field: xr.DataArray | xr.Dataset, init_ts: pd.Timestamp, step_dim: str, expected: np.ndarray | None = None
) -> np.ndarray:
    """Resolve a single run's leads and reject conflicting physical clocks."""
    steps = expected
    for key in _INIT_DIM_CANDIDATES[:-1]:
        coord = field.coords.get(key)
        if coord is not None and _date_coord(coord):
            if any(_as_naive_timestamp(t) != init_ts for t in coord.values.flat):
                raise ValueError(f"Inconsistent forecast initialization {key} for {init_ts}")
        attr = field.attrs.get(key)
        if isinstance(attr, str):
            try:
                stamp = _as_naive_timestamp(attr)
            except ValueError:
                if key == "init":  # Also used for free-text model metadata.
                    continue
                raise
            if stamp != init_ts:
                raise ValueError(f"Inconsistent forecast initialization {key} for {init_ts}")
    for key in (*_STEP_DIM_CANDIDATES, "valid_time", "time"):
        coord = field.coords.get(key)
        if coord is None:
            continue
        if key in _STEP_DIM_CANDIDATES:
            hours = _to_step_hours(coord)
        elif _date_coord(coord):
            if coord.attrs.get("standard_name") == "forecast_reference_time":
                if any(_as_naive_timestamp(t) != init_ts for t in coord.values.flat):
                    raise ValueError(f"Inconsistent forecast initialization {key} for {init_ts}")
                continue
            # A scalar GRIB time or the singleton run axis alongside step is the initialization.
            if (
                key == "time"
                and coord.size == 1
                and steps is not None
                and step_dim not in coord.dims
                and coord.attrs.get("standard_name") != "time"
                and _as_naive_timestamp(coord.values.flat[0]) == init_ts
            ):
                continue
            hours = _time_deltas_hours(coord.values.flat, init_ts)
        else:
            continue
        if steps is not None and (steps.shape != hours.shape or not np.allclose(steps, hours, atol=1e-3, rtol=0)):
            raise ValueError(f"Inconsistent forecast {key} for {init_ts}: expected {steps}h, got {hours}h")
        steps = hours
    if steps is None or steps.size != field.sizes.get(step_dim, 1) or not np.isfinite(steps).all():
        raise ValueError(f"Cannot determine forecast leads for {init_ts} from decoded dates or steps")
    return steps


def _find_multi_init_dims(ds: xr.Dataset) -> tuple[str, str] | None:
    dims = set(ds.dims)
    coords = set(ds.coords)
    step_dim = next((name for name in _STEP_DIM_CANDIDATES if name in dims and name in coords), None)
    if step_dim is None:
        return None
    init_dim = next((name for name in _INIT_DIM_CANDIDATES if name in dims and name != step_dim), None)
    if init_dim is None:
        return None
    return init_dim, step_dim


def _header_init_time(path: Path) -> pd.Timestamp | None:
    try:
        ds = open_field_dataset(str(path), chunked=False)
    except Exception:
        return None
    try:
        for key in ("forecast_reference_time", "init_time", "reference_time"):
            if key in ds.attrs:
                try:
                    return _as_naive_timestamp(ds.attrs[key])
                except Exception:
                    pass
            if key in ds.coords and ds.coords[key].size == 1 and _date_coord(ds.coords[key]):
                try:
                    return _as_naive_timestamp(ds.coords[key].values.flat[0])
                except Exception:
                    pass
        if "time" in ds.coords and ds.time.size and _date_coord(ds.time):
            return _as_naive_timestamp(ds.time.values.flat[0])
    finally:
        ds.close()
    return None


def _detect_layout(root: Path, opts: dict[str, Any]) -> str:
    layout = opts.get("layout", "auto")
    if layout != "auto":
        return layout
    pattern = opts.get("init_pattern")
    subdirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if subdirs and any(
        _parse_init_string(d.name, pattern=pattern, file_mode=False) is not None and bool(_dir_init_files(d, opts))
        for d in subdirs
    ):
        return "dir_per_init"
    files = _root_candidate_files(root, opts)
    if not files:
        raise FileNotFoundError(f"No forecast NetCDF files found in {root}")
    if any(_parse_init_step(f.name) is not None for f in files):
        return "file_per_init_step"
    try:
        ds = open_field_dataset(str(files[0]), chunked=False)
    except (ValueError, OSError):
        if is_grib_name(files[0].name):
            return "file_per_init"
        raise
    try:
        if _find_multi_init_dims(ds) is not None:
            return "multi_init_dataset"
    finally:
        ds.close()
    return "file_per_init"


def _project_time_window(project) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Compare UTC forecast clocks against the project's local calendar window."""
    syear, eyear = project.years[0], project.years[1]
    start_ts, end_ts = effective_date_bounds(syear, eyear, getattr(project, "date_range", None))
    if start_ts is None or end_ts is None:
        raise ValueError("Forecast date_range does not overlap project years")
    offset = pd.Timedelta(hours=float(getattr(project, "timezone", None) or 0))
    return start_ts - offset, end_ts - offset


def _target_valid_offset_hours(opts: dict[str, Any]) -> float:
    if "lead_window" in opts:
        s, e = opts["lead_window"]
        return 0.5 * (float(s) + float(e))
    return float(opts["lead_hours"])


def discover_forecast_runs(
    root: Path, opts: dict[str, Any], project=None, *, accumulated=False
) -> tuple[str, list[ForecastRun]]:
    """Discover forecast runs for any supported layout and filter by init_hours / time window."""
    if not root.is_dir():
        raise FileNotFoundError(f"Forecast root directory does not exist: {root}")
    layout = _detect_layout(root, opts)
    pattern = opts.get("init_pattern")
    runs: list[ForecastRun] = []

    if layout == "dir_per_init":
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            init_ts = _parse_init_string(child.name, pattern=pattern, file_mode=False)
            if init_ts is None:
                continue
            nc_files = _dir_init_files(child, opts)
            if nc_files:
                runs.append(ForecastRun(init_time=init_ts, files=nc_files))
    elif layout == "file_per_init_step":
        grouped: dict[pd.Timestamp, dict[float, Path]] = {}
        for f in _root_candidate_files(root, opts):
            parsed = _parse_init_step(f.name)
            if parsed is None:
                continue
            init_ts, step_h = parsed
            grouped.setdefault(init_ts, {})[step_h] = f
        for init_ts, step_map in sorted(grouped.items()):
            ordered = tuple(step_map[k] for k in sorted(step_map))
            runs.append(ForecastRun(init_time=init_ts, files=ordered, step_files=step_map))
    elif layout == "file_per_init":
        for f in _root_candidate_files(root, opts):
            init_ts = _parse_init_string(f.stem, pattern=pattern, file_mode=True)
            if init_ts is None:
                init_ts = _header_init_time(f)
            if init_ts is not None:
                runs.append(ForecastRun(init_time=init_ts, files=(f,)))
    elif layout == "multi_init_dataset":
        files = _root_candidate_files(root, opts)
        if not files:
            raise FileNotFoundError(f"No forecast NetCDF files found in {root}")
        runs.append(ForecastRun(init_time=pd.Timestamp("1970-01-01"), files=files))
    else:
        raise ValueError(f"Unsupported forecast layout: {layout!r}")

    if layout != "multi_init_dataset":
        init_hours = set(opts.get("init_hours") or ())
        if init_hours:
            runs = [r for r in runs if int(r.init_time.hour) in init_hours]
        if project is not None:
            win_start, win_end = _project_time_window(project)
            # Pad pre-open Gregorian filtering by 1 day so non-Gregorian calendars
            # (e.g. noleap crossing Feb 28 -> Mar 1) are not dropped before opening files.
            # Mark pad-only runs so extraction skips non-cftime padded files before slicing.
            pad = pd.Timedelta(days=1)
            kept_runs: list[ForecastRun] = []
            if "lead_window" in opts:
                s_off, e_off = float(opts["lead_window"][0]), float(opts["lead_window"][1])
                for r in runs:
                    rs = r.init_time + pd.Timedelta(hours=s_off)
                    re_ = r.init_time + pd.Timedelta(hours=e_off)
                    if re_ >= win_start and rs <= win_end:
                        kept_runs.append(r)
                    elif re_ >= (win_start - pad) and rs <= (win_end + pad):
                        kept_runs.append(replace(r, padded=True))
            else:
                lead_off = _target_valid_offset_hours(opts)
                # The preceding step is unknown until opening the run. A first
                # increment can span the full lead, placing its centre halfway.
                latest = win_end + pad + pd.Timedelta(hours=lead_off / 2 if accumulated else 0)
                for r in runs:
                    rv = r.init_time + pd.Timedelta(hours=lead_off)
                    if win_start <= rv <= win_end:
                        kept_runs.append(r)
                    elif (win_start - pad) <= rv <= latest:
                        kept_runs.append(replace(r, padded=True))
            runs = kept_runs
        runs.sort(key=lambda r: r.init_time)

    if not runs:
        raise ValueError(f"No forecast runs found in {root} for layout={layout!r} and opts={opts}")
    return layout, runs


def _resolve_var_binding(entry, model_profile, var_name: str) -> dict[str, Any]:
    inline_map = entry.variables or {}
    inline_key = get_mapping_key_case_insensitive(inline_map, var_name)
    inline = dict(inline_map.get(inline_key, {})) if inline_key is not None else {}
    profile_vars = getattr(model_profile, "variables", {}) if model_profile is not None else {}
    profile_key = get_mapping_key_case_insensitive(profile_vars, var_name)
    pvar = profile_vars.get(profile_key) if profile_key is not None else None

    if pvar is not None:
        varname = inline.get("varname", pvar.varname)
        varunit = inline.get("varunit", pvar.varunit)
        compute = inline.get("compute", pvar.compute)
        accumulated = inline.get("accumulated")
        if "accumulated" not in inline:
            accumulated = pvar.accumulated
        time_position = inline.get("time_position")
        if time_position is None:
            time_position = pvar.time_position
        fallbacks = inline.get("fallbacks")
        if fallbacks is None and pvar.fallbacks:
            fallbacks = [fb.to_dict() if hasattr(fb, "to_dict") else dict(fb) for fb in pvar.fallbacks]
    else:
        varname = inline.get("varname", var_name)
        varunit = inline.get("varunit", "")
        compute = inline.get("compute")
        accumulated = inline.get("accumulated")
        time_position = inline.get("time_position")
        fallbacks = inline.get("fallbacks")

    return {
        "item": var_name,
        "varname": varname,
        "varunit": varunit or "",
        "compute": compute,
        "accumulated": str(accumulated).strip().lower() if accumulated else None,
        "time_position": time_position
        or getattr(entry, "time_position", None)
        or getattr(model_profile, "time_position", None),
        "pressure_level": inline.get("pressure_level")
        if "pressure_level" in inline
        else getattr(pvar, "pressure_level", None),
        "filter_by_keys": inline.get("filter_by_keys")
        if "filter_by_keys" in inline
        else getattr(pvar, "filter_by_keys", None),
        "fallbacks": fallbacks or [],
    }


def _reduce_ensemble(da: xr.DataArray, member) -> xr.DataArray:
    ens_dim = next((d for d in da.dims if d.lower() in _ENSEMBLE_DIM_CANDIDATES), None)
    if ens_dim is None:
        return da
    size = int(da.sizes[ens_dim])
    if size == 1:
        return da.isel({ens_dim: 0}, drop=True)
    if member is None:
        raise ValueError(
            f"Forecast variable '{da.name}' has ensemble dimension '{ens_dim}' of size {size}; "
            "set forecast.member to an integer member index/value, 'mean', 'median', or 'all'."
        )
    if member == "all":
        if ens_dim != "member":
            out = da.rename({ens_dim: "member"})
        else:
            out = da
        return out
    if member == "mean":
        out = da.mean(dim=ens_dim, skipna=True)
    elif member == "median":
        out = da.median(dim=ens_dim, skipna=True)
    else:
        coord = da.coords.get(ens_dim)
        if coord is not None and member in list(coord.values):
            out = da.sel({ens_dim: member}, drop=True)
        elif 0 <= int(member) < size:
            out = da.isel({ens_dim: int(member)}, drop=True)
        else:
            raise ValueError(f"Ensemble member {member!r} not found along '{ens_dim}' (size={size})")
    out.name = da.name
    out.attrs = dict(da.attrs)
    return out


def _normalize_forecast_clock(ds: xr.Dataset) -> xr.Dataset:
    """Use the same clock for padded run selection, lead validation and extraction."""
    ds = normalize_ecmwf_cds_coords(ds, drop_scalar_number=False)
    if is_wrf_grid(ds):
        ds = normalize_clock(ds)
    elif "Time" in ds.dims and "Times" in ds:
        # WRF exports can keep Times after remapping the horizontal grid.
        dates = read_wrf_time(ds)
        if dates is not None:
            ds = ds.assign_coords(Time=dates)
    if "time" not in ds.dims and "time" not in ds.coords:
        for dim in ds.dims:
            if isinstance(dim, str) and COORDINATE_MAP_WITH_VERTICAL.get(dim) == "time":
                return ds.rename({dim: "time"})
    return ds


def _extract_variable_from_ds(
    ds: xr.Dataset, binding: dict[str, Any], var_name: str, member
) -> tuple[xr.DataArray, str]:
    if is_wrf_grid(ds):
        ds = with_mass_coordinates(ds)
    ds = with_cell_coordinates(ds)
    rename_map = {}
    existing = set(ds.dims) | set(ds.coords)
    for name in ds.dims:
        target = COORDINATE_MAP_WITH_VERTICAL.get(name)
        if target and target not in existing:
            rename_map[name] = target
            existing.add(target)
    for name in ds.coords:
        target = COORDINATE_MAP_WITH_VERTICAL.get(name)
        if target and target not in existing:
            rename_map[name] = target
            existing.add(target)
    if rename_map:
        ds = ds.rename(rename_map)

    unit = binding["varunit"]
    compute = binding.get("compute")
    if compute:
        try:
            da = execute_compute(ds, compute, var_name=var_name)
            if isinstance(da, xr.Dataset):
                da = next(iter(da.data_vars.values()))
            da = da.rename(var_name)
            da_out = _reduce_ensemble(da, member)
            if binding.get("pressure_level") is not None:
                da_out = select_pressure_level(da_out, binding["pressure_level"])
            return da_out, unit
        except Exception as exc:
            if not binding.get("fallbacks"):
                raise KeyError(f"Could not compute {var_name} using {compute!r}: {exc}") from exc

    primary = binding["varname"]
    candidates = primary if isinstance(primary, list) else ([primary] if primary else [])
    for name in candidates:
        actual = get_xarray_key_case_insensitive(ds, name)
        if actual is not None and actual in ds.data_vars:
            da_out = _reduce_ensemble(ds[actual], member)
            if binding.get("pressure_level") is not None:
                da_out = select_pressure_level(da_out, binding["pressure_level"])
            return da_out, unit

    for fb in binding.get("fallbacks") or []:
        fb_name = fb.get("varname")
        actual = get_xarray_key_case_insensitive(ds, fb_name) if fb_name else None
        if actual is not None and actual in ds.data_vars:
            da = ds[actual]
            fb_unit = fb.get("varunit", unit)
            if expr := fb.get("convert"):
                converted = convert_fallback(expr, da, ds, load=True)
                da = da.copy(data=converted) if not isinstance(converted, xr.DataArray) else converted
                fb_unit = unit or fb_unit
            da_out = _reduce_ensemble(da, member)
            if binding.get("pressure_level") is not None:
                da_out = select_pressure_level(da_out, binding["pressure_level"])
            return da_out, fb_unit

    raise KeyError(f"Variable '{var_name}' (candidates={candidates}) not found in {list(ds.data_vars)}")


def _pick_step_index(steps: np.ndarray, target_h: float, tol: float = 1e-3) -> int | None:
    matches = np.where(np.isclose(steps, target_h, atol=tol, rtol=0))[0]
    return int(matches[0]) if len(matches) else None


def _increment_center(steps: np.ndarray, lead_h: float) -> float:
    """Match the interval differenced by _slice_one_series, independently of run cadence."""
    previous = steps[steps < lead_h - 1e-3]
    return (lead_h + (float(previous.max()) if previous.size else 0.0)) / 2


def _shift_timestamp(init_ts: pd.Timestamp, offset_hours: float, *, init_cf: Any = None) -> pd.Timestamp:
    """Shift ``init_ts`` by ``offset_hours`` preserving non-Gregorian cftime calendars."""
    if init_cf is not None and _is_cftime_value(init_cf):
        from datetime import timedelta

        return _as_naive_timestamp(init_cf + timedelta(hours=float(offset_hours)))
    return init_ts + pd.Timedelta(hours=float(offset_hours))


def _run_window_matches(
    da: xr.DataArray,
    step_dim: str,
    init_ts: pd.Timestamp,
    opts: dict[str, Any],
    valid_ts: pd.Timestamp,
    win_bounds: tuple[pd.Timestamp, pd.Timestamp],
    *,
    init_cf: Any = None,
) -> bool:
    win_start, win_end = win_bounds
    if "lead_window" in opts:
        w_start = _valid_timestamp(da, step_dim, init_ts, float(opts["lead_window"][0]), init_cf=init_cf)
        w_end = _valid_timestamp(da, step_dim, init_ts, float(opts["lead_window"][1]), init_cf=init_cf)
        return w_end >= win_start and w_start <= win_end
    return win_start <= valid_ts <= win_end


def _in_valid_window(
    valid_ts: pd.Timestamp, opts: dict[str, Any], win_start: pd.Timestamp, win_end: pd.Timestamp
) -> bool:
    if "lead_window" in opts:
        half_w = 0.5 * (float(opts["lead_window"][1]) - float(opts["lead_window"][0]))
        return (valid_ts + pd.Timedelta(hours=half_w)) >= win_start and (
            valid_ts - pd.Timedelta(hours=half_w)
        ) <= win_end
    return win_start <= valid_ts <= win_end


def _valid_timestamp(
    da: xr.DataArray,
    step_dim: str,
    init_ts: pd.Timestamp,
    offset_hours: float,
    *,
    idx: int | None = None,
    init_cf: Any = None,
) -> pd.Timestamp:
    """Resolve a forecast valid timestamp while preserving non-Gregorian cftime calendars."""
    if step_dim == "time" and "time" in da.coords and da.sizes.get("time", 0) > 0:
        raw_times = da.coords["time"].values
        first = raw_times[0]
        if _is_cftime_value(first):
            if idx is not None:
                return _as_naive_timestamp(raw_times[idx])
            from datetime import timedelta

            cf_cls = type(first)
            base_cf = (
                init_cf
                if init_cf is not None and _is_cftime_value(init_cf)
                else cf_cls(
                    int(init_ts.year),
                    int(init_ts.month),
                    int(init_ts.day),
                    int(init_ts.hour),
                    int(init_ts.minute),
                    int(init_ts.second),
                    int(init_ts.microsecond),
                )
            )
            return _as_naive_timestamp(base_cf + timedelta(hours=float(offset_hours)))
    return _shift_timestamp(init_ts, offset_hours, init_cf=init_cf)


def _accum_day_key(ts) -> tuple[int, int, int]:
    """Map an end-labelled timestamp to its ERA5-Land daily accumulation bucket (00:00 belongs to prior day)."""
    if _is_cftime_value(ts):
        from datetime import timedelta

        shifted = ts - timedelta(microseconds=1)
    else:
        shifted = ts - pd.Timedelta(microseconds=1)
    return (int(shifted.year), int(shifted.month), int(shifted.day))


def _slice_one_series(
    da: xr.DataArray,
    steps: np.ndarray,
    init_ts: pd.Timestamp,
    opts: dict[str, Any],
    binding: dict[str, Any],
    unit: str,
    step_dim: str = "time",
    *,
    init_cf: Any = None,
) -> tuple[xr.DataArray, pd.Timestamp, str, bool]:
    """Slice one init's DataArray at the configured lead/window.

    Returns ``(data_without_time, valid_time, effective_unit, deaccumulated)``.
    """
    accum = binding.get("accumulated")
    item = binding.get("item", da.name)
    unit_lower = str(unit).strip().lower()
    is_rate_unit = unit_lower in _RATE_ACCUM_UNITS
    order = np.argsort(steps)
    sorted_steps = steps[order]
    da = da.isel({step_dim: order})

    if accum == "day":
        if "lead_window" in opts:
            raise ValueError(
                "forecast.lead_window does not yet support accumulated='day' variables; "
                "use forecast.lead_hours on a single step within the day"
            )
        lead_h = float(opts["lead_hours"])
        idx = _pick_step_index(sorted_steps, lead_h)
        if idx is None:
            raise ValueError(f"Init {init_ts}: missing lead step {lead_h:g}h (available={sorted_steps.tolist()})")
        end_val = da.isel({step_dim: idx}, drop=True)
        valid_ts = _valid_timestamp(da, step_dim, init_ts, lead_h, idx=idx, init_cf=init_cf)
        raw_valid: Any = valid_ts
        if step_dim == "time" and "time" in da.coords and da.sizes.get("time", 0) > idx:
            cand_v = da.coords["time"].values[idx]
            if _is_cftime_value(cand_v):
                raw_valid = cand_v
        elif init_cf is not None and _is_cftime_value(init_cf):
            from datetime import timedelta

            raw_valid = init_cf + timedelta(hours=float(lead_h))
        same_bucket = False
        prev_h = 0.0
        if idx > 0:
            prev_h = float(sorted_steps[idx - 1])
            prev_ts = _valid_timestamp(da, step_dim, init_ts, prev_h, idx=idx - 1, init_cf=init_cf)
            raw_prev: Any = prev_ts
            if step_dim == "time" and "time" in da.coords and da.sizes.get("time", 0) > idx - 1:
                cand_p = da.coords["time"].values[idx - 1]
                if _is_cftime_value(cand_p):
                    raw_prev = cand_p
            elif init_cf is not None and _is_cftime_value(init_cf):
                from datetime import timedelta

                raw_prev = init_cf + timedelta(hours=float(prev_h))
            same_bucket = _accum_day_key(raw_prev) == _accum_day_key(raw_valid)
        if same_bucket:
            inc = end_val - da.isel({step_dim: idx - 1}, drop=True)
            dur = lead_h - prev_h
        elif idx > 0 and (lead_h - prev_h) > 0:
            inc = end_val
            dur = lead_h - prev_h
        else:
            inc = end_val
            dur = lead_h
        inc = _nonnegative_increment(inc, item, unit)
        if is_rate_unit and dur > 0:
            inc = inc / dur
        return inc, valid_ts, unit, True

    if accum == "run":
        if "lead_window" in opts:
            s_h, e_h = float(opts["lead_window"][0]), float(opts["lead_window"][1])
            idx_e = _pick_step_index(sorted_steps, e_h)
            if idx_e is None:
                raise ValueError(f"Init {init_ts}: missing lead step {e_h:g}h (available={sorted_steps.tolist()})")
            end_val = da.isel({step_dim: idx_e}, drop=True)
            if s_h == 0.0:
                idx_s = _pick_step_index(sorted_steps, 0.0)
                inc = end_val - da.isel({step_dim: idx_s}, drop=True) if idx_s is not None else end_val
            else:
                idx_s = _pick_step_index(sorted_steps, s_h)
                if idx_s is None:
                    raise ValueError(
                        f"Init {init_ts}: missing accumulation start step {s_h:g}h (available={sorted_steps.tolist()})"
                    )
                inc = end_val - da.isel({step_dim: idx_s}, drop=True)
            inc = _nonnegative_increment(inc, item, unit)
            dur = e_h - s_h
            if is_rate_unit:
                inc = inc / dur
            valid_ts = _valid_timestamp(da, step_dim, init_ts, 0.5 * (s_h + e_h), init_cf=init_cf)
            return inc, valid_ts, unit, True

        lead_h = float(opts["lead_hours"])
        idx = _pick_step_index(sorted_steps, lead_h)
        if idx is None:
            raise ValueError(f"Init {init_ts}: missing lead step {lead_h:g}h (available={sorted_steps.tolist()})")
        end_val = da.isel({step_dim: idx}, drop=True)
        if lead_h == 0.0:
            raise ValueError(f"Init {init_ts}: cannot deaccumulate run-accumulated variable at lead_hours=0")
        if idx > 0:
            prev_h = float(sorted_steps[idx - 1])
            inc = end_val - da.isel({step_dim: idx - 1}, drop=True)
            dur = lead_h - prev_h
        else:
            inc = end_val
            dur = lead_h
        inc = _nonnegative_increment(inc, item, unit)
        if is_rate_unit and dur > 0:
            inc = inc / dur
        valid_ts = _valid_timestamp(da, step_dim, init_ts, lead_h, idx=idx, init_cf=init_cf)
        return inc, valid_ts, unit, True

    # Non-accumulated variable
    if "lead_window" in opts:
        s_h, e_h = float(opts["lead_window"][0]), float(opts["lead_window"][1])
        mask = (sorted_steps > s_h) & (sorted_steps <= e_h)
        if not mask.any():
            mask = (sorted_steps >= s_h) & (sorted_steps <= e_h)
        if not mask.any():
            raise ValueError(
                f"Init {init_ts}: no steps inside lead_window [{s_h:g}, {e_h:g}] (available={sorted_steps.tolist()})"
            )
        sub = da.isel({step_dim: np.where(mask)[0]})
        agg = opts.get("agg", "mean")
        if agg == "mean":
            val = sub.mean(dim=step_dim, skipna=True)
        elif agg == "sum":
            val = sub.sum(dim=step_dim, skipna=True, min_count=1)
        elif agg == "last":
            val = sub.isel({step_dim: -1}, drop=True)
        else:
            raise ValueError(f"Unsupported forecast agg {agg!r}")
        valid_ts = _valid_timestamp(da, step_dim, init_ts, 0.5 * (s_h + e_h), init_cf=init_cf)
        return val, valid_ts, unit, False

    lead_h = float(opts["lead_hours"])
    idx = _pick_step_index(sorted_steps, lead_h)
    if idx is None:
        raise ValueError(f"Init {init_ts}: missing lead step {lead_h:g}h (available={sorted_steps.tolist()})")
    val = da.isel({step_dim: idx}, drop=True)
    valid_ts = _valid_timestamp(da, step_dim, init_ts, lead_h, idx=idx, init_cf=init_cf)
    return val, valid_ts, unit, False


def _binding_expand_vars(binding: dict[str, Any], var_name: str) -> set[str] | None:
    """Return variable names needed to evaluate a forecast binding on elmindex files."""
    needed: set[str] = set()
    if var_name:
        needed.add(str(var_name))
    primary = binding.get("varname")
    if isinstance(primary, (list, tuple)):
        needed.update(str(v) for v in primary if v)
    elif primary:
        needed.add(str(primary))
    compute = binding.get("compute")
    if compute:
        if not compute_inputs_known(compute):
            return None
        needed.update(compute_dependency_names(compute))
    for fb in binding.get("fallbacks") or []:
        fb_name = fb.get("varname")
        if fb_name:
            needed.add(str(fb_name))
        conv = fb.get("convert")
        if conv:
            if not compute_inputs_known(conv):
                return None
            needed.update(compute_dependency_names(conv))
    return needed or None


def _open_run_dataset(
    run: ForecastRun,
    layout: str,
    *,
    mesh_file: str | None = None,
    expand_vars: set[str] | None = None,
    filter_by_keys: dict | None = None,
    drop_scalar_number: bool = True,
) -> xr.Dataset:
    if layout == "file_per_init":
        return open_field_dataset(
            str(run.files[0]),
            chunked=False,
            mesh_file=mesh_file,
            expand_vars=expand_vars,
            filter_by_keys=filter_by_keys,
            drop_scalar_number=drop_scalar_number,
        )
    if layout == "dir_per_init":
        if len(run.files) == 1:
            return open_field_dataset(
                str(run.files[0]),
                chunked=False,
                mesh_file=mesh_file,
                expand_vars=expand_vars,
                filter_by_keys=filter_by_keys,
                drop_scalar_number=drop_scalar_number,
            )
        return open_field_dataset(
            [str(p) for p in run.files],
            chunked=False,
            mesh_file=mesh_file,
            expand_vars=expand_vars,
            filter_by_keys=filter_by_keys,
            drop_scalar_number=drop_scalar_number,
        )
    raise ValueError(f"Unexpected layout {layout!r} in _open_run_dataset")


_FORECAST_META_COORDS = (
    "time",
    "step",
    "valid_time",
    "forecast_period",
    "lead_time",
    "lead",
    "init_time",
    "forecast_reference_time",
    "reference_time",
    "init",
)


def _extract_cftime_init(ds: xr.Dataset, init_ts: pd.Timestamp) -> Any:
    """Return a cftime init timestamp preserving non-Gregorian calendars even when ``time`` is 0-D scalar."""
    for key in ("forecast_reference_time", "init_time", "reference_time", "init"):
        if key in ds.coords and ds.coords[key].size > 0:
            val = np.atleast_1d(ds.coords[key].values)[0]
            if _is_cftime_value(val):
                return val
    for key in ("valid_time", "time"):
        if key not in ds.coords or not ds.coords[key].size:
            continue
        val = ds.coords[key].values.flat[0]
        if _is_cftime_value(val):
            cf_cls = type(val)
            return cf_cls(
                int(init_ts.year),
                int(init_ts.month),
                int(init_ts.day),
                int(init_ts.hour),
                int(init_ts.minute),
                int(init_ts.second),
                int(init_ts.microsecond),
            )
    return None


def _drop_non_dim_forecast_coords(piece: xr.DataArray) -> xr.DataArray:
    """Drop scalar/auxiliary forecast time coordinates before re-indexing onto valid_time."""
    to_drop = [name for name in _FORECAST_META_COORDS if name in piece.coords and name not in piece.dims]
    return piece.drop_vars(to_drop, errors="ignore") if to_drop else piece


def _extract_variable_series(
    layout: str,
    runs: list[ForecastRun],
    opts: dict[str, Any],
    binding: dict[str, Any],
    var_name: str,
    project,
    *,
    sample_only: bool = False,
    mesh_file: str | None = None,
    center_accumulations: bool = False,
) -> tuple[xr.DataArray | None, str, bool, list[pd.Timestamp]]:
    """Build a valid_time-indexed DataArray across all discovered runs for one variable."""
    member = opts.get("member")
    drop_scalar_number = str(member).strip().lower() != "all" if member is not None else True
    accum = binding.get("accumulated")
    # Materialized increments are centre-labelled. Clip both ways of selecting
    # the same interval on that label, even when an endpoint touches the window.
    centered_interval = center_accumulations and accum in ("run", "day")
    center = centered_interval and "lead_hours" in opts
    window_opts = {} if centered_interval else opts
    expand_vars = _binding_expand_vars(binding, var_name) if mesh_file else None
    filter_by_keys = binding.get("filter_by_keys")
    slices: list[xr.DataArray] = []
    valid_times: list[pd.Timestamp] = []
    eff_unit = binding["varunit"]
    deaccumulated = False

    win_bounds = _project_time_window(project) if project is not None and hasattr(project, "years") else None
    if layout == "multi_init_dataset":
        win_start, win_end = _project_time_window(project)
        init_hours = set(opts.get("init_hours") or ())
        for f in runs[0].files:
            raw = open_field_dataset(
                str(f),
                chunked=False,
                filter_by_keys=filter_by_keys,
                drop_scalar_number=drop_scalar_number,
            )
            try:
                ds = _normalize_forecast_clock(raw)
                dims = _find_multi_init_dims(ds)
                if dims is None:
                    raise ValueError(f"Dataset {f} has no recognizable (init_time, step) dimensions")
                init_dim, step_dim = dims
                if not _date_coord(ds.coords[init_dim]):
                    raise ValueError(f"Cannot determine forecast initialization dates from {init_dim}")
                raw_inits = list(ds.coords[init_dim].values)
                init_vals = pd.DatetimeIndex([_as_naive_timestamp(v) for v in raw_inits])
                if init_vals.tz is not None:
                    init_vals = init_vals.tz_convert("UTC").tz_localize(None)
                step_hours = _to_step_hours(ds.coords[step_dim])
                da, eff_unit = _extract_variable_from_ds(ds, binding, var_name, member)
                da = da.load()
            finally:
                raw.close()
            for idx_i, (raw_init, init_ts) in enumerate(zip(raw_inits, init_vals)):
                if init_hours and int(init_ts.hour) not in init_hours:
                    continue
                init_cf = raw_init if _is_cftime_value(raw_init) else None
                if "lead_window" in window_opts:
                    s_off, e_off = float(opts["lead_window"][0]), float(opts["lead_window"][1])
                    if (
                        _shift_timestamp(init_ts, e_off, init_cf=init_cf) < win_start
                        or _shift_timestamp(init_ts, s_off, init_cf=init_cf) > win_end
                    ):
                        continue
                else:
                    lead_off = _target_valid_offset_hours(opts)
                    if center:
                        lead_off = _increment_center(step_hours, lead_off)
                    if not (win_start <= _shift_timestamp(init_ts, lead_off, init_cf=init_cf) <= win_end):
                        continue
                # A one-step run may attach valid_time to the init axis alone.
                single = da.isel({init_dim: idx_i}).drop_vars(init_dim, errors="ignore")
                _forecast_steps(single, init_ts, step_dim, step_hours)
                piece, valid_ts, eff_unit, deaccumulated = _slice_one_series(
                    single, step_hours, init_ts, opts, binding, eff_unit, step_dim=step_dim, init_cf=init_cf
                )
                if center:
                    valid_ts = _shift_timestamp(init_ts, lead_off, init_cf=init_cf)
                valid_times.append(valid_ts)
                if not sample_only:
                    slices.append(_drop_non_dim_forecast_coords(piece).expand_dims(time=[valid_ts]))
                else:
                    break
            if sample_only and valid_times:
                break
    elif layout == "file_per_init_step":
        for run in runs:
            step_map = run.step_files or {}
            avail = np.array(sorted(step_map.keys()), dtype=float)
            needed: list[float]
            if "lead_window" in opts:
                s_h, e_h = float(opts["lead_window"][0]), float(opts["lead_window"][1])
                if accum == "run":
                    needed = [e_h] if (s_h == 0.0 and _pick_step_index(avail, 0.0) is None) else [s_h, e_h]
                else:
                    pick = [h for h in avail if s_h < h <= e_h] or [h for h in avail if s_h <= h <= e_h]
                    needed = pick
            else:
                lead_h = float(opts["lead_hours"])
                if accum in ("run", "day"):
                    idx = _pick_step_index(avail, lead_h)
                    if idx is None:
                        if run.padded:
                            continue
                        raise ValueError(
                            f"Init {run.init_time}: missing lead step {lead_h:g}h (available={avail.tolist()})"
                        )
                    needed = [float(avail[idx - 1]), lead_h] if idx > 0 else [lead_h]
                else:
                    needed = [lead_h]
            if run.padded and any(_pick_step_index(avail, h) is None for h in needed):
                continue
            parts = []
            used_steps = []
            skip_padded = False
            run_init_cf: Any = None
            for h in needed:
                idx = _pick_step_index(avail, h)
                if idx is None:
                    raise ValueError(f"Init {run.init_time}: missing lead step {h:g}h (available={avail.tolist()})")
                step_key = float(avail[idx])
                raw = open_field_dataset(
                    str(step_map[step_key]),
                    chunked=False,
                    mesh_file=mesh_file,
                    expand_vars=expand_vars,
                    filter_by_keys=filter_by_keys,
                    drop_scalar_number=drop_scalar_number,
                )
                try:
                    ds = _normalize_forecast_clock(raw)
                    ds_init_cf = _extract_cftime_init(ds, run.init_time)
                    if run_init_cf is None and ds_init_cf is not None:
                        run_init_cf = ds_init_cf
                    if run.padded and not center and not _is_non_gregorian_cftime(ds_init_cf):
                        skip_padded = True
                        break
                    if center and win_bounds is not None:
                        midpoint = _shift_timestamp(run.init_time, _increment_center(avail, lead_h), init_cf=ds_init_cf)
                        if not win_bounds[0] <= midpoint <= win_bounds[1]:
                            skip_padded = True
                            break
                    step_dim = next((name for name in _STEP_DIM_CANDIDATES if name in ds.dims), "time")
                    _forecast_steps(ds, run.init_time, step_dim, np.array([step_key]))
                    da, eff_unit = _extract_variable_from_ds(ds, binding, var_name, member)
                    step_time: Any = run.init_time + pd.Timedelta(hours=step_key)
                    raw_t: Any = None
                    if "time" in da.dims and da.sizes["time"] == 1:
                        if "time" in da.coords and _is_cftime_value(da.coords["time"].values[0]):
                            raw_t = da.coords["time"].values[0]
                        da = da.isel(time=0, drop=True)
                    elif "time" in da.coords and da.coords["time"].ndim == 0:
                        cand_t = da.coords["time"].values.item()
                        if _is_cftime_value(cand_t):
                            raw_t = cand_t
                    for cand in _STEP_DIM_CANDIDATES:
                        if cand in da.dims and da.sizes[cand] == 1:
                            da = da.isel({cand: 0}, drop=True)
                    if (
                        "valid_time" in ds.coords
                        and ds.coords["valid_time"].size == 1
                        and _is_cftime_value(vt_val := np.atleast_1d(ds.coords["valid_time"].values)[0])
                    ):
                        step_time = vt_val
                    elif ds_init_cf is not None:
                        from datetime import timedelta

                        if raw_t is not None and abs((raw_t - ds_init_cf).total_seconds() / 3600.0 - step_key) < 1e-3:
                            step_time = raw_t
                        else:
                            step_time = ds_init_cf + timedelta(hours=step_key)
                    parts.append(_drop_non_dim_forecast_coords(da.load()).expand_dims(time=[step_time]))
                    used_steps.append(step_key)
                finally:
                    raw.close()
            if skip_padded or not parts:
                continue
            combined = xr.concat(parts, dim="time")
            piece, valid_ts, eff_unit, deaccumulated = _slice_one_series(
                combined,
                np.array(used_steps, dtype=float),
                run.init_time,
                opts,
                binding,
                eff_unit,
                step_dim="time",
                init_cf=run_init_cf,
            )
            if center:
                valid_ts = _shift_timestamp(run.init_time, _increment_center(avail, lead_h), init_cf=run_init_cf)
            if win_bounds is not None and not _run_window_matches(
                combined, "time", run.init_time, window_opts, valid_ts, win_bounds, init_cf=run_init_cf
            ):
                continue
            valid_times.append(valid_ts)
            if sample_only:
                break
            slices.append(_drop_non_dim_forecast_coords(piece).expand_dims(time=[valid_ts]))
    else:
        for run in runs:
            raw = _open_run_dataset(
                run,
                layout,
                mesh_file=mesh_file,
                expand_vars=expand_vars,
                filter_by_keys=filter_by_keys,
                drop_scalar_number=drop_scalar_number,
            )
            try:
                ds = _normalize_forecast_clock(raw)
                init_cf = _extract_cftime_init(ds, run.init_time)
                if run.padded:
                    if not center and not _is_non_gregorian_cftime(init_cf):
                        continue
                    pad_step_dim = next(
                        (cand for cand in _STEP_DIM_CANDIDATES if cand in ds.dims and cand in ds.coords),
                        None,
                    )
                    if "time" in ds.dims:
                        pad_steps = _forecast_steps(ds, run.init_time, "time")
                        pad_coord = ds["time"]
                        pad_dim = "time"
                    elif pad_step_dim is not None:
                        pad_steps = _to_step_hours(ds.coords[pad_step_dim])
                        pad_coord = ds[pad_step_dim]
                        pad_dim = pad_step_dim
                    else:
                        scalar_step = next(
                            (cand for cand in _STEP_DIM_CANDIDATES if cand in ds.coords and ds.coords[cand].size == 1),
                            None,
                        )
                        if scalar_step is None:
                            continue
                        pad_steps = _to_step_hours(ds.coords[scalar_step])
                        pad_coord = ds[scalar_step]
                        pad_dim = scalar_step
                    if "lead_window" in opts:
                        s_h, e_h = float(opts["lead_window"][0]), float(opts["lead_window"][1])
                        if accum == "run":
                            has_end = _pick_step_index(pad_steps, e_h) is not None
                            has_start = s_h == 0.0 or _pick_step_index(pad_steps, s_h) is not None
                            has_step = has_end and has_start
                        else:
                            has_step = bool(((pad_steps > s_h) & (pad_steps <= e_h)).any()) or bool(
                                ((pad_steps >= s_h) & (pad_steps <= e_h)).any()
                            )
                        if not has_step:
                            continue
                        if win_bounds is not None and not _run_window_matches(
                            pad_coord, pad_dim, run.init_time, opts, run.init_time, win_bounds, init_cf=init_cf
                        ):
                            continue
                    else:
                        lead_h = float(opts["lead_hours"])
                        pad_idx = _pick_step_index(pad_steps, lead_h)
                        if pad_idx is None:
                            continue
                        pad_valid = _valid_timestamp(
                            pad_coord, pad_dim, run.init_time, lead_h, idx=pad_idx, init_cf=init_cf
                        )
                        if center:
                            pad_valid = _shift_timestamp(
                                run.init_time, _increment_center(pad_steps, lead_h), init_cf=init_cf
                            )
                        if win_bounds is not None and not _run_window_matches(
                            pad_coord, pad_dim, run.init_time, opts, pad_valid, win_bounds, init_cf=init_cf
                        ):
                            continue
                da, eff_unit = _extract_variable_from_ds(ds, binding, var_name, member)
                if "time" in da.dims:
                    step_dim = "time"
                else:
                    step_dim = next(
                        (cand for cand in _STEP_DIM_CANDIDATES if cand in da.dims and cand in da.coords),
                        None,
                    )
                    if step_dim is None:
                        scalar_step = next(
                            (cand for cand in _STEP_DIM_CANDIDATES if cand in da.coords and da.coords[cand].size == 1),
                            None,
                        )
                        if scalar_step is None:
                            raise ValueError(
                                f"Forecast file(s) for init {run.init_time} have no 'time' or 'step' dimension"
                            )
                        coord_attrs = dict(da.coords[scalar_step].attrs)
                        coord_encoding = dict(da.coords[scalar_step].encoding)
                        coord_vals = np.atleast_1d(da.coords[scalar_step].values)
                        da = da.drop_vars(scalar_step).expand_dims({scalar_step: coord_vals})
                        da.coords[scalar_step].attrs = coord_attrs
                        da.coords[scalar_step].encoding = coord_encoding
                        step_dim = scalar_step
                steps = _forecast_steps(ds if step_dim in ds.dims else da, run.init_time, step_dim)
                piece, valid_ts, eff_unit, deaccumulated = _slice_one_series(
                    da, steps, run.init_time, opts, binding, eff_unit, step_dim=step_dim, init_cf=init_cf
                )
                if center:
                    valid_ts = _shift_timestamp(
                        run.init_time, _increment_center(steps, float(opts["lead_hours"])), init_cf=init_cf
                    )
                if win_bounds is not None and not _run_window_matches(
                    da, step_dim, run.init_time, window_opts, valid_ts, win_bounds, init_cf=init_cf
                ):
                    continue
                if not sample_only:
                    piece = piece.load()
            finally:
                raw.close()
            valid_times.append(valid_ts)
            if sample_only:
                break
            slices.append(_drop_non_dim_forecast_coords(piece).expand_dims(time=[valid_ts]))

    if not valid_times:
        raise ValueError(f"No forecast samples matched {var_name} with forecast options {opts}")
    idx_valid = pd.DatetimeIndex(valid_times)
    if idx_valid.has_duplicates:
        dups = idx_valid[idx_valid.duplicated()].unique()[:5].tolist()
        raise ValueError(
            f"Duplicate valid_time values produced for {var_name}: {dups}. "
            "Set forecast.init_hours (e.g. [0]) or narrow forecast.lead_window to avoid overlapping forecasts."
        )
    if sample_only:
        return None, eff_unit, deaccumulated, sorted(valid_times)

    merged = xr.concat(slices, dim="time").sortby("time")
    merged.name = var_name
    merged.attrs = {**merged.attrs, "units": eff_unit}
    merged.encoding["zlib"] = True
    merged.encoding["complevel"] = 3
    return merged, eff_unit, deaccumulated, sorted(valid_times)


def _resolve_mpas_mesh_path(run_files: tuple[Path, ...], root: Path, mpas_opts: dict[str, Any]) -> Path:
    raw = str(mpas_opts["mesh_file"])
    candidate = Path(os.path.expanduser(os.path.expandvars(raw)))
    if candidate.is_absolute():
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"MPAS mesh_file not found: {candidate}")
    search_bases = [root]
    if run_files:
        search_bases = [run_files[0].parent, run_files[0].parent.parent, root]
    for base in search_bases:
        path = (base / candidate).resolve()
        if path.is_file():
            return path
    raise FileNotFoundError(f"MPAS mesh_file {raw!r} not found under {root}")


def _extract_mpas_forecast_series(
    runs: list[ForecastRun],
    opts: dict[str, Any],
    entry,
    var_name: str,
    project,
    *,
    sample_only: bool = False,
    cache_dir: Path | None = None,
) -> tuple[xr.DataArray | None, str, bool, list[pd.Timestamp]]:
    """Extract, deaccumulate, slice by lead, and remap native MPAS rolling forecasts."""
    from openbench.data.mpas_mesh import MpasMesh
    from openbench.data.mpas_monthly import FIELDS, _CUMULATIVE, _records
    from openbench.data.mpas_wind import WIND_FIELDS, WindStencil

    if var_name not in FIELDS:
        raise ValueError(f"Unsupported MPAS forecast variable {var_name!r}; expected one of {sorted(FIELDS)}")
    mpas_opts = dict(entry.mpas or {})
    root = Path(entry.root_dir).resolve()
    out_unit, native_keys = FIELDS[var_name]
    is_cum = var_name in _CUMULATIVE
    signed_udrunoff = bool(mpas_opts.get("signed_udrunoff", False))
    mesh_cache: dict[Path, MpasMesh] = {}

    slices: list[xr.DataArray] = []
    valid_times: list[pd.Timestamp] = []
    deaccumulated = False
    active_mesh: MpasMesh | None = None

    for run in runs:
        if run.padded and not (is_cum and "lead_hours" in opts):
            continue
        mesh_path = _resolve_mpas_mesh_path(run.files, root, mpas_opts)
        mesh = mesh_cache.get(mesh_path)
        if mesh is None:
            mesh = MpasMesh.from_file(mesh_path, land_only=bool(mpas_opts.get("land_only", True)))
            mesh_cache[mesh_path] = mesh
        wind = None
        if set(native_keys).intersection(WIND_FIELDS):
            level = mpas_opts.get("wind_level")
            if level is None:
                raise ValueError(f"MPAS forecast variable {var_name!r} requires mpas.wind_level")
            from netCDF4 import Dataset
            from openbench.util._nc_paths import open_nc_header

            with open_nc_header(Dataset, mesh_path) as nc:
                wind = WindStencil(nc, int(level))

        stamps: list[pd.Timestamp] = []
        rows: list[np.ndarray] = []
        for path in run.files:
            for stamp, data in _records(path, mesh, native_keys, wind=wind):
                if var_name == "Precipitation":
                    arr = data["rainc"] + data["rainnc"]
                elif var_name == "Total_Runoff":
                    ud = data["udrunoff"]
                    arr = data["sfcrunoff"] + ud
                    if not signed_udrunoff:
                        arr = np.where(ud >= -1e-3, arr, np.nan)
                elif var_name == "Surface_Wind_Speed":
                    arr = data["u10"]
                else:
                    arr = data[native_keys[0]]
                stamps.append(_as_naive_timestamp(stamp))
                rows.append(np.asarray(arr, dtype=np.float64))
        if not stamps:
            raise ValueError(f"No MPAS records read for init {run.init_time} from {run.files}")
        stack = np.stack(rows, axis=0)
        steps = np.array([(ts - run.init_time) / pd.Timedelta(hours=1) for ts in stamps], dtype=float)
        da = xr.DataArray(
            stack,
            dims=("time", "nCells"),
            coords={"time": pd.DatetimeIndex(stamps)},
            name=var_name,
            attrs={"units": "mm" if is_cum else out_unit},
        )
        run_binding = {"accumulated": "run" if is_cum else None, "varunit": out_unit}
        if run.padded and _pick_step_index(steps, float(opts["lead_hours"])) is None:
            continue
        piece, valid_ts, _, deacc = _slice_one_series(
            da, steps, run.init_time, opts, run_binding, "mm" if is_cum else out_unit, step_dim="time"
        )
        if is_cum:
            if "lead_window" in opts:
                dur = float(opts["lead_window"][1]) - float(opts["lead_window"][0])
            else:
                sorted_steps = np.sort(steps)
                lead_h = float(opts["lead_hours"])
                idx = _pick_step_index(sorted_steps, lead_h)
                dur = lead_h - float(sorted_steps[idx - 1]) if (idx is not None and idx > 0) else lead_h
                valid_ts = _shift_timestamp(run.init_time, lead_h - dur / 2)
            if dur <= 0:
                raise ValueError(f"Invalid cumulative MPAS forecast duration: {dur}")
            piece = piece * (24.0 / dur)
            deaccumulated = True
        else:
            deaccumulated = deaccumulated or deacc
        if project is not None and hasattr(project, "years"):
            mpas_win = _project_time_window(project)
            if not _in_valid_window(valid_ts, {} if is_cum else opts, *mpas_win):
                continue
        active_mesh = mesh
        valid_times.append(valid_ts)
        if sample_only:
            break
        slices.append(piece.expand_dims(time=[valid_ts]))

    if not valid_times:
        raise ValueError(f"No MPAS forecast samples matched {var_name} with forecast options {opts}")
    idx_valid = pd.DatetimeIndex(valid_times)
    if idx_valid.has_duplicates:
        raise ValueError(f"Duplicate valid_time values produced for MPAS forecast {var_name}")
    if sample_only:
        return None, out_unit, deaccumulated, sorted(valid_times)

    cell_da = xr.concat(slices, dim="time").sortby("time")
    remap_mode = str(mpas_opts.get("remap", "auto")).lower()
    if active_mesh is None:
        raise ValueError("MPAS mesh could not be loaded")
    res = float(getattr(project, "grid_res", None) or 0.5)
    if remap_mode in {"auto", "conservative"} and active_mesh.has_polygons:
        lat, lon, weights = active_mesh.conservative_target(res, cache_dir=cache_dir)
        mapped = weights.apply(cell_da.values)
        out = xr.DataArray(
            mapped,
            dims=("time", "lat", "lon"),
            coords={"time": cell_da.coords["time"], "lat": lat, "lon": lon},
            name=var_name,
            attrs={"units": out_unit},
        )
    elif remap_mode == "conservative":
        raise ValueError("MPAS conservative remapping requires polygon vertex arrays in mpas.mesh_file")
    else:
        lat, lon, indices = active_mesh.target(res)
        valid_idx = indices >= 0
        safe_idx = np.maximum(indices, 0)
        vals = cell_da.values[:, safe_idx]
        vals[:, ~valid_idx] = np.nan
        out = xr.DataArray(
            vals,
            dims=("time", "lat", "lon"),
            coords={"time": cell_da.coords["time"], "lat": lat, "lon": lon},
            name=var_name,
            attrs={"units": out_unit},
        )
    out["lat"].attrs = {"units": "degrees_north"}
    out["lon"].attrs = {"units": "degrees_east"}
    return out, out_unit, deaccumulated, sorted(valid_times)


def _file_stat_sig(path: str | Path) -> list[Any]:
    p = Path(path)
    try:
        st = p.stat()
        return [str(p.resolve()), st.st_size, st.st_mtime_ns]
    except OSError:
        return [str(p), None, None]


def _cache_digest(
    layout: str,
    runs: list[ForecastRun],
    opts: dict[str, Any],
    bindings: dict[str, dict[str, Any]],
    *,
    mpas_opts: dict[str, Any] | None = None,
    grid_res: float | None = None,
    years: list[int] | tuple[int, int] | None = None,
    date_range: list[str] | tuple[str, str] | None = None,
    timezone: float | None = None,
    mesh_file: str | None = None,
    mpas_mesh_paths: list[Path] | None = None,
) -> str:
    from openbench.runner.hashing import algorithm_source_fingerprint

    payload: dict[str, Any] = {
        "version": FORECAST_VERSION,
        "source_fingerprint": algorithm_source_fingerprint(("openbench.data.forecast",)),
        "layout": layout,
        "opts": opts,
        "bindings": bindings,
        "files": [],
    }
    if years is not None:
        payload["years"] = list(years)
    if date_range is not None:
        payload["date_range"] = list(date_range)
    if timezone:
        payload["timezone"] = timezone
    if mesh_file:
        payload["mesh_file"] = _file_stat_sig(mesh_file)
    if mpas_opts:
        payload["mpas"] = mpas_opts
        payload["grid_res"] = grid_res
        if mpas_mesh_paths:
            payload["mpas_mesh_files"] = [_file_stat_sig(p) for p in mpas_mesh_paths]
    for run in runs:
        for path in run.files:
            payload["files"].append(_file_stat_sig(path))
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return sha256(raw).hexdigest()


def _infer_cadence_from_times(times: list[pd.Timestamp], opts: dict[str, Any] | None = None) -> str:
    if len(times) < 2:
        if opts and "lead_window" in opts:
            width = float(opts["lead_window"][1]) - float(opts["lead_window"][0])
            if width > 0 and abs(width - round(width)) < 1e-3:
                h = int(round(width))
                if h == 1:
                    return "Hour"
                if h == 24:
                    return "Day"
                return f"{h}Hour"
        return "Day"
    diffs = pd.Series(sorted(times)).diff().dropna()
    hours = float(diffs.median() / pd.Timedelta(hours=1))
    if hours <= 0:
        return "Day"
    if 27 * 24 <= hours <= 32 * 24:
        return "Month"
    if 360 * 24 <= hours <= 367 * 24:
        return "Year"
    if abs(hours - round(hours)) < 1e-3:
        h = int(round(hours))
        if h == 1:
            return "Hour"
        if h == 24:
            return "Day"
        return f"{h}Hour"
    return f"{max(1, int(round(hours)))}Hour"


def prepare_entry(
    entry,
    project,
    variables,
    *,
    label: str = "forecast",
    mode: str = "run",
    force: bool = False,
    warnings=None,
    station_vars=None,
    allocation_vars=(),
):
    """Validate or materialize a rolling-forecast simulation entry into standard valid_time NetCDF."""
    if mode not in {"quick", "deep", "run"}:
        raise ValueError(f"Unknown preparation mode {mode!r}")
    from openbench.data.registry.manager import get_registry

    opts = dict(entry.forecast or {})
    root = Path(entry.root_dir).resolve()
    profile = get_registry().get_model(entry.model)
    bindings = {var: _resolve_var_binding(entry, profile, var) for var in variables}

    mpas_opts = dict(entry.mpas) if getattr(entry, "mpas", None) else None
    layout, runs = discover_forecast_runs(
        root,
        opts,
        project,
        accumulated=bool(mpas_opts) or any(b["accumulated"] in ("run", "day") for b in bindings.values()),
    )
    mesh_file = getattr(entry, "mesh_file", None)
    if mesh_file:
        mesh_path = Path(os.path.expanduser(os.path.expandvars(mesh_file)))
        abs_mesh = str((mesh_path if mesh_path.is_absolute() else root / mesh_path).resolve())
    else:
        abs_mesh = None

    if mode in {"quick", "deep"}:
        sample_only = mode == "quick"
        for var in variables:
            if mpas_opts:
                _extract_mpas_forecast_series(runs, opts, entry, var, project, sample_only=sample_only)
            else:
                _extract_variable_series(
                    layout,
                    runs,
                    opts,
                    bindings[var],
                    var,
                    project,
                    sample_only=sample_only,
                    mesh_file=abs_mesh,
                    center_accumulations=True,
                )
        return entry

    mpas_mesh_paths: list[Path] | None = None
    if mpas_opts and runs:
        seen_meshes: set[Path] = set()
        for run in runs:
            try:
                mp = _resolve_mpas_mesh_path(run.files, root, mpas_opts)
            except FileNotFoundError:
                continue
            if mp not in seen_meshes:
                seen_meshes.add(mp)
        mpas_mesh_paths = sorted(seen_meshes) if seen_meshes else None

    digest = _cache_digest(
        layout,
        runs,
        opts,
        bindings,
        mpas_opts=mpas_opts,
        grid_res=getattr(project, "grid_res", None),
        years=getattr(project, "years", None),
        date_range=getattr(project, "date_range", None),
        timezone=getattr(project, "timezone", None),
        mesh_file=abs_mesh,
        mpas_mesh_paths=mpas_mesh_paths,
    )
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label))
    cache_dir = Path(project.output_dir).resolve() / ".openbench-forecast" / f"{safe_label}_{digest[:16]}"
    marker_path = cache_dir / ".ready.json"
    if marker_path.is_file() and not force:
        try:
            meta = json.loads(marker_path.read_text(encoding="utf-8"))
            if meta.get("digest") == digest and all((cache_dir / f"{v}.nc").is_file() for v in variables):
                logger.info("Reusing cached rolling-forecast inputs for %s at %s", label, cache_dir)
                return replace(
                    entry,
                    root_dir=str(cache_dir),
                    forecast=None,
                    mpas=None,
                    data_groupby="single",
                    tim_res=meta["tim_res"],
                    variables=meta["variables"],
                    streams=None,
                    mesh_file=None if mpas_opts else abs_mesh,
                )
        except Exception:
            pass

    cache_dir.mkdir(parents=True, exist_ok=True)
    materialized_vars: dict[str, dict[str, Any]] = {}
    all_times: list[pd.Timestamp] = []
    for var in variables:
        if mpas_opts:
            series, eff_unit, deaccumulated, vtimes = _extract_mpas_forecast_series(
                runs, opts, entry, var, project, sample_only=False, cache_dir=cache_dir / "weights"
            )
        else:
            series, eff_unit, deaccumulated, vtimes = _extract_variable_series(
                layout,
                runs,
                opts,
                bindings[var],
                var,
                project,
                sample_only=False,
                mesh_file=abs_mesh,
                center_accumulations=True,
            )
        if series is None:
            raise ValueError(f"No forecast samples for {var}")
        # The prepared clock must agree with the project calendar even for a
        # single valid time, where cadence inference defaults to Day.
        zone = float(getattr(project, "timezone", None) or 0)
        if zone:
            delta = pd.Timedelta(hours=zone)
            vtimes = [stamp + delta for stamp in vtimes]
            series = series.assign_coords(time=vtimes)
        all_times = vtimes if not all_times else all_times
        out_path = cache_dir / f"{var}.nc"
        ds_out = series.to_dataset(name=var)
        ds_out.attrs["forecast_layout"] = layout
        ds_out.attrs["forecast_options"] = json.dumps(opts, sort_keys=True)
        write_netcdf_atomic(ds_out, str(out_path), compression=None)
        tp = "center" if (deaccumulated or "lead_window" in opts) else "instant"
        var_cfg: dict[str, Any] = {
            "varname": var,
            "varunit": eff_unit,
            "prefix": var,
            "suffix": "",
            "data_groupby": "single",
            "time_position": tp,
            "accumulated": "none",
        }
        if zone:
            var_cfg["timezone"] = zone
        materialized_vars[var] = var_cfg

    cadence = _infer_cadence_from_times(all_times, opts)
    meta = {
        "digest": digest,
        "version": FORECAST_VERSION,
        "layout": layout,
        "tim_res": cadence,
        "variables": materialized_vars,
        "init_count": len(runs),
        "valid_start": all_times[0].isoformat(),
        "valid_end": all_times[-1].isoformat(),
    }

    def _write_marker(tmp_path: Path) -> None:
        tmp_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    write_file_atomic(marker_path, _write_marker, suffix=".tmp.json")
    return replace(
        entry,
        root_dir=str(cache_dir),
        forecast=None,
        mpas=None,
        data_groupby="single",
        tim_res=cadence,
        variables=materialized_vars,
        streams=None,
        mesh_file=None if mpas_opts else abs_mesh,
    )
