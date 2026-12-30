"""Build the station table for a merged reference when evaluation starts."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from hashlib import blake2s
import logging
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import xarray as xr

from openbench.config.user_settings import get_user_config_dir
from openbench.data._processing_station_core import (
    _MERGED_STATION_ID_VARS,
    _decode_station_cf,
    _station_identity,
    _station_value_to_string,
)
from openbench.data._station_match_cache import station_axes
from openbench.data.coordinates import MERGED_STATION_DIM_NAMES, find_lat_name, find_lon_name
from openbench.data.station_missing import missing_sentinels, valid_station_mask
from openbench.data.time_position import apply_time_position
from openbench.util.names import get_xarray_key_case_insensitive
from openbench.util.netcdf import open_raw_station_dataset, write_file_atomic
from openbench.util.station_ids import station_id_key

_BLOCK_VALUES = 2**21
_COLUMNS = ("ID", "SYEAR", "EYEAR", "LON", "LAT")


def _valid_ids(ids):
    return all(s and s not in (".", "..") and "/" not in s and "\\" not in s and "\0" not in s for s in ids)


def _station_labels(raw, dim):
    for candidate in (*_MERGED_STATION_ID_VARS, dim):
        name = get_xarray_key_case_insensitive(raw, candidate)
        if name and dim in raw[name].dims:
            labels = raw[name]
            values = np.moveaxis(labels.values, labels.get_axis_num(dim), 0)
            ids = np.asarray([_station_value_to_string(value) for value in values], dtype=str)
            if not _valid_ids(ids):
                raise ValueError(f"Invalid station ID in {name}")
            counts = Counter(map(station_id_key, ids))
            if len(counts) != len(ids):
                duplicates = [key for key, count in counts.items() if count > 1]
                examples = ", ".join(duplicates[:3])
                raise ValueError(f"Ambiguous duplicate station IDs in {name} ({len(duplicates)} IDs, e.g. {examples})")
            return ids
    raise ValueError(f"No station IDs on dimension {dim}")


@lru_cache(maxsize=64)
def _station_field_checks(identity):
    """Validate each station axis once per file, retaining no identifier arrays."""
    issues = {}
    with open_raw_station_dataset(identity[0]) as raw:
        for dim in raw.sizes:
            if dim.lower() in MERGED_STATION_DIM_NAMES:
                try:
                    _station_labels(raw, dim)
                except ValueError as exc:
                    issues[dim] = str(exc)
        fields = {}
        for name, field in raw.variables.items():
            dim = next((d for d in field.dims if d.lower() in MERGED_STATION_DIM_NAMES), None)
            fields[name.lower()] = issues.get(dim) if dim else f"No station dimension for {name}"
        return fields


def checked_station_fields(path, candidates, *, all_candidates=False):
    """Check the automatic station index without loading observation values."""
    fields = _station_field_checks(_station_identity(path))
    for candidate in candidates:
        key = candidate.lower()
        if key in fields:
            if fields[key]:
                raise ValueError(fields[key])
            if not all_candidates:
                break
    return set(fields)


def _valid_years(field, dim, years):
    """Read tiles along both axes so neither large networks nor long clocks defeat the budget."""
    n = field.sizes[dim]
    start = np.full(n, np.iinfo(np.int64).max)
    end = np.full(n, np.iinfo(np.int64).min)
    sentinels = missing_sentinels(field.attrs, field.encoding)
    chunks = field.encoding.get("preferred_chunks", {})
    width = min(_BLOCK_VALUES, max(1, len(years)))
    # Keep station blocks aligned with the on-disk chunks where possible.
    row_chunk = chunks.get(dim, 1)
    rows = min(n or 1, _BLOCK_VALUES, max(1, _BLOCK_VALUES // width // row_chunk) * row_chunk)
    width = _BLOCK_VALUES // rows
    if chunks.get("time", 1) <= width < len(years):
        width -= width % chunks.get("time", 1)
    for i in range(0, n, rows):
        stations = slice(i, i + rows)
        for j in range(0, len(years), width):
            times = slice(j, j + width)
            data = field.variable.isel({dim: stations, "time": times}).values
            mask = valid_station_mask(data if field.dims[0] == dim else data.T, sentinels)
            dates = np.broadcast_to(years[times], mask.shape)
            first = dates.min(axis=1, where=mask, initial=np.iinfo(np.int64).max)
            last = dates.max(axis=1, where=mask, initial=np.iinfo(np.int64).min)
            start[stations] = np.minimum(start[stations], first)
            end[stations] = np.maximum(end[stations], last)
    return start, end


def _read_product(path, variable, position, tim_res, identity):
    with open_raw_station_dataset(path) as raw:
        name = get_xarray_key_case_insensitive(raw, variable)
        if not name:
            raise ValueError(f"{path}: no field {variable}")
        dims = raw[name].dims
        dim = next((d for d in dims if d.lower() in MERGED_STATION_DIM_NAMES), None)
        if not dim or len(dims) != 2 or "time" not in dims or "time" not in raw:
            raise ValueError(f"{path}: expected station and time dimensions for {variable}, found {dims}")
        axes = station_axes.get()
        key = (identity, dim, position, tim_res, str(raw[name].attrs.get("cell_methods", "")))
        if axes is not None and key in axes:
            ids, x, y, years = axes[key]
            # Apply packing and fill values to this field without rereading its clock.
            data = xr.decode_cf(xr.Dataset({name: raw.variables[name]}), decode_times=False, decode_timedelta=False)
        else:
            station_vars = [k for k, v in raw.variables.items() if v.dims == (dim,)]
            lon, lat = find_lon_name(station_vars), find_lat_name(station_vars)
            if not lon or not lat:
                raise ValueError(f"{path}: missing per-station longitude or latitude")
            ids = _station_labels(raw, dim)
            # Decode only these variables. Unrelated VLEN provenance can expand to terabytes.
            keys = {
                name,
                lon,
                lat,
                "time",
                "time_bnds",
                "time_bounds",
                "history_window_seconds",
                "history_window_end_minutes",
                raw.time.attrs.get("bounds"),
            }
            data = _decode_station_cf(xr.Dataset({k: v for k, v in raw.variables.items() if k in keys}))
            data = apply_time_position(
                data, position=position, tim_res=tim_res, native_name=name, source_files=[str(path)]
            )
            if not hasattr(data.time, "dt") or data.time.isnull().any():
                raise ValueError(f"{path}: invalid station time axis")
            years = data.time.dt.year.values.astype(np.int64)
            x, y = data[lon].values, data[lat].values
            if axes is not None:
                values = ids, x, y, years
                size = sum(a.nbytes for group in axes.values() for a in group)
                if len(axes) < 16 and size + sum(a.nbytes for a in values) <= 16 * 1024**2:
                    axes[key] = values
        start, end = _valid_years(data[name], dim, years)
        keep = (start <= end) & (x >= -360) & (x <= 360) & (y >= -90) & (y <= 90)
        return {k: v[keep] for k, v in zip(_COLUMNS, (ids, start, end, x, y))}


def _valid_cache(rows):
    ids = rows["ID"]
    if ids.ndim != 1 or ids.dtype.kind != "U" or any(v.shape != ids.shape for v in rows.values()):
        return False
    return (
        (rows["SYEAR"] <= rows["EYEAR"]).all()
        and (np.abs(rows["LON"]) <= 360).all()
        and (np.abs(rows["LAT"]) <= 90).all()
        and _valid_ids(ids)
    )


def merged_station_list(path, variable: str, *, position="auto", tim_res=None) -> pd.DataFrame:
    """Return independent station rows with the first and last valid years of this field."""
    path = Path(path).absolute()
    identity = _station_identity(path)
    key = blake2s(repr((str(path), variable, position, tim_res)).encode()).hexdigest()
    cache = get_user_config_dir() / "cache" / "merged-stations" / f"{key}.npz"
    stamp = repr((1, key, identity))
    rows = None
    try:
        with np.load(cache, allow_pickle=False) as saved:
            if saved["stamp"].item() == stamp:
                candidate = {k: saved[k] for k in _COLUMNS}
                if _valid_cache(candidate) and _station_identity(path) == identity:
                    rows = candidate
    except (OSError, ValueError, TypeError, KeyError, BadZipFile, EOFError):
        pass
    if rows is None:
        rows = _read_product(path, variable, position, tim_res, identity)
        if _station_identity(path) != identity:
            raise OSError(f"Station source changed while indexing {path}")
        try:
            write_file_atomic(cache, lambda out: np.savez(out, stamp=stamp, **rows), suffix=".npz")
        except OSError as exc:
            logging.debug("Could not cache station index for %s: %s", path, exc)
    result = pd.DataFrame(rows)
    result["DIR"] = str(path)
    return result
