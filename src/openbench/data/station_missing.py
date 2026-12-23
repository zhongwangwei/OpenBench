"""Missing-value handling shared by station input paths."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from openbench.data.field_metadata import declared_missing_values
from openbench.util.names import get_xarray_key_case_insensitive

_DEFAULT_SENTINELS = (-999.0, -9999.0)


class StationDataUnavailable(ValueError):
    """An identified station data gap, not a processing or configuration error."""


def requested_station_field(dataset: xr.Dataset, selector) -> xr.DataArray:
    """A station filter may select a named field, never infer one from column order."""
    if isinstance(selector, (list, tuple, np.ndarray)):
        selector = selector[0] if len(selector) else None
    key = get_xarray_key_case_insensitive(dataset, selector, include_coords=False) if selector else None
    if key not in dataset.data_vars:
        raise StationDataUnavailable(f"Variable '{selector}' not found in station data.")
    return dataset[key]


def record_station_skip(output: str | Path, reason: str) -> None:
    """Replace stale output with the known data-gap reason for evaluation workers."""
    from openbench.util.netcdf import write_file_atomic

    output = Path(output)
    output.unlink(missing_ok=True)
    write_file_atomic(
        output.with_suffix(".skip.txt"),
        lambda path: path.write_text(reason, encoding="utf-8"),
        suffix=".tmp.txt",
    )


def missing_sentinels(attrs: dict | None = None, encoding: dict | None = None) -> tuple[float, ...]:
    """Return the default and metadata-advertised numeric sentinels."""
    return tuple(set(_DEFAULT_SENTINELS).union(declared_missing_values(attrs, encoding)))


def valid_station_mask(values, sentinels: tuple[float, ...] = ()) -> np.ndarray:
    """Return finite values that are not station missing-value sentinels."""
    numeric = np.asarray(values, dtype=float)
    mask = np.isfinite(numeric)
    for sentinel in sentinels or _DEFAULT_SENTINELS:
        mask &= numeric != sentinel
    return mask


def mask_station_missing(data: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
    """Replace station sentinels with NaN before conversion or resampling."""
    if isinstance(data, xr.DataArray):
        if not np.issubdtype(data.dtype, np.number):
            return data
        valid = np.isfinite(data)
        for sentinel in missing_sentinels(data.attrs, data.encoding):
            valid &= data != sentinel
        return data.where(valid)

    masked = data.copy()
    for name, variable in data.data_vars.items():
        if np.issubdtype(variable.dtype, np.number):
            masked[name] = mask_station_missing(variable)
    return masked
