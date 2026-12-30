"""Utility functions shared between methods."""

import warnings
from collections.abc import Hashable
from typing import Any, overload

import numpy as np
import pandas as pd
import xarray as xr

from ..utils import longitude_intervals, to_intervalindex


def construct_intervals(coord: np.ndarray, source: np.ndarray, *, longitude: bool = False) -> pd.IntervalIndex:
    """Use the source spacing when a single target centre cannot define a width."""
    axis = coord if coord.size > 1 else source
    if axis.size == 1:
        # With two singleton axes only an exact centre match can be covered.
        return pd.IntervalIndex.from_breaks([coord[0], np.nextafter(float(coord[0]), np.inf)], closed="left")
    if coord.size > 1:
        intervals = longitude_intervals(coord) if longitude else to_intervalindex(coord.astype(float, copy=False))
        return intervals.set_closed("left")
    half_width = np.median(np.diff(axis)) / 2
    return pd.IntervalIndex.from_breaks([coord[0] - half_width, coord[0] + half_width], closed="left")


@overload
def restore_properties(
    result: xr.DataArray,
    original_data: xr.DataArray | xr.Dataset,
    target_ds: xr.Dataset,
    axis_index: dict[Hashable, np.ndarray],
    fill_value: Any,
) -> xr.DataArray: ...


@overload
def restore_properties(
    result: xr.Dataset,
    original_data: xr.DataArray | xr.Dataset,
    target_ds: xr.Dataset,
    axis_index: dict[Hashable, np.ndarray],
    fill_value: Any,
) -> xr.Dataset: ...


def restore_properties(
    result: xr.DataArray | xr.Dataset,
    original_data: xr.DataArray | xr.Dataset,
    target_ds: xr.Dataset,
    axis_index: dict[Hashable, np.ndarray],
    fill_value: Any,
) -> xr.DataArray | xr.Dataset:
    """Restore coord names, copy values and attributes of target, & add NaN padding."""
    result.attrs = original_data.attrs

    result = result.rename({f"{coord}_bins": coord for coord in axis_index})
    for coord, index in axis_index.items():
        result[coord] = target_ds[coord]
        result[coord].attrs = target_ds[coord].attrs

        # Wrapped regional longitudes can leave a gap between the minimum and maximum.
        covered = (target_ds[coord] <= original_data[coord].max()) & (target_ds[coord] >= original_data[coord].min())
        covered = covered & (np.bincount(index[index >= 0], minlength=target_ds.sizes[coord]) > 0)
        if (~covered).any():
            if fill_value is None:
                if np.issubdtype(result.dtype, np.integer):
                    msg = (
                        "No fill_value is provided; data will be cast to "
                        "floating point dtype to be able to use NaN for missing values."
                    )
                    warnings.warn(msg, stacklevel=1)
                result = result.where(covered)
            else:
                result = result.where(covered, fill_value)

    return result.transpose(*original_data.dims)
