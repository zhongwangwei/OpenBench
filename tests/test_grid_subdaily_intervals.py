"""Keep multi-hour simulation and reference grids in the same temporal bins."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data.processing import DatasetProcessing
from openbench.util._nc_paths import open_nc_dataset
from openbench.util.netcdf import write_netcdf_atomic


@pytest.mark.parametrize("hours", [1, 3, 6])
def test_centered_and_start_grid_labels_align(tmp_path, hours):
    processor = object.__new__(DatasetProcessing)
    processor.time_alignment = "strict"
    processor.compare_tim_res = processor._normalize_frequency(f"{hours}Hour")
    processor.item = "Surface_Air_Temperature"
    starts = pd.date_range("2001-01-01", periods=8760 // hours, freq=processor.compare_tim_res)
    centers = starts + pd.Timedelta(hours=hours / 2)
    values = np.arange(starts.size * 4, dtype="float32").reshape(-1, 2, 2)
    for label, times in (("ref", starts), ("sim", centers)):
        ds = xr.Dataset(
            {"t2m": (("time", "lat", "lon"), values)}, coords={"time": times, "lat": [10, 11], "lon": [110, 111]}
        )
        path = tmp_path / f"{label}.nc"
        write_netcdf_atomic(ds, path)
        with open_nc_dataset(xr.open_dataset, path) as opened:
            checked = processor.check_dataset_time_integrity(opened, 2001, 2001, processor.compare_tim_res, "stat")
            assert checked.indexes["time"].equals(centers)
            result = processor._resample_to_compare_resolution(checked, label)
            assert result.indexes["time"].equals(starts)
            np.testing.assert_array_equal(result.values, values)


@pytest.mark.parametrize("hours", [3, 6])
def test_missing_multi_hour_interval_only_fills_that_slot(hours):
    processor = object.__new__(DatasetProcessing)
    index = pd.date_range("2001-01-01", periods=3, freq=f"{hours}h") + pd.Timedelta(hours=hours / 2)
    data = xr.DataArray([1.0, 3.0], dims="time", coords={"time": index[[0, 2]]})
    out = processor.make_time_integrity(data, 2001, 2001, f"{hours}h", "sim")
    assert out.sizes["time"] == 8760 // hours
    np.testing.assert_equal(out.values[:3], [1.0, np.nan, 3.0])
    processor.time_alignment = "strict"
    with pytest.raises(ValueError, match="complete"):
        processor._validate_strict_time_coverage(data, 2001, 2001, f"{hours}h")


@pytest.mark.parametrize("source,target", [(24, 6), (6, 3), (3, 1)])
def test_subdaily_resampling_rejects_finer_target(source, target):
    processor = object.__new__(DatasetProcessing)
    time = pd.date_range("2001-01-01", periods=4, freq=f"{source}h")
    data = xr.DataArray(np.ones(4), dims="time", coords={"time": time})
    with pytest.raises(ValueError, match="upsample"):
        processor._guard_against_temporal_upsampling(data, f"{target}h", "sim")


def test_three_hour_to_six_hour_aggregation_preserves_intervals():
    processor = object.__new__(DatasetProcessing)
    processor.compare_tim_res = "6h"
    processor.item = "Surface_Air_Temperature"
    times = pd.date_range("2001-01-01 01:30", periods=4, freq="3h")
    data = xr.DataArray([1.0, 3.0, 6.0, 8.0], dims="time", coords={"time": times})
    out = processor._resample_to_compare_resolution(data, "sim")
    np.testing.assert_equal(out.values, [2.0, 7.0])
    processor.time_alignment = "strict"
    with pytest.raises(ValueError, match="unique hourly intervals"):
        processor._validate_strict_time_coverage(data, 2001, 2001, "6h")
