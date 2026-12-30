"""Guard bounded resampling work for individual station time series."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data._processing_time_core import _relabel_single_value_periods, _resample
from openbench.data.processing import DatasetProcessing
from openbench.util.groupby import without_flox


def test_empty_time_axis_is_not_resampled():
    data = xr.DataArray([], dims="time", coords={"time": pd.DatetimeIndex([])})
    proc = object.__new__(DatasetProcessing)
    proc.compare_tim_res = "D"
    assert _resample(data, "D", "mean") is data
    assert proc._resample_to_compare_resolution(data, "empty year") is data


@pytest.mark.parametrize("how", ["mean", "sum"])
def test_daily_station_only_resamples_a_probe(monkeypatch, how):
    days = pd.date_range("2004-01-01", "2005-12-31", freq="D")
    times = days + pd.to_timedelta(np.arange(len(days)) % 24, unit="h")
    values = np.arange(len(times), dtype="float32")
    values[59] = np.nan
    data = xr.DataArray(values, dims="time", coords={"time": times}, attrs={"units": "K"})
    with without_flox():
        groups = data.resample(time="1D")
        expected = groups.sum(min_count=1) if how == "sum" else groups.mean()

    resample = xr.DataArray.resample

    def bounded_resample(self, *args, **kwargs):
        assert self.sizes["time"] <= 2
        return resample(self, *args, **kwargs)

    monkeypatch.setattr(xr.DataArray, "resample", bounded_resample)
    actual = _resample(data, "1D", how)
    xr.testing.assert_identical(actual, expected)
    assert actual.dtype == expected.dtype


def test_duplicate_and_missing_days_cannot_cancel_out():
    times = pd.to_datetime(["2004-02-28 03:00", "2004-02-28 09:00", "2004-03-01 03:00"])
    data = xr.DataArray([1.0, 3.0, 4.0], dims="time", coords={"time": times})
    assert _relabel_single_value_periods(data, "D", "mean") is None
    np.testing.assert_equal(_resample(data, "D", "mean").values, [2.0, np.nan, 4.0])


def test_daily_integrity_preserves_first_duplicate_and_fills_missing_days():
    times = pd.to_datetime(["2004-02-28 03:00", "2004-02-28 09:00", "2004-03-01 03:00"])
    data = xr.DataArray([1.0, 3.0, 4.0], dims="time", coords={"time": times})
    processor = object.__new__(DatasetProcessing)
    result = processor.make_time_integrity(data, 2004, 2004, "1D", "sim")
    assert result.indexes["time"].equals(pd.date_range("2004-01-01 12:00", periods=366, freq="D"))
    np.testing.assert_equal(result.values[58:61], [1.0, np.nan, 4.0])


@pytest.mark.parametrize("lazy", [True, False])
def test_totals_preserve_empty_cells_and_sum_valid_samples(lazy):
    data = xr.DataArray(
        [[np.nan, 0.0, 2.0], [np.nan, 0.0, np.nan], [np.nan, np.nan, 3.0]],
        dims=("time", "site"),
        coords={"time": pd.date_range("2001-01-01", periods=3)},
        attrs={"units": "mm"},
    )
    if lazy:
        data = data.chunk({"time": 1})
    proc = object.__new__(DatasetProcessing)
    proc.item = "Precipitation"
    proc.compare_tim_res = "1ME"
    result = proc._resample_to_compare_resolution(data, "station")
    np.testing.assert_equal(result.values, [[np.nan, 0.0, 5.0]])
    np.testing.assert_equal(_resample(data[:1], "1D", "sum").values, data[:1].values)


@pytest.mark.parametrize("source", ["ref", "sim"])
def test_strict_station_rejects_missing_day_before_monthly_aggregation(tmp_path, source):
    from tests.test_station_gap_classification import _processor

    proc = _processor(tmp_path)
    del proc._resample_to_compare_resolution, proc.check_dataset_time_integrity
    proc.time_alignment = "strict"
    proc.compare_tim_res = "1ME"
    setattr(proc, f"{source}_data_type", "stn")
    setattr(proc, f"{source}_tim_res", "Day")
    dates = pd.date_range("2000-01-01", "2000-12-31").delete(59)
    data = xr.Dataset({"flow": ("time", np.ones(len(dates)))}, coords={"time": dates})
    with pytest.raises(ValueError, match="2000-02-29"):
        proc.process_single_station_data(data, 2000, 2000, source)
