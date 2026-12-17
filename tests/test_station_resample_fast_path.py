"""Guard bounded resampling work for individual station time series."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data._processing_time_core import _relabel_single_value_periods, _resample
from openbench.data.processing import DatasetProcessing
from openbench.util.groupby import without_flox


@pytest.mark.parametrize("how", ["mean", "sum"])
def test_daily_station_only_resamples_a_probe(monkeypatch, how):
    days = pd.date_range("2004-01-01", "2005-12-31", freq="D")
    times = days + pd.to_timedelta(np.arange(len(days)) % 24, unit="h")
    values = np.arange(len(times), dtype="float32")
    values[59] = np.nan
    data = xr.DataArray(values, dims="time", coords={"time": times}, attrs={"units": "K"})
    with without_flox():
        expected = getattr(data.resample(time="1D"), how)()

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
