"""The single-station reduction must agree with the grouped spatial calculation."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.core.scores import scores


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("calendar", ["standard", "360_day"])
def test_station_monthly_anomalies_match_grid_without_group_map(dtype, calendar, monkeypatch):
    if calendar == "standard":
        time = pd.date_range("2000-01-01", periods=790)
    else:
        cftime = pytest.importorskip("cftime")
        time = [cftime.Datetime360Day(y, m, d) for y in (2000, 2001) for m in range(1, 13) for d in range(1, 31)]
    values = np.random.default_rng(4).normal(12000, 0.05, len(time)).astype(dtype)
    data = xr.DataArray(values, dims="time", coords={"time": time, "lat": 5.0}, name="flow")
    data = data.where(data.time.dt.month != 2)
    data = data.where(data.time.dt.month != 3, 287.3)
    data[::31] = np.nan
    expected = scores._monthly_anomaly_rms(data.expand_dims(site=[0])).isel(site=0, drop=True)
    group_type = type(data.groupby("time.month"))
    monkeypatch.setattr(group_type, "map", lambda *a, **kw: pytest.fail("unnecessary grouped xarray reduction"))
    result = scores._monthly_anomaly_rms(data)
    xr.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)
    assert result.name == expected.name and result.dtype == expected.dtype


def test_station_anomalies_keep_constant_and_empty_months_distinct():
    time = pd.date_range("2000-01-20", periods=370)
    data = xr.DataArray(np.full(len(time), 287.3), dims="time", coords={"time": time})
    assert scores._monthly_anomaly_rms(data).item() == 0
    assert np.isnan(scores._monthly_anomaly_rms(data * np.nan).item())
    lazy = scores._monthly_anomaly_rms(data.chunk(time=30))
    assert lazy.chunks is not None
    assert lazy.compute().item() == 0
