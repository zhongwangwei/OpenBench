"""Grid flood-event statistics must match independent station calculations."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.core._hydrology_extreme_metrics import _peak_stats_1d, peak_timing_stats


def _compare(sim, obs, hours, *, quantile=0.95, separation=15.0, window=7.0, lazy=False):
    times = pd.Timestamp("2001-01-01") + pd.to_timedelta(hours, unit="h")
    days = np.asarray((times - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1))
    step = np.median(np.diff(days))
    expected = np.array(
        [_peak_stats_1d(a, b, days, step, quantile, separation, window) for a, b in zip(sim, obs, strict=True)]
    )
    s, o = (xr.DataArray(v.T, dims=("time", "site"), coords={"time": times}) for v in (sim, obs))
    if lazy:
        s, o = s.chunk({"site": 3, "time": 15}), o.chunk({"site": 4, "time": 21})
    actual = peak_timing_stats(s, o, quantile, separation, window)
    for i, result in enumerate(actual):
        assert result.dims == ("site",)
        if lazy:
            assert result.chunks
        np.testing.assert_allclose(result.values, expected[:, i], rtol=1e-14, equal_nan=True)


@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("step,separation,window", [(24, 15, 7), (6, 6.25, 2.5), (12, 7, 10)])
@pytest.mark.parametrize("missing", [False, True])
def test_random_peak_grids_match_single_site_reference(step, separation, window, lazy, missing):
    rng = np.random.default_rng(42)
    s, o = rng.random((2, 15, 365), dtype=np.float32)
    hours = np.arange(365) * step
    if missing:
        hours[90:] += 6 * step
        hours[145:] += step // 2
        s[1::2, ::11] = np.inf
        o[::3, 10::17] = np.nan
        o[0, :] = np.nan
        s[1, 29:] = np.nan
    _compare(s, o, hours, separation=separation, window=window, lazy=lazy)


def test_peak_grid_ties_plateaus_and_run_endpoints():
    hours = np.arange(100) * 24
    hours[71:] += 72
    s, o = np.zeros((2, 6, 100))
    o[0, [12, 24, 27, 42]] = 3
    s[0, [10, 13, 26, 50]] = 1
    o[1, 20:24] = 2
    s[1, 28:30] = 2
    o[2, 69:73] = 4
    s[2, 70] = 1
    o[3, 12:16] = 2
    s[3, 16] = np.nan
    o[4, -1] = o[5, 0] = 3
    s[4, 80] = s[5, 13] = 2
    _compare(s, o, hours)
    _compare(s, o, hours, separation=7.0, window=12.0)


def test_peak_grid_broadcasts_a_station_series():
    dates = pd.date_range("2001-01-01", periods=60)
    o = xr.DataArray(np.zeros(60), dims="time", coords={"time": dates})
    o[[10, 25, 40]] = [1, 2, 3]
    s = o.shift(time=1, fill_value=0).expand_dims(lat=[10, 20], lon=[12, 13])
    error, rate = peak_timing_stats(s, o)
    assert error.dims == rate.dims == ("lat", "lon")
    np.testing.assert_allclose(error, 1)
    np.testing.assert_allclose(rate, 1)


def test_peak_blocks_preserve_site_order_across_tiles(monkeypatch):
    from openbench.core import _hydrology_extreme_metrics as hydro

    def unexpected_scalar(*args, **kwargs):
        pytest.fail("Independent grid windows must not invoke the scalar kernel")

    monkeypatch.setattr(hydro, "_peak_stats_1d", unexpected_scalar)
    times = pd.date_range("2001-01-01", periods=365)
    shape = (len(times), 25, 30)
    obs = xr.DataArray(np.zeros(shape, dtype="f4"), dims=("time", "lat", "lon"), coords={"time": times})
    sim = obs.copy()
    obs[100] = 1.0
    shifts = np.arange(25 * 30).reshape(25, 30) % 8
    lat, lon = np.indices(shifts.shape)
    sim.values[100 + shifts, lat, lon] = 1.0
    error, rate = peak_timing_stats(sim, obs)
    np.testing.assert_array_equal(error, shifts)
    np.testing.assert_array_equal(rate, np.ones_like(shifts))
