"""Guard against float32 reduction errors larger than the signal being scored."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.core.metrics import metrics
from openbench.core.scores import scores
from openbench.util.groupby import without_flox


def _series(values, layout):
    times = pd.date_range("2001-01-01", periods=len(values))
    data = xr.DataArray(values, coords={"time": times}, dims="time")
    if layout == "station":
        return data
    data = data.expand_dims(lat=[1, 2], lon=[3, 4]).transpose("time", "lat", "lon").copy(deep=True)
    if layout == "dask":
        return data.chunk({"time": 365})
    return data


@pytest.mark.parametrize("layout", ["grid", "station", "dask"])
def test_reversed_small_signal_keeps_negative_correlation(layout):
    values = np.tile(np.array([1500.10, 1500.11], dtype=np.float32), 1825)
    obs, sim = _series(values, layout), _series(values[::-1], layout)
    metric = metrics()
    expected = {
        metric.correlation: -1,
        metric.KGE: -1,
        metric.mKGE: -1,
        metric.NSE: -3,
        metric.ubNSE: -3,
        metric.RSR: 2,
        scores().nRMSEScore: np.exp(-2),
    }
    for fn, target in expected.items():
        result = fn(sim, obs)
        if layout == "dask":
            assert result.chunks is not None
        np.testing.assert_allclose(result.values, target, rtol=1e-8, err_msg=fn.__name__)


@pytest.mark.parametrize("layout", ["grid", "station", "dask"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_constant_daily_data_cannot_imply_a_seasonal_cycle(layout, dtype):
    values = np.full(730, 287.3, dtype=dtype)
    if layout != "grid":
        values[60] = np.nan
    obs = _series(values, layout)
    sim = obs + 1
    scorer = scores()
    for fn in (scorer.nPhaseScore, scorer.nSeasonalityScore, scorer.Overall_Score):
        assert np.isnan(fn(sim, obs).values).all(), fn.__name__


def test_annual_cycle_with_constant_simulation_has_zero_simulated_amplitude():
    obs = _series(np.tile(np.arange(365, dtype="float32"), 2), "grid")
    sim = xr.full_like(obs, 287.3)
    assert np.isnan(scores().nPhaseScore(sim, obs)).all()
    np.testing.assert_allclose(scores().nSeasonalityScore(sim, obs), np.exp(-1))


@pytest.mark.parametrize("layout", ["grid", "dask"])
def test_paired_partial_months_match_double_precision(layout):
    # Vary the number of finite samples in each calendar month.
    obs = np.tile(np.array([1500.10, 1500.11, 1500.13], dtype="float32"), 244)
    sim = np.roll(obs, 1)
    obs[::7], sim[::11] = np.nan, np.nan
    obs, sim = _series(obs, layout), _series(sim, layout)
    s64, o64 = sim.astype(float), obs.astype(float)
    for fn in [metrics().correlation, metrics().KGE, metrics().NSE, scores().nRMSEScore]:
        np.testing.assert_allclose(fn(sim, obs), fn(s64, o64), rtol=1e-6)
    valid = s64.notnull() & o64.notnull()

    def rms(x):
        paired = x.where(valid)
        grouped = paired.groupby("time.month")
        return np.sqrt(((grouped - grouped.mean("time")) ** 2).mean("time"))

    with without_flox():
        a, b = rms(s64.compute()), rms(o64.compute())
    np.testing.assert_allclose(scores().nIavScore(sim, obs), np.exp(-abs(a - b) / b), rtol=1e-6)


def test_uniform_weights_preserve_nse_of_small_signal():
    values = np.tile(np.array([1500.10, 1500.11], dtype=np.float32), 1825)
    obs, sim = _series(values, "grid"), _series(values[::-1], "grid")
    metric = metrics()
    np.testing.assert_allclose(metric.wNSE(sim, obs, xr.ones_like(obs)), -3)
    labels = xr.zeros_like(obs.time, dtype=int).rename("season")
    np.testing.assert_allclose(metric.wsNSE(sim, obs, {0: 1}, seasons=labels), -3)


@pytest.mark.filterwarnings("error:Degrees of freedom:RuntimeWarning")
def test_scores_and_metrics_keep_all_missing_cells_undefined_without_variance_warnings():
    obs = _series(np.arange(730, dtype="float32"), "grid")
    obs[:, 0, 0] = np.nan
    sim = obs + 1
    for measure in (scores().Overall_Score, metrics().NSE, metrics().KGE, metrics().ubNSE, metrics().RSR):
        field = measure(sim, obs)
        assert np.isnan(field[0, 0]) and np.isfinite(field[0, 1])


@pytest.mark.parametrize("layout", ["station", "grid", "dask"])
def test_centered_errors_preserve_small_observations_with_large_model_bias(layout):
    sim = _series(np.full(730, 500, dtype="f4"), layout)
    obs = _series(np.tile(np.array([0, 1e-5], dtype="f4"), 365), layout)
    for measure, expected in (
        (metrics().ubRMSE, 5e-6),
        (metrics().ubNSE, 0),
        (scores().nRMSEScore, np.exp(-1)),
    ):
        actual = measure(sim, obs)
        if layout == "dask":
            assert actual.chunks is not None
        np.testing.assert_allclose(actual.values, expected, atol=1e-8 if expected == 0 else 1e-12, rtol=1e-7)


def test_kgenp_float32_reordered_cancelling_flows():
    values = np.tile(np.array([-100, 100, 0.001, 0.001], dtype="f4"), 5)
    sim, obs = _series(values, "grid"), _series(values[::-1], "grid")
    metric = metrics()
    baseline = metric.KGEnp(sim.astype(float), obs.astype(float))
    np.testing.assert_allclose(metric.KGEnp(sim, obs), baseline, atol=1e-10)
    np.testing.assert_allclose(metric._rank_metrics(sim, obs)[1], baseline, atol=1e-10)
