"""Paired station scores must agree with independent metric and score calls."""

from importlib import import_module

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.core.evaluation import Evaluation_stn
from openbench.core.metrics import metrics
from openbench.core.scores import scores


def _station():
    ev = Evaluation_stn.__new__(Evaluation_stn)
    ev.metrics = ["KGESS", "KGE", "correlation", "bias", "RMSE"]
    ev.scores = ["Overall_Score", "nPhaseScore", "nIavScore"]
    return ev


@pytest.mark.parametrize("calendar", ["standard", "360_day"])
@pytest.mark.parametrize("kind", ["gaps", "flat", "tied", "missing_month", "short"])
def test_shared_station_reductions_match_independent_calls(kind, calendar):
    if calendar == "standard":
        t = pd.date_range("2000", periods=1096)
    else:
        cftime = pytest.importorskip("cftime")
        t = [cftime.Datetime360Day(y, m, d) for y in range(2000, 2003) for m in range(1, 13) for d in range(1, 31)]
    v = np.arange(len(t))
    obs = xr.DataArray(1e4 + np.sin(v * 0.04) * 1e-3, dims="time", coords={"time": t, "lon": 0.0})
    sim = obs.roll(time=40) + 0.05
    if kind == "gaps":
        obs[::7], sim[::13] = np.inf, np.nan
    elif kind == "flat":
        obs[:] = 287.3
    elif kind == "tied":
        sim = (obs.time.dt.month % 2).astype(float) + 1
    elif kind == "missing_month":
        sim = sim.where(sim.time.dt.month != 4)
    elif kind == "short":
        sim, obs = sim[:1], obs[:1]
    ev = _station()
    row = ev._station_pair_metrics(sim, obs, "x")
    for name in ev.metrics:
        expected = getattr(metrics(), name)(sim, obs)
        np.testing.assert_equal(row[name], expected.values)
    for name in ev.scores[1:]:
        expected = getattr(scores(), name)(sim, obs)
        np.testing.assert_allclose(row[name], expected.values, rtol=1e-14, atol=1e-15)


def test_station_groups_and_correlation_are_reused_per_pair(monkeypatch):
    ev = _station()
    raw = xr.DataArray(np.arange(36.0), coords={"time": pd.date_range("2000", periods=36, freq="MS")})
    module = import_module("openbench.core.metrics")
    corr, groupby = module._paired_correlation, xr.DataArray.groupby
    calls = []

    def counted_corr(*args, **kwargs):
        calls.append("corr")
        return corr(*args, **kwargs)

    def counted_groups(*args, **kwargs):
        calls.append("group")
        return groupby(*args, **kwargs)

    monkeypatch.setattr(module, "_paired_correlation", counted_corr)
    monkeypatch.setattr(xr.DataArray, "groupby", counted_groups)
    for sign in (1, -1):
        row = ev._station_pair_metrics(raw * sign, raw, str(sign))
        assert row["correlation"] == pytest.approx(sign)
    assert calls.count("corr") == 2
    assert calls.count("group") <= 2


@pytest.mark.parametrize("constant", [False, True])
def test_station_overall_reuses_scalar_components(monkeypatch, constant):
    ev = _station()
    obs = xr.DataArray(np.arange(12.0), coords={"time": pd.date_range("2002", periods=12, freq="MS")})
    sim = obs.roll(time=2) + 2
    if constant:
        obs[:] = 3
    reference = scores()
    parts = reference._overall_nonspatial_components(sim, obs)
    score, numerator, denominator = reference._weighted_score_components(parts)

    def check_scalars(parts):
        parts = list(parts)
        assert all(np.isscalar(value) for value, _ in parts)
        return reference._weighted_score_components(parts)

    monkeypatch.setattr(ev, "_weighted_score_components", check_scalars)
    row = ev._station_pair_metrics(sim, obs, "xy")
    np.testing.assert_equal(row["_overall_nonspatial_numerator"], numerator.item())
    np.testing.assert_equal(row["_overall_nonspatial_denominator"], denominator.item())
    np.testing.assert_equal(row["Overall_Score"], score.item())
