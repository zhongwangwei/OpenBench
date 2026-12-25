"""Regression tests for Batch 5 statistics and colorbar bugs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.config.adapter import build_runner_bindings
from openbench.config.schema import (
    EvaluationConfig,
    OpenBenchConfig,
    ProjectConfig,
    ReferenceConfig,
    SimulationEntry,
    StatisticsConfig,
)
from openbench.core.statistics.stat_anova import stat_anova
from openbench.core.statistics.stat_partial_least_squares_regression import stat_partial_least_squares_regression
from openbench.visualization import (
    Fig_ANOVA,
    Fig_Hellinger_Distance,
    Fig_Partial_Least_Squares_Regression,
    Fig_Three_Cornered_Hat,
)


def test_adapter_emits_two_source_keys_for_false_discovery_rate(tmp_path):
    cfg = OpenBenchConfig(
        project=ProjectConfig(
            name="fdr_test",
            output_dir=str(tmp_path / "out"),
            years=[2004, 2005],
            tim_res="Month",
            grid_res=2.0,
        ),
        evaluation=EvaluationConfig(variables=["Evapotranspiration"]),
        reference=ReferenceConfig(sources={"Evapotranspiration": "SynRef"}),
        simulation={
            "EC_Earth3": SimulationEntry(model="EC-Earth3", root_dir=str(tmp_path / "sim")),
        },
        statistics=StatisticsConfig(enabled=True, items=["False_Discovery_Rate"]),
    )
    ctx = build_runner_bindings(cfg).build_statistics_context(["False_Discovery_Rate"])
    fdr = ctx.stats_nml["False_Discovery_Rate"]
    assert "Evapotranspiration_EC_Earth31_dir" in fdr
    assert "Evapotranspiration_EC_Earth32_dir" in fdr
    assert "Evapotranspiration_EC_Earth3_dir" not in fdr


@pytest.mark.parametrize(
    "module",
    [
        Fig_Three_Cornered_Hat,
        Fig_Partial_Least_Squares_Regression,
        Fig_Hellinger_Distance,
        Fig_ANOVA,
    ],
)
@pytest.mark.parametrize("vmin,vmax", [(0.0, 200000.0), (0.0, 0.0), (0.001, 0.005)])
def test_statistics_get_index_handles_extreme_and_degenerate_ranges(module, vmin, vmax):
    mticks, norm, bnd = module.get_index(vmin, vmax, "coolwarm")
    assert len(bnd) >= 2
    assert len(bnd) <= 256
    assert len(mticks) >= 2
    assert norm is not None


class _FakeStats:
    def __init__(self, stats_nml):
        self.stats_nml = stats_nml


def test_stat_anova_oneway_tolerates_partial_nan():
    times = pd.date_range("2004-01-01", periods=24, freq="MS")
    t = np.arange(24, dtype=float)
    x = np.sin(0.5 * t) + 0.1 * t
    y = 2.0 * x + 0.05 * np.cos(t)
    # Introduce NaN at one timestamp in X and one in Y (previously caused all-NaN).
    x[3] = np.nan
    y[10] = np.nan
    da_y = xr.DataArray(
        y[:, None, None], dims=("time", "lat", "lon"), coords={"time": times, "lat": [0.0], "lon": [0.0]}
    )
    da_x = xr.DataArray(
        x[:, None, None], dims=("time", "lat", "lon"), coords={"time": times, "lat": [0.0], "lon": [0.0]}
    )
    out = stat_anova(_FakeStats({"ANOVA": {"n_jobs": 1, "analysis_type": "oneway"}}), da_y, da_x)
    assert np.isfinite(out["F_statistic"].values[0, 0])
    assert np.isfinite(out["p_value"].values[0, 0])


def test_stat_plsr_tolerates_partial_nan():
    pytest.importorskip("sklearn")
    times = pd.date_range("2004-01-01", periods=24, freq="MS")
    t = np.arange(24, dtype=float)
    x = np.sin(0.5 * t) + 0.1 * t
    y = 3.0 * x + 1.0
    x[2] = np.nan
    y[12] = np.nan
    da_y = xr.DataArray(
        y[:, None, None], dims=("time", "lat", "lon"), coords={"time": times, "lat": [0.0], "lon": [0.0]}
    )
    da_x = xr.DataArray(
        x[:, None, None], dims=("time", "lat", "lon"), coords={"time": times, "lat": [0.0], "lon": [0.0]}
    )
    out = stat_partial_least_squares_regression(
        _FakeStats({"Partial_Least_Squares_Regression": {"max_components": 5, "n_splits": 3, "n_jobs": 1}}),
        da_y,
        da_x,
    )
    assert np.isfinite(out["coefficients"].values[0, 0, 0])
    assert np.isfinite(out["r_squared"].values[0, 0])
