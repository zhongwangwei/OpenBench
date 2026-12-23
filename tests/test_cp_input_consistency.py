"""Persistence needs the previous observation even if that simulation is missing."""

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.core import evaluation

SIM = [1, 2, np.nan, 4, 6, 8, 10]
OBS = [1.5, 2.5, 3.5, 4.5, 6.5, 8.5, 10.5]
TIME = pd.date_range("2000", periods=len(SIM))
# Five valid residuals and observed changes of 1, 1, 2, 2, 2.
EXPECTED = 1 - 5 * 0.5**2 / 14
SELECTIONS = [(["cp"], []), (["cp", "RMSE"], []), (["cp"], ["Overall_Score"])]


def _evaluator(cls, tmp_path, metrics, scores):
    ev = cls.__new__(cls)
    ev.casedir = str(tmp_path)
    ev.item, ev.ref_source, ev.sim_source = "Runoff", "Ref", "Sim"
    ev.ref_varname = ev.sim_varname = "q"
    ev.metrics, ev.scores = metrics, scores
    ev.compare_tim_res = "Day"
    ev.output_manager = None
    return ev


@pytest.mark.parametrize("metrics,scores", SELECTIONS)
@pytest.mark.parametrize("lazy,workers", [(False, 1), (False, 2), (True, 2)])
def test_grid_cp_uses_unmasked_observed_lag(tmp_path, monkeypatch, metrics, scores, lazy, workers):
    ev = _evaluator(evaluation.Evaluation_grid, tmp_path, metrics, scores)
    ev.num_cores = workers
    saved = {}
    reads = []

    def values(sim):
        reads.append(sim)
        return np.array(SIM if sim else OBS, dtype="f4")[:, None, None]

    def open_grid(path):
        sim = "_sim_" in str(path)
        if lazy:
            data = da.from_delayed(dask.delayed(values)(sim), shape=(7, 1, 1), dtype="f4").rechunk((3, 1, 1))
        else:
            data = values(sim)
        return xr.Dataset({"q": (("time", "lat", "lon"), data)}, coords={"time": TIME, "lat": [1], "lon": [2]})

    ev._save_metric_array = lambda name, field, *args: saved.update({name: field.values.item()})
    monkeypatch.setattr(evaluation, "_metric_worker_count", lambda *args: min(workers, len(metrics)))
    monkeypatch.setattr(evaluation, "open_dataset_chunked", open_grid)
    monkeypatch.setattr(evaluation, "make_plot_index_grid", lambda *_: None)
    monkeypatch.setattr(evaluation, "_HAS_CLIMATOLOGY", False)
    monkeypatch.setattr(evaluation, "_write_netcdf_atomic", lambda *args: None)
    monkeypatch.setattr(evaluation, "write_diagnostics", lambda *args, **kwargs: None)
    ev.make_Evaluation()
    assert saved["cp"] == pytest.approx(EXPECTED)
    if "RMSE" in metrics:
        assert saved["RMSE"] == pytest.approx(0.5)
        if lazy:
            # One read per input for the finite-pair check, one for both metrics.
            assert sorted(reads) == [False, False, True, True]


@pytest.mark.parametrize("metrics,scores", SELECTIONS)
def test_station_cp_uses_unmasked_observed_lag(tmp_path, metrics, scores):
    ev = _evaluator(evaluation.Evaluation_stn, tmp_path, metrics, scores)
    ev.station_plots = False
    folder = tmp_path / "data" / "stn_Ref_Sim"
    folder.mkdir(parents=True)
    for side, data in (("sim", SIM), ("ref", OBS)):
        xr.Dataset({"q": ("time", data)}, coords={"time": TIME}).to_netcdf(folder / f"Runoff_{side}_A_2000_2000.nc")
    result = ev.make_evaluation_parallel({"ID": ["A"], "use_syear": [2000], "use_eyear": [2000]}, 0)
    assert result["cp"] == pytest.approx(EXPECTED)
    assert result["RMSE"] == pytest.approx(0.5)
    if scores:
        assert result["_station_ref_mean"] == pytest.approx((sum(OBS) - OBS[2]) / 6)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_station_hourly_errors_accumulate_in_double_precision(tmp_path, dtype):
    ev = _evaluator(evaluation.Evaluation_stn, tmp_path, ["RMSE", "bias"], [])
    ev.station_plots = False
    ev.compare_tim_res = "Hour"
    folder = tmp_path / "data" / "stn_Ref_Sim"
    folder.mkdir(parents=True)
    time = pd.date_range("2011", "2012-12-31 23:00", freq="h")
    obs = np.arange(len(time), dtype=dtype) % 24
    sim = obs + 1
    sim[0] = 10000
    obs[1] = np.nan
    for side, data in (("sim", sim), ("ref", obs)):
        xr.Dataset({"q": ("time", data)}, coords={"time": time}).to_netcdf(folder / f"Runoff_{side}_A_2011_2012.nc")
    result = ev.make_evaluation_parallel({"ID": ["A"], "use_syear": [2011], "use_eyear": [2012]}, 0)
    error = sim.astype(float) - obs
    assert result["RMSE"] == pytest.approx(np.sqrt(np.nanmean(error**2)), rel=1e-11)
    assert result["bias"] == pytest.approx(np.nanmean(error), rel=1e-11)
