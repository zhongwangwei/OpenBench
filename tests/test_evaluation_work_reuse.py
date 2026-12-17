"""Behavior and I/O bounds for a single evaluation task."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.core import evaluation
from openbench.core._overall_diagnostics import NAMES
from openbench.core.evaluation import Evaluation_grid, Evaluation_stn
from openbench.core.scores import scores


def test_spatial_score_rejects_rounded_constant_fields():
    ref = xr.DataArray(np.full((12, 20, 20), 287.3, dtype="float32"), dims=("time", "lat", "lon"))
    assert np.isnan(scores().nSpatialScore(ref + 1, ref)).all()


def test_unknown_metric_skipped_by_thread_worker(caplog):
    ev = Evaluation_grid.__new__(Evaluation_grid)
    assert ev._calculate_metric(None, None, "unknown_metric") is None
    assert "unknown_metric" in caplog.text


@pytest.mark.parametrize("lazy", [False, True])
def test_joint_rank_metrics_sort_once_per_input(monkeypatch, lazy):
    from openbench.core import _metric_blocks as blocks

    ev = Evaluation_grid.__new__(Evaluation_grid)
    ev.metrics = ["KGEnp", "rSpearman"]
    rng = np.random.default_rng(80)
    sim, obs = [xr.DataArray(a, dims=("time", "lat", "lon")) for a in rng.random((2, 16, 2, 3))]
    expected = {name: getattr(ev, name)(sim, obs) for name in ev.metrics}
    calls = []
    original = blocks.spearman

    def tracked(s, o):
        calls.append(s.shape)
        return original(s, o)

    monkeypatch.setattr(blocks, "spearman", tracked)
    if lazy:
        sim, obs = sim.chunk({"time": 4}), obs.chunk({"time": 8})
    shared = ev._prepare_shared_metrics(sim, obs)
    assert calls == [(6, 16)]
    for name in ev.metrics:
        np.testing.assert_allclose(shared[name], expected[name])


@pytest.mark.parametrize("length", [1, 8])
def test_joint_rank_metrics_retain_missing_pairs_and_scalar_stations(length):
    ev = Evaluation_stn.__new__(Evaluation_stn)
    ev.metrics = ["rSpearman", "KGEnp"]
    s = xr.DataArray([1, 2, np.nan, 2, 1, 3, 5, 4][:length], dims="time")
    o = xr.DataArray([1, 3, 4, 3, 4, np.inf, 4, 2][:length], dims="time")
    shared = ev._shared_metrics(s, o)
    for name in ev.metrics:
        xr.testing.assert_allclose(shared[name], getattr(ev, name)(s, o))


def test_joint_peak_statistics_once(monkeypatch):
    from importlib import import_module

    import openbench.core._hydrology_extreme_metrics as peaks

    calls = []

    def pair(s, o):
        calls.append(1)
        return s.mean("time"), o.mean("time")

    monkeypatch.setattr(peaks, "peak_timing_stats", pair)
    monkeypatch.setattr(import_module("openbench.core.metrics"), "peak_timing_stats", pair)
    ev = Evaluation_grid.__new__(Evaluation_grid)
    ev.metrics = ["PeakTimingMatchRate", "PeakTimingError"]
    saved = {}
    ev._save_metric_array = lambda name, da, *args: saved.update({name: da.item()})
    a = xr.DataArray(np.ones((2, 1, 1)), dims=("time", "lat", "lon"))
    ev._process_metrics_in_order(a, a * 2)
    assert saved == {"PeakTimingError": 1, "PeakTimingMatchRate": 2}
    assert calls == [1]


def test_grid_reuses_overall_components_and_validation(tmp_path, monkeypatch):
    from collections import Counter

    ev = Evaluation_grid.__new__(Evaluation_grid)
    ev.casedir = str(tmp_path)
    ev.item, ev.ref_source, ev.sim_source = "Runoff", "Ref", "Sim"
    ev.ref_varname = ev.sim_varname = "v"
    ev.num_cores = 1
    ev.output_manager = None
    ev.metrics = ["bias", "RMSE"]
    ev.scores = [NAMES[0], "Overall_Score", *NAMES[1:]]
    calls = Counter()

    def scored(name):
        def score(s, o):
            calls[name] += 1
            return ev._validate_inputs(s, o)[0].mean("time")

        return score

    for name in NAMES:
        setattr(ev, name, scored(name))
    monkeypatch.setattr(evaluation, "_HAS_CLIMATOLOGY", False)
    monkeypatch.setattr(evaluation, "make_plot_index_grid", lambda *_: None)
    monkeypatch.setattr(evaluation, "_write_netcdf_atomic", lambda *a, **k: None)
    monkeypatch.setattr(evaluation, "write_diagnostics", lambda *a, **k: None)
    source = xr.Dataset(
        {"v": (("time", "lat", "lon"), np.ones((12, 2, 2)))},
        coords={"time": pd.date_range("2000", periods=12, freq="MS"), "lat": [1, 2], "lon": [3, 4]},
    )
    monkeypatch.setattr(evaluation, "open_dataset_chunked", lambda _: source.copy())
    from importlib import import_module

    module = import_module("openbench.core.metrics")
    original = module.validated_pair

    def count_pair(s, o):
        calls["pairs"] += 1
        return original(s, o)

    monkeypatch.setattr(module, "validated_pair", count_pair)
    ev.make_Evaluation()
    assert [calls[name] for name in NAMES] == [1] * 5
    assert calls["pairs"] == 1
    assert ev._validate_inputs(source.v, source.v)[0].equals(source.v)
    assert calls["pairs"] == 2


def test_station_worker_does_not_repeat_plot_metrics(tmp_path, monkeypatch):
    ev = Evaluation_stn.__new__(Evaluation_stn)
    ev.casedir = str(tmp_path)
    ev.item, ev.ref_source, ev.sim_source = "Runoff", "Ref", "Sim"
    ev.ref_varname = ev.sim_varname = "v"
    ev.metrics = ["KGESS", "RMSE", "correlation"]
    ev.scores = []
    ev.station_plots = True
    ev.compare_tim_res = "Month"
    data = tmp_path / "data" / "stn_Ref_Sim"
    data.mkdir(parents=True)
    for side in ("sim", "ref"):
        xr.Dataset(
            {"v": ("time", [1.0, 2.0, 3.0])}, coords={"time": pd.date_range("2000", periods=3, freq="MS")}
        ).to_netcdf(data / f"Runoff_{side}_A_2000_2000.nc")
    calls = []

    def count(name):
        def metric(s, o):
            calls.append(name)
            return 1.0

        return metric

    for name in ev.metrics:
        setattr(ev, name, count(name))
    monkeypatch.setattr(evaluation, "plot_stn", lambda *args: None)
    ev.make_evaluation_parallel(
        {"ID": ["A"], "use_syear": [2000], "use_eyear": [2000], "ref_lon": [50], "ref_lat": [40]}, 0
    )
    assert calls == ev.metrics


def test_cli_help_avoids_science_stack(tmp_path):
    source = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join([source, os.getenv("PYTHONPATH", "")]), OPENBENCH_HOME=str(tmp_path)
    )
    command = """
from openbench.cli.main import cli
import sys
cli.main(args=["--help"], standalone_mode=False)
assert "openbench.core.metrics" not in sys.modules
"""
    run = subprocess.run(
        [sys.executable, "-c", command], cwd=tmp_path, env=env, check=True, capture_output=True, text=True
    )
    assert "init" in run.stdout and "Interactively generate" in run.stdout


def test_tuple_mfdataset_preserves_alignment(tmp_path):
    from openbench.util.dataset_loader import open_mfdataset

    paths = []
    for year in (2000, 2001):
        path = tmp_path / f"q{year}.nc"
        xr.Dataset(
            {"q": (("time", "lat"), [[1.0, 2.0]])}, coords={"time": [year], "lat": [year - 2000, year - 1999]}
        ).to_netcdf(path)
        paths.append(path)
    with open_mfdataset(tuple(paths), combine="nested", concat_dim="time") as ds:
        assert ds.q.shape == (2, 3)
        assert np.isnan(ds.q[0, -1])
    with pytest.raises(ValueError):
        open_mfdataset(paths, combine="nested", concat_dim="time", join="exact")


@pytest.mark.parametrize("weight", ["none", "area", "mass"])
def test_parallel_coordinates_only_needs_reference_for_mass(tmp_path, monkeypatch, weight):
    import openbench.core.comparison as comparison

    folder = tmp_path / "scores"
    folder.mkdir()
    field = xr.DataArray([[0.2, 0.2], [0.8, 0.8]], dims=("lat", "lon"), coords={"lat": [0.0, 60.0], "lon": [0.0, 10.0]})
    field.to_dataset(name="nBiasScore").to_netcdf(folder / "Runoff_ref_R_sim_S_nBiasScore.nc")
    processor = comparison.ComparisonProcessing(
        {
            "general": {
                "basename": "case",
                "basedir": str(tmp_path),
                "compare_grid_res": 0.5,
                "compare_tim_res": "Month",
                "weight": weight,
                "num_cores": 1,
            }
        },
        ["nBiasScore"],
        [],
    )
    processor.casedir = str(tmp_path)
    processor.weight = weight
    if weight == "mass":
        path = tmp_path / "ref.nc"
        field.expand_dims(time=[1, 2, 3]).to_dataset(name="runoff").to_netcdf(path)
        monkeypatch.setattr(processor, "_ref_data_path", lambda *a: str(path))
    monkeypatch.setattr(comparison, "make_scenarios_comparison_parallel_coordinates", lambda *args: None)
    processor.scenarios_Parallel_Coordinates_comparison(
        str(tmp_path),
        {"general": {"Runoff_sim_source": "S"}, "Runoff": {"S_data_type": "grid", "S_varname": "runoff"}},
        {"general": {"Runoff_ref_source": "R"}, "Runoff": {"R_data_type": "grid", "R_varname": "runoff"}},
        ["Runoff"],
        ["nBiasScore"],
        [],
        {},
    )
    table = pd.read_csv(tmp_path / "comparisons/Parallel_Coordinates/Parallel_Coordinates_evaluations.csv", sep="\t")
    assert table.loc[0, "nBiasScore"] == pytest.approx({"none": 0.5, "area": 0.4, "mass": 0.6}[weight])


def test_station_row_argument_is_constant_size(monkeypatch, tmp_path):
    ev = Evaluation_stn.__new__(Evaluation_stn)
    ev.item, ev.ref_source, ev.sim_source = "Runoff", "Ref", "Sim"
    ev.num_cores = 2
    ev.casedir = str(tmp_path)
    ev.metrics = ["bias"]
    ev.output_manager = None
    ev.scores = []
    ids = ["0002", "0003", "0070"]
    pd.DataFrame({"ID": ids, "use_syear": [2000] * 3, "use_eyear": [2010] * 3}).to_csv(
        tmp_path / "stn_Ref_Sim_list.txt", index=False
    )
    seen = []

    def evaluate(table, i):
        assert len(table["ID"]) == 1
        seen.append(table["ID"][i])
        return {"bias": 2.0}

    ev.make_evaluation_parallel = evaluate
    monkeypatch.setattr(evaluation, "make_plot_index_stn", lambda *a: None)
    monkeypatch.setattr(evaluation, "parallel_map", lambda func, items, **kwargs: [func(item) for item in items])
    monkeypatch.setattr(evaluation, "_HAS_PARALLEL_ENGINE", True)
    ev.make_evaluation_P()
    assert seen == ids


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_constant_spatial_field_with_different_valid_counts(dtype):
    ref = np.full((12, 4, 4), 287.3, dtype=dtype)
    for column in range(4):
        ref[: column * 3, :, column] = np.nan
    data = xr.DataArray(ref, dims=("time", "lat", "lon"))
    assert np.isnan(scores().nSpatialScore(data + 1, data)).all()


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("problem", ["time", "latitude", "rounded_latitude", "both"])
def test_grid_rejects_invalid_hydrology_coordinates_before_writing(tmp_path, monkeypatch, combined, problem):
    ev = Evaluation_grid.__new__(Evaluation_grid)
    ev.casedir = str(tmp_path)
    ev.ref_source, ev.sim_source = "Ref", "Sim"
    ev.ref_varname = ev.sim_varname = "v"
    ev.num_cores, ev.output_manager, ev.scores = 1, None, []
    source = xr.Dataset(
        {"v": (("time", "lat", "lon"), np.zeros((40, 2, 1)))},
        coords={"time": pd.date_range("2000", periods=40), "lat": [10, 20], "lon": [150]},
    )
    source.v[15] = 0.5
    if problem == "time":
        ev.item = "Streamflow"
        ev.metrics = ["PeakTimingMatchRate", "PeakTimingError"] if combined else ["PeakTimingMatchRate"]
        sim = source.drop_vars("time")
        error = "time coordinate on both inputs"
    else:
        ev.item = "Inundation_Fraction"
        ev.metrics = ["Inundation_CSI", "RMSE"] if combined else ["Inundation_CSI"]
        sim = source.assign_coords(lat=[20, 30])
        if problem == "rounded_latitude":
            sim = source.assign_coords(lat=[10.0000001, 20.0])
        if problem == "both":
            sim = sim.isel(time=slice(1, None))
        error = "matching lat/lon grids"
    monkeypatch.setattr(evaluation, "_HAS_CLIMATOLOGY", False)
    monkeypatch.setattr(evaluation, "make_plot_index_grid", lambda *_: None)
    monkeypatch.setattr(evaluation, "open_dataset_chunked", lambda path: sim if "_sim_" in path else source)
    writes = []
    monkeypatch.setattr(ev, "_save_metric_array", lambda name, *a: writes.append(name))
    with pytest.raises(ValueError, match=error):
        ev.make_Evaluation()
    assert not writes
