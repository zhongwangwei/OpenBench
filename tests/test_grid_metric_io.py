"""Lazy grid reductions finish before any output NetCDF file is opened."""

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.core import evaluation


def test_lazy_grid_metrics_share_reads_and_write_after_computing(monkeypatch, tmp_path, caplog):
    reads = []
    saved = {}

    @dask.delayed(pure=True)
    def values(offset):
        reads.append(offset)
        return np.arange(12, dtype="f4").reshape(3, 2, 2) + offset

    def open_grid(path):
        arr = da.from_delayed(values(int("_sim_" in str(path))), (3, 2, 2), "f4")
        return xr.Dataset(
            {"q": (("time", "lat", "lon"), arr)},
            coords={"time": pd.date_range("2001", periods=3), "lat": [1, 2], "lon": [3, 4]},
        )

    def save(name, field, *args):
        assert field.chunks is None
        saved[name] = field.values.copy()

    ev = evaluation.Evaluation_grid.__new__(evaluation.Evaluation_grid)
    ev.casedir = str(tmp_path)
    ev.item, ev.ref_source, ev.sim_source = "Runoff", "Ref", "Sim"
    ev.ref_varname = ev.sim_varname = "q"
    ev.num_cores = 4
    ev.metrics = ["bias", "RMSE", "unknown_metric", "correlation"]
    ev.scores = []
    ev._save_metric_array = save
    monkeypatch.setattr(evaluation, "_HAS_CLIMATOLOGY", False)
    monkeypatch.setattr(evaluation, "_HAS_PARALLEL_ENGINE", True)
    monkeypatch.setattr(evaluation, "_metric_worker_count", lambda *args: 4)
    monkeypatch.setattr(evaluation, "open_dataset_chunked", open_grid)
    monkeypatch.setattr(evaluation, "make_plot_index_grid", lambda *_: None)
    monkeypatch.setattr(evaluation, "parallel_map", lambda *a, **kw: pytest.fail("overlapping reads and writes"))
    ev.make_Evaluation()

    assert "unknown_metric" in caplog.text
    assert list(saved) == ["bias", "RMSE", "correlation"]
    for field in saved.values():
        np.testing.assert_allclose(field, 1.0)
    # One read for the finite-pair check and one shared by the three metrics.
    assert sorted(reads) == [0, 0, 1, 1]


def test_lazy_batch_preserves_shared_results_and_inundation_artifacts():
    ev = evaluation.Evaluation_grid.__new__(evaluation.Evaluation_grid)
    ev.metrics = ["bias", "Inundation_CSI", "RMSE"]
    source = xr.DataArray(np.ones((2, 1, 1)), dims=("time", "lat", "lon")).chunk(time=1)
    ev.Inundation_CSI = lambda s, o: s.mean("time")
    ev.bias = lambda s, o: pytest.fail("recomputed shared result")
    saved = []
    ev._save_metric_array = lambda name, field: saved.append((name, field.item()))
    ev._save_inundation_spatial_csi = lambda s, o: saved.append(("spatial", None))
    ev._process_chunked_metrics(source, source, {"bias": xr.DataArray(2.0)}, 2)
    assert saved == [("bias", 2.0), ("Inundation_CSI", 1.0), ("spatial", None), ("RMSE", 0.0)]


def test_failed_lazy_batch_stops_before_writing_any_result():
    ev = evaluation.Evaluation_grid.__new__(evaluation.Evaluation_grid)
    ev.metrics = ["bias", "broken"]
    source = xr.DataArray(np.ones((2, 1, 1)), dims=("time", "lat", "lon")).chunk(time=1)

    @dask.delayed
    def fail():
        raise ValueError("broken input")

    ev.broken = lambda s, o: xr.DataArray(da.from_delayed(fail(), (1, 1), "f4"), dims=("lat", "lon"))
    ev._save_metric_array = lambda *args: pytest.fail("partial write")
    with pytest.raises(ValueError, match="broken input"):
        ev._process_chunked_metrics(source, source, {}, 2)
