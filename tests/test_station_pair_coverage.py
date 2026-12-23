"""Scoring reports actual aligned support without another read or CSV columns."""

import logging

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.core import evaluation
from tests.test_station_partial_success import _evaluator


@pytest.mark.parametrize("workers", [1, 2])
def test_station_finite_coverage(tmp_path, monkeypatch, caplog, workers):
    ev, directory = _evaluator(tmp_path, monkeypatch)
    ev.num_cores = workers
    monkeypatch.setattr(evaluation, "_HAS_PARALLEL_ENGINE", True)
    monkeypatch.setattr(evaluation, "parallel_map", lambda fn, items, **kwargs: list(map(fn, items)))
    path = directory / "Runoff_ref_A_2000_2000.nc"
    path.unlink()
    path.with_suffix(".skip.txt").write_text("no observations")
    for name, data in [("B", [1.0, np.inf, np.nan]), ("C", [np.nan, np.nan, np.nan])]:
        xr.Dataset({"flow": ("time", data)}, coords={"time": pd.date_range("2000", periods=3)}).to_netcdf(
            directory / f"Runoff_ref_{name}_2000_2000.nc"
        )
    opened = []
    original = evaluation.open_dataset_chunked

    def tracked(path, **kwargs):
        opened.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(evaluation, "open_dataset_chunked", tracked)
    with caplog.at_level(logging.INFO, logger="openbench.runner.station_coverage"):
        ev.make_evaluation_P()
    assert "1/3 stations with finite pairs, 1/6 aligned time slots, paired years 2000-2000" in caplog.text
    assert len(opened) == len(set(opened)) == 4
    assert set(ev.station_summary) == {"total", "succeeded", "skipped"}
    table = pd.read_csv(tmp_path / "metrics/Runoff_stn_Ref_Sim_evaluations.csv")
    assert not any(col.startswith("_") for col in table)
    assert table.ID.tolist() == ["B"]
    assert table.bias.tolist() == [0.0]


def test_coverage_uses_only_finite_years_and_handles_undated_inputs():
    clock = pd.date_range("1999", periods=4, freq="YS")
    s = xr.DataArray([np.nan, 1.0, 2.0, 3.0], coords={"time": clock})
    o = xr.DataArray([1.0, 1.0, 2.0, -np.inf], coords={"time": clock})
    assert evaluation._station_pair_coverage(s, o) == (2, 4, 2000, 2001)
    assert evaluation._station_pair_coverage(s[:0], o[:0]) == (0, 0, None, None)
    raw = xr.DataArray([1.0], dims="time")
    assert evaluation._station_pair_coverage(raw, raw) == (1, 1, None, None)
