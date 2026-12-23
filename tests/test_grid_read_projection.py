"""Plain monthly grids may skip unrelated metadata, but never dependencies."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tests.test_yearly_grid_io import _processor


def _history(path):
    coords = {"time": pd.date_range("2001-01-16", periods=1), "lat": [1.5, 0.5], "lon": [0.5, 1.5]}
    field = xr.DataArray([[[1, np.nan], [2.5, 3]]], coords=coords, dims=("time", "lat", "lon"))
    fields = {"q": field, "other": field + 5, **{f"skip_{i}": field for i in range(24)}}
    ds = xr.Dataset(fields, attrs={"id": "test"})
    ds["interval"] = (("time", "nv"), [[0.0, 31.0]])
    ds.time.attrs["bounds"] = "interval"
    ds.to_netcdf(
        path,
        encoding={
            "time": {"units": "days since 2001-01-01"},
            "q": {"dtype": "i2", "scale_factor": 0.5, "_FillValue": -999},
        },
    )


def test_plain_grid_reads_only_needed_metadata_and_preserves_cf(tmp_path, monkeypatch):
    path = tmp_path / "history.nc"
    _history(path)
    proc = _processor(tmp_path)
    (tmp_path / "Other_filter.py").write_text("raise AssertionError")
    proc.sim_time_position = "auto"
    expected = proc.select_var(2001, 2001, "Month", str(path), ["q"], "sim")
    store = xr.backends.NetCDF4DataStore
    calls = []
    original = store.open_store_variable

    def count(self, key, var):
        calls.append(key)
        return original(self, key, var)

    monkeypatch.setattr(store, "open_store_variable", count)
    monkeypatch.setenv("OPENBENCH_CUSTOM_DIR", str(tmp_path))
    actual, source = proc.select_var(
        2001, 2001, "Month", str(path), ["q"], "sim", load=False, return_source=True, monthly_limit=4096
    )
    with source:
        xr.testing.assert_identical(actual, expected)
        assert pd.Timestamp(actual._ob_interval_start.item()) == pd.Timestamp("2001-01-01")
    assert set(calls) == {"q", "time", "lat", "lon", "interval"}


@pytest.mark.parametrize("kind", ["custom", "alias", "compute", "aux", "fallback"])
def test_dependent_monthly_selection_retains_context(tmp_path, monkeypatch, kind):
    path = tmp_path / "history.nc"
    _history(path)
    proc = _processor(tmp_path)
    monkeypatch.setenv("OPENBENCH_CUSTOM_DIR", str(tmp_path))
    if kind == "compute":
        proc.sim_compute = "ds['q'] + ds['other']"
    elif kind == "custom":
        (tmp_path / "Sim_filter.py").write_text("def filter_Sim(info,ds): return ds.q + ds.other\n")
    elif kind == "alias":
        proc.Sim_model = "CoLM"
        (tmp_path / "CoLM2024_filter.py").write_text("def filter_CoLM2024(info,ds): return ds.q + ds.other\n")
    elif kind == "fallback":
        proc._fb_convert_sim = "value + other"
    else:
        with xr.load_dataset(path) as ds:
            ds.assign_coords(height=2.0).to_netcdf(tmp_path / "aux.nc")
        path = tmp_path / "aux.nc"
    expected = proc.select_var(2001, 2001, "Month", str(path), ["q"], "sim")
    actual, source = proc.select_var(
        2001, 2001, "Month", str(path), ["q"], "sim", load=False, return_source=True, monthly_limit=4096
    )
    with source:
        xr.testing.assert_identical(actual, expected)
        assert "other" in source
