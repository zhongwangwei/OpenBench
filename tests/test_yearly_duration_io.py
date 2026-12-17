"""Numeric durations must not change representation at yearly NetCDF boundaries."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tests.test_yearly_grid_io import _processor


def _year(year, units):
    values = np.full((12, 2, 2), (year - 2000) / 3, dtype="f4")
    values[0, 0, 1] = np.nan
    return xr.Dataset(
        {"q": (("time", "lat", "lon"), values, {"units": units})},
        coords={"time": pd.date_range(str(year), periods=12, freq="MS"), "lat": [0.5, 1.5], "lon": [0.5, 1.5]},
    )


@pytest.mark.parametrize("units", ["days", "hours"])
def test_scratch_duration_matches_in_memory_year(tmp_path, units):
    proc = _processor(tmp_path)
    field = _year(2001, units)
    saved = []
    proc.save_remapped_data = lambda ds, *_: saved.append(ds.load())
    field.to_netcdf(tmp_path / "sim_data_2001.nc")
    proc._make_grid_parallel("sim", "", "data_", str(tmp_path), 2001, 1)
    finish = proc._prepare_matching_year(field, "sim", 2001, 1)
    assert finish is not None
    finish()
    assert saved[0].q.dtype == np.float32
    assert saved[0].q.attrs["units"] == units
    assert saved[0].indexes["time"].equals(pd.date_range("2001", periods=12, freq=proc.compare_tim_res))
    xr.testing.assert_identical(*saved)


@pytest.mark.parametrize("first_in_memory", [True, False])
def test_combining_memory_and_disk_years_preserves_fractional_days(tmp_path, first_in_memory):
    proc = _processor(tmp_path)
    (tmp_path / "scratch").mkdir()
    (tmp_path / "data").mkdir()
    params = {"datasource": "sim", "varname": ["q"]}
    fast, slow = (2001, 2002) if first_in_memory else (2002, 2001)
    finish = proc._prepare_matching_year(_year(fast, "days"), "sim", fast, 1)
    assert finish is not None
    finish()
    _year(slow, "days").to_netcdf(tmp_path / f"sim_data_{slow}.nc")
    proc._make_grid_parallel("sim", "", "data_", str(tmp_path), slow, 1)
    paths = [proc._remap_scratch_file("sim", year) for year in (2001, 2002)]
    proc.combine_and_save_data(paths, params)
    with xr.open_dataset(proc.get_output_filename(params), decode_timedelta=False) as result:
        assert result.q.dtype == np.float32
        assert result.q.attrs["units"] == "days"
        assert result.indexes["time"].equals(pd.date_range("2001", periods=24, freq=proc.compare_tim_res))
        expected = np.concatenate([_year(year, "days").q.values for year in (2001, 2002)])
        np.testing.assert_equal(result.q.values, expected)


@pytest.mark.parametrize("units", ["days", "hours"])
@pytest.mark.parametrize("station", [False, True])
def test_evaluation_rereads_numeric_durations(tmp_path, monkeypatch, units, station):
    from openbench.core import evaluation
    from openbench.core._comparison_helpers import _load_station_pair

    cls = evaluation.Evaluation_stn if station else evaluation.Evaluation_grid
    ev = cls.__new__(cls)
    ev.casedir, ev.item = str(tmp_path), "Duration"
    ev.ref_source, ev.sim_source = "Ref", "Sim"
    ev.ref_varname = ev.sim_varname = "q"
    ev.metrics, ev.scores = ["bias", "RMSE"], []
    ev.num_cores, ev.compare_tim_res = 1, "Day"
    ev.station_plots, ev.output_manager = False, None
    folder = tmp_path / "data"
    if station:
        folder /= "stn_Ref_Sim"
    folder.mkdir(parents=True)
    for side, source, offset in (("ref", "Ref", 0.0), ("sim", "Sim", 0.5)):
        field = _year(2001, units)
        field.q.values[:] = np.arange(1, 13)[:, None, None] + offset
        field.q.values[0] = np.nan
        if station:
            field = field.isel(lat=0, lon=0, drop=True)
        suffix = "A_2001_2001" if station else f"{source}_q"
        field.to_netcdf(folder / f"Duration_{side}_{suffix}.nc")

    if station:
        row = {"ID": "A", "use_syear": 2001, "use_eyear": 2001}
        result = ev.make_evaluation_parallel(pd.DataFrame([row]), 0)
        sim, ref = _load_station_pair(ev, tmp_path, ev.item, "Ref", "Sim", row, "q", "q")
        assert sim.dtype.kind == ref.dtype.kind == "f"
        assert float((sim - ref).mean()) == 0.5
    else:
        result = {}
        ev._save_metric_array = lambda name, field, *args: result.update({name: field.values})
        monkeypatch.setattr(evaluation, "make_plot_index_grid", lambda *_: None)
        ev.make_Evaluation()
    for metric in ev.metrics:
        np.testing.assert_allclose(result[metric], 0.5)


def test_numeric_duration_readers_keep_cf_dates_and_allow_explicit_opt_in(tmp_path):
    from openbench.util import dataset_loader

    paths = [tmp_path / f"q_{year}.nc" for year in (2001, 2002)]
    for year, path in zip((2001, 2002), paths, strict=True):
        _year(year, "days").to_netcdf(path)
    for chunked in (False, True):
        with dataset_loader.open_dataset(paths[0], use_chunking=chunked, size_threshold=0) as ds:
            assert ds.q.dtype.kind == "f"
            assert ds.time.dtype.kind == "M"
    with dataset_loader.open_mfdataset(paths) as ds:
        assert ds.q.dtype.kind == "f"
        assert ds.time.size == 24
    with dataset_loader.open_dataset(paths[0], decode_timedelta=True) as ds:
        assert ds.q.dtype.kind == "m"
