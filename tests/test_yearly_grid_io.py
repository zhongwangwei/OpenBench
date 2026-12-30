"""Annual grids should need only one scratch write when the grid already matches."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data import _processing_grid_core as core
from openbench.data import _processing_yearly as yearly
from openbench.data._processing_config import USE_NEW_FREQ_ALIASES
from openbench.data.processing import DatasetProcessing


def _processor(tmp_path):
    proc = object.__new__(DatasetProcessing)
    proc.casedir = str(tmp_path)
    proc.minyear, proc.maxyear = 2001, 2002
    proc.compare_tim_res = "ME" if USE_NEW_FREQ_ALIASES else "M"
    proc.compare_grid_res = 1
    proc.min_lat = proc.min_lon = 0
    proc.max_lat = proc.max_lon = 2
    proc.num_cores = 1
    proc.debug_mode = False
    proc.item = "Sensible_Heat"
    proc.sim_source = "Sim"
    proc.ref_source = "Ref"
    proc.sim_data_type = proc.ref_data_type = "grid"
    proc.sim_varname = ["q"]
    proc.sim_varunit = "W m-2"
    proc.coordinate_map = {}
    proc.timezone = 0
    proc.sim_model = "model"
    proc.sim_dir = str(tmp_path)
    proc.sim_prefix = "data_"
    proc.sim_suffix = ""
    return proc


@pytest.mark.parametrize("lon", [[-1.5, -0.5], [358.5, 359.5]])
def test_ordered_longitudes_do_not_copy_grid_values(tmp_path, lon):
    data = xr.Dataset({"q": (("time", "lon"), [[1.0, 2.0]])}, coords={"lon": lon})
    data.lon.attrs.update(valid_min=0.0, valid_max=360.0)
    out = _processor(tmp_path).check_coordinate(data)
    np.testing.assert_array_equal(out.lon, [-1.5, -0.5])
    assert out.lon.attrs == {"valid_min": -180.0, "valid_max": 180.0}
    assert data.lon.attrs["valid_min"] == 0.0
    assert np.shares_memory(data.q.values, out.q.values)


@pytest.mark.parametrize(("workers", "years"), [(1, [2001, 2002]), (4, [2001])])
def test_serial_regrid_needs_no_scratch_header_probe(tmp_path, workers, years, monkeypatch):
    proc = _processor(tmp_path)
    proc.num_cores = workers
    monkeypatch.setattr(core, "open_nc_dataset", lambda *_a, **_kw: pytest.fail("redundant scratch read"))
    count, _ = proc._get_regrid_worker_count(years, data_source="sim", prefix="", suffix="", data_dir=str(tmp_path))
    assert count == 1


def test_unexpected_empty_year_without_date_range_is_an_error(tmp_path):
    proc = _processor(tmp_path)
    with pytest.raises(ValueError, match="No grid samples.*2001"):
        proc.remap_and_combine_data({"datasource": "sim", "skipped_years": {2001}})


@pytest.mark.parametrize("groupby", ["year", "month", "single", "day"])
def test_monthly_grid_ignores_empty_final_year_and_stale_scratch(tmp_path, groupby):
    (tmp_path / "scratch").mkdir()
    (tmp_path / "data").mkdir()
    proc = _processor(tmp_path)
    proc.get_optimal_cores = lambda size: 1
    proc.date_range = ["2001-06-01", "2002-01-01 00:00:00"]
    times = pd.date_range("2001-01-01", periods=24, freq="MS") + pd.Timedelta(days=14)
    ds = xr.Dataset(
        {"q": (("time", "lat", "lon"), np.ones((24, 2, 2), dtype="f4"))},
        coords={"time": times, "lat": [0.5, 1.5], "lon": [0.5, 1.5]},
    )
    if groupby == "single":
        ds.to_netcdf(tmp_path / "data_.nc")
    else:
        for year in (2001, 2002):
            ds.sel(time=str(year)).to_netcdf(tmp_path / f"data_{year}.nc")
    (tmp_path / "scratch" / "sim_data_2002.nc").write_bytes(b"stale")
    params = dict(
        data_dir=str(tmp_path),
        datasource="sim",
        prefix="data_",
        suffix="",
        varname=["q"],
        varunit="W m-2",
        tim_res=proc.compare_tim_res,
        data_groupby=groupby,
        syear=2001,
        eyear=2002,
    )
    proc.process_grid_data(params)
    with xr.open_dataset(proc.get_output_filename(params)) as result:
        assert result.indexes["time"].equals(pd.date_range("2001-06-30", periods=7, freq=proc.compare_tim_res))


def test_only_matching_annual_grid_skips_intermediate_write(tmp_path, monkeypatch):
    (tmp_path / "scratch").mkdir()
    (tmp_path / "data").mkdir()
    for year in (2001, 2002):
        times = pd.date_range(str(year), periods=12, freq="MS") + pd.Timedelta(days=14)
        coords = [0.5, 1.5] if year == 2001 else [0.25, 0.75, 1.25, 1.75]
        data = np.full((12, len(coords), len(coords)), year - 2000, dtype="f4")
        data[2] = np.nan
        xr.Dataset(
            {"q": (("time", "lat", "lon"), data)}, coords={"time": times, "lat": coords, "lon": coords}
        ).to_netcdf(tmp_path / f"data_{year}.nc", encoding={"q": {"missing_value": -999.0, "_FillValue": -999.0}})
    proc = _processor(tmp_path)
    params = dict(
        data_dir=str(tmp_path),
        datasource="sim",
        prefix="data_",
        suffix="",
        varname=["q"],
        varunit="W m-2",
        tim_res=proc.compare_tim_res,
        data_groupby="year",
    )
    original = yearly._write_netcdf_atomic
    writes = []

    def count(ds, path, **kwargs):
        writes.append(str(path))
        original(ds, path, **kwargs)

    monkeypatch.setattr(yearly, "_write_netcdf_atomic", count)
    proc.process_grid_data(params)
    with xr.open_dataset(proc.get_output_filename(params)) as result:
        actual = result.load()
    assert len(writes) == 1 and writes[0].endswith("sim_data_2002.nc")
    assert not list((tmp_path / "scratch").glob("*.nc"))
    assert actual.sizes["time"] == 24
    assert actual.q.isel(time=[2, 14]).isnull().all()
    np.testing.assert_equal(actual.q.isel(time=[0, 12]).values[:, 0, 0], [1.0, 2.0])


def test_combined_grid_write_does_not_retry_io_error(tmp_path, monkeypatch):
    proc = _processor(tmp_path)
    writes = []

    def full_disk(*args, **kwargs):
        writes.append(args)
        raise OSError("disk full")

    monkeypatch.setattr(core, "write_mfdataset_chunked_atomic", full_disk)
    with pytest.raises(OSError, match="disk full"):
        proc.combine_and_save_data(["in.nc"], {"datasource": "sim", "varname": ["q"]})
    assert len(writes) == 1


@pytest.mark.parametrize(
    "encoding",
    [
        {"scale_factor": 0.5},
        {"add_offset": 100.0},
        {"dtype": "int16"},
        {"_FillValue": -999.0, "missing_value": -888.0},
        {"_FillValue": -999.0, "missing_value": -999.0},
    ],
)
def test_encoding_or_converted_fill_collision_keeps_netcdf_roundtrip(tmp_path, encoding):
    field = xr.DataArray(
        np.full((2, 2, 2), -999, dtype="f4"),
        name="q",
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2001-01-01", periods=2), "lat": [0.5, 1.5], "lon": [0.5, 1.5]},
    )
    field.encoding.update(encoding)
    assert _processor(tmp_path)._prepare_matching_year(field, "sim", 2001, 1) is None


def test_large_year_falls_back_before_materializing(tmp_path):
    import dask.array as da

    field = xr.DataArray(
        da.zeros((120, 360, 720), chunks=(12, 360, 720), dtype="f4"),
        name="q",
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2001-01-01", periods=120), "lat": np.arange(360), "lon": np.arange(720)},
    )
    proc = _processor(tmp_path)
    proc.create_target_grid = lambda: pytest.fail("should fall back before checking grid")
    assert proc._prepare_matching_year(field, "sim", 2001, 1) is None


def test_descending_year_avoids_scratch_but_preserves_conservative_result(tmp_path):
    proc = _processor(tmp_path)
    values = np.arange(48, dtype="f4").reshape(12, 2, 2)
    values[1, 0, 1] = np.nan
    field = xr.Dataset(
        {"q": (("time", "lat", "lon"), values)},
        coords={"time": pd.date_range("2001-01-01", periods=12, freq="MS"), "lat": [1.5, 0.5], "lon": [0.5, 1.5]},
    )
    saved = []
    proc.save_remapped_data = lambda ds, source, year: saved.append(ds.load())
    field.to_netcdf(tmp_path / "sim_data_2001.nc")
    proc._make_grid_parallel("sim", "", "data_", str(tmp_path), 2001, 1)
    finish = proc._prepare_matching_year(field, "sim", 2001, 1)
    assert finish is not None
    finish()
    xr.testing.assert_identical(saved[0], saved[1])
    assert saved[1].q.isnull().sum().item() == 1

    proc.system_resources = {"available_memory_gb": 1e-7}
    assert proc._prepare_matching_year(field, "sim", 2001, 4) is None


@pytest.mark.parametrize("requested,years,expected", [(16, 16, 16), (16, 1, 1), (3, 8, 3)])
def test_year_preprocessing_pool_is_independent_of_remap_budget(tmp_path, monkeypatch, requested, years, expected):
    proc = _processor(tmp_path)
    proc.num_cores = requested
    proc.maxyear = proc.minyear + years - 1
    calls = []

    def run(tasks):
        # Every year takes the disk path. No work should be reported as remapped.
        tasks = list(tasks)
        assert len(tasks) == years
        assert all(kwargs["regrid_workers"] == expected for _, _, kwargs in tasks)
        return [None] * years

    def parallel(n_jobs):
        calls.append(n_jobs)
        return run

    monkeypatch.setattr(core, "_parallel", lambda: parallel)
    params = dict(
        data_dir=str(tmp_path), datasource="sim", prefix="q_", suffix="", varname=["q"], varunit="K", tim_res="D"
    )
    assert proc.process_yearly_files(params) == set()
    assert calls == [expected]


def test_wide_preprocessing_pool_only_fuses_grids_that_need_no_remapping(tmp_path):
    proc = _processor(tmp_path)
    field = xr.Dataset(
        {"q": (("time", "lat", "lon"), np.ones((1, 2, 2), dtype="f4"))},
        coords={"time": pd.date_range("2001", periods=1), "lat": [0.5, 1.5], "lon": [0.5, 1.5]},
    )
    assert proc._prepare_matching_year(field, "sim", 2001, 16) is not None
    descending = field.isel(lat=slice(None, None, -1))
    assert proc._prepare_matching_year(descending, "sim", 2001, 16) is None
    assert proc._prepare_matching_year(descending, "sim", 2001, 4) is not None
    assert proc._prepare_matching_year(field.assign_coords(lon=[0.4, 1.4]), "sim", 2001, 16) is None

    # Converting coordinates to float32 can turn an apparent match into a real remap.
    proc.compare_grid_res = 0.1
    proc.max_lat = proc.max_lon = 0.2
    precise = field.assign_coords(proc.create_target_grid().coords)
    assert proc._prepare_matching_year(precise, "sim", 2001, 16) is None
