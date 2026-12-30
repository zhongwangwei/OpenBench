"""Monthly files should need only the final remapped scratch grid per year."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data import _processing_yearly as yearly
from tests.test_yearly_grid_io import _processor


@pytest.mark.parametrize("size", [2, 4])
def test_monthly_grid_skips_pre_remap_io_and_matches_disk_path(tmp_path, monkeypatch, size):
    proc = _processor(tmp_path)
    (tmp_path / "scratch").mkdir()
    (tmp_path / "data").mkdir()
    coords = (np.arange(size) + 0.5) * (2 / size)
    for i, stamp in enumerate(pd.date_range("2001", periods=24, freq="MS")):
        values = np.arange(size**2, dtype="f4").reshape(1, size, size) + i
        values[0, 0, 0] = np.nan
        xr.Dataset(
            {"q": (("time", "lat", "lon"), values)},
            coords={"time": [stamp + pd.Timedelta(days=14)], "lat": coords[::-1], "lon": coords},
        ).to_netcdf(tmp_path / f"data_{stamp:%Y-%m}.nc")
    params = dict(
        data_dir=str(tmp_path),
        datasource="sim",
        prefix="data_",
        suffix="",
        varname=["q"],
        varunit="W m-2",
        tim_res=proc.compare_tim_res,
        data_groupby="month",
    )
    writes = []
    write = yearly._write_netcdf_atomic

    def record(data, path, **kwargs):
        writes.append(path)
        write(data, path, **kwargs)

    monkeypatch.setattr(yearly, "_write_netcdf_atomic", record)
    with monkeypatch.context() as patch:
        patch.setattr(proc, "_prepare_matching_year", lambda *a, **kw: None)
        proc.process_grid_data(params)
    with xr.open_dataset(proc.get_output_filename(params)) as ds:
        expected = ds.load()
    assert len(writes) == 2
    writes.clear()
    proc.process_grid_data(params)
    with xr.open_dataset(proc.get_output_filename(params)) as actual:
        xr.testing.assert_identical(actual, expected)
    assert not list((tmp_path / "scratch").glob("*.nc"))
    assert writes == []


def test_monthly_remap_accounts_for_full_target_before_materializing(tmp_path, monkeypatch):
    proc = _processor(tmp_path)
    proc.compare_grid_res = 0.01
    proc.system_resources = {"available_memory_gb": 0.001}
    field = xr.Dataset(
        {"q": (("time", "lat", "lon"), np.ones((12, 2, 2), dtype="f4"))},
        coords={"time": pd.date_range("2001", periods=12, freq="MS"), "lat": [0.5, 1.5], "lon": [0.5, 1.5]},
    )
    monkeypatch.setattr(xr.Dataset, "compute", lambda *_a, **_kw: pytest.fail("oversized target"))
    assert proc._prepare_matching_year(field, "sim", 2001, 2, monthly=True) is None


def test_reduced_annual_grid_only_skips_disk_with_headroom(tmp_path, monkeypatch):
    import dask.array as da

    from openbench.data import _system_resources
    from openbench.data._processing_time_core import _TEMPORAL_RESOLUTION_ATTR

    proc = _processor(tmp_path)
    proc.system_resources = {"available_memory_gb": 4}
    coords = (np.arange(640) + 0.5) / 320
    field = xr.DataArray(
        da.zeros((12, 640, 640), chunks=(1, 640, 640), dtype="f4"),
        name="q",
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2001", periods=12, freq="MS"), "lat": coords, "lon": coords},
    )
    assert field.nbytes > 16 * 1024**2
    assert proc._prepare_matching_year(field, "ref", 2001, 2) is None
    field.time.attrs[_TEMPORAL_RESOLUTION_ATTR] = proc.compare_tim_res
    monkeypatch.setattr(_system_resources, "_cgroup_available_memory", lambda: 16 * 1024**2)
    assert proc._prepare_matching_year(field, "ref", 2001, 1) is None
    monkeypatch.setattr(_system_resources, "_cgroup_available_memory", lambda: None)
    assert proc._prepare_matching_year(field, "ref", 2001, 2) is not None


def test_matching_grid_accounts_for_all_workers_before_loading(tmp_path, monkeypatch):
    import dask.array as da

    from openbench.data import _system_resources

    proc = _processor(tmp_path)
    proc.compare_grid_res = 2 / 512
    coords = (np.arange(512) + 0.5) * proc.compare_grid_res
    field = xr.DataArray(
        da.zeros((12, 512, 512), chunks=(1, 512, 512), dtype="f4"),
        name="q",
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2001", periods=12, freq="MS"), "lat": coords, "lon": coords},
    )
    monkeypatch.setattr(_system_resources, "_cgroup_available_memory", lambda: None)
    proc.system_resources = {"available_memory_gb": 0.125}
    assert proc._prepare_matching_year(field, "sim", 2001, 16, monthly=True) is None
    proc.system_resources = {"available_memory_gb": 4}
    assert proc._prepare_matching_year(field, "sim", 2001, 16, monthly=True) is not None
    monkeypatch.setattr(_system_resources, "_cgroup_available_memory", lambda: 128 * 1024**2)
    assert proc._prepare_matching_year(field, "sim", 2001, 16, monthly=True) is None


@pytest.mark.parametrize("descending", [False, True])
def test_regional_scratch_keeps_remap_halo_and_matches_full_grid(tmp_path, monkeypatch, descending):
    proc = _processor(tmp_path)
    proc.maxyear = 2001
    (tmp_path / "scratch").mkdir()
    (tmp_path / "data").mkdir()
    lat = np.arange(-4, 4) + 0.5
    values = np.arange(12 * 8 * 8, dtype="f4").reshape(12, 8, 8)
    values[1, 3:5, 0] = np.nan
    grid = xr.Dataset(
        {"q": (("time", "lat", "lon"), values)},
        coords={
            "time": pd.date_range("2001", periods=12, freq="MS") + pd.Timedelta(days=14),
            "lat": lat[::-1] if descending else lat,
            "lon": np.mod(lat, 360),
        },
    )
    grid.to_netcdf(tmp_path / "data_2001.nc")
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
    shapes = []
    write = yearly._write_netcdf_atomic

    def record(data, path, **kwargs):
        shapes.append((data.sizes["lat"], data.sizes["lon"]))
        write(data, path, **kwargs)

    monkeypatch.setattr(yearly, "_write_netcdf_atomic", record)
    monkeypatch.setattr(proc, "_prepare_matching_year", lambda *a, **kw: None)
    # Keep the original full-domain preprocessing for the control run.
    with monkeypatch.context() as patch:
        patch.setattr(yearly, "regional_grid", lambda *_: False)
        proc.process_grid_data(params.copy())
    with xr.open_dataset(proc.get_output_filename(params)) as result:
        expected = result.load()
    proc.process_grid_data(params.copy())
    with xr.open_dataset(proc.get_output_filename(params)) as result:
        xr.testing.assert_identical(result, expected)
    assert shapes == [(8, 8), (4, 4)]


@pytest.mark.parametrize(
    "backend,lat,lon,region,res",
    [
        ("basic_interpolation", np.arange(-8.75, 20, 2.5), np.arange(-8.75, 20, 2.5), (0, 10, 0, 10), 1),
        ("openbench_conservative", np.arange(-9.5, 20, 4), np.arange(-9.5, 20, 4), (0, 10, 0, 10), 1),
        ("basic_interpolation", np.arange(-4.5, 5), np.arange(0.5, 360), (-2, 2, 176, 180), 0.5),
        ("openbench_conservative", np.arange(-4.5, 5), np.arange(-179, 181), (-2, 2, -180, -176), 0.5),
        ("basic_interpolation", np.arange(89.5, 75, -1), np.arange(-179.5, 180), (86, 90, -90, -86), 0.5),
    ],
)
def test_regional_preprocessing_matches_uncropped_remap(tmp_path, backend, lat, lon, region, res):
    proc = _processor(tmp_path)
    proc.maxyear = 2001
    proc.min_lat, proc.max_lat, proc.min_lon, proc.max_lon = region
    proc.compare_grid_res, proc.regrid_backend = res, backend
    proc.sim_tim_res = proc.compare_tim_res
    (tmp_path / "data").mkdir()
    (tmp_path / "scratch").mkdir()
    values = np.add.outer(np.arange(len(lat)), np.arange(len(lon))).astype("f4")
    grid = xr.Dataset(
        {"q": (("time", "lat", "lon"), np.broadcast_to(values, (12, *values.shape)))},
        coords={"time": pd.date_range("2001", periods=12, freq="MS") + pd.Timedelta(days=14), "lat": lat, "lon": lon},
    )
    grid.to_netcdf(tmp_path / "data_2001.nc")
    expected = proc.remap_data(proc.check_coordinate(grid)).q
    params = dict(
        data_dir=str(tmp_path),
        datasource="sim",
        prefix="data_",
        suffix="",
        varname=["q"],
        varunit="W m-2",
        tim_res=proc.sim_tim_res,
        data_groupby="year",
    )
    proc.process_grid_data(params)
    with xr.open_dataset(proc.get_output_filename(params)) as result:
        assert np.isfinite(expected).all()
        np.testing.assert_allclose(result.q, expected, rtol=1e-6)
