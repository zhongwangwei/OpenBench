"""Grid-to-station reads should be bounded even with many available CPUs."""

import dask
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data import _processing_grid_core as core


@pytest.mark.parametrize("grouping", ["month", "year"])
def test_single_station_grid_year_uses_one_worker(monkeypatch, grouping):
    proc = core.GridProcessingCoreMixin()
    proc.num_cores = 16
    proc.minyear = proc.maxyear = 2002
    proc.ref_data_type, proc.sim_data_type = "stn", "grid"
    proc.casedir = "."
    proc.check_all = proc.preprocess_yearly_files = lambda *a, **kw: None
    counts = []

    def parallel(n_jobs):
        counts.append(n_jobs)
        return lambda jobs: [fn(*args, **kw) for fn, args, kw in jobs]

    monkeypatch.setattr(core, "_parallel", lambda: parallel)
    proc.prepare_grid_data(
        dict(
            data_dir=".",
            datasource="sim",
            prefix="q",
            suffix="",
            varname=["q"],
            varunit="flow",
            tim_res="day",
            data_groupby=grouping,
        )
    )
    assert counts == [1]
    assert proc.num_cores == 16


@pytest.mark.parametrize("yearly", [True, False])
def test_large_point_loads_bound_reads_without_shifting_stations(tmp_path, monkeypatch, yearly):
    path = tmp_path / "grid.nc"
    values = np.arange(4 * 8 * 8, dtype="f4").reshape(4, 8, 8)
    ds = xr.Dataset(
        {"q": (("time", "lat", "lon"), values)},
        coords={"time": np.arange(4)[::-1], "lat": np.arange(8), "lon": np.arange(8)},
    )
    ds.to_netcdf(path, engine="netcdf4", encoding={"q": {"contiguous": True}})
    proc = core.GridProcessingCoreMixin()
    proc.num_cores = 1
    proc.get_output_filename = lambda _: str(path)
    proc.station_list = pd.DataFrame({"ref_lat": 1, "ref_lon": [0, np.nan, 2, 3, 4, np.nan, 6]}, index=list("abcdefg"))
    proc.system_resources = {"available_memory_gb": 1024 / 1024**3}
    observed = []
    loads = []
    blocks = []
    real_load = xr.Dataset.load
    subset = core.GridProcessingCoreMixin._subset_grid_for_station_extraction

    def track_load(grid, **kw):
        if "q" in grid:
            loads.append((grid.q.nbytes, kw.get("scheduler")))
        return real_load(grid, **kw)

    def track_blocks(self, grid, source, **kwargs):
        blocks.append(np.prod(grid.q.data.chunksize) * grid.q.dtype.itemsize)
        return subset(self, grid, source, **kwargs)

    def capture(source, grid, table, index):
        row = table.iloc[index]
        observed.append(row.name)
        if pd.isna(row.ref_lon):
            assert not grid.data_vars
        else:
            assert grid.q.chunks is None
            expected = values[:, 1, int(row.ref_lon)]
            np.testing.assert_array_equal(grid.q.values.ravel(), expected[::-1] if yearly else expected)

    monkeypatch.setattr(xr.Dataset, "load", track_load)
    monkeypatch.setattr(core.GridProcessingCoreMixin, "_subset_grid_for_station_extraction", track_blocks)
    proc._extract_stn_parallel = capture
    with dask.config.set({"array.chunk-size": "128B"}):
        proc.extract_station_data({"datasource": "sim"}, source_files=[str(path)] if yearly else None)
    assert observed == list("abcdefg")
    assert max(blocks) <= 128
    assert len(loads) > 1 and all(size <= 32 and scheduler == "synchronous" for size, scheduler in loads)


@pytest.mark.parametrize("yearly", [False, True])
@pytest.mark.parametrize("unit", ["days", "hours"])
def test_duration_station_monthly_mean_ignores_numeric_missing(tmp_path, yearly, unit):
    from openbench.data.processing import DatasetProcessing

    path = tmp_path / "grid.nc"
    values = np.broadcast_to(np.array([2.0, -9999.0], dtype="f4")[:, None, None], (2, 1, 2))
    xr.Dataset(
        {"duration": (("time", "lat", "lon"), values, {"units": unit})},
        coords={"time": pd.date_range("2001", periods=2), "lat": [0], "lon": [0, 1]},
    ).to_netcdf(path)
    proc = DatasetProcessing.__new__(DatasetProcessing)
    proc.num_cores = 1
    proc.casedir = str(tmp_path)
    proc.item, proc.ref_source, proc.sim_source = "Duration", "R", "S"
    proc.compare_tim_res, proc.sim_tim_res, proc.ref_tim_res = "ME", "D", "ME"
    proc.get_output_filename = lambda _: str(path)
    proc.station_list = pd.DataFrame([{"ID": "X", "ref_lat": 0, "ref_lon": 1, "use_syear": 2001, "use_eyear": 2001}])
    proc.extract_station_data({"datasource": "sim"}, source_files=[str(path)] if yearly else None)
    output = tmp_path / "data/stn_R_S/Duration_sim_X_2001_2001.nc"
    with xr.open_dataset(output, decode_timedelta=False) as saved:
        assert saved.duration.item() == 2.0
        assert saved.duration.attrs["units"] == unit


@pytest.mark.parametrize("yearly", [False, True])
@pytest.mark.parametrize("capacity", [2, 3])
def test_interleaved_station_batches_read_each_spatial_tile_once(tmp_path, monkeypatch, yearly, capacity):
    from xarray.backends.netCDF4_ import NetCDF4ArrayWrapper

    path = tmp_path / "grid.nc"
    values = np.arange(2 * 4 * 8, dtype="f4").reshape(2, 4, 8)
    xr.Dataset(
        {"q": (("time", "lat", "lon"), values)},
        coords={"time": [0, 1], "lat": np.arange(4)[::-1], "lon": np.arange(8)},
    ).to_netcdf(path, engine="netcdf4", encoding={"q": {"chunksizes": (1, 2, 2)}})
    proc = core.GridProcessingCoreMixin()
    proc.num_cores = 1
    proc.get_output_filename = lambda _: str(path)
    # Two points per tile. Filling a three-point batch would split the second tile.
    proc.system_resources = {"available_memory_gb": 16 * capacity * (8 + 8 + 8) / 1024**3}
    stations = pd.DataFrame({"ref_lat": [3, 1, 2, 0], "ref_lon": [0, 6, 1, 7]}, index=["a", "b", "c", "d"])
    proc.station_list = stations.copy()
    reads, seen = [], {}
    getitem = NetCDF4ArrayWrapper._getitem

    def track(wrapper, *args, **kwargs):
        block = getitem(wrapper, *args, **kwargs)
        if wrapper.variable_name == "q":
            reads.append(block.size)
        return block

    def capture(source, grid, table, index):
        row = table.iloc[index]
        seen[row.name] = grid.q.values.ravel().tolist()

    monkeypatch.setattr(NetCDF4ArrayWrapper, "_getitem", track)
    proc._extract_stn_parallel = capture
    proc.extract_station_data({"datasource": "sim"}, source_files=[str(path)] if yearly else None)
    pd.testing.assert_frame_equal(proc.station_list, stations)
    assert seen == {i: values[:, 3 - s.ref_lat, s.ref_lon].tolist() for i, s in stations.iterrows()}
    assert 0 < sum(reads) <= 2 * 2 * 2 * 2


def test_no_grid_values_loaded_for_empty_station_table(tmp_path, monkeypatch):
    path = tmp_path / "empty.nc"
    xr.Dataset(
        {"q": (("time", "lat", "lon"), np.ones((2, 2, 2)))},
        coords={"time": [0, 1], "lat": [0, 1], "lon": [0, 1]},
    ).to_netcdf(path)
    proc = core.GridProcessingCoreMixin()
    proc.get_output_filename = lambda _: str(path)
    proc.station_list = pd.DataFrame(columns=["ref_lat", "ref_lon"])
    monkeypatch.setattr(xr.Dataset, "load", lambda *a, **kw: pytest.fail("loaded an unused grid"))
    proc.extract_station_data({"datasource": "sim"})
    assert not path.exists()


@pytest.mark.parametrize("geometry", ["cells", "curve", "regular"])
@pytest.mark.parametrize("tiled", [False, True])
def test_one_lookup_across_small_station_batches(tmp_path, monkeypatch, geometry, tiled):
    from xarray.backends.netCDF4_ import NetCDF4ArrayWrapper

    from openbench.data.processing import DatasetProcessing

    proc = DatasetProcessing.__new__(DatasetProcessing)
    proc.num_cores = 1
    proc.coordinate_map = {}
    proc.system_resources = {"available_memory_gb": 16 * 48 / 1024**3}
    proc.station_list = pd.DataFrame(
        {"ref_lat": [0.0, np.nan, 1.1, 0.0, 1.0, np.nan], "ref_lon": [0, 9, 1, 1, 0, 6]},
        index=list("abcdef"),
    )
    original = proc.station_list.copy()
    path = tmp_path / "grid.nc"
    proc.get_output_filename = lambda _: str(path)
    if geometry == "regular":
        dims, coords = ("lat", "lon"), {"lat": [0, 1], "lon": [0, 1]}
    else:
        dims = ("nCells",) if geometry == "cells" else ("y", "x")
        shape = (4,) if geometry == "cells" else (2, 2)
        coords = {
            "lat": (dims, np.array([0, 0, 1, 1.1]).reshape(shape)),
            "lon": (dims, np.array([0, 1, 0, 1]).reshape(shape)),
        }
    values = np.arange(8, dtype="f4").reshape((2, 4) if geometry == "cells" else (2, 2, 2))
    encoding = {"chunksizes": (1,) * values.ndim} if tiled else {"contiguous": True}
    xr.Dataset({"q": (("time", *dims), values)}, coords={"time": [0, 1], **coords}).to_netcdf(
        path, engine="netcdf4", encoding={"q": encoding}
    )
    seen, lookups = {}, []
    locate = type(proc)._station_grid_indices
    reads = {"lat": 0, "lon": 0}
    getitem = NetCDF4ArrayWrapper._getitem

    def track(wrapper, *args, **kwargs):
        values = getitem(wrapper, *args, **kwargs)
        if wrapper.variable_name in reads:
            reads[wrapper.variable_name] += values.size
        return values

    def count(self, *args):
        lookups.append(len(self.station_list))
        return locate(self, *args)

    def capture(source, grid, table, index, **kwargs):
        seen[table.iloc[index].name] = grid.q.values.ravel().tolist() if grid.data_vars else None

    monkeypatch.setattr(type(proc), "_station_grid_indices", count)
    monkeypatch.setattr(NetCDF4ArrayWrapper, "_getitem", track)
    proc._extract_stn_parallel = capture
    proc.extract_station_data({"datasource": "sim"})
    assert seen == {"a": [0, 4], "b": None, "c": [3, 7], "d": [1, 5], "e": [2, 6], "f": None}
    pd.testing.assert_frame_equal(proc.station_list, original)
    assert lookups == [6]
    if geometry != "regular":
        assert reads == {"lat": 4, "lon": 4}
