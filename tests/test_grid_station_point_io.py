"""Grid-to-station work should scale with selected points and their source tiles."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data._processing_grid_core import GridProcessingCoreMixin
from openbench.data._processing_station_extract import StationExtractionMixin
from openbench.data.station_missing import StationDataUnavailable


class Processor(GridProcessingCoreMixin, StationExtractionMixin):
    compare_grid_res = 1.0
    num_cores = 1


def test_paired_singleton_does_not_repeat_nearest_selection(monkeypatch):
    dataset = xr.Dataset(
        {"q": (("time", "latitude", "longitude"), [[[np.nan]], [[1.0]]])},
        coords={"time": [0, 1], "latitude": [1.0], "longitude": [2.0]},
    )
    station = pd.Series(dict(ID="A", sim_lat=1.5, sim_lon=1.5))
    with monkeypatch.context() as patch:
        patch.setattr(xr.Dataset, "sel", lambda *a, **kw: pytest.fail("repeated point lookup"))
        actual = Processor().extract_single_station_data(dataset, station, "ref")
    xr.testing.assert_identical(actual, dataset)
    station["sim_lat"] = 1.51
    with pytest.raises(StationDataUnavailable, match="outside tolerance"):
        Processor().extract_single_station_data(dataset, station, "ref")


@pytest.mark.parametrize("yearly", [False, True])
def test_clustered_stations_read_only_their_tile(tmp_path, monkeypatch, yearly):
    from xarray.backends.netCDF4_ import NetCDF4ArrayWrapper

    path = tmp_path / "grid.nc"
    data = np.arange(2 * 8 * 8, dtype="f4").reshape(2, 8, 8)
    data[0, 0, 1] = np.nan
    grid = xr.Dataset(
        {"q": (("time", "lat", "lon"), data)},
        coords={"time": [0, 1], "lat": np.arange(8)[::-1], "lon": np.arange(8)},
    )
    grid.to_netcdf(path, engine="netcdf4", encoding={"q": {"chunksizes": (1, 2, 2)}})
    processor = Processor()
    processor.get_output_filename = lambda _: str(path)
    processor.station_list = pd.DataFrame({"ID": ["a", "b", "c"], "ref_lat": [7, 6, 7], "ref_lon": [1, 0, 1]})
    reads, seen = [], []
    getitem = NetCDF4ArrayWrapper._getitem

    def track(wrapper, *args, **kwargs):
        values = getitem(wrapper, *args, **kwargs)
        if wrapper.variable_name == "q":
            reads.append(values.size)
        return values

    def capture(source, ds, stations, i):
        point = processor.extract_single_station_data(ds, stations.iloc[i], source)
        assert point.q.dims == ("time", "lat", "lon")
        seen.append(point.q.values[:, 0, 0])

    monkeypatch.setattr(NetCDF4ArrayWrapper, "_getitem", track)
    processor._extract_stn_parallel = capture
    processor.extract_station_data({"datasource": "sim"}, source_files=[str(path)] if yearly else None)
    np.testing.assert_array_equal(seen, data[:, [0, 1, 0], [1, 0, 1]].T)
    assert 0 < sum(reads) <= 2 * 2 * 2


@pytest.mark.parametrize("tile", [None, (1, 20, 20), (1, 50, 50)])
def test_flat_grid_keeps_auto_memory_bound(tmp_path, monkeypatch, tile):
    import dask

    source = tmp_path / "flat.nc"
    coords = {"lat": np.arange(100), "lon": np.arange(100)}
    if tile:
        coords = {"time": np.arange(120), **coords}
    values = np.zeros(tuple(map(len, coords.values())), dtype="f4")
    encoding = {"chunksizes": tile} if tile else {"contiguous": True}
    xr.Dataset({"q": (tuple(coords), values)}, coords=coords).to_netcdf(
        source, engine="netcdf4", encoding={"q": encoding}
    )
    proc = Processor()
    proc.get_output_filename = lambda _: str(source)
    proc.station_list = pd.DataFrame({"ID": ["x"], "ref_lat": [0], "ref_lon": [1]})
    proc._extract_stn_parallel = lambda *args: None
    subset = proc._subset_grid_for_station_extraction

    def check_size(ds, datasource, **kwargs):
        assert np.prod(ds.q.data.chunksize) * ds.q.dtype.itemsize <= 4096
        if tile == (1, 20, 20):
            assert ds.q.data.chunksize == (2, 20, 20)
        return subset(ds, datasource, **kwargs)

    monkeypatch.setattr(proc, "_subset_grid_for_station_extraction", check_size)
    with dask.config.set({"array.chunk-size": "4KiB"}):
        proc.extract_station_data({"datasource": "sim"})


def test_optional_tile_limit_includes_static_fields_without_changing_default():
    from openbench.util.dataset_loader import _merged_native_time_chunks

    ds = xr.Dataset(
        {
            "q": (("time", "lat", "lon"), np.zeros((8, 20, 20), dtype="f4")),
            "aux": ("other", np.zeros(2048, dtype="f4")),
        }
    )
    ds.q.encoding["chunksizes"] = (1, 20, 20)
    assert _merged_native_time_chunks(ds) == {"time": 8, "lat": 20, "lon": 20}
    assert _merged_native_time_chunks(ds, max_bytes=4096) == {}


def test_tile_limit_covers_auxiliary_coordinates_but_not_eager_indexes(tmp_path):
    import dask

    from openbench.util.dataset_loader import _merged_native_time_chunks

    source = tmp_path / "aux.nc"
    ds = xr.Dataset(
        {"q": (("time", "lat", "lon"), np.zeros((8, 20, 20), dtype="f4"))},
        coords={"aux": (("time", "extra"), np.zeros((8, 2048), dtype="f4")), "extra": np.arange(2048)},
    )
    ds.to_netcdf(source, engine="netcdf4", encoding={"q": {"chunksizes": (1, 20, 20)}})
    with xr.open_dataset(source, cache=False) as grid, dask.config.set({"array.chunk-size": "4KiB"}):
        assert _merged_native_time_chunks(grid) == {"time": 8, "lat": 20, "lon": 20}
        assert _merged_native_time_chunks(grid.drop_vars("aux"), max_bytes=4096) == {"time": 2, "lat": 20, "lon": 20}
        layout = _merged_native_time_chunks(grid, max_bytes=4096)
        aux = grid.chunk(layout or "auto").aux
        assert np.prod(aux.data.chunksize) * aux.dtype.itemsize <= 4096
        assert layout == {}


@pytest.mark.parametrize("side", ["sim", "ref"])
def test_native_station_tolerance_uses_the_grid_being_sampled(side):
    proc = Processor()
    proc.compare_grid_res = 0.5
    proc.sim_grid_res, proc.ref_grid_res = (0.1, 1.0) if side == "sim" else (1.0, 0.1)
    grid = xr.Dataset({"q": (("lat", "lon"), [[2.0]])}, coords={"lat": [0.0], "lon": [0.0]})
    row = pd.Series(dict(ID="x", ref_lat=0.0, sim_lat=0.0, ref_lon=0.2, sim_lon=0.2))
    with pytest.raises(StationDataUnavailable, match="outside tolerance"):
        proc.extract_single_station_data(grid, row, side)
    setattr(proc, f"{side}_grid_res", 1.0)
    row["sim_lon"] = row["ref_lon"] = 0.4
    assert proc.extract_single_station_data(grid, row, side).q.item() == 2.0
    proc.station_snap_tolerance = 0.1
    with pytest.raises(StationDataUnavailable, match="outside tolerance"):
        proc.extract_single_station_data(grid, row, side)


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("poles", [False, True])
def test_global_rectangular_station_uses_native_cell_extent(tmp_path, paired, poles):
    proc = Processor()
    proc.sim_grid_res = 1.875
    lat = np.linspace(-90, 90, 96, dtype="f4") if poles else np.arange(89.0625, -90, -1.875)
    lon = np.arange(0, 360, 2.5)
    grid = xr.Dataset({"q": (("lat", "lon"), np.broadcast_to(lon, (96, 144)))}, coords={"lat": lat, "lon": lon})
    proc.station_list = pd.DataFrame({"ID": ["A", "B"], "ref_lat": [0, 0], "ref_lon": [1.2, -1.2]})
    row = proc.station_list.iloc[0]
    if paired:
        source = tmp_path / "grid.nc"
        grid.to_netcdf(source)
        proc.get_output_filename = lambda _: str(source)
        saved = []
        proc._save_station_point = lambda point, station, side: saved.append(point.q.item())
        proc._skip_station_point = lambda station, side, reason: pytest.fail(reason)
        proc.extract_station_data({"datasource": "sim"})
        assert saved == [0, 0]
        return

    assert proc.extract_single_station_data(grid, row, "sim").q.item() == 0
    # Without xarray indexes the manual cyclic fallback must use the same extent.
    fallback = grid.drop_indexes(["lat", "lon"])
    assert proc.extract_single_station_data(fallback, row, "sim").q.item() == 0
    for subset in (grid.isel(lat=slice(1, None)), grid.isel(lon=slice(None, -1)), grid.drop_sel(lon=30)):
        with pytest.raises(StationDataUnavailable, match="outside tolerance"):
            proc.extract_single_station_data(subset, row, "sim")
    proc.station_snap_tolerance = 0.9
    with pytest.raises(StationDataUnavailable, match="outside tolerance"):
        proc.extract_single_station_data(grid, row, "sim")
