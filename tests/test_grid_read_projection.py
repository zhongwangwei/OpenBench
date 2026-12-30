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


@pytest.mark.parametrize("cache", [False, True])
def test_projected_monthly_field_accepts_dataset_cache_option(tmp_path, cache):
    from openbench.data._processing_selection import open_field_dataset

    path = tmp_path / "history.nc"
    _history(path)
    with open_field_dataset(path, monthly_field="q", cache=cache) as actual, xr.open_dataset(path) as expected:
        assert "other" not in actual
        xr.testing.assert_identical(actual.q, expected.q)
        xr.testing.assert_identical(actual.interval, expected.interval)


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


@pytest.mark.parametrize(
    "layout, chunked",
    [
        ("contiguous", False),
        ("time_only", False),
        ("unrelated_tiles", False),
        ("halo_touches_all", False),
        ("lon_tiles", True),
        ("large", True),
        ("shard", True),
    ],
)
def test_regional_chunking_uses_selected_field_layout_and_file_size(tmp_path, monkeypatch, layout, chunked):
    from openbench.util import dataset_loader

    path = tmp_path / "regional.nc"
    proc = _processor(tmp_path)
    coords = {
        "time": pd.date_range("2001", periods=16, freq="3h"),
        "lat": [2.5, 1.5, 0.5, -0.5],
        "lon": np.arange(8) + 0.5,
    }
    data = xr.DataArray(np.ones((16, 4, 8), dtype="f4"), coords=coords, dims=tuple(coords))
    encoding = {}
    if layout == "time_only":
        encoding["q"] = {"chunksizes": (1, 4, 8), "zlib": True}
    elif layout == "halo_touches_all":
        encoding["q"] = {"chunksizes": (1, 1, 8)}
    elif layout in {"lon_tiles", "unrelated_tiles"}:
        encoding["q" if layout == "lon_tiles" else "other"] = {"chunksizes": (1, 4, 2)}
    xr.Dataset({"q": data, "other": data}).to_netcdf(path, engine="netcdf4", encoding=encoding)
    if layout == "large":
        monkeypatch.setattr(dataset_loader, "CHUNK_SIZE_THRESHOLD", path.stat().st_size)
    field, source = proc.select_var(
        2001, 2001, "3h", str(path), ["q"], "sim", load=False, return_source=True, force_chunking=layout == "shard"
    )
    with source:
        assert (field.chunks is not None) == chunked
        xr.testing.assert_equal(field.load(), data.rename("q"))


@pytest.mark.parametrize("origin,west", [(0, -90), (-180, 270), (0, -5), (-180, 170)])
def test_regional_clip_bounds_both_sides_of_wrapped_longitude(tmp_path, origin, west):
    proc = _processor(tmp_path)
    proc.min_lon, proc.max_lon = west, west + 10
    grid = xr.Dataset(coords={"lat": [0.5, 1.5], "lon": origin + np.arange(360) + 0.5})
    selected = proc._clip_grid_region(grid).lon.values
    expected = np.arange(west - 0.5, west + 11)
    np.testing.assert_array_equal(np.sort(selected % 360), np.sort(expected % 360))


@pytest.fixture
def field_reads(monkeypatch):
    from xarray.backends.netCDF4_ import NetCDF4ArrayWrapper

    reads = []
    getitem = NetCDF4ArrayWrapper._getitem

    def record(wrapper, *args, **kwargs):
        data = getitem(wrapper, *args, **kwargs)
        if wrapper.variable_name == "q":
            reads.append(data.size)
        return data

    monkeypatch.setattr(NetCDF4ArrayWrapper, "_getitem", record)
    return reads


def test_small_regional_resample_reads_the_clipped_field_once(tmp_path, field_reads):
    proc = _processor(tmp_path)
    proc.sim_tim_res, proc.compare_tim_res, proc.sim_time_position = "3h", "1D", "start"
    proc.time_alignment, proc.date_range = "strict", ["2001-01-01", "2001-01-04"]
    (tmp_path / "scratch").mkdir()
    coords = {"time": pd.date_range("2001", periods=32, freq="3h"), "lat": np.arange(8), "lon": np.arange(8)}
    values = np.arange(32 * 8 * 8, dtype="f4").reshape(32, 8, 8)
    xr.Dataset({"q": (tuple(coords), values)}, coords=coords).to_netcdf(tmp_path / "data_2001.nc", engine="netcdf4")
    proc.preprocess_yearly_files(str(tmp_path), 2001, 2001, "3h", "W m-2", ["q"], str(tmp_path), "", "data_", "sim")
    assert field_reads == [32 * 4 * 4]
    with xr.open_dataset(tmp_path / "scratch/sim_data_2001.nc") as result:
        np.testing.assert_array_equal(result.q, values[:, :4, :4].reshape(4, 8, 4, 4).mean(axis=1))


@pytest.mark.parametrize("fits", [True, False])
def test_regional_resample_keeps_large_tiles_lazy(tmp_path, monkeypatch, fits):
    from openbench.data import _processing_yearly as yearly

    proc = _processor(tmp_path)
    proc.compare_tim_res = "1D"
    time = pd.date_range("2001", periods=16, freq="3h")
    data = xr.DataArray(np.arange(16, dtype="f4"), coords={"time": time}).chunk({"time": 8})
    monkeypatch.setattr(yearly, "_REDUCED_YEAR_MEMORY", data.nbytes if fits else data.nbytes - 1)
    daily = proc._resample_grid_before_scratch(data, "sim", "3h")
    assert (daily.chunks is None) == fits
    np.testing.assert_allclose(daily, [3.5, 11.5])


@pytest.mark.parametrize("shard", [True, False])
def test_region_reads_only_intersecting_stored_stripes(tmp_path, field_reads, shard):
    path = tmp_path / "wide.nc"
    proc = _processor(tmp_path)
    coords = {"time": pd.date_range("2001-01-01", periods=3), "lat": np.arange(-8, 8) + 0.5, "lon": np.arange(8)}
    values = np.arange(3 * 16 * 8, dtype="f8").reshape(3, 16, 8)
    xr.Dataset({"q": (tuple(coords), values)}, coords=coords).to_netcdf(
        path, engine="netcdf4", encoding={"q": {"chunksizes": (1, 4, 8), "zlib": True}}
    )
    field, source = proc.select_var(
        2001, 2001, "Day", str(path), ["q"], "sim", load=False, return_source=True, force_chunking=shard
    )
    with source:
        region = proc._clip_grid_region(field).load(scheduler="synchronous")
    np.testing.assert_array_equal(region, values[:, 7:11, :4])
    assert 0 < sum(field_reads) <= values.size // 2


def test_regional_chunks_merge_thin_stripes_within_dask_budget():
    from openbench.util.dataset_loader import _merged_native_time_chunks

    data = xr.Dataset({"q": (("time", "lat", "lon"), np.broadcast_to(np.float64(1), (31, 720, 1440)))})
    data.q.encoding["chunksizes"] = (1, 1, 1440)
    chunks = _merged_native_time_chunks(data, max_bytes=8 * 1024**2, regional=True)
    assert chunks["lat"] == 45 and chunks["lon"] == 1440
    assert np.prod(list(chunks.values())) * 8 <= 8 * 1024**2
    assert _merged_native_time_chunks(data)["lat"] == 1


@pytest.mark.parametrize("packed", [False, True])
def test_small_compressed_file_defers_large_decoded_field(tmp_path, monkeypatch, field_reads, packed):
    from openbench.util import dataset_loader

    path = tmp_path / "compressed.nc"
    proc = _processor(tmp_path)
    coords = {"time": pd.date_range("2001", periods=32, freq="3h"), "lat": np.arange(48), "lon": np.arange(48)}
    data = xr.DataArray(np.ones((32, 48, 48)), coords=coords, dims=tuple(coords), name="q")
    encoding = {"chunksizes": (1, 48, 48), "zlib": True}
    if packed:
        encoding.update(dtype="i2", scale_factor=0.5, _FillValue=-999)
    data.to_netcdf(path, engine="netcdf4", encoding={"q": encoding})
    assert path.stat().st_size < data.nbytes
    monkeypatch.setattr(dataset_loader, "CHUNK_SIZE_THRESHOLD", data.nbytes)
    field, source = proc.select_var(2001, 2001, "3h", str(path), ["q"], "sim", load=False, return_source=True)
    with source:
        assert not field_reads
        assert field.chunks and field.dtype == np.float32
        np.testing.assert_array_equal(proc._clip_grid_region(field).load(), data[:, :4, :4])
