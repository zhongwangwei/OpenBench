"""Regressions for target grids and paired station sampling."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data._processing_grid_core import GridProcessingCoreMixin
from openbench.data._processing_grid_regrid import GridRegridMixin
from openbench.data._processing_station_extract import StationExtractionMixin
from openbench.data._processing_yearly import YearlyPreprocessingMixin
from openbench.data.regrid.methods import conservative


class Processor(GridProcessingCoreMixin, GridRegridMixin, StationExtractionMixin, YearlyPreprocessingMixin):
    min_lat, max_lat = -10, 10
    min_lon, max_lon = 0, 2
    compare_grid_res = 0.3
    num_cores = 1


def test_nonintegral_extent_uses_the_exact_target_grid():
    proc = Processor()
    source = xr.Dataset(
        {"q": (("lat", "lon"), np.ones((20, 2)))}, coords={"lat": np.arange(-9.5, 10), "lon": [0.5, 1.5]}
    )
    target = proc.create_target_grid()
    actual = proc.remap_interpolate(source, target)
    assert actual.sizes["lat"] == 67
    xr.testing.assert_equal(target.coords.to_dataset(), actual.coords.to_dataset())


@pytest.mark.parametrize("yearly", [True, False])
def test_paired_points_avoid_rectangular_load_and_full_station_table(tmp_path, monkeypatch, yearly):
    proc = Processor()
    source = tmp_path / "raw.nc"
    grid = xr.Dataset(
        {"q": (("time", "lat", "lon"), np.arange(18).reshape(2, 3, 3))},
        coords={"time": pd.date_range("2000-01-01", periods=2), "lat": [1, 0, -1], "lon": [0, 10, 359]},
    )
    grid.to_netcdf(source)
    proc.get_output_filename = lambda _: str(source)
    proc.station_list = pd.DataFrame(
        {"ID": ["a", "b", "c"], "ref_lat": [1, -1, np.nan], "sim_lat": [0, 0, 1], "ref_lon": [-1, 0, 359]}
    )
    loaded = []
    real_load = xr.Dataset.load

    def track(ds, **kw):
        if "q" in ds:
            loaded.append(ds.q.size)
        return real_load(ds, **kw)

    seen = []

    def check(datasource, ds, rows, index):
        assert len(rows) == 1 and index == 0
        sample = proc.extract_single_station_data(ds, rows.iloc[index], datasource)
        seen.append((rows.iloc[index].ID, sample.q.values.reshape(-1).tolist()))

    monkeypatch.setattr(xr.Dataset, "load", track)
    proc._extract_stn_parallel = check
    proc.extract_station_data({"datasource": "sim"}, source_files=[str(source)] if yearly else None)
    assert seen == [("a", [2, 11]), ("b", [6, 15]), ("c", [2, 11])]
    assert max(loaded) <= 6
    assert source.exists() == yearly


def test_null_prefix_suffix_yearly(tmp_path):
    proc = Processor()
    proc.get_optimal_cores = lambda _: 1
    (tmp_path / "scratch").mkdir()
    grid = xr.Dataset({"v": ("time", [1.0])}, coords={"time": pd.date_range("2000-01-01", periods=1)})
    proc.split_year(grid, str(tmp_path), None, None, 2000, 2000, "sim")
    assert (tmp_path / "scratch/sim_2000.nc").exists()


@pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0])
def test_large_weight_route_bypasses_dense_matrices(monkeypatch, threshold):
    source = xr.Dataset(
        {"v": (("lat", "lon"), np.arange(24, dtype=np.float32).reshape(4, 6))},
        coords={"lat": [-60, -20, 20, 60], "lon": np.arange(6)},
    )
    source.v.values[1, 1] = np.nan
    target = xr.Dataset(coords={"lat": [-65, 0, 65], "lon": [-2, 0, 2, 4, 6]})
    expected = source.regrid.conservative(target, nan_threshold=threshold)
    monkeypatch.setattr(conservative, "_SPARSE_WEIGHT_ELEMENTS", 20, raising=False)
    monkeypatch.setattr(conservative, "get_weights", lambda *a, **kw: pytest.fail("built a dense weight array"))
    actual = source.regrid.conservative(target, nan_threshold=threshold)
    xr.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("sparse", [True, False])
def test_nonintegral_edge_uses_covered_area(monkeypatch, sparse):
    if sparse:
        monkeypatch.setattr(conservative, "_SPARSE_WEIGHT_ELEMENTS", 1)
    proc = Processor()
    proc.item = "Inundation_Area"
    source = xr.Dataset(
        {"q": (("lat", "lon"), np.ones((20, 2)))}, coords={"lat": np.arange(-9.5, 10), "lon": [0.5, 1.5]}
    )
    result = proc.remap_data(source)
    assert result.sizes == {"lat": 67, "lon": 7}
    assert 0 < float(result.regrid_coverage_fraction[-1, -1]) < 1
    np.testing.assert_allclose(result.q.sum(), source.q.sum(), rtol=1e-12)


def test_sparse_threshold_falls_back_and_keeps_dask_lazy(monkeypatch):
    source = xr.Dataset(
        {"v": (("lat", "lon"), np.arange(24, dtype=np.float32).reshape(4, 6))},
        coords={"lat": [-60, -20, 20, 60], "lon": np.arange(6)},
    )
    target = xr.Dataset(coords={"lat": [-65, 0, 65], "lon": [-2, 0, 2, 4, 6]})
    expected = source.regrid.conservative(target)
    monkeypatch.setattr(conservative, "_SPARSE_WEIGHT_ELEMENTS", 30)
    calls = []

    def fail(*args):
        calls.append(True)
        raise ImportError("CSR unavailable")

    monkeypatch.setattr(conservative, "_regrid_sparse", fail)
    xr.testing.assert_allclose(source.regrid.conservative(target), expected)
    chunked = source.chunk({"lat": 2}).regrid.conservative(target)
    assert chunked.v.chunks is not None
    xr.testing.assert_allclose(chunked.compute(), expected)
    assert calls == [True]


def test_point_midpoint_matches_nearest_xarray_selection():
    proc = Processor()
    proc.station_list = pd.DataFrame({"ref_lat": [0.5], "ref_lon": [1.5]})
    ds = xr.Dataset({"q": (("lat", "lon"), np.arange(4).reshape(2, 2))}, coords={"lat": [0, 1], "lon": [1, 2]})
    points, _ = proc._subset_grid_for_station_extraction(ds, "sim")
    assert points.q.item() == ds.q.sel(lat=0.5, lon=1.5, method="nearest").item()


@pytest.mark.parametrize("backend", ["dense", "sparse", "dask"])
@pytest.mark.parametrize("skipna", [True, False])
def test_conservative_float32_rounds_only_after_accumulation(monkeypatch, backend, skipna):
    # Small temperature differences can be lost in a float32 weighted sum.
    source = xr.DataArray(
        np.random.default_rng(42).uniform(265, 305, (3, 9, 11)).astype("f4"),
        coords={
            "time": np.arange(3),
            "lat": np.arange(9, dtype="f4") * 0.935 + 26,
            "lon": np.arange(11) * 0.9375 + 101,
        },
        dims=("time", "lat", "lon"),
    )
    source[1, 2, 3] = np.nan
    target = xr.Dataset(coords={"lat": [27, 29, 31, 33], "lon": [103, 105, 107, 109]})
    precise = source.astype("f8").assign_coords(lat=source.lat.astype("f8"))
    expected = precise.regrid.conservative(target, skipna=skipna).astype("f4")
    monkeypatch.setattr(conservative, "_SPARSE_WEIGHT_ELEMENTS", 1 if backend == "sparse" else 10**6)
    if backend == "dask":
        source = source.chunk({"lat": 3, "lon": 4})
    result = source.regrid.conservative(target, skipna=skipna)
    assert result.dtype == np.float32
    assert (result.chunks is not None) == (backend == "dask")
    np.testing.assert_array_equal(result.values, expected.values)


@pytest.mark.parametrize("sparse", [True, False])
def test_eager_float32_batches_preserve_partial_coverage_and_time(monkeypatch, sparse):
    source = xr.DataArray(
        np.arange(80, dtype="f4").reshape(4, 5, 4),
        dims=("lat", "time", "lon"),
        coords={"lat": np.arange(4), "time": np.arange(5), "lon": np.arange(4)},
    )
    source[0, 0, 0] = np.nan
    target = xr.Dataset(coords={"lat": [0.5, 2.5], "lon": [0.5, 2.5]})
    expected = source.regrid.conservative(target)
    monkeypatch.setattr(conservative, "_MAX_EAGER_VALUES", 32)
    monkeypatch.setattr(conservative, "_SPARSE_WEIGHT_ELEMENTS", 1 if sparse else 10**6)
    sizes = []
    original = conservative._coverage_mask

    def record(da, dims):
        sizes.append(da.sizes["time"])
        return original(da, dims)

    monkeypatch.setattr(conservative, "_coverage_mask", record)
    xr.testing.assert_identical(source.regrid.conservative(target), expected)
    assert sizes == [2, 2, 1]


@pytest.mark.parametrize("backend", ["sparse", "dense", "dask"])
def test_strict_coverage_accepts_fully_valid_float32_cells(monkeypatch, backend):
    monkeypatch.setattr(conservative, "_SPARSE_WEIGHT_ELEMENTS", 1 if backend == "sparse" else 10**6)
    # Each 1-degree target cell covers 144 source columns of 25 arcseconds.
    lon = (np.arange(288) + 0.5) / 144
    source = xr.Dataset(
        {"q": (("lat", "lon"), np.ones((2, len(lon)), dtype="f4"))},
        coords={"lat": [1.5, 0.5], "lon": lon},
    )
    source.q[0, 0] = np.nan
    if backend == "dask":
        source = source.chunk({"lon": 72})
    target = xr.Dataset(coords={"lat": [1.5, 0.5], "lon": [0.5, 1.5]})
    result = source.regrid.conservative(target, nan_threshold=0).q
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, [[np.nan, 1], [1, 1]], rtol=5e-6)


@pytest.mark.parametrize("backend", ["sparse", "dense", "dask"])
def test_half_coverage_includes_exact_boundary_but_excludes_missing_neighbor(monkeypatch, backend):
    monkeypatch.setattr(conservative, "_SPARSE_WEIGHT_ELEMENTS", 1 if backend == "sparse" else 10**6)
    source = xr.Dataset(
        {"q": (("lat", "lon"), np.ones((2, 100), dtype="f4"))},
        coords={"lat": [0, 1], "lon": (np.arange(100) + 0.5) / 50},
    )
    source.q[0, :25] = np.nan
    source.q[1, :26] = np.nan
    if backend == "dask":
        source = source.chunk({"lon": 25})
    target = xr.Dataset(coords={"lat": [0, 1], "lon": [0.5, 1.5]})
    result = source.regrid.conservative(target, nan_threshold=0.5).q
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, [[1, 1], [np.nan, 1]], rtol=1e-6)


@pytest.mark.parametrize("tolerance", [0.5, 1.0])
@pytest.mark.parametrize("longitude", [180.0, -180.0, -180.1, 180.1])
def test_dateline_batched_sampling_matches_single_point(longitude, tolerance):
    proc = Processor()
    proc.compare_grid_res = 1.0
    proc.station_snap_tolerance = tolerance
    proc.station_list = pd.DataFrame({"ID": ["x"], "ref_lat": [0.0], "ref_lon": [longitude]})
    grid = xr.Dataset(
        {"q": (("lat", "lon"), np.arange(360).reshape(1, 360))},
        coords={"lat": [0.0], "lon": np.arange(360) - 179.5},
    )
    point = proc.extract_single_station_data(grid, proc.station_list.iloc[0], "sim")
    batch, _ = proc._subset_grid_for_station_extraction(grid, "sim")
    assert point.lon.item() == (179.5 if longitude in (180.0, -180.1) else -179.5)
    assert batch.q.item() == point.q.item()
