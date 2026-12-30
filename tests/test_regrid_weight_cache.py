import numpy as np
import pytest


def test_conservative_regrid_reuses_weight_matrices(monkeypatch):
    from openbench.data.regrid.methods import conservative

    conservative.clear_weight_cache()
    calls = []
    original_overlap = conservative.utils.overlap

    def counting_overlap(source_intervals, target_intervals):
        calls.append((len(source_intervals), len(target_intervals)))
        return original_overlap(source_intervals, target_intervals)

    monkeypatch.setattr(conservative.utils, "overlap", counting_overlap)

    source = np.array([0.0, 1.0, 2.0])
    target = np.array([0.0, 0.5, 1.0, 1.5, 2.0])

    first = conservative.get_weights(source, target)
    second = conservative.get_weights(source.copy(), target.copy())

    assert first is second
    assert calls == [(3, 5)]
    assert first.flags.writeable is False
    np.testing.assert_allclose(first.sum(axis=0), np.ones(target.size))


def test_conservative_regrid_weight_cache_can_be_disabled(monkeypatch):
    from openbench.data.regrid.methods import conservative

    conservative.clear_weight_cache()
    monkeypatch.setattr(conservative, "_WEIGHTS_CACHE_MAXSIZE", 0)
    calls = []
    original_overlap = conservative.utils.overlap

    def counting_overlap(source_intervals, target_intervals):
        calls.append((len(source_intervals), len(target_intervals)))
        return original_overlap(source_intervals, target_intervals)

    monkeypatch.setattr(conservative.utils, "overlap", counting_overlap)

    source = np.array([0.0, 1.0, 2.0])
    target = np.array([0.0, 1.0, 2.0])

    conservative.get_weights(source, target)
    conservative.get_weights(source, target)

    assert calls == [(3, 3), (3, 3)]


def test_conservative_regrid_weight_cache_persists_to_disk(tmp_path, monkeypatch):
    from openbench.data.regrid.methods import conservative

    monkeypatch.setattr(conservative, "_WEIGHTS_DISK_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(conservative, "_WEIGHTS_CACHE_MAXSIZE", 0)
    conservative.clear_weight_cache(clear_disk=True)

    source = np.array([0.0, 1.0, 2.0])
    target = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    first = conservative.get_weights(source, target)
    assert list(tmp_path.glob("weights-*.npz"))

    def fail_overlap(*_args):  # pragma: no cover - should load from disk instead
        raise AssertionError("disk cache should avoid recomputing overlap")

    monkeypatch.setattr(conservative.utils, "overlap", fail_overlap)
    conservative.clear_weight_cache()
    second = conservative.get_weights(source.copy(), target.copy())

    np.testing.assert_allclose(second, first)
    assert second.flags.writeable is False


def test_spherical_correction_reuses_latitude_weight_cache(monkeypatch):
    import xarray as xr

    from openbench.data.regrid.methods import conservative

    conservative.clear_weight_cache()
    calls = []
    original_lat_weight = conservative.lat_weight

    def counting_lat_weight(latitude, latitude_res):
        calls.append((tuple(latitude), latitude_res))
        return original_lat_weight(latitude, latitude_res)

    monkeypatch.setattr(conservative, "lat_weight", counting_lat_weight)
    weights = xr.DataArray(
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        dims=["lat", "target_lat"],
        coords={"lat": np.array([-0.5, 0.5]), "target_lat": np.array([-0.5, 0.5])},
    )

    first = conservative.apply_spherical_correction(weights, "lat")
    second = conservative.apply_spherical_correction(weights.copy(), "lat")

    assert len(calls) == 1
    np.testing.assert_allclose(second.values, first.values)


def test_latitude_correction_uses_nonuniform_cell_bounds_and_keeps_poles_finite():
    from openbench.data.regrid.methods import conservative

    latitude = np.array([0.0, 30.0, 80.0, 90.0])
    weights = conservative.lat_weight(latitude, np.median(np.diff(latitude)))
    bounds = np.array([-15.0, 15.0, 55.0, 85.0, 90.0])
    widths = np.radians(np.diff(bounds))
    expected = np.diff(np.sin(np.radians(bounds))) / widths

    np.testing.assert_allclose(weights, expected)
    assert np.isfinite(weights).all()
    assert weights[-1] > 0


def test_spherical_correction_handles_single_latitude_without_warning():
    import warnings

    import xarray as xr

    from openbench.data.regrid.methods import conservative

    weights = xr.DataArray(
        np.array([[1.0]]),
        dims=["lat", "target_lat"],
        coords={"lat": [90.0], "target_lat": [90.0]},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        corrected = conservative.apply_spherical_correction(weights, "lat")

    np.testing.assert_allclose(corrected.values, [[1.0]])


def test_conservative_regrid_disk_cache_prunes_by_ttl(tmp_path, monkeypatch):
    from openbench.data.regrid.methods import conservative

    old_file = tmp_path / "weights-old.npz"
    new_file = tmp_path / "weights-new.npz"
    old_file.write_bytes(b"old")
    new_file.write_bytes(b"new")
    import os

    os.utime(old_file, (0.0, 0.0))
    os.utime(new_file, (999.0, 999.0))

    summary = conservative.prune_weight_disk_cache(str(tmp_path), ttl_seconds=10.0, now=1000.0)

    assert not old_file.exists()
    assert new_file.exists()
    assert summary["removed_files"] == 1


def test_conservative_regrid_disk_cache_prunes_by_size(tmp_path):
    from openbench.data.regrid.methods import conservative

    old_file = tmp_path / "weights-old.npz"
    new_file = tmp_path / "weights-new.npz"
    old_file.write_bytes(b"0" * 10)
    new_file.write_bytes(b"1" * 10)
    old_mtime = 100.0
    new_mtime = 200.0
    import os

    os.utime(old_file, (old_mtime, old_mtime))
    os.utime(new_file, (new_mtime, new_mtime))

    summary = conservative.prune_weight_disk_cache(str(tmp_path), max_bytes=10, ttl_seconds=None)

    assert not old_file.exists()
    assert new_file.exists()
    assert summary["files"] == 1
    assert summary["bytes"] == 10
    assert summary["removed_files"] == 1


def test_clear_weight_cache_accepts_explicit_disk_cache_dir(tmp_path):
    from openbench.data.regrid.methods import conservative

    (tmp_path / "weights-a.npz").write_bytes(b"data")
    (tmp_path / "other.npz").write_bytes(b"keep")

    conservative.clear_weight_cache(clear_disk=True, cache_dir=str(tmp_path))

    assert not (tmp_path / "weights-a.npz").exists()
    assert (tmp_path / "other.npz").exists()


def test_regrid_validate_input_respects_custom_time_dim():
    import xarray as xr

    from openbench.data.regrid.regrid import validate_input

    data = xr.DataArray(
        np.ones((2, 2, 2)),
        dims=("t", "lat", "lon"),
        coords={"t": [0, 1], "lat": [0, 1], "lon": [10, 11]},
    )
    target = xr.Dataset(coords={"t": [0, 1], "lat": [0, 1], "lon": [10, 11]})

    result = validate_input(data, target, "t")

    assert "t" not in result.coords


def test_conservative_regrid_skipna_is_intensive_not_extensive_total():
    """Missing cells are renormalized for mean fields; totals need caller policy."""
    import xarray as xr

    import openbench.data.regrid  # noqa: F401  register accessor

    source = xr.Dataset({"flux": ("x", [1.0, np.nan])}, coords={"x": [0.5, 1.5]})
    target = xr.Dataset(coords={"x": [1.0, 3.0]})

    default_result = source.regrid.conservative(target, latitude_coord=None, time_dim=None, nan_threshold=1.0)
    strict_result = source.regrid.conservative(target, latitude_coord=None, time_dim=None, nan_threshold=0.0)

    assert float(default_result["flux"].isel(x=0).item()) == 1.0
    assert np.isnan(float(strict_result["flux"].isel(x=0).item()))


def test_normalize_overlap_keeps_zero_overlap_columns_zero():
    from openbench.data.regrid import utils

    weights = utils.normalize_overlap(np.array([[0.0, 1.0], [0.0, 1.0]]))

    np.testing.assert_allclose(weights[:, 0], [0.0, 0.0])
    np.testing.assert_allclose(weights[:, 1], [0.5, 0.5])


def test_conservative_regrid_masks_targets_with_no_actual_overlap(monkeypatch):
    import xarray as xr

    from openbench.data.regrid.methods import conservative

    source = xr.Dataset({"v": ("x", [10.0, 20.0])}, coords={"x": [0.0, 1.0]})
    target_coord = xr.DataArray([0.0], dims=["x"], coords={"x": [0.0]})

    def no_overlap_weights(_source_coords, _target_coords):
        return np.zeros((2, 1), dtype=float)

    monkeypatch.setattr(conservative, "get_weights", no_overlap_weights)

    result = conservative.conservative_regrid_dataset(
        source,
        coords={"x": target_coord},
        latitude_coord=None,
        skipna=False,
        nan_threshold=1.0,
        output_chunks=None,
        time_dim=None,
    )

    assert np.isnan(float(result["v"].item()))


def test_format_lon_handles_read_only_padded_coordinate_values(monkeypatch):
    """Global-lon padding must not mutate xarray's coordinate view in-place."""
    import xarray as xr

    from openbench.data.regrid.utils import format_lon

    lon = np.arange(0.5, 360.0, 1.0)
    data = xr.Dataset({"v": ("lon", np.arange(lon.size, dtype=float))}, coords={"lon": lon})
    target = xr.Dataset(coords={"lon": np.arange(-179.5, 180.0, 1.0)})

    original_pad = xr.Dataset.pad

    padded_lons = []

    def readonly_pad_with_capture(self, *args, **kwargs):
        padded = original_pad(self, *args, **kwargs)
        padded_lon = padded["lon"].values
        padded_lon.flags.writeable = False
        padded_lons.append(padded_lon)
        return padded

    monkeypatch.setattr(xr.Dataset, "pad", readonly_pad_with_capture)
    result = format_lon(data, target, {"lon": "lon"})

    # The portable contract is that format_lon does not mutate xarray's
    # read-only padded coordinate view in place.  Some xarray/pandas versions
    # expose dimension-coordinate index values as read-only after assignment,
    # so do not assert the returned index buffer's private writeability flag.
    assert padded_lons and not padded_lons[0].flags.writeable
    assert not np.shares_memory(result["lon"].values, padded_lons[0])
    assert result.sizes["lon"] == 362
    assert result["lon"].values[0] == -180.5
    assert result["lon"].values[-1] == 180.5


def test_regridding_grid_includes_binary_decimal_endpoint():
    from openbench.data.regrid import Grid

    grid = Grid(north=89.9, south=-89.9, west=0.1, east=359.9, resolution_lat=0.2, resolution_lon=0.2)
    ds = grid.create_regridding_dataset()

    assert ds.sizes["lat"] == 900
    assert ds.sizes["lon"] == 1800
    np.testing.assert_allclose(ds["lat"].values[[0, -1]], [-89.9, 89.9])
    np.testing.assert_allclose(ds["lon"].values[[0, -1]], [0.1, 359.9])


def test_latitude_weights_use_actual_spherical_overlap():
    from openbench.data.regrid.methods import conservative

    source = np.array([-60.0, 0.0, 60.0])
    target = np.array([-30.0, 30.0])
    weights = conservative.get_weights(source, target, spherical=True)

    # Target -30 spans [-60, 0] and source cells are [-90,-30], [-30,30], [30,90].
    south_overlap = np.sin(np.radians(-30.0)) - np.sin(np.radians(-60.0))
    equator_overlap = np.sin(np.radians(0.0)) - np.sin(np.radians(-30.0))
    expected_first = np.array([south_overlap, equator_overlap, 0.0]) / (south_overlap + equator_overlap)
    np.testing.assert_allclose(weights[:, 0], expected_first)
    np.testing.assert_allclose(weights.sum(axis=0), np.ones(target.size))


def test_overlap_matches_dense_reference():
    import pandas as pd

    from openbench.data.regrid import utils

    source = pd.IntervalIndex.from_tuples([(-3.0, -1.0), (-1.0, 2.0), (2.0, 5.0)])
    target = pd.IntervalIndex.from_tuples([(-2.0, 0.0), (0.0, 4.0)])
    expected = np.maximum(
        np.minimum(source.right.to_numpy(), target.right.to_numpy()[:, None])
        - np.maximum(source.left.to_numpy(), target.left.to_numpy()[:, None]),
        0,
    ).T

    np.testing.assert_allclose(utils.overlap(source, target), expected)


def _global_cells(resolution, values=None, lat=None):
    import xarray as xr

    lat = np.arange(-90 + resolution / 2, 90, resolution) if lat is None else lat
    lon = np.arange(-180 + resolution / 2, 180, resolution)
    if values is None:
        values = np.random.default_rng(0).random((lat.size, lon.size))
    return xr.Dataset({"v": (("lat", "lon"), values)}, coords={"lat": lat, "lon": lon})


def test_conservative_same_global_grid_is_identity_at_poles():
    import openbench.data.regrid  # noqa: F401  register accessor

    source = _global_cells(1.0)
    source["v"][::7, ::5] = np.nan

    result = source.regrid.conservative(source[["lat", "lon"]], time_dim=None, nan_threshold=0)

    # Cells already end at +-90; a zonal-mean pole row must not be blended in.
    np.testing.assert_allclose(result["v"].values, source["v"].values, rtol=1e-12, equal_nan=True)


def test_conservative_refinement_keeps_polar_cell_values():
    import openbench.data.regrid  # noqa: F401  register accessor

    source = _global_cells(2.0)
    target = _global_cells(1.0)[["lat", "lon"]]

    result = source.regrid.conservative(target, time_dim=None)

    # Each 1-degree polar cell lies inside one 2-degree source cell.
    np.testing.assert_allclose(result["v"].values[[0, -1], ::2], source["v"].values[[0, -1]], rtol=1e-12)


def test_conservative_pole_pad_covers_only_the_missing_cap():
    from openbench.data.regrid import utils

    # 1.7-degree spacing from +-88.4 puts the outer cell edges at +-89.25.
    source = _global_cells(2.0, lat=np.linspace(-88.4, 88.4, 105))
    target = _global_cells(1.0)[["lat", "lon"]]

    padded = utils.format_for_regrid(source, target, cell_bounds=True)

    lat = padded["lat"].values
    np.testing.assert_allclose(lat[[0, -1]], [-90.1, 90.1])
    edges = utils.to_intervalindex(lat)
    np.testing.assert_allclose([edges[1].left, edges[-2].right], [-89.25, 89.25])
    zonal_means = source["v"].values[[0, -1]].mean(axis=1)
    np.testing.assert_allclose(padded["v"].values[[0, -1]], np.repeat(zonal_means[:, None], padded.sizes["lon"], 1))


def test_interpolation_pole_padding_still_adds_pole_values():
    from openbench.data.regrid import utils

    source = _global_cells(1.0)
    padded = utils.format_for_regrid(source, source[["lat", "lon"]])

    np.testing.assert_allclose(padded["lat"].values[[0, -1]], [-90.0, 90.0])


@pytest.mark.parametrize("axis", ["lat", "lon"])
@pytest.mark.parametrize("method", ["linear", "nearest", "cubic", "conservative"])
def test_single_axis_regrid_preserves_other_descending_axis(axis, method):
    import xarray as xr

    import openbench.data.regrid  # noqa: F401  register accessor

    coords = xr.Dataset(coords={"lat": [4, 3, 2, 1, 0], "lon": [4, 3, 2, 1, 0]})
    source = 10.0 * coords.lat + coords.lon
    target = xr.Dataset(coords={axis: np.arange(3.25, 0.5, -0.5)})
    result = getattr(source.regrid, method)(target)

    # Each half-width target cell is entirely inside its nearest source cell.
    grid = coords.assign_coords({axis: target[axis]})
    expected = 10.0 * grid.lat + grid.lon
    if method in ("nearest", "conservative"):
        expected = source.sel({axis: target[axis]}, method="nearest").assign_coords({axis: target[axis]})
    xr.testing.assert_allclose(result, expected)


def test_single_axis_conservative_still_requires_cell_bounds_for_single_target():
    import xarray as xr

    import openbench.data.regrid  # noqa: F401  register accessor

    source = _global_cells(30.0)
    with pytest.raises(ValueError, match="explicit cell bounds"):
        source.regrid.conservative(xr.Dataset(coords={"lon": [0.0]}))


def test_conservative_regrid_preserves_single_identical_cell():
    import xarray as xr

    import openbench.data.regrid  # noqa: F401  register accessor

    source = xr.Dataset({"v": (("lat", "lon"), [[7.0]])}, coords={"lat": [0.0], "lon": [0.0]})
    target = xr.Dataset(coords={"lat": [0.0], "lon": [0.0]})

    result = source.regrid.conservative(target, latitude_coord="lat", time_dim=None)

    assert float(result["v"].item()) == 7.0


def test_conservative_regrid_rejects_nonidentical_single_points():
    from openbench.data.regrid.methods import conservative

    with pytest.raises(ValueError, match="cannot infer finite cell bounds"):
        conservative.get_weights(np.array([0.0]), np.array([1.0]))


@pytest.mark.parametrize(
    ("source", "target"),
    [([0.0], [-1.0, 1.0]), ([-1.0, 1.0], [0.0])],
)
def test_conservative_regrid_rejects_one_sided_single_points(source, target):
    from openbench.data.regrid.methods import conservative

    with pytest.raises(ValueError, match="explicit cell bounds"):
        conservative.get_weights(np.asarray(source), np.asarray(target))


def test_weight_disk_cache_rejects_missing_schema_version(tmp_path, monkeypatch):
    from openbench.data.regrid.methods import conservative

    monkeypatch.setattr(conservative, "_WEIGHTS_DISK_CACHE_DIR", str(tmp_path))
    conservative.clear_weight_cache(clear_disk=True)
    source = np.array([0.0, 1.0])
    target = np.array([0.0, 1.0])
    key = (
        conservative.REGRID_WEIGHT_SCHEMA_VERSION,
        "linear",
        conservative._coord_cache_token(source),
        conservative._coord_cache_token(target),
    )
    path = conservative._weights_disk_cache_path(key)
    assert path is not None
    np.savez_compressed(path, weights=np.ones((2, 2)))

    assert conservative._load_weights_from_disk(key) is None


def _cached_source(weights):
    if weights is None:
        return None
    assert weights.S.item() == 1.0
    return weights.encoding["source"]


def test_xesmf_weight_cache_reuses_existing_file(tmp_path, monkeypatch):
    import xarray as xr

    from openbench.data.regrid import xesmf_cache

    monkeypatch.setattr(xesmf_cache, "_versions", lambda: {"xesmf": "test", "ESMF": "test", "esmpy": None})
    calls = []

    class FakeRegridder:
        def __init__(self, _source, _target, method, *, unmapped_to_nan, periodic=False, weights=None):
            assert unmapped_to_nan is True
            calls.append({"method": method, "periodic": periodic, "weights": _cached_source(weights)})
            self.weights = weights

        def to_netcdf(self, filename):
            assert self.weights is None
            xr.Dataset({"S": ("n_s", [1.0])}).to_netcdf(filename)

    xe = type("FakeXe", (), {"Regridder": FakeRegridder})
    source = xr.Dataset(coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0]})
    target = xr.Dataset(coords={"lat": [0.0, 0.5, 1.0], "lon": [10.0, 10.5, 11.0]})

    xesmf_cache.cached_regridder(xe, source, target, "conservative", cache_dir=tmp_path, periodic=False)
    files = list(tmp_path.glob("xesmf-weights-*.nc"))
    assert len(files) == 1

    xesmf_cache.cached_regridder(xe, source.copy(), target.copy(), "conservative", cache_dir=tmp_path, periodic=False)

    assert calls == [
        {"method": "conservative", "periodic": False, "weights": None},
        {"method": "conservative", "periodic": False, "weights": str(files[0])},
    ]


def test_xesmf_weight_cache_key_includes_mask_bounds_method_and_versions(tmp_path, monkeypatch):
    import xarray as xr

    from openbench.data.regrid import xesmf_cache

    monkeypatch.setattr(xesmf_cache, "_versions", lambda: {"xesmf": "1", "ESMF": "1", "esmpy": None})
    source = xr.Dataset(
        {
            "lat_vertices": ("lat_vertices", [-0.5, 0.5, 1.5]),
            "lon_vertices": ("lon_vertices", [9.5, 10.5, 11.5]),
            "mask": (("lat", "lon"), [[1, 1], [1, 0]]),
        },
        coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0]},
    )
    source["lat"].attrs["bounds"] = "lat_vertices"
    source["lon"].attrs["bounds"] = "lon_vertices"
    target = xr.Dataset(coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0]})

    base = xesmf_cache._cache_path(source, target, "conservative", cache_dir=tmp_path, periodic=False)
    with monkeypatch.context() as old:
        old.setattr(xesmf_cache, "XESMF_WEIGHT_SCHEMA_VERSION", 1)
        assert xesmf_cache._cache_path(source, target, "conservative", cache_dir=tmp_path, periodic=False) != base
    mask = source["mask"].to_numpy().copy()
    mask[0, 0] = 0
    changed_mask = source.assign(mask=(source["mask"].dims, mask))
    bounds = source["lat_vertices"].to_numpy().copy()
    bounds[0] = -1.0
    changed_bounds = source.assign_coords(lat_vertices=("lat_vertices", bounds))

    assert xesmf_cache._cache_path(changed_mask, target, "conservative", cache_dir=tmp_path, periodic=False) != base
    assert xesmf_cache._cache_path(changed_bounds, target, "conservative", cache_dir=tmp_path, periodic=False) != base
    assert xesmf_cache._cache_path(source, target, "bilinear", cache_dir=tmp_path, periodic=False) != base
    monkeypatch.setattr(xesmf_cache, "_versions", lambda: {"xesmf": "2", "ESMF": "1", "esmpy": None})
    assert xesmf_cache._cache_path(source, target, "conservative", cache_dir=tmp_path, periodic=False) != base


def test_xesmf_weight_cache_key_recognizes_cf_units(tmp_path, monkeypatch):
    import xarray as xr

    from openbench.data.regrid import xesmf_cache

    monkeypatch.setattr(xesmf_cache, "_versions", lambda: {"xesmf": "1", "ESMF": "1", "esmpy": None})
    source = xr.Dataset(
        coords={
            "xc": (("y", "x"), [[10.0, 11.0], [10.0, 11.0]], {"units": "degrees_east"}),
            "yc": (("y", "x"), [[0.0, 0.0], [1.0, 1.0]], {"units": "degrees_north"}),
        }
    )
    xc = source["xc"].to_numpy().copy()
    xc[0, 0] = 9.0
    changed = source.assign_coords(xc=source["xc"].copy(data=xc))

    assert xesmf_cache._cache_path(
        source, source, "conservative", cache_dir=tmp_path, periodic=False
    ) != xesmf_cache._cache_path(changed, source, "conservative", cache_dir=tmp_path, periodic=False)


def test_xesmf_keeps_real_zeros_and_partial_coverage_on_cache_hit(tmp_path, monkeypatch):
    import xarray as xr

    from openbench.data._processing_grid_regrid import GridRegridMixin

    pytest.importorskip("xesmf")
    monkeypatch.setenv("OPENBENCH_XESMF_WEIGHT_CACHE_DIR", str(tmp_path))
    values = np.full((11, 11), 10.0)
    values[:, :2] = 0
    source = xr.Dataset(
        {"q": (("lat", "lon"), values)},
        coords={"lat": np.arange(20.0, 31.0), "lon": np.arange(90.0, 101.0)},
    )
    target = xr.Dataset(coords={"lat": [20.5, 22.5, 24.5], "lon": np.arange(88.5, 104.0, 2)})
    # The 100.5° cell is only half covered. Renormalizing its weights would give 10.
    expected = [np.nan, 0, 10, 10, 10, 10, 5, np.nan]
    for _ in range(2):
        result = GridRegridMixin().remap_xesmf(source, target)
        np.testing.assert_allclose(result.q.isel(lat=0), expected, atol=1e-12)


def test_processing_xesmf_uses_case_weight_cache(tmp_path, monkeypatch):
    import sys
    import types

    import xarray as xr

    from openbench.data._processing_grid_regrid import GridRegridMixin
    from openbench.data.regrid import xesmf_cache

    monkeypatch.setattr(xesmf_cache, "_versions", lambda: {"xesmf": "test", "ESMF": "test", "esmpy": None})
    calls = []

    class FakeRegridder:
        def __init__(self, _source, _target, _method, *, unmapped_to_nan, periodic=False, weights=None):
            assert unmapped_to_nan is True
            calls.append((periodic, _cached_source(weights)))
            self.weights = weights

        def to_netcdf(self, filename):
            xr.Dataset({"S": ("n_s", [1.0])}).to_netcdf(filename)

        def __call__(self, data):
            return data

    class Processor(GridRegridMixin):
        casedir = str(tmp_path)

    monkeypatch.setitem(sys.modules, "xesmf", types.SimpleNamespace(Regridder=FakeRegridder))
    data = xr.Dataset(
        {"value": (("lat", "lon"), [[1.0, 2.0], [3.0, 4.0]])},
        coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0]},
    )
    target = xr.Dataset(coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0]})

    Processor().remap_xesmf(data, target)
    Processor().remap_xesmf(data, target)

    files = list((tmp_path / "scratch" / "xesmf_weights").glob("xesmf-weights-*.nc"))
    assert len(files) == 1
    assert calls == [(False, None), (False, str(files[0]))]


def test_xesmf_weight_cache_ignores_legacy_conservative_env(tmp_path, monkeypatch):
    from openbench.data.regrid.xesmf_cache import default_weight_cache_dir

    monkeypatch.delenv("OPENBENCH_XESMF_WEIGHT_CACHE_DIR", raising=False)
    monkeypatch.setenv("OPENBENCH_REGRID_WEIGHT_CACHE_DIR", str(tmp_path / "legacy"))

    assert default_weight_cache_dir() is None


def test_convert_to_wgs84_xesmf_accepts_explicit_cache_dir(tmp_path, monkeypatch):
    import sys
    import types

    import xarray as xr

    from openbench.data.regrid import xesmf_cache
    from openbench.data.regrid.regrid_wgs84 import convert_to_wgs84_xesmf

    monkeypatch.setattr(xesmf_cache, "_versions", lambda: {"xesmf": "test", "ESMF": "test", "esmpy": None})
    calls = []

    class FakeRegridder:
        def __init__(self, _source, target_grid, _method, *, unmapped_to_nan, periodic=False, weights=None):
            assert unmapped_to_nan is True
            calls.append((periodic, _cached_source(weights)))
            self.target_grid = target_grid
            self.weights = weights

        def to_netcdf(self, filename):
            xr.Dataset({"S": ("n_s", [1.0])}).to_netcdf(filename)

        def __call__(self, _data):
            return xr.DataArray(
                np.zeros((self.target_grid.sizes["lat"], self.target_grid.sizes["lon"])),
                dims=("lat", "lon"),
            )

    monkeypatch.setitem(sys.modules, "xesmf", types.SimpleNamespace(Regridder=FakeRegridder))
    ds = xr.Dataset(
        {"flux": (("y", "x"), np.ones((2, 2)))},
        coords={
            "lat": (("y", "x"), np.array([[0.0, 0.0], [1.0, 1.0]])),
            "lon": (("y", "x"), np.array([[10.0, 11.0], [10.0, 11.0]])),
        },
    )

    convert_to_wgs84_xesmf(ds, resolution=1.0, cache_dir=str(tmp_path))
    convert_to_wgs84_xesmf(ds, resolution=1.0, cache_dir=str(tmp_path))

    files = list(tmp_path.glob("xesmf-weights-*.nc"))
    assert len(files) == 1
    assert calls == [(False, None), (False, str(files[0]))]


def test_core_curvilinear_preprocess_passes_case_local_xesmf_cache(tmp_path, monkeypatch):
    import sys

    import xarray as xr

    from openbench.data._processing_grid_regrid import GridRegridMixin

    seen = []

    def fake_regridder(xe, data, target, method, *, cache_dir, periodic):
        seen.append((method, cache_dir))
        return lambda field: target

    class Processor(GridRegridMixin):
        casedir = str(tmp_path)
        compare_grid_res = 1.0
        min_lat, max_lat = 0, 2
        min_lon, max_lon = 10, 12
        regrid_backend = "xesmf_conservative"

    monkeypatch.setitem(sys.modules, "xesmf", object())
    monkeypatch.setattr("openbench.data.regrid.xesmf_cache.cached_regridder", fake_regridder)
    data = xr.Dataset(
        {"flux": (("y", "x"), np.ones((2, 2)))},
        coords={
            "lat": (("y", "x"), np.array([[0.0, 0.0], [1.0, 1.0]])),
            "lon": (("y", "x"), np.array([[10.0, 11.0], [10.0, 11.0]])),
        },
    )

    remapped = Processor().remap_data(data)
    np.testing.assert_array_equal(remapped.lat, [0.5, 1.5])
    assert seen == [("conservative", str(tmp_path / "scratch" / "xesmf_weights"))]


def test_statistics_xesmf_uses_output_dir_weight_cache(tmp_path, monkeypatch):
    import sys
    import types

    import xarray as xr

    from openbench.core.statistics.Mod_Statistics import BasicProcessing
    from openbench.data.regrid import xesmf_cache

    monkeypatch.setattr(xesmf_cache, "_versions", lambda: {"xesmf": "test", "ESMF": "test", "esmpy": None})
    calls = []

    class FakeRegridder:
        def __init__(self, _source, _target, _method, *, unmapped_to_nan, periodic=False, weights=None):
            assert unmapped_to_nan is True
            calls.append((periodic, _cached_source(weights)))
            self.weights = weights

        def to_netcdf(self, filename):
            xr.Dataset({"S": ("n_s", [1.0])}).to_netcdf(filename)

        def __call__(self, data):
            return data

    monkeypatch.setitem(sys.modules, "xesmf", types.SimpleNamespace(Regridder=FakeRegridder))
    processor = object.__new__(BasicProcessing)
    processor.output_dir = str(tmp_path / "out")
    data = xr.Dataset(
        {"value": (("lat", "lon"), [[1.0, 2.0], [3.0, 4.0]])},
        coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0]},
    )
    target = xr.Dataset(coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0]})

    data["other"] = data.value + 5
    result = processor.remap_xesmf(data, target)
    assert set(result.data_vars) == {"value", "other"}
    assert result.other.dtype == np.float32
    xr.testing.assert_allclose(result, data)
    field = processor.remap_xesmf(data.value, target)
    assert field.dtype == np.float32
    xr.testing.assert_allclose(field, data.value)

    files = list((tmp_path / "out" / "xesmf_weights").glob("xesmf-weights-*.nc"))
    assert len(files) == 1
    assert calls == [(False, None), (False, str(files[0]))]
