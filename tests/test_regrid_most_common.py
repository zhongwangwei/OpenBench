"""Most-common-label regridding against a brute-force cell-by-cell mode."""

import numpy as np
import pytest
import xarray as xr

import openbench.data.regrid  # noqa: F401  register accessor


def _brute_force_mode(values, src_lat, src_lon, tgt_lat, tgt_lon, labels, res):
    out = np.full((tgt_lat.size, tgt_lon.size), np.nan)
    for i, lat in enumerate(tgt_lat):
        rows = (src_lat >= lat - res / 2) & (src_lat < lat + res / 2)
        for j, lon in enumerate(tgt_lon):
            cols = (src_lon >= lon - res / 2) & (src_lon < lon + res / 2)
            cell = values[np.ix_(rows, cols)].ravel()
            counts = [np.count_nonzero(cell == label) for label in labels]
            out[i, j] = labels[int(np.argmax(counts))]  # ties: first label listed
    inside_lat = (tgt_lat >= src_lat.min()) & (tgt_lat <= src_lat.max())
    inside_lon = (tgt_lon >= src_lon.min()) & (tgt_lon <= src_lon.max())
    out[~(inside_lat[:, None] & inside_lon[None, :])] = np.nan
    return out


def test_most_common_matches_brute_force_mode_with_ties_unlisted_labels_and_time():
    rng = np.random.default_rng(3)
    src_lat = np.arange(0.125, 6, 0.25)
    src_lon = np.arange(10.125, 18, 0.25)
    # Label 9 is not listed and must be ignored; small label sets make ties common.
    values = rng.choice([1, 2, 3, 9], size=(2, src_lat.size, src_lon.size))
    data = xr.DataArray(
        values,
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1], "lat": src_lat, "lon": src_lon},
        name="landcover",
    )
    # The target reaches one cell beyond the source on each side.
    tgt_lat = np.arange(-0.5, 7, 1.0)
    tgt_lon = np.arange(9.5, 19, 1.0)
    labels = np.array([3, 1, 2])

    result = data.regrid.most_common(xr.Dataset(coords={"lat": tgt_lat, "lon": tgt_lon}), values=labels)

    assert result.dims == ("time", "lat", "lon")
    for step in range(2):
        expected = _brute_force_mode(values[step], src_lat, src_lon, tgt_lat, tgt_lon, labels, 1.0)
        np.testing.assert_array_equal(result.isel(time=step).values, expected)


def test_most_common_rejects_non_integer_labels():
    data = xr.DataArray(np.ones((2, 2)), dims=("lat", "lon"), coords={"lat": [0.5, 1.5], "lon": [0.5, 1.5]})

    with pytest.raises(ValueError, match="integer datatype"):
        data.regrid.most_common(xr.Dataset(coords={"lat": [1.0], "lon": [1.0]}), values=np.array([1]))


@pytest.mark.parametrize("lat,lon", [("lat", "lon"), ("latitude", "longitude")])
@pytest.mark.parametrize("reverse_source,reverse_target", [(True, False), (False, True), (True, True)])
def test_most_common_respects_source_and_target_order(lat, lon, reverse_source, reverse_target):
    src_lat = np.arange(0.125, 3, 0.25)
    src_lon = np.arange(10.125, 14, 0.25)
    values = np.arange(12).reshape(3, 4).repeat(4, axis=0).repeat(4, axis=1)
    data = xr.DataArray(values, coords={lat: src_lat, lon: src_lon}, dims=(lat, lon))
    target = xr.Dataset(coords={lat: [0.5, 1.5, 2.5], lon: [10.5, 11.5, 12.5, 13.5]})
    if reverse_source:
        data = data[::-1, ::-1]
    if reverse_target:
        target = target.isel({lat: slice(None, None, -1), lon: slice(None, None, -1)})
    result = data.regrid.most_common(target, values=np.arange(12))
    expected = _brute_force_mode(values, src_lat, src_lon, target[lat].values, target[lon].values, np.arange(12), 1)
    xr.testing.assert_equal(result, xr.DataArray(expected, coords=target.coords, dims=(lat, lon)))


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("fill", [None, -1])
def test_most_common_disjoint_domain_preserves_time_and_fill(chunked, fill):
    data = xr.DataArray(
        np.ones((2, 3, 4), dtype=np.int16),
        dims=("time", "lat", "lon"),
        coords={"time": [10, 11], "lat": [2, 1, 0], "lon": [0, 1, 2, 3]},
        name="class",
    )
    if chunked:
        pytest.importorskip("dask.array")
        data = data.chunk({"time": 1, "lat": 2, "lon": 2})
    target = xr.Dataset(coords={"lat": [40, 39], "lon": [1, 2]})
    result = data.regrid.most_common(target, values=[1, 2], fill_value=fill)
    assert result.dims == data.dims
    assert result.shape == (2, 2, 2)
    assert result.name == data.name
    xr.testing.assert_identical(result.time, data.time)
    xr.testing.assert_identical(result.lat, target.lat)
    if fill is None:
        assert np.issubdtype(result.dtype, np.floating)
        assert np.isnan(result.values).all()
    else:
        assert result.dtype == data.dtype
        np.testing.assert_array_equal(result.values, fill)


@pytest.mark.parametrize("lat,lon", [([1], [2, 1]), ([2, 1], [1]), ([1], [1])])
def test_most_common_singleton_axes_use_source_spacing_with_chunked_lists(lat, lon):
    pytest.importorskip("dask.array")
    data = xr.DataArray(
        np.arange(9).reshape(3, 3),
        dims=("lat", "lon"),
        coords={"lat": [2, 1, 0], "lon": [0, 1, 2]},
    ).chunk({"lat": 2, "lon": 2})
    target = xr.Dataset(coords={"lat": lat, "lon": lon})
    result = data.regrid.most_common(target, values=list(range(9)))
    assert result.chunks is not None
    xr.testing.assert_equal(result.compute(), data.sel(lat=lat, lon=lon).compute())


def test_most_common_matching_singletons_and_outside_poles():
    data = xr.DataArray([[1], [2]], coords={"lat": [89.5, 88.5], "lon": [10]}, dims=("lat", "lon"))
    target = xr.Dataset(coords={"lat": [90, 89], "lon": [10]})
    result = data.regrid.most_common(target, values=[1, 2], fill_value=-1)
    np.testing.assert_array_equal(result.values, [[-1], [2]])
    singleton = data.isel(lat=[0])
    xr.testing.assert_equal(singleton.regrid.most_common(xr.Dataset(coords=singleton.coords), [2, 1]), singleton)


@pytest.mark.parametrize("axis", ["lat", "lon"])
def test_most_common_one_axis_preserves_other_descending_dimension(axis):
    labels = np.arange(8).reshape(2, 4)
    data = xr.DataArray(
        labels.repeat(2, axis=0),
        dims=(axis, "lon" if axis == "lat" else "lat"),
        coords=[[0, 1, 2, 3], [3, 2, 1, 0]],
    )
    target = xr.Dataset(coords={axis: [2.5, 0.5]})
    actual = data.regrid.most_common(target, list(range(8)))
    expected = data.isel({axis: [2, 0]}).assign_coords({axis: target[axis]})
    xr.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("fill", [None, -1])
@pytest.mark.parametrize("target_lon", [[-179], [-178, -179]])
def test_most_common_disjoint_wrapped_longitude_has_no_votes(chunked, fill, target_lon):
    data = xr.DataArray(
        np.full((2, 4), 7, dtype=np.int16),
        coords={"lat": [2, 1], "lon": [0, 1, 2, 3]},
        dims=("lat", "lon"),
    )
    if chunked:
        pytest.importorskip("dask.array")
        data = data.chunk({"lon": 2})
    target = xr.Dataset(coords={"lat": [1, 2], "lon": target_lon})
    actual = data.regrid.most_common(target, [9, 7], fill_value=fill)
    xr.testing.assert_identical(actual.lon, target.lon)
    np.testing.assert_array_equal(actual.values, np.nan if fill is None else fill)


@pytest.mark.parametrize("labels", [[9, 7], [7, 9]])
def test_most_common_regional_antimeridian_masks_gap_but_keeps_unlisted_votes(labels):
    data = xr.DataArray([7, 7, 8, 8], coords={"longitude": [178.5, 179.5, 180.5, 181.5]}, dims="longitude")
    target = xr.Dataset(coords={"longitude": np.arange(179.5, -180, -1)})
    actual = data.regrid.most_common(target, labels, fill_value=-1)
    expected = np.full(360, -1)
    expected[:2] = 7
    expected[-2:] = labels[0]
    np.testing.assert_array_equal(actual.values, expected)


def test_most_common_global_longitude_is_periodic():
    lon = np.arange(0.5, 360)
    data = xr.DataArray((lon >= 180).astype(int), coords={"lon": lon}, dims="lon")
    target = xr.Dataset(coords={"lon": np.arange(-179, 180, 2)})
    actual = data.regrid.most_common(target, [0, 1], fill_value=-1)
    np.testing.assert_array_equal(actual.values, (target.lon < 0).astype(int))


def test_most_common_two_longitudes_use_short_arc_at_dateline():
    source = xr.DataArray([1, 2], coords={"lon": [0, 1]}, dims="lon")
    away = source.regrid.most_common(xr.Dataset(coords={"lon": [-179.5]}), [1, 2], fill_value=-1)
    assert away.item() == -1

    region = xr.DataArray([1, 2, 3, 4], coords={"lon": [178.5, 179.5, 180.5, 181.5]}, dims="lon")
    across = region.regrid.most_common(xr.Dataset(coords={"lon": [-179.5, 179.5]}), [1, 2, 3, 4], fill_value=-1)
    np.testing.assert_array_equal(across, [3, 2])


@pytest.mark.parametrize("lazy", [True, False])
def test_uneven_latitudes_use_midpoints_for_binning_and_clipping(lazy):
    lat = [0.0, 1.0, 2.0, 10.0, 20.0]
    source = xr.DataArray([1, 2, 3, 4, 5], dims="lat", coords={"lat": lat})
    if lazy:
        source = source.chunk(lat=3)
    actual = source.regrid.most_common(xr.Dataset(coords=source.coords), values=np.arange(1, 6), fill_value=-1)
    xr.testing.assert_equal(actual.compute(), source)
    # The last cell extends halfway to the next centre implied by its outer spacing.
    source = xr.DataArray([1, 2, 3, 4, 5, 5], dims="lat", coords={"lat": [0, 1, 2, 20, 26, 27]})
    result = source.regrid.most_common(xr.Dataset(coords={"lat": [0, 1, 2, 20]}), values=np.arange(1, 6))
    np.testing.assert_array_equal(result, [1, 2, 3, 5])
