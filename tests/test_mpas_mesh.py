import netCDF4
import numpy as np
import pytest

from openbench.data.mpas_mesh import MpasMesh


@pytest.fixture
def mesh_file(tmp_path):
    path = tmp_path / "mesh.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("nCells", 4)
        ds.createDimension("Time", 1)
        ds.createVariable("indexToCellID", "i4", ("nCells",))[:] = [30, 20, 40, 10]
        ds.createVariable("latCell", "f8", ("nCells",))[:] = np.deg2rad([0.5, 0.5, 1.5, 1.5])
        ds.createVariable("lonCell", "f8", ("nCells",))[:] = np.deg2rad([359.5, 0.5, 359.5, 0.5])
        ds.createVariable("areaCell", "f8", ("nCells",))[:] = [100, 110, 120, 130]
        ds.createVariable("bdyMaskCell", "i4", ("nCells",))[:] = [0, 2, 0, 0]
        ds.createVariable("landmask", "i4", ("Time", "nCells"))[0] = [1, 1, 0, 1]
    return path


def test_original_indices_and_coastline_mask(mesh_file):
    mesh = MpasMesh.from_file(mesh_file)
    np.testing.assert_array_equal(mesh.area, [100, 110, 120, 130])
    np.testing.assert_array_equal(mesh.valid, [True, False, False, True])
    lat, lon, idx = mesh.target(1)
    np.testing.assert_allclose(lat, [0.5, 1.5])
    np.testing.assert_allclose(lon, [-0.5, 0.5])
    np.testing.assert_array_equal(idx, [[0, -1], [-1, 3]])
    np.testing.assert_array_equal(MpasMesh.from_file(mesh_file, land_only=False).target(1)[2], [[0, -1], [2, 3]])


def test_reorder_and_reject_wrong_source(mesh_file):
    mesh = MpasMesh.from_file(mesh_file)
    source = np.array([10, 30, 20, 40])
    np.testing.assert_array_equal(source[mesh.permutation(source)], [30, 20, 40, 10])
    np.testing.assert_array_equal(mesh.permutation(mesh.ids), np.arange(4))
    for ids in ([10, 20, 20, 40], [10, 20, 30], [10, 20, 30, 41]):
        with pytest.raises(ValueError, match="indexToCellID"):
            mesh.permutation(ids)


def test_no_extrapolation_to_distant_target(mesh_file):
    with netCDF4.Dataset(mesh_file, "a") as ds:
        ds["lonCell"][:] = np.deg2rad([-3.5, 3.5, -3.5, 3.5])
    mesh = MpasMesh.from_file(mesh_file, land_only=False)
    lat, lon, idx = mesh.target(1)
    assert idx.shape == (2, 8)
    assert (idx[:, 2:-2] == -1).all()
    assert idx[0, 0] == 0 and idx[-1, -1] == 3


@pytest.mark.parametrize("field,value", [("indexToCellID", 20), ("latCell", np.nan), ("areaCell", -1)])
def test_invalid_mesh(mesh_file, field, value):
    with netCDF4.Dataset(mesh_file, "a") as ds:
        ds[field][0] = value
    with pytest.raises(ValueError, match=field):
        MpasMesh.from_file(mesh_file)


def test_regional_extent_and_invalid_resolution(mesh_file):
    with netCDF4.Dataset(mesh_file, "a") as ds:
        ds["latCell"][:] = np.deg2rad([0.8, 0.8, 2.2, 2.2])
    mesh = MpasMesh.from_file(mesh_file)
    np.testing.assert_array_equal(mesh.target(1)[0], [1.5])
    for resolution in (0, np.nan, 30):
        with pytest.raises(ValueError, match="resolution"):
            mesh.target(resolution)


def test_nearest_across_antimeridian_preserves_masks(mesh_file):
    with netCDF4.Dataset(mesh_file, "a") as ds:
        ds["lonCell"][:] = np.deg2rad([179, 181, 179, 181])
    _, lon, idx = MpasMesh.from_file(mesh_file).target(1)
    np.testing.assert_array_equal(lon, np.arange(-179.5, 180))
    np.testing.assert_array_equal(idx[:, [0, -1]], [[-1, 0], [3, -1]])
    assert (idx[:, 2:-2] == -1).all()


@pytest.fixture
def polygon_file(mesh_file):
    # Four adjacent 1° cells, centered on either side of a common meridian and parallel.
    with netCDF4.Dataset(mesh_file, "a") as ds:
        ds.createDimension("nVertices", 9)
        ds.createDimension("maxEdges", 5)
        ds.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = [4] * 4
        ds.createVariable("verticesOnCell", "i4", ("nCells", "maxEdges"))[:] = [
            [1, 2, 5, 4, 0],
            [2, 3, 6, 5, 0],
            [4, 5, 8, 7, 0],
            [5, 6, 9, 8, 0],
        ]
        ds.createVariable("latVertex", "f8", ("nVertices",))[:] = np.deg2rad(np.repeat([0.1, 1.1, 1.9], 3))
        ds.createVariable("lonVertex", "f8", ("nVertices",))[:] = np.deg2rad(np.tile([-0.9, 0.1, 0.9], 3))
    return mesh_file


def test_area_conservation_and_missing_data(polygon_file):
    mesh = MpasMesh.from_file(polygon_file)
    assert mesh.has_polygons
    lat, lon, weights = mesh.conservative_target(1)
    np.testing.assert_allclose(lat, [0.5, 1.5])
    np.testing.assert_allclose(lon, [-0.5, 0.5])
    np.testing.assert_allclose(weights.matrix.sum(axis=0).A1, [100, 0, 0, 130])
    values = np.array([[2, 100, 100, 5], [np.nan, 100, 100, 5], [np.nan, 1, 2, np.inf]])
    means = weights.apply(values)
    assert means.shape == (3, 2, 2)
    assert 2 < means[0, 1, 1] < 5
    assert np.isnan(means[1, 0, 0])
    assert means[1, 1, 1] == pytest.approx(5)
    assert np.isnan(means[2]).all()
    support = weights.coverage(values)
    np.testing.assert_allclose(weights.covered_area, support[0])
    np.testing.assert_allclose(np.nansum(means * support, axis=(1, 2)), [850, 650, 0])
    np.testing.assert_allclose(weights.apply(np.ma.masked_invalid(values)), means)
    with pytest.raises(ValueError, match="time"):
        weights.apply(values[:, :2])


def test_cache_reuse_invalidation_and_repair(polygon_file, tmp_path, monkeypatch):
    from openbench.data import unstructured

    cache = tmp_path / "weights"
    mesh = MpasMesh.from_file(polygon_file)
    _, _, initial = mesh.conservative_target(1, cache)
    (path,) = cache.glob("*.npz")
    with monkeypatch.context() as patch:
        patch.setattr(unstructured, "_polygon", lambda *args: pytest.fail("cache miss"))
        np.testing.assert_allclose(mesh.conservative_target(1, cache)[2].covered_area, initial.covered_area)
    path.write_bytes(b"incomplete cache")
    np.testing.assert_allclose(mesh.conservative_target(1, cache)[2].covered_area, initial.covered_area)
    mesh.conservative_target(0.5, cache)
    MpasMesh.from_file(polygon_file, land_only=False).conservative_target(1, cache)
    with netCDF4.Dataset(polygon_file, "a") as ds:
        ds["areaCell"][0] = 300
    updated = MpasMesh.from_file(polygon_file).conservative_target(1, cache)[2]
    assert updated.covered_area.sum() == pytest.approx(430)
    assert len(list(cache.glob("*.npz"))) == 4


def test_missing_geometry_does_not_silently_fallback(mesh_file):
    mesh = MpasMesh.from_file(mesh_file)
    assert not mesh.has_polygons
    with pytest.raises(ValueError, match="verticesOnCell"):
        mesh.conservative_target(1)


def test_atomic_weights_cache_failed_write(polygon_file, tmp_path, monkeypatch):
    mesh = MpasMesh.from_file(polygon_file)
    cache = tmp_path / "weights"

    def interrupted(path, **kwargs):
        path.write_bytes(b"partial")
        raise OSError("out of space")

    monkeypatch.setattr(np, "savez", interrupted)
    with pytest.raises(OSError, match="out of space"):
        mesh.conservative_target(1, cache)
    assert not list(cache.iterdir())


def test_split_area_across_meridian_and_uncovered_pixels():
    from openbench.data.unstructured import conservative_target

    vertices = np.array([[-1, 0], [1, 0], [0, 0.8], [2, 0], [3, 0], [2.5, 0.8]])
    _, lon, weights = conservative_target(
        vertices, np.array([[0, 1, 2], [3, 4, 5]]), np.array([60, 100]), np.array([True, True]), 1
    )
    np.testing.assert_allclose(lon, [-0.5, 0.5, 1.5, 2.5])
    np.testing.assert_allclose(weights.covered_area, [[30, 30, 0, 100]])
    np.testing.assert_allclose(weights.apply([[2, 8]]), [[[2, 2, np.nan, 8]]])


@pytest.mark.parametrize("east", [-179, 181])
def test_split_area_across_antimeridian(east):
    from openbench.data.unstructured import conservative_target

    vertices = np.array([[179, 0], [east, 0], [180, 0.8]])
    args = (vertices, np.array([[0, 1, 2]]), np.array([60]), np.array([True]), 1)
    lat, lon, weights = conservative_target(*args)
    np.testing.assert_array_equal(lon, np.arange(-179.5, 180))
    assert weights.matrix.nnz == 2
    np.testing.assert_allclose(weights.covered_area[:, [0, -1]], [[30, 30]])
    assert np.isnan(weights.apply([[np.nan]])).all()
    for side in (lon[:1], lon[-1:]):
        _, _, cropped = conservative_target(*args, target=(lat, side))
        np.testing.assert_allclose(cropped.covered_area, [[30]])


def test_global_octahedron_conserves_area_per_pixel():
    from openbench.data.unstructured import conservative_target

    # The pole vertex has no unique longitude. Two faces straddle the date line.
    faces = [[(x, 0), (x + 90, 0), (42, pole)] for pole in (-90, 90) for x in (-135, -45, 45, 135)]
    lat, lon, weights = conservative_target(
        np.reshape(faces, (-1, 2)), np.arange(24).reshape(8, 3), np.full(8, np.pi / 2), np.ones(8, bool), 30
    )
    expected = np.diff(np.sin(np.deg2rad(np.arange(-90, 91, 30)))) * np.deg2rad(30)
    np.testing.assert_allclose(weights.covered_area, np.broadcast_to(expected[:, None], (6, 12)))
    np.testing.assert_allclose(weights.apply([np.ones(8)]), 1)


@pytest.mark.parametrize("sign", [-1, 1])
def test_polar_cap_is_independent_of_winding(sign):
    from openbench.data.unstructured import conservative_target

    vertices = np.array([[-120, 89 * sign], [0, 89 * sign], [120, 89 * sign]])

    def cap(order):
        return conservative_target(vertices, np.array([order]), np.array([60]), np.array([True]), 1)[2].covered_area

    coverage = cap([0, 1, 2])
    assert coverage.shape == (1, 360) and np.all(coverage > 0)
    np.testing.assert_allclose(coverage.sum(), 60)
    np.testing.assert_allclose(coverage, cap([2, 1, 0]))


def test_edge_through_pole_matches_explicit_vertex_and_rejects_antipodes():
    from openbench.data.unstructured import conservative_target

    def areas(vertices):
        return conservative_target(
            np.asarray(vertices), np.arange(len(vertices))[None, :], np.array([1]), np.array([True]), 1
        )[2].covered_area

    triangle = [(0, 89), (180, 89.22), (90, 89)]
    expected = areas([triangle[0], (42, 90), *triangle[1:]])
    np.testing.assert_allclose(areas(triangle), expected)
    np.testing.assert_allclose(areas(triangle[::-1]), expected)
    with pytest.raises(ValueError, match="antipodal"):
        areas([(0, 0), (180, 0), (90, 30)])


def test_touching_date_line_does_not_expand_to_global_axis():
    from openbench.data.unstructured import conservative_target

    vertices = np.array([[-180, 0], [179, 0], [179, 0.8]])
    for start in range(3):
        _, lon, weights = conservative_target(
            np.roll(vertices, start, axis=0), np.array([[0, 1, 2]]), np.array([60]), np.array([True]), 1
        )
        np.testing.assert_array_equal(lon, [179.5])
        np.testing.assert_allclose(weights.covered_area, [[60]])


def test_auto_weights_stream_polygons_once_and_keep_only_regional_rows(monkeypatch):
    import weakref

    from openbench.data import unstructured

    original = unstructured._polygon
    refs = []

    def track(vertices):
        polygon = original(vertices)
        refs.append(weakref.ref(polygon))
        if len(refs) > 2:
            assert refs[-3]() is None
        return polygon

    monkeypatch.setattr(unstructured, "_polygon", track)
    offsets = np.array([(x, y) for x in range(100, 110) for y in range(26, 29)])
    vertices = (offsets[:, None, :] + [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]]).reshape(-1, 2)
    valid = offsets[:, 0] != 100
    lat, lon, weights = unstructured.conservative_target(
        vertices, np.arange(len(vertices)).reshape(-1, 3), np.ones(len(valid)), valid, 1
    )
    assert len(refs) == valid.sum()
    np.testing.assert_array_equal(lon, np.arange(101.5, 110))
    np.testing.assert_array_equal(lat, np.arange(26.5, 29))
    expected = lat[:, None] - 0.5 + 100 * (lon - 0.5)
    np.testing.assert_allclose(weights.apply([offsets @ [100, 1]])[0], expected)


@pytest.mark.parametrize("step", [0.1, 1 / 12])
def test_streaming_grid_roundoff_does_not_wrap_to_adjacent_row(step):
    from openbench.data.unstructured import conservative_target

    vertices = np.array([[15, 0], [15 + step, 0], [15 + step, step], [15, step]])
    _, lon, weights = conservative_target(vertices, np.arange(4)[None, :], np.array([1]), np.array([True]), step)
    np.testing.assert_allclose(lon[0], 15 + step / 2)
    np.testing.assert_allclose(weights.covered_area[:, 0].sum(), 1)


@pytest.mark.parametrize("edge", [-170.5, -101.5, 98.5])
def test_polar_meridian_does_not_fill_neighbouring_missing_pixels(edge):
    from openbench.data.unstructured import conservative_target

    lat = np.arange(-89.875, -89, 0.25)
    lon = np.arange(edge - 0.125, edge + 1.25, 0.25)
    vertices = np.array([[edge, -89], [edge + 1, -89], [0, -90]])
    _, _, weights = conservative_target(
        vertices, np.array([[0, 1, 2]]), np.ones(1), np.ones(1, bool), 0.25, target=(lat, lon)
    )
    values = weights.apply([[1.0]])[0]
    assert np.isnan(values[:, [0, -1]]).all()
    np.testing.assert_allclose(values[:, 1:-1], 1)


@pytest.mark.parametrize("pole,edge", [(-90, 83.5), (90, 78.5)])
def test_polar_neighbours_do_not_mix_across_aligned_meridian(pole, edge):
    from openbench.data.unstructured import conservative_target

    y = np.sign(pole) * 89
    vertices = np.array([[edge - 1, y], [edge, y], [edge + 1, y], [0, pole]])
    lat, lon, weights = conservative_target(
        vertices, np.array([[0, 1, 3], [1, 2, 3]]), np.ones(2), np.ones(2, bool), 0.25
    )
    # The three rows nearest the pole are bounded by meridians alone.
    result = weights.apply([[0.0, 1.0]])[0, np.abs(lat) > 89.25]
    np.testing.assert_array_equal(result, np.broadcast_to(lon > edge, (3, 8)))
