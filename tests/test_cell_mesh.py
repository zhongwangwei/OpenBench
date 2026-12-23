"""External cell bounds must agree with the simulation before sparse remapping."""

import numpy as np
import pytest
import xarray as xr

from tests.test_horizontal_geometry import processor


def mesh_pair(tmp_path):
    mesh = tmp_path / "geometry.nc"
    x = np.array([[0.1, 1.9, 1.0], [1.1, 1.9, 1.5], [2.1, 2.9, 2.5]])
    y = np.array([[0.1, 0.1, 0.5], [0.6, 0.6, 0.9], [0.1, 0.1, 0.9]])
    ds = xr.Dataset({"cell_area": ("cell", [60.0, 30.0, 50.0], {"units": "m2"})})
    field = xr.Dataset(
        {"q": (("time", "ncells"), [[2.0, 8.0, 7.0], [4.0, np.nan, 10.0]], {"units": "K"})},
        coords={"time": np.array(["2001-01-01", "2001-01-02"], dtype="datetime64[ns]")},
    )
    for key, vertices in (("lat", y), ("lon", x)):
        name = f"c{key}_vertices"
        ds[f"c{key}"] = ("cell", np.deg2rad(vertices.mean(axis=1)), {"units": "radian", "bounds": name})
        ds[name] = (("cell", "nv"), np.deg2rad(vertices))
        field.coords[key] = ("ncells", vertices.mean(axis=1))
    ds.to_netcdf(mesh)
    proc = processor(casedir=str(tmp_path), sim_source="test", regrid_backend="openbench_conservative")
    proc.min_lat, proc.max_lat, proc.min_lon, proc.max_lon, proc.compare_grid_res = 0, 1, 0, 4, 1
    return proc, mesh, field


def test_polygon_mean_mask_cache_and_crop(tmp_path, monkeypatch):
    from openbench.data import unstructured

    proc, mesh, field = mesh_pair(tmp_path)
    result = proc.remap_data(field.chunk({"time": 1, "ncells": 1}), mesh_file=mesh)
    assert result.q.chunks and result.q.attrs["units"] == "K"
    assert result.attrs["openbench_regrid_backend"] == "conservative_cell"
    np.testing.assert_allclose(result.q, [[[2, 5, 7, np.nan]], [[4, 4, 10, np.nan]]])
    with monkeypatch.context() as patch:
        patch.setattr(unstructured, "_polygon", lambda *_: pytest.fail("cache miss"))
        xr.testing.assert_allclose(proc.remap_data(field, mesh_file=mesh), result)
    masked = proc.remap_data(field.assign_coords(valid=("ncells", [1, 0, 1])), mesh_file=mesh)
    np.testing.assert_allclose(masked.q[0, 0], [2, 2, 7, np.nan])
    proc.min_lon = 1
    cropped = proc.remap_data(field, mesh_file=mesh)
    xr.testing.assert_allclose(cropped, result.isel(lon=slice(1, None)))


def test_native_totals_respect_partial_coverage(tmp_path):
    proc, mesh, field = mesh_pair(tmp_path)
    proc.item = "Inundation_Area"
    result = proc.remap_data(field, mesh_file=mesh)
    np.testing.assert_allclose(result.q, [[[1, 9, 7, np.nan]], [[2, 2, 10, np.nan]]])
    proc.max_lon = 1
    np.testing.assert_allclose(proc.remap_data(field, mesh_file=mesh).q[:, 0, 0], [1, 2])


def test_wrong_mesh_never_silently_falls_back(tmp_path):
    proc, mesh, field = mesh_pair(tmp_path)
    with pytest.raises(ValueError, match="centres"):
        proc.remap_data(field.isel(ncells=[2, 0, 1]), mesh_file=mesh)
    with pytest.raises(ValueError, match="cell_area"):
        field.to_netcdf(tmp_path / "bad.nc")
        proc.remap_data(field, mesh_file=tmp_path / "bad.nc")


@pytest.mark.parametrize("mode", ["quick", "deep"])
def test_check_validates_mesh_against_selected_source(tmp_path, mode):
    from openbench.cli.check import data_file_findings

    _, mesh, field = mesh_pair(tmp_path)
    options = dict(
        prefix="sample_",
        suffix="",
        data_groupby="Year",
        years=[2001],
        mode=mode,
        candidate_varnames=["q"],
        mesh_file=str(mesh),
    )
    path = tmp_path / "sample_2001.nc"
    field.to_netcdf(path)
    errors, _ = data_file_findings("Simulation", str(tmp_path), **options)
    assert not errors
    field.isel(ncells=[2, 0, 1]).to_netcdf(path)
    errors, _ = data_file_findings("Simulation", str(tmp_path), **options)
    assert "centres" in str(errors)


def test_grid_preprocessing_uses_simulation_mesh_only(tmp_path):
    proc, mesh, field = mesh_pair(tmp_path)
    proc.debug_mode = False
    proc.test_mesh_file = str(mesh)
    proc._is_climatology_mode = lambda: True
    results = {}
    proc.save_remapped_data = lambda data, source, year: results.update({source: data})
    for source in ("sim", "ref"):
        proc._make_grid_parallel(source, "", "", str(tmp_path), 2001, prepared=field)
    assert results["sim"].attrs["openbench_regrid_backend"] == "conservative_cell"
    assert results["ref"].attrs["openbench_regrid_backend"] == "nearest_cell"


def test_unlabelled_areas_checked_against_spherical_excess():
    from openbench.data.cell_mesh import _verify_unlabelled_area

    # An octant occupies an eighth of the Earth's surface.
    y, x = np.array([[0, 0, 90]]), np.array([[0, 90, 0]])
    area = np.array([np.pi / 2 * 6_371_000**2])
    _verify_unlabelled_area(y, x, area)
    with pytest.raises(ValueError, match="square metres"):
        _verify_unlabelled_area(y, x, area / 1e6)


def test_external_mesh_across_date_line(tmp_path):
    from openbench.data.cell_mesh import check_mesh

    proc, mesh, field = mesh_pair(tmp_path)
    with xr.open_dataset(mesh) as raw:
        shifted = raw.load()
    for key in ("clon", "clon_vertices"):
        shifted[key].values[:] -= np.deg2rad(181)
    shifted.to_netcdf(mesh)
    field = field.assign_coords(lon=(field.lon - 1) % 360 - 180)
    source = tmp_path / "sample.nc"
    field.to_netcdf(source)
    for deep in (False, True):
        check_mesh(mesh, [source], deep=deep)
    proc.item = "Inundation_Area"
    proc.min_lon, proc.max_lon = -180, 180
    result = proc.remap_data(field, mesh_file=mesh)
    np.testing.assert_allclose(result.q[:, 0, [0, 1, -1]], [[9, 7, 1], [2, 10, 2]])
    assert result.q[:, 0, 2:-1].isnull().all()
    proc.min_lon = 179
    xr.testing.assert_allclose(proc.remap_data(field, mesh_file=mesh), result.isel(lon=[-1]))
    shifted.clon.values[0] = 0
    shifted.to_netcdf(mesh)
    with pytest.raises(ValueError, match="centres do not match polygon"):
        check_mesh(mesh, [source], deep=True)


@pytest.mark.parametrize("pole", [-90, 90])
def test_external_mesh_with_pole_inside_cell(tmp_path, pole):
    proc, mesh, field = mesh_pair(tmp_path)
    with xr.open_dataset(mesh) as raw:
        cap = raw.isel(cell=[0]).load()
    cap.clat_vertices.values[:] = np.deg2rad(np.sign(pole) * 89)
    cap.clon_vertices.values[:] = np.deg2rad([-120, 0, 120])
    cap.clat.values[:] = np.deg2rad(pole)
    cap.clon.values[:] = 0
    cap.to_netcdf(mesh)
    field = field.isel(ncells=[0]).assign_coords(lat=("ncells", [pole]), lon=("ncells", [0.0]))
    proc.min_lat, proc.max_lat = (89, 90) if pole > 0 else (-90, -89)
    proc.min_lon, proc.max_lon = 178, 180
    result = proc.remap_data(field, mesh_file=mesh)
    np.testing.assert_allclose(result.q[:, 0, :], [[2, 2], [4, 4]])
