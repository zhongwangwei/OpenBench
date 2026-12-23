"""Node samples share spherical point lookup but have no cell-area weights."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.cli.check import data_file_findings
from openbench.data.coordinates import with_cell_coordinates
from openbench.data.field_metadata import FieldMetadata
from openbench.data.sim_scanner import scan_simulation_roots
from tests.test_horizontal_geometry import cell_field, processor


def nodes(dim="nVertices", names=("vlat", "vlon")):
    data = cell_field().rename({"ncells": dim, "clat": names[0], "clon": names[1]})
    data.T_2M.attrs["location"] = "node"
    data["nodeID"] = (dim, [80, 70, 60, 50])
    data["valid"] = (dim, [1, 0, 1, 1])
    return data.reset_coords(list(names))


def findings(folder, mode, **kwargs):
    return data_file_findings(
        "Simulation",
        str(folder),
        model="ICON",
        prefix="icon_",
        suffix="",
        data_groupby="Day",
        years=[2001],
        mode=mode,
        candidate_varnames=["T_2M"],
        **kwargs,
    )


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
def test_node_scan_is_a_grid_and_labels_location(tmp_path, mode):
    from openbench.cli.sim import _grid_label

    nodes().to_netcdf(tmp_path / "icon_20010101.nc")
    (case,) = scan_simulation_roots([tmp_path], **mode).cases
    assert (case.model, case.data_type, case.grid_res) == ("ICON", "grid", None)
    assert case.variables == ["T_2M"]
    assert case.provenance["geometry"] == "unstructured"
    assert _grid_label(case, "°") == "unstructured nodes"


@pytest.mark.parametrize(
    "dim,names",
    [
        ("nVertices", ("vlat", "vlon")),
        ("node", ("lat", "lon")),
        ("nNodes", ("latVertex", "lonVertex")),
    ],
)
def test_node_station_and_grid_sampling(tmp_path, dim, names, caplog):
    raw = nodes(dim, names)
    source = tmp_path / "icon_20010101.nc"
    raw.to_netcdf(source)
    proc = processor(
        station_list=pd.DataFrame({"ref_lat": [11.25, 10.25], "ref_lon": [101.25, 101.25]}),
        sim_source="run",
        run_model="ICON",
        sim_data_type="grid",
        sim_varname=["T_2M"],
    )
    selected = proc.select_var(2001, 2001, "Day", str(source), ["T_2M"], "sim")
    data = proc.check_coordinate(selected).to_dataset()
    assert FieldMetadata(data).mesh_location == "node"
    points, _ = proc._subset_grid_for_station_extraction(data, "sim")
    np.testing.assert_array_equal(points._station_point, [1])
    assert points.nodeID.item() == 60
    np.testing.assert_allclose(points.T_2M[:, 0], [np.nan, 7])
    result = proc.remap_data(data, mesh_file=tmp_path / "only_for_cells.nc")
    assert result.attrs["openbench_regrid_backend"] == "nearest_node"
    assert "node" in caplog.text and "nodeID" not in result and "valid" not in result
    assert result.T_2M[:, 2, 2].isnull().all()
    np.testing.assert_allclose(result.T_2M[:, 0, 2], [np.nan, 7])
    proc.item = "Inundation_Area"
    with pytest.raises(ValueError, match="node"):
        proc.remap_data(data, mesh_file=tmp_path / "only_for_cells.nc")


def test_mixed_locations_keep_separate_axes_and_masks(tmp_path):
    raw = xr.merge([nodes(), cell_field().rename(T_2M="cell_value").reset_coords(["clat", "clon"])])
    raw.to_netcdf(tmp_path / "icon_20010101.nc")
    attached = with_cell_coordinates(raw)
    proc = processor()
    for name, location in (("T_2M", "node"), ("cell_value", "cell")):
        field = proc.check_coordinate(attached[name])
        assert FieldMetadata(field).mesh_location == location
        assert ("valid" in field.coords) == (location == "node")
        assert proc.remap_data(field.to_dataset()).attrs["openbench_regrid_backend"] == f"nearest_{location}"
    errors, _ = findings(tmp_path, "deep", mesh_file=str(tmp_path / "only_for_cells.nc"))
    assert not errors


@pytest.mark.parametrize("key", ["nodeID", "indexToVertexID"])
def test_node_id_order_is_checked_on_deep_inspection(tmp_path, key):
    raw = nodes() if key == "nodeID" else nodes().rename(nodeID=key)
    for i in (0, 1):
        part = raw.isel(time=[i]).copy(deep=True)
        part[key].values[0] += i
        part.to_netcdf(tmp_path / f"icon_2001010{i + 1}.nc")
    errors, _ = findings(tmp_path, "deep")
    assert "node" in str(errors)


def test_location_conflict_cannot_enable_polygon_weights(tmp_path):
    data = cell_field()
    data.T_2M.attrs["location"] = "node"
    data.to_netcdf(tmp_path / "icon_20010101.nc")
    with pytest.raises(ValueError, match="location"):
        processor().remap_data(processor().check_coordinate(data), mesh_file=tmp_path / "not_opened.nc")
    assert "location" in str(findings(tmp_path, "deep")[0])


def test_derived_field_cannot_broadcast_cells_against_nodes():
    attached = with_cell_coordinates(xr.merge([nodes(), cell_field().rename(T_2M="cell_value")]))
    with pytest.raises(ValueError, match="node.*cell"):
        processor().check_coordinate(attached.T_2M + attached.cell_value)


def test_declared_node_cannot_be_remapped_as_cell_even_if_already_normalized(tmp_path):
    proc = processor()
    data = proc.check_coordinate(cell_field())
    data.T_2M.attrs["location"] = "node"
    with pytest.raises(ValueError, match="location"):
        proc.remap_data(data, mesh_file=tmp_path / "not_opened.nc")


def test_deep_check_keeps_mesh_location_in_grid_identity(tmp_path):
    data = nodes("node", ("lat", "lon")).drop_vars(["valid", "nodeID"])
    data.isel(time=[0]).to_netcdf(tmp_path / "icon_20010101.nc")
    cell_field().isel(time=[1]).to_netcdf(tmp_path / "icon_20010102.nc")
    assert "node" in str(findings(tmp_path, "deep")[0])


@pytest.mark.parametrize(
    "expression", ["ds['T_2M'] + ds['temperature']", "ds.temperature + ds.get('T_2M')", "ds.sum_prefix('part', 2)"]
)
def test_no_cross_location_compute_or_fallback(expression):
    from openbench.data.compute import ComputeIntegrityError, convert_fallback, execute_compute

    data = xr.merge([nodes(), cell_field().rename(T_2M="temperature")])
    data["part1"], data["part2"] = data.T_2M, data.temperature
    with pytest.raises(ComputeIntegrityError, match="node.*cell"):
        execute_compute(data, expression)
    with pytest.raises(ComputeIntegrityError, match="node.*cell"):
        convert_fallback("value + temperature", data.T_2M, data)
    chosen = execute_compute(data, "ds.T_2M if 'T_2M' in ds else ds.temperature")
    xr.testing.assert_identical(chosen, data.T_2M)


def test_preflight_rejects_cross_location_compute(tmp_path):
    data = xr.merge([nodes(), cell_field().rename(T_2M="temperature")])
    data.to_netcdf(tmp_path / "icon_20010101.nc")
    errors, _ = findings(tmp_path, "deep", compute="ds['T_2M'] + ds['temperature']")
    assert "node and cell" in str(errors)


@pytest.mark.parametrize(
    "axis,site,ids,mask",
    [
        ("nVertices", "Vertex", "indexToVertexID", "bdyMaskVertex"),
        ("nEdges", "Edge", "indexToEdgeID", "bdyMaskEdge"),
    ],
)
def test_mpas_point_ids_and_boundary_masks_follow_field(tmp_path, axis, site, ids, mask):
    raw = nodes(axis, ("lat" + site, "lon" + site)).rename(nodeID=ids)
    raw.T_2M.attrs["location"] = "node" if site == "Vertex" else "edge"
    raw[mask] = (axis, [7, 0, 0, np.nan])
    field = processor().check_coordinate(with_cell_coordinates(raw).T_2M)
    assert field[ids].values.tolist() == [80, 70, 60, 50]
    assert field.valid.values.tolist() == [False, False, True, False]
    assert mask not in field.coords
    for i in (0, 1):
        part = raw.isel(time=[i]).copy(deep=True)
        part[mask].values[2] = i
        part.to_netcdf(tmp_path / f"icon_2001010{i + 1}.nc")
    assert "changing masks or IDs" in str(findings(tmp_path, "deep")[0])
    (case,) = scan_simulation_roots([tmp_path], quick=True).cases
    assert case.variables == ["T_2M"]


def test_mpas_node_boundary_mask_must_be_static(tmp_path):
    ds = nodes().drop_vars("valid")
    ds["bdyMaskVertex"] = (("time", "nVertices"), [[0, 0, 1, 1], [0, 0, 0, 1]])
    ds.to_netcdf(tmp_path / "icon_20010101.nc")
    with pytest.raises(ValueError, match="bdyMaskVertex"):
        with_cell_coordinates(ds)
    assert "bdyMaskVertex" in str(findings(tmp_path, "deep")[0])
