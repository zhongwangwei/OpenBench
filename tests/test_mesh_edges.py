"""Edge centres support scalar point sampling, independent of polygon weights and outlet IDs."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data.compute import ComputeIntegrityError, execute_compute
from openbench.data.coordinates import with_cell_coordinates
from openbench.data.field_metadata import FieldMetadata
from openbench.data.native_ids import select_targets
from tests.test_horizontal_geometry import cell_field, processor
from tests.test_mesh_nodes import findings, nodes


def edges(dim="nEdges", names=("latEdge", "lonEdge"), id_name="indexToEdgeID"):
    ds = nodes(dim, names).rename(nodeID=id_name)
    ds.T_2M.attrs["location"] = "edge"
    return ds


@pytest.mark.parametrize(
    "dim,names,key", [("nEdges", ("latEdge", "lonEdge"), "indexToEdgeID"), ("edge", ("elat", "elon"), "edgeID")]
)
def test_scalar_edges_use_only_point_sampling(tmp_path, dim, names, key):
    raw = edges(dim, names, key)
    proc = processor(station_list=pd.DataFrame({"ref_lat": [11.25, 10.25], "ref_lon": [101.25, 101.25]}))
    field = proc.check_coordinate(with_cell_coordinates(raw).T_2M).to_dataset()
    assert FieldMetadata(field).mesh_location == "edge"
    points, _ = proc._subset_grid_for_station_extraction(field, "sim")
    assert points[key].item() == 60
    np.testing.assert_allclose(points.T_2M[:, 0], [np.nan, 7])
    grid = proc.remap_data(field, mesh_file=tmp_path / "unrelated.nc")
    assert grid.attrs["openbench_regrid_backend"] == "nearest_edge"
    assert key not in grid and grid.T_2M[:, 2, 2].isnull().all()
    np.testing.assert_allclose(grid.T_2M[:, 0, 2], [np.nan, 7])
    for proc.item in ("Streamflow", "Inundation_Area"):
        with pytest.raises(ValueError, match="edge"):
            proc.remap_data(field)


def test_edge_alignment_and_identity(tmp_path):
    data = xr.merge([edges(), cell_field().rename(T_2M="temperature")])
    for i in range(2):
        part = data.isel(time=[i]).copy(deep=True)
        part.indexToEdgeID.values[0] += i
        part.to_netcdf(tmp_path / f"icon_2001010{i + 1}.nc")
    expr = "ds['temperature'] + ds['T_2M']"
    errors, _ = findings(tmp_path, "deep", compute=expr)
    assert "changing masks or IDs" in str(errors) and "edge" in str(errors)
    with pytest.raises(ComputeIntegrityError, match="edge"):
        execute_compute(data, expr)


@pytest.mark.parametrize("levels", [False, True])
def test_normal_velocity_and_unselected_vertical_levels_are_not_edge_scalars(levels):
    ds = edges()
    if levels:
        ds["T_2M"] = ds.T_2M.expand_dims(nVertLevels=2)
    else:
        ds.T_2M.attrs["long_name"] = "Horizontal normal velocity at edges"
    with pytest.raises(ValueError, match="edge"):
        processor().check_coordinate(with_cell_coordinates(ds).T_2M)


def test_id_selection_on_mixed_routing_file_keeps_only_requested_series_and_time_metadata():
    data = edges().rename(T_2M="flow")
    data["temperature"] = cell_field().T_2M
    data["time_bounds"] = (("time", "bnds"), [[0, 1], [1, 2]])
    data.time.attrs["bounds"] = "time_bounds"
    selected = select_targets(data, "flow", {"id_var": "indexToEdgeID", "ids": {"A": "60"}})
    assert set(selected.data_vars) == {"flow", "time_bounds"}
    assert set(selected.dims) == {"time", "bnds", "_ob_target"}
    np.testing.assert_allclose(selected.flow[:, 0], [np.nan, 7])


def test_preflight_rejects_selected_directional_variable_only(tmp_path):
    ds = edges()
    ds["u"] = ds.T_2M.assign_attrs(long_name="Horizontal normal velocity at edges")
    ds.to_netcdf(tmp_path / "icon_20010101.nc")
    assert not findings(tmp_path, "deep")[0]
    with pytest.raises(ComputeIntegrityError, match="directional edge"):
        execute_compute(ds, "ds['u'] * 2")
    ds["T_2M"] = ds.u
    ds.to_netcdf(tmp_path / "icon_20010101.nc")
    assert "directional edge" in str(findings(tmp_path, "deep")[0])
    assert "directional edge" in str(findings(tmp_path, "quick")[1])
