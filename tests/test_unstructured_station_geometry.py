"""Ordinary nearest-cell sampling must preserve mesh support and masks."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from openbench.data.mpas_mesh import MpasMesh
from openbench.data.mpas_stations import _station_cells
from openbench.data.unstructured import CellLocator


def test_station_snap_wraps_longitude_without_crossing_masks_or_tolerance():
    skipped = []
    processor = SimpleNamespace(
        station_list=pd.DataFrame({"ref_lat": [0.0] * 4, "ref_lon": [-179.9, -178.9, 179.2, 179.9]}),
        station_snap_tolerance=0.3,
        _skip_station_point=lambda row, side, reason: skipped.append((row.name, side, reason)),
    )
    cells = _station_cells(processor, (np.zeros(2), np.array([179.9, -179.0]), np.arange(2), np.array([1, 0])))
    assert list(cells) == [0]
    assert [row.name for row in cells[0]] == [0, 3]
    assert skipped == [(1, "sim", "Nearest MPAS cell is masked"), (2, "sim", "Nearest MPAS cell is outside tolerance")]


def test_regional_target_keeps_unsupported_and_masked_pixels_blank():
    mesh = MpasMesh(
        ids=np.arange(4),
        valid=np.array([True, False, True, True]),
        area=np.ones(4),
        lat=np.full(4, 0.5),
        lon=np.array([0.5, 1.5, 6.5, 7.5]),
    )
    lat, lon, indices = mesh.target(1.0)
    np.testing.assert_array_equal(lat, [0.5])
    np.testing.assert_array_equal(lon, np.arange(8) + 0.5)
    np.testing.assert_array_equal(indices[:, [0, 1, 3, 4, 6, 7]], [[0, -1, -1, -1, 2, 3]])


def test_cell_locator_separates_spatial_support_from_mask_validity():
    locator = CellLocator([0, 0], [0, 1], [True, False])
    indices, supported, valid = locator.query(0, [0, 1, 4])
    np.testing.assert_array_equal(indices, [0, 1, 1])
    np.testing.assert_array_equal(supported, [True, True, False])
    np.testing.assert_array_equal(valid, [True, False, False])


def test_distorted_triangle_vertex_is_inside_but_masks_limits_and_edges_still_apply():
    # Six triangle centres surround the vertex. Two of them are unusually close.
    angle = np.deg2rad([0, 54, 120, 180, 240, 300])
    radius = np.array([0.99, 1, 1, 1, 1, 1])
    lat, lon = radius * np.sin(angle), radius * np.cos(angle)
    valid = np.array([False, True, True, True, True, True])
    locator = CellLocator(lat, lon, valid)
    indices, supported, unmasked = locator.query([0, 0], [0, 2])
    np.testing.assert_array_equal(indices, [0, 0])
    np.testing.assert_array_equal(supported, [True, False])
    np.testing.assert_array_equal(unmasked, [False, False])
    assert not CellLocator(lat, lon, valid, tolerance=0.95).query(0, 0)[1].item()

    # A cell on the far side of a closed ring can be farther than all three
    # neighbours of the closest cell. Its two adjacent cells still connect it.
    stretched = CellLocator(np.r_[lat, 0], np.r_[lon * [1, 1, 1, 1.2, 1, 1], 2.05], np.ones(7, bool))
    assert stretched.query(0, 0)[1].item()

    # The same distances on only one side of a boundary do not enclose a vertex.
    angle = np.deg2rad([0, 54, 68, 95, 134, 160])
    edge = CellLocator(radius * np.sin(angle), radius * np.cos(angle), np.ones(6, bool))
    assert not edge.query(0, 0)[1].item()


def test_cell_locator_rejects_inconsistent_geometry():
    with pytest.raises(ValueError, match="matching vectors"):
        CellLocator([0, 0], [0, 1], [True])
    with pytest.raises(ValueError, match="Duplicate"):
        CellLocator([0, 0], [1, 1], [True, False])


def test_native_mesh_queries_all_valid_stations_once(monkeypatch):
    original = CellLocator.query
    calls, skips = [], []

    def query(self, lat, lon):
        calls.append(np.size(lat))
        return original(self, lat, lon)

    monkeypatch.setattr(CellLocator, "query", query)
    processor = SimpleNamespace(
        station_list=pd.DataFrame({"ref_lat": [0, np.nan, 0, 0], "ref_lon": [0, 0, 1, 0]}, index=[7, 1, 9, 4]),
        _skip_station_point=lambda row, side, reason: skips.append((row.name, reason)),
    )
    cells = _station_cells(processor, (np.zeros(2), np.arange(2), np.arange(2), np.array([1, 0])))
    assert [row.name for row in cells[0]] == [7, 4]
    assert skips == [(1, "Missing or invalid station coordinates"), (9, "Nearest MPAS cell is masked")]
    assert calls == [3]


def test_sparse_location_queries_spacing_only_for_selected_cells(monkeypatch):
    from openbench.data import unstructured

    lat = np.arange(100) / 100
    lon = np.linspace(179, 181, 100)
    valid = np.arange(100) % 2 == 0
    targets = ([0.0, 0.01, 0.98, 0.98, -5.0], [179.0, 179.02, -179.02, -179.02, 178.0])
    expected = CellLocator(lat, lon, valid).query(*targets)
    sizes = []
    tree = unstructured.cKDTree

    class CountingTree(tree):
        def query(self, points, *args, **kwargs):
            sizes.append(len(points))
            return super().query(points, *args, **kwargs)

    monkeypatch.setattr(unstructured, "cKDTree", CountingTree)
    result = CellLocator(lat, lon, valid, target_count=5).query(*targets)
    np.testing.assert_array_equal(result, expected)
    assert max(sizes) <= 5
    # A duplicate outside the requested region must still invalidate the mesh.
    lat[55], lon[55] = lat[15], lon[15]
    with pytest.raises(ValueError, match="Duplicate"):
        CellLocator(lat, lon, valid, target_count=1)
