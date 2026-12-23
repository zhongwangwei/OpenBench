"""Tests for curvilinear weight caching/batching, selective CoLM expansion, and vectorized cell overlaps."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import scipy.spatial
import xarray as xr

from openbench.data import unstructured
from openbench.data._processing_selection import SelectionMixin
from openbench.data._processing_transforms import ProcessingTransformMixin
from openbench.data.colm_unstructured import expand_elmindex_to_wrf_grid
from openbench.data.regrid.regrid_wgs84 import clear_curvilinear_weight_cache, convert_to_wgs84_scipy

# ---------------------------------------------------------------------------
# 1. convert_to_wgs84_scipy: batched CSR matmul + memory & disk caches
# ---------------------------------------------------------------------------


def _make_curvilinear_dataset(ny: int = 12, nx: int = 16, nt: int = 5, *, with_member: bool = False) -> xr.Dataset:
    y1 = np.linspace(20.0, 32.0, ny)
    x1 = np.linspace(100.0, 116.0, nx)
    xx, yy = np.meshgrid(x1, y1)
    lat2d = yy + 0.25 * np.sin(np.deg2rad((xx - 108.0) * 6.0))
    lon2d = xx + 0.25 * np.cos(np.deg2rad((yy - 26.0) * 6.0))
    rng = np.random.default_rng(7)
    if with_member:
        data = rng.normal(10.0, 2.0, size=(nt, 3, ny, nx))
        dims = ("time", "member", "south_north", "west_east")
        coords = {
            "time": pd.date_range("2025-01-01", periods=nt),
            "member": [0, 1, 2],
            "lat": (("south_north", "west_east"), lat2d),
            "lon": (("south_north", "west_east"), lon2d),
        }
    else:
        data = rng.normal(10.0, 2.0, size=(nt, ny, nx))
        data[0, 3, 4] = np.nan
        dims = ("time", "south_north", "west_east")
        coords = {
            "time": pd.date_range("2025-01-01", periods=nt),
            "lat": (("south_north", "west_east"), lat2d),
            "lon": (("south_north", "west_east"), lon2d),
        }
    return xr.Dataset({"t2m": (dims, data)}, coords=coords)


def _reference_per_step(ds: xr.Dataset, target: xr.Dataset) -> np.ndarray:
    """Reference per-timestep 1-D Delaunay barycentric interpolation."""
    lat, lon = ds.lat.values, ds.lon.values
    x, y = np.meshgrid(target.lon.values, target.lat.values)
    samples = np.column_stack((x.ravel(), y.ravel()))
    tri = scipy.spatial.Delaunay(np.column_stack((lon.ravel(), lat.ravel())))
    simplex = tri.find_simplex(samples)
    rows = np.flatnonzero(simplex >= 0)
    cells = tri.simplices[simplex[rows]]
    iy, ix = np.unravel_index(cells, lat.shape)
    inside = (np.ptp(iy, axis=1) <= 1) & (np.ptp(ix, axis=1) <= 1)
    rows, cells = rows[inside], cells[inside]
    transform = tri.transform[simplex[rows]]
    pair = np.einsum("ijk,ik->ij", transform[:, :2], samples[rows] - transform[:, 2])
    weights = np.column_stack((pair, 1 - pair.sum(axis=1)))
    mat = scipy.sparse.csr_matrix((weights.ravel(), (np.repeat(rows, 3), cells.ravel())), shape=(x.size, lat.size))
    mat.eliminate_zeros()
    empty = np.diff(mat.indptr) == 0

    arr = ds["t2m"].values
    flat = arr.reshape(-1, lat.size)
    out = np.empty((flat.shape[0], x.size), dtype=np.float64)
    for k in range(flat.shape[0]):
        row = mat @ flat[k]
        row[empty] = np.nan
        out[k] = row
    return out.reshape(*arr.shape[:-2], x.shape[0], x.shape[1])


def test_curvilinear_batched_parity_multidim_dask_and_nan():
    clear_curvilinear_weight_cache()
    target = xr.Dataset(coords={"lat": np.arange(20.5, 31.5, 0.5), "lon": np.arange(100.5, 115.5, 0.5)})

    ds_3d = _make_curvilinear_dataset(nt=5, with_member=False)
    ref_3d = _reference_per_step(ds_3d, target)
    out_3d = convert_to_wgs84_scipy(ds_3d, target=target)["t2m"].values
    np.testing.assert_allclose(out_3d, ref_3d, atol=1e-12, rtol=1e-12, equal_nan=True)

    # 2-D single slice
    ds_2d = ds_3d.isel(time=0, drop=True)
    out_2d = convert_to_wgs84_scipy(ds_2d, target=target)["t2m"].values
    np.testing.assert_allclose(out_2d, ref_3d[0], atol=1e-12, rtol=1e-12, equal_nan=True)

    # 4-D ensemble array
    ds_4d = _make_curvilinear_dataset(nt=3, with_member=True)
    ref_4d = _reference_per_step(ds_4d, target)
    out_4d = convert_to_wgs84_scipy(ds_4d, target=target)["t2m"]
    assert out_4d.dims == ("time", "member", "lat", "lon")
    np.testing.assert_allclose(out_4d.values, ref_4d, atol=1e-12, rtol=1e-12, equal_nan=True)

    # Dask-chunked array
    ds_dask = ds_3d.chunk({"time": 2})
    out_dask = convert_to_wgs84_scipy(ds_dask, target=target)["t2m"].compute().values
    np.testing.assert_allclose(out_dask, ref_3d, atol=1e-12, rtol=1e-12, equal_nan=True)


def test_curvilinear_memory_and_disk_weight_cache_and_recovery(tmp_path: Path, monkeypatch):
    clear_curvilinear_weight_cache()
    ds = _make_curvilinear_dataset(nt=2)
    target = xr.Dataset(coords={"lat": np.arange(21.0, 31.0, 0.5), "lon": np.arange(101.0, 115.0, 0.5)})
    cache_dir = tmp_path / "curv_cache"

    baseline = convert_to_wgs84_scipy(ds, target=target, cache_dir=cache_dir)["t2m"].values
    files = list(cache_dir.glob("curvilinear-*.npz"))
    assert len(files) == 1

    # Memory LRU hit: Delaunay must not be invoked again.
    def _fail_delaunay(*args, **kwargs):
        raise AssertionError("Delaunay should not be called on cache hit")

    with monkeypatch.context() as patcher:
        patcher.setattr(scipy.spatial, "Delaunay", _fail_delaunay)
        mem_hit = convert_to_wgs84_scipy(ds, target=target, cache_dir=cache_dir)["t2m"].values
    np.testing.assert_allclose(mem_hit, baseline, equal_nan=True)

    # Disk cache hit after clearing memory cache.
    clear_curvilinear_weight_cache()
    with monkeypatch.context() as patcher:
        patcher.setattr(scipy.spatial, "Delaunay", _fail_delaunay)
        disk_hit = convert_to_wgs84_scipy(ds, target=target, cache_dir=cache_dir)["t2m"].values
    np.testing.assert_allclose(disk_hit, baseline, equal_nan=True)

    # Corrupt cache file is gracefully rebuilt.
    clear_curvilinear_weight_cache()
    files[0].write_bytes(b"corrupt")
    rebuilt = convert_to_wgs84_scipy(ds, target=target, cache_dir=cache_dir)["t2m"].values
    np.testing.assert_allclose(rebuilt, baseline, equal_nan=True)


# ---------------------------------------------------------------------------
# 2. expand_elmindex_to_wrf_grid: selective variable expansion
# ---------------------------------------------------------------------------


def _write_coupled_wrf_mesh(path: Path, ny: int = 3, nx: int = 4) -> None:
    lat = np.linspace(25.0, 27.0, ny)[:, None] * np.ones((1, nx))
    lon = np.ones((ny, 1)) * np.linspace(105.0, 108.0, nx)[None, :]
    ds = xr.Dataset(
        {
            "XLAT": (("Time", "south_north", "west_east"), lat[None, :, :]),
            "XLONG": (("Time", "south_north", "west_east"), lon[None, :, :]),
            "T2": (("Time", "south_north", "west_east"), np.zeros((1, ny, nx))),
        },
        attrs={"MAP_PROJ": 1, "DX": 10000.0, "DY": 10000.0},
    )
    ds.to_netcdf(path)


def _write_elmindex_colm_file(path: Path, ny: int = 3, nx: int = 4) -> None:
    n_elm = ny * nx
    elmindex = np.arange(1, n_elm + 1, dtype=np.int32)
    times = pd.date_range("2022-03-01", periods=2, freq="D")
    ds = xr.Dataset(
        {
            "elmindex": (("element",), elmindex),
            "f_tref": (("time", "element"), np.full((2, n_elm), 290.0)),
            "f_sr": (("time", "element"), np.full((2, n_elm), 20.0)),
            "f_xy_solarin": (("time", "element"), np.full((2, n_elm), 100.0)),
            "f_unused_1": (("time", "element"), np.full((2, n_elm), 1.0)),
            "f_unused_2": (("time", "element"), np.full((2, n_elm), 2.0)),
            "time_bnds": (("time", "bnds"), np.array([[0.0, 1.0], [1.0, 2.0]])),
        },
        coords={"time": times},
    )
    ds.to_netcdf(path)


def test_expand_elmindex_selective_variables_and_fallback(tmp_path: Path):
    wrf_path = tmp_path / "wrfout_d01_2022-03-01_00:00:00"
    colm_path = tmp_path / "colm_hist.nc"
    _write_coupled_wrf_mesh(wrf_path)
    _write_elmindex_colm_file(colm_path)

    with xr.open_dataset(colm_path) as ds:
        # Selective: only f_tref is expanded; non-element time_bnds is kept; unused vars skipped.
        expanded = expand_elmindex_to_wrf_grid(ds, wrf_path, variables={"f_tref"})
        assert "f_tref" in expanded.data_vars
        assert "time_bnds" in expanded.data_vars
        assert "f_unused_1" not in expanded.data_vars
        assert "f_unused_2" not in expanded.data_vars
        assert expanded["f_tref"].dims == ("time", "south_north", "west_east")
        np.testing.assert_allclose(expanded["f_tref"].values, 290.0)

        # Fallback: variables=None expands all element variables.
        full = expand_elmindex_to_wrf_grid(ds, wrf_path, variables=None)
        assert {"f_tref", "f_sr", "f_xy_solarin", "f_unused_1", "f_unused_2"} <= set(full.data_vars)

        # Fallback: unmatched variable name expands all element variables.
        unmatched = expand_elmindex_to_wrf_grid(ds, wrf_path, variables={"does_not_exist"})
        assert {"f_tref", "f_unused_1", "f_unused_2"} <= set(unmatched.data_vars)


def test_selection_mixin_select_var_selective_colm_compute(tmp_path: Path):
    wrf_path = tmp_path / "wrfout_d01_2022-03-01_00:00:00"
    colm_path = tmp_path / "colm_hist.nc"
    _write_coupled_wrf_mesh(wrf_path)
    _write_elmindex_colm_file(colm_path)

    class _Proc(SelectionMixin, ProcessingTransformMixin):
        def __init__(self):
            self.item = "Surface_Albedo"
            self.sim_source = "CoLM_case"
            self.CoLM_case_model = "CoLM"
            self.CoLM_case_mesh_file = str(wrf_path)
            self.CoLM_case_compute = "ds['f_sr'] / ds['f_xy_solarin']"
            self.CoLM_case_varunit = "-"
            self.sim_varunit = "-"

    proc = _Proc()
    expand_set = proc._elmindex_expand_vars(["Surface_Albedo"], "sim")
    assert expand_set is not None
    assert {"f_sr", "f_xy_solarin"} <= {n.casefold() for n in expand_set}
    assert "f_unused_1" not in {n.casefold() for n in expand_set}

    selected = proc.select_var(2022, 2022, "Day", str(colm_path), ["Surface_Albedo"], "sim")
    np.testing.assert_allclose(selected.values, 0.2, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. unstructured._overlaps & _overlaps_vectorized parity
# ---------------------------------------------------------------------------


def _quad_mesh(side: int = 18, x0: float = 5.013, y0: float = 45.017, step: float = 0.023):
    xs = x0 + np.arange(side + 1) * step
    ys = y0 + np.arange(side + 1) * step
    vx, vy = np.meshgrid(xs, ys)
    verts = np.column_stack((vx.ravel(), vy.ravel()))
    idx = np.arange((side + 1) ** 2).reshape(side + 1, side + 1)
    conn = np.column_stack((idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()))
    area = np.linspace(1.0, 2.5, len(conn))
    valid = np.ones(len(conn), dtype=bool)
    valid[::17] = False
    return verts, conn, area, valid


def test_overlaps_vectorized_parity_quad_and_triangle():
    verts, conn, area, valid = _quad_mesh(side=18)
    cells = np.flatnonzero(valid)
    assert len(cells) >= 256

    # Explicit target grid (non-aligned boundaries so single- and multi-pixel paths both run).
    tlat = np.arange(45.05, 45.55, 0.1)
    tlon = np.arange(5.05, 5.55, 0.1)
    polys = ((int(c), unstructured._polygon(verts[conn[c]])) for c in cells)
    lat_ref, lon_ref, mat_ref = unstructured._overlaps(polys, area, 0.1, (tlat, tlon))
    lat_vec, lon_vec, mat_vec = unstructured._overlaps_vectorized(verts, conn, cells, area, 0.1, (tlat, tlon))
    np.testing.assert_array_equal(lat_vec, lat_ref)
    np.testing.assert_array_equal(lon_vec, lon_ref)
    np.testing.assert_allclose(mat_vec.toarray(), mat_ref.toarray(), atol=1e-12, rtol=1e-12)

    # Auto regional target (target=None) with triangles.
    tri_conn = np.vstack([conn[:, [0, 1, 2]], conn[:, [0, 2, 3]]])
    tri_area = np.linspace(0.5, 1.5, len(tri_conn))
    tri_cells = np.arange(len(tri_conn))
    polys_t = ((int(c), unstructured._polygon(verts[tri_conn[c]])) for c in tri_cells)
    lat_tr, lon_tr, mat_tr = unstructured._overlaps(polys_t, tri_area, 0.1, None)
    lat_tv, lon_tv, mat_tv = unstructured._overlaps_vectorized(verts, tri_conn, tri_cells, tri_area, 0.1, None)
    np.testing.assert_allclose(lat_tv, lat_tr, atol=1e-12)
    np.testing.assert_allclose(lon_tv, lon_tr, atol=1e-12)
    np.testing.assert_allclose(mat_tv.toarray(), mat_tr.toarray(), atol=1e-12, rtol=1e-12)


def test_overlaps_vectorized_long_edges_and_invalid_polygon():
    # Long edges (> 0.05 deg) go through exact _polygon edge subdivision.
    verts, conn, area, valid = _quad_mesh(side=18, x0=10.1, y0=20.1, step=0.2)
    cells = np.flatnonzero(valid)
    polys = ((int(c), unstructured._polygon(verts[conn[c]])) for c in cells)
    lat_ref, lon_ref, mat_ref = unstructured._overlaps(polys, area, 0.5, None)
    lat_vec, lon_vec, mat_vec = unstructured._overlaps_vectorized(verts, conn, cells, area, 0.5, None)
    np.testing.assert_allclose(lat_vec, lat_ref, atol=1e-12)
    np.testing.assert_allclose(lon_vec, lon_ref, atol=1e-12)
    np.testing.assert_allclose(mat_vec.toarray(), mat_ref.toarray(), atol=1e-12, rtol=1e-12)

    # Degenerate zero-area triangle must raise identically.
    bad_verts = np.array([[10.0, 20.0], [10.01, 20.0], [10.02, 20.0]])
    bad_conn = np.zeros((300, 3), dtype=np.int64)
    bad_conn[:] = [0, 1, 2]
    with pytest.raises(ValueError, match="Invalid source cell polygon"):
        unstructured._overlaps_vectorized(bad_verts, bad_conn, np.arange(300), np.ones(300), 0.1, None)


def test_overlaps_vectorized_via_conservative_target_with_cache(tmp_path: Path):
    verts, conn, area, valid = _quad_mesh(side=18)
    cache_dir = tmp_path / "weights"
    lat1, lon1, w1 = unstructured.conservative_target(verts, conn, area, valid, 0.1, cache_dir=cache_dir)
    assert (cache_dir).is_dir() and len(list(cache_dir.glob("regional-*.npz"))) == 1
    with patch.object(unstructured, "_overlaps_vectorized", side_effect=AssertionError("expected cache hit")):
        lat2, lon2, w2 = unstructured.conservative_target(verts, conn, area, valid, 0.1, cache_dir=cache_dir)
    np.testing.assert_array_equal(lat2, lat1)
    np.testing.assert_array_equal(lon2, lon1)
    np.testing.assert_allclose(w2.covered_area, w1.covered_area)
