"""Nearest-cell sampling and conservative remapping of spherical cells."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from openbench.util.netcdf import write_file_atomic

OVERLAP_VERSION = "cell-overlap-v3"


def _sphere(lat, lon):
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


class CellLocator:
    """Locate ordinary point samples on a spherical mesh, without routing semantics."""

    @classmethod
    def from_field(cls, data, lat="lat", lon="lon", *, target_count, tolerance=None):
        from openbench.data.coordinates import cell_validity

        y, x = data[lat], data[lon]
        if y.ndim == 1 and "valid" in data and data["valid"].dims == y.dims:
            valid = cell_validity(data["valid"].values)
        else:
            valid = np.ones(y.size, bool)
        return cls(y.values.ravel(), x.values.ravel(), valid, target_count=target_count, tolerance=tolerance)

    def __init__(self, lat, lon, valid, *, tolerance=None, target_count=None):
        if np.ndim(lat) != 1 or np.shape(lat) != np.shape(lon) or np.shape(valid) != np.shape(lat):
            raise ValueError("Cell latitudes, longitudes and mask must be matching vectors")
        points = _sphere(lat, lon)
        if len(points) < 2:
            raise ValueError("At least two cell centers are required to determine local spacing")
        if not (np.all(np.abs(lat) <= 90) and np.all(np.abs(lon) <= 360)):
            raise ValueError("Invalid geographic cell center coordinates")
        # Keep masked centers in the tree so points cannot snap across coastlines.
        self._valid = np.asarray(valid, dtype=bool)
        self._tree = cKDTree(points)
        if target_count is not None and target_count * 4 < len(points):
            # A global duplicate check still applies when only a few cells need spacing.
            ordered = points[np.lexsort(points.T)]
            duplicate = (ordered[1:] == ordered[:-1]).all(axis=1).any()
            self._spacing = None
        else:
            self._spacing = self._tree.query(points, k=[2])[0][:, 0]
            duplicate = np.any(self._spacing == 0)
        if duplicate:
            raise ValueError("Duplicate cell centers")
        self._limit = np.inf if tolerance is None else 2 * np.sin(np.deg2rad(min(float(tolerance), 180)) / 2)

    def _inside_vertex_ring(self, points):
        # Near a shared vertex, six triangular cells can surround the query
        # even when its distance exceeds the shortest centre-to-centre edge.
        centers = self._tree.data
        _, ring = self._tree.query(points, k=6)
        # Sort around the query in its tangent plane, including across the date line.
        east = np.cross(points, centers[ring[:, 0]])
        north = np.cross(points, east)
        neighbors = centers[ring]
        angles = np.arctan2((neighbors @ north[..., None])[..., 0], (neighbors @ east[..., None])[..., 0])
        order = angles.argsort(axis=1)
        angles = np.take_along_axis(angles, order, axis=1)
        gaps = np.diff(angles, axis=1, append=angles[:, :1] + 2 * np.pi)
        enclosed = gaps.max(axis=1) < np.pi
        if enclosed.any():
            # Each successive centre must be among the three nearest neighbours.
            cycle = np.take_along_axis(ring[enclosed], order[enclosed], axis=1)
            adjacent = self._tree.query(centers[cycle], k=4)[1][:, :, 1:]
            enclosed[enclosed] = (adjacent == np.roll(cycle, -1, axis=1)[..., None]).any(axis=2).all(axis=1)
        return enclosed

    def query(self, lat, lon):
        """Return flat arrays of nearest indices, distance acceptance and mask validity."""
        lat, lon = np.broadcast_arrays(lat, lon)
        points = _sphere(lat.ravel(), lon.ravel())
        distance, index = self._tree.query(points)
        if self._spacing is None:
            spacing = self._tree.query(self._tree.data[index], k=[2])[0][:, 0]
        else:
            spacing = self._spacing[index]
        supported = distance <= spacing
        near = ~supported & (distance <= self._limit) & (distance < 2 * spacing)
        if self._tree.n >= 6 and near.any():
            supported[near] = self._inside_vertex_ring(points[near])
        return index, supported & (distance <= self._limit), self._valid[index]

    def target_indices(self, lat, lon):
        """Map target rows without materializing a full grid of 3D query points."""
        indices = np.empty((len(lat), len(lon)), dtype=np.intp)
        for row, latitude in enumerate(lat):
            nearest, supported, valid = self.query(latitude, lon)
            indices[row] = np.where(supported & valid, nearest, -1)
        return indices


@dataclass(frozen=True)
class AreaWeights:
    """Sparse target-by-source overlaps in m² for intensive fields."""

    matrix: csr_matrix
    shape: tuple[int, int]

    @property
    def covered_area(self):
        return np.asarray(self.matrix.sum(axis=1)).reshape(self.shape)

    def _values(self, values):
        values = np.ma.asarray(values, dtype=float).filled(np.nan)
        if values.ndim != 2 or values.shape[1] != self.matrix.shape[1]:
            raise ValueError(f"Expected (time, {self.matrix.shape[1]}) cell values")
        return values

    def coverage(self, values):
        """Available source area per time and pixel, excluding missing samples."""
        area = self.matrix @ np.isfinite(self._values(values)).T
        return area.T.reshape(len(values), *self.shape)

    def apply(self, values):
        """Return area means over finite support, leaving uncovered pixels missing."""
        values = self._values(values)
        area = self.coverage(values)
        total = self.matrix @ np.where(np.isfinite(values), values, 0.0).T
        return np.divide(total.T.reshape(area.shape), area, where=area > 0, out=np.full_like(area, np.nan))


def _polygon(vertices):
    from shapely.geometry import Polygon

    if len(vertices) > 3 and np.array_equal(vertices[0], vertices[-1]):
        vertices = vertices[:-1]
    poles = np.flatnonzero(np.abs(vertices[:, 1]) == 90)
    if not poles.size and np.ptp(vertices[:, 0]) >= 180 - 1e-10:
        # An edge between opposite meridians passes through a pole.
        gap = np.diff(vertices[:, 0], append=vertices[0, 0]) % 360
        through = np.flatnonzero(np.abs(gap - 180) < 1e-10)
        if through.size > 1:
            raise ValueError("Multiple pole crossings in source cell")
        if through.size:
            i = through[0]
            latitude = vertices[i, 1] + vertices[(i + 1) % len(vertices), 1]
            if abs(latitude) < 1e-10:
                raise ValueError("Ambiguous antipodal source cell edge")
            vertices = np.insert(vertices, i + 1, [0, np.sign(latitude) * 90], axis=0)
            poles = np.array([i + 1])
    if poles.size > 1:
        raise ValueError("Multiple pole vertices in source cell")

    # Approximate great-circle edges by chords at <=0.05° in cylindrical equal-area coordinates.
    xyz = _sphere(vertices[:, 1], vertices[:, 0])
    if poles.size:
        xyz[poles, :2] = 0  # cos(π/2) leaves a spurious longitude-dependent tilt.
    delta = np.roll(xyz, -1, axis=0) - xyz
    n = np.maximum(1, np.ceil(np.linalg.norm(delta, axis=1) / np.deg2rad(0.05)).astype(int))
    points = np.concatenate([p + np.arange(k)[:, None] / k * d for p, d, k in zip(xyz, delta, n)])
    x, y, z = points.T
    lon = np.rad2deg(np.arctan2(y, x))
    height = z / np.linalg.norm(points, axis=1)
    if poles.size:
        # The two incident meridians meet at the pole, where longitude is undefined.
        index = n[: poles[0]].sum()
        lon = np.unwrap(np.roll(lon, -index)[1:], period=360)
        height = np.roll(height, -index)[1:]
        pole = np.sign(z[index])
        lon, height = np.r_[lon, lon[-1], lon[0]], np.r_[height, pole, pole]
    elif np.ptp(lon) >= 180:
        lon = np.unwrap(np.r_[lon, lon[0]], period=360)
        if abs(lon[-1] - lon[0]) > 180:
            # A full winding encloses a pole. Close along the cap, not across the cell.
            if not (np.all(z > 0) or np.all(z < 0)):
                raise ValueError("Ambiguous polar source cell")
            pole = np.sign(z[0])
            lon, height = np.r_[lon, lon[-1], lon[0]], np.r_[height, height[0], pole, pole]
        else:
            lon = lon[:-1]
    # A cell that only touches the seam belongs on one side regardless of vertex order.
    left, right = lon.min(), lon.max()
    if right <= -180:
        lon += 360
    elif left >= 180:
        lon -= 360
    polygon = Polygon(np.column_stack((lon, height)))
    if not polygon.is_valid or polygon.area <= 0 or right - left > 360 + 1e-9:
        raise ValueError("Invalid source cell polygon")
    return polygon


_DEFAULT_POLYGON = _polygon
_VECTORIZED_CHUNK_SIZE = 8192
_MAX_DIRECT_EDGE_RAD = np.deg2rad(0.05)


def _finalize_overlaps(rows, cols, data, x, lat_edges, i0, i1, j0, j1, n_cells, target):
    pixels = np.asarray(rows, dtype=np.int64)
    if target is None:
        lat = (lat_edges[j0:j1] + lat_edges[j0 + 1 : j1 + 1]) / 2
        lon = (x[i0:i1] + x[i0 + 1 : i1 + 1]) / 2
        stride = len(x) - 1
        pixels -= j0 * stride + i0
        if stride != len(lon):
            for start in range(0, len(pixels), 65536):
                block = pixels[start : start + 65536]
                block -= (block // stride) * (stride - len(lon))
    else:
        lat, lon = target
    matrix = csr_matrix(
        (np.asarray(data, dtype=np.float64), (pixels, np.asarray(cols, dtype=np.int64))),
        shape=(len(lat) * len(lon), n_cells),
    )
    return lat, lon, matrix


def _grid_axes(resolution, target):
    if target is None:
        x = np.minimum(np.arange(np.ceil(360 / resolution) + 1) * resolution - 180, 180)
        lat_edges = np.minimum(np.arange(np.ceil(180 / resolution) + 1) * resolution - 90, 90)
        return x, lat_edges, np.sin(np.deg2rad(lat_edges)), len(x), 0, len(lat_edges), 0
    lat, lon = target
    x = np.clip(np.r_[lon - resolution / 2, lon[-1] + resolution / 2], -180, 180)
    lat_edges = np.clip(np.r_[lat - resolution / 2, lat[-1] + resolution / 2], -90, 90)
    return x, lat_edges, np.sin(np.deg2rad(lat_edges)), 0, len(x) - 1, 0, len(lat_edges) - 1


def _overlaps(polygons, area, resolution, target):
    import shapely

    x, lat_edges, y, i0, i1, j0, j1 = _grid_axes(resolution, target)
    stride = len(x) - 1
    rows, cols, data = array("q"), array("q"), array("d")
    west, east = x - 360, x + 360
    # A few ulps from the spherical projection must not turn edge contact into finite coverage.
    dx, dy = 8 * np.spacing(360.0), 8 * np.spacing(1.0)
    for cell, poly in polygons:
        left, bottom, right, top = poly.bounds
        left, right = left + dx, right - dx
        bottom, top = bottom + dy, top - dy
        first, last = 0, stride
        low, high = 0, len(y) - 1
        if target is None:
            # Clip roundoff at grid-aligned vertices before flattening the regional pixel indices.
            if left >= -180 and right <= 180:
                first = int(np.floor((left + 180) / resolution))
                last = int(np.ceil((right + 180) / resolution))
            south, north = np.rad2deg(np.arcsin([bottom, top]))
            low = int(np.floor((south + 90) / resolution))
            high = int(np.ceil((north + 90) / resolution))
            i0, i1 = min(i0, first), max(i1, last)
            j0, j1 = min(j0, low), max(j1, high)
        low = max(low, int(y.searchsorted(bottom, side="right")) - 1)
        high = min(high, int(y.searchsorted(top)))
        polygon_area = poly.area
        # Intersect both sides in the same unwrapped frame and normalise just once.
        axes = (x, east) if right > 180 else (x, west) if left < -180 else (x,)
        if len(axes) == 1:
            axis = axes[0]
            a_lo = max(first, int(axis.searchsorted(left, side="right")) - 1)
            a_hi = min(last, int(axis.searchsorted(right)))
            if (
                a_hi - a_lo == 1
                and high - low == 1
                and left >= axis[a_lo]
                and right <= axis[a_hi]
                and bottom >= y[low]
                and top <= y[high]
            ):
                rows.append(low * stride + a_lo)
                cols.append(cell)
                data.append(float(area[cell]))
                continue
        start = len(data)
        total = 0.0
        for axis in axes:
            a_lo = max(first, int(axis.searchsorted(left, side="right")) - 1)
            a_hi = min(last, int(axis.searchsorted(right)))
            if a_hi <= a_lo or high <= low:
                continue
            ii, jj = np.meshgrid(np.arange(a_lo, a_hi), np.arange(low, high), indexing="ij")
            ii_f, jj_f = ii.ravel(), jj.ravel()
            boxes = shapely.box(axis[ii_f], y[jj_f], axis[ii_f + 1], y[jj_f + 1])
            overlaps = shapely.area(shapely.intersection(poly, boxes))
            keep = overlaps > polygon_area * 1e-14
            if keep.any():
                ov_keep = overlaps[keep]
                total += float(ov_keep.sum())
                for r_i, c_j, ov in zip(ii_f[keep], jj_f[keep], ov_keep):
                    rows.append(int(c_j) * stride + int(r_i))
                    cols.append(cell)
                    data.append(float(ov))
        if target is None and not np.isclose(total, polygon_area, atol=0.0, rtol=1e-8):
            raise ValueError(f"Incomplete area coverage for source cell {cell}")
        # Cropping must not move the out-of-domain part of a cell into the remaining pixels.
        denominator = polygon_area if target is not None else total
        scale = area[cell] / denominator
        for k in range(start, len(data)):
            data[k] *= scale

    return _finalize_overlaps(rows, cols, data, x, lat_edges, i0, i1, j0, j1, len(area), target)


def _triangle_shoelace_area(lon_v: np.ndarray, y_v: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(
        (lon_v[:, 1] - lon_v[:, 0]) * (y_v[:, 2] - y_v[:, 0]) - (lon_v[:, 2] - lon_v[:, 0]) * (y_v[:, 1] - y_v[:, 0])
    )


def _overlaps_vectorized(vertices, connectivity, cells, area, resolution, target):
    """Chunked Shapely 2.x fast path using direct projection, single-pixel bypass, and STRtree."""
    import shapely

    x, lat_edges, y, i0, i1, j0, j1 = _grid_axes(resolution, target)
    stride = len(x) - 1
    n_y = len(y) - 1
    dx, dy = 8 * np.spacing(360.0), 8 * np.spacing(1.0)
    rows_parts: list[np.ndarray] = []
    cols_parts: list[np.ndarray] = []
    data_parts: list[np.ndarray] = []
    antimeridian_polys: list[tuple[int, object]] = []

    for start in range(0, len(cells), _VECTORIZED_CHUNK_SIZE):
        chunk_cells = cells[start : start + _VECTORIZED_CHUNK_SIZE]
        links = connectivity[chunk_cells]
        counts = (links >= 0).sum(axis=1)
        batch_cell_parts: list[np.ndarray] = []
        batch_poly_parts: list[np.ndarray] = []
        batch_bounds_parts: list[np.ndarray] = []
        complex_mask = np.ones(len(chunk_cells), dtype=bool)

        for k in np.unique(counts):
            if k <= 0:
                continue
            k_pos = np.flatnonzero((counts == k) & (np.all(links[:, :k] >= 0, axis=1)))
            if not k_pos.size:
                continue
            k_cells = chunk_cells[k_pos]
            verts_k = vertices[links[k_pos, :k]]
            lon_k = verts_k[..., 0].astype(np.float64, copy=False)
            lat_k = verts_k[..., 1].astype(np.float64, copy=False)

            simple = (
                np.all(np.abs(lat_k) < 89.5, axis=1)
                & (lon_k.min(axis=1) > -180.0 + 1e-9)
                & (lon_k.max(axis=1) < 180.0 - 1e-9)
                & (np.ptp(lon_k, axis=1) < 180.0 - 1e-9)
            )
            if k > 3:
                simple &= ~np.all(verts_k[:, 0] == verts_k[:, -1], axis=1)
            # Only bypass _polygon edge subdivision when every chord is already <= 0.05 deg.
            if simple.any():
                s_idx = np.flatnonzero(simple)
                lat_r = np.deg2rad(lat_k[s_idx])
                lon_r = np.deg2rad(lon_k[s_idx])
                cos_lat = np.cos(lat_r)
                sx = cos_lat * np.cos(lon_r)
                sy = cos_lat * np.sin(lon_r)
                sz = np.sin(lat_r)
                d2 = (
                    (np.roll(sx, -1, axis=1) - sx) ** 2
                    + (np.roll(sy, -1, axis=1) - sy) ** 2
                    + (np.roll(sz, -1, axis=1) - sz) ** 2
                )
                simple[s_idx] = d2.max(axis=1) <= _MAX_DIRECT_EDGE_RAD**2

            if not simple.any():
                continue
            complex_mask[k_pos[simple]] = False
            s_cells = k_cells[simple]
            s_lon = lon_k[simple]
            s_y = np.sin(np.deg2rad(lat_k[simple]))
            left = s_lon.min(axis=1) + dx
            right = s_lon.max(axis=1) - dx
            bottom = s_y.min(axis=1) + dy
            top = s_y.max(axis=1) - dy

            if target is None:
                first = np.floor((left + 180.0) / resolution).astype(np.int64)
                last = np.ceil((right + 180.0) / resolution).astype(np.int64)
                south = np.rad2deg(np.arcsin(np.clip(bottom, -1.0, 1.0)))
                north = np.rad2deg(np.arcsin(np.clip(top, -1.0, 1.0)))
                low = np.floor((south + 90.0) / resolution).astype(np.int64)
                high = np.ceil((north + 90.0) / resolution).astype(np.int64)
                i0 = min(i0, int(first.min()))
                i1 = max(i1, int(last.max()))
                j0 = min(j0, int(low.min()))
                j1 = max(j1, int(high.max()))
            else:
                first = np.zeros(len(s_cells), dtype=np.int64)
                last = np.full(len(s_cells), stride, dtype=np.int64)
                low = np.zeros(len(s_cells), dtype=np.int64)
                high = np.full(len(s_cells), n_y, dtype=np.int64)

            p_i0 = np.maximum(first, np.searchsorted(x, left, side="right") - 1)
            p_i1 = np.minimum(last, np.searchsorted(x, right))
            p_j0 = np.maximum(low, np.searchsorted(y, bottom, side="right") - 1)
            p_j1 = np.minimum(high, np.searchsorted(y, top))

            in_bounds = (p_i0 < stride) & (p_i1 > 0) & (p_j0 < n_y) & (p_j1 > 0)
            c_i0 = np.clip(p_i0, 0, stride - 1)
            c_i1 = np.clip(p_i1, 0, stride)
            c_j0 = np.clip(p_j0, 0, n_y - 1)
            c_j1 = np.clip(p_j1, 0, n_y)
            is_single = (
                in_bounds
                & (p_i1 - p_i0 == 1)
                & (p_j1 - p_j0 == 1)
                & (left >= x[c_i0])
                & (right <= x[np.minimum(c_i1, stride)])
                & (bottom >= y[c_j0])
                & (top <= y[np.minimum(c_j1, n_y)])
            )

            if is_single.any():
                if k == 3:
                    if not np.all(_triangle_shoelace_area(s_lon[is_single], s_y[is_single]) > 0.0):
                        raise ValueError("Invalid source cell polygon")
                else:
                    coords_s = np.stack((s_lon[is_single], s_y[is_single]), axis=-1)
                    polys_s = shapely.polygons(coords_s)
                    if not np.all(shapely.is_valid(polys_s) & (shapely.area(polys_s) > 0.0)):
                        raise ValueError("Invalid source cell polygon")
                sc_cells = s_cells[is_single]
                rows_parts.append(p_j0[is_single] * stride + p_i0[is_single])
                cols_parts.append(sc_cells)
                data_parts.append(np.asarray(area[sc_cells], dtype=np.float64))

            multi = ~is_single
            if multi.any():
                coords_m = np.stack((s_lon[multi], s_y[multi]), axis=-1)
                polys_m = shapely.polygons(coords_m)
                if not np.all(shapely.is_valid(polys_m) & (shapely.area(polys_m) > 0.0)):
                    raise ValueError("Invalid source cell polygon")
                batch_cell_parts.append(s_cells[multi])
                batch_poly_parts.append(polys_m)
                batch_bounds_parts.append(np.column_stack((p_i0[multi], p_j0[multi], p_i1[multi], p_j1[multi])))

        if complex_mask.any():
            cx_cells = chunk_cells[complex_mask]
            cx_poly_list = []
            cx_cell_list = []
            cx_bound_list = []
            for c in cx_cells:
                poly = _polygon(vertices[connectivity[c][connectivity[c] >= 0]])
                left, bottom, right, top = poly.bounds
                left, right = left + dx, right - dx
                bottom, top = bottom + dy, top - dy
                if left < -180.0 or right > 180.0:
                    antimeridian_polys.append((int(c), poly))
                    continue
                if target is None:
                    first = int(np.floor((left + 180.0) / resolution))
                    last = int(np.ceil((right + 180.0) / resolution))
                    south, north = np.rad2deg(np.arcsin(np.clip([bottom, top], -1.0, 1.0)))
                    low = int(np.floor((south + 90.0) / resolution))
                    high = int(np.ceil((north + 90.0) / resolution))
                    i0, i1 = min(i0, first), max(i1, last)
                    j0, j1 = min(j0, low), max(j1, high)
                else:
                    first, last, low, high = 0, stride, 0, n_y
                b_i0 = max(first, int(x.searchsorted(left, side="right")) - 1)
                b_i1 = min(last, int(x.searchsorted(right)))
                b_j0 = max(low, int(y.searchsorted(bottom, side="right")) - 1)
                b_j1 = min(high, int(y.searchsorted(top)))
                cx_cell_list.append(int(c))
                cx_poly_list.append(poly)
                cx_bound_list.append((b_i0, b_j0, b_i1, b_j1))
            if cx_poly_list:
                batch_cell_parts.append(np.asarray(cx_cell_list, dtype=np.int64))
                batch_poly_parts.append(np.asarray(cx_poly_list, dtype=object))
                batch_bounds_parts.append(np.asarray(cx_bound_list, dtype=np.int64))

        if not batch_poly_parts:
            continue

        batch_cells = np.concatenate(batch_cell_parts)
        batch_polys = np.concatenate(batch_poly_parts)
        batch_bounds = np.concatenate(batch_bounds_parts)
        poly_areas = shapely.area(batch_polys)

        ci0 = max(0, int(batch_bounds[:, 0].min()))
        cj0 = max(0, int(batch_bounds[:, 1].min()))
        ci1 = min(stride, int(batch_bounds[:, 2].max()))
        cj1 = min(n_y, int(batch_bounds[:, 3].max()))
        if ci1 <= ci0 or cj1 <= cj0:
            if target is None:
                raise ValueError(f"Incomplete area coverage for source cell {int(batch_cells[0])}")
            continue

        ii, jj = np.meshgrid(np.arange(ci0, ci1), np.arange(cj0, cj1), indexing="xy")
        ii_f, jj_f = ii.ravel(), jj.ravel()
        pixel_boxes = shapely.box(x[ii_f], y[jj_f], x[ii_f + 1], y[jj_f + 1])
        tree = shapely.STRtree(pixel_boxes)
        p_idx, b_idx = tree.query(batch_polys, predicate="intersects")
        if p_idx.size:
            ov = shapely.area(shapely.intersection(batch_polys[p_idx], pixel_boxes[b_idx]))
            keep = ov > poly_areas[p_idx] * 1e-14
            p_k = p_idx[keep]
            b_k = b_idx[keep]
            ov_k = ov[keep]
        else:
            p_k = np.empty(0, dtype=np.int64)
            b_k = np.empty(0, dtype=np.int64)
            ov_k = np.empty(0, dtype=np.float64)

        totals = np.bincount(p_k, weights=ov_k, minlength=len(batch_polys))
        if target is None:
            ok = np.isclose(totals, poly_areas, atol=0.0, rtol=1e-8)
            if not ok.all():
                bad = int(batch_cells[np.flatnonzero(~ok)[0]])
                raise ValueError(f"Incomplete area coverage for source cell {bad}")
            denom = totals
        else:
            denom = poly_areas
        if p_k.size:
            cell_k = batch_cells[p_k]
            rows_parts.append(jj_f[b_k].astype(np.int64) * stride + ii_f[b_k].astype(np.int64))
            cols_parts.append(cell_k)
            data_parts.append(ov_k * area[cell_k] / denom[p_k])

    if antimeridian_polys:
        _, _, am_mat = _overlaps(antimeridian_polys, area, resolution, target)
        # Re-project antimeridian rows onto the global stride if target is None.
        if target is None:
            am_coo = am_mat.tocoo()
            am_lat_edges = np.minimum(np.arange(np.ceil(180 / resolution) + 1) * resolution - 90, 90)
            am_x = np.minimum(np.arange(np.ceil(360 / resolution) + 1) * resolution - 180, 180)
            am_i0, am_i1 = 0, len(am_x) - 1
            am_j0, am_j1 = len(am_lat_edges), 0
            for _, poly in antimeridian_polys:
                left, bottom, right, top = poly.bounds
                south, north = np.rad2deg(np.arcsin(np.clip([bottom + dy, top - dy], -1.0, 1.0)))
                am_j0 = min(am_j0, int(np.floor((south + 90.0) / resolution)))
                am_j1 = max(am_j1, int(np.ceil((north + 90.0) / resolution)))
            am_stride = am_i1 - am_i0
            am_rows = (am_coo.row // am_stride + am_j0) * stride + (am_coo.row % am_stride + am_i0)
            i0, i1 = min(i0, am_i0), max(i1, am_i1)
            j0, j1 = min(j0, am_j0), max(j1, am_j1)
            rows_parts.append(am_rows.astype(np.int64))
            cols_parts.append(am_coo.col.astype(np.int64))
            data_parts.append(am_coo.data.astype(np.float64))
        else:
            am_coo = am_mat.tocoo()
            rows_parts.append(am_coo.row.astype(np.int64))
            cols_parts.append(am_coo.col.astype(np.int64))
            data_parts.append(am_coo.data.astype(np.float64))

    rows = np.concatenate(rows_parts) if rows_parts else np.empty(0, dtype=np.int64)
    cols = np.concatenate(cols_parts) if cols_parts else np.empty(0, dtype=np.int64)
    data = np.concatenate(data_parts) if data_parts else np.empty(0, dtype=np.float64)
    return _finalize_overlaps(rows, cols, data, x, lat_edges, i0, i1, j0, j1, len(area), target)


def _digest(*arrays):
    stamp = sha256(OVERLAP_VERSION.encode())
    for a in arrays:
        stamp.update(repr((a.shape, a.dtype.str)).encode())
        stamp.update(np.ascontiguousarray(a))
    return stamp.hexdigest()


def conservative_target(vertices, connectivity, area, valid, resolution, cache_dir=None, *, target=None):
    """Map zero-based polygon connectivity onto a requested grid or global-aligned regional bins."""
    if not np.isfinite(resolution) or not 0 < resolution <= 180:
        raise ValueError("Invalid target resolution")
    cells = np.flatnonzero(valid)
    if not cells.size:
        raise ValueError("No valid cells to remap")
    for start in range(0, len(cells), 65536):
        links = connectivity[cells[start : start + 65536]]
        if np.any(links >= len(vertices)) or np.any((links >= 0).sum(axis=1) < 3):
            raise ValueError("Invalid source cell connectivity")
    if cache_dir is not None:
        axes = () if target is None else target
        key = _digest(vertices, connectivity, area, valid, np.array([resolution], dtype=float), *axes)
        path = Path(cache_dir) / f"regional-{key}.npz"
        try:
            with np.load(path, allow_pickle=False) as cached:
                lat, lon = cached["lat"], cached["lon"]
                components = cached["data"], cached["indices"], cached["indptr"]
                if cached["key"].item() == key and cached["checksum"].item() == _digest(lat, lon, *components):
                    matrix = csr_matrix(components, shape=(lat.size * lon.size, len(area)))
                    matrix.check_format(full_check=True)
                    return lat, lon, AreaWeights(matrix, (lat.size, lon.size))
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass  # Absent or incomplete cache; rebuild from the source geometry below.
    if len(cells) >= 256 and _polygon is _DEFAULT_POLYGON:
        lat, lon, matrix = _overlaps_vectorized(vertices, connectivity, cells, area, resolution, target)
    else:
        polygons = ((c, _polygon(vertices[connectivity[c][connectivity[c] >= 0]])) for c in cells)
        lat, lon, matrix = _overlaps(polygons, area, resolution, target)
    if cache_dir is not None:
        arrays = dict(lat=lat, lon=lon, data=matrix.data, indices=matrix.indices, indptr=matrix.indptr)
        check = _digest(*arrays.values())
        write_file_atomic(path, lambda tmp: np.savez(tmp, key=key, checksum=check, **arrays), suffix=".npz")
    return lat, lon, AreaWeights(matrix, (lat.size, lon.size))
