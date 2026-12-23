"""Regional MPAS geometry, area-conservative and nearest-cell remapping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openbench.util._nc_paths import open_nc_header


def _cells(ds, name):
    if name not in ds.variables:
        raise ValueError(f"Missing MPAS mesh field {name}")
    field = ds[name]
    if field.dimensions == ("nCells",):
        values = field[:]
    elif field.dimensions == ("Time", "nCells") and field.shape[0] == 1:
        values = field[0]
    else:
        raise ValueError(f"Expected a static nCells field for {name}, got {field.dimensions} {field.shape}")
    if np.ma.is_masked(values) or not np.isfinite(values).all():
        raise ValueError(f"Missing or non-finite values in {name}")
    return np.asarray(values)


@dataclass(frozen=True)
class MpasMesh:
    """Cell geometry in mesh-file order, with coordinates in degrees and area in m²."""

    ids: np.ndarray
    valid: np.ndarray
    area: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    vertices: np.ndarray | None = None
    connectivity: np.ndarray | None = None

    @property
    def has_polygons(self):
        return self.vertices is not None and self.connectivity is not None

    def conservative_target(self, resolution: float, cache_dir=None):
        """Return regular-grid coordinates and native-area conservative weights."""
        from openbench.data.unstructured import conservative_target

        if not self.has_polygons:
            raise ValueError("MPAS conservative mapping needs verticesOnCell, nEdgesOnCell, latVertex and lonVertex")
        return conservative_target(self.vertices, self.connectivity, self.area, self.valid, resolution, cache_dir)

    @classmethod
    def from_file(cls, path, *, land_only=True) -> MpasMesh:
        from netCDF4 import Dataset

        with open_nc_header(Dataset, path) as ds:
            ids = _cells(ds, "indexToCellID")
            if ids.dtype.kind not in "iu" or ids.size < 2 or np.unique(ids).size != ids.size:
                raise ValueError("Expected at least two unique integer MPAS indexToCellID values")
            area = _cells(ds, "areaCell")
            lat = np.rad2deg(_cells(ds, "latCell").astype(float))
            lon = np.rad2deg(_cells(ds, "lonCell").astype(float))
            if np.any(area <= 0) or np.any(np.abs(lat) > 90.00001) or np.any(np.abs(lon) > 360.00001):
                raise ValueError("Invalid MPAS areaCell or latCell/lonCell in radians")
            valid = _cells(ds, "bdyMaskCell") == 0
            if land_only:
                valid &= _cells(ds, "landmask") == 1
            vertices = connectivity = None
            if {"verticesOnCell", "nEdgesOnCell", "lonVertex", "latVertex"} <= ds.variables.keys():
                counts = _cells(ds, "nEdgesOnCell")
                links = ds["verticesOnCell"][:]
                if (
                    counts.dtype.kind not in "iu"
                    or links.dtype.kind not in "iu"
                    or links.ndim != 2
                    or links.shape[0] != ids.size
                    or (counts[valid] > links.shape[1]).any()
                ):
                    raise ValueError("Invalid MPAS verticesOnCell or nEdgesOnCell")
                active = (np.arange(links.shape[1]) < counts[:, None]) & valid[:, None]
                links = np.ma.filled(links, 0).astype(np.int64)
                if (links[active] <= 0).any():
                    raise ValueError("Missing MPAS verticesOnCell for active cells")
                connectivity = np.where(active, links - 1, -1)
                vertices = np.ma.column_stack((ds["lonVertex"][:], ds["latVertex"][:])).astype(float).filled(np.nan)
                vertices = np.rad2deg(vertices)
                if (
                    not np.isfinite(vertices).all()
                    or (np.abs(vertices[:, 1]) > 90.00001).any()
                    or (np.abs(vertices[:, 0]) > 360.00001).any()
                    or (connectivity >= len(vertices)).any()
                ):
                    raise ValueError("Invalid MPAS vertex geometry")
                vertices[:, 0] = (vertices[:, 0] + 180) % 360 - 180
        return cls(ids, valid, area, lat.clip(-90, 90), (lon + 180) % 360 - 180, vertices, connectivity)

    def permutation(self, ids):
        """Return source indices in mesh order. The cell sets must match exactly."""
        if np.ma.is_masked(ids):
            raise ValueError("Missing source indexToCellID values")
        ids = np.asarray(ids).ravel()
        if ids.dtype.kind in "iu" and np.array_equal(ids, self.ids):
            return np.arange(ids.size)
        order = np.argsort(ids)
        mesh_order = np.argsort(self.ids)
        if ids.dtype.kind not in "iu" or not np.array_equal(ids[order], self.ids[mesh_order]):
            raise ValueError("Source indexToCellID values do not match the MPAS mesh")
        result = np.empty_like(order)
        result[mesh_order] = order
        return result

    def target(self, resolution: float):
        """Return ascending grid centers and mesh indices, with -1 for unsupported targets.

        Nearest-cell sampling preserves masks but does not conserve integrated fluxes.
        Keep one ascending longitude axis across the date line.
        """
        from openbench.data.unstructured import CellLocator

        if not np.isfinite(resolution) or not 0 < resolution <= 180:
            raise ValueError("Expected a positive grid resolution up to 180 degrees")

        def centers(values, limit):
            first = np.ceil((values.min() + limit) / resolution - 0.5 - 1e-9)
            last = np.floor((values.max() + limit) / resolution - 0.5 + 1e-9)
            if first > last:
                raise ValueError("No grid centers inside the MPAS extent at this resolution")
            return (np.arange(first, last + 1) + 0.5) * resolution - limit

        lat = centers(self.lat, 90)
        lon = centers(np.array([-180, 180]) if np.ptp(self.lon) > 180 else self.lon, 180)
        locator = CellLocator(self.lat, self.lon, self.valid, target_count=len(lat) * len(lon))
        return lat, lon, locator.target_indices(lat, lon)
