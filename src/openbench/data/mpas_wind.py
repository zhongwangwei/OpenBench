"""Reconstruct a single MPAS model level from native normal velocities."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import xarray as xr


EAST = "Model_Level_Eastward_Wind"
NORTH = "Model_Level_Northward_Wind"
SPEED = "Model_Level_Wind_Speed"
WIND_FIELDS = (EAST, NORTH, SPEED)


def _field(ds, name, *dims):
    if name not in ds.variables:
        raise ValueError(f"Missing MPAS {name}")
    field = ds[name]
    if (field.dims if hasattr(field, "dims") else field.dimensions) != dims:
        raise ValueError(f"Expected MPAS {name}{dims}")
    return field


def _values(field):
    values = field[:]
    if np.ma.is_masked(values):
        return values.astype(float).filled(np.nan)
    return np.asarray(values)


def _connectivity(field, active, name):
    # xarray may decode integer fill values as NaN. Only padding may be missing.
    raw = np.ma.filled(field[:], 0)
    dtype = getattr(field, "encoding", {}).get("dtype", raw.dtype)
    if raw.shape != active.shape or np.dtype(dtype).kind not in "iu":
        raise ValueError(f"Invalid MPAS {name}")
    values = np.where(active, raw, 0)
    if values.dtype.kind == "f" and (not np.isfinite(values).all() or (values != np.floor(values)).any()):
        raise ValueError(f"Invalid MPAS {name}")
    return values.astype(np.int64, copy=False)


class WindStencil:
    """One producer-supplied stencil for the native history stream."""

    def __init__(self, mesh, level):
        self.level = level
        self.geometry = {}
        for position in ("Cell", "Edge"):
            dim = f"n{position}s"
            for name in (f"indexTo{position}ID", f"lat{position}", f"lon{position}"):
                target = _field(mesh, name, dim)
                values = _values(target)
                if name.startswith("index"):
                    if values.dtype.kind not in "iu" or np.unique(values).size != values.size:
                        raise ValueError(f"Expected unique integer {name}")
                elif (
                    not np.isfinite(values).all()
                    or not _radians(target)
                    or np.any(abs(values) > (np.pi / 2 if name.startswith("lat") else 2 * np.pi) + 1e-6)
                ):
                    raise ValueError(f"Invalid MPAS {name} in radians")
                self.geometry[name] = ((dim,), values)
        self.valid = _values(_field(mesh, "bdyMaskCell", "nCells")) == 0
        counts = _connectivity(_field(mesh, "nEdgesOnCell", "nCells"), self.valid, "nEdgesOnCell")
        edges = _field(mesh, "edgesOnCell", "nCells", "maxEdges")
        if np.any((counts[self.valid] < 3) | (counts[self.valid] > edges.shape[1])):
            raise ValueError("Invalid nEdgesOnCell")
        self.active = self.valid[:, None] & (np.arange(edges.shape[1]) < counts[:, None])
        links = _connectivity(edges, self.active, "edgesOnCell")
        self.geometry["nEdgesOnCell"] = (("nCells",), counts)
        self.geometry["edgesOnCell"] = (("nCells", "maxEdges"), links)
        used = links[self.active]
        ordered = np.sort(links, axis=1)
        if np.any((used < 1) | (used > len(self.geometry["indexToEdgeID"][1]))) or np.any(
            (ordered[:, 1:] > 0) & (ordered[:, 1:] == ordered[:, :-1])
        ):
            raise ValueError("Invalid edgesOnCell")
        self.indices = np.where(self.active, links - 1, 0)
        weights = _field(mesh, "coeffs_reconstruct", "nCells", "maxEdges", "R3")
        if weights.shape[-1] != 3 or getattr(weights, "units", "1") not in ("1", "unitless"):
            raise ValueError("Invalid MPAS coeffs_reconstruct")
        coeffs = np.where(self.active[:, :, None], _values(weights), 0.0).astype(float, copy=False)
        if not np.isfinite(coeffs).all() or not coeffs[self.valid].any(axis=(1, 2)).all():
            raise ValueError("Invalid MPAS coeffs_reconstruct on interior cells")
        lon = self.geometry["lonCell"][1].astype(float)[:, None]
        lat = self.geometry["latCell"][1].astype(float)[:, None]
        x, y, z = np.moveaxis(coeffs, -1, 0)
        self.east = y * np.cos(lon) - x * np.sin(lon)
        self.north = z * np.cos(lat) - (x * np.cos(lon) + y * np.sin(lon)) * np.sin(lat)

    def validate(self, history):
        u = _field(history, "u", "Time", "nEdges", "nVertLevels")
        level = self.level
        if isinstance(level, bool) or not isinstance(level, (int, np.integer)) or not 0 <= level < u.shape[2]:
            raise ValueError(f"MPAS wind_level must be a zero-based model level below {u.shape[2]}")
        if getattr(u, "units", "").lower().translate(str.maketrans("", "", " ^{}")) not in {"ms-1", "m/s"}:
            raise ValueError("Expected MPAS u in m s-1")
        for name, (dims, values) in self.geometry.items():
            source = _field(history, name, *dims)
            if name in {"nEdgesOnCell", "edgesOnCell"}:
                actual = _connectivity(source, self.valid if name == "nEdgesOnCell" else self.active, name)
            else:
                actual = _values(source)
            if (name.startswith(("lat", "lon")) and not _radians(source)) or not np.array_equal(values, actual):
                raise ValueError(f"MPAS {name} does not match the mesh")
        return u

    def components(self, u, start, stop):
        east, north = np.full((2, stop - start, len(self.valid)), np.nan)
        for i, t in enumerate(range(start, stop)):
            row = u[t, :, self.level]
            values = np.asarray(np.ma.filled(row.astype(float), np.nan))[self.indices]
            values[~self.active] = 0
            values[~np.isfinite(values)] = np.nan
            east[i] = np.einsum("ij,ij->i", values, self.east)
            north[i] = np.einsum("ij,ij->i", values, self.north)
        east[:, ~self.valid] = north[:, ~self.valid] = np.nan
        return east, north


def _radians(field):
    return getattr(field, "units", "").lower() in ("rad", "radian", "radians")


def reconstruct_wind(history: xr.Dataset, mesh: xr.Dataset, *, level: int) -> xr.Dataset:
    """Return east and north winds at a zero-based model level on interior cells."""
    import xarray as xr

    stencil = WindStencil(mesh, level)
    u = stencil.validate(history)
    east, north = stencil.components(u, 0, len(u))
    out = xr.Dataset(
        coords={k: mesh[k] for k in ("latCell", "lonCell", "indexToCellID", "bdyMaskCell")},
        attrs={"level_index": int(level)},
    )
    for name, data in (("uReconstructZonal", east), ("uReconstructMeridional", north)):
        out[name] = (("Time", "nCells"), data, {"units": "m s-1"})
    if "Time" in history.coords:
        out = out.assign_coords(Time=history.Time)
    if "xtime" in history:
        out = out.assign_coords(xtime=history.xtime)
    return out
