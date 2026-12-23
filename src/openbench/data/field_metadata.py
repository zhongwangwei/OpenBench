"""Read metadata from an open xarray field or its parent, without materializing values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from openbench.data.coordinates import field_mesh_location, find_lat_name, find_lon_name, spatial_geometry

if TYPE_CHECKING:
    from xarray import DataArray, Dataset


def declared_missing_values(attrs, encoding) -> tuple[float, ...]:
    """File declarations only. Decoded values may already be masked by the reader."""
    sentinels = set()
    for metadata in (attrs or {}, encoding or {}):
        for key in ("_FillValue", "missing_value"):
            value = metadata.get(key)
            if value is None:
                continue
            for item in np.ravel(value):
                try:
                    numeric = float(item)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(numeric):
                    sentinels.add(numeric)
    return tuple(sorted(sentinels))


@dataclass(frozen=True, eq=False)
class FieldMetadata:
    """A non-owning view. Inspect the parent Dataset for auxiliary time bounds."""

    data: DataArray | Dataset

    @property
    def units(self):
        return self.data.attrs.get("units", "")

    @property
    def missing_values(self) -> tuple[float, ...]:
        return declared_missing_values(self.data.attrs, self.data.encoding)

    @property
    def time_index(self):
        return self.data.indexes.get("time")

    @property
    def calendar(self):
        if "time" in self.data.coords:
            time = self.data.coords["time"]
            return time.encoding.get("calendar") or time.attrs.get("calendar")

    @property
    def bounds_name(self):
        if "time" not in self.data.coords:
            return None
        time = self.data.coords["time"]
        name = time.attrs.get("bounds") or time.encoding.get("bounds")
        if name:
            return name
        variables = getattr(self.data, "variables", self.data.coords)
        return next((key for key in ("time_bnds", "time_bounds") if key in variables), None)

    @property
    def geometry(self) -> str:
        return spatial_geometry(self.data, xarray=True)

    @property
    def mesh_location(self) -> str | None:
        coords = self.data.coords
        lat, lon = find_lat_name(coords), find_lon_name(coords)
        if lat and lon and coords[lat].dims == coords[lon].dims:
            return field_mesh_location(self.data, coords[lat].dims)
        return None

    def station_axes(self) -> tuple[str, str, str, str] | None:
        """Coordinate names and index dimensions for a fixed, directly indexable grid."""
        coords = self.data.coords
        lat, lon = find_lat_name(coords), find_lon_name(coords)
        if not lat or not lon:
            return None
        y, x = coords[lat].dims, coords[lon].dims
        if y == (lat,) and x == (lon,):
            return lat, lon, lat, lon
        if y == x and not any(dim.lower() == "time" for dim in y) and self.geometry in {"curvilinear", "unstructured"}:
            return lat, lon, y[0], y[-1]
        return None
