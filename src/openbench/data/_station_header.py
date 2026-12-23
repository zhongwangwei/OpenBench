"""Read only the coordinates needed for a single-site station list."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from hashlib import blake2s
import json
import logging
import os
from pathlib import Path

from openbench.data._grid_time import CF_UNITS
from openbench.data.coordinates import valid_station_location

from openbench.util._nc_paths import open_nc_header

logger = logging.getLogger(__name__)


class MixedStationLayout(Exception):
    """A supposed station is actually a grid and needs separate discovery."""


@dataclass(frozen=True)
class StationMetadata:
    """Small, file-independent values retained between discovery and station list generation."""

    coords: tuple[float, float] | None
    years: tuple[int, int] | None


class StationIndex:
    """Reuse only measurements made from unchanged files. Never cache station-table rows."""

    def __init__(self, root: Path):
        from openbench.config.user_settings import get_user_config_dir

        self.root = root
        self.resolved_root = root.resolve()
        key = blake2s(os.fsencode(self.resolved_root)).hexdigest()
        self.path = get_user_config_dir() / "cache" / "sim-scan" / f"{key}.json"
        self.rows: dict = {}
        self.used: dict = {}
        try:
            data = json.loads(self.path.read_bytes())
            if isinstance(data, dict) and data.get("version") == 2 and isinstance(data.get("rows"), dict):
                self.rows = data["rows"]
        except (OSError, ValueError, RecursionError):
            pass

    def _key(self, path: Path) -> str:
        # Resolve only the shared root; avoid a filesystem walk for each station.
        if self.root != self.resolved_root and path.is_relative_to(self.root):
            return str(self.resolved_root / path.relative_to(self.root))
        return str(path)

    def lookup(self, path: Path, stamp: tuple[int, ...]) -> tuple[StationMetadata, dict] | None:
        key = self._key(path)
        try:
            saved, lon, lat, start, end, count = self.rows[key]
            if saved != list(stamp) or type(count) is not int or count < 1:
                return None
            if isinstance(lon, bool) or isinstance(lat, bool):
                return None
            coords = None
            if lon is not None or lat is not None:
                if not valid_station_location(lon, lat):
                    return None
                coords = (lon, lat)
            first, last = datetime.fromisoformat(start), datetime.fromisoformat(end)
            if first > last or first.tzinfo or last.tzinfo:
                return None
        except (TypeError, KeyError, ValueError, OverflowError):
            return None
        years = first.year, last.year
        return StationMetadata(coords, years), {
            "time_start": start,
            "time_end": end,
            "years": list(years),
            "time_count": count,
            "has_time": True,
        }

    def remember(self, path: Path, stamp: tuple[int, ...], metadata: StationMetadata, coverage: dict) -> None:
        if not metadata.years or list(metadata.years) != coverage.get("years") or not coverage.get("time_count"):
            return
        if metadata.coords is None:
            lon = lat = None
        else:
            lon, lat = metadata.coords
            if not valid_station_location(lon, lat):
                return
        self.used[self._key(path)] = [
            list(stamp),
            lon,
            lat,
            coverage["time_start"],
            coverage["time_end"],
            coverage["time_count"],
        ]

    def save(self) -> None:
        if self.used == self.rows:
            return
        from openbench.util.netcdf import write_file_atomic

        try:
            data = json.dumps({"version": 2, "rows": self.used}, allow_nan=False)
            write_file_atomic(self.path, lambda p: p.write_text(data, encoding="utf-8"))
        except (OSError, TypeError, ValueError) as exc:
            logger.debug("Could not save station metadata index: %s", exc)


def fast_station_header(path: Path) -> tuple[StationMetadata, dict] | None:
    """Return None when the full CF decoder must validate the file."""
    import netCDF4
    import numpy as np

    try:
        with open_nc_header(netCDF4.Dataset, str(path), "r") as nc:
            axis = nc.variables["time"]
            if axis.dimensions != ("time",) or not len(axis):
                return None
            units = getattr(axis, "units", "")
            calendar = getattr(axis, "calendar", "standard")
            if calendar not in {"standard", "gregorian", "proleptic_gregorian"} or not CF_UNITS.fullmatch(units):
                return None
            coordinates = []
            allowed_dims = {"time"}
            if "lon" in nc.variables and "lat" in nc.variables:
                coordinates = [nc.variables["lon"], nc.variables["lat"]]
                for coord in coordinates:
                    if coord.ndim > 1 or coord.size != 1 or "time" in coord.dimensions:
                        return None
                    allowed_dims.update(coord.dimensions)
            elif any(name.lower() in {"lat", "lon", "longitude", "latitude", "x", "y"} for name in nc.variables):
                return None
            # CoLM subgrid patches can share a single site's clock and location.
            allowed_dims.add("patch")
            if {"history_window_seconds", "history_window_end_minutes"} & nc.variables.keys():
                return None
            bounds = getattr(axis, "bounds", "time_bnds" if "time_bnds" in nc.variables else "time_bounds")
            if hasattr(axis, "bounds") and bounds not in nc.variables:
                return None
            for name, field in nc.variables.items():
                field_units = str(getattr(field, "units", ""))
                if name == bounds:
                    if (
                        field.ndim != 2
                        or field.dimensions[0] != "time"
                        or field.shape[1] != 2
                        or field.dtype.kind not in "iuf"
                        or field_units not in ("", units)
                        or getattr(field, "calendar", calendar) != calendar
                    ):
                        return None
                    continue
                if name != "time" and "since" in field_units.lower():
                    return None
                if not allowed_dims.issuperset(field.dimensions):
                    return None
            for coord in (axis, *coordinates):
                if coord.dtype.kind not in "iuf" or {"scale_factor", "add_offset", "_Unsigned"} & set(coord.ncattrs()):
                    return None
            coords = None
            if coordinates:
                x, y = (c[0] if c.ndim else c[()] for c in coordinates)
                if np.ma.is_masked(x) or np.ma.is_masked(y) or not valid_station_location(x, y):
                    return None
                coords = float(x), float(y)
            raw = axis[:]
            if np.ma.is_masked(raw) or not np.isfinite(raw).all():
                return None
            if bounds in nc.variables:
                edges = nc.variables[bounds][:]
                if np.ma.is_masked(edges) or not np.isfinite(edges).all() or not (edges[:, 1] > edges[:, 0]).all():
                    return None
                # Keep native dates in previews if bounds belong to a different epoch.
                if ((edges[:, 0] <= raw) & (raw <= edges[:, 1])).all():
                    raw = edges[:, 0]
            start, end = netCDF4.num2date(
                [raw.min(), raw.max()], units=units, calendar=calendar, only_use_cftime_datetimes=False
            )
            # Stay within the ordinary datetime64[ns] range used for station reports.
            if not 1678 <= start.year <= end.year <= 2261:
                return None
            metadata = StationMetadata(coords, (start.year, end.year))
            return metadata, {
                "time_start": start.replace(microsecond=0).isoformat(),
                "time_end": end.replace(microsecond=0).isoformat(),
                "years": [start.year, end.year],
                "time_count": len(raw),
                "has_time": True,
            }
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError):
        return None
