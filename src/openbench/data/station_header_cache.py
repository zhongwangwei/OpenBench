"""Small, closed-file station previews shared by discovery and validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
import os
from types import MappingProxyType

from openbench.data._station_match_cache import file_stamp
from openbench.data.coordinates import MERGED_STATION_DIM_NAMES
from openbench.data.time_coverage import endpoint_bounds, time_years
from openbench.util._nc_paths import open_nc_header


@dataclass(frozen=True)
class StationHeader:
    fields: frozenset[str]
    timed: frozenset[str]
    years: tuple[int, int] | None
    endpoints: tuple
    bounds: tuple
    cell_methods: Mapping[str, str]


def station_header(path, *, deep=False) -> StationHeader:
    return _read_station_header(os.path.abspath(path), file_stamp(path), deep)


@lru_cache(maxsize=128)
def _read_station_header(path, stamp, deep):
    from openbench.data._preview_cache import cached_preview

    if deep:
        return _probe(path)

    def read():
        header = _probe(path)
        return dict(vars(header), cell_methods=dict(header.cell_methods))

    data = cached_preview(path, (2, stamp), "station", read)
    data["cell_methods"] = MappingProxyType(data["cell_methods"])
    return StationHeader(**data)


def _probe(path):
    import netCDF4

    with open_nc_header(netCDF4.Dataset, path, "r") as nc:
        fields = frozenset(name.lower() for name in nc.variables)
        axis = nc.variables.get("time")
        if axis is None or not axis.size or axis.dimensions != ("time",):
            return StationHeader(fields, frozenset(), None, (), (), MappingProxyType({}))
        timed = frozenset(
            name.lower()
            for name, field in nc.variables.items()
            if field.ndim == 2
            and "time" in field.dimensions
            and any(d.lower() in MERGED_STATION_DIM_NAMES for d in field.dimensions)
        )
        endpoints = []
        years = time_years(nc, deep=False, endpoints=endpoints)
        bounds = endpoint_bounds(nc, axis, endpoints) if years else ()
        methods = {
            name.lower(): field.cell_methods
            for name, field in nc.variables.items()
            if name.lower() in timed and "cell_methods" in field.ncattrs()
        }
        return StationHeader(fields, timed, years, tuple(endpoints), bounds, MappingProxyType(methods))
