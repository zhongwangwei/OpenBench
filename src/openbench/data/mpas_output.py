"""Write one year of native or mapped fields without holding the target year in memory."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
from netCDF4 import Dataset, date2num

from openbench.data.interval_aggregation import PartialMonth
from openbench.data.mpas_monthly import FIELDS
from openbench.data.mpas_wind import WIND_FIELDS
from openbench.util._nc_paths import netcdf_write_path
from openbench.util.netcdf import atomic_output_path


def _coordinates(ds, mesh, target):
    if target is None:
        ds.createDimension("nCells", len(mesh.ids))
        dims: tuple[str, ...] = ("nCells",)
        lat, lon = mesh.lat, mesh.lon
        ds.createVariable("cellID", "i8", dims)[:] = mesh.ids
        ds.createVariable("valid", "i1", dims)[:] = mesh.valid
        ds.createVariable("areaCell", "f8", dims)[:] = mesh.area
        ds["areaCell"].units = "m2"
        ds.remapping = "native"
    else:
        lat, lon, mapping = target
        dims = ("lat", "lon")
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        ds.remapping = "conservative" if hasattr(mapping, "apply") else "nearest"
        if ds.remapping == "conservative":
            ds.createVariable("covered_area", "f8", dims)[:] = mapping.covered_area
            ds["covered_area"].units = "m2"
    for name, values, units in (("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")):
        coord = ds.createVariable(name, "f8", dims if target is None else (name,))
        coord.units = units
        coord[:] = values
    return dims


def _store(ds, dims, key, i, data, target):
    if key not in ds.variables:
        field = ds.createVariable(key, "f4", ("time", *dims), fill_value=np.nan)
        field.units = FIELDS[key][0]
        if target is None:
            field.coordinates = "lat lon cellID valid areaCell"
    if target is None:
        ds[key][i : i + len(data)] = data
        return
    lat, lon, mapping = target
    # Bound dense target temporaries for fine grids and subdaily fields.
    chunk = max(1, 2**20 // (len(lat) * len(lon)))
    for j in range(0, len(data), chunk):
        values = data[j : j + chunk]
        if ds.remapping == "conservative":
            mapped = mapping.apply(values)
        else:
            mapped = np.where(mapping >= 0, values[:, mapping], np.nan)
        ds[key][i + j : i + j + len(values)] = mapped


def write_fields(path, year, mesh, target, blocks, *, keep_native=False, tim_res=None):
    """Keep native means and station values independent of the evaluation grid."""

    with field_writer(path, year, mesh, target, keep_native=keep_native, tim_res=tim_res) as append:
        for times, fields in blocks:
            append(times, fields)


@contextmanager
def field_writer(path, year, mesh, target, *, keep_native=False, tim_res=None, wind_level=None):
    """Append blocks to one independent output while sharing the input stream."""
    from openbench.data.native_intervals import interval_bounds, write_time_bounds

    with atomic_output_path(path) as tmp, netcdf_write_path(tmp) as safe, Dataset(safe, "w") as ds:
        ds.createDimension("time", None)
        clock = ds.createVariable("time", "f8", ("time",))
        clock.units = f"seconds since {year}-01-01 00:00:00"
        dims = _coordinates(ds, mesh, target)
        stats = ds.createGroup("native_statistics")
        stats.description = "Mean across all valid native cells, weighted by areaCell before remapping"
        stats.createVariable("time", "f8", ("time",)).units = clock.units
        if keep_native:
            ds.openbench_native_points = "native_points"
            native = ds.createGroup("native_points")
            native.createVariable("time", "f8", ("time",)).units = clock.units
            native_dims = _coordinates(native, mesh, None)
        groups = (ds, stats, native) if keep_native else (ds, stats)
        origin = np.datetime64(f"{year}-01-01")
        area = np.where(mesh.valid, mesh.area, 0.0).astype(float)

        def append(times, fields):
            i = len(clock)
            block = slice(i, i + len(times))
            dates = date2num(times, clock.units)
            for group in groups:
                group["time"][block] = dates
            if tim_res is not None:
                bounds = (
                    np.asarray(times.bounds, dtype="datetime64[ns]")
                    if isinstance(times, PartialMonth)
                    else interval_bounds(times, tim_res)
                )
                seconds = (bounds - origin) / np.timedelta64(1, "s")
                for group in groups:
                    write_time_bounds(group, block, seconds)
            for key, data in fields.items():
                if key not in stats.variables:
                    stats.createVariable(key, "f8", ("time",)).units = FIELDS[key][0]
                valid = np.isfinite(data)
                denom = valid @ area
                stats[key][block] = np.divide(
                    np.where(valid, data, 0) @ area, denom, out=np.full_like(denom, np.nan), where=denom > 0
                )
                _store(ds, dims, key, i, data, target)
                if keep_native:
                    _store(native, native_dims, key, i, data, None)
                if i == 0 and key in WIND_FIELDS and wind_level is not None:
                    for group in groups:
                        group[key].level_index = wind_level

        yield append
