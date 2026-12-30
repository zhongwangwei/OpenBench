"""Interval statistics of instantaneous and accumulated MPAS cell fields."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import datetime, timedelta

import numpy as np

from openbench.data.interval_aggregation import iter_snapshot_blocks
from openbench.data.mpas_discovery import read_xtime
from openbench.data.mpas_wind import EAST, NORTH, SPEED, WIND_FIELDS
from openbench.util._nc_paths import open_nc_header

# OpenBench variable, output unit, native fields. All operands must share one stream.
FIELDS = {
    "Surface_Air_Temperature": ("K", ("t2m",)),
    "Surface_Specific_Humidity": ("kg kg-1", ("q2",)),
    "Sensible_Heat": ("W m-2", ("hfx",)),
    "Latent_Heat": ("W m-2", ("lh",)),
    "Surface_Albedo": ("1", ("sfc_albedo",)),
    "Snow_Water_Equivalent": ("mm", ("snow",)),
    "Snow_Depth": ("m", ("snowh",)),
    "Surface_Wind_Speed": ("m s-1", ("u10", "v10")),
    **{name: ("m s-1", (name,)) for name in WIND_FIELDS},
    "Sea_Level_Pressure": ("Pa", ("mslp",)),
    "Surface_Pressure": ("Pa", ("surface_pressure",)),
    "Surface_Net_SW_Radiation": ("W m-2", ("gsw",)),
    "Surface_Downward_LW_Radiation": ("W m-2", ("glw",)),
    "Precipitation": ("mm day-1", ("rainc", "rainnc")),
    "Total_Runoff": ("mm day-1", ("sfcrunoff", "udrunoff")),
}
_CUMULATIVE = {"Precipitation", "Total_Runoff"}
_HOURS = {"Hour": 1, "3Hour": 3, "6Hour": 6, "Day": 24}


_UNITS = {key: unit for unit, keys in FIELDS.values() for key in keys}
_UNITS.update(dict.fromkeys(("rainc", "rainnc", "sfcrunoff", "udrunoff"), "mm"))


def _unit(value):
    return value.lower().translate(str.maketrans("", "", " ^{}")).replace("unitless", "1")


def _records(path, mesh, fields, *, header_only=False, bounds=None, wind=None):
    from netCDF4 import Dataset

    with open_nc_header(Dataset, path) as ds:
        dates = read_xtime(ds, path)
        if "indexToCellID" not in ds.variables or ds["indexToCellID"].dimensions != ("nCells",):
            raise ValueError(f"Expected MPAS indexToCellID(nCells) in {path}")
        order = mesh.permutation(ds["indexToCellID"][:])
        components = set(fields).intersection(WIND_FIELDS)
        if components:
            if wind is None:
                raise ValueError("MPAS model-level winds require mpas.wind_level")
            u = wind.validate(ds)
        native = set(fields).difference(components)
        for key in native:
            if key not in ds.variables or ds[key].dimensions != ("Time", "nCells") or len(ds[key]) != len(dates):
                raise ValueError(f"Expected {key}(Time, nCells) aligned with xtime in {path}")
            units = getattr(ds[key], "units", "")
            if _unit(units) != _unit(_UNITS[key]) and not (key == "snow" and _unit(units) == "kgm-2"):
                raise ValueError(f"Unexpected {key} units {units!r} in {path}, expected {_UNITS[key]}")
        start, stop = (bisect_left(dates, bounds[0]), bisect_right(dates, bounds[1])) if bounds else (0, len(dates))
        if header_only:
            for stamp in dates[start:stop]:
                yield stamp, {}
            return
        # Read adjacent records together, limiting the decoded block to about 16 MiB.
        count = max(1, 2**24 // max(1, len(order) * len(fields) * 8))
        for i in range(start, stop, count):
            end = min(stop, i + count)
            block = {}
            if components:
                east, north = wind.components(u, i, end)
                east[:, ~mesh.valid] = north[:, ~mesh.valid] = np.nan
                if EAST in components:
                    block[EAST] = east
                if NORTH in components:
                    block[NORTH] = north
                if SPEED in components:
                    block[SPEED] = np.hypot(east, north)
            for key in native:
                values = np.ma.filled(ds[key][i:end].astype(float), np.nan)[:, order]
                values[:, ~mesh.valid] = np.nan
                block[key] = values
            if "u10" in block:
                block["u10"] = np.hypot(block["u10"], block.pop("v10"))
            for j, stamp in enumerate(dates[i:end]):
                yield stamp, {key: values[j] for key, values in block.items()}


def _year_records(files, mesh, year, tim_res, variables, *, header_only=False, wind=None, bounds=None):
    if tim_res not in _HOURS:
        raise ValueError(f"Unsupported MPAS snapshot cadence: {tim_res}")
    step = timedelta(hours=_HOURS[tim_res])
    fields = {name for v in variables for name in FIELDS[v][1]}
    start, end = bounds if bounds is not None else (datetime(year, 1, 1), datetime(year + 1, 1, 1))
    expected = start
    for path in files:
        for stamp, data in _records(path, mesh, fields, header_only=header_only, bounds=(start, end), wind=wind):
            if stamp != expected:
                raise ValueError(f"Expected MPAS snapshot at {expected}, got {stamp} in {path}")
            yield path, data
            expected += step
    if expected <= end:
        raise ValueError(f"Expected MPAS snapshot at {expected}, reached end of stream")


def _increment(key, delta, signed, path):
    if key == "udrunoff" and signed:
        return delta
    if np.any(delta < -1e-3):
        raise ValueError(f"Negative {key} increment in {path}. Check for a restart or bucket reset.")
    return np.maximum(delta, 0)


def iter_cells(
    files,
    mesh,
    year,
    tim_res,
    variables,
    signed_udrunoff=False,
    *,
    target_res="Month",
    wind=None,
    bounds=None,
    source_bounds=None,
):
    """Yield one block at a time, keeping runoff and precipitation in mm/day."""
    if tim_res not in _HOURS or target_res not in {*_HOURS, "Month"}:
        raise ValueError(f"Unsupported MPAS interval: {tim_res} -> {target_res}")
    hours = _HOURS[tim_res]
    if target_res != "Month" and _HOURS[target_res] % hours:
        raise ValueError(f"Cannot aggregate MPAS {tim_res} snapshots to {target_res}")
    extra_kw = {"bounds": bounds} if bounds is not None else {}
    raw_kw = {"bounds": source_bounds} if source_bounds is not None else extra_kw
    records = _year_records(files, mesh, year, tim_res, variables, wind=wind, **raw_kw)
    # Wind magnitude is already computed from both components in _records.
    fields = {v: FIELDS[v][1] if v in _CUMULATIVE else FIELDS[v][1][:1] for v in variables}

    def increment(key, delta, path):
        return _increment(key, delta, signed_udrunoff, path)

    yield from iter_snapshot_blocks(
        records, year, hours, _HOURS.get(target_res), (len(mesh.ids),), fields, _CUMULATIVE, increment, **extra_kw
    )


def monthly_cells(files, mesh, year, tim_res, variables, signed_udrunoff=False):
    months = list(iter_cells(files, mesh, year, tim_res, variables, signed_udrunoff))
    return {v: np.concatenate([block[v] for _, block in months]) for v in variables}


def validate_headers(by_year, mesh, variables, tim_res, *, wind=None, bounds_by_year=None):
    for year, paths in by_year.items():
        bounds = bounds_by_year.get(year) if bounds_by_year else None
        for _ in _year_records(paths, mesh, year, tim_res, variables, header_only=True, wind=wind, bounds=bounds):
            pass
