"""Native WRF clock and horizontal mass-grid fields."""

from datetime import datetime
from functools import lru_cache

import numpy as np


def is_cwrf(variables):
    """WRF and CWRF share the wrfout prefix and may have no useful title."""
    return (
        "T2M" in variables
        and "Q2M" in variables
        and any(name in variables for name in ("DT_DIAG_AVG", "AT2M", "PRAVG", "XRSUR", "XRBAS"))
    )


def is_wrf_grid(ds):
    variables = ds.variables
    dims = ds.sizes if hasattr(ds, "sizes") else ds.dimensions
    return (
        "south_north" in dims
        and "west_east" in dims
        and (("XLAT" in variables and "XLONG" in variables) or is_cwrf(variables))
    )


def lambert_parameters(ds):
    """Validate the full mass grid using only header metadata."""
    attrs = ds.attrs if hasattr(ds, "attrs") else ds.__dict__
    shape = ds.sizes if hasattr(ds, "sizes") else {k: len(v) for k, v in ds.dimensions.items()}
    try:
        ny, nx = shape["south_north"], shape["west_east"]
        keys = ("MAP_PROJ", "DX", "DY", "CEN_LAT", "CEN_LON", "STAND_LON", "TRUELAT1", "TRUELAT2")
        params = tuple(float(attrs[k]) for k in keys)
        proj, dx, dy, lat, lon, central, first, second = params
        # CWPS geogrid uses a 6371.2 km sphere for CWRF.
        radius = float(attrs.get("EARTH_RADIUS", attrs.get("earth_radius", 6371200)))
        full = all(
            int(attrs.get(key + "_GRID_DIMENSION", n + 1)) == n + 1
            for key, n in (("WEST-EAST", nx), ("SOUTH-NORTH", ny))
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Incomplete CWRF Lambert grid metadata: {exc}") from exc
    if not (
        full
        and proj == 1
        and 6_300_000 <= radius <= 6_400_000
        and np.isfinite(params).all()
        and min(nx, ny, dx, dy) > 0
        and max(abs(lat), abs(first), abs(second)) < 90
        and first + second != 0
        and max(abs(lon), abs(central)) <= 360
    ):
        raise ValueError("CWRF without XLAT/XLONG requires a complete Lambert grid (MAP_PROJ=1)")
    return ny, nx, dx, dy, lat, lon, central, first, second, radius


@lru_cache(maxsize=2)
def _lambert_centres(ny, nx, dx, dy, lat, lon, central, first, second, radius):
    from pyproj import Proj

    projection = Proj(proj="lcc", R=radius, lat_0=lat, lon_0=central, lat_1=first, lat_2=second)
    x0, y0 = projection(lon, lat)
    x = x0 + (np.arange(nx) - (nx - 1) / 2) * dx
    y = y0 + (np.arange(ny) - (ny - 1) / 2) * dy
    lons, lats = projection(*np.meshgrid(x, y), inverse=True)
    if not np.isfinite(lons).all() or not np.isfinite(lats).all():
        raise ValueError("Invalid CWRF Lambert coordinates")
    lats.flags.writeable = lons.flags.writeable = False
    return lats, lons


DIAGNOSTIC_MEANS = frozenset(
    {
        "PRAVG",
        "WSAVG",
        "AGFX",
        "AT2M",
        "AQ2M",
        "ATH2",
        "AU10",
        "AV10",
        "ATSK",
        "AHFX",
        "ALFX",
        "ASWDNS",
        "ASWUPS",
        "ALWDNS",
        "ALWUPS",
        "ASWDNT",
        "ASWUPT",
        "ALWDNT",
        "ALWUPT",
    }
)


def diagnostic_durations(ds, *, sample=False):
    """Validate and return CWRF ``DT_DIAG_AVG`` durations in seconds (or None if absent)."""
    if "DT_DIAG_AVG" not in ds.variables:
        return None
    period = ds["DT_DIAG_AVG"]
    dims = getattr(period, "dims", None) or getattr(period, "dimensions", ())
    if dims not in (("Time",), ("time",)):
        raise ValueError("CWRF DT_DIAG_AVG must share the time axis")
    lengths = np.asanyarray(period[[0, -1]] if sample and len(period) > 1 else period[:])
    if (
        getattr(period, "units", "").strip().lower() not in {"s", "sec", "seconds"}
        or np.ma.is_masked(lengths)
        or lengths.dtype.kind not in "iuf"
        or not np.isfinite(lengths).all()
        or (lengths < 0).any()
        or not (lengths > 0).any()
    ):
        raise ValueError("CWRF DT_DIAG_AVG must provide a positive duration in seconds for each record")
    if (lengths == 0).any() and (len(lengths) == 1 or lengths[0] != 0 or (lengths[1:] == 0).any()):
        raise ValueError("CWRF DT_DIAG_AVG must provide a positive duration in seconds for each record")
    return np.asarray(lengths, dtype=float)


def diagnostic_valid_mask(ds):
    """Boolean mask of records with strictly positive ``DT_DIAG_AVG`` duration."""
    lengths = diagnostic_durations(ds)
    if lengths is None:
        return None
    return lengths > 0


def diagnostic_starts(ds, times, *, sample=False):
    """Only diagnostic means use the previous window. DT is the integration step."""
    lengths = diagnostic_durations(ds, sample=sample)
    if lengths is None:
        return None
    import pandas as pd

    return times - pd.to_timedelta(lengths, unit="s")


def read_wrf_time(ds, indices=None):
    """Read only selected Times or CF XTIME rows from netCDF4 or xarray."""
    name = next((key for key in ("Times", "XTIME") if key in ds.variables), None)
    if name is None:
        return None
    var = ds[name]
    dims = getattr(var, "dims", None) or getattr(var, "dimensions", ())
    if not dims or dims[0] != "Time":
        return None
    rows = np.asanyarray(var[:] if indices is None else var[list(indices)])
    try:
        if rows.size == 0 or np.ma.is_masked(rows):
            raise ValueError("missing timestamp")
        if name == "Times":
            stamps = []
            for row in rows:
                row = np.asarray(row)
                text = row.tobytes().decode("ascii") if row.dtype.kind == "S" else "".join(row.ravel())
                stamps.append(datetime.strptime(text.strip(" \x00"), "%Y-%m-%d_%H:%M:%S"))
            rows = stamps
        elif rows.dtype.kind != "M":
            from netCDF4 import num2date

            attrs = getattr(var, "attrs", None)
            if attrs is None:
                attrs = getattr(var, "__dict__", {})
            rows = num2date(
                rows,
                attrs["units"],
                calendar=attrs.get("calendar", "standard"),
                only_use_cftime_datetimes=False,
                only_use_python_datetimes=True,
            )
        dates = np.asarray(rows, dtype="datetime64[us]")
        if dates.ndim != 1 or np.isnat(dates).any():
            raise ValueError("expected one timestamp per record")
        result = dates.astype("datetime64[ns]")
        if not np.array_equal(result.astype("datetime64[us]"), dates):
            raise ValueError("timestamp outside datetime64[ns] range")
        return result
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise ValueError(f"Invalid WRF {name}: {exc}") from exc


def with_mass_coordinates(ds):
    """Only materialize projected coordinates when opening fields for processing."""
    if "XLAT" not in ds or "XLONG" not in ds:
        if "XLAT" in ds or "XLONG" in ds:
            raise ValueError("Incomplete CWRF XLAT/XLONG pair")
        lat, lon = _lambert_centres(*lambert_parameters(ds))
        dims = ("south_north", "west_east")
        ds = ds.assign_coords(
            XLAT=(dims, lat, {"units": "degrees_north"}), XLONG=(dims, lon, {"units": "degrees_east"})
        )
    return ds


def normalize_clock(ds):
    if "Time" not in ds.dims or not is_wrf_grid(ds):
        return ds
    dates = read_wrf_time(ds)
    if dates is None:
        if "Time" in ds.coords:
            return ds
        raise ValueError("WRF requires Times or CF XTIME")
    return ds.drop_vars(["Time", "Times", "XTIME"], errors="ignore").rename_dims(Time="time").assign_coords(time=dates)


def mass_grid(ds, names):
    """Average adjacent horizontal faces by position before evaluating expressions."""
    ds = with_mass_coordinates(ds).set_coords(["XLAT", "XLONG"])
    requested = {name.casefold() for name in names}
    for name, field in ds.data_vars.items():
        if name.casefold() not in requested:
            continue
        for dim in ("west_east", "south_north"):
            stag = dim + "_stag"
            if stag not in field.dims:
                continue
            if field.sizes[stag] != ds.sizes[dim] + 1:
                raise ValueError(f"WRF {name}: {stag} must have one more point than {dim}")
            left = field.variable.isel({stag: slice(None, -1)})
            right = field.variable.isel({stag: slice(1, None)})
            dims = tuple(dim if d == stag else d for d in field.dims)
            ds[name] = (dims, ((left + right) * 0.5).data, field.attrs)
            field = ds[name]
    return ds
