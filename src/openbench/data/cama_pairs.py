"""CaMa-Flood multi allocations. Keep station positions stable across grid batches."""

import numpy as np
import xarray as xr

SSC = "suspended_sediment_concentration"
ITEMS = {"streamflow", "discharge_for_sediment", "suspended_sediment_load", SSC}
POINT = "_station_point"
FLOW = "_cama_discharge"


def allocation_mode(info):
    mode = getattr(info, "cama_allocation_mode", "multi")
    if mode not in ("multi", "single"):
        raise ValueError("cama_allocation_mode must be multi or single")
    return mode if str(getattr(info, "item", "Streamflow")).casefold() in ITEMS else "single"


def paired_allocations(ds, suffix, lon, lat, errors):
    """Legacy references have no second cell. Partial allocations must not pass as pairs."""
    names = [f"cama_{k}_{suffix}" for k in ("second_lon", "second_lat", "combined_alloc_err")]
    kind = ds.get(f"cama_type_{suffix}")
    if not any(name in ds for name in names) and (kind is None or not np.any(kind.values == 2)):
        return errors, None
    if not all(name in ds and ds[name].shape == errors.shape for name in names):
        raise ValueError(f"Incomplete CaMa multi allocation for {suffix}")
    x, y, combined = (ds[name].values for name in names)
    paired = np.isfinite(x) & (abs(x) <= 360) & np.isfinite(y) & (abs(y) <= 90)
    available = np.isfinite(combined) & (combined != -999) & (combined != -9999)
    if (
        not np.array_equal(paired, available)
        or (kind is not None and not np.array_equal(kind.values == 2, paired))
        or np.any(paired & (np.abs((x - lon + 180) % 360 - 180) < 1e-5) & (np.abs(y - lat) < 1e-5))
    ):
        raise ValueError(f"Inconsistent CaMa multi allocation for {suffix}")
    return np.where(paired, combined, errors), (np.where(paired, x, np.nan), np.where(paired, y, np.nan))


def active(proc, datasource):
    stations = getattr(proc, "station_list", None)
    return (
        datasource == "sim"
        and getattr(proc, "station_matching_method", None) == "cama_allocation"
        and stations is not None
        and "cama_second_lon" in stations
        and allocation_mode(proc) == "multi"
        and stations["cama_second_lon"].notna().any()
    )


def with_discharge(field, source):
    """Preserve the co-timed CoLM weight until the two cells have been sampled."""
    q = source.get("f_discharge")
    if q is None or set(q.dims) != set(field.dims):
        raise ValueError(
            "CaMa multi SSC requires co-located f_discharge in the same file. Use project.cama_allocation_mode: single otherwise."
        )
    unit = q.attrs.get("units", q.attrs.get("unit", "")).lower().replace(" ", "").replace("^", "").replace("³", "3")
    if unit not in ("m3/s", "m3s-1", "m3s**-1"):
        raise ValueError("CaMa multi SSC requires f_discharge in m3/s")
    xr.align(field, q, join="exact", copy=False)
    return field.assign_coords({FLOW: q.variable})


def expand(proc, grid, indexers, lat="lat", lon="lon"):
    """Read only the extra outlets, in the same backend request as the primary cells."""
    from openbench.data._processing_station_extract import _nearest_longitudes

    if not indexers or not active(proc, "sim"):
        return indexers, None
    y, x = grid[lat].dims[0], grid[lon].dims[0]
    rows, cols = indexers[y], indexers[x]
    positions = rows[POINT].values
    sites = proc.station_list.iloc[positions]
    paired = np.flatnonzero(sites["cama_second_lon"].notna())
    if not len(paired):
        return indexers, None
    sites = sites.iloc[paired]
    lat2 = sites["cama_second_lat"].to_numpy(float)
    lon2 = sites["cama_second_lon"].to_numpy(float)
    iy = grid.indexes[lat].get_indexer(lat2, method="nearest")
    ix = _nearest_longitudes(grid.indexes[lon], lon2)
    tol = float(proc.sim_grid_res) * 0.002
    for r, c, target_y, target_x in (
        (iy, ix, lat2, lon2),
        (rows.values[paired], cols.values[paired], sites.ref_lat.to_numpy(float), sites.ref_lon.to_numpy(float)),
    ):
        if not (
            np.all(np.abs(grid[lat].values[r] - target_y) <= tol)
            and np.all(np.abs((grid[lon].values[c] - target_x + 180) % 360 - 180) <= tol)
        ):
            raise ValueError("CaMa multi outlet missing from simulation grid. Check regional coverage or use single.")
    if np.any((rows.values[paired] == iy) & (cols.values[paired] == ix)):
        raise ValueError("CaMa multi requires distinct outlet cells")
    expanded = {
        y: xr.DataArray(np.r_[rows.values, iy], dims=POINT),
        x: xr.DataArray(np.r_[cols.values, ix], dims=POINT),
    }
    return expanded, (rows.coords.get(POINT), len(rows), paired, str(proc.item).casefold())


def combine(points, plan):
    if plan is None:
        return points.drop_vars(FLOW) if FLOW in points.coords else points
    positions, n, paired, item = plan
    primary = points.isel({POINT: slice(n)}).drop_vars(FLOW, errors="ignore")
    if positions is not None:
        primary = primary.assign_coords({POINT: positions})
    # Discard secondary coordinates before arithmetic: these are distinct outlets.
    take = np.arange(n)
    take[paired] = np.arange(n, n + len(paired))
    mask = xr.Variable(POINT, take >= n)
    for name, v in points.data_vars.items():
        if POINT not in v.dims or "time" not in v.dims:
            continue
        first = primary[name].variable
        second = v.variable.isel({POINT: take})
        if item == SSC:
            if FLOW not in points:
                raise ValueError("Missing f_discharge weights for CaMa multi SSC")
            q = points[FLOW].variable
            q1, q2 = q.isel({POINT: slice(n)}), q.isel({POINT: take})
            valid = (
                np.isfinite(first)
                & np.isfinite(second)
                & np.isfinite(q1)
                & np.isfinite(q2)
                & (q1 >= 0)
                & (q2 >= 0)
                & (q1 + q2 > 0)
            )
            merged = (first * q1 + second * q2) / (q1 + q2).where(valid)
        else:
            merged = first + second
        data = xr.where(mask, merged, first).transpose(*v.dims)
        primary[name] = data
        primary[name].attrs = v.attrs.copy()
    return primary
