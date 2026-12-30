"""Sample prepared MPAS fields directly at station locations."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from openbench.data._processing_selection import open_field_dataset
from openbench.data._processing_station_extract import station_targets
from openbench.data._processing_transforms import effective_date_bounds
from openbench.data.native_intervals import station_field, station_samples
from openbench.data.routing import validate_station_geometry
from openbench.data.time_position import project_time_shift, to_project_time
from openbench.data.time_utils import _parse_time_res
from openbench.data.unstructured import CellLocator
from openbench.util.netcdf import batch_directory_sync


def _station_cells(processor, mesh):
    lat, lon, ids, valid = mesh
    if (
        len(ids) < 2
        or np.unique(ids).size != ids.size
        or ids.dtype.kind not in "iu"
        or not np.isin(valid, [0, 1]).all()
        or not np.all(np.abs(lat) <= 90)
        or not np.all(np.abs(lon) <= 360)
    ):
        raise ValueError("Invalid native MPAS mesh coordinates, IDs or mask")
    positions, targets = station_targets(processor.station_list, "sim")
    locator = CellLocator(
        lat, lon, valid, target_count=len(targets), tolerance=getattr(processor, "station_snap_tolerance", None)
    )
    indices, supported, unmasked = locator.query(*targets.T)
    matches = dict(zip(positions, zip(indices, supported, unmasked, strict=True), strict=True))
    cells: dict[int, list[pd.Series]] = {}
    for i, (_, station) in enumerate(processor.station_list.iterrows()):
        if i not in matches:
            processor._skip_station_point(station, "sim", "Missing or invalid station coordinates")
            continue
        cell, within, usable = matches[i]
        if within and usable:
            cells.setdefault(int(cell), []).append(station)
        else:
            reason = "masked" if within else "outside tolerance"
            processor._skip_station_point(station, "sim", f"Nearest MPAS cell is {reason}")
    return cells


def extract_native_stations(processor, params, layout=None):
    """Return false for a regular dataset that happens to use the native prefix."""
    mixed = layout == "mixed" if layout else params["prefix"].startswith("mixed_")
    name = params["varname"][0]
    date_range = getattr(processor, "date_range", None)
    monthly = _parse_time_res(params["tim_res"]) == (1, "ME")
    first, last = processor.minyear, processor.maxyear
    start, end = effective_date_bounds(first, last, date_range, monthly=monthly)
    if start is None or end is None:
        raise ValueError(f"No MPAS station samples in requested date_range {date_range}")
    shift = pd.Timedelta(hours=project_time_shift(processor, "sim", params["tim_res"]))
    years = range((start - shift).year, (end - shift).year + 1)
    with ExitStack() as stack, batch_directory_sync():
        sources = []
        mesh = None
        for year in years:
            path = Path(params["data_dir"]) / f"{params['prefix']}{year}{params['suffix'] or ''}.nc"
            if shift and (year < first or year > last) and not path.is_file():
                continue
            if mesh is None and not path.is_file():
                return False
            ds = stack.enter_context(open_field_dataset(path, cache=False))
            if mixed:
                if ds.attrs.get("openbench_native_points") != "native_points":
                    if mesh is None and not layout:
                        return False
                    raise ValueError(f"Missing native_points in mixed MPAS output {path}")
                ds = stack.enter_context(open_field_dataset(path, cache=False, group="native_points"))
            elif mesh is None and ds.attrs.get("remapping") != "native":
                return False
            validate_station_geometry(processor, "sim", "unstructured")
            coords = ("lat", "lon", "cellID", "valid")
            if (
                ds.attrs.get("remapping") != "native"
                or name not in ds
                or ds[name].dims != ("time", "nCells")
                or any(k not in ds or ds[k].dims != ("nCells",) for k in coords)
            ):
                raise ValueError(f"Invalid native MPAS cache in {path}")
            current = tuple(ds[k].values for k in coords)
            if mesh is not None and any(not np.array_equal(a, b) for a, b in zip(mesh, current)):
                raise ValueError(f"Native MPAS grid changed in {path}")
            mesh = current
            field = station_field(ds, params, year, path, "MPAS").reset_coords(drop=True)
            field = to_project_time(processor, field, "sim", params["tim_res"]).sel(time=slice(start, end))
            if field.sizes["time"]:
                sources.append(field)

        if mesh is None and not layout:
            return False
        if not sources:
            raise ValueError(f"No MPAS station samples in requested date_range {date_range}")
        if getattr(processor, "time_alignment", None) == "strict":
            # A project year can span two native cache years. Validate only the small time axis.
            times = xr.concat([field.time for field in sources], dim="time")
            processor._validate_strict_time_coverage(times, first, last, params["tim_res"])
        stations = _station_cells(processor, mesh)
        lat, lon, ids, _ = mesh
        # Read each chosen cell only once, even for multiple colocated stations.
        size = max(1, 2**25 // (8 * sum(f.sizes["time"] for f in sources)))
        indices = sorted(stations)
        for offset in range(0, len(indices), size):
            cells = indices[offset : offset + size]
            sampled = xr.concat([f.isel(nCells=cells).load() for f in sources], dim="time")
            data = station_samples(processor, sampled, params)
            for i, cell in enumerate(cells):
                point = (
                    data.isel(nCells=i, drop=True)
                    .expand_dims({"lat": [lat[cell]], "lon": [lon[cell]]}, axis=[-2, -1])
                    .assign_coords(cellID=ids[cell])
                    .to_dataset(name=name)
                )
                for station in stations[cell]:
                    processor._save_station_point(point, station, "sim")
    return True
