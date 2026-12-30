"""Gregorian intervals already assigned by native readers, before comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd

from openbench.data.field_metadata import FieldMetadata
from openbench.data.time_utils import _parse_time_res


def interval_bounds(times, tim_res):
    """Return one half-open interval per label, never bridging a missing sample."""
    dates = pd.DatetimeIndex(times)
    cadence = _parse_time_res(tim_res)
    if cadence == (1, "ME"):
        # Prepared months are labelled on the 15th, including leap February.
        starts = dates.to_period("M").to_timestamp()
        ends = starts + pd.offsets.MonthBegin()
    elif cadence and cadence[1] in ("h", "D") and cadence[0] > 0:
        half = pd.Timedelta(*cadence) / 2
        starts, ends = dates - half, dates + half
    else:
        raise ValueError(f"Unsupported native interval {tim_res!r}")
    return np.column_stack((starts, ends)).astype("datetime64[ns]", copy=False)


def write_time_bounds(ds, block, seconds):
    if "time_bnds" not in ds.variables:
        ds.createDimension("bnds", 2)
        ds.createVariable("time_bnds", "f8", ("time", "bnds")).units = ds["time"].units
        ds["time"].bounds = "time_bnds"
        # Keep bounds out of the evaluable fields when xarray opens this group.
        ds.coordinates = "time_bnds"
    ds["time_bnds"][block] = seconds


def station_field(ds, params, year, path, reader):
    """Validate a native year's metadata without loading the spatial field."""
    name = params["varname"][0]
    field = ds[name]
    metadata = FieldMetadata(field)
    time = metadata.time_index
    if (
        not isinstance(time, pd.DatetimeIndex)
        or time.empty
        or not time.is_unique
        or not time.is_monotonic_increasing
        or not (time.year == year).all()
    ):
        raise ValueError(f"Invalid native {reader} time in {path}")
    units = metadata.units
    if not units or units.strip().lower() != params["varunit"].strip().lower():
        raise ValueError(f"Unexpected {reader} units {units!r} for {name} in {path}, expected {params['varunit']}")
    # Older prepared caches have centre labels only.
    bounds = FieldMetadata(ds).bounds_name
    if bounds:
        expected = interval_bounds(time, params["tim_res"])
        actual = ds[bounds].values if bounds in ds and ds[bounds].dims[:1] == ("time",) else None
        if (
            reader == "MPAS"
            and _parse_time_res(params["tim_res"]) == (1, "ME")
            and actual is not None
            and actual.shape == expected.shape
            and actual.dtype.kind == "M"
        ):
            # Only the outer edges may be clipped. Partial means carry the exact midpoint.
            for i in (0, -1):
                left, right = actual[i]
                if left < right and left + (right - left) / 2 == time.values[i]:
                    if i == 0:
                        expected[0, 0] = max(expected[0, 0], left)
                    else:
                        expected[-1, 1] = min(expected[-1, 1], right)
        if not np.array_equal(actual, expected):
            raise ValueError(f"Invalid native {reader} time bounds in {path} for {params['tim_res']}")
    return field


def station_samples(processor, field, params):
    """Only call after selecting native cells and checking annual coverage."""
    from openbench.data._processing_yearly import _cross_year_bins
    from openbench.data.station_missing import mask_station_missing

    data, _ = processor.process_units(mask_station_missing(field), params["varunit"], "sim")
    if processor._is_climatology_mode():
        return data
    if _cross_year_bins(processor):
        sites = processor.station_list
        if (sites["use_syear"] != processor.minyear).any() or (sites["use_eyear"] != processor.maxyear).any():
            # Let process_extracted_data clip each site's years before grouping the samples.
            return data
    return processor._resample_to_compare_resolution(data, "native station samples")


def regular_station_grid(processor, layout, path):
    """Only use an allocation table on its own regular geographic lattice."""
    import xarray as xr

    if getattr(processor, "station_matching_method", None) == "cama_allocation":
        from openbench.data.routing import validate_allocation_axes

        validate_allocation_axes(layout.lat, layout.lon, path, processor.sim_grid_res)
    return xr.Dataset(coords={"lat": layout.lat, "lon": layout.lon})


def extract_regular_stations(processor, params, files, read, reader):
    """Sample an already verified fixed grid before converting and resampling."""
    import xarray as xr

    from openbench.data.time_position import project_time_shift

    shift = project_time_shift(processor, "sim", params["tim_res"])
    name = params["varname"][0]
    first_path, first_layout = next(iter(files.values()))
    size = max(1, min(1024, 2**24 // max(1, sum(layout.count for _, layout in files.values()) * 24)))
    grid = regular_station_grid(processor, first_layout, first_path)
    for worker, indexers in processor._station_index_batches(grid, "sim", ("lat", "lon", "lat", "lon"), size):
        if not indexers:
            worker._extract_station_batch("sim", xr.Dataset(), None, 0)
            continue
        from openbench.data.cama_pairs import combine, expand

        indexers, plan = expand(worker, grid, indexers)
        year_aligned = len(files) == 1 or (
            not worker._is_climatology_mode()
            and _parse_time_res(getattr(worker, "compare_tim_res", None)) in {(1, "D"), (1, "ME")}
        )
        parts = []
        for year, (path, layout) in files.items():
            with read(path, native_points=(layout, indexers)) as points:
                if name not in points:
                    raise ValueError(f"Missing native {reader} station field {name} in {path}")
                field = station_field(combine(points, plan), params, year, path, reader)
                if shift:
                    # Check and clip after joining the native years, so local midnight
                    # can select a sample from the previous or following UTC year.
                    parts.append(field.load())
                    continue
                # As with grid evaluation, validate first, then pad absent dates at the native frequency.
                data = worker.check_dataset_time_integrity(
                    field,
                    year,
                    year,
                    params["tim_res"],
                    "sim",
                    source_files=[str(path)],
                )
                if getattr(worker, "date_range", None):
                    # Clip native samples before aggregating partial months or cross-year bins.
                    data = worker.select_timerange(data, year, year, params["tim_res"])
                    if data.sizes["time"] == 0:
                        continue
                parts.append(station_samples(worker, data, params) if year_aligned else data)
        if not parts:
            raise ValueError(f"No {reader} station samples in requested date_range {worker.date_range}")
        combined = xr.concat(parts, dim="time", coords="minimal", compat="equals", join="exact")
        if shift:
            combined = worker.check_dataset_time_integrity(
                combined, processor.minyear, processor.maxyear, params["tim_res"], "sim"
            )
            combined = worker.select_timerange(combined, processor.minyear, processor.maxyear, params["tim_res"])
            if not combined.sizes["time"]:
                raise ValueError(f"No {reader} station samples in requested date_range {worker.date_range}")
        if shift or not year_aligned:
            combined = station_samples(worker, combined, params)
        grid = combined.to_dataset(name=name)
        worker._extract_station_batch("sim", grid, ("lat", "lon"), 0)
