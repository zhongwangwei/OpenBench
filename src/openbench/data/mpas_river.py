"""Aggregate CoLM and CaMa-Flood discharge on the native routing grid."""

from contextlib import closing
from functools import partial
from itertools import chain, groupby
from pathlib import Path

from netCDF4 import Dataset
import numpy as np
import pandas as pd
import xarray as xr

from openbench.data.mpas_monthly import _HOURS
from openbench.data.native_intervals import write_time_bounds
from openbench.data.time_position import position_labels, read_time_bounds, variable_position
from openbench.util._nc_paths import open_nc_dataset, netcdf_write_path
from openbench.util.netcdf import write_file_atomic


def _routing_dataset(ds, path):
    """Normalize the two dedicated CoLM routing grids without loading the fields."""
    if "outflw" in ds and ("hist_cama_" in path.name.lower() or "f_discharge" not in ds):
        ds = ds.drop_vars("f_discharge", errors="ignore").rename({"outflw": "f_discharge"})
        ds.attrs = {**ds.attrs, "_openbench_cama_outflw": True}
    if "lat_cama" in ds.dims and "lon_cama" in ds.dims:
        ds = ds.rename({"lat_cama": "lat_ucat", "lon_cama": "lon_ucat"})
    return ds


def check_cama_grid(path):
    """CaMA station allocations refer to centers on a specific global lattice."""
    from openbench.data.routing import validate_allocation_grid

    with open_nc_dataset(xr.open_dataset, path, cache=False, decode_times=False) as ds:
        ds = _routing_dataset(ds, path)
        validate_allocation_grid(ds.coords, ds.f_discharge.dims, path, None)


def _check_year(times, year, *, bounds=None):
    dates = pd.DatetimeIndex(times)
    if bounds is not None:
        win_start, win_end = pd.Timestamp(bounds[0]), pd.Timestamp(bounds[1])
        if len(dates) == 1:
            if win_start <= dates[0] < win_end:
                return
        elif len(dates) > 1:
            expected_months = pd.period_range(
                win_start.strftime("%Y-%m"),
                (win_end - pd.Timedelta(microseconds=1)).strftime("%Y-%m"),
                freq="M",
            )
            if np.array_equal(dates.to_period("M"), expected_months):
                return
            step = dates[1] - dates[0]
            if (
                pd.Timedelta(0) < step <= pd.Timedelta(days=1)
                and pd.Timedelta(days=1) % step == pd.Timedelta(0)
                and dates[0] < win_start + step
                and dates[-1] + step >= win_end
                and (dates[1:] - dates[:-1] == step).all()
            ):
                return
        raise ValueError(f"UnitCat {year}: incomplete, overlapping or unsupported discharge timestamps for {bounds}")
    if len(dates) == 12 and np.array_equal(dates.month, np.arange(1, 13)):
        return
    if len(dates) > 12:
        step = dates[1] - dates[0]
        if pd.Timedelta(0) < step <= pd.Timedelta(days=1) and pd.Timedelta(days=1) % step == pd.Timedelta(0):
            start = pd.Timestamp(year, 1, 1)
            end = pd.Timestamp(year + 1, 1, 1)
            if dates[0] < start + step and len(dates) * step == end - start and (dates[1:] - dates[:-1] == step).all():
                return
    raise ValueError(f"UnitCat {year}: incomplete, overlapping or unsupported discharge timestamps")


def _river_clock(ds, path, source_res, position):
    time = ds.indexes["time"]
    if time.hasnans or time.empty:
        raise ValueError(f"UnitCat invalid time in {path}")
    position = variable_position(position, cell_methods=ds.f_discharge.attrs.get("cell_methods"))
    if position == "auto":
        if ("history_window_seconds" in ds) != ("history_window_end_minutes" in ds):
            raise ValueError(f"Inconsistent UnitCat history window metadata in {path}")
        if (name := ds.time.attrs.get("bounds")) and name not in ds:
            raise ValueError(f"UnitCat missing time bounds {name} in {path}")
        bounds = read_time_bounds(ds)
        if bounds is not None:
            starts, ends = map(pd.DatetimeIndex, bounds)
            if not ((starts <= time) & (time <= ends)).all():
                raise ValueError(f"UnitCat timestamp outside its history window in {path}")
            return starts, ends

    if source_res is None and len(time) > 1:
        from openbench.data.mpas_discovery import _resolution

        source_res = _resolution((time[1] - time[0]).total_seconds())
    if position == "auto" and ("hist_cama_" in path.name.lower() or ds.attrs.get("_openbench_cama_outflw")):
        position = "end"
    return position_labels(time, source_res, position=position, source_files=path), None


def _samples(files, start_year, end_year, read_values, source_res, position, shift):
    has_windows = None
    grid = None
    for path in files:
        with open_nc_dataset(xr.open_dataset, path, cache=False, decode_timedelta=False) as ds:
            ds = _routing_dataset(ds, path)
            if "f_discharge" not in ds or ds.f_discharge.dims != ("time", "lat_ucat", "lon_ucat"):
                raise ValueError(f"UnitCat requires f_discharge(time, lat_ucat, lon_ucat) in {path}")
            if not all(name in ds.coords for name in ds.f_discharge.dims) or not isinstance(
                ds.indexes["time"], pd.DatetimeIndex
            ):
                raise ValueError(f"UnitCat requires spatial coordinates and decoded Gregorian time in {path}")
            time, ends = _river_clock(ds, path, source_res, position)
            if shift:
                time = time + shift
                if ends is not None:
                    ends = ends + shift
            # Keep a window straddling the first local midnight for interval validation.
            in_range = (time.year >= start_year) & (time.year <= end_year)
            if ends is not None and shift:
                edge = pd.Timestamp(start_year, 1, 1)
                in_range |= (time < edge) & (ends > edge)
            selected = np.flatnonzero(in_range)
            if not selected.size:
                continue
            windows = ends is not None
            if has_windows is not None and windows != has_windows:
                raise ValueError(f"Inconsistent UnitCat history window metadata in {path}")
            has_windows = windows
            unit = ds.f_discharge.attrs.get("units", "").replace("^", "").replace(" ", "")
            if unit not in {"m3/s", "m3s-1"}:
                raise ValueError(f"Unsupported UnitCat discharge units in {path}: {unit!r}")
            lat, lon = ds.lat_ucat.values, ds.lon_ucat.values
            if grid is None:
                grid = (lat, lon)
                if len(lat) < 2 or len(lon) < 2:
                    raise ValueError(f"UnitCat requires a two-dimensional grid in {path}")
                resolution = abs(float(lat[1] - lat[0]))
                if not resolution or any(
                    not np.isfinite(axis).all()
                    or not np.allclose(np.diff(axis), np.sign(axis[1] - axis[0]) * resolution, atol=1e-6)
                    or axis[1] == axis[0]
                    for axis in grid
                ):
                    raise ValueError(f"UnitCat requires a regular grid in {path}")
            elif not np.array_equal(grid[0], lat) or not np.array_equal(grid[1], lon):
                raise ValueError(f"UnitCat grid changed in {path}")
            block = None
            offset = 0
            for i in selected:
                values = None
                if read_values:
                    # Read adjacent records together, capped at about 16 MiB per request.
                    if block is None or i >= offset + len(block):
                        offset = i
                        length = max(1, 2**24 // (len(lat) * len(lon) * ds.f_discharge.dtype.itemsize))
                        block = ds.f_discharge.isel(time=slice(i, min(i + length, selected[-1] + 1))).values
                    values = block[i - offset]
                yield time[i], ends[i] if windows else None, values, grid


def _aggregate(records, year, bounds, output=None, *, subyear_bounds=None, freq="MS"):
    dates = []
    previous_end = bounds[0]
    index = -1
    offset_bins = freq != "MS" and bounds[0] != bounds[0].floor(freq)
    if output is not None:
        sums = np.zeros(output.shape[1:])
        weights = np.zeros_like(sums)

    def flush():
        if output is not None and index >= 0:
            sums[weights == 0] = np.nan
            np.divide(sums, weights, out=sums, where=weights > 0)
            output[index] = sums
            sums.fill(0)
            weights.fill(0)

    for stamp, end, values, _ in records:
        if subyear_bounds is not None:
            if end is None:
                if stamp < bounds[0] or stamp >= bounds[-1]:
                    continue
                eff_start, eff_end = stamp, None
            else:
                if end <= bounds[0] or stamp >= bounds[-1]:
                    continue
                # Clipping may shorten a source window, but cannot split it across target periods.
                if offset_bins or stamp < bounds[0] or end > bounds[-1]:
                    edge = stamp.normalize() + pd.offsets.MonthBegin() if freq == "MS" else stamp.floor(freq) + freq
                    if end > edge:
                        raise ValueError(f"UnitCat window [{stamp}, {end}) crosses a target boundary at {edge}")
                eff_start = max(stamp, bounds[0])
                eff_end = min(end, bounds[-1])
        else:
            eff_start, eff_end = stamp, end
        if eff_start < bounds[0]:
            raise ValueError(f"UnitCat window [{stamp}, {end}) crosses a target boundary at {bounds[0]}")
        if eff_start >= bounds[index + 1]:
            flush()
            index += 1
            if eff_start >= bounds[index + 1]:
                raise ValueError(f"UnitCat missing data or target finer than source at {bounds[index]}")
        weight = 1.0
        if eff_end is None:
            dates.append(eff_start)
        else:
            if not eff_start < eff_end or previous_end != eff_start:
                raise ValueError(f"UnitCat incomplete or overlapping history window at {stamp}")
            if eff_start < bounds[index] or eff_end > bounds[index + 1]:
                raise ValueError(
                    f"UnitCat window [{stamp}, {end}) crosses a target interval "
                    f"[{bounds[index]}, {bounds[index + 1]}), cannot upsample"
                )
            previous_end = eff_end
            weight = (eff_end - eff_start).total_seconds()
        if output is not None:
            valid = np.isfinite(values)
            np.add(sums, values.astype(float) * weight, out=sums, where=valid)
            weights += valid * weight
    if dates:
        _check_year(dates, year, bounds=subyear_bounds)
    if index != len(bounds) - 2 or (not dates and previous_end != bounds[-1]):
        raise ValueError(f"UnitCat incomplete discharge coverage for {year}")
    if len(bounds) > 13 and len(dates) % (len(bounds) - 1):
        raise ValueError(f"UnitCat source intervals do not divide the target cadence for {year}")
    flush()


def _month_bounds_covering(start, end) -> pd.DatetimeIndex:
    """Build month boundaries covering [start, end], preserving partial head/tail months."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if end_ts <= start_ts:
        return pd.DatetimeIndex([start_ts])
    edges = [start_ts]
    cursor = start_ts.replace(day=1, hour=0, minute=0, second=0, microsecond=0) + pd.DateOffset(months=1)
    while cursor < end_ts:
        edges.append(pd.Timestamp(cursor))
        cursor = cursor + pd.DateOffset(months=1)
    edges.append(end_ts)
    return pd.DatetimeIndex(edges)


def _write_year(path, records, year, bounds, grid, *, subyear_bounds=None, freq="MS"):
    # Stream one target interval at a time rather than holding 8,784 grids in memory.
    with netcdf_write_path(path) as safe, Dataset(safe, "w") as ds:
        lat, lon = grid
        origin = pd.Timestamp(year, 1, 1)
        widths = bounds[1:] - bounds[:-1]
        is_monthly = (
            len(bounds) >= 2
            and bool(np.all(widths >= pd.Timedelta(days=28)))
            and bool(np.all(widths <= pd.Timedelta(days=31)))
            and bool(np.all(bounds[:-1].day == 1))
        )
        labels = bounds[:-1] + pd.Timedelta(days=14) if is_monthly else bounds[:-1] + widths / 2
        for name, values, units in (
            ("time", (labels - origin).total_seconds(), f"seconds since {year}-01-01 00:00:00"),
            ("lat", lat, "degrees_north"),
            ("lon", lon, "degrees_east"),
        ):
            ds.createDimension(name, len(values))
            coord = ds.createVariable(name, "f8", (name,))
            coord.units = units
            coord[:] = values
        seconds = (bounds - origin).total_seconds()
        write_time_bounds(ds, slice(None), np.column_stack((seconds[:-1], seconds[1:])))
        discharge = ds.createVariable("f_discharge", "f8", ("time", "lat", "lon"), fill_value=np.nan)
        discharge.units = "m3 s-1"
        _aggregate(records, year, bounds, discharge, subyear_bounds=subyear_bounds, freq=freq)


def prepare_river(
    files: list[Path],
    start_year: int,
    end_year: int,
    destination: Path | None,
    tim_res: str = "Month",
    *,
    source_res: str | None = None,
    time_position: str = "auto",
    bounds_by_year: dict | None = None,
    shift=None,
) -> float:
    """Average whole UnitCat windows, preserving the native discharge mask.

    mask_complete_upstream describes basin coverage, not discharge validity.
    With no destination only timestamps, windows and grid metadata are read.
    """
    if not files or start_year > end_year:
        raise ValueError("UnitCat needs input files and an ordered year range")
    if tim_res != "Month" and tim_res not in _HOURS:
        raise ValueError(f"Unsupported UnitCat target cadence: {tim_res}")
    freq = "MS" if tim_res == "Month" else pd.Timedelta(hours=_HOURS[tim_res])
    expected = start_year
    with closing(
        _samples(files, start_year, end_year, destination is not None, source_res, time_position, shift)
    ) as samples:
        for year, records in groupby(samples, key=lambda row: max(start_year, row[0].year)):
            if year != expected:
                raise ValueError(f"UnitCat missing or unordered year {expected}")
            first = next(records)
            second = next(records, None)
            grid = first[3]
            records = chain((first,), () if second is None else (second,), records)
            sub_bounds = bounds_by_year.get(year) if bounds_by_year else None
            if sub_bounds is not None:
                if tim_res == "Month":
                    is_monthly_points = first[1] is None and (
                        source_res == "Month"
                        or (second is not None and (second[0] - first[0]) >= pd.Timedelta(days=27))
                    )
                    if is_monthly_points:
                        m_start = pd.Timestamp(sub_bounds[0]).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
                        end_inc = pd.Timestamp(sub_bounds[1]) - pd.Timedelta(microseconds=1)
                        m_end = end_inc.replace(day=1, hour=0, minute=0, second=0, microsecond=0) + pd.DateOffset(
                            months=1
                        )
                        bounds = pd.date_range(m_start, m_end, freq="MS")
                        sub_bounds = (m_start.to_pydatetime(), m_end.to_pydatetime())
                    else:
                        bounds = _month_bounds_covering(sub_bounds[0], sub_bounds[1])
                else:
                    bounds = pd.date_range(sub_bounds[0], sub_bounds[1], freq=freq)
            else:
                bounds = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq=freq)
            if len(bounds) < 2:
                raise ValueError(f"UnitCat window {sub_bounds} contains no complete {tim_res} interval")
            if destination is None:
                _aggregate(records, year, bounds, subyear_bounds=sub_bounds, freq=freq)
            else:
                write_file_atomic(
                    destination / f"riverlake_{year}.nc",
                    partial(
                        _write_year,
                        records=records,
                        year=year,
                        bounds=bounds,
                        grid=grid,
                        subyear_bounds=sub_bounds,
                        freq=freq,
                    ),
                )
            expected += 1
    if expected != end_year + 1:
        raise ValueError(f"UnitCat incomplete discharge coverage for {expected}")
    return abs(float(grid[0][1] - grid[0][0]))
