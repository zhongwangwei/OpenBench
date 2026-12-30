"""Year splitting/combining and file-group preprocessing helpers."""

from __future__ import annotations

from contextlib import ExitStack
from datetime import timedelta
import gc
import logging
import os
import sys
import time
from typing import Callable, List, Literal

import xarray as xr
from joblib import Parallel, delayed

from openbench.data._station_pool import preprocessing_parallel
from openbench.data.time_position import hourly_midpoints, project_time_shift

from openbench.data._processing_transforms import (
    _adjacent_steps,
    _calendar_bounds,
    _first_of_day_mask,
    effective_date_bounds,
    running_amounts,
)
from openbench.data._processing_utils import performance_monitor, regional_grid
from openbench.util.netcdf import write_netcdf_atomic as _write_netcdf_atomic

_REDUCED_YEAR_MEMORY = 64 * 1024**2
_NATIVE_BATCH_FILES = 64

# A worker either finished the remap, wrote scratch for the next pass, or had no samples.
YearResult = int | None | Literal["empty"]


def _grid_window(year, window, starts, step):
    """Use the same project window for borrowing, differencing and selection."""
    first, last = effective_date_bounds(year, year, window, monthly=step[1] == "ME")
    if first is None or last is None:
        return None, None
    return _calendar_bounds(starts, first, last, monthly=step[1] == "ME")


def _timezone_edge_years(year, window, times, starts, step, shift, position, data=None):
    """Probe only neighbors that can supply a missing interval in the project window."""
    first, last = _grid_window(year, window, starts, step)
    if first is None or last is None or first > last:
        return
    n, unit = step
    stride = timedelta(hours=n) if unit == "h" else timedelta(days=n)
    zone = timedelta(hours=shift)
    samples = hourly_midpoints(starts, step, position, data)
    # Writers can group by the raw label or by the represented interval.
    first_shift = max(zone, zone + (samples[0] - min(times[0], starts[0])))
    last_shift = min(zone, zone + (samples[-1] - times[-1]))
    # An aligned midnight start has its first midpoint inside January.
    first_sample = first + (samples[0] + zone - first) % stride
    if (first_sample - first_shift).year < year and samples[0] + zone - stride >= first:
        yield year - 1
    if (last - last_shift).year > year and samples[-1] + zone + stride <= last:
        yield year + 1


def _running_predecessor(previous, current, starts, step):
    """Validate both clocks before differencing totals from separate files."""
    index = current.indexes["time"]
    times = previous.indexes.get("time")
    if not isinstance(times, type(index)) or not times.is_unique or not times.is_monotonic_increasing:
        return None
    if getattr(times, "calendar", None) != getattr(index, "calendar", None):
        raise ValueError("Running total calendars differ across the year boundary")
    if not len(times) or not _adjacent_steps(times[-1:].append(index[:1]), step)[0]:
        return None
    if previous.attrs.get("units") != current.attrs.get("units"):
        raise ValueError("Running total units differ across the year boundary")
    if "_ob_interval_start" in previous.coords:
        prev_start = previous["_ob_interval_start"].to_index()[-1:]
        if not _adjacent_steps(prev_start.append(starts[:1]), step)[0]:
            return None
    return previous.isel(time=slice(-1, None))


def _cross_year_bins(processor) -> bool:
    """Can a comparison bin or its label cross a year boundary?"""
    from openbench.data.time_utils import _parse_time_res

    count, unit = _parse_time_res(getattr(processor, "compare_tim_res", None)) or (0, "")
    if getattr(processor, "minyear", None) == getattr(processor, "maxyear", None):
        return unit == "W" or (unit == "ME" and count > 1)
    if unit == "h":
        return count > 0 and 24 % count != 0
    return unit == "W" or count > 1


def _spill_block(block, path, stack):
    from openbench.data._processing_selection import open_field_dataset

    _write_netcdf_atomic(block, path, compression=False)
    saved = stack.enter_context(open_field_dataset(path, chunked=True, force_chunking=True))
    return next(iter(saved.data_vars.values())).rename(block.name)


def _processing_attr(name: str, fallback=None):
    """Resolve monkeypatch-friendly attributes from openbench.data.processing."""
    processing = sys.modules.get("openbench.data.processing")
    if processing is not None and hasattr(processing, name):
        return getattr(processing, name)
    return fallback


class YearlyPreprocessingMixin:
    # Supplied by the assembled dataset processor.
    item: str
    casedir: str
    minyear: int
    maxyear: int
    num_cores: int
    compare_tim_res: str
    get_optimal_cores: Callable[[float], int]
    create_target_grid: Callable[[], xr.Dataset]
    _is_climatology_mode: Callable[[], bool]
    _clip_grid_region: Callable
    _accumulation_mode: Callable[[str], str]
    _deaccumulate_if_configured: Callable
    _find_data_files: Callable
    _find_single_file: Callable
    _frequency_rank: Callable
    _resample_to_compare_resolution: Callable
    select_var: Callable
    select_timerange: Callable
    check_coordinate: Callable
    check_time: Callable
    check_dataset_time_integrity: Callable
    process_units: Callable

    @performance_monitor
    def split_year(
        self, ds: xr.Dataset, casedir: str, suffix: str, prefix: str, use_syear: int, use_eyear: int, datasource: str
    ) -> set[int]:
        def save_year(casedir: str, suffix: str, prefix: str, ds: xr.Dataset, year: int) -> int | None:
            ds_year = None
            try:
                ds_year = ds.sel(time=slice(str(year), str(year)))
                if ds_year.sizes["time"] == 0:
                    return year
                # DataArray attributes include the units that choose sum versus mean.
                if isinstance(ds_year, xr.Dataset):
                    ds_year.attrs = {}
                output_file = os.path.join(casedir, "scratch", f"{datasource}_{prefix or ''}{year}{suffix or ''}.nc")
                _write_netcdf_atomic(ds_year, output_file, compression=None)
                logging.debug(f"Saved {output_file}")
                return None
            finally:
                # Clean up memory
                if ds_year is not None and hasattr(ds_year, "close"):
                    ds_year.close()

        try:
            dataset_size_gb = ds.nbytes / (1024**3)

            years = list(range(use_syear, use_eyear + 1))
            if not years:
                raise ValueError(f"No years to split: {use_syear} > {use_eyear}")
            # More workers than output years only duplicate the lazy dataset graph
            # and can multiply memory use without creating additional work.
            optimal_cores = min(self.get_optimal_cores(dataset_size_gb), self.num_cores, len(years))
            logging.debug(f"Using {optimal_cores} cores for splitting years")

            skipped = preprocessing_parallel(_processing_attr("Parallel", Parallel), optimal_cores)(
                _processing_attr("delayed", delayed)(save_year)(casedir, suffix, prefix, ds, year) for year in years
            )
            return {year for year in skipped if year is not None}
        finally:
            if hasattr(ds, "close"):
                ds.close()
            gc.collect()

    def _position_year(self, data, files, native_year, datasource, tim_res, *, last_year=None):
        """Keep the native index for differencing, and use the represented interval for year selection."""
        from openbench.data.time_position import apply_time_position, get_time_position

        source = getattr(self, f"{datasource}_source", datasource)
        model = getattr(self, f"{source}_model", source) if datasource == "sim" else None

        if "_ob_interval_start" in data.coords:
            return data
        labels = apply_time_position(
            data,
            position=get_time_position(self, datasource, data, tim_res),
            tim_res=tim_res,
            source_files=files,
            model=model,
            item=self.item,
            native_name=getattr(data, "name", ""),
            years=(native_year, last_year or native_year),
        )
        return data.assign_coords(_ob_interval_start=("time", labels.time.values))

    def _include_timezone_edge(
        self, ds, year, other, dirx, prefix, suffix, varname, datasource, tim_res, yearly, shift
    ):
        """Position files independently, then borrow only the samples shifted into the requested year."""
        from openbench.data.time_position import get_time_position
        from openbench.data.time_utils import _parse_time_res

        paths = self._find_data_files(dirx, prefix, other, suffix, datasource, varname=varname)
        if not paths:
            return ds
        step = _parse_time_res(tim_res)

        def sample_times(field):
            position = get_time_position(self, datasource, field, tim_res)
            return hourly_midpoints(field["_ob_interval_start"].to_index(), step, position, field)

        groups = reversed(paths) if other < year else paths
        if yearly and len(paths) > 1:
            groups = [paths]
        need_seed = other < year and self._accumulation_mode(datasource) in {"run", "day", "year"}
        pieces = [ds]
        seen = ds.indexes["time"]
        for files in groups:
            extra, handle = self.select_var(
                other, other, tim_res, files, varname, datasource, load=False, return_source=True
            )
            try:
                extra = self._position_year(extra, files, other, datasource, tim_res)
                local = sample_times(extra) + timedelta(hours=shift)
                # Adjacent shards can repeat a boundary label. Only crossing the
                # project year ends the search, including for the raw predecessor.
                overlap = extra.indexes["time"].isin(seen)
                if overlap.all():
                    continue
                if overlap.any():
                    extra = extra.isel(time=~overlap)
                    local = local[~overlap]
                keep = local.year == year
                if not keep.any():
                    # The first borrowed total can be the only record in its file.
                    if need_seed and len(pieces) > 1 and len(local) and local[-1].year < year:
                        first = pieces[-1]
                        starts = first["_ob_interval_start"].to_index()
                        seed = _running_predecessor(extra, first, starts, step)
                        if seed is not None:
                            pieces.append(seed.load())
                    break
                start, stop = keep.nonzero()[0][[0, -1]]
                # Running totals also need the preceding raw sample.
                if need_seed:
                    if extra.attrs.get("units") != ds.attrs.get("units"):
                        raise ValueError("Running total units differ across the year boundary")
                    start = max(0, start - 1)
                pieces.append(extra.isel(time=slice(start, stop + 1)).load())
                if not keep.all():
                    break
                seen = seen.append(pieces[-1].indexes["time"])
            finally:
                handle.close()
        if len(pieces) == 1:
            return ds
        # Adjacent files need not both carry explicit CF midpoints.
        if any("_ob_interval_midpoint" in part.coords for part in pieces):
            for i, part in enumerate(pieces):
                if "_ob_interval_midpoint" not in part.coords:
                    pieces[i] = part.assign_coords(_ob_interval_midpoint=("time", sample_times(part)))
        return xr.concat(pieces, dim="time", join="exact").sortby("time")

    def _include_year_end(self, ds, year, dirx, prefix, suffix, varname, datasource, tim_res, *, yearly, files=None):
        """Some writers open the next file before writing the last interval of December."""
        from openbench.data.time_position import _boundary, get_time_position
        from openbench.data.time_utils import _parse_time_res

        times = ds.indexes.get("time")
        if times is None or not len(times) or not hasattr(times[0], "year"):
            return ds
        shift = project_time_shift(self, datasource, tim_res, data=ds)
        bounded = "_ob_interval_start" in ds.coords
        position = get_time_position(self, datasource, ds, tim_res)
        step = _parse_time_res(tim_res)
        # Auto can resolve to a model-specific end label even without CF bounds.
        # Use the actual correction rather than assuming a full native step.
        window = getattr(self, "date_range", None)
        auto_model = position == "auto" and not bounded and datasource == "sim"
        # An hourly interval can straddle New Year even without a timezone shift.
        hourly = step and step[1] == "h" and (bounded or position in {"start", "end"})
        if not shift and not hourly and times[-1].year != year:
            return ds
        if (
            step
            and step[1] in {"h", "D"}
            and (shift or auto_model or hourly or (window and (bounded or position == "end")))
        ):
            current = self._position_year(ds, files, year, datasource, tim_res)
            starts = current["_ob_interval_start"].to_index()
            if not shift and not hourly and starts.equals(times):
                return ds
            for other in _timezone_edge_years(year, window, times, starts, step, shift, position, current):
                current = self._include_timezone_edge(
                    current, year, other, dirx, prefix, suffix, varname, datasource, tim_res, yearly, shift
                )
            return current
        if bounded:
            # A run may start in January yet store December's final interval in the next file.
            if ds["_ob_interval_start"].values[-1] == times[-1]:
                return ds
        elif auto_model and step and step[1] in {"ME", "YE"}:
            # An end-labelled calendar period can close in the next file.
            current = self._position_year(ds, files, year, datasource, tim_res)
            if current["_ob_interval_start"].to_index()[-1] >= times[-1]:
                return ds
        elif position != "end":
            return ds
        if not step or step[0] <= 0 or not _boundary(times[-1], *step):
            return ds
        if window and step[1] == "ME":
            _, last = effective_date_bounds(year, year, window, monthly=True)
            if last is None or last.month < 13 - step[0]:
                return ds
        paths = self._find_data_files(dirx, prefix, year + 1, suffix, datasource, varname=varname)
        if not paths:
            return ds
        # A yearly compute expression can require several complementary files.
        files = paths if yearly and len(paths) > 1 else paths[0]
        extra, source = self.select_var(
            year + 1, year + 1, tim_res, files, varname, datasource, load=False, return_source=True
        )
        try:
            index = extra.indexes.get("time")
            if index is None or not len(index) or not hasattr(index[0], "year"):
                return ds
            stamp = index[0]
            if stamp.year != year + 1 or not _boundary(stamp, 1, "YE"):
                return ds
            if bounded and (
                "_ob_interval_start" not in extra.coords or extra["_ob_interval_start"].dt.year.values[0] != year
            ):
                return ds
            last = extra.isel(time=slice(0, 1)).load()
            if "_ob_interval_midpoint" not in ds.coords:
                last = last.drop_vars("_ob_interval_midpoint", errors="ignore")
            return xr.concat([ds, last], dim="time", join="exact")
        finally:
            source.close()

    @performance_monitor
    def combine_year(
        self,
        year: int,
        casedir: str,
        dirx: str,
        suffix: str,
        prefix: str,
        varname: List[str],
        datasource: str,
        tim_res: str,
        *,
        return_sources: bool = False,
        source_stack: ExitStack | None = None,
    ) -> xr.Dataset:
        var_files = self._year_inputs(dirx, prefix, year, suffix, datasource, varname)
        data0 = self._combine_files(var_files, year, tim_res, varname, datasource, source_stack)
        return (data0, var_files) if return_sources else data0

    def _year_inputs(self, dirx, prefix, year, suffix, datasource, varname):
        files = self._find_data_files(dirx, prefix, year, suffix, datasource, varname=varname)
        if not files:
            raise FileNotFoundError(
                f"No data files found for year {year} in {dirx} (prefix='{prefix}', suffix='{suffix}')"
            )
        return files

    def _combine_files(self, var_files, year, tim_res, varname, datasource, source_stack):
        mapping = getattr(self, "native_station_ids", None)
        if not (
            datasource == "sim"
            and mapping
            and mapping.get("id_var")
            and source_stack is not None
            and len(var_files) > _NATIVE_BATCH_FILES
        ):
            return self._concat_sources(var_files, year, tim_res, varname, datasource, source_stack).sortby("time")

        import tempfile

        # Resolve IDs inside each file, then detach just the selected series. Keep
        # all timestamps for the usual whole-year alignment and unit conversion.
        blocks = []
        remaining = _REDUCED_YEAR_MEMORY
        spill = None
        for start in range(0, len(var_files), _NATIVE_BATCH_FILES):
            with ExitStack() as sources:
                batch = var_files[start : start + _NATIVE_BATCH_FILES]
                block = self._concat_sources(batch, year, tim_res, varname, datasource, sources)
                # The first file's integer packing need not apply to other files.
                block.encoding = {}
                remaining -= block.nbytes
                if remaining >= 0:
                    block.load(scheduler="synchronous")
                else:
                    if spill is None:
                        spill = source_stack.enter_context(
                            tempfile.TemporaryDirectory(dir=os.path.join(self.casedir, "scratch"))
                        )
                    block = _spill_block(block, os.path.join(spill, f"{start}.nc"), source_stack)
                blocks.append(block)
        return xr.concat(blocks, dim="time", join="exact").sortby("time")

    def _concat_sources(self, var_files, year, tim_res, varname, datasource, source_stack):
        from openbench.data.time_utils import _parse_time_res

        datasets = []
        # Keeping 12 multi-field model files open can dwarf the selected monthly field.
        monthly_limit = _REDUCED_YEAR_MEMORY // max(1, len(var_files)) if _parse_time_res(tim_res) == (1, "ME") else 0
        options: dict = {} if source_stack is None else {"load": False, "return_source": True, "force_chunking": True}
        if monthly_limit and source_stack is not None:
            options["monthly_limit"] = monthly_limit
        with ExitStack() as eager:
            for file in var_files:
                selected = self.select_var(year, year, tim_res, file, varname, datasource, **options)
                if source_stack is not None:
                    ds, source = selected
                    if monthly_limit and ds.nbytes <= monthly_limit:
                        try:
                            ds.load(scheduler="synchronous")
                        finally:
                            source.close()
                    else:
                        source_stack.callback(source.close)
                else:
                    ds = selected
                    if hasattr(ds, "close"):
                        eager.callback(ds.close)
                datasets.append(ds)
            return xr.concat(datasets, dim="time")

    def check_file_exist(self, file: str) -> str:
        if not os.path.exists(file):
            logging.error(f"File '{file}' not found.")
            raise FileNotFoundError(f"File '{file}' not found.")
        return file

    def check_all(
        self,
        dirx: str,
        syear: int,
        eyear: int,
        tim_res: str,
        varunit: str,
        varname: List[str],
        groupby: str,
        casedir: str,
        suffix: str,
        prefix: str,
        datasource: str,
    ) -> set[int] | YearResult:
        if groupby == "single":
            return self.preprocess_single_file(
                dirx, syear, eyear, tim_res, varunit, varname, casedir, suffix, prefix, datasource
            )
        elif groupby != "year":
            return self.preprocess_non_yearly_files(
                dirx, syear, eyear, tim_res, varunit, varname, casedir, suffix, prefix, datasource
            )
        else:
            return self.preprocess_yearly_files(
                dirx, syear, eyear, tim_res, varunit, varname, casedir, suffix, prefix, datasource
            )

    @performance_monitor
    def preprocess_single_file(
        self,
        dirx: str,
        syear: int,
        eyear: int,
        tim_res: str,
        varunit: str,
        varname: List[str],
        casedir: str,
        suffix: str,
        prefix: str,
        datasource: str,
    ) -> set[int]:
        logging.debug("The dataset groupby is Single --> split it to Year")
        varfile = self._find_single_file(dirx, prefix, suffix, datasource, varname=varname)
        source_ds = None
        try:
            ds, source_ds = self.select_var(
                syear,
                eyear,
                tim_res,
                varfile,
                varname,
                datasource,
                load=False,
                return_source=True,
            )
            ds = self.check_coordinate(ds)
            current_varunit = getattr(self, f"{datasource}_varunit", varunit)
            ds = self._aligned_grid_amounts(
                ds, datasource, None, syear, eyear, tim_res, current_varunit, varfile, single=True
            )
            ds, varunit = self.process_units(ds, current_varunit, datasource)
            return self.split_year(ds, casedir, suffix, prefix, self.minyear, self.maxyear, datasource)
        finally:
            if source_ds is not None:
                source_ds.close()

    def _run_seed(
        self,
        ds,
        year,
        dirx,
        prefix,
        suffix,
        varname,
        datasource,
        tim_res,
        *,
        yearly,
        files=None,
        labels=None,
    ):
        """Find one immediately adjacent running total before time alignment clips the year."""
        import pandas as pd

        from openbench.data.time_position import _step, get_time_position, position_labels
        from openbench.data.time_utils import _parse_time_res

        step = _parse_time_res(tim_res)
        index = ds.indexes.get("time")
        if (
            not step
            or step[0] <= 0
            or not isinstance(index, (pd.DatetimeIndex, xr.CFTimeIndex))
            or not len(index)
            or getattr(index, "tz", None) is not None
            or not index.is_monotonic_increasing
            or not index.is_unique
            or getattr(self, f"{datasource}_data_type", "") == "stn"
        ):
            return None
        mode = self._accumulation_mode(datasource)
        if mode not in {"run", "day", "year"}:
            return None
        if mode == "day" and step[1] == "h" and _first_of_day_mask(index[:1], pd.Timedelta(*step))[0]:
            return None
        shift = project_time_shift(self, datasource, tim_res, data=ds)
        if mode == "year" and shift <= 0:
            return None
        edge = index[0].replace(year=year, month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
        if "_ob_interval_start" in ds.coords:
            labels = ds["_ob_interval_start"].values
        elif labels is None:
            source = getattr(self, f"{datasource}_source", datasource)
            labels = position_labels(
                index,
                tim_res,
                position=get_time_position(self, datasource, ds, tim_res),
                source_files=files,
                years=(year, year),
                model=getattr(self, f"{source}_model", source) if datasource == "sim" else None,
                item=self.item,
                native_name=ds.name,
                cell_methods=ds.attrs.get("cell_methods", ""),
            )
        starts = type(index)(labels)
        # Only a December interval shifted into the project year can need
        # an earlier total. January starts a new accumulation on the source clock.
        if mode == "year" and starts[0].year != year - 1:
            return None
        position = get_time_position(self, datasource, ds, tim_res)
        first = hourly_midpoints(starts[:1], step, position, ds)[0] + pd.Timedelta(hours=shift)
        if not starts.is_monotonic_increasing or first.year != year:
            return None
        # The first local sample can need a raw total outside the output window.
        next_step = _step(edge, *step)
        if not any(edge <= stamp < next_step for stamp in (first, starts[0], index[0])):
            return None
        window = getattr(self, "date_range", None)
        if window:
            start, end = _grid_window(year, window, starts, step)
            if start is None or end is None or start > end:
                return None
            if step[1] == "h" or position == "instant":
                if not start <= first <= end:
                    return None
            # Calendar totals represent the whole first period, even with an interior label.
            elif start >= next_step or end < edge:
                return None
        paths = self._find_data_files(dirx, prefix, year - 1, suffix, datasource, varname=varname)
        if not paths:
            return None
        files = paths if yearly and len(paths) > 1 else paths[-1]
        previous, source = self.select_var(
            year - 1, year - 1, tim_res, files, varname, datasource, load=False, return_source=True
        )
        try:
            if mode == "year":
                previous = self._position_year(previous, files, year - 1, datasource, tim_res)
            endpoint = _running_predecessor(previous, ds, starts, step)
            if endpoint is None:
                return None
            if mode != "year":
                endpoint = endpoint.drop_vars(["_ob_interval_start", "_ob_interval_midpoint"], errors="ignore")
            return self.check_coordinate(endpoint).load()
        finally:
            source.close()

    def _aligned_grid_amounts(
        self, ds, datasource, seed, syear, eyear, tim_res, unit, files, *, single=False, verified_labels=None
    ):
        # End-labelled totals need their raw predecessor before year clipping
        # discards midnight. Check gaps before time labels are rounded.
        accumulation = self._accumulation_mode(datasource)
        if accumulation in {"run", "day"}:
            ds = self.check_time(ds, syear, eyear, tim_res)
            if seed is not None:
                seed = self.check_time(seed, syear - 1, syear - 1, tim_res)
            ds = running_amounts(ds, self.item, tim_res, unit, seed=seed, mode=accumulation)
        elif accumulation:
            # The reset belongs to the represented source year. Difference
            # before project-time clipping or filling a partial output window.
            ds = self._position_year(ds, files, syear, datasource, tim_res, last_year=eyear)
            if seed is not None:
                if set(seed.dims) != set(ds.dims):
                    raise ValueError("Running total dimensions differ across the year boundary")
                attrs = ds.attrs
                ds = xr.concat([seed, ds], dim="time", join="exact")
                ds.attrs = attrs
            ds = self.check_time(ds.assign_coords(time=ds["_ob_interval_start"].values), syear, eyear, tim_res)
            ds = self._deaccumulate_if_configured(ds, datasource, tim_res=tim_res)
            if seed is not None:
                ds = ds.isel(time=slice(1, None))
        if verified_labels is None:
            ds = self.check_dataset_time_integrity(
                ds, syear, eyear, tim_res, datasource, source_files=files, single=single
            )
        else:
            ds = ds.assign_coords(time=verified_labels)
        if single:
            ds = self.select_timerange(ds, self.minyear, self.maxyear, tim_res, datasource)
        # Keep the full grid until the seed and timestamps have been aligned.
        if regional_grid(self, datasource) and all(
            axis in ds.indexes and ds[axis].dims == (axis,) for axis in ("lat", "lon")
        ):
            # The remapper uses float32 coordinates. Defer ambiguous edges to it.
            if all(ds[axis].equals(ds[axis].astype("float32")) for axis in ("lat", "lon")):
                clipped = self._clip_grid_region(ds)
                if min(clipped.sizes["lat"], clipped.sizes["lon"]) >= 2:
                    return clipped
        return ds

    def _resample_grid_before_scratch(self, ds, datasource, tim_res):
        from openbench.data.cama_pairs import active

        if active(self, datasource):
            # Pair the same native time steps before any temporal averaging.
            return ds
        if getattr(self, f"{datasource}_data_type", "grid") != "stn" and not self._is_climatology_mode():
            source_rank = self._frequency_rank(tim_res)
            target_rank = self._frequency_rank(self.compare_tim_res)
            if (
                source_rank is not None
                and target_rank is not None
                and source_rank < target_rank
                and not _cross_year_bins(self)
            ):
                # After clipping, avoid a separate backend read or Dask reduction per time bin.
                if ds.nbytes <= _REDUCED_YEAR_MEMORY and regional_grid(self, datasource):
                    ds = ds.load(scheduler="synchronous")
                return self._resample_to_compare_resolution(ds, f"{datasource} yearly grid data", tim_res)
        return ds

    def _reduce_months(self, files, year, tim_res, varname, datasource, unit, dirx, prefix, suffix, stack, casedir):
        """Reduce complete subdaily grids while only one month's sources are live."""
        import tempfile

        import pandas as pd

        from openbench.data.interval_aggregation import month_windows, monthly_files
        from openbench.data.time_position import get_time_position, position_labels
        from openbench.data.time_utils import _parse_time_res

        if project_time_shift(self, datasource, tim_res):
            return None
        batches = monthly_files(files, year)
        if not batches:
            return None
        hours = _parse_time_res(tim_res)[0]
        step = pd.Timedelta(hours=hours)
        blocks: list[xr.DataArray] = []
        previous = None
        spill = None
        accumulated = self._accumulation_mode(datasource)
        if accumulated in {"year", "day"}:
            # Year- and day-reset deaccumulation need the previous month's final raw total.
            # Fall back to the full-year path so months 2–12 never drop their first step.
            return None
        for (start, width), batch in zip(month_windows(year), batches, strict=True):
            with ExitStack() as sources:
                data = self._combine_files(batch, year, tim_res, varname, datasource, sources)
                data = self.check_coordinate(data)
                index = data.indexes.get("time")
                if (
                    not isinstance(index, pd.DatetimeIndex)
                    or index.tz is not None
                    or len(index) != width // hours
                    or "_ob_interval_start" in data.coords
                ):
                    return None
                if start.month == 1:
                    # Infer auto from the entire file period, never from a partial month.
                    offset = index[0] - start
                    position = get_time_position(self, datasource, data, tim_res)
                    if offset < pd.Timedelta(0) or offset > step:
                        return None
                    expected = pd.date_range(start, pd.Timestamp(year + 1, 1, 1) - step, freq=step)
                    source = getattr(self, f"{datasource}_source", datasource)
                    labels = position_labels(
                        expected + offset,
                        tim_res,
                        position=position,
                        source_files=files,
                        years=(year, year),
                        model=getattr(self, f"{source}_model", source) if datasource == "sim" else None,
                        item=self.item,
                        native_name=data.name,
                        cell_methods=data.attrs.get("cell_methods", ""),
                    )
                    samples = hourly_midpoints(pd.DatetimeIndex(labels), (hours, "h"), position)
                    if not (samples.floor(step) == expected).all():
                        return None
                    phase = samples[0] - start
                    unit = getattr(self, f"{datasource}_varunit", unit)
                    previous = self._run_seed(
                        data, year, dirx, prefix, suffix, varname, datasource, tim_res, yearly=False, labels=labels
                    )
                starts = pd.date_range(start, periods=width // hours, freq=step)
                if not (index == starts + offset).all() or getattr(self, f"{datasource}_varunit", unit) != unit:
                    return None
                data = self.check_time(data, year, year, tim_res)
                labels = starts + phase
                amounts = self._aligned_grid_amounts(
                    data, datasource, previous, year, year, tim_res, unit, batch, verified_labels=labels
                )
                previous = data.isel(time=slice(-1, None)) if accumulated and start.month < 12 else None
                converted, _ = self.process_units(amounts, unit, datasource)
                if getattr(self, "date_range", None):
                    converted = self.select_timerange(converted, year, year, tim_res)
                    if converted.sizes["time"] == 0:
                        # The next month's first increment still needs this month's final total.
                        if previous is not None:
                            previous.load(scheduler="synchronous")
                        continue
                block = self._resample_grid_before_scratch(converted, datasource, tim_res)
                if not blocks and block.nbytes * 12 > _REDUCED_YEAR_MEMORY:
                    spill = stack.enter_context(tempfile.TemporaryDirectory(dir=os.path.join(casedir, "scratch")))
                if spill:
                    if previous is not None:
                        previous.load(scheduler="synchronous")
                    block = _spill_block(block, os.path.join(spill, f"{start.month}.nc"), stack)
                elif previous is not None:
                    import dask

                    # Compute both outputs together so the last source chunk is read only once.
                    block, previous = dask.compute(block, previous, scheduler="synchronous")
                else:
                    block.load(scheduler="synchronous")
                blocks.append(block)
        return xr.concat(blocks, dim="time", join="exact") if blocks else converted

    @performance_monitor
    def preprocess_non_yearly_files(
        self,
        dirx: str,
        syear: int,
        eyear: int,
        tim_res: str,
        varunit: str,
        varname: List[str],
        casedir: str,
        suffix: str,
        prefix: str,
        datasource: str,
        *,
        prepare_remap: Callable | None = None,
        regrid_workers: int = 1,
    ) -> YearResult:
        logging.debug("The dataset groupby is not Year --> combine it to Year")
        # Keep source handles and Windows path aliases valid through the lazy
        # scratch write. xarray can evict and reopen files within its file cache.
        station = "stn" in (getattr(self, "ref_data_type", None), getattr(self, "sim_data_type", None))
        from openbench.data.time_utils import _parse_time_res

        # Only whole-day/month bins are independent across years. Ordinary
        # interval labels use the unit-aware xarray reducer, not snapshot quadrature.
        step = _parse_time_res(tim_res)
        early = (
            not station
            and step is not None
            and step[1] == "h"
            and 0 < step[0] < 24
            and 24 % step[0] == 0
            and _parse_time_res(getattr(self, "compare_tim_res", None)) in {(1, "D"), (1, "ME")}
        )
        with ExitStack() as sources:
            source_files = self._year_inputs(dirx, prefix, syear, suffix, datasource, varname)
            ds = None
            if early and syear == eyear and datasource != "stat" and not self._is_climatology_mode():
                ds = self._reduce_months(
                    source_files, syear, tim_res, varname, datasource, varunit, dirx, prefix, suffix, sources, casedir
                )
            if ds is None:
                sources.close()  # Discard any speculative month shards before the whole-year fallback.
                ds = self._combine_files(source_files, syear, tim_res, varname, datasource, sources)
                ds = self._include_year_end(
                    ds, syear, dirx, prefix, suffix, varname, datasource, tim_res, yearly=False, files=source_files
                )
                ds = self.check_coordinate(ds)
                current_varunit = getattr(self, f"{datasource}_varunit", varunit)
                seed = self._run_seed(
                    ds, syear, dirx, prefix, suffix, varname, datasource, tim_res, yearly=False, files=source_files
                )
                ds = self._aligned_grid_amounts(
                    ds, datasource, seed, syear, eyear, tim_res, current_varunit, source_files
                )
                ds, varunit = self.process_units(ds, current_varunit, datasource)
                ds = self.select_timerange(ds, syear, eyear, tim_res, datasource)
                if early and ds.sizes.get("time") != 0:
                    ds = self._resample_grid_before_scratch(ds, datasource, tim_res)
            if ds.sizes.get("time") == 0:
                return "empty"
            if prepare_remap is not None:
                finish = prepare_remap(ds, datasource, syear, regrid_workers)
                if finish is not None:
                    finish()
                    return syear
            _write_netcdf_atomic(
                ds,
                os.path.join(casedir, "scratch", f"{datasource}_{prefix or ''}{syear}{suffix or ''}.nc"),
                # None defers to OPENBENCH_NETCDF_COMPRESSION; yearly scratch files
                # are the bulk of the data and feed the final flat-NC combine.
                compression=None,
            )
        return None

    @performance_monitor
    def preprocess_yearly_files(
        self,
        dirx: str,
        syear: int,
        eyear: int,
        tim_res: str,
        varunit: str,
        varname: List[str],
        casedir: str,
        suffix: str,
        prefix: str,
        datasource: str,
        *,
        prepare_remap: Callable | None = None,
        regrid_workers: int = 1,
    ) -> YearResult:
        total_start = time.perf_counter()
        # Use fallback-aware file search (supports prefix_fallback for CaMa etc.)
        found_files = self._find_data_files(dirx, prefix, syear, suffix, datasource, varname=varname)
        if not found_files:
            raise FileNotFoundError(f"No data files found for year {syear} with prefix '{prefix}'")
        if len(found_files) > 1:
            logging.info(f"Found {len(found_files)} files for year {syear}, merging with open_mfdataset")
        varfiles = found_files[0] if len(found_files) == 1 else found_files
        source_ds = None
        try:
            ds, source_ds = self.select_var(
                syear,
                eyear,
                tim_res,
                varfiles,
                varname,
                datasource,
                load=False,
                return_source=True,
            )
            ds = self._include_year_end(
                ds, syear, dirx, prefix, suffix, varname, datasource, tim_res, yearly=True, files=found_files
            )
            ds = self.check_coordinate(ds)
            current_varunit = getattr(self, f"{datasource}_varunit", varunit)
            seed = self._run_seed(
                ds, syear, dirx, prefix, suffix, varname, datasource, tim_res, yearly=True, files=found_files
            )
            ds = self._aligned_grid_amounts(ds, datasource, seed, syear, eyear, tim_res, current_varunit, found_files)
            ds, varunit = self.process_units(ds, current_varunit, datasource)
            ds = self.select_timerange(ds, syear, eyear, tim_res, datasource)
            if ds.sizes.get("time") == 0:
                return "empty"
            read_seconds = time.perf_counter() - total_start
            resample_start = time.perf_counter()
            ds = self._resample_grid_before_scratch(ds, datasource, tim_res)
            resample_seconds = time.perf_counter() - resample_start
            finish = prepare_remap(ds, datasource, syear, regrid_workers) if prepare_remap else None
            if finish is not None:
                read_seconds = time.perf_counter() - total_start - resample_seconds
                write_seconds = 0.0
            else:
                write_start = time.perf_counter()
                _write_netcdf_atomic(
                    ds,
                    os.path.join(casedir, "scratch", f"{datasource}_{prefix or ''}{syear}{suffix or ''}.nc"),
                    compression=None,
                )
                write_seconds = time.perf_counter() - write_start
            if "stn" not in (getattr(self, "ref_data_type", None), getattr(self, "sim_data_type", None)):
                try:
                    target = self.create_target_grid()
                    target_shape = (int(target.sizes.get("lat", 0)), int(target.sizes.get("lon", 0)))
                except AttributeError:
                    target_shape = (0, 0)
                logging.info(
                    "[REGRID_PERF] source=%s year=%d stage=preprocess backend=%s "
                    "read=%.3fs crop=0.000s resample=%.3fs regrid=0.000s write=%.3fs total=%.3fs "
                    "source_grid=%dx%d target_grid=%dx%d time=%d num_cores=%d "
                    "regrid_workers=0 same_grid_bypass=false weight_cache=n/a in_memory=%s",
                    datasource,
                    syear,
                    str(getattr(self, "regrid_backend", "openbench_conservative")),
                    read_seconds,
                    resample_seconds,
                    write_seconds,
                    time.perf_counter() - total_start,
                    int(ds.sizes.get("lat", 0)),
                    int(ds.sizes.get("lon", 0)),
                    target_shape[0],
                    target_shape[1],
                    int(ds.sizes.get("time", 0)),
                    int(getattr(self, "num_cores", 1)),
                    finish is not None,
                )
            if finish is not None:
                finish()
                return syear
        finally:
            if source_ds is not None:
                try:
                    source_ds.close()
                except Exception:
                    pass
        return None
