"""Grid-data processing mixin and regridding helpers for OpenBench datasets."""

from __future__ import annotations

from contextlib import nullcontext
from copy import copy
from functools import partial
import gc
import logging
import os
import sys
import time
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
import xarray as xr
from dask.diagnostics import ProgressBar
from joblib import Parallel, delayed

from openbench.data._station_pool import preprocessing_parallel

from openbench.data.station_missing import StationDataUnavailable
from openbench.util.converttype import Convert_Type
from openbench.util.netcdf import write_netcdf_atomic as _write_netcdf_atomic

from openbench.util._nc_paths import open_nc_dataset, open_nc_mfdataset

try:
    from openbench.util.dataset_loader import (
        write_mfdataset_atomic as write_mfdataset_chunked_atomic,
    )
except ImportError:  # pragma: no cover - mirrors processing.py fallback

    def write_mfdataset_chunked_atomic(paths, output_path, *, sortby=None, compression=None, **kwargs):
        with open_nc_mfdataset(xr.open_mfdataset, paths, **kwargs) as ds:
            if sortby is not None:
                ds = ds.sortby(sortby)
            _write_netcdf_atomic(ds, output_path, compression=compression)


REGRID_ALGORITHM_VERSION = "2026-10-26.regrid-v4-basin-mask"
REGRID_BACKENDS = {
    "openbench_conservative",
    "cdo_remapcon",
    "xesmf_conservative",
    "basic_interpolation",
}


def _processing_attr(name, fallback):
    processing = sys.modules.get("openbench.data.processing")
    return getattr(processing, name, fallback) if processing is not None else fallback


def _parallel():
    return _processing_attr("Parallel", Parallel)


def _delayed():
    return _processing_attr("delayed", delayed)


def _regrid_worker_budget(
    *,
    requested: int,
    year_count: int,
    available_memory_gb: float,
    source_shape: tuple[int, int],
    target_shape: tuple[int, int],
    time_length: int,
    data_bytes: int,
    backend: str,
) -> tuple[int, str]:
    """Return a conservative, explainable process budget for yearly regridding."""
    requested = max(1, int(requested))
    year_count = max(1, int(year_count))
    source_cells = max(1, int(source_shape[0]) * int(source_shape[1]))
    target_cells = max(1, int(target_shape[0]) * int(target_shape[1]))
    data_bytes = max(int(data_bytes), source_cells * max(1, int(time_length)) * 4)
    target_bytes = int(data_bytes * target_cells / source_cells)

    # The dense fallback needs both source/target work arrays plus the two
    # separable weight matrices. Budget for it even when sparse contraction is
    # available so a runtime fallback cannot overcommit the host.
    dense_weight_bytes = (source_shape[0] * target_shape[0] + source_shape[1] * target_shape[1]) * 8
    estimated_peak = data_bytes * 3 + target_bytes * 4 + dense_weight_bytes * 2
    usable_memory = max(1, int(float(available_memory_gb) * (1024**3) * 0.5))
    memory_cap = max(1, usable_memory // max(1, estimated_peak))

    backend_cap = 4 if backend == "openbench_conservative" else 8
    if source_cells >= 10_000_000 or estimated_peak >= 4 * 1024**3:
        size_cap = 1
    elif source_cells >= 1_000_000 or estimated_peak >= 1024**3:
        size_cap = 2
    else:
        size_cap = 8

    workers = max(1, min(requested, year_count, memory_cap, backend_cap, size_cap))
    reason = (
        f"requested={requested} years={year_count} backend_cap={backend_cap} "
        f"memory_cap={memory_cap} size_cap={size_cap} "
        f"estimated_peak={estimated_peak / 1024**2:.1f}MiB"
    )
    return workers, reason


class GridProcessingCoreMixin:
    """Split grid processing helpers."""

    # The runner can keep shared flat outputs in place while process_grid_data
    # extracts stations from this pair's yearly files.
    station_extraction_uses_yearly_files = True

    # Additional fields and operations provided by the assembled processor.
    casedir: str
    create_target_grid: Callable[[], xr.Dataset]
    _grids_match: Callable[[xr.Dataset, xr.Dataset], bool]
    preprocess_yearly_files: Callable[..., int | None]
    station_list: pd.DataFrame
    ref_data_type: str
    sim_data_type: str
    num_cores: int

    def process_grid_data(self, data_params: Dict[str, Any]) -> None:
        # A compute replaces ``{source}_varname`` with the item name in whichever
        # process evaluates it (this one for Single files or a single core), so
        # scratch files are named from the configured varname captured here.
        scratch_name = f"_{data_params['datasource']}_scratch_varname"
        setattr(self, scratch_name, data_params["varname"][0])
        try:
            finished = self.prepare_grid_data(data_params)
            if finished:
                data_params = dict(data_params, finished_years=finished)
            yearly_files = self.remap_and_combine_data(data_params)
            self.extract_station_data_if_needed(data_params, yearly_files)
        finally:
            self.__dict__.pop(scratch_name, None)
            # Nothing reads the yearly preprocessing files after this source is
            # done; uncompressed they are several times the source size.
            self._remove_scratch_files(self._preprocess_scratch_files(data_params))
            gc.collect()

    def _preprocess_scratch_files(self, data_params: Dict[str, Any]) -> List[str]:
        """Yearly preprocessing scratch files of one source (both prefix spellings in use)."""
        datasource, prefix, suffix = data_params["datasource"], data_params["prefix"], data_params["suffix"]
        names = {
            f"{datasource}_{pre}{year}{suf}.nc"
            for year in range(self.minyear, self.maxyear + 1)
            for pre, suf in ((prefix, suffix), (prefix or "", suffix or ""))
        }
        return [os.path.join(self.casedir, "scratch", name) for name in sorted(names)]

    @staticmethod
    def _remove_scratch_files(paths: List[str]) -> None:
        """Remove scratch files, silently skipping missing ones."""
        failed_removals = []
        for path in paths:
            if os.path.exists(path):
                try:
                    os.remove(path)
                    logging.debug(f"Removed temporary file: {path}")
                except OSError as e:
                    failed_removals.append((path, str(e)))

        # Only warn if we actually failed to remove existing files
        if failed_removals:
            logging.warning(f"Failed to remove {len(failed_removals)} temporary file(s)")
            for file_path, error in failed_removals:
                logging.debug(f"  Failed to remove {file_path}: {error}")

    def _remap_scratch_file(self, data_source: str, year: int, varname: str | None = None) -> str:
        """Yearly regridded scratch file; writing, reading and cleanup use this one name."""
        if varname is None:
            varname = getattr(self, f"_{data_source}_scratch_varname", None) or (
                self.ref_varname[0] if data_source == "ref" else self.sim_varname[0]
            )
        return os.path.join(self.casedir, "scratch", f"{data_source}_{varname}_remap_{year}.nc")

    def prepare_grid_data(self, data_params: Dict[str, Any]) -> set[int] | None:
        if data_params["data_groupby"] == "single":
            self.process_single_file(data_params)
        elif data_params["data_groupby"] != "year":
            self.process_non_yearly_files(data_params)
        else:
            return self.process_yearly_files(data_params)
        return None

    def process_single_file(self, data_params: Dict[str, Any]) -> None:
        self.check_all(
            data_params["data_dir"],
            data_params["syear"],
            data_params["eyear"],
            data_params["tim_res"],
            data_params["varunit"],
            data_params["varname"],
            "single",
            self.casedir,
            data_params["suffix"],
            data_params["prefix"],
            data_params["datasource"],
        )
        setattr(self, f"{data_params['datasource']}_data_groupby", "year")

    def process_non_yearly_files(self, data_params: Dict[str, Any]) -> None:
        logging.debug("Combining data to yearly files...")
        years = range(self.minyear, self.maxyear + 1)
        workers = min(self.num_cores, max(1, len(years)))
        preprocessing_parallel(_parallel(), workers)(
            _delayed()(self.check_all)(
                data_params["data_dir"],
                year,
                year,
                data_params["tim_res"],
                data_params["varunit"],
                data_params["varname"],
                data_params["data_groupby"],
                self.casedir,
                data_params["suffix"],
                data_params["prefix"],
                data_params["datasource"],
            )
            for year in years
        )

    def _prepare_matching_year(self, data, source, year, workers):
        """Avoid a NetCDF round trip for small annual fields on the target grid."""
        if data.nbytes > 16 * 1024**2 or set(data.coords) != {"time", "lat", "lon"}:
            return None
        if isinstance(data, xr.DataArray):
            if not data.name or data.name in data.coords:
                return None
            data = data.to_dataset()
        if len(data.data_vars) != 1 or data.time.dtype.kind != "M" or set(data.dims) != set(data.coords):
            return None
        if data.time.encoding.get("units") or "units" in data.time.attrs:
            return None
        target = self.create_target_grid()
        # Match the coordinate precision used by _make_grid_parallel without
        # converting or reading the field. A match avoids remapping entirely.
        grid = Convert_Type.convert_nc(data[["lat", "lon"]])
        if not self._grids_match(grid, target):
            # A reversed latitude axis still needs the conservative remapper.
            # Only skip the intermediate file, never reorder the source here.
            if (
                data.lat.dims != ("lat",)
                or data.lon.dims != ("lon",)
                or not self._grids_match(data, target.isel(lat=slice(None, None, -1)))
            ):
                return None
            shape = (data.sizes["lat"], data.sizes["lon"])
            budget, _ = _regrid_worker_budget(
                requested=workers,
                year_count=workers,
                available_memory_gb=float(getattr(self, "system_resources", {}).get("available_memory_gb", 4.0)),
                source_shape=shape,
                target_shape=shape,
                time_length=data.sizes["time"],
                data_bytes=data.nbytes,
                backend="openbench_conservative",
            )
            if budget < workers:
                return None
        # A scratch round trip can change packed data or turn a converted
        # value into a missing one. Fall back if that could affect the result.
        fills = {}
        for name, var in data.variables.items():
            if name == "time":
                continue
            enc = var.encoding
            if var.dtype.kind != "f" or enc.get("dtype", var.dtype) != var.dtype:
                return None
            if any(k in enc or k in var.attrs for k in ("scale_factor", "add_offset", "least_significant_digit")):
                return None
            fill = enc.get("_FillValue")
            if "_FillValue" in var.attrs or "missing_value" in var.attrs:
                return None
            if fill is not None and not isinstance(fill, (int, float, np.number)):
                return None
            if "missing_value" in enc:
                missing = enc["missing_value"]
                if not isinstance(missing, (int, float, np.number)) or missing != fill:
                    return None
            if fill is not None and not np.isnan(fill):
                fills[name] = fill
        prepared = data.compute(scheduler="synchronous")
        if any((prepared[name].values == missing).any() for name, missing in fills.items()):
            return None
        return partial(self._make_grid_parallel, source, "", "", self.casedir, year, workers, prepared=prepared)

    def process_yearly_files(self, data_params: Dict[str, Any]) -> set[int]:
        years = range(self.minyear, self.maxyear + 1)
        workers = min(self.num_cores, max(1, len(years)))
        pure_grid = self.ref_data_type == self.sim_data_type == "grid"
        backend = getattr(self, "regrid_backend", "openbench_conservative") or "openbench_conservative"
        prepare_remap = None
        if pure_grid and backend == "openbench_conservative" and workers > 0:
            # Preprocessing can use the full pool. Years needing more expensive
            # remapping defer to the separately budgeted second pass.
            prepare_remap = self._prepare_matching_year
        finished = preprocessing_parallel(_parallel(), workers)(
            _delayed()(self.preprocess_yearly_files)(
                data_params["data_dir"],
                year,
                year,
                data_params["tim_res"],
                data_params["varunit"],
                data_params["varname"],
                self.casedir,
                data_params["suffix"],
                data_params["prefix"],
                data_params["datasource"],
                prepare_remap=prepare_remap,
                regrid_workers=workers,
            )
            for year in years
        )
        return {year for year in finished if year is not None}

    def remap_and_combine_data(self, data_params: Dict[str, Any]) -> List[str]:
        data_dir = os.path.join(self.casedir, "scratch")
        years = list(range(self.minyear, self.maxyear + 1))

        data_source = data_params["datasource"]
        if data_source not in ["ref", "sim"]:
            logging.error(f"Invalid data_source: {data_source}. Expected 'ref' or 'sim'.")
            raise ValueError(f"Invalid data_source: {data_source}. Expected 'ref' or 'sim'.")

        if self.ref_data_type != "stn" and self.sim_data_type != "stn":
            # Use this run's worker results, never the presence of old scratch files.
            finished = data_params.get("finished_years", ())
            pending = [year for year in years if year not in finished]
            if pending:
                regrid_workers, worker_reason = self._get_regrid_worker_count(
                    pending,
                    data_source=data_source,
                    prefix=data_params["prefix"],
                    suffix=data_params["suffix"],
                    data_dir=data_dir,
                )
                logging.info(
                    "[REGRID_PERF] yearly workers=%d requested=%d reason=%s",
                    regrid_workers,
                    self.num_cores,
                    worker_reason,
                )
                _parallel()(n_jobs=regrid_workers)(
                    _delayed()(self._make_grid_parallel)(
                        data_source,
                        data_params["suffix"],
                        data_params["prefix"],
                        data_dir,
                        year,
                        regrid_workers,
                    )
                    for year in pending
                )
            var_files = [self._remap_scratch_file(data_source, year, data_params["varname"][0]) for year in years]
        else:
            prefix = data_params.get("prefix") or ""
            suffix = data_params.get("suffix") or ""
            var_files = [os.path.join(data_dir, f"{data_source}_{prefix}{year}{suffix}.nc") for year in years]

        missing_files = [path for path in var_files if not os.path.isfile(path)]
        if missing_files:
            examples = ", ".join(missing_files[:3])
            raise FileNotFoundError(
                f"Missing {len(missing_files)} configured-year scratch file(s) for {data_source}: {examples}"
            )

        if self.ref_data_type == "stn" or self.sim_data_type == "stn":
            logging.info(
                "Station-involved workflow: extracting directly from %d configured-year file(s); "
                "skipping flat NetCDF combine",
                len(var_files),
            )
            return var_files

        self.combine_and_save_data(var_files, data_params)
        return var_files

    def _get_regrid_worker_count(
        self,
        years: List[int],
        *,
        data_source: str,
        prefix: str,
        suffix: str,
        data_dir: str,
    ) -> tuple[int, str]:
        requested = max(1, int(getattr(self, "num_cores", 1) or 1))
        backend = str(getattr(self, "regrid_backend", "openbench_conservative") or "openbench_conservative").lower()
        available_memory_gb = float(getattr(self, "system_resources", {}).get("available_memory_gb", 4.0))
        source_shape = (1, 1)
        time_length = 1
        data_bytes = 4

        if years:
            sample_file = os.path.join(data_dir, f"{data_source}_{prefix or ''}{years[0]}{suffix or ''}.nc")
            try:
                from openbench.data.coordinates import find_lat_name, find_lon_name

                with open_nc_dataset(xr.open_dataset, sample_file, decode_times=False) as sample:
                    lat_name = find_lat_name(sample.dims) or find_lat_name(sample.coords) or "lat"
                    lon_name = find_lon_name(sample.dims) or find_lon_name(sample.coords) or "lon"
                    source_shape = (int(sample.sizes.get(lat_name, 1)), int(sample.sizes.get(lon_name, 1)))
                    time_length = int(sample.sizes.get("time", 1))
                    data_bytes = int(sample.nbytes)
            except (OSError, ValueError, KeyError) as exc:
                logging.debug("Could not inspect yearly regrid workload %s: %s", sample_file, exc)

        target = self.create_target_grid()
        target_shape = (int(target.sizes.get("lat", 1)), int(target.sizes.get("lon", 1)))
        return _regrid_worker_budget(
            requested=requested,
            year_count=len(years),
            available_memory_gb=available_memory_gb,
            source_shape=source_shape,
            target_shape=target_shape,
            time_length=time_length,
            data_bytes=data_bytes,
            backend=backend,
        )

    def combine_and_save_data(self, var_files: List[str], data_params: Dict[str, Any]) -> None:
        output_file = self.get_output_filename(data_params)
        batch_dir = os.path.join(self.casedir, "scratch", "mfdataset_batches")
        # Avoid progress polling for redirected output. A failed file write
        # must propagate, including on a full disk.
        interactive = getattr(sys.stdout, "isatty", lambda: False)()
        with ProgressBar() if interactive else nullcontext():
            write_mfdataset_chunked_atomic(
                var_files,
                output_file,
                combine="by_coords",
                sortby="time",
                decode_timedelta=False,
                batch_dir=batch_dir,
                compression=None,
            )

        # Only cleanup temp files if we created them (i.e., when processing grid data)
        if self.ref_data_type != "stn" and self.sim_data_type != "stn":
            self.cleanup_temp_files(data_params)

    def get_output_filename(self, data_params: Dict[str, Any]) -> str:
        if data_params["datasource"] == "ref":
            return os.path.join(
                self.casedir,
                "data",
                f"{self.item}_{data_params['datasource']}_{self.ref_source}_{data_params['varname'][0]}.nc",
            )
        else:
            return os.path.join(
                self.casedir,
                "data",
                f"{self.item}_{data_params['datasource']}_{self.sim_source}_{data_params['varname'][0]}.nc",
            )

    def cleanup_temp_files(self, data_params: Dict[str, Any]) -> None:
        """Clean up temporary files, silently skipping non-existent files."""
        self._remove_scratch_files(
            [
                self._remap_scratch_file(data_params["datasource"], year, data_params["varname"][0])
                for year in range(self.minyear, self.maxyear + 1)
            ]
        )

    def extract_station_data_if_needed(
        self,
        data_params: Dict[str, Any],
        yearly_files: List[str] | None = None,
    ) -> None:
        if self.ref_data_type == "stn" or self.sim_data_type == "stn":
            logging.debug(f"Extracting station data for {data_params['datasource']} data")
            self.extract_station_data(data_params, source_files=yearly_files)

    def extract_station_data(
        self,
        data_params: Dict[str, Any],
        source_files: List[str] | None = None,
    ) -> None:
        from dask import config
        from dask.utils import parse_bytes

        from openbench.util.dataset_loader import _merged_native_time_chunks

        output_file = self.get_output_filename(data_params)
        limit = parse_bytes(config.get("array.chunk-size"))
        try:
            if source_files:
                # Apply the same limit to yearly scratch files as to flat grids.
                # Select chunks when opening, before Dask creates source tasks.
                with open_nc_dataset(
                    xr.open_dataset, source_files[0], decode_times=False, decode_timedelta=False
                ) as first:
                    chunks = _merged_native_time_chunks(first, max_bytes=limit) or "auto"
                dataset_context = open_nc_mfdataset(
                    xr.open_mfdataset,
                    source_files,
                    chunks=chunks,
                    combine="by_coords",
                    join="outer",
                    decode_timedelta=False,
                )
            else:
                dataset_context = open_nc_dataset(xr.open_dataset, output_file, cache=False, decode_timedelta=False)

            with dataset_context as ds:
                if not source_files:
                    ds = ds.chunk(_merged_native_time_chunks(ds, max_bytes=limit) or "auto")
                datasource = data_params["datasource"]
                ds = Convert_Type.convert_nc(ds)
                for batch in self._station_grid_batches(ds, datasource):
                    points, axes = batch._subset_grid_for_station_extraction(ds, datasource)
                    if source_files and "time" in points.coords:
                        points = points.sortby("time")
                    # Only one source block should be decoded at a time. Release
                    # each detached point batch before selecting the next one.
                    points.load(scheduler="synchronous")
                    preprocessing_parallel(_parallel(), self.num_cores)(
                        batch._station_extraction_jobs(datasource, points, axes)
                    )
                    del points
        finally:
            if not source_files:
                # Remove the consumed flat NC even if station extraction raised mid-loop.
                # Direct-from-year extraction never creates this large intermediate.
                try:
                    if os.path.exists(output_file):
                        os.remove(output_file)
                except OSError as e:
                    logging.debug("Could not remove flat NC %s: %s", output_file, e)

    def _station_grid_batches(self, ds: xr.Dataset, datasource: str):
        """Keep the usual one-pass selection, splitting only large point series."""
        from openbench.data.coordinates import find_lat_name, find_lon_name

        lat, lon = find_lat_name(ds.coords), find_lon_name(ds.coords)
        if not lat or not lon or ds[lat].dims != (lat,) or ds[lon].dims != (lon,):
            yield self
            return

        # Reserve space for source chunks, Dask intermediates and the worker
        # copies. Non-spatial coordinates such as time are shared by all rows.
        available = float(getattr(self, "system_resources", {}).get("available_memory_gb", 4.0))
        budget = min(128 * 1024**2, int(available * 1024**3 / 16))
        per_point = sum(
            var.nbytes // max(1, var.sizes.get(lat, 1) * var.sizes.get(lon, 1))
            for var in ds.variables.values()
            if lat in var.dims or lon in var.dims
        )
        size = max(1, budget // max(1, per_point))
        if len(self.station_list) <= size or ds.sizes[lat] * ds.sizes[lon] == 1:
            yield self
            return
        # Interleaved stations can otherwise reread every source tile in
        # every batch. Use the largest spatial field's actual chunk edges.
        field = max(
            (v for v in ds.data_vars.values() if v.chunks and lat in v.dims and lon in v.dims),
            key=lambda v: v.nbytes,
            default=None,
        )
        stations = self.station_list
        if field is not None and (len(field.chunksizes[lat]) > 1 or len(field.chunksizes[lon]) > 1):
            valid, rows, cols = self._station_grid_indices(ds, datasource, lat, lon)
            if valid:
                y = np.searchsorted(np.cumsum(field.chunksizes[lat]), rows, side="right")
                x = np.searchsorted(np.cumsum(field.chunksizes[lon]), cols, side="right")
                # Keep gaps in place. Only reorder the temporary view, never
                # the input table or the row identities used for output.
                order = np.arange(len(stations))
                order[valid] = np.asarray(valid)[np.lexsort((x, y))]
                stations = stations.iloc[order]
        for start in range(0, len(stations), size):
            batch = copy(self)
            batch.station_list = stations.iloc[start : start + size]
            yield batch

    def _station_extraction_jobs(self, datasource, ds, axes):
        from math import ceil

        from joblib import effective_n_jobs

        count = len(self.station_list)
        size = max(1, min(64, ceil(count / effective_n_jobs(self.num_cores))))
        positions = ds.indexes.get("_station_point")
        for start in range(0, count, size):
            stop = min(start + size, count)
            # The bound method should only carry its own rows and grid cells.
            worker = copy(self)
            worker.station_list = self.station_list.iloc[start:stop].copy()
            grid = ds
            if axes is not None and size < count:
                # Missing locations were omitted from the paired grid. Its
                # explicit index, when present, holds sorted source positions.
                lo, hi = (start, stop) if positions is None else positions.searchsorted([start, stop])
                grid = ds.isel(_station_point=slice(lo, hi))
            yield _delayed()(worker._extract_station_batch)(datasource, grid, axes, start)

    def _extract_station_batch(self, datasource, grid, axes, start):
        from openbench.util.netcdf import batch_directory_sync

        positions = grid.indexes.get("_station_point")
        with batch_directory_sync():
            for i in range(len(self.station_list)):
                point = grid
                if axes is not None:
                    if positions is not None and start + i not in positions:
                        point = xr.Dataset()
                    else:
                        j = i if positions is None else positions.get_loc(start + i)
                        point = grid.isel(_station_point=j).expand_dims(list(axes), axis=[-2, -1])
                self._extract_stn_parallel(datasource, point, self.station_list.iloc[i : i + 1], 0)

    def _subset_grid_for_station_extraction(
        self, dataset: xr.Dataset, datasource: str
    ) -> tuple[xr.Dataset, tuple[str, str] | None]:
        """Pair row and column indices so only the requested points are loaded."""
        from openbench.data.coordinates import find_lat_name, find_lon_name

        lat = find_lat_name(dataset.coords)
        lon = find_lon_name(dataset.coords)
        if not lat or not lon or dataset[lat].dims != (lat,) or dataset[lon].dims != (lon,):
            return dataset, None
        stations = self.station_list
        if stations.empty or (dataset.sizes[lat] == 1 and dataset.sizes[lon] == 1):
            return dataset, None

        valid_rows, rows, cols = self._station_grid_indices(dataset, datasource, lat, lon)
        if not valid_rows:
            return xr.Dataset(), None
        points = dataset.isel(
            {
                lat: xr.DataArray(rows, dims="_station_point"),
                lon: xr.DataArray(cols, dims="_station_point"),
            }
        )
        if len(valid_rows) != len(stations):
            # Keep original row positions without expanding missing stations
            # into time series or shifting valid neighbors.
            points = points.assign_coords(_station_point=valid_rows)
        return points, (lat, lon)

    def _station_grid_indices(self, dataset, datasource, lat, lon):
        from openbench.data._processing_station_extract import _cyclic_lon_delta, _nearest_longitudes, _station_target

        stations = self.station_list
        lat_values, lon_values = dataset[lat].values, dataset[lon].values
        valid_rows, locations = [], []
        for i, (_, row) in enumerate(stations.iterrows()):
            try:
                location = _station_target(row, datasource)
            except StationDataUnavailable:
                # The per-station worker records a skip for this row. Keep
                # it out of nearest-neighbor lookup and out of the grid read.
                continue
            valid_rows.append(i)
            locations.append(location)
        if not locations:
            return [], [], []
        targets = np.asarray(locations)
        try:
            # Match xarray.sel(method="nearest"), including ties at cell edges.
            rows = dataset.indexes[lat].get_indexer(targets[:, 0], method="nearest")
            cols = _nearest_longitudes(dataset.indexes[lon], targets[:, 1])
            if (rows < 0).any():
                raise ValueError("Grid index has unmatched coordinates")
        except (KeyError, ValueError, pd.errors.InvalidIndexError):
            rows = [int(np.argmin(np.abs(lat_values - y))) for y in targets[:, 0]]
            cols = [int(np.argmin(_cyclic_lon_delta(lon_values, x))) for x in targets[:, 1]]
        return valid_rows, rows, cols

    def _apply_configured_grid_basin_mask(self, data: xr.Dataset) -> xr.Dataset:
        """Mask pure grid-grid output while leaving station-involved paths unchanged."""
        mask_path = getattr(self, "basin_mask", None)
        ref_type = str(getattr(self, "ref_data_type", "grid")).lower()
        sim_type = str(getattr(self, "sim_data_type", "grid")).lower()
        if not mask_path or ref_type != "grid" or sim_type != "grid":
            return data

        from openbench.data.basin_mask import apply_basin_mask_to_grid

        masked = apply_basin_mask_to_grid(data, mask_path)
        logging.debug("Applied grid basin mask to %s output: %s", getattr(self, "item", "grid"), mask_path)
        return masked

    def _make_grid_parallel(
        self,
        data_source: str,
        suffix: str,
        prefix: str,
        dirx: str,
        year: int,
        regrid_workers: int | None = None,
        *,
        prepared: xr.Dataset | None = None,
    ) -> None:
        total_start = time.perf_counter()
        if data_source not in ["ref", "sim"]:
            logging.error(f"Invalid data_source: {data_source}. Expected 'ref' or 'sim'.")
            raise ValueError(f"Invalid data_source: {data_source}. Expected 'ref' or 'sim'.")

        var_file = os.path.join(dirx, f"{data_source}_{prefix or ''}{year}{suffix or ''}.nc")
        if self.debug_mode:
            logging.debug("Processing %s for year %s", var_file if prepared is None else "in-memory grid", year)
            logging.debug(f"Processing {data_source} data for year {year}")

        # Match select_var: days/hours can be numeric quantities, while the
        # time coordinate still needs CF timestamp decoding.
        source = (
            open_nc_dataset(xr.open_dataset, var_file, decode_timedelta=False)
            if prepared is None
            else nullcontext(prepared)
        )
        with source as data:
            data = Convert_Type.convert_nc(data)
            data = self.preprocess_grid_data(data)
            read_seconds = time.perf_counter() - total_start
            source_shape = (int(data.sizes.get("lat", 0)), int(data.sizes.get("lon", 0)))
            # 1. Clip to evaluation region to reduce memory
            crop_start = time.perf_counter()
            from openbench.data.coordinates import find_lat_name, find_lon_name

            lat_name = find_lat_name(data.dims) or find_lat_name(data.coords) or "lat"
            lon_name = find_lon_name(data.dims) or find_lon_name(data.coords) or "lon"
            if lat_name in data and len(data[lat_name]) > 1:
                lat_vals = data[lat_name].values
                if lat_vals[0] > lat_vals[-1]:
                    data = data.sel({lat_name: slice(self.max_lat + 1, self.min_lat - 1)})
                else:
                    data = data.sel({lat_name: slice(self.min_lat - 1, self.max_lat + 1)})
            if lon_name in data:
                data = data.sel({lon_name: slice(self.min_lon - 1, self.max_lon + 1)})
            crop_seconds = time.perf_counter() - crop_start
            # 2. Resample BEFORE remap: e.g. daily→monthly first, then remap
            #    much cheaper than remap daily then resample
            resample_start = time.perf_counter()
            if not self._is_climatology_mode():
                data = self._resample_to_compare_resolution(data, f"{data_source} grid data")
            resample_seconds = time.perf_counter() - resample_start

            target_grid = self.create_target_grid()
            target_shape = (int(target_grid.sizes.get("lat", 0)), int(target_grid.sizes.get("lon", 0)))
            backend = str(getattr(self, "regrid_backend", "openbench_conservative") or "openbench_conservative").lower()
            same_grid = backend == "openbench_conservative" and self._grids_match(data, target_grid)
            conservative = None
            if not same_grid and backend == "openbench_conservative":
                from openbench.data.regrid.methods import conservative

                conservative.reset_weight_cache_activity()
            regrid_start = time.perf_counter()
            remapped_data = self.remap_data(data)
            remapped_data = self._apply_configured_grid_basin_mask(remapped_data)
            regrid_seconds = time.perf_counter() - regrid_start
            weight_cache = conservative.consume_weight_cache_activity() if conservative is not None else "n/a"
            write_start = time.perf_counter()
            self.save_remapped_data(remapped_data, data_source, year)
            write_seconds = time.perf_counter() - write_start
            logging.info(
                "[REGRID_PERF] source=%s year=%d backend=%s read=%.3fs crop=%.3fs "
                "resample=%.3fs regrid=%.3fs write=%.3fs total=%.3fs "
                "source_grid=%dx%d target_grid=%dx%d time=%d num_cores=%d "
                "regrid_workers=%d same_grid_bypass=%s weight_cache=%s",
                data_source,
                year,
                backend,
                read_seconds,
                crop_seconds,
                resample_seconds,
                regrid_seconds,
                write_seconds,
                time.perf_counter() - total_start,
                source_shape[0],
                source_shape[1],
                target_shape[0],
                target_shape[1],
                int(data.sizes.get("time", 0)),
                int(getattr(self, "num_cores", 1)),
                int(regrid_workers or 1),
                str(same_grid).lower(),
                weight_cache,
            )

    def preprocess_grid_data(self, data: xr.Dataset) -> xr.Dataset:
        data = self.check_coordinate(data)
        if data["lon"].ndim == 2 and data["lat"].ndim == 2:
            # This first pass regularizes a curvilinear grid over its own
            # extent. Its cell centres generally differ from create_target_grid;
            # remap_data therefore still performs the evaluation-grid remap.
            # If they happen to match exactly, the shared same-grid check skips it.
            try:
                from openbench.data.regrid.regrid_wgs84 import convert_to_wgs84_xesmf
                from openbench.data.regrid.xesmf_cache import default_weight_cache_dir

                data = convert_to_wgs84_xesmf(data, self.compare_grid_res, cache_dir=default_weight_cache_dir(self))
            except (ImportError, ValueError, RuntimeError) as e:
                logging.debug(f"xesmf regridding failed, falling back to scipy: {e}")
                from openbench.data.regrid.regrid_wgs84 import convert_to_wgs84_scipy

                data = convert_to_wgs84_scipy(data, self.compare_grid_res)

        return self._normalize_longitude_axis(data)
