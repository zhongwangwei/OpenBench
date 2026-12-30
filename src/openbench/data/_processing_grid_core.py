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

from openbench.data._processing_yearly import YearResult, _cross_year_bins
from openbench.data._station_pool import preprocessing_parallel

from openbench.data.field_metadata import FieldMetadata
from openbench.data.simulation_inputs import source_plan
from openbench.data.routing import validate_station_geometry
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
    allow_disk_fallback: bool = False,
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
    if allow_disk_fallback and estimated_peak > usable_memory:
        return 0, "insufficient memory for in-memory remapping"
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
    compare_tim_res: str
    _year_lookup: dict[int, dict]
    create_target_grid: Callable[[], xr.Dataset]
    _grids_match: Callable[[xr.Dataset, xr.Dataset], bool]
    preprocess_yearly_files: Callable[..., YearResult]
    preprocess_non_yearly_files: Callable[..., YearResult]
    station_list: pd.DataFrame
    ref_data_type: str
    sim_data_type: str
    num_cores: int
    item: str
    debug_mode: bool
    ref_source: str
    sim_source: str
    ref_varname: list[str]
    sim_varname: list[str]
    minyear: int
    maxyear: int
    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float
    check_all: Callable
    check_coordinate: Callable
    remap_data: Callable
    save_remapped_data: Callable
    _is_climatology_mode: Callable[[], bool]
    _resample_to_compare_resolution: Callable
    _extract_stn_parallel: Callable
    process_extracted_data: Callable

    def process_grid_data(self, data_params: Dict[str, Any]) -> None:
        data_params = data_params.copy()
        plan = source_plan(self, data_params)
        if plan.action == "sample_indexed_grid":
            from openbench.data.cama import extract_stations

            extract_stations(self, data_params, plan.cama_format)
            return
        if plan.action == "sample_cells":
            from openbench.data.mpas_stations import extract_native_stations

            if extract_native_stations(self, data_params, plan.native_cells):
                return
            if plan.native_cells:
                raise ValueError(f"Missing or invalid native cell data for {self.sim_source}")
        # A compute replaces ``{source}_varname`` with the item name in whichever
        # process evaluates it (this one for Single files or a single core), so
        # scratch files are named from the configured varname captured here.
        scratch_name = f"_{data_params['datasource']}_scratch_varname"
        setattr(self, scratch_name, data_params["varname"][0])
        try:
            finished = self.prepare_grid_data(data_params)
            if finished:
                data_params["finished_years"] = finished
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
        elif data_params["data_groupby"] == "month" and source_plan(self, data_params).action == "remap":
            return self.process_yearly_files(data_params, monthly=True)
        elif data_params["data_groupby"] != "year":
            self.process_non_yearly_files(data_params)
        else:
            return self.process_yearly_files(data_params)
        return None

    def process_single_file(self, data_params: Dict[str, Any]) -> None:
        data_params["skipped_years"] = self.check_all(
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

    def _year_processors(self, params, years):
        """Share one nested directory walk, shipping only a year's candidates and its two boundaries."""
        from openbench.data.file_lookup import netcdf_inventory, year_file_paths

        root = params["data_dir"]
        source = getattr(self, f"{params['datasource']}_source", "")
        if len(years) < 2 or getattr(self, f"{source}_cama_format", None):
            for year in years:
                yield year, self
            return

        prefix = params["prefix"]
        direct = year_file_paths(root, prefix, years[0], params["suffix"], direct_only=True)
        if direct:
            worker = copy(self)
            worker._year_lookup = {years[0]: {"named_matches": {prefix: direct}}}
            yield years[0], worker
            for year in years[1:]:
                yield year, self
            return

        # Use a broad filename/path prefilter. The normal selector still enforces
        # ordering, dated folders, stream restrictions and compute dependencies.
        inventory = netcdf_inventory(root)
        first = len(os.path.join(root, ""))
        by_year = {}
        for year in years:
            for y in (year - 1, year, year + 1):
                if y not in by_year:
                    token = str(y)
                    by_year[y] = {"inventory": [path for path in inventory if path.find(token, first) >= 0]}
            worker = copy(self)
            worker._year_lookup = by_year.copy()
            yield year, worker
            del by_year[year - 1]

    def process_non_yearly_files(self, data_params: Dict[str, Any]) -> None:
        logging.debug("Combining data to yearly files...")
        years = range(self.minyear, self.maxyear + 1)
        workers = min(self.num_cores, max(1, len(years)))
        results = preprocessing_parallel(_parallel(), workers)(
            _delayed()(processor.check_all)(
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
            for year, processor in self._year_processors(data_params, years)
        )
        data_params["skipped_years"] = {y for y, result in zip(years, results, strict=True) if result == "empty"}

    def _prepare_matching_year(self, data, source, year, workers, *, monthly=False):
        """Avoid a NetCDF round trip for small annual fields within the remap budget."""
        from openbench.data._processing_time_core import _TEMPORAL_RESOLUTION_ATTR
        from openbench.data._processing_yearly import _REDUCED_YEAR_MEMORY
        from openbench.data._system_resources import _cgroup_available_memory

        if set(data.coords) != {"time", "lat", "lon"}:
            return None
        reduced = data.time.attrs.get(_TEMPORAL_RESOLUTION_ATTR) == self.compare_tim_res
        if data.nbytes > (_REDUCED_YEAR_MEMORY if reduced else 16 * 1024**2):
            return None
        if isinstance(data, xr.DataArray):
            if not data.name or data.name in data.coords:
                return None
            data = data.to_dataset()
        if len(data.data_vars) != 1 or data.time.dtype.kind != "M" or set(data.dims) != set(data.coords):
            return None
        if data.time.encoding.get("units") or "units" in data.time.attrs:
            return None
        available = float(getattr(self, "system_resources", {}).get("available_memory_gb", 4.0)) * 1024**3
        quota = _cgroup_available_memory()
        if quota is not None:
            available = min(available, quota)
        # Even matching grids need room for the input and conversion in each worker.
        if 2 * data.nbytes * workers > available * 0.5:
            return None
        target = self.create_target_grid()
        # Match the coordinate precision used by _make_grid_parallel without
        # converting or reading the field. A match avoids remapping entirely.
        grid = Convert_Type.convert_nc(data[["lat", "lon"]])
        if not self._grids_match(grid, target) or data.nbytes > 16 * 1024**2:
            # Reuse the reduced field only if the full preprocessing pool fits.
            if (
                data.lat.dims != ("lat",)
                or data.lon.dims != ("lon",)
                or (not (monthly or reduced) and not self._grids_match(data, target.isel(lat=slice(None, None, -1))))
            ):
                return None
            shape = (data.sizes["lat"], data.sizes["lon"])
            budget, _ = _regrid_worker_budget(
                requested=workers,
                year_count=workers,
                available_memory_gb=available / 1024**3,
                source_shape=shape,
                target_shape=(target.sizes["lat"], target.sizes["lon"]),
                time_length=data.sizes["time"],
                data_bytes=data.nbytes,
                backend="openbench_conservative",
                allow_disk_fallback=True,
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

    def process_yearly_files(self, data_params: Dict[str, Any], *, monthly=False) -> set[int]:
        years = range(self.minyear, self.maxyear + 1)
        workers = min(self.num_cores, max(1, len(years)))
        pure_grid = source_plan(self, data_params).action == "remap"
        backend = getattr(self, "regrid_backend", "openbench_conservative") or "openbench_conservative"
        prepare_remap = None
        if pure_grid and backend == "openbench_conservative" and workers > 0 and not _cross_year_bins(self):
            # Preprocessing can use the full pool. Years needing more expensive
            # remapping defer to the separately budgeted second pass.
            prepare_remap = (
                partial(self._prepare_matching_year, monthly=True) if monthly else self._prepare_matching_year
            )
        finished = preprocessing_parallel(_parallel(), workers)(
            _delayed()(processor.preprocess_non_yearly_files if monthly else processor.preprocess_yearly_files)(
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
            for year, processor in self._year_processors(data_params, years)
        )
        data_params["skipped_years"] = {y for y, result in zip(years, finished, strict=True) if result == "empty"}
        return {year for year in finished if isinstance(year, int)}

    def remap_and_combine_data(self, data_params: Dict[str, Any]) -> List[str]:
        data_dir = os.path.join(self.casedir, "scratch")
        skipped = data_params.get("skipped_years") or ()
        years = [year for year in range(self.minyear, self.maxyear + 1) if year not in skipped]
        if skipped and not getattr(self, "date_range", None):
            raise ValueError(f"No grid samples for years {sorted(skipped)}")
        if not years:
            raise ValueError(f"No grid samples in requested date_range {getattr(self, 'date_range', None)}")

        data_source = data_params["datasource"]
        if data_source not in ["ref", "sim"]:
            logging.error(f"Invalid data_source: {data_source}. Expected 'ref' or 'sim'.")
            raise ValueError(f"Invalid data_source: {data_source}. Expected 'ref' or 'sim'.")

        remap = source_plan(self, data_params).action == "remap"
        if remap:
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
                if _cross_year_bins(self):
                    years = self._remap_continuous_bins(data_params, data_dir, pending, regrid_workers)
                    data_params["remap_years"] = years
                else:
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

        if not remap:
            logging.info(
                "Station-involved workflow: extracting directly from %d configured-year file(s); "
                "skipping flat NetCDF combine",
                len(var_files),
            )
            return var_files

        self.combine_and_save_data(var_files, data_params)
        return var_files

    def _remap_continuous_bins(self, params, data_dir, years, workers):
        from dask import optimize

        source = params["datasource"]
        prefix, suffix = params["prefix"] or "", params["suffix"] or ""
        paths = [os.path.join(data_dir, f"{source}_{prefix}{year}{suffix}.nc") for year in years]
        # Reduce lazily across file boundaries so partial bins retain the original
        # sample counts and masks. Only split the resulting labels between workers.
        with open_nc_mfdataset(
            xr.open_mfdataset,
            paths,
            combine="nested",
            concat_dim="time",
            join="exact",
            coords="minimal",
            compat="equals",
            chunks="auto",
            decode_timedelta=False,
        ) as data:
            reduced = self._resample_to_compare_resolution(data, f"{source} grid data", params.get("tim_res"))
            # Inputs are already clipped. A right label may land after the final input year.
            output_years = np.unique(reduced.indexes["time"].year).tolist()

            def year_data(year):
                block = reduced.sel(time=str(year))
                # Only ship the Dask tasks used by this year's bins to each process.
                return optimize(block)[0] if workers > 1 else block

            _parallel()(n_jobs=workers)(
                _delayed()(self._make_grid_parallel)(
                    source, suffix, prefix, data_dir, year, workers, prepared=year_data(year)
                )
                for year in output_years
            )
        return output_years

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
        if requested == 1 or len(years) == 1:
            return 1, f"requested={requested} years={len(years)}"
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
                    if "lat" in sample.coords and "lon" in sample.coords and sample.lat.dims == sample.lon.dims:
                        source_shape = sample.lat.shape if sample.lat.ndim == 2 else (sample.lat.size, 1)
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
        if source_plan(self, data_params).action == "remap":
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
                for year in data_params.get("remap_years", range(self.minyear, self.maxyear + 1))
            ]
        )

    def extract_station_data_if_needed(
        self,
        data_params: Dict[str, Any],
        yearly_files: List[str] | None = None,
    ) -> None:
        if source_plan(self, data_params).action != "remap":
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
                from openbench.data.coordinates import with_cell_coordinates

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
                    preprocess=partial(with_cell_coordinates, layouts=set()),
                    combine="by_coords",
                    join="outer",
                    coords="different",
                    compat="no_conflicts",
                    decode_timedelta=False,
                )
            else:
                dataset_context = open_nc_dataset(xr.open_dataset, output_file, cache=False, decode_timedelta=False)

            with dataset_context as ds:
                if not source_files:
                    ds = ds.chunk(_merged_native_time_chunks(ds, max_bytes=limit) or "auto")
                datasource = data_params["datasource"]
                if source_plan(self, data_params).action == "sample_ids":
                    from openbench.data.native_ids import save_targets

                    save_targets(self, ds.sortby("time"))
                    return
                ds = Convert_Type.convert_nc(ds)
                # Reuse fixed cell centres for normalization, lookup and every point batch.
                axes = FieldMetadata(ds).station_axes()
                if axes and ds[axes[0]].dims == ds[axes[1]].dims:
                    for coord in axes[:2]:
                        ds.variables[coord].load(scheduler="synchronous")
                if (
                    "lat" in ds.coords
                    and "lon" in ds.coords
                    and (ds.lat.ndim > 1 or ds.lon.ndim > 1 or ds.lat.dims == ds.lon.dims)
                ):
                    ds = self.check_coordinate(ds)
                # The paired points no longer carry the full grid spacing.
                tolerance = None
                if axes and getattr(self, "station_snap_tolerance", None) is None:
                    from openbench.data._processing_station_extract import _global_cell_tolerance

                    tolerance = _global_cell_tolerance(ds, *axes[:2])
                for batch, indexers in self._station_grid_batches(ds, datasource):
                    points, axes = batch._subset_grid_for_station_extraction(ds, datasource, indexers=indexers)
                    if source_files and "time" in points.coords:
                        points = points.sortby("time")
                    # Only one source block should be decoded at a time. Release
                    # each detached point batch before selecting the next one.
                    points.load(scheduler="synchronous")
                    located = axes is not None and ds[axes[0]].dims == ds[axes[1]].dims
                    preprocessing_parallel(_parallel(), self.num_cores)(
                        batch._station_extraction_jobs(datasource, points, axes, located, tolerance)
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
        metadata = FieldMetadata(ds)
        axes = metadata.station_axes()
        if axes is not None:
            validate_station_geometry(self, datasource, metadata.geometry)
        if len(self.station_list) == 0:
            return
        if axes is None:
            yield self, None
            return
        _, _, lat, lon = axes

        # Reserve space for source chunks, Dask intermediates and the worker
        # copies. Non-spatial coordinates such as time are shared by all rows.
        available = float(getattr(self, "system_resources", {}).get("available_memory_gb", 4.0))
        budget = min(128 * 1024**2, int(available * 1024**3 / 16))
        per_point = sum(
            var.nbytes // max(1, var.sizes.get(lat, 1) * (1 if lon == lat else var.sizes.get(lon, 1)))
            for var in ds.variables.values()
            if lat in var.dims or lon in var.dims
        )
        size = max(1, budget // max(1, per_point))
        if len(self.station_list) <= size or ds.sizes[lat] * ds.sizes[lon] == 1:
            yield self, None
            return
        # Interleaved stations can otherwise reread every source tile in
        # every batch. Use the largest spatial field's actual chunk edges.
        field = max(
            (v for v in ds.data_vars.values() if v.chunks and lat in v.dims and lon in v.dims),
            key=lambda v: v.nbytes,
            default=None,
        )
        yield from self._station_index_batches(ds, datasource, axes, size, field)

    def _station_index_batches(self, ds, datasource, axes, size, field=None):
        """Locate once on the fixed grid, then pass only local indices to each batch."""
        lat, lon, y, x = axes
        valid, rows, cols = self._station_grid_indices(ds, datasource, lat, lon)
        valid, rows = np.asarray(valid, dtype=np.intp), np.asarray(rows, dtype=np.intp)
        cols = None if cols is None else np.asarray(cols, dtype=np.intp)
        stations = self.station_list
        tiles = None
        if len(valid) and field is not None and (len(field.chunksizes[y]) > 1 or len(field.chunksizes[x]) > 1):
            tiles = np.searchsorted(np.cumsum(field.chunksizes[y]), rows, side="right")
            if cols is not None:
                tiles *= len(field.chunksizes[x])
                tiles += np.searchsorted(np.cumsum(field.chunksizes[x]), cols, side="right")
            order = np.argsort(tiles, kind="stable")
            tiles = tiles[order]
            if cols is not None:
                cols = cols[order]
            # Leave gaps in place and apply the same permutation to stations and cells.
            permutation = np.arange(len(stations))
            permutation[valid] = valid[order]
            stations = stations.iloc[permutation]
            rows = rows[order]
        start = lo = 0
        while start < len(stations):
            stop = min(start + size, len(stations))
            hi = valid.searchsorted(stop)
            # Keep a tile together unless it alone exceeds the point budget.
            if tiles is not None and lo < hi < len(valid) and tiles[hi - 1] == tiles[hi]:
                boundary = tiles.searchsorted(tiles[hi])
                if boundary > lo:
                    hi = boundary
                    stop = valid[hi]
            batch = copy(self)
            batch.station_list = stations.iloc[start:stop]
            yield (
                batch,
                batch._point_indexers(y, x, valid[lo:hi] - start, rows[lo:hi], None if cols is None else cols[lo:hi]),
            )
            start, lo = stop, hi

    def _station_extraction_jobs(self, datasource, ds, axes, located, tolerance):
        from math import ceil

        from joblib import effective_n_jobs

        count = len(self.station_list)
        size = max(1, min(64, ceil(count / effective_n_jobs(self.num_cores))))
        positions = ds.indexes.get("_station_point")
        for start in range(0, count, size):
            stop = min(start + size, count)
            # The bound method should only carry its own rows and grid cells.
            worker = copy(self)
            if tolerance is not None:
                worker.station_snap_tolerance = tolerance
            worker.station_list = self.station_list.iloc[start:stop].copy()
            grid = ds
            if axes is not None and size < count:
                # Missing locations were omitted from the paired grid. Its
                # explicit index, when present, holds sorted source positions.
                lo, hi = (start, stop) if positions is None else positions.searchsorted([start, stop])
                grid = ds.isel(_station_point=slice(lo, hi))
            yield _delayed()(worker._extract_station_batch)(datasource, grid, axes, start, located)

    def _prepare_station_points(self, grid, start):
        """Reduce small point batches once per shared station year range."""
        if (
            grid.sizes.get("_station_point", 0) < 2
            or set(grid.dims) != {"_station_point", "time"}
            or grid.nbytes > 8 * 1024**2
            or not {"use_syear", "use_eyear"}.issubset(self.station_list)
            or any(set(v.dims) != set(grid.dims) for v in grid.data_vars.values())
            or not hasattr(self, "process_extracted_data")
            or self._is_climatology_mode()
        ):
            return {}
        windows = self.station_list[["use_syear", "use_eyear"]]
        positions = grid.indexes.get("_station_point")
        if positions is not None:
            # The grid omits unlocated stations and retains their batch-relative row labels.
            windows = windows.iloc[positions.to_numpy() - start]
        prepared = {}
        for (first, last), rows in windows.groupby(["use_syear", "use_eyear"], sort=False).indices.items():
            if len(rows) < 2:
                continue
            points = grid if len(rows) == len(windows) else grid.isel(_station_point=rows)
            points = points.transpose("_station_point", "time")
            for field in points.data_vars.values():
                field.data = np.ascontiguousarray(field.data)
            result = self.process_extracted_data(points, int(first), int(last))
            if result is not None:
                for local, row in enumerate(rows):
                    prepared[row] = (result, local)
        return prepared

    def _extract_station_batch(self, datasource, grid, axes, start, located=False):
        from openbench.util.netcdf import batch_directory_sync

        prepared = self._prepare_station_points(grid, start) if axes is not None else {}
        positions = grid.indexes.get("_station_point")
        with batch_directory_sync():
            for i in range(len(self.station_list)):
                options = {}
                point = grid
                if axes is not None:
                    if positions is not None and start + i not in positions:
                        point = xr.Dataset()
                    else:
                        j = i if positions is None else positions.get_loc(start + i)
                        if j in prepared:
                            point, j = prepared[j]
                            options["prepared"] = True
                        point = point.isel(_station_point=j).expand_dims(list(axes), axis=[-2, -1])
                        if located:
                            # CellLocator already checked distance on the native grid.
                            self._extract_stn_parallel(datasource, point, self.station_list, i, located=True, **options)
                            continue
                self._extract_stn_parallel(datasource, point, self.station_list.iloc[i : i + 1], 0, **options)

    def _subset_grid_for_station_extraction(
        self, dataset: xr.Dataset, datasource: str, *, indexers=None
    ) -> tuple[xr.Dataset, tuple[str, str] | None]:
        """Pair row and column indices so only the requested points are loaded."""
        metadata = FieldMetadata(dataset)
        axes = metadata.station_axes()
        if axes is None:
            return dataset, None
        lat, lon, y, x = axes
        validate_station_geometry(self, datasource, metadata.geometry)
        stations = self.station_list
        if stations.empty or (y != x and dataset.sizes[y] == 1 and dataset.sizes[x] == 1):
            from openbench.data.cama_pairs import active

            if active(self, datasource):
                raise ValueError("CaMa multi requires both outlets on the simulation grid")
            return dataset, None

        if indexers is None:
            indexers = self._station_grid_indexers(dataset, datasource, lat, lon, y, x)
        if not indexers:
            return xr.Dataset(), None
        if datasource == "sim":
            from openbench.data.cama_pairs import combine, expand

            indexers, plan = expand(self, dataset, indexers, lat, lon)
            return combine(dataset.isel(indexers), plan), (lat, lon)
        return dataset.isel(indexers), (lat, lon)

    def _station_grid_indexers(self, dataset, datasource, lat, lon, y, x):
        """Pair indices once per fixed grid and keep missing rows out of the read."""
        return self._point_indexers(y, x, *self._station_grid_indices(dataset, datasource, lat, lon))

    def _point_indexers(self, y, x, valid_rows, rows, cols):
        if not len(valid_rows):
            return {}
        coords = {"_station_point": valid_rows} if len(valid_rows) != len(self.station_list) else None
        indexers = {y: xr.DataArray(rows, dims="_station_point", coords=coords)}
        if y != x:
            indexers[x] = xr.DataArray(cols, dims="_station_point", coords=coords)
        return indexers

    def _station_grid_indices(self, dataset, datasource, lat, lon):
        from openbench.data._processing_station_extract import _cyclic_lon_delta, _nearest_longitudes, station_targets

        valid_rows, targets = station_targets(self.station_list, datasource)
        if not len(valid_rows):
            return [], [], []
        if dataset[lat].dims == dataset[lon].dims:
            from openbench.data.unstructured import CellLocator

            # Curvilinear and unstructured meshes intentionally default to native cell
            # spacing (tolerance=None), independent of compare_grid_res, unless an
            # explicit station_snap_tolerance override is configured.
            locator = CellLocator.from_field(
                dataset, lat, lon, target_count=len(targets), tolerance=getattr(self, "station_snap_tolerance", None)
            )
            nearest, supported, valid = locator.query(*targets.T)
            supported &= valid
            if dataset[lat].ndim == 1:
                return valid_rows[supported], nearest[supported], None
            rows, cols = np.unravel_index(nearest[supported], dataset[lat].shape)
            return valid_rows[supported], rows, cols
        try:
            # Match xarray.sel(method="nearest"), including ties at cell edges.
            rows = dataset.indexes[lat].get_indexer(targets[:, 0], method="nearest")
            cols = _nearest_longitudes(dataset.indexes[lon], targets[:, 1])
            if (rows < 0).any():
                raise ValueError("Grid index has unmatched coordinates")
        except (KeyError, ValueError, pd.errors.InvalidIndexError):
            lat_values, lon_values = dataset[lat].values, dataset[lon].values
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

    def _clip_grid_region(self, data):
        from openbench.data._processing_utils import regional_grid_masks
        from openbench.data.coordinates import find_lat_name, find_lon_name

        lat = find_lat_name(data.dims) or find_lat_name(data.coords) or "lat"
        lon = find_lon_name(data.dims) or find_lon_name(data.coords) or "lon"
        if not all(axis in data.indexes and data[axis].dims == (axis,) for axis in (lat, lon)):
            return data
        masks = regional_grid_masks(self, data[lat].values, data[lon].values)
        indexers = {}
        for axis, mask in zip((lat, lon), masks, strict=True):
            if mask.all():
                continue
            indices = np.flatnonzero(mask)
            # Keep ordinary regions as lazy slices. A wrapped longitude needs both ends.
            start, stop = indices[0], indices[-1] + 1
            indexers[axis] = slice(start, stop) if stop - start == len(indices) else indices
        return data.isel(indexers) if indexers else data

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
            data = self.check_coordinate(data)
            read_seconds = time.perf_counter() - total_start
            geometry = FieldMetadata(data).geometry
            source_shape = (int(data.sizes.get("lat", 0)), int(data.sizes.get("lon", 0)))
            if geometry in {"curvilinear", "unstructured"}:
                source_shape = data.lat.shape if data.lat.ndim == 2 else (data.lat.size, 1)
            # 1. Clip to evaluation region to reduce memory
            crop_start = time.perf_counter()
            if geometry == "rectilinear":
                data = self._clip_grid_region(data)
            crop_seconds = time.perf_counter() - crop_start
            # 2. Resample BEFORE remap: e.g. daily→monthly first, then remap
            #    much cheaper than remap daily then resample
            resample_start = time.perf_counter()
            if not self._is_climatology_mode():
                data = self._resample_to_compare_resolution(
                    data, f"{data_source} grid data", getattr(self, f"{data_source}_tim_res", None)
                )
            resample_seconds = time.perf_counter() - resample_start

            target_grid = self.create_target_grid()
            target_shape = (int(target_grid.sizes.get("lat", 0)), int(target_grid.sizes.get("lon", 0)))
            backend = str(getattr(self, "regrid_backend", "openbench_conservative") or "openbench_conservative").lower()
            same_grid = backend == "openbench_conservative" and self._grids_match(data, target_grid)
            if not same_grid and backend == "openbench_conservative":
                from openbench.data.regrid.methods import conservative

                conservative.reset_weight_cache_activity()
            else:
                conservative = None
            regrid_start = time.perf_counter()
            mesh = (
                getattr(self, f"{self.sim_source}_mesh_file", None)
                if data_source == "sim" and geometry == "unstructured"
                else None
            )
            remapped_data = self.remap_data(data, mesh_file=mesh) if mesh else self.remap_data(data)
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
