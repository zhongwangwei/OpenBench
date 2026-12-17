"""Year splitting/combining and file-group preprocessing helpers."""

from __future__ import annotations

from contextlib import ExitStack
import gc
import logging
import os
import sys
import time
from typing import Callable, List

import xarray as xr
from joblib import Parallel, delayed

from openbench.data._station_pool import preprocessing_parallel

from openbench.data._processing_utils import performance_monitor
from openbench.util.netcdf import write_netcdf_atomic as _write_netcdf_atomic


def _processing_attr(name: str, fallback=None):
    """Resolve monkeypatch-friendly attributes from openbench.data.processing."""
    processing = sys.modules.get("openbench.data.processing")
    if processing is not None and hasattr(processing, name):
        return getattr(processing, name)
    return fallback


class YearlyPreprocessingMixin:
    @performance_monitor
    def split_year(
        self, ds: xr.Dataset, casedir: str, suffix: str, prefix: str, use_syear: int, use_eyear: int, datasource: str
    ) -> None:
        def save_year(casedir: str, suffix: str, prefix: str, ds: xr.Dataset, year: int) -> None:
            ds_year = None
            try:
                ds_year = ds.sel(time=slice(str(year), str(year)))
                ds_year.attrs = {}
                output_file = os.path.join(casedir, "scratch", f"{datasource}_{prefix or ''}{year}{suffix or ''}.nc")
                _write_netcdf_atomic(ds_year, output_file, compression=None)
                logging.debug(f"Saved {output_file}")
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

            preprocessing_parallel(_processing_attr("Parallel", Parallel), optimal_cores)(
                _processing_attr("delayed", delayed)(save_year)(casedir, suffix, prefix, ds, year) for year in years
            )
        finally:
            if hasattr(ds, "close"):
                ds.close()
            gc.collect()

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
        var_files = self._find_data_files(dirx, prefix, year, suffix, datasource, varname=varname)

        # Verify files were found
        if not var_files:
            raise FileNotFoundError(
                f"No data files found for year {year} in {dirx} (prefix='{prefix}', suffix='{suffix}')"
            )

        datasets = []
        options = {} if source_stack is None else {"load": False, "return_source": True, "force_chunking": True}
        with ExitStack() as eager:
            for file in var_files:
                selected = self.select_var(year, year, tim_res, file, varname, datasource, **options)
                if source_stack is not None:
                    ds, source = selected
                    source_stack.callback(source.close)
                else:
                    ds = selected
                    if hasattr(ds, "close"):
                        eager.callback(ds.close)
                datasets.append(ds)
            data0 = xr.concat(datasets, dim="time").sortby("time")
            return (data0, var_files) if return_sources else data0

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
    ) -> None:
        if groupby == "single":
            self.preprocess_single_file(
                dirx, syear, eyear, tim_res, varunit, varname, casedir, suffix, prefix, datasource
            )
        elif groupby != "year":
            self.preprocess_non_yearly_files(
                dirx, syear, eyear, tim_res, varunit, varname, casedir, suffix, prefix, datasource
            )
        else:
            self.preprocess_yearly_files(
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
    ) -> None:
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
            ds = self.check_dataset_time_integrity(ds, syear, eyear, tim_res, datasource, source_files=varfile)
            ds = self.select_timerange(ds, self.minyear, self.maxyear)
            # Use updated varunit from filter if available (filter may have modified it)
            current_varunit = getattr(self, f"{datasource}_varunit", varunit)
            ds = self._deaccumulate_if_configured(ds, datasource)
            ds, varunit = self.process_units(ds, current_varunit, datasource)
            self.split_year(ds, casedir, suffix, prefix, self.minyear, self.maxyear, datasource)
        finally:
            if source_ds is not None:
                source_ds.close()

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
    ) -> None:
        logging.debug("The dataset groupby is not Year --> combine it to Year")
        # Keep source handles and Windows path aliases valid through the lazy
        # scratch write. xarray can evict and reopen files within its file cache.
        station = "stn" in (getattr(self, "ref_data_type", None), getattr(self, "sim_data_type", None))
        with ExitStack() as sources:
            ds, source_files = self.combine_year(
                syear,
                casedir,
                dirx,
                suffix,
                prefix,
                varname,
                datasource,
                tim_res,
                return_sources=True,
                source_stack=sources if station else None,
            )
            ds = self.check_coordinate(ds)
            ds = self.check_dataset_time_integrity(ds, syear, eyear, tim_res, datasource, source_files=source_files)
            # Use updated varunit from filter if available (filter may have modified it)
            current_varunit = getattr(self, f"{datasource}_varunit", varunit)
            ds = self._deaccumulate_if_configured(ds, datasource)
            ds, varunit = self.process_units(ds, current_varunit, datasource)
            ds = self.select_timerange(ds, syear, eyear)
            _write_netcdf_atomic(
                ds,
                os.path.join(casedir, "scratch", f"{datasource}_{prefix or ''}{syear}{suffix or ''}.nc"),
                # None defers to OPENBENCH_NETCDF_COMPRESSION; yearly scratch files
                # are the bulk of the data and feed the final flat-NC combine.
                compression=None,
            )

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
    ) -> int | None:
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
            ds = self.check_coordinate(ds)
            ds = self.check_dataset_time_integrity(ds, syear, eyear, tim_res, datasource, source_files=found_files)
            # Use updated varunit from filter if available (filter may have modified it)
            current_varunit = getattr(self, f"{datasource}_varunit", varunit)
            ds = self._deaccumulate_if_configured(ds, datasource)
            ds, varunit = self.process_units(ds, current_varunit, datasource)
            ds = self.select_timerange(ds, syear, eyear)
            read_seconds = time.perf_counter() - total_start
            resample_start = time.perf_counter()
            if getattr(self, f"{datasource}_data_type", "grid") != "stn" and not self._is_climatology_mode():
                source_rank = self._frequency_rank(tim_res)
                target_rank = self._frequency_rank(self.compare_tim_res)
                if source_rank is not None and target_rank is not None and source_rank < target_rank:
                    ds = self._resample_to_compare_resolution(ds, f"{datasource} yearly grid data")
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
            if getattr(self, f"{datasource}_data_type", "grid") != "stn":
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
