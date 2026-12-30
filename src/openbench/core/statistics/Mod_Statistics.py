# -*- coding: utf-8 -*-
import logging
import os
import shutil
from typing import Any, Dict, List

import numpy as np
import xarray as xr
from joblib import Parallel, delayed

from openbench.util.converttype import Convert_Type
from openbench.util.groupby import without_flox
from openbench.util.netcdf import write_netcdf_atomic as _write_netcdf_atomic

from openbench.core.statistics import statistics_calculate
from openbench.data.processing import BaseDatasetProcessing
from openbench.data.time_utils import _parse_time_res

from openbench.util._nc_paths import open_nc_dataset


class BasicProcessing(statistics_calculate, BaseDatasetProcessing):
    main_nml: Dict[str, Any]
    compare_grid_res: float
    output_dir: str | os.PathLike[str]

    def __init__(self, info):
        """
        Initialize the Statistics class.

        Args:
            info (dict): A dictionary containing additional information to be added as attributes.
        """
        self.name = "statistics"
        self.version = "0.2"
        self.release = "0.2"
        self.date = "Mar 2024"
        self.author = "Zhongwang Wei"
        self.__dict__.update(info)
        statistics_calculate.__init__(self, info)

    def check_time_freq(self, time_freq: str) -> str:
        parsed = _parse_time_res(time_freq)
        if parsed is None or parsed[0] < 1:
            raise ValueError(f"Invalid time resolution format: {time_freq}. Use '3month', '6hr', etc.")
        return f"{parsed[0]}{parsed[1]}"

    def process_data_source(self, source: str, config: Dict[str, Any]) -> xr.DataArray | xr.Dataset:
        source_config = {k: v for k, v in config.items() if k.startswith(source)}
        dirx = source_config[f"{source}_dir"]
        syear = int(source_config[f"{source}_syear"])
        eyear = int(source_config[f"{source}_eyear"])
        time_freq = source_config[f"{source}_tim_res"]
        time_freq = self.check_time_freq(time_freq)
        varname = source_config[f"{source}_varname"]
        varunit = source_config[f"{source}_varunit"]
        groupby = source_config[f"{source}_data_groupby"].lower()
        suffix = source_config[f"{source}_suffix"]
        prefix = source_config[f"{source}_prefix"]
        logging.info(f"Processing data source '{source}' from '{dirx}'...")

        if groupby == "single":
            ds = self.process_single_groupby(dirx, suffix, prefix, varname, varunit, syear, eyear, time_freq)
        elif groupby == "year":
            years = range(syear, eyear + 1)
            ds_list = Parallel(n_jobs=self.num_cores)(
                delayed(self.process_yearly_groupby)(dirx, suffix, prefix, varname, varunit, year, year, time_freq)
                for year in years
            )
            ds = xr.concat(ds_list, dim="time")
        else:
            logging.info("Combining data to one file...")
            years = range(syear, eyear + 1)
            ds_list = Parallel(n_jobs=self.num_cores)(
                delayed(self.process_other_groupby)(dirx, suffix, prefix, varname, varunit, year, year, time_freq)
                for year in years
            )
            ds = xr.concat(ds_list, dim="time")
        ds = Convert_Type.convert_nc(ds)
        return ds

    def process_single_groupby(
        self,
        dirx: str,
        suffix: str,
        prefix: str,
        varname: List[str],
        varunit: List[str],
        syear: int,
        eyear: int,
        time_freq: str,
    ) -> xr.DataArray | xr.Dataset:
        VarFile = self.check_file_exist(os.path.join(dirx, f"{prefix}{suffix}.nc"))
        if isinstance(varname, str):
            varname = [varname]
        ds = self.select_var(syear, eyear, time_freq, VarFile, varname, "stat")
        ds = self.load_and_process_dataset(ds, syear, eyear, time_freq, varunit, single=True)
        return ds

    def process_yearly_groupby(
        self,
        dirx: str,
        suffix: str,
        prefix,
        varname: List[str],
        varunit: List[str],
        syear: int,
        eyear: int,
        time_freq: str,
    ) -> xr.DataArray | xr.Dataset:
        VarFile = self.check_file_exist(os.path.join(dirx, f"{prefix}{syear}{suffix}.nc"))
        if isinstance(varname, str):
            varname = [varname]
        ds = self.select_var(syear, eyear, time_freq, VarFile, varname, "stat")
        ds = self.load_and_process_dataset(ds, syear, eyear, time_freq, varunit)
        return ds

    def process_other_groupby(
        self,
        dirx: str,
        suffix: str,
        prefix: str,
        varname: List[str],
        varunit: List[str],
        syear: int,
        eyear: int,
        time_freq: str,
    ) -> xr.DataArray | xr.Dataset:
        if isinstance(varname, str):
            varname = [varname]
        ds = self.combine_year(syear, dirx, dirx, suffix, prefix, varname, "stat", time_freq)
        ds = self.load_and_process_dataset(ds, syear, eyear, time_freq, varunit)
        return ds

    def load_and_process_dataset(
        self, ds: xr.Dataset | xr.DataArray, syear: int, eyear: int, time_freq, varunit, *, single: bool = False
    ) -> xr.Dataset | xr.DataArray:
        ds = self.check_coordinate(ds)
        ds = self.check_dataset_time_integrity(ds, syear, eyear, time_freq, "stat", single=single)
        ds = self.select_timerange(ds, syear, eyear)
        data_vars = list(ds.data_vars) if isinstance(ds, xr.Dataset) else []
        actual_unit = None
        if data_vars:
            actual_unit = ds[data_vars[0]].attrs.get("units")
        actual_unit = actual_unit or getattr(ds, "attrs", {}).get("units")
        ds, varunit = self.process_units(ds, actual_unit or varunit)
        return ds

    def remap_data(self, data_list):
        """
        Remap all datasets to the resolution specified in main.nml.
        Fall back from xESMF to SciPy for curvilinear grids, or CDO and
        OpenBench's conservative regridder for rectilinear grids.
        """

        new_grid = self.create_target_grid()
        remapped_data = []
        for i, data in enumerate(data_list):
            data = self.check_coordinate(data)
            if data["lon"].ndim == 2 and data["lat"].ndim == 2:
                # An intermediate rectangular grid loses valid cells near the curved edges.
                remapping_methods = (self.remap_xesmf, self._remap_curvilinear_scipy)
            else:
                remapping_methods = (self.remap_xesmf, self.remap_cdo, self.remap_interpolate)
            remapped = None
            for method in remapping_methods:
                try:
                    remapped = method(data, new_grid)
                    break
                except Exception as e:
                    logging.warning(f"{method.__name__} failed: {e}")

            if remapped is None:
                raise RuntimeError(
                    f"All remapping methods failed for dataset {i}. Tried: {[m.__name__ for m in remapping_methods]}"
                )

            # Skip resampling for climatology mode
            compare_tim_res_lower = str(self.compare_tim_res).strip().lower()
            if compare_tim_res_lower not in ["climatology-year", "climatology-month"]:
                with without_flox():
                    remapped = remapped.resample(time=self.compare_tim_res).mean()
            remapped_data.append(remapped)
        return remapped_data

    def _remap_curvilinear_scipy(
        self, data: xr.Dataset | xr.DataArray, target: xr.Dataset | None
    ) -> xr.Dataset | xr.DataArray:
        from openbench.data.regrid.regrid_wgs84 import convert_to_wgs84_scipy
        from openbench.data.regrid.utils import call_on_dataset

        result = call_on_dataset(convert_to_wgs84_scipy, data, self.compare_grid_res, target=target)
        # Paired statistics align grid labels exactly, including across backends.
        return Convert_Type.convert_nc(result) if target is not None else result

    def preprocess_grid_data(self, data: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
        """Normalize a standalone source grid when no project target is supplied."""
        data = self.check_coordinate(data)
        if data["lon"].ndim == 2 and data["lat"].ndim == 2:
            from openbench.data.regrid.utils import call_on_dataset

            try:
                from openbench.data.regrid.regrid_wgs84 import convert_to_wgs84_xesmf

                data = call_on_dataset(
                    convert_to_wgs84_xesmf, data, self.compare_grid_res, cache_dir=self._xesmf_weight_cache_dir()
                )
            except Exception as exc:
                # Catch Exception (not bare `except:`) so KeyboardInterrupt and
                # SystemExit can still propagate; log why xesmf failed so the
                # silent scipy fallback is at least diagnosable.
                logging.warning("xesmf regrid failed (%s); falling back to scipy.", exc)
                data = self._remap_curvilinear_scipy(data, None)
            data = call_on_dataset(self._normalize_longitude_axis, data)
        return data

    def create_target_grid(self) -> xr.Dataset:
        min_lon = self.main_nml["general"]["min_lon"]
        min_lat = self.main_nml["general"]["min_lat"]
        max_lon = self.main_nml["general"]["max_lon"]
        max_lat = self.main_nml["general"]["max_lat"]
        lon_new = np.arange(min_lon + self.compare_grid_res / 2, max_lon, self.compare_grid_res)
        lat_new = np.arange(min_lat + self.compare_grid_res / 2, max_lat, self.compare_grid_res)
        return xr.Dataset({"lon": lon_new, "lat": lat_new})

    def remap_interpolate(self, data: xr.Dataset | xr.DataArray, new_grid: xr.Dataset) -> xr.Dataset | xr.DataArray:
        import openbench.data.regrid  # noqa: F401 - registers the xarray accessor

        data_regrid = data.regrid.conservative(new_grid, nan_threshold=0)
        return Convert_Type.convert_nc(data_regrid)

    def remap_xesmf(self, data: xr.Dataset | xr.DataArray, new_grid: xr.Dataset) -> xr.Dataset | xr.DataArray:
        import xesmf as xe

        from openbench.data.regrid.utils import continuous_longitude_source
        from openbench.data.regrid.xesmf_cache import cached_regridder

        data = continuous_longitude_source(data)
        regridder = cached_regridder(
            xe,
            data,
            new_grid,
            "conservative",
            cache_dir=self._xesmf_weight_cache_dir(),
            periodic=False,
        )
        return Convert_Type.convert_nc(regridder(data))

    def _xesmf_weight_cache_dir(self) -> str | None:
        output_dir = getattr(self, "output_dir", None)
        if output_dir:
            return os.path.join(str(output_dir), "xesmf_weights")
        return None

    def remap_cdo(self, data: xr.Dataset | xr.DataArray, new_grid: xr.Dataset) -> xr.Dataset | xr.DataArray:
        import tempfile
        import subprocess

        from openbench.data.coordinates import snap_spatial_coords, with_cdo_grid_attrs
        from openbench.data.regrid.methods.conservative import get_valid_threshold
        from openbench.data.regrid.utils import continuous_longitude_source

        data = continuous_longitude_source(data)
        temp_input_name = None
        temp_output_name = None
        temp_grid_name = None
        try:
            temp_input = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
            temp_input_name = temp_input.name
            temp_input.close()

            temp_output = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
            temp_output_name = temp_output.name
            temp_output.close()

            temp_grid = tempfile.NamedTemporaryFile(suffix=".txt", delete=False)
            temp_grid_name = temp_grid.name
            temp_grid.close()

            _write_netcdf_atomic(with_cdo_grid_attrs(data), temp_input_name, compression=False)
            self.create_target_grid_file(temp_grid_name, new_grid)

            # List form (shell=False default) avoids shell injection on paths
            cmd = ["cdo", "-s", f"remapcon,{temp_grid_name}", temp_input_name, temp_output_name]
            # Match the fallback's nan_threshold=0 unless the user overrides CDO.
            env = os.environ.copy()
            env.setdefault("REMAP_AREA_MIN", str(get_valid_threshold(0)))
            try:
                subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
            except subprocess.CalledProcessError as exc:
                detail = (exc.stderr or "").strip() or (exc.stdout or "").strip()
                raise RuntimeError(
                    detail.splitlines()[-1][:500] if detail else f"CDO exited with status {exc.returncode}"
                ) from exc
            # Eagerly load and close the dataset BEFORE deleting temp_output.
            # Previously returned a lazy DataArray pointing at a deleted file.
            opener = xr.open_dataarray if isinstance(data, xr.DataArray) else xr.open_dataset
            with open_nc_dataset(opener, temp_output_name, decode_coords="all", decode_timedelta=False) as ds:
                # CDO reconstructs centres from the increment, which can differ near zero.
                aligned, _ = snap_spatial_coords(ds, new_grid)
                for axis in ("lat", "lon"):
                    if not aligned.indexes[axis].equals(new_grid.indexes[axis]):
                        raise ValueError(f"CDO returned unexpected {axis} coordinates")
                    aligned[axis].attrs = ds[axis].attrs
                return Convert_Type.convert_nc(aligned.load())
        finally:
            for file_name in (temp_input_name, temp_output_name, temp_grid_name):
                if file_name and os.path.exists(file_name):
                    try:
                        os.unlink(file_name)
                    except OSError:
                        logging.debug("Could not delete temporary file %s", file_name)

    def create_target_grid_file(self, filename: str, new_grid: xr.Dataset) -> None:
        min_lon = self.main_nml["general"]["min_lon"]
        min_lat = self.main_nml["general"]["min_lat"]
        with open(filename, "w", encoding="utf-8") as f:
            f.write("gridtype = lonlat\n")
            f.write(f"xsize = {len(new_grid.lon)}\n")
            f.write(f"ysize = {len(new_grid.lat)}\n")
            f.write(f"xfirst = {min_lon + self.compare_grid_res / 2}\n")
            f.write(f"xinc = {self.compare_grid_res}\n")
            f.write(f"yfirst = {min_lat + self.compare_grid_res / 2}\n")
            f.write(f"yinc = {self.compare_grid_res}\n")

    def save_result(self, method_name: str, result, data_sources: List[str]) -> str:
        filename_parts = [method_name] + data_sources
        filename = "_".join(filename_parts) + "_output.nc"
        output_file = os.path.join(self.output_dir, f"{method_name}", filename)
        logging.info(f"Saving {method_name} output to {output_file}")
        if isinstance(result, xr.DataArray) or isinstance(result, xr.Dataset):
            if isinstance(result, xr.DataArray):
                result = result.to_dataset(name=f"{method_name}")
            else:
                if method_name in ["Mean", "Median", "Max", "Min", "Sum"]:
                    if method_name not in result.data_vars:
                        varname = next(iter(result.data_vars))
                        result = result.rename({varname: method_name})
            result["lat"].attrs["standard_name"] = "latitude"
            result["lat"].attrs["long_name"] = "latitude"
            result["lat"].attrs["units"] = "degrees_north"
            result["lat"].attrs["axis"] = "Y"
            result["lon"].attrs["standard_name"] = "longitude"
            result["lon"].attrs["long_name"] = "longitude"
            result["lon"].attrs["units"] = "degrees_east"
            result["lon"].attrs["axis"] = "X"
            _write_netcdf_atomic(result, output_file)
        else:
            # If the result is not xarray object, we might need to handle it differently
            # For now, let's just print it
            logging.info(f"Result of {method_name}: {result}")
        return output_file

    from openbench.data.coordinates import COORDINATE_MAP_WITH_VERTICAL

    coordinate_map = dict(COORDINATE_MAP_WITH_VERTICAL)
    freq_map = {
        "month": "ME",
        "mon": "ME",
        "monthly": "ME",
        "day": "D",
        "daily": "D",
        "hour": "h",
        "Hour": "h",
        "hr": "h",
        "Hr": "h",
        "h": "h",
        "hourly": "h",
        "y": "YE",
        "ye": "YE",
        "year": "YE",
        "yr": "YE",
        "yearly": "YE",
        "week": "W",
        "wk": "W",
        "weekly": "W",
    }


class StatisticsProcessing(BasicProcessing):
    def __init__(self, main_nml, stats_nml, output_dir, num_cores=-1):
        # Merge main_nml first, then overlay stats_nml (stats takes precedence)
        merged = {**main_nml, **stats_nml}
        super().__init__(merged)
        self.name = "StatisticsDataHandler"
        self.version = "0.3"
        self.release = "0.3"
        self.date = "June 2024"
        self.author = "Zhongwang Wei"

        self.stats_nml = stats_nml
        self.main_nml = main_nml
        self.general_config = self.stats_nml["general"]
        self.output_dir = output_dir
        self.num_cores = num_cores

        self.compare_grid_res = self.main_nml["general"]["compare_grid_res"]
        self.compare_tim_res = self.main_nml["general"].get("compare_tim_res", "Month").lower()

        if self.compare_tim_res in ["climatology-year", "climatology-month"]:
            logging.info(
                f"StatisticsProcessing: Climatology mode detected ({self.compare_tim_res}), skipping frequency conversion"
            )
        else:
            self.compare_tim_res = self.check_time_freq(self.compare_tim_res)

        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def _analysis_method(self, statistic_method):
        method = getattr(self, f"stat_{statistic_method.lower()}", None)
        if not callable(method):
            raise ValueError(f"Analysis method '{statistic_method}' is not implemented.")
        return method

    def setup_output_directories(self, statistic_method):
        # Reject unsupported methods before removing any previous output.
        self._analysis_method(statistic_method)
        if os.path.exists(os.path.join(self.output_dir, f"{statistic_method}")):
            shutil.rmtree(os.path.join(self.output_dir, f"{statistic_method}"))
        # Create a new output directory
        if not os.path.exists(os.path.join(self.output_dir, f"{statistic_method}")):
            os.makedirs(os.path.join(self.output_dir, f"{statistic_method}"))

    # Basic statistical methods
    def scenarios_Basic_analysis(self, statistic_method, statistic_nml, option):
        self.setup_output_directories(statistic_method)
        logging.info(f"Processing {statistic_method}")
        # Load data sources for this method
        data_sources_key = f"{statistic_method}_data_source"
        if data_sources_key not in self.general_config:
            logging.warning(f"Warning: No data sources found for '{statistic_method}' in stats.nml [general] section.")
            return

            # Assuming 'statistic_method' is defined and corresponds to one of the keys in the configuration
        data_source_config = self.general_config.get(f"{statistic_method}_data_source", "")

        # Check if the data_source_config is a string; if not, handle it appropriately
        if isinstance(data_source_config, str):
            data_sources = data_source_config.split(",")
        else:
            # Assuming data_source_config is a list or another iterable; adjust as necessary
            data_sources = data_source_config  # If it's already a list, no need to split
        for source in data_sources:
            sources = [source.strip()]
            output_file = self.run_analysis(source.strip(), sources, statistic_method)
            from openbench.visualization.Fig_Basic_Plot import make_Basic

            make_Basic(output_file, statistic_method, [source], self.main_nml["general"], option)

    def scenarios_Mann_Kendall_Trend_Test_analysis(self, statistic_method, statistic_nml, option):
        self.setup_output_directories(statistic_method)
        # Load data sources for this method
        data_sources_key = f"{statistic_method}_data_source"
        if data_sources_key not in self.general_config:
            logging.warning(f"Warning: No data sources found for '{statistic_method}' in stats.nml [general] section.")
            return

            # Assuming 'statistic_method' is defined and corresponds to one of the keys in the configuration
        data_source_config = self.general_config.get(f"{statistic_method}_data_source", "")

        # Check if the data_source_config is a string; if not, handle it appropriately
        if isinstance(data_source_config, str):
            data_sources = data_source_config.split(",")
        else:
            # Assuming data_source_config is a list or another iterable; adjust as necessary
            data_sources = data_source_config  # If it's already a list, no need to split
        for source in data_sources:
            option["significance_level"] = statistic_nml["significance_level"]
            sources = [source.strip()]
            output_file = self.run_analysis(source.strip(), sources, statistic_method)
            from openbench.visualization.Fig_Mann_Kendall_Trend_Test import make_Mann_Kendall_Trend_Test

            make_Mann_Kendall_Trend_Test(output_file, statistic_method, [source], self.main_nml["general"], option)

    def scenarios_Correlation_analysis(self, statistic_method, statistic_nml, option):
        self.setup_output_directories(statistic_method)

        # Load data sources for this method
        data_sources_key = f"{statistic_method}_data_source"
        if data_sources_key not in self.general_config:
            logging.warning(f"Warning: No data sources found for '{statistic_method}' in stats.nml [general] section.")
            return

            # Assuming 'statistic_method' is defined and corresponds to one of the keys in the configuration
        data_source_config = self.general_config.get(f"{statistic_method}_data_source", "")

        # Check if the data_source_config is a string; if not, handle it appropriately
        if isinstance(data_source_config, str):
            data_sources = data_source_config.split(",")
        else:
            # Assuming data_source_config is a list or another iterable; adjust as necessary
            data_sources = data_source_config  # If it's already a list, no need to split
        for source in data_sources:
            sources = [f"{source}1", f"{source}2"]
            output_file = self.run_analysis(source.strip(), sources, statistic_method)
            from openbench.visualization.Fig_Correlation import make_Correlation

            make_Correlation(output_file, statistic_method, self.main_nml["general"], option)

    def scenarios_Standard_Deviation_analysis(self, statistic_method, statistic_nml, option):
        self.setup_output_directories(statistic_method)
        # Load data sources for this method
        data_sources_key = f"{statistic_method}_data_source"
        if data_sources_key not in self.general_config:
            logging.warning(f"Warning: No data sources found for '{statistic_method}' in stats.nml [general] section.")
            return

            # Assuming 'statistic_method' is defined and corresponds to one of the keys in the configuration
        data_source_config = self.general_config.get(f"{statistic_method}_data_source", "")

        # Check if the data_source_config is a string; if not, handle it appropriately
        if isinstance(data_source_config, str):
            data_sources = data_source_config.split(",")
        else:
            # Assuming data_source_config is a list or another iterable; adjust as necessary
            data_sources = data_source_config  # If it's already a list, no need to split
        for source in data_sources:
            sources = [source.strip()]
            output_file = self.run_analysis(source.strip(), sources, statistic_method)
            from openbench.visualization.Fig_Standard_Deviation import make_Standard_Deviation

            make_Standard_Deviation(output_file, statistic_method, [source], self.main_nml["general"], option)

    def scenarios_Hellinger_Distance_analysis(self, statistic_method, statistic_nml, option):
        self.setup_output_directories(statistic_method)

        # Load data sources for this method
        data_sources_key = f"{statistic_method}_data_source"
        if data_sources_key not in self.general_config:
            logging.warning(f"Warning: No data sources found for '{statistic_method}' in stats.nml [general] section.")
            return

            # Assuming 'statistic_method' is defined and corresponds to one of the keys in the configuration
        data_source_config = self.general_config.get(f"{statistic_method}_data_source", "")

        # Check if the data_source_config is a string; if not, handle it appropriately
        if isinstance(data_source_config, str):
            data_sources = data_source_config.split(",")
        else:
            # Assuming data_source_config is a list or another iterable; adjust as necessary
            data_sources = data_source_config  # If it's already a list, no need to split
        for source in data_sources:
            sources = [f"{source}1", f"{source}2"]
            output_file = self.run_analysis(source.strip(), sources, statistic_method)
            from openbench.visualization.Fig_Hellinger_Distance import make_Hellinger_Distance

            make_Hellinger_Distance(output_file, statistic_method, [source], self.main_nml["general"], option)

    def scenarios_Z_Score_analysis(self, statistic_method, statistic_nml, option):
        self.setup_output_directories(statistic_method)
        # Load data sources for this method
        data_sources_key = f"{statistic_method}_data_source"
        if data_sources_key not in self.general_config:
            logging.warning(f"Warning: No data sources found for '{statistic_method}' in stats.nml [general] section.")
            return

            # Assuming 'statistic_method' is defined and corresponds to one of the keys in the configuration
        data_source_config = self.general_config.get(f"{statistic_method}_data_source", "")

        # Check if the data_source_config is a string; if not, handle it appropriately
        if isinstance(data_source_config, str):
            data_sources = data_source_config.split(",")
        else:
            # Assuming data_source_config is a list or another iterable; adjust as necessary
            data_sources = data_source_config  # If it's already a list, no need to split
        for source in data_sources:
            sources = [source.strip()]
            # `run_analysis` writes the Z-score NetCDF; no plot is produced
            # for this method (the previous `make_Z_Score` visualisation
            # was removed as dead code in Fig_Z_Score cleanup).
            self.run_analysis(source.strip(), sources, statistic_method)

    def scenarios_Three_Cornered_Hat_analysis(self, statistic_method, statistic_nml, option):
        self.setup_output_directories(statistic_method)
        # Load data sources for this method
        data_sources_key = f"{statistic_method}_data_source"
        if data_sources_key not in self.general_config:
            logging.warning(f"Warning: No data sources found for '{statistic_method}' in stats.nml [general] section.")
            return

            # Assuming 'statistic_method' is defined and corresponds to one of the keys in the configuration
        data_source_config = self.general_config.get(f"{statistic_method}_data_source", "")

        # Check if the data_source_config is a string; if not, handle it appropriately
        if isinstance(data_source_config, str):
            data_sources = data_source_config.split(",")
        else:
            # Assuming data_source_config is a list or another iterable; adjust as necessary
            data_sources = data_source_config  # If it's already a list, no need to split
        for source in data_sources:
            source = source.strip()
            nX = int(statistic_nml[f"{source}_nX"])
            if nX < 3:
                # Raise rather than exit(1): exit() terminates the entire
                # interpreter and bypasses any caller-level try/except (the
                # rest of the codebase uses `raise ValueError` for this).
                raise ValueError(
                    f"Three Cornered Hat method requires at least 3 datasets; got nX={nX} for source {source!r}."
                )
            sources = [f"{source}{i}" for i in range(1, nX + 1)]
            output_file = self.run_analysis(source, sources, statistic_method)
            from openbench.visualization.Fig_Three_Cornered_Hat import make_Three_Cornered_Hat

            make_Three_Cornered_Hat(
                output_file, statistic_method, [source], self.main_nml["general"], statistic_nml, option
            )

    def scenarios_Partial_Least_Squares_Regression_analysis(self, statistic_method, statistic_nml, option):
        self.setup_output_directories(statistic_method)

        # Load data sources for this method
        data_sources_key = f"{statistic_method}_data_source"
        if data_sources_key not in self.general_config:
            logging.warning(f"Warning: No data sources found for '{statistic_method}' in stats.nml [general] section.")
            return

            # Assuming 'statistic_method' is defined and corresponds to one of the keys in the configuration
        data_source_config = self.general_config.get(f"{statistic_method}_data_source", "")

        # Check if the data_source_config is a string; if not, handle it appropriately
        if isinstance(data_source_config, str):
            data_sources = data_source_config.split(",")
        else:
            # Assuming data_source_config is a list or another iterable; adjust as necessary
            data_sources = data_source_config  # If it's already a list, no need to split
        for source in data_sources:
            source = source.strip()
            nX = int(statistic_nml[f"{source}_nX"])
            sources = [f"{source}_Y"] + [f"{source}_X{i + 1}" for i in range(nX)]
            output_file = self.run_analysis(source, sources, statistic_method)
            from openbench.visualization.Fig_Partial_Least_Squares_Regression import (
                make_Partial_Least_Squares_Regression,
            )

            make_Partial_Least_Squares_Regression(
                output_file, statistic_method, [source], self.main_nml["general"], statistic_nml, option
            )

    # Advanced statistical methods
    def scenarios_Functional_Response_analysis(self, statistic_method, statistic_nml, option):
        self.setup_output_directories(statistic_method)
        # Load data sources for this method
        data_sources_key = f"{statistic_method}_data_source"
        if data_sources_key not in self.general_config:
            logging.warning(f"Warning: No data sources found for '{statistic_method}' in stats.nml [general] section.")
            return

            # Assuming 'statistic_method' is defined and corresponds to one of the keys in the configuration
        data_source_config = self.general_config.get(f"{statistic_method}_data_source", "")

        # Check if the data_source_config is a string; if not, handle it appropriately
        if isinstance(data_source_config, str):
            data_sources = data_source_config.split(",")
        else:
            # Assuming data_source_config is a list or another iterable; adjust as necessary
            data_sources = data_source_config  # If it's already a list, no need to split
        for source in data_sources:
            sources = [f"{source}1", f"{source}2"]
            output_file = self.run_analysis(source.strip(), sources, statistic_method)
            from openbench.visualization.Fig_Functional_Response import make_Functional_Response

            make_Functional_Response(output_file, statistic_method, [source], self.main_nml["general"], option)

    def scenarios_False_Discovery_Rate_analysis(self, statistic_method, statistic_nml, option):
        self.setup_output_directories(statistic_method)
        data_sources_key = f"{statistic_method}_data_source"
        if data_sources_key not in self.general_config:
            logging.warning(f"Warning: No data sources found for '{statistic_method}' in stats.nml [general] section.")
            return

        data_source_config = self.general_config.get(data_sources_key, "")
        data_sources = data_source_config.split(",") if isinstance(data_source_config, str) else data_source_config
        for source in data_sources:
            sources = [f"{source.strip()}1", f"{source.strip()}2"]
            # FDR currently produces a NetCDF statistical output only; no
            # dedicated figure module exists for this method.
            self.run_analysis(source.strip(), sources, statistic_method)

    def scenarios_ANOVA_analysis(self, statistic_method, statistic_nml, option):
        self.setup_output_directories(statistic_method)
        # Load data sources for this method
        data_sources_key = f"{statistic_method}_data_source"
        if data_sources_key not in self.general_config:
            logging.warning(f"Warning: No data sources found for '{statistic_method}' in stats.nml [general] section.")
            return

            # Assuming 'statistic_method' is defined and corresponds to one of the keys in the configuration
        data_source_config = self.general_config.get(f"{statistic_method}_data_source", "")

        # Check if the data_source_config is a string; if not, handle it appropriately
        if isinstance(data_source_config, str):
            data_sources = data_source_config.split(",")
        else:
            # Assuming data_source_config is a list or another iterable; adjust as necessary
            data_sources = data_source_config  # If it's already a list, no need to split
        for source in data_sources:
            sources = [f"{source}_Y", f"{source}_X"]
            output_file = self.run_analysis(source.strip(), sources, statistic_method)
            from openbench.visualization.Fig_ANOVA import make_ANOVA

            make_ANOVA(output_file, statistic_method, [source], self.main_nml["general"], statistic_nml, option)

    def run_analysis(self, source: str, sources: List[str], statistic_method):
        method_function = self._analysis_method(statistic_method)
        data_list = [self.process_data_source(isource.strip(), self.stats_nml[statistic_method]) for isource in sources]

        if statistic_method == "Partial_Least_Squares_Regression":
            try:
                self.process_data_source(sources[0].strip(), self.stats_nml[statistic_method])
            except Exception:
                logging.error("No dependent variable (Y) found. Ensure at least one variable has '_Y_' in its name.")
                raise ValueError("No dependent variable (Y) found. Ensure at least one variable has '_Y_' in its name.")

        if len(data_list) == 0:
            logging.error(f"No data sources found for '{statistic_method}'.")
            raise ValueError(f"No data sources found for '{statistic_method}'.")
        # Remap data
        data_list = self.remap_data(data_list)

        # Call the method with the loaded data
        result = method_function(*data_list)
        output_file = self.save_result(statistic_method, result, [source])
        return output_file
