"""Station-data processing mixin for OpenBench datasets."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from copy import copy
import gc
from math import ceil
from threading import Lock
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed

from openbench.data._station_pool import preprocessing_parallel

from openbench.data.compute import ComputeError, MissingComputeVariable, convert_fallback, fallback_inputs
from openbench.data.station_missing import StationDataUnavailable, mask_station_missing, record_station_skip
from openbench.util.converttype import Convert_Type
from openbench.util.names import get_xarray_key_case_insensitive
from openbench.util.netcdf import batch_directory_sync, dataset_to_dataarray, open_raw_station_dataset
from openbench.util.netcdf import write_netcdf_atomic as _write_netcdf_atomic
from openbench.util.station_ids import station_id_key

_MERGED_STATION_DIMS = {
    "station",
    "stations",
    "site",
    "sites",
    "nstations",
    "nstation",
    "n_stations",
    "n_station",
    "location",
    "locations",
    "point",
    "points",
    "stid",
}
_MERGED_STATION_ID_VARS = (
    "station_id",
    "source_station_id",
    "site_id",
    "station_key",
    "station_name",
    "site_name",
    "SITE_NAME",
    "id",
    "ID",
)


def _processing_attr(name, fallback):
    processing = sys.modules.get("openbench.data.processing")
    return getattr(processing, name, fallback) if processing is not None else fallback


def _parallel():
    return _processing_attr("Parallel", Parallel)


def _delayed():
    return _processing_attr("delayed", delayed)


def _station_value_to_string(value: Any) -> str:
    arr = np.asarray(value)
    if arr.ndim == 0:
        scalar = arr.item()
        if scalar is None:
            return ""
        if isinstance(scalar, bytes):
            return scalar.decode("utf-8", errors="ignore").strip()
        try:
            if pd.isna(scalar):
                return ""
        except (TypeError, ValueError):
            pass
        return str(scalar).strip()

    flat = arr.ravel()
    if arr.dtype.kind in {"S", "U"}:
        return "".join(_station_value_to_string(item) for item in flat if _station_value_to_string(item)).strip()
    if arr.dtype.kind == "O" and all(np.asarray(item).ndim == 0 for item in flat):
        parts = [_station_value_to_string(item) for item in flat]
        if len([part for part in parts if part]) > 1 and all(len(part) == 1 for part in parts if part):
            return "".join(parts).strip()
    return _station_value_to_string(flat[0]) if flat.size else ""


# Keep only labels and positions across batches in each joblib process.
_ID_MAPS: OrderedDict[tuple, dict[str, int]] = OrderedDict()
_ID_MAP_LOCK = Lock()


def _station_positions(dataset, dim, name):
    values = dataset[name]
    identity = dataset.encoding.get("_station_identity")
    key = None
    if identity is not None:
        key = (identity, dim, name, values.dims, values.shape)
        with _ID_MAP_LOCK:
            if key in _ID_MAPS:
                _ID_MAPS.move_to_end(key)
                return _ID_MAPS[key]
    # One read per identifier column, regardless of station count or character order.
    positions = {}
    for index, value in enumerate(np.moveaxis(values.values, values.get_axis_num(dim), 0)):
        positions.setdefault(station_id_key(_station_value_to_string(value)), index)
    if key is not None:
        with _ID_MAP_LOCK:
            _ID_MAPS[key] = positions
            if len(_ID_MAPS) > 12:
                _ID_MAPS.popitem(last=False)
    return positions


def _station_identity(path):
    stat = os.stat(path)
    return (os.path.abspath(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@contextmanager
def _station_source(path):
    # Keep raw VLEN metadata unexpanded until the station has been selected.
    identity = _station_identity(path)
    with open_raw_station_dataset(path) as raw:
        raw.encoding["source"] = str(path)
        # Only the full, untransformed dataset can share an index. Never
        # associate an old open handle with a replacement at the same path.
        if _station_identity(path) == identity:
            raw.encoding["_station_identity"] = identity
        yield raw


def _decode_station_cf(data):
    """Decode the clock, keeping duration fields numeric for sentinel masking."""
    from openbench.data.time_utils import decode_nonstandard_time

    try:
        decoded = xr.decode_cf(data, decode_timedelta=False)
    except ValueError:
        # Only recover recognized nonstandard clocks. Never silently replace
        # a failed non-Gregorian calendar with Gregorian dates.
        time = data.coords.get("time")
        if time is None or time.dtype.kind not in "iuf":
            raise
        calendar = str(time.attrs.get("calendar", "standard")).strip().lower()
        if calendar not in {"standard", "gregorian", "proleptic_gregorian"}:
            raise
        if "since" not in str(time.attrs.get("units", "")).lower().split():
            raise
        raw = xr.decode_cf(data, decode_times=False, decode_timedelta=False)
        decoded = decode_nonstandard_time(raw, source_path=data.encoding.get("source"))
        if decoded is raw:
            raise
    if "time" in decoded.coords and decoded.time.dtype.kind in "iuf":
        # CDO absolute dates and compact calendar dates have no CF epoch.
        decoded = decode_nonstandard_time(decoded, source_path=data.encoding.get("source"))
    return decoded


class StationProcessingCoreMixin:
    """Split station processing helpers."""

    def process_station_data(self, data_params: Dict[str, Any]) -> None:
        try:
            logging.debug("Processing station data")
            if not hasattr(self, "station_list") or self.station_list is None or self.station_list.empty:
                raise RuntimeError("Station list is empty; cannot process station data")

            indices = list(range(len(self.station_list["ID"])))
            self._remove_stale_station_temp_files(data_params["datasource"])
            try:
                datasource = data_params["datasource"]
                groups = preprocessing_parallel(_parallel(), self.num_cores)(
                    _delayed()(worker._station_batch)(datasource) for worker in self._station_workers()
                )
                results = [result for group in groups for result in group]
                if len(results) != len(indices):
                    raise OSError("parallel station processing returned incomplete results")
            except ComputeError:
                # Workers stopped mid-write leave temp files their own cleanup never ran for.
                self._remove_stale_station_temp_files(data_params["datasource"])
                raise
            except (PermissionError, OSError) as exc:
                logging.warning(
                    "Parallel station processing unavailable (%s). Falling back to sequential execution.", exc
                )
                results = [self._make_stn_parallel(self.station_list, data_params["datasource"], i) for i in indices]

            if len(results) != len(indices) or any(
                not isinstance(result, dict) or not isinstance(result.get("ok"), bool) for result in results
            ):
                raise RuntimeError("Station preprocessing returned incomplete or invalid worker results")
            failures = [r for r in results if isinstance(r, dict) and not r.get("ok")]
            if failures:
                for failure in failures:
                    logging.warning(
                        "Skipping station %s (%s): %s", failure["station"], data_params["datasource"], failure["error"]
                    )
                failed_ids = ", ".join(str(r.get("station", "?")) for r in failures[:5])
                if len(failures) == len(indices):
                    raise RuntimeError(
                        f"Station processing failed for {len(failures)}/{len(indices)} {data_params['datasource']} station(s): {failed_ids}"
                    )
                logging.warning(
                    "Station preprocessing partial success (%s): %d/%d succeeded, %d skipped",
                    data_params["datasource"],
                    len(indices) - len(failures),
                    len(indices),
                    len(failures),
                )
        finally:
            gc.collect()

    def _station_workers(self):
        # Send each row once, including the table held by the bound method.
        if self.num_cores == 1:
            yield self
            return
        table = self.station_list
        size = min(64, ceil(len(table) / max(1, self.num_cores)))
        for start in range(0, len(table), size):
            worker = copy(self)
            worker.station_list = table.iloc[start : start + size].copy()
            yield worker

    @batch_directory_sync()
    def _station_batch(self, datasource):
        table = self.station_list
        paths = table[f"{datasource}_dir"].values
        start = 0
        results = []
        while start < len(table):
            stop = start + 1
            while stop < len(table) and paths[stop] == paths[start]:
                stop += 1
            if stop == start + 1:
                results.append(self._make_stn_parallel(table, datasource, start))
            else:
                with _station_source(paths[start]) as raw:
                    results.extend(self._make_stn_parallel(table, datasource, i, raw=raw) for i in range(start, stop))
            start = stop
        return results

    def _remove_stale_station_temp_files(self, datasource: str) -> None:
        """Delete this task's leftover atomic-write temp files (``.<output>.*.tmp.nc``)."""
        # Best effort: cleanup must never stop station processing.
        casedir = getattr(self, "casedir", None)
        ref_source, sim_source = getattr(self, "ref_source", None), getattr(self, "sim_source", None)
        item = getattr(self, "item", None)
        if not (casedir and ref_source and sim_source and item):
            return
        station_dir = Path(casedir) / "data" / f"stn_{ref_source}_{sim_source}"
        if not station_dir.is_dir():
            return
        for leftover in station_dir.glob(f".{item}_{datasource}_*.tmp.nc"):
            try:
                leftover.unlink()
            except OSError as exc:
                logging.debug("Could not remove stale station temp file %s: %s", leftover, exc)

    def process_single_station_data(
        self, stn_data: xr.Dataset, start_year: int, end_year: int, datasource: str
    ) -> xr.Dataset:
        stn_data = mask_station_missing(stn_data)
        var_attr = self.ref_varname if datasource == "ref" else self.sim_varname
        var_attr_is_list = isinstance(var_attr, list)

        # Work on a copy of the current variable list so that temporary
        # fallbacks do not mutate the original configuration.
        current_var_list = list(var_attr) if var_attr_is_list else [var_attr]
        original_var_list = list(var_attr) if var_attr_is_list else [var_attr]
        original_varname = original_var_list[0] if original_var_list else None
        original_varunit_existed = hasattr(self, f"{datasource}_varunit")
        original_varunit = getattr(self, f"{datasource}_varunit", None)
        original_convert_existed = hasattr(self, f"_fb_convert_{datasource}")
        original_convert = getattr(self, f"_fb_convert_{datasource}", None)

        try:
            if not current_var_list:
                logging.error("Variable name list is empty")
                raise ValueError("Variable name list cannot be empty for station data")

            source_key = self.sim_source if datasource == "sim" else self.ref_source
            try:
                source_name = getattr(self, f"{source_key}_model")
            except AttributeError:
                source_name = source_key
            corrected_reference = datasource == "ref" and bool(getattr(self, "ref_corrected_wse_from", None))
            should_compute = (
                not corrected_reference
                or getattr(self, "ref_compute", None)
                or getattr(self, f"{source_key}_compute", None)
            )
            actual_station_var = get_xarray_key_case_insensitive(stn_data, current_var_list[0])
            if actual_station_var is None:
                # Same priority: runtime fallback → compute → filter → direct
                runtime_fallback_used = False
                for fb in getattr(self, f"{source_key}_fallbacks", None) or []:
                    fb_var = fb.get("varname") if isinstance(fb, dict) else getattr(fb, "varname", "")
                    actual_fb_var = get_xarray_key_case_insensitive(stn_data, fb_var) if fb_var else None
                    if actual_fb_var is not None:
                        current_var_list = [actual_fb_var]
                        ds = stn_data[actual_fb_var]
                        fb_convert = fb.get("convert", "") if isinstance(fb, dict) else getattr(fb, "convert", "")
                        fb_unit = fb.get("varunit", "") if isinstance(fb, dict) else getattr(fb, "varunit", "")
                        runtime_fallback_used = True
                        break

                # Priority 1: compute
                item_var = None
                computed = None
                try:
                    if should_compute:
                        computed = (
                            self._try_compute_from_profile(
                                source_name, stn_data, datasource, fallback_var=current_var_list[0]
                            )
                            if runtime_fallback_used
                            else self._try_compute_from_profile(source_name, stn_data, datasource)
                        )
                except MissingComputeVariable as exc:
                    # Aggregate integrity errors remain fatal, not station gaps. As on
                    # the grid path, a file that already carries the standard item
                    # name may stand in, unless that name is an input of the compute.
                    if not (runtime_fallback_used or corrected_reference):
                        item_var = self._station_item_variable(stn_data, exc)
                    if item_var is None:
                        raise StationDataUnavailable(str(exc)) from exc
                    computed = None
                if item_var is not None:
                    current_var_list = [item_var]
                    ds = stn_data[item_var]
                    self.__dict__.pop(f"_fb_convert_{datasource}", None)
                elif computed is not None:
                    current_var_list = [getattr(self, "item", current_var_list[0])]
                    ds = computed
                elif runtime_fallback_used:
                    if fb_convert:
                        setattr(self, f"_fb_convert_{datasource}", fb_convert)
                    elif fb_unit:
                        setattr(self, f"{datasource}_varunit", fb_unit)
                elif corrected_reference:
                    raise StationDataUnavailable(f"Corrected field '{current_var_list[0]}' not found in station data.")
                else:
                    # Priority 2: filter (station filters handle CaMA allocation etc.)
                    from openbench.data.custom import load_filter

                    stn_module = load_filter(source_name)
                    filter_func = None
                    if stn_module:
                        filter_func = getattr(stn_module, f"filter_{source_name}", None)
                    if filter_func is None:
                        import re as _re

                        base_name = _re.sub(r"[\d.]+$", "", source_name)
                        if base_name and base_name != source_name:
                            stn_module = stn_module or load_filter(base_name)
                            if stn_module:
                                filter_func = getattr(stn_module, f"filter_{base_name}", None)
                    if stn_module and filter_func:
                        logging.info("Applying station filter for %s", source_name)
                        updated_self, filtered_data = filter_func(self, stn_data)
                        if updated_self is not None and filtered_data is not None:
                            new_var_attr = getattr(self, f"{datasource}_varname")
                            current_var_list = list(new_var_attr) if isinstance(new_var_attr, list) else [new_var_attr]
                            ds = filtered_data
                        else:
                            raise RuntimeError(f"Station filter returned None for {source_name}")
                    elif stn_module is not None:
                        raise AttributeError(f"No filter function for {source_name}")
                    elif (item_var := self._station_item_variable(stn_data)) is not None:
                        current_var_list = [item_var]
                        ds = stn_data[item_var]
                        self.__dict__.pop(f"_fb_convert_{datasource}", None)
                    else:
                        raise StationDataUnavailable(f"Variable '{current_var_list[0]}' not found in station data.")
            else:
                # Catalog compute wins over a same-named raw variable, as on the grid
                # path (e.g. -ds['FIRA']); read the raw variable only when the compute
                # does not apply or an optional dependency is absent. Aggregate
                # integrity errors propagate rather than using a partial raw value.
                try:
                    computed = (
                        self._try_compute_from_profile(source_name, stn_data, datasource) if should_compute else None
                    )
                except MissingComputeVariable as exc:
                    if exc.may_read(actual_station_var):
                        raise StationDataUnavailable(str(exc)) from exc
                    logging.debug(
                        "Station compute skipped for %s; using raw '%s': %s", source_name, actual_station_var, exc
                    )
                    computed = None
                if computed is not None:
                    current_var_list = [getattr(self, "item", current_var_list[0])]
                    ds = computed
                else:
                    ds = stn_data[actual_station_var]

            if datasource == "ref" and getattr(self, "ref_vertical_datum", None) is not None:
                from openbench.data.vertical_datum import VerticalDatumError, validate_observation_height

                if self.item != "Water_Surface_Elevation":
                    raise VerticalDatumError("vertical_datum supports only Water_Surface_Elevation")
                validate_observation_height(ds)

            # Apply fallback conversion expressions. Supports multi-variable expressions: 'value' is current var,
            # other NC variables are accessible by name (e.g., f_assim).
            fb_convert = getattr(self, f"_fb_convert_{datasource}", None)
            if fb_convert:
                try:
                    converted = convert_fallback(fb_convert, ds, stn_data, exclude=current_var_list[0])
                    ds = ds.copy(data=converted)
                    logging.info("Applied station fallback conversion: %s", fb_convert)
                except Exception as e:
                    raise RuntimeError(
                        f"Station fallback conversion {fb_convert!r} failed; refusing to continue with unconverted units"
                    ) from e

            if "time" not in ds.dims:
                logging.error("Time dimension not found in the station data.")
                raise ValueError("Time dimension not found in the station data.")

            # Ensure the time coordinate is datetime-like. Keep cftime indexes intact;
            # xarray can slice them by ISO strings while pandas cannot parse noleap dates.
            if not np.issubdtype(ds.time.dtype, np.datetime64):
                time_index = ds.indexes.get("time")
                if not hasattr(time_index, "calendar"):
                    ds["time"] = pd.to_datetime(ds.time.values)

            # Select the time range before resampling
            ds = ds.sel(time=slice(f"{start_year:04d}", f"{end_year:04d}"))

            if len(ds.time) == 0:
                raise StationDataUnavailable(f"No data found for the specified time range {start_year}-{end_year}")

            ds = self._deaccumulate_if_configured(ds, datasource)

            # Resample to compare_tim_res (skip for climatology — handled by Mod_Climatology)
            if not self._is_climatology_mode():
                ds = self._resample_to_compare_resolution(ds, f"{datasource} station data")

            ds = self.check_coordinate(ds)
            ds = self.check_dataset_time_integrity(ds, start_year, end_year, self.compare_tim_res, datasource)

            current_varunit = getattr(self, f"{datasource}_varunit")
            if current_varunit:
                ds, converted_unit = self.process_units(ds, current_varunit, datasource)
                logging.info(
                    f"Applied unit conversion for {datasource} station data: {current_varunit} -> {converted_unit}"
                )

            ds = self.select_timerange(ds, start_year, end_year)
            values = dataset_to_dataarray(ds) if isinstance(ds, xr.Dataset) else ds
            if not bool(np.isfinite(values).any()):
                raise StationDataUnavailable("No finite station data in the requested time range")

            # Store original variable name as attribute for later renaming if needed
            if original_varname:
                ds.attrs["_original_varname"] = original_varname

            return ds
        except ComputeError as error:
            source = stn_data.encoding.get("source", "station data")
            error.args = (f"{source} ({start_year}–{end_year}): {error}", *error.args[1:])
            raise
        finally:
            # Restore the canonical variable definition and transient fallback
            # state so per-station fallback decisions do not leak into the next
            # station processed by the same worker/process.
            if datasource == "ref":
                self.ref_varname = list(original_var_list) if var_attr_is_list else original_varname
            else:
                self.sim_varname = list(original_var_list) if var_attr_is_list else original_varname
            if original_varunit_existed:
                setattr(self, f"{datasource}_varunit", original_varunit)
            elif hasattr(self, f"{datasource}_varunit"):
                delattr(self, f"{datasource}_varunit")
            if original_convert_existed:
                setattr(self, f"_fb_convert_{datasource}", original_convert)
            elif hasattr(self, f"_fb_convert_{datasource}"):
                delattr(self, f"_fb_convert_{datasource}")

    def _station_item_variable(self, stn_data: xr.Dataset, error: BaseException | None = None) -> str | None:
        """The standard item-named variable, if present and not an input of a failed compute."""
        item = getattr(self, "item", "")
        actual = get_xarray_key_case_insensitive(stn_data, item) if item else None
        may_read = getattr(error, "may_read", None)
        if actual is None or (may_read is not None and may_read(actual)):
            return None
        logging.warning("Using standard item-named variable '%s' already present in the station file", actual)
        return actual

    def _decode_station_data(self, data, datasource):
        """Select direct inputs before downcasting and masking unrelated fields."""
        source = getattr(self, f"{datasource}_source", "")
        primary = getattr(self, f"{datasource}_varname", None)
        if not primary:
            return _decode_station_cf(data)
        target = get_xarray_key_case_insensitive(data, primary[0] if isinstance(primary, list) else primary)
        expression = getattr(self, f"_fb_convert_{datasource}", None)
        if target is None:
            for fb in getattr(self, f"{source}_fallbacks", None) or []:
                name = fb.get("varname") if isinstance(fb, dict) else getattr(fb, "varname", None)
                target = get_xarray_key_case_insensitive(data, name) if name else None
                if target is not None:
                    conversion = fb.get("convert") if isinstance(fb, dict) else getattr(fb, "convert", None)
                    expression = conversion or expression
                    break
            if not expression:
                return _decode_station_cf(data)
        # A catalog compute can override even a same-named raw variable.
        if target is None or self._compute_expressions_for_file_lookup(datasource):
            return _decode_station_cf(data)
        if not expression:
            # Keep CF coordinates and static station metadata, including
            # provenance selected from a merged multi-station file.
            decoded = _decode_station_cf(data)
            if target in decoded.data_vars:
                unused = [k for k, v in decoded.data_vars.items() if k != target and "time" in v.dims]
                if unused:
                    decoded = decoded.drop_vars(unused)
                # load_store does not cache reads across sentinel checks.
                decoded[target].load()
            return decoded
        try:
            keep = fallback_inputs(expression, data, exclude=target)
        except ComputeError as exc:
            raise RuntimeError(f"Station fallback conversion {expression!r} failed") from exc
        keep.update((target, "time", "lat", "lon", "latitude", "longitude"))
        return _decode_station_cf(data.drop_vars([v for v in data.data_vars if v not in keep]))

    def _make_stn_parallel(self, station_list: pd.DataFrame, datasource: str, index: int, *, raw=None) -> dict:
        station = None
        try:
            station = station_list.iloc[index]
            start_year = int(station["use_syear"])
            end_year = int(station["use_eyear"])
            file_path = station["sim_dir"] if datasource == "sim" else station["ref_dir"]
            with _station_source(file_path) if raw is None else nullcontext(raw) as source:
                stn_data = self._select_merged_station_data(source, station, datasource)
                stn_data = Convert_Type.convert_nc(self._decode_station_data(stn_data, datasource))
                processed_data = self.process_single_station_data(stn_data, start_year, end_year, datasource)
                if processed_data is None:
                    raise RuntimeError("Station processing unexpectedly returned None")
                self.save_station_data(processed_data, station, datasource)
                return {"ok": True, "station": station["ID"]}
        except StationDataUnavailable as e:
            # Do not let an expected skip reuse an earlier run's station output.
            output = (
                Path(self.casedir)
                / "data"
                / f"stn_{self.ref_source}_{self.sim_source}"
                / (f"{self.item}_{datasource}_{station['ID']}_{station['use_syear']}_{station['use_eyear']}.nc")
            )
            record_station_skip(output, str(e))
            return {"ok": False, "station": station["ID"], "error": str(e)}
        except ComputeError as e:
            # Fatal for the task; name the station, since merged files share a path.
            if station is not None:
                e.args = (f"Station {station['ID']}: {e}", *e.args[1:])
            raise

    def _select_merged_station_data(self, stn_data: xr.Dataset, station: pd.Series, datasource: str) -> xr.Dataset:
        """Select one station from a merged station-time dataset when needed."""
        station_id = str(station.get("ID", "")).strip()
        if not station_id:
            return stn_data

        station_dim = self._merged_station_dim_for_configured_variable(stn_data, datasource)
        if station_dim is None:
            return stn_data

        if stn_data.sizes.get(station_dim, 0) <= 1:
            return stn_data.isel({station_dim: 0}, drop=True)

        index = self._merged_station_index(stn_data, station_dim, station_id)
        if index is None:
            raise ValueError(f"Station {station_id} not found in merged station file")
        return stn_data.isel({station_dim: index}, drop=True)

    def _merged_station_dim_for_configured_variable(self, stn_data: xr.Dataset, datasource: str) -> str | None:
        var_attr = self.ref_varname if datasource == "ref" else self.sim_varname
        var_names = list(var_attr) if isinstance(var_attr, list) else [var_attr]
        configured_var = var_names[0] if var_names else None
        actual_var = get_xarray_key_case_insensitive(stn_data, configured_var) if configured_var else None
        candidate_dims = [dim for dim in stn_data.dims if str(dim).lower() in _MERGED_STATION_DIMS]

        if actual_var is not None:
            var_dims = set(stn_data[actual_var].dims)
            matches = [dim for dim in candidate_dims if dim in var_dims]
            return matches[0] if matches else None

        for dim in candidate_dims:
            for var in stn_data.data_vars.values():
                if dim in var.dims and "time" in var.dims:
                    return dim
        return None

    def _merged_station_index(self, stn_data: xr.Dataset, station_dim: str, station_id: str) -> int | None:
        wanted = station_id_key(station_id)
        for name in _MERGED_STATION_ID_VARS:
            actual_name = get_xarray_key_case_insensitive(stn_data, name)
            if actual_name is None:
                continue
            values = stn_data[actual_name]
            if station_dim not in values.dims:
                continue
            index = _station_positions(stn_data, station_dim, actual_name).get(wanted)
            if index is not None:
                return index

        if station_dim in stn_data.coords:
            return _station_positions(stn_data, station_dim, station_dim).get(wanted)
        return None

    def save_station_data(self, data: xr.Dataset, station: pd.Series, datasource: str) -> None:
        data_to_save = None
        try:
            station = Convert_Type.convert_Frame(station)
            output_file = os.path.join(
                self.casedir,
                "data",
                f"stn_{self.ref_source}_{self.sim_source}",
                f"{self.item}_{datasource}_{station['ID']}_{station['use_syear']}_{station['use_eyear']}.nc",
            )

            # Rename variable back to original name if needed (for variable fallback scenarios)
            if "_original_varname" in data.attrs:
                original_varname = data.attrs["_original_varname"]
                current_varname = data.name if hasattr(data, "name") and data.name else None

                # Always rename if original_varname is different from current name
                if current_varname != original_varname:
                    logging.info(
                        f"Renaming variable '{current_varname}' back to '{original_varname}' before saving (station {station['ID']})"
                    )
                    if current_varname:
                        data_to_save = data.to_dataset(name=original_varname)
                    else:
                        data_to_save = data.to_dataset()
                        current_var_list = list(data_to_save.data_vars)
                        if current_var_list:
                            data_to_save = data_to_save.rename({current_var_list[0]: original_varname})
                    if "_original_varname" in data_to_save.attrs:
                        del data_to_save.attrs["_original_varname"]
                    _write_netcdf_atomic(data_to_save, output_file, compression=False)
                else:
                    if "_original_varname" in data.attrs:
                        del data.attrs["_original_varname"]
                    _write_netcdf_atomic(data, output_file, compression=False)
            else:
                _write_netcdf_atomic(data, output_file, compression=False)

            logging.debug(f"Saved station data to {output_file}")
            Path(output_file).with_suffix(".skip.txt").unlink(missing_ok=True)
        finally:
            if data_to_save is not None and hasattr(data_to_save, "close"):
                data_to_save.close()
            if hasattr(data, "close"):
                data.close()
