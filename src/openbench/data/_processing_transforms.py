"""Variable transforms, filters, time slicing, and unit conversion."""

from __future__ import annotations

import logging
import re
from typing import List, Tuple

import numpy as np
import pandas as pd
import xarray as xr

from openbench.data._processing_config import USE_NEW_FREQ_ALIASES
from openbench.data._processing_utils import performance_monitor
from openbench.data.field_metadata import FieldMetadata
from openbench.data.unit import UnitProcessing, warn_if_file_unit_differs
from openbench.util.names import get_mapping_key_case_insensitive, get_xarray_key_case_insensitive

ACCUMULATION_MODES = ("year", "day", "run")

_RATE_ACCUM_UNITS = frozenset({"mm hr-1", "mm h-1", "mm hour-1", "m hr-1", "j m-2 hr-1", "j m-2 h-1"})


def _infer_step_delta(time_coord) -> pd.Timedelta:
    """Infer positive median cadence from a time coordinate (fallback 1h)."""
    try:
        idx = time_coord.to_index()
        if len(idx) >= 2:
            diffs = pd.Series(idx).diff().dropna()
            pos = diffs[diffs > pd.Timedelta(0)]
            if not pos.empty:
                return pd.Timedelta(pos.median())
    except Exception:
        pass
    return pd.Timedelta(hours=1)


def _first_of_day_mask(time_values, step: pd.Timedelta):
    """Return boolean array marking the first accumulation step of each UTC day.

    ECMWF daily-reset totals label hour 01:00 UTC as the first hour of day D and
    00:00 UTC of day D+1 as the 24th hour of day D. Subtracting 1 second places
    both end-labeled (01:00..00:00) and midpoint-labeled (00:30..23:30) records
    inside the correct accumulation day.
    """
    from datetime import timedelta

    if isinstance(time_values, xr.DataArray):
        index = time_values.to_index()
    else:
        index = time_values
    if isinstance(index, xr.CFTimeIndex):
        sec_delta = timedelta(seconds=1)
        step_sec = step.total_seconds()
        return np.array(
            [
                ((t - sec_delta).hour * 3600 + (t - sec_delta).minute * 60 + (t - sec_delta).second) < step_sec
                for t in index
            ],
            dtype=bool,
        )
    shifted = pd.DatetimeIndex(index) - pd.Timedelta(seconds=1)
    day_key = shifted.floor("D")
    return np.asarray((shifted - day_key) < step, dtype=bool)


def _day_keys(time_coord):
    from datetime import timedelta

    index = time_coord.to_index()
    if isinstance(index, xr.CFTimeIndex):
        keys = [(t - timedelta(seconds=1)) for t in index]
        return xr.DataArray(
            np.array([(t.year, t.month, t.day) for t in keys], dtype="int64").dot([10000, 100, 1]),
            dims=time_coord.dims,
            coords={time_coord.name: time_coord},
        )
    shifted = time_coord - pd.Timedelta(seconds=1)
    return shifted.dt.floor("D")


def _nonnegative_increment(amount, item, unit):
    """Allow precipitation roundoff up to 1e-10 mm before converting amounts to rates."""
    if str(item).casefold() == "precipitation":
        key = str(unit).strip().lower()
        if key in {"m", "m hr-1"}:
            return amount.where(amount >= -1e-13).clip(min=0)
        if key in {"mm", "mm hr-1", "mm h-1", "mm hour-1", "kg m-2", "kg/m2", "kg/m^2"}:
            return amount.where(amount >= -1e-10).clip(min=0)
    return amount.where(amount >= 0)


def deaccumulate(
    data,
    mode: str,
    *,
    step_delta: pd.Timedelta | None = None,
    year_step: tuple[int, str] | None = None,
    item=None,
    unit=None,
):
    """Turn a running total into the amount added during each time step.

    ``mode="year"``: the total restarts on 1 January (e.g. CoLM ``f_sum_irrig``),
    so only the first native interval can use its total directly. Without a
    declared cadence, assume monthly labels. ``mode="day"``: the total restarts daily at 00:00 UTC
    (e.g. ERA5-Land hourly ``tp``/``ssrd``), so the first step of a day
    (e.g. 01:00 UTC) keeps its value while 00:00 UTC belongs to the prior day.
    ``mode="run"``: the total runs from the start of the simulation (e.g. WRF
    ``RAINNC`` or IFS ``tp``), so the first step is missing. A step that goes
    negative, from a restart or a bucket reset, is set to missing. Tiny
    precipitation roundoff is treated as zero.
    """
    if mode not in ACCUMULATION_MODES:
        raise ValueError(f"Unknown accumulation mode {mode!r}; expected one of {ACCUMULATION_MODES}")
    if isinstance(data, xr.Dataset):
        out = data.copy()
        for name in data.data_vars:
            if "time" in data[name].dims:
                out[name] = deaccumulate(
                    data[name], mode, step_delta=step_delta, year_step=year_step, item=item, unit=unit
                )
        return out

    time = data["time"]
    step = data - data.shift(time=1)
    if mode == "year":
        year = time.dt.year
        new_year = year != year.shift(time=1)
        if year_step and time.size:
            from openbench.data.time_position import _step

            index = data.indexes["time"]
            valid = np.zeros(time.size, dtype=bool)
            if time.size > 1:
                valid[1:] = _adjacent_steps(index, year_step)
            # A gap across January 1 is harmless only for the first interval of the new year.
            for i in np.flatnonzero(new_year.values):
                stamp = index[i]
                start = stamp.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
                valid[i] = stamp < _step(start, *year_step)
            step = xr.where(new_year, data, step)
            if not valid.all():
                step = step.where(xr.DataArray(valid, dims="time"))
        else:
            step = xr.where(new_year, data.where(time.dt.month == 1), step)
    elif mode == "day":
        # A single sample or a gap cannot establish the native reset interval.
        delta = step_delta if step_delta is not None else _infer_step_delta(time)
        day_key = _day_keys(time)
        new_day = day_key != day_key.shift(time=1)
        first_of_day = xr.DataArray(_first_of_day_mask(time, delta), dims=("time",), coords={"time": time})
        step = xr.where(new_day, data.where(first_of_day), step)
    step = _nonnegative_increment(step, item or data.name, unit or data.attrs.get("units"))
    step.name = data.name
    step.attrs = dict(data.attrs)
    return step.transpose(*data.dims)


def _adjacent_steps(index, step):
    """Month lengths vary, so compare calendar periods instead of elapsed days."""
    n, unit = step
    if unit in {"ME", "YE"}:
        periods = index.year if unit == "YE" else index.year * 12 + index.month
        return periods[1:] - periods[:-1] == n
    return index[1:] - index[:-1] == pd.Timedelta(n, unit=unit)


def running_amounts(data, item, tim_res, unit, *, seed=None, raw_index=None, mode: str = "run"):
    """Difference adjacent native observations before time rounding or aggregation."""
    from openbench.data.time_utils import _parse_time_res

    if mode not in {"run", "day"}:
        raise ValueError(f"running_amounts supports 'run' or 'day', got {mode!r}")
    step = _parse_time_res(tim_res)
    unit_lower = str(unit).strip().lower()
    rate = unit_lower in _RATE_ACCUM_UNITS
    if not step or step[0] <= 0 or (rate and step[1] not in {"h", "D", "W"}):
        raise ValueError(f"Running total needs a supported output interval, got {tim_res!r}")
    if not data.sizes.get("time"):
        return data
    if mode == "day" and step[1] in {"ME", "YE"}:
        raise ValueError(f"Daily-reset accumulation requires a sub-monthly cadence, got {tim_res!r}")
    step_delta = pd.Timedelta(*step) if step[1] not in {"ME", "YE"} else None
    if seed is not None:
        if set(seed.dims) != set(data.dims):
            raise ValueError("Running total dimensions differ across the year boundary")
        # Only the predecessor's value participates; preserve current-year metadata.
        raw = data.drop_vars(["_ob_interval_start", "_ob_interval_midpoint"], errors="ignore")
        joined = xr.concat([seed, raw], dim="time", join="exact")
        joined.attrs = dict(data.attrs)
        amounts = deaccumulate(joined, mode, step_delta=step_delta, item=item, unit=unit)
        amounts = amounts.isel(time=slice(1, None)).assign_coords(time=data.time)
        valid = _adjacent_steps(joined.indexes["time"], step)
        if mode == "day":
            valid = valid | _first_of_day_mask(data.indexes["time"], step_delta)
    else:
        index = data.indexes["time"] if raw_index is None else raw_index
        if mode == "day" and raw_index is not None:
            # Midnight resets follow the source clock, before interval and time zone shifts.
            amounts = deaccumulate(data.assign_coords(time=index), mode, step_delta=step_delta, item=item, unit=unit)
            amounts = amounts.assign_coords(time=data.time)
        else:
            amounts = deaccumulate(data, mode, step_delta=step_delta, item=item, unit=unit)
        valid = np.r_[False, _adjacent_steps(index, step)]
        if mode == "day":
            valid = valid | _first_of_day_mask(index, step_delta)
    amounts = amounts.where(xr.DataArray(valid, dims="time"))
    if rate:
        amounts = (amounts / (step_delta / pd.Timedelta(hours=1))).assign_attrs({**data.attrs, "units": unit})
    return amounts


def _is_date_only_str(value: str) -> bool:
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value).strip()))


def effective_date_bounds(
    syear: int, eyear: int, date_range, *, monthly: bool = False
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """Intersect [syear, eyear] calendar years with an optional project date_range."""
    year_start = pd.Timestamp(f"{int(syear):04d}-01-01 00:00:00")
    year_end = pd.Timestamp(f"{int(eyear):04d}-12-31 23:59:59.999999")
    if not date_range or len(date_range) != 2:
        return year_start, year_end
    raw_start, raw_end = str(date_range[0]).strip(), str(date_range[1]).strip()
    start_ts = pd.Timestamp(raw_start)
    end_ts = pd.Timestamp(raw_end)
    if start_ts.tzinfo is not None:
        start_ts = start_ts.tz_convert("UTC").tz_localize(None)
    if end_ts.tzinfo is not None:
        end_ts = end_ts.tz_convert("UTC").tz_localize(None)
    if _is_date_only_str(raw_end):
        end_ts += pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    elif end_ts > start_ts and end_ts.day == 1 and end_ts == end_ts.normalize():
        # Resolve exclusive boundaries before intersecting with individual years.
        end_ts -= pd.Timedelta(microseconds=1)
    if monthly:
        start_ts = start_ts.normalize().replace(day=1)
        end_ts = end_ts.normalize().replace(day=1) + pd.DateOffset(months=1) - pd.Timedelta(microseconds=1)
    eff_start = max(year_start, start_ts)
    eff_end = min(year_end, end_ts)
    if eff_start > eff_end:
        return None, None
    return eff_start, eff_end


def _calendar_bounds(time_index, start_ts, end_ts, *, monthly=False):
    """Use the native calendar when clipping a project window or locating its source years."""
    if not isinstance(time_index, xr.CFTimeIndex) or not len(time_index):
        return start_ts, end_ts
    cf_cls = type(time_index[0])
    if monthly:
        # A full Gregorian February can end before the native month's last day.
        following = end_ts.replace(day=1) + pd.DateOffset(months=1)
        return cf_cls(start_ts.year, start_ts.month, 1), cf_cls(following.year, following.month, 1) - pd.Timedelta(
            microseconds=1
        )

    def _to_cftime_bound(ts: pd.Timestamp, *, is_end: bool):
        try:
            return cf_cls(ts.year, ts.month, ts.day, ts.hour, ts.minute, ts.second, ts.microsecond)
        except ValueError:
            if is_end:
                day = ts.day - 1
                while day >= 1:
                    try:
                        return cf_cls(ts.year, ts.month, day, 23, 59, 59, 999999)
                    except ValueError:
                        day -= 1
            else:
                nxt = ts.replace(day=1) + pd.DateOffset(months=1)
                return cf_cls(nxt.year, nxt.month, 1, 0, 0, 0, 0)
            raise

    return _to_cftime_bound(start_ts, is_end=False), _to_cftime_bound(end_ts, is_end=True)


def monthly_date_bounds(syear: int, eyear: int, date_range) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """Expand ``date_range`` to full calendar months (respecting half-open midnight ends) and intersect with years."""
    return effective_date_bounds(syear, eyear, date_range, monthly=True)


class ProcessingTransformMixin:
    sim_source: str
    ref_source: str

    def _accumulation_mode(self, datasource: str) -> str:
        """Accumulation mode of the current item for a datasource ('' when the data are not running totals)."""
        # Config sections key per-variable fields by the source name (like fallbacks).
        source_key = getattr(self, f"{datasource}_source", None)
        mode = getattr(self, f"{source_key}_accumulated", "") if source_key else ""
        if str(mode).strip().lower() == "none":
            return ""
        if not mode:
            from openbench.data.registry.manager import get_registry

            item = getattr(self, "item", "")
            if item and source_key:
                source_name = getattr(self, f"{source_key}_model", source_key)
                mgr = get_registry()
                for profile in (mgr.get_model(source_name), mgr.get_reference(source_name)):
                    key = get_mapping_key_case_insensitive(profile.variables, item) if profile else None
                    if key is not None:
                        mode = getattr(profile.variables[key], "accumulated", None) or ""
                        break
        return str(mode).strip().lower()

    def _deaccumulate_if_configured(self, ds, datasource: str, *, tim_res=None):
        """Convert running totals to per-step amounts before resampling and unit conversion."""
        mode = self._accumulation_mode(datasource)
        if not mode:
            return ds
        logging.info("De-accumulating %s %s (accumulated: %s)", datasource, getattr(self, "item", ""), mode)
        step = None
        if mode == "year":
            from openbench.data.time_utils import _parse_time_res

            step = _parse_time_res(tim_res or getattr(self, f"{datasource}_tim_res", None))
        return deaccumulate(
            ds,
            mode,
            year_step=step,
            item=getattr(self, "item", None),
            unit=getattr(self, f"{datasource}_varunit", None),
        )

    def _reduce_patch_dimension(self, data, source_ds=None):
        """Collapse CABLE-style patch output to grid cells when patch fractions exist."""
        patch_dims = [dim for dim in getattr(data, "dims", ()) if str(dim).lower() == "patch"]
        if not patch_dims:
            return data

        patch_dim = patch_dims[0]
        if getattr(data, "sizes", {}).get(patch_dim) == 1:
            return data.squeeze(patch_dim, drop=True)

        if source_ds is not None:
            patchfrac_name = get_xarray_key_case_insensitive(source_ds, "patchfrac")
            if patchfrac_name is not None and patch_dim in source_ds[patchfrac_name].dims:
                return data.weighted(source_ds[patchfrac_name].fillna(0)).mean(patch_dim)

        logging.warning("Leaving unreduced patch dimension because patchfrac is missing")
        return data

    @staticmethod
    def _normalize_longitude_axis(ds: xr.Dataset) -> xr.Dataset:
        """Normalize 1-D longitude coordinates and remove duplicate seam cells."""
        if "lon" not in ds.coords or ds["lon"].dims != ("lon",):
            return ds

        lon = ds["lon"]
        lon_vals = lon.values
        if lon_vals.size == 0:
            return ds

        normalized = ((lon_vals + 180) % 360) - 180 if np.nanmax(lon_vals) > 180 else lon_vals
        attrs = dict(lon.attrs)
        ds = ds.assign_coords(lon=xr.DataArray(normalized, dims=lon.dims, attrs=attrs))
        # Even an identity sort copies every eager field indexed by longitude.
        if not np.all(normalized[1:] > normalized[:-1]):
            ds = ds.sortby("lon")
            sorted_lon = np.asarray(ds["lon"].values)
            _, unique_indices = np.unique(sorted_lon, return_index=True)
            if len(unique_indices) != len(sorted_lon):
                logging.warning("Duplicate longitude coordinates after normalization; keeping first seam cell")
                ds = ds.isel(lon=np.sort(unique_indices))

        if "valid_min" in ds["lon"].attrs:
            ds["lon"].attrs["valid_min"] = -180.0
        if "valid_max" in ds["lon"].attrs:
            ds["lon"].attrs["valid_max"] = 180.0
        return ds

    def _try_compute_from_profile(self, source_name: str, ds, datasource: str, *, fallback_var: str | None = None):
        """Try to compute a derived variable using a compute expression.

        Checks model profiles first, then reference datasets.
        Returns computed DataArray, or None if no compute expression applies.
        """
        from openbench.data.registry.manager import get_registry

        mgr = get_registry()
        item = getattr(self, "item", "")
        if not item:
            return None

        # Inline namelist compute wins over catalog profiles. Config sections key
        # it by the source name (like fallbacks), not by "ref"/"sim".
        source_key = getattr(self, f"{datasource}_source", "")
        compute_expr = getattr(self, f"{datasource}_compute", "") or (
            getattr(self, f"{source_key}_compute", "") if source_key else ""
        )
        compute_unit = getattr(self, f"{datasource}_varunit", "")

        # Check model profile first, then reference dataset.
        var_mapping = None
        if not compute_expr:
            profile = mgr.get_model(source_name)
            profile_key = get_mapping_key_case_insensitive(profile.variables, item) if profile else None
            if profile and profile_key is not None and profile.variables[profile_key].compute:
                var_mapping = profile.variables[profile_key]

        if not compute_expr and var_mapping is None:
            ref = mgr.get_reference(source_name)
            ref_key = get_mapping_key_case_insensitive(ref.variables, item) if ref else None
            if ref and ref_key is not None and ref.variables[ref_key].compute:
                var_mapping = ref.variables[ref_key]

        if var_mapping is not None:
            compute_expr = var_mapping.compute
            compute_unit = var_mapping.varunit
        if not compute_expr:
            return None

        from openbench.data.compute import compute_dependency_names, compute_inputs_known, execute_compute

        # Skip the compute only when its inputs are known: a step that does not
        # parse, or a computed key such as ds[key], may read the fallback.
        if (
            fallback_var is not None
            and compute_inputs_known(compute_expr)
            and fallback_var.casefold() not in {name.casefold() for name in compute_dependency_names(compute_expr)}
        ):
            return None

        logging.info("Computing %s via compute expression", item)

        result = execute_compute(ds, compute_expr, item)

        if hasattr(result, "name"):
            result.name = item
        if compute_unit and isinstance(result, xr.DataArray):
            # Arithmetic can inherit the first operand's units in xarray.
            result = result.assign_attrs(units=compute_unit)
        result = self._reduce_patch_dimension(result, ds)

        setattr(self, f"{datasource}_varname", [item])
        setattr(self, f"{datasource}_varunit", compute_unit)
        # The expression already produced the target quantity and units.
        self.__dict__.pop(f"_fb_convert_{datasource}", None)

        return result

    def apply_custom_filter(self, datasource: str, ds: xr.Dataset, varname: List) -> xr.Dataset:
        if datasource == "stat":
            if not varname or len(varname) == 0:
                raise ValueError("Variable name list cannot be empty for station data")

            actual_var = get_xarray_key_case_insensitive(ds, varname[0])
            if actual_var is None:
                available_vars = list(ds.data_vars) + list(ds.coords)
                raise KeyError(f"Variable '{varname[0]}' not found in station dataset. Available: {available_vars}")

            return ds[actual_var]
        else:
            source_key = self.sim_source if datasource == "sim" else self.ref_source
            try:
                source_name = getattr(self, f"{source_key}_model")
            except AttributeError:
                source_name = source_key

            # Priority 1: compute expression from catalog YAML (model or reference)
            computed = self._try_compute_from_profile(source_name, ds, datasource)
            if computed is not None:
                return computed

            # A matched filter is a required transformation. Only an absent
            # filter allows direct extraction of the raw field.
            try:
                from openbench.data.custom import variable_filter

                _, filter_func = variable_filter(source_name)
                if filter_func:
                    logging.info("Applying filter for %s", source_name)
                    result = filter_func(self, ds)
                    filtered = result[1] if isinstance(result, tuple) else result
                    if isinstance(filtered, xr.Dataset):
                        names = getattr(self, f"{datasource}_varname")
                        name = names[0] if isinstance(names, list) else names
                        actual = get_xarray_key_case_insensitive(filtered, name)
                        if actual is None:
                            raise KeyError(f"Filter output lacks {name!r}")
                        return self._reduce_patch_dimension(filtered[actual], filtered)
                    if filtered is None:
                        raise ValueError("Filter returned no data")
                    return self._reduce_patch_dimension(filtered, ds)
            except Exception as exc:
                raise RuntimeError(f"Custom filter failed for {source_name}: {exc}") from exc

            # Priority 3: direct extraction
            current_varname = getattr(self, f"{datasource}_varname")
            var_to_extract = current_varname[0] if isinstance(current_varname, list) else current_varname
            actual_extract = get_xarray_key_case_insensitive(ds, var_to_extract)
            if actual_extract is not None:
                return self._reduce_patch_dimension(ds[actual_extract], ds)

            raise KeyError(f"Variable '{var_to_extract}' not found in dataset")

    def _is_monthly_dataset(self, ds: xr.Dataset, time_index) -> bool:
        if time_index is not None and len(time_index) >= 2:
            try:
                if isinstance(time_index, xr.CFTimeIndex):
                    diffs = [(time_index[i + 1] - time_index[i]).days for i in range(len(time_index) - 1)]
                    return all(27 <= d <= 32 for d in diffs)
                diffs = pd.Series(time_index).diff().dropna() / pd.Timedelta(days=1)
                return bool((diffs >= 27.0).all() and (diffs <= 32.0).all())
            except Exception:
                return False
        if time_index is not None and len(time_index) == 1:
            for attr in ("compare_tim_res", "sim_tim_res", "ref_tim_res"):
                val = str(getattr(self, attr, "") or "").strip().lower()
                if val in {"m", "mon", "month", "monthly", "1m", "1me", "me"}:
                    return True
            if (
                isinstance(ds, xr.Dataset)
                and "time_bnds" in ds
                and ds["time_bnds"].ndim == 2
                and ds["time_bnds"].shape[1] == 2
            ):
                try:
                    b0, b1 = ds["time_bnds"].values[0]
                    span_days = (pd.Timestamp(b1) - pd.Timestamp(b0)) / pd.Timedelta(days=1)
                    return span_days >= 27.0
                except Exception:
                    return False
        return False

    @performance_monitor
    def select_timerange(
        self, ds: xr.Dataset, syear: int, eyear: int, native_tim_res=None, datasource=None
    ) -> xr.Dataset:
        if eyear < syear:
            logging.error(f"Error: Invalid time range (syear={syear}, eyear={eyear})")
            raise ValueError(f"Invalid time range: eyear ({eyear}) must be >= syear ({syear})")
        date_range = getattr(self, "date_range", None)
        if date_range and len(date_range) == 2:
            from openbench.data.time_utils import _parse_time_res

            start_ts, end_ts = effective_date_bounds(syear, eyear, date_range)
            if start_ts is None or end_ts is None or start_ts > end_ts:
                return ds.isel(time=slice(0, 0)) if "time" in ds.dims else ds
            time_index = ds.indexes.get("time") if "time" in ds.dims else None
            # A single daily sample is still daily even if the comparison is monthly.
            native = _parse_time_res(native_tim_res)
            if native and native[1] in {"ME", "YE"} and datasource is not None:
                from openbench.data.time_position import get_time_position

                # Differencing two counter readings turns point labels into interval amounts.
                position = get_time_position(self, datasource, ds, native_tim_res)
                if position == "instant" and not self._accumulation_mode(datasource):
                    return ds.sel(time=slice(*_calendar_bounds(time_index, start_ts, end_ts)))
            if native and native[1] == "YE":
                return ds.sel(time=slice(str(start_ts.year), str(end_ts.year)))
            monthly = native[1] == "ME" if native else self._is_monthly_dataset(ds, time_index)
            if monthly:
                start_ts, end_ts = monthly_date_bounds(syear, eyear, date_range)
                if start_ts is None or end_ts is None or start_ts > end_ts:
                    return ds.isel(time=slice(0, 0))
            start_ts, end_ts = _calendar_bounds(time_index, start_ts, end_ts, monthly=monthly)
            return ds.sel(time=slice(start_ts, end_ts))
        return ds.sel(time=slice(str(syear), str(eyear)))

    @performance_monitor
    def resample_data(self, dfx1: xr.Dataset, tim_res: str, startx: int, endx: int) -> xr.Dataset:
        tim_res_lower = str(tim_res).strip().lower()
        if tim_res_lower in ["climatology-year", "climatology-month"]:
            logging.debug(f"resample_data: Climatology mode detected ({tim_res}), returning data unchanged")
            return dfx1

        match = re.match(r"(\d+)\s*([a-zA-Z]+)", tim_res)
        if not match:
            logging.error("Invalid time resolution format. Use '3month', '6hr', etc.")
            raise ValueError("Invalid time resolution format. Use '3month', '6hr', etc.")

        value, unit = match.groups()
        value = int(value)

        if USE_NEW_FREQ_ALIASES:
            freq_map = {"month": "ME", "day": "D", "hour": "h", "year": "YE", "week": "W"}
        else:
            freq_map = {"month": "M", "day": "D", "hour": "H", "year": "Y", "week": "W"}

        freq = freq_map.get(unit.lower())
        if not freq:
            logging.error(f"Unsupported time unit: {unit}")
            raise ValueError(f"Unsupported time unit: {unit}")

        freq_str = f"{value}{freq}"
        time_index = pd.date_range(start=f"{startx}-01-01T00:00:00", end=f"{endx}-12-31T23:59:59", freq=freq_str)
        ds = xr.Dataset({"data": ("time", np.nan * np.ones(len(time_index)))}, coords={"time": time_index})
        orig_ds_reindexed = dfx1.reindex(time=ds.time)
        return xr.merge([ds, orig_ds_reindexed]).drop_vars("data")

    @performance_monitor
    def process_units(self, ds: xr.Dataset, varunit: str, datasource: str | None = None) -> Tuple[xr.Dataset, str]:
        try:
            # Keep xarray objects intact where possible so calendar-aware unit
            # conversions can use coordinates such as ``time``.
            if isinstance(ds, xr.Dataset):
                # 如果是数据集，获取第一个变量的数据
                data_vars_list = list(ds.data_vars)
                if not data_vars_list:
                    logging.error("Dataset has no data variables")
                    raise ValueError("Dataset must contain at least one data variable")
                var_name = data_vars_list[0]
                data_array = ds[var_name]
            elif isinstance(ds, xr.DataArray):
                # 如果是数据数组，保留坐标
                data_array = ds
            else:
                # 如果已经是numpy数组，直接使用
                data_array = ds

            item = getattr(self, "item", None)
            source = getattr(self, f"{datasource}_source", None) or datasource or "data"
            if isinstance(data_array, xr.DataArray):
                warn_if_file_unit_differs(FieldMetadata(data_array).units, varunit, item, source)

            # 进行单位转换
            unit_key = UnitProcessing.lookup_key(varunit, item)
            converted_data, new_unit = UnitProcessing.convert_unit(data_array, unit_key)
            # 创建新的数据集或更新现有数据集
            if isinstance(ds, xr.Dataset):
                # Assign through xarray objects rather than mutating .values,
                # which is unreliable for dask-backed or read-only arrays.
                ds = ds.copy()
                if isinstance(converted_data, xr.DataArray):
                    ds[var_name] = converted_data
                else:
                    ds[var_name] = ds[var_name].copy(data=converted_data)
                ds[var_name].attrs["units"] = new_unit
            elif isinstance(ds, xr.DataArray):
                if isinstance(converted_data, xr.DataArray):
                    name = ds.name
                    ds = converted_data.copy()
                    # Calendar-aware conversions (mm month-1, mm year-1) divide
                    # by a time-derived array, which makes xarray drop the name.
                    ds.name = name
                else:
                    ds = ds.copy(data=converted_data)

            # 更新单位属性
            ds.attrs["units"] = new_unit
            logging.debug(f"Converted unit from {varunit} to {new_unit}")

            return ds, new_unit

        except ValueError as e:
            logging.warning(f"Warning: {str(e)}. Attempting specific conversion.")
            # 不要直接退出，而是返回原始数据
            return ds, varunit
        except Exception as e:
            logging.error(f"Error in unit conversion: {str(e)}")
            # 返回原始数据
            return ds, varunit
