"""Time-coordinate validation helpers for dataset processing."""

from __future__ import annotations

from collections.abc import Callable
import logging
import re

import pandas as pd
import xarray as xr

from openbench.data.time_utils import (
    CDO_ABSOLUTE_DAY_UNITS,
    CDO_ABSOLUTE_YEAR_UNITS,
    _parse_time_res,
    decode_nonstandard_time,
    normalize_cftime_axis,
)
from openbench.util.groupby import without_flox


logger = logging.getLogger(__name__)
_TEMPORAL_RESOLUTION_ATTR = "_openbench_temporal_resolution"
_NOMINAL_MONTH_DAYS = 365.25 / 12


def _resample(data: xr.Dataset | xr.DataArray, freq: str, how: str) -> xr.Dataset | xr.DataArray:
    """``data.resample(time=freq)`` reduced with ``how`` ("mean" or "sum")."""
    if data.sizes.get("time") == 0:
        return data
    relabeled = _relabel_single_value_periods(data, freq, how)
    if relabeled is not None:
        return relabeled
    with without_flox():
        grouped = data.resample(time=freq)
        return grouped.sum(min_count=1) if how == "sum" else grouped.mean()


def _relabel_single_value_periods(data: xr.Dataset | xr.DataArray, freq: str, how: str):
    """Resample result when every period holds exactly one time step, else None.

    Same-frequency inputs (e.g. daily to daily) only need the period labels;
    reducing one value per group cost about a third of a year's regridding.
    The probe supplies dtype, attributes and encodings. A lone NaN stays
    missing for both sums and means. Gaps, repeated periods, unsorted time, coordinates along
    time or variables without a numeric time axis take the regular path.
    """
    if "time" not in data.dims or data.sizes["time"] < 2:
        return None
    index = data.indexes.get("time")
    if index is None or not index.is_monotonic_increasing:
        return None
    variables = dict(data.data_vars) if isinstance(data, xr.Dataset) else {data.name: data}
    if any("time" not in var.dims or var.dtype.kind not in "biuf" for var in variables.values()):
        return None
    if any(name != "time" and "time" in coord.dims for name, coord in data.coords.items()):
        return None
    # xarray groups DatetimeIndex values with pandas. Count the bins there
    # instead of reducing one xarray object per day for every station.
    counts = None
    if isinstance(index, pd.DatetimeIndex):
        try:
            counts = pd.Series(1, index=index, dtype="int8").resample(freq).size()
        except ValueError:
            # Older pandas versions need xarray's frequency alias translation.
            pass
    with without_flox():
        if counts is None:
            counts = data["time"].resample(time=freq).count().to_series()
        if len(counts) != len(index) or not (counts == 1).all():
            return None
        grouped = data.isel(time=slice(0, 2)).resample(time=freq)
        probe = grouped.sum(min_count=1) if how == "sum" else grouped.mean()
    result = data.assign_coords(time=counts.index)
    result["time"].attrs = dict(probe["time"].attrs)
    result["time"].encoding = dict(probe["time"].encoding)
    if isinstance(result, xr.Dataset):
        for name in variables:
            result[name] = result[name].transpose(*probe[name].dims).astype(probe[name].dtype, copy=False)
            result[name].attrs = dict(probe[name].attrs)
            result[name].encoding = dict(probe[name].encoding)
    else:
        result = result.astype(probe.dtype, copy=False)
        result.encoding = dict(probe.encoding)
    result.attrs = dict(probe.attrs)
    return result


class TimeCoreMixin:
    """Split temporal processing helpers."""

    compare_tim_res: str
    coordinate_map: dict[str, str]
    _normalize_longitude_axis: Callable[[xr.Dataset], xr.Dataset]
    _is_climatology_frequency_value: Callable[[str], bool]
    validate_year: Callable[..., int]
    make_time_integrity: Callable[..., xr.Dataset]

    @staticmethod
    def _frequency_rank(freq: str) -> float | None:
        """Compare cadences in days, using nominal widths for calendar periods."""
        cadence = _parse_time_res(freq)
        if cadence is None:
            return None
        multiple, unit = cadence
        return (
            multiple / 24 if unit == "h" else multiple * {"D": 1, "W": 7, "ME": _NOMINAL_MONTH_DAYS, "YE": 365.25}[unit]
        )

    @classmethod
    def _infer_time_rank(cls, data: xr.Dataset | xr.DataArray, native_freq=None) -> float | None:
        """Infer source temporal coarseness from its time coordinate."""
        if "time" not in getattr(data, "coords", {}):
            return None
        declared = cls._frequency_rank(data.time.attrs.get(_TEMPORAL_RESOLUTION_ATTR, "") or native_freq)
        if declared is not None:
            return declared
        index_freq = getattr(data.indexes.get("time"), "freqstr", None)
        if index_freq:
            rank = cls._frequency_rank(index_freq.split("-")[0])
            if rank is not None:
                return rank
        try:
            times = pd.to_datetime(data["time"].values)
        except Exception:
            return None
        if len(times) < 2:
            return None
        times = times.sort_values()
        deltas = pd.Series(times).diff().dropna()
        if deltas.empty:
            return None
        median_days = deltas.median() / pd.Timedelta(days=1)
        if median_days >= 28:
            # Fixed 30/365-day series can advance by the same number of
            # calendar months at every step. Check the anchor as well.
            anchored = (
                times.is_month_end.all()
                or times.is_month_start.all()
                or (times.day.nunique() == 1 and deltas.nunique() > 1)
            )
            if anchored:
                months = times.to_period("M").asi8
                stride = months[1] - months[0]
                if stride > 0 and (months[1:] - months[:-1] == stride).all():
                    return stride * _NOMINAL_MONTH_DAYS
        if 1 < median_days <= 1.5:
            return 1
        return median_days

    def _guard_against_temporal_upsampling(
        self, data: xr.Dataset | xr.DataArray, target_freq: str, context: str, native_freq=None
    ) -> None:
        """Reject coarse→fine resampling that would make repeated/empty pseudo-samples."""
        source_rank = self._infer_time_rank(data, native_freq)
        target_rank = self._frequency_rank(target_freq)
        if source_rank is not None and target_rank is not None and target_rank < source_rank:
            raise ValueError(
                f"{context}: refusing to upsample source time resolution to {target_freq!r}; "
                "choose a comparison time resolution no finer than the input data"
            )

    def _resample_to_compare_resolution(self, data: xr.Dataset | xr.DataArray, context: str, native_freq=None):
        if data.sizes.get("time") == 0:
            return data
        target_freq = str(self.compare_tim_res)
        if "time" in getattr(data, "coords", {}):
            completed_freq = str(data["time"].attrs.get(_TEMPORAL_RESOLUTION_ATTR, ""))
            if completed_freq == target_freq:
                logger.debug("%s: temporal resolution already %s; skipping resample", context, target_freq)
                return data

        # Same-frequency inputs are still resampled: resample() puts both sides on
        # the same period anchor (e.g. month-end), which grid evaluation relies on
        # for exact timestamp alignment.
        self._guard_against_temporal_upsampling(data, self.compare_tim_res, context, native_freq)
        item = re.sub(r"[\s-]+", "_", str(getattr(self, "item", "") or "").lower())
        if item in {"diurnal_min_temperature", "diurnal_max_temperature"}:
            if (self._frequency_rank(target_freq) or 1) < 1:
                raise ValueError("Diurnal temperature extremes require a daily or coarser comparison")
            if (self._infer_time_rank(data, native_freq) or 1) < 1:
                with without_flox():
                    days = data.resample(time="1D")
                    data = days.min() if item == "diurnal_min_temperature" else days.max()
        units = str(getattr(data, "attrs", {}).get("units", "") or "").lower().strip()
        if isinstance(data, xr.Dataset) and not units:
            data_units = {
                str(var.attrs.get("units", "")).lower().strip()
                for var in data.data_vars.values()
                if var.attrs.get("units")
            }
            units = next(iter(data_units)) if len(data_units) == 1 else ""

        units = re.sub(r"\s+", " ", units.translate(str.maketrans("−⁻²", "--2")))

        accumulation_items = {
            "p",
            "pr",
            "prcp",
            "precip",
            "precipitation",
            "rain",
            "rainfall",
            "runoff",
            "snowfall",
            "streamflow",
            "subsurface_runoff",
            "surface_runoff",
            "total_irrigation_amount",
            "total_precipitation",
            "total_runoff",
            "tot_precip",
        }
        state_items = {
            "dam_storage",
            "dam_water_storage",
            "depth_of_surface_water",
            "lake_water_level",
            "lake_water_volume",
            "river_water_level",
            "root_zone_soil_moisture",
            "snow_depth",
            "snow_water_equivalent",
            "soil_moisture",
            "soil_moisture_lev2",
            "surface_soil_moisture",
            "terrestrial_water_storage_change",
            "total_water_storage",
            "water_storage_in_aquifer",
            "water_table_depth",
        }
        accumulation_units = {"mm", "kg m-2", "kg/m2", "kg m**-2"}
        if item in accumulation_items and units in accumulation_units:
            logger.info("Resampling accumulated %s with sum over %s", item, self.compare_tim_res)
            result = _resample(data, self.compare_tim_res, "sum")
            result["time"].attrs[_TEMPORAL_RESOLUTION_ATTR] = target_freq
            return result
        if units in accumulation_units and item not in accumulation_items | state_items:
            raise ValueError(
                f"{context}: units {units!r} are ambiguous for item {item!r}; use a canonical "
                "accumulation/state item name or an explicit rate unit"
            )
        result = _resample(data, self.compare_tim_res, "mean")
        result["time"].attrs[_TEMPORAL_RESOLUTION_ATTR] = target_freq
        return result

    def check_coordinate(self, ds: xr.Dataset) -> xr.Dataset:
        from openbench.data.coordinates import normalize_ecmwf_cds_coords, normalize_horizontal

        ds = normalize_ecmwf_cds_coords(ds)
        ds = normalize_horizontal(ds)
        # Rename both coordinates and dimensions (e.g., WRF south_north → lat).
        # Prefer dimension coordinates when several CABLE-style names point to
        # the same target (x + longitude → lon, y + latitude → lat).
        rename_map = {}
        planned_targets = set(ds.coords) | set(ds.dims)

        for name in ds.dims:
            target = self.coordinate_map.get(name)
            if target and target not in planned_targets:
                rename_map[name] = target
                planned_targets.add(target)

        for name in ds.coords:
            target = self.coordinate_map.get(name)
            if target and target not in planned_targets:
                rename_map[name] = target
                planned_targets.add(target)
        if rename_map:
            ds = ds.rename(rename_map)
        return self._normalize_longitude_axis(ds)

    def check_time(
        self, ds: xr.Dataset, syear: int, eyear: int, tim_res: str, *, clip_years: bool = False
    ) -> xr.Dataset:
        syear = self.validate_year(syear, default=1990)
        eyear = self.validate_year(eyear, default=2020)
        tim_res_lower = str(tim_res or "").strip().lower()

        if "time" not in ds.coords:
            if tim_res_lower == "climatology-year":
                return ds.expand_dims(time=[pd.Timestamp(f"{syear}-01-01")])
            if tim_res_lower == "climatology-month":
                raise ValueError("Monthly climatology requires a time coordinate with 12 monthly values")
            raise ValueError("Non-climatology data must include a 'time' coordinate; refusing to broadcast static data")

        time = ds["time"]
        if time.attrs.get("units") in {CDO_ABSOLUTE_DAY_UNITS, CDO_ABSOLUTE_YEAR_UNITS}:
            ds = decode_nonstandard_time(ds)

        if not hasattr(ds["time"], "dt"):
            try:
                ds["time"] = pd.to_datetime(ds["time"])
            except (ValueError, TypeError, AttributeError):
                time_index = pd.date_range(start=f"{syear}-01-01T00:00:00", end=f"{eyear}-12-31T23:59:59", freq=tim_res)
                if "time" not in ds.dims:
                    raise ValueError("Cannot repair an unparseable time coordinate without a time dimension")
                if ds.sizes["time"] != len(time_index):
                    raise ValueError(
                        "Cannot repair unparseable time coordinate: "
                        f"data has {ds.sizes['time']} time steps but expected {len(time_index)} for {tim_res}"
                    )
                return ds.assign_coords(time=time_index)

        if clip_years and "time" in ds.indexes:
            years = ds.time.dt.year
            ds = ds.isel(time=(years >= syear) & (years <= eyear))

        if ds["time"].to_index().has_duplicates:
            if getattr(self, "time_alignment", "intersection") == "strict":
                raise ValueError("strict time alignment requires unique time values; duplicate timestamps found")
            logging.warning("Warning: Duplicate time values found. Removing duplicates...")
            from openbench.data._processing_time_integrity import coalesce_duplicate_times

            ds = coalesce_duplicate_times(ds)

        ds = ds.sortby("time")
        var_name = ds.name if isinstance(ds, xr.DataArray) else next(iter(ds.data_vars), None)
        try:
            result = ds.transpose("time", "lat", "lon")
        except (ValueError, KeyError):
            try:
                result = ds.transpose("time", "lon", "lat")
            except (ValueError, KeyError):
                result = ds.squeeze(
                    [dim for dim, size in ds.sizes.items() if dim not in {"time", "_station_point"} and size == 1]
                )
        if isinstance(result, xr.Dataset) and var_name and var_name in result:
            return result[var_name]
        elif isinstance(result, xr.Dataset):
            return next(iter(result.data_vars.values()))
        return result

    def _validate_strict_time_coverage(
        self, ds: xr.Dataset | xr.DataArray, syear: int, eyear: int, tim_res: str, *, instant: bool = False
    ) -> None:
        """Strict mode rejects missing/extra timestamps before NaN reindexing can hide them."""
        if getattr(self, "time_alignment", "intersection") != "strict" or "time" not in ds.coords:
            return
        text = str(tim_res or "").strip().lower()
        match = re.match(r"(\d*)\s*([a-zA-Z]+)", text)
        multiple = int(match.group(1) or 1) if match else 1
        unit = match.group(2).lower() if match else text
        date_range = getattr(self, "date_range", None)
        windowed = bool(date_range and len(date_range) == 2)
        if windowed:
            from openbench.data._processing_transforms import effective_date_bounds

            eff_start, eff_end = effective_date_bounds(
                syear, eyear, date_range, monthly=unit in {"m", "me", "mon", "month", "monthly"}
            )
            if eff_start is None or eff_end is None:
                return
            start_str, end_str = eff_start.strftime("%Y-%m-%d %H:%M:%S"), eff_end.strftime("%Y-%m-%d %H:%M:%S")
        else:
            start_str, end_str = f"{syear}-01-01 00:00:00", f"{eyear}-12-31 23:59:59"
        if unit in {"m", "me", "mon", "month", "monthly"}:
            expected = pd.period_range(start_str[:7], end_str[:7], freq="M")[::multiple]
            present = pd.PeriodIndex(pd.to_datetime(ds["time"].values), freq="M")
            label = f"{multiple}-month" if multiple > 1 else "month"
        elif unit in {"d", "day", "daily"}:
            start_str = start_str[:10]
            expected = pd.DatetimeIndex(pd.date_range(start_str, end_str, freq=f"{multiple}D"))
            times = pd.DatetimeIndex(ds["time"].values)
            present = times.normalize()
            if windowed and multiple == 1 and not ds.time.attrs.get(_TEMPORAL_RESOLUTION_ATTR):
                # Native daily samples use noon or their project-clock observation time.
                # A reduced daily bin can also represent just part of an edge day.
                phase = times[0] - present[0] if instant and len(times) else pd.Timedelta(hours=12)
                wanted = expected + phase
                samples = times if instant else present + phase
                expected = expected[(wanted >= eff_start) & (wanted <= eff_end)]
                present = present[(samples >= eff_start) & (samples <= eff_end)]
            label = f"{multiple}-day" if multiple > 1 else "day"
        elif unit in {"h", "hr", "hour", "hourly"}:
            freq = f"{multiple}h"
            times = pd.DatetimeIndex(ds["time"].values)
            start = pd.Timestamp(start_str)
            stride = pd.Timedelta(hours=multiple)
            present = times
            if ds["time"].attrs.get(_TEMPORAL_RESOLUTION_ATTR):
                # xarray labels bins from the first day's midnight, including
                # partial edge bins. Epoch-based floor shifts 5h and 72h bins.
                start -= (start - start.normalize()) % stride
                start_str = str(start)
            elif len(times):
                # Preserve the native phase without rounding away later drift.
                start += (times[0] - start) % stride
            expected = pd.date_range(start, end_str, freq=freq)
            label = f"{multiple}-hour" if multiple > 1 else "hour"
        elif unit in {"y", "ye", "yr", "year", "annual", "yearly", "a"}:
            expected = pd.period_range(start_str[:4], end_str[:4], freq="Y")[::multiple]
            present = pd.PeriodIndex(pd.to_datetime(ds["time"].values), freq="Y")
            label = f"{multiple}-year" if multiple > 1 else "year"
        else:
            return
        if windowed:
            # A complete source year may contain extra periods outside the requested window.
            present = present[(present >= start_str) & (present <= end_str)]
        if unit in {"h", "hr", "hour", "hourly"} and present.floor(freq).has_duplicates:
            raise ValueError("strict time alignment requires unique hourly intervals")
        missing = expected.difference(present)
        extra = present.difference(expected)
        if len(missing) or len(extra):
            raise ValueError(
                f"strict time alignment requires complete {label} coverage for {syear}-{eyear}; "
                f"missing={list(map(str, missing[:5]))}, extra={list(map(str, extra[:5]))}"
            )

    def check_dataset_time_integrity(
        self,
        ds: xr.Dataset,
        syear: int,
        eyear: int,
        tim_res: str,
        datasource: str,
        *,
        source_files=None,
        single: bool = False,
    ) -> xr.Dataset:
        """Checks and fills missing time values in an xarray Dataset with specified comparison scales."""
        from openbench.data.time_position import (
            apply_time_position,
            get_time_position,
            hourly_midpoints,
            to_project_time,
        )

        position = get_time_position(self, datasource, ds, tim_res)
        source = getattr(self, f"{datasource}_source", datasource)
        # Direct stations have already resolved the original clock.
        grid = datasource != "stat" and getattr(self, f"{datasource}_data_type", "") != "stn"
        climatology = self._is_climatology_frequency_value(tim_res)
        clip_years = False
        if grid and not climatology:
            bounded = "_ob_interval_start" in ds.coords
            shifted = False
            if bounded:
                ds = ds.assign_coords(time=ds["_ob_interval_start"].values).drop_vars("_ob_interval_start")
            elif "time" in ds.indexes and hasattr(ds.time, "dt"):
                before_times = ds.indexes["time"]
                ds = apply_time_position(
                    ds,
                    position=position,
                    tim_res=tim_res,
                    source_files=source_files,
                    model=getattr(self, f"{source}_model", source) if datasource == "sim" else None,
                    item=getattr(self, "item", ""),
                    native_name=getattr(ds, "name", ""),
                    years=(syear, eyear),
                    keep_midpoints=True,
                )
                shifted = not ds.indexes["time"].equals(before_times)
            if "time" in ds.indexes and hasattr(ds.time, "dt"):
                times = ds.indexes["time"]
                samples = hourly_midpoints(times, _parse_time_res(tim_res), position, ds)
                ds = ds.drop_vars("_ob_interval_midpoint", errors="ignore")
                if samples is not times:
                    ds = ds.assign_coords(time=samples)
                local = to_project_time(self, ds, datasource, tim_res)
                shifted = shifted or local is not ds
                ds = local
            clip_years = bounded or position == "end" or shifted
        if single and not climatology and getattr(self, "time_alignment", None) == "strict":
            # A single file can cover more years than the project. Keep its
            # native span for label inference, then validate the project clock.
            if grid:
                syear, eyear = getattr(self, "minyear", syear), getattr(self, "maxyear", eyear)
            clip_years = True
        ds = self.check_time(ds, syear, eyear, tim_res, clip_years=clip_years)
        if climatology:
            return ds
        if isinstance(ds.indexes.get("time"), xr.CFTimeIndex):
            # Only declared interval data can use a representative Gregorian
            # month. A comparison frequency alone cannot justify moving a point.
            cadence = getattr(self, f"{datasource}_tim_res", None) if grid else tim_res
            ds = normalize_cftime_axis(ds, source_path=datasource, tim_res=None if position == "instant" else cadence)
        elif datasource == "stat":
            ds["time"] = pd.DatetimeIndex(ds["time"].values)
        self._validate_strict_time_coverage(ds, syear, eyear, tim_res, instant=position == "instant")
        if position == "instant":
            return ds
        ds = self.make_time_integrity(ds, syear, eyear, tim_res, datasource, preserve_hourly_phase=grid)
        return ds
