"""Time-coordinate validation helpers for dataset processing."""

from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd
import xarray as xr

from openbench.data.time_utils import normalize_cftime_axis

logger = logging.getLogger(__name__)


def _dask_coalesce_finite(work: xr.DataArray, cand: xr.DataArray) -> xr.DataArray:
    """Replace non-finite entries of ``work`` only where ``cand`` is finite."""
    return xr.where(np.isfinite(cand) & (~np.isfinite(work)), cand, work)


def coalesce_duplicate_times(ds: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
    """Collapse duplicate ``time`` entries by preferring the first finite value."""
    if "time" not in ds.dims or ds.sizes["time"] <= 1:
        return ds
    time_index = pd.Index(ds["time"].values)
    if not time_index.has_duplicates:
        return ds
    grp = pd.Series(np.arange(len(time_index))).groupby(time_index, sort=False, dropna=False)
    occ = grp.cumcount().to_numpy()
    first_pos = np.flatnonzero(occ == 0)
    first_idx = grp.transform("first").to_numpy()
    codes = np.searchsorted(first_pos, first_idx)
    merged = ds.isel(time=first_pos)
    max_occ = int(occ.max())
    if max_occ < 1:
        return merged

    dup_steps = [
        (src_idx, codes[src_idx]) for k in range(1, max_occ + 1) if (src_idx := np.flatnonzero(occ == k)).size > 0
    ]
    n_unique = len(first_pos)
    all_aligned = all(len(s) == n_unique and np.array_equal(d, np.arange(n_unique)) for s, d in dup_steps)
    dup_dst = np.unique(np.concatenate([d for _, d in dup_steps])) if not all_aligned else np.array([], dtype=int)

    def _coalesce_da(da: xr.DataArray) -> xr.DataArray:
        if "time" not in da.dims:
            return da
        if np.issubdtype(da.dtype, np.integer) or np.issubdtype(da.dtype, np.bool_):
            return da.isel(time=first_pos)
        base = da.isel(time=first_pos)
        is_dask = hasattr(da.data, "dask")
        is_float = np.issubdtype(da.dtype, np.floating)

        if not is_dask and is_float:
            arr = np.array(base.values, copy=True)
            raw = da.values
            t_axis = da.dims.index("time")
            src_sl = [slice(None)] * arr.ndim
            dst_sl = [slice(None)] * arr.ndim
            for src_idx, dst_idx in dup_steps:
                dst_sl[t_axis] = dst_idx
                src_sl[t_axis] = src_idx
                cur = arr[tuple(dst_sl)]
                cand = raw[tuple(src_sl)]
                fill = (~np.isfinite(cur)) & np.isfinite(cand)
                if fill.any():
                    arr[tuple(dst_sl)] = np.where(fill, cand, cur)
            out = base.copy(data=arr)
            out.attrs = dict(da.attrs)
            out.encoding = dict(da.encoding)
            return out

        extra_time_coords = [c for c in da.coords if c != "time" and "time" in da.coords[c].dims]
        work_base = base.drop_vars(extra_time_coords) if extra_time_coords else base
        raw_work = da.drop_vars(extra_time_coords) if extra_time_coords else da

        if is_dask and is_float and all_aligned:
            work = work_base
            for src_idx, _ in dup_steps:
                cand = raw_work.isel(time=src_idx).assign_coords(time=work_base["time"])
                work = _dask_coalesce_finite(work, cand)
            out = base.copy(data=work.data)
            out.attrs = dict(da.attrs)
            out.encoding = dict(da.encoding)
            return out

        if is_dask and is_float and dup_dst.size > 0:
            sources_by_dst: dict[int, list[int]] = {}
            for src_idx, dst_idx in dup_steps:
                for s_i, d_i in zip(src_idx.tolist(), dst_idx.tolist()):
                    sources_by_dst.setdefault(d_i, []).append(s_i)
            segments: list[xr.DataArray] = []
            prev = 0
            for dp in dup_dst.tolist():
                if dp > prev:
                    segments.append(work_base.isel(time=slice(prev, dp)))
                seg = work_base.isel(time=slice(dp, dp + 1))
                for s_i in sources_by_dst[dp]:
                    cand = raw_work.isel(time=slice(s_i, s_i + 1)).assign_coords(time=seg["time"])
                    seg = _dask_coalesce_finite(seg, cand)
                segments.append(seg)
                prev = dp + 1
            if prev < n_unique:
                segments.append(work_base.isel(time=slice(prev, n_unique)))
            if len(segments) <= 16:
                work = xr.concat(segments, dim="time")
            else:
                pos_index = np.arange(n_unique)
                work = work_base.assign_coords(time=pos_index)
                for src_idx, dst_idx in dup_steps:
                    cand = raw_work.isel(time=src_idx).assign_coords(time=dst_idx).reindex(time=pos_index)
                    work = _dask_coalesce_finite(work, cand)
            out = base.copy(data=work.data)
            out.attrs = dict(da.attrs)
            out.encoding = dict(da.encoding)
            return out

        work = work_base
        for src_idx, _ in dup_steps:
            cand = raw_work.isel(time=src_idx)
            work = work.combine_first(cand)
        work = work.reindex(time=base["time"])
        out = base.copy(data=work.data)
        out.attrs = dict(da.attrs)
        out.encoding = dict(da.encoding)
        return out

    if isinstance(ds, xr.DataArray):
        out = _coalesce_da(ds)
        out["time"].encoding = dict(ds["time"].encoding)
        return out

    data_vars = {name: _coalesce_da(ds[name]) for name in ds.data_vars}
    out = merged.assign(data_vars)
    out.attrs = dict(ds.attrs)
    out.encoding = dict(ds.encoding)
    out["time"].encoding = dict(ds["time"].encoding)
    return out


class TimeIntegrityWorkflowMixin:
    """Split temporal processing helpers."""

    def make_time_integrity(
        self, ds: xr.Dataset, syear: int, eyear: int, tim_res: str, datasource: str, *, preserve_hourly_phase=False
    ) -> xr.Dataset:
        syear = self.validate_year(syear, default=1990)
        eyear = self.validate_year(eyear, default=2020)
        # Convert any cftime axis (noleap/360_day/julian) to datetime64 first
        # so the rest of this method can rely on `ds["time"].dt.*` accessors.
        # Without this, the existing `try/except` ladder would silently drop
        # the cftime values and substitute a Gregorian date_range, producing
        # a 1-day-per-year offset for noleap data.
        ds = normalize_cftime_axis(ds, source_path=datasource)
        if self._is_climatology_frequency_value(tim_res):
            return ds

        match = re.match(r"(\d*)\s*([a-zA-Z]+)", tim_res)
        if match:
            num_value, time_unit = match.groups()
            num_value = int(num_value) if num_value else 1
            date_range = getattr(self, "date_range", None)
            if date_range and len(date_range) == 2:
                from openbench.data._processing_transforms import effective_date_bounds

                eff_start, eff_end = effective_date_bounds(syear, eyear, date_range)
                if eff_start is None or eff_end is None:
                    return ds.isel(time=slice(0, 0)) if "time" in ds.dims else ds
                range_start, range_end = eff_start, eff_end
            else:
                range_start = pd.Timestamp(f"{syear}-01-01T00:00:00")
                range_end = pd.Timestamp(f"{eyear}-12-31T23:59:59")
            unit_lower = time_unit.lower()
            # Month/year ends can be outside the window even when the period overlaps it.
            monthly = unit_lower in {"m", "month", "mon", "me", "ms", "monthly"}
            yearly = unit_lower in {"y", "year", "ye", "ys", "a", "yr", "yearly", "annual"}
            if monthly or yearly:
                periods = pd.period_range(range_start, range_end, freq="M" if monthly else "Y")[::num_value]
                time_index = periods.to_timestamp()
            elif unit_lower in ["d", "day", "1d", "1day"]:
                time_index = pd.date_range(
                    start=range_start.normalize(),
                    end=range_end.normalize(),
                    freq=tim_res,
                )
            elif unit_lower in ["h", "hr", "hour", "hourly"]:
                step_freq = f"{num_value}h"
                if num_value > 24:
                    time_index = pd.date_range(start=range_start, end=range_end, freq=step_freq)
                else:
                    time_index = pd.date_range(
                        start=range_start.floor(step_freq),
                        end=range_end.floor(step_freq),
                        freq=step_freq,
                    )
            else:
                time_index = pd.date_range(start=range_start, end=range_end, freq=tim_res)
            if monthly:
                mid_month = time_index + pd.Timedelta(days=14)
                try:
                    ds["time"] = pd.to_datetime(ds["time"].dt.strftime("%Y-%m-15T00:00:00"))
                except (ValueError, AttributeError, TypeError):
                    # If we cannot format, keep existing times but ensure datetime type
                    try:
                        ds["time"] = pd.to_datetime(ds["time"].values)
                        ds["time"] = pd.to_datetime(ds["time"].dt.strftime("%Y-%m-15T00:00:00"))
                    except Exception:
                        ds["time"] = mid_month
                # Use mid-month index for monthly comparison/fill
                time_index = mid_month
                time_var = ds.time
                # Remove potential duplicate timestamps created by monthly normalization
                try:
                    ds = coalesce_duplicate_times(ds)
                    time_var = ds.time
                except Exception as e:
                    logger.warning("Failed to remove duplicate monthly timestamps: %s", e)
                try:
                    time_var.encoding["calendar"] = "proleptic_gregorian"
                except Exception:
                    try:
                        new_time = xr.DataArray(
                            time_var.values, dims=["time"], attrs={"calendar": "proleptic_gregorian"}
                        )
                        ds = ds.assign_coords(time=new_time)
                        time_var = ds.time
                    except Exception:
                        logging.debug("Could not set calendar attribute for monthly data; proceeding.")
                        pass
                expected_months = periods
                # Build a PeriodIndex from the existing timestamps for robust monthly comparison
                try:
                    present_months = pd.PeriodIndex(pd.to_datetime(ds["time"].values), freq="M")
                except Exception:
                    # Fallback: coerce via Series then to_period
                    present_months = pd.to_datetime(pd.Series(ds["time"].values))
                    present_months = present_months.dt.to_period("M")
                missing_months = expected_months.difference(pd.PeriodIndex(present_months, freq="M"))
                # If months are missing, reindex to monthly midpoints and fill with NaN for missing months
                if len(missing_months) > 0:
                    logging.info(
                        f"Monthly data has {len(missing_months)} missing month(s) between {syear} and {eyear}; filling missing months with NaN."
                    )
                    ds = ds.reindex(time=time_index)
                return ds
            elif time_unit.lower() in ["d", "day", "1d", "1day"]:
                # Normalize to daily resolution (set to 12:00), and fill missing days by reindexing.
                noon = pd.Timedelta(hours=12)
                day_noon = time_index + noon
                try:
                    dates = ds.indexes.get("time")
                    if isinstance(dates, pd.DatetimeIndex) and dates.tz is None:
                        ds["time"] = (dates.normalize() + noon).astype(day_noon.dtype)
                    else:
                        ds["time"] = pd.to_datetime(ds["time"].dt.floor("D").dt.strftime("%Y-%m-%dT12:00:00"))
                except (ValueError, AttributeError, TypeError):
                    try:
                        ds["time"] = pd.to_datetime(ds["time"].values)
                        ds["time"] = pd.to_datetime(
                            pd.Series(ds["time"]).dt.floor("D").dt.strftime("%Y-%m-%dT12:00:00")
                        )
                    except Exception:
                        ds["time"] = day_noon
                # Use daily noon index for comparison/fill
                time_index = day_noon
                time_var = ds.time
                # Remove duplicates potentially created by normalization
                try:
                    ds = coalesce_duplicate_times(ds)
                    time_var = ds.time
                except Exception as e:
                    logger.warning("Failed to remove duplicate daily timestamps: %s", e)
                try:
                    time_var.encoding["calendar"] = "proleptic_gregorian"
                except Exception:
                    try:
                        new_time = xr.DataArray(
                            time_var.values, dims=["time"], attrs={"calendar": "proleptic_gregorian"}
                        )
                        ds = ds.assign_coords(time=new_time)
                        time_var = ds.time
                    except Exception:
                        logging.debug("Could not set calendar attribute for daily data; proceeding.")
                        pass
                expected_days = pd.period_range(
                    start=range_start.strftime("%Y-%m-%d"), end=range_end.strftime("%Y-%m-%d"), freq="D"
                )
                try:
                    present_days = pd.PeriodIndex(pd.to_datetime(ds["time"].values), freq="D")
                except Exception:
                    # Fallback: coerce to datetime first, then derive daily periods safely.
                    fallback_days = pd.to_datetime(pd.Series(ds["time"].values))
                    fallback_days = fallback_days.dt.to_period("D")
                    present_days = pd.PeriodIndex(fallback_days, freq="D")
                missing_days = expected_days.difference(present_days)
                if len(missing_days) > 0:
                    logging.info(
                        f"Daily data has {len(missing_days)} missing day(s) between {syear} and {eyear}; filling missing days with NaN."
                    )
                    ds = ds.reindex(time=time_index)
                return ds
            elif time_unit.lower() in ["h", "hr", "hour", "hourly"]:
                if num_value > 24:
                    step_td = pd.Timedelta(hours=num_value)
                    ds_times = pd.DatetimeIndex(ds["time"].values)
                    if len(ds_times):
                        phase = (ds_times.min() - range_start) % step_td
                        anchor = range_start + phase
                        labels = anchor + ((ds_times - anchor) // step_td) * step_td
                    else:
                        anchor = range_start
                        labels = ds_times
                    ds = ds.assign_coords(time=labels)
                    if labels.has_duplicates:
                        ds = coalesce_duplicate_times(ds)
                    expected = pd.date_range(start=anchor, end=range_end, freq=step_td)
                elif preserve_hourly_phase and ds.sizes["time"]:
                    # The project clock can put interval midpoints anywhere in a
                    # comparison bin. Keep their real phase until window selection.
                    labels = ds.indexes["time"]
                    step_td = pd.Timedelta(hours=num_value)
                    expected = time_index + (labels[0] - time_index[0]) % step_td
                    if not labels.equals(expected):
                        # A partial CF interval can have a different midpoint phase.
                        observed = labels[(labels >= range_start) & (labels <= range_end)]
                        if not observed.isin(expected).all():
                            empty = ~time_index.isin(observed.floor(step_freq))
                            expected = observed.union(expected[empty])
                else:
                    # Inputs may label the start or midpoint of each interval.
                    midpoint = pd.Timedelta(hours=num_value / 2)
                    labels = pd.DatetimeIndex(ds["time"].values).floor(f"{num_value}h") + midpoint
                    ds = ds.assign_coords(time=labels)
                    if labels.has_duplicates:
                        ds = coalesce_duplicate_times(ds)
                    expected = time_index + midpoint
                # A one-day mesh forecast can cost tens of GB if padded to a
                # full year before sampling. Retain gaps within its observed span.
                if (
                    len(labels)
                    and getattr(self, "time_alignment", "intersection") == "intersection"
                    and "lat" in ds.coords
                    and "lon" in ds.coords
                    and ds.lat.dims == ds.lon.dims
                    and ds.lat.ndim
                ):
                    expected = expected[(expected >= labels.min()) & (expected <= labels.max())]
                if not ds.indexes["time"].equals(expected):
                    ds = ds.reindex(time=expected)
                ds.time.encoding["calendar"] = "proleptic_gregorian"
                return ds
            elif yearly:
                try:
                    ds["time"] = pd.to_datetime(ds["time"].dt.strftime("%Y-01-01T00:00:00"))
                except (ValueError, AttributeError, TypeError):
                    ds["time"] = time_index
                try:
                    ds = coalesce_duplicate_times(ds)
                except Exception as e:
                    logger.warning("Failed to remove duplicate yearly timestamps: %s", e)
            time_var = ds.time
            try:
                time_var.encoding["calendar"] = "proleptic_gregorian"
            except Exception:
                try:
                    # If encoding fails, create new time coordinate with calendar attribute
                    new_time = xr.DataArray(time_var.values, dims=["time"], attrs={"calendar": "proleptic_gregorian"})
                    ds = ds.assign_coords(time=new_time)
                    time_var = ds.time
                except Exception:
                    # If all else fails, just continue without setting calendar
                    logging.debug("Could not set calendar attribute, proceeding without it")
                    pass
            time_values = time_var

            missing_times = time_index[~np.isin(time_index, time_values)]
            if len(missing_times) > 0:
                logging.warning("Time series is not complete. Missing time values found.")
                logging.info("Filling missing time values with np.nan")
                # Cast integer-typed data variables to float before reindex
                # so np.nan can actually be stored. xarray silently coerces
                # NaN → 0 when assigning to int dtype, corrupting fills.
                if hasattr(ds, "data_vars"):
                    for vname, var in list(ds.data_vars.items()):
                        if np.issubdtype(var.dtype, np.integer):
                            ds[vname] = var.astype("float64")
                elif np.issubdtype(getattr(ds, "dtype", np.dtype("O")), np.integer):
                    ds = ds.astype("float64")
                # Fill missing time values with np.nan. reindex already
                # preserves matching timestamps and inserts NaN for missing
                # ones; a second exact isin() mask can erase valid values when
                # timezone/precision representations differ.
                ds = ds.reindex(time=time_index)
        return ds
