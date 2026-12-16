"""Hydrological extremes and inundation overlap statistics for OpenBench.

All calculations use paired finite observations and simulations. A spatial CSI
is distinct from a pixel's temporal wet/dry CSI; both are provided explicitly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr


def _aligned_time_pair(sim, obs, *, require_dates=False):
    """Align once, leaving each metric to handle missing values without copying the fields."""
    if not isinstance(sim, xr.DataArray) or not isinstance(obs, xr.DataArray):
        raise TypeError("Inputs must be xarray DataArrays")
    if "time" not in sim.dims or "time" not in obs.dims:
        raise ValueError("Both hydrological inputs require a time dimension")
    if require_dates:
        # Alignment can copy the other input's index onto an unlabelled time dimension.
        if "time" not in sim.coords or "time" not in obs.coords:
            raise ValueError("Peak timing requires a time coordinate on both inputs")
        if any(axis.dtype.kind in "biufcm" for axis in (sim.time, obs.time)):
            raise ValueError("Peak timing requires decoded datetime coordinates")
    return xr.align(sim, obs, join="inner", copy=False)


def quantile_flow_bias(sim: xr.DataArray, obs: xr.DataArray, quantile: float) -> xr.DataArray:
    """Percent bias between the two paired-sample *high* flow quantiles."""
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be strictly between 0 and 1")
    sim, obs = _aligned_time_pair(sim, obs)
    paired = np.isfinite(sim) & np.isfinite(obs)
    if paired.sizes["time"] < 2:
        return xr.full_like(paired.sum("time"), np.nan, dtype=float)
    enough = paired.sum("time") >= 2
    # Keep empty pixels out of all-NaN quantile reductions. They are masked below.
    sim, obs = sim.where(paired).where(enough, 0.0), obs.where(paired).where(enough, 0.0)
    if sim.chunks is not None:
        sim = sim.chunk({"time": -1})
    if obs.chunks is not None:
        obs = obs.chunk({"time": -1})
    qs = sim.quantile(quantile, dim="time", skipna=True)
    qo = obs.quantile(quantile, dim="time", skipna=True)
    result = 100.0 * (qs - qo) / qo.where(enough & (qo > 0))
    return result.drop_vars("quantile", errors="ignore")


def _peak_stats_1d(sim, obs, days, step, threshold_quantile, separation_days, window_days):
    """Return matched-event mean absolute timing error (days) and match fraction.

    Independent observed events are positive local maxima at or above observed Q95, separated
    by >= 15 days by default. Each is matched once to the largest local model
    maximum in a +/- 7 day window, never to a peak already used elsewhere.
    """
    finite = np.isfinite(sim) & np.isfinite(obs)
    if finite.sum() < 30:
        return np.nan, np.nan

    from scipy.signal import find_peaks

    threshold = float(np.quantile(obs[finite], threshold_quantile))
    # Search contiguous paired runs separately. Gaps cannot supply a peak's
    # missing neighbour, even for flat-topped crests or subdaily series.
    points = np.flatnonzero(finite)
    breaks = (np.diff(points) > 1) | (np.diff(days[points]) > 1.5 * step)
    runs = [run for run in np.split(points, np.flatnonzero(breaks) + 1) if run.size >= 3]
    if not runs:
        return np.nan, np.nan

    def peaks(values):
        return np.concatenate([run[find_peaks(values[run])[0]] for run in runs])

    observed_peaks = peaks(obs)
    observed_peaks = observed_peaks[(obs[observed_peaks] > 0) & (obs[observed_peaks] >= threshold)]
    if not observed_peaks.size:
        return np.nan, np.nan

    # Stronger observed crests have priority. Suppress only the adjacent
    # time window instead of comparing every pair of peaks over long records.
    obs_days = days[observed_peaks]
    eligible = np.ones(len(observed_peaks), dtype=bool)
    model_peaks = peaks(sim)
    model_days = days[model_peaks]
    used = set()
    errors = []
    count = 0
    for k in np.argsort(-obs[observed_peaks].astype(float), kind="stable"):
        if not eligible[k]:
            continue
        count += 1
        day = obs_days[k]
        left = obs_days.searchsorted(day - separation_days, side="right")
        right = obs_days.searchsorted(day + separation_days, side="left")
        eligible[left:right] = False
        left = model_days.searchsorted(day - window_days, side="left")
        right = model_days.searchsorted(day + window_days, side="right")
        nearby = [j for j in model_peaks[left:right] if j not in used]
        if not nearby:
            continue
        # Timing only: a simulated local peak need not exceed the observed threshold.
        chosen = min(nearby, key=lambda j: (-float(sim[j]), abs(days[j] - day)))
        used.add(chosen)
        errors.append(abs(float(days[chosen] - day)))

    return (float(np.mean(errors)) if errors else np.nan, len(errors) / count)


def peak_timing_stats(
    sim: xr.DataArray,
    obs: xr.DataArray,
    threshold_quantile: float = 0.95,
    separation_days: float = 15.0,
    window_days: float = 7.0,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Absolute flood-peak timing error and matched-event fraction.

    Missing matches do not contribute to timing error; consult match fraction
    alongside it. Requires a Gregorian-compatible daily/subdaily time axis.
    """
    if not 0 < threshold_quantile < 1 or not 0 < separation_days < np.inf or not 0 < window_days < np.inf:
        raise ValueError("Invalid peak detection quantile or time windows")
    sim, obs = _aligned_time_pair(sim, obs, require_dates=True)
    try:
        dates = pd.to_datetime(sim.time.values)
        # Timedelta division respects the datetime unit (s/ms/us/ns), unlike
        # interpreting asi8 as nanoseconds on every pandas version.
        day_values = np.asarray((dates - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1), dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Peak timing requires Gregorian-compatible datetimes") from exc

    # All pixels share this time coordinate. Determine the nominal interval only once.
    intervals = np.diff(day_values)
    step = float(np.median(intervals)) if intervals.size else np.nan
    if not 0 < step <= 1 or not np.all(intervals > 0) or day_values.size < 30:
        empty = xr.full_like(xr.broadcast(sim, obs)[0].isel(time=slice(0, 0)).sum("time"), np.nan, dtype=float)
        return empty, empty.copy(deep=False)
    time_days = xr.DataArray(day_values, coords={"time": sim.time}, dims=["time"])
    if sim.chunks is not None or obs.chunks is not None:
        sim, obs = xr.unify_chunks(sim.chunk({"time": -1}), obs.chunk({"time": -1}))
    return xr.apply_ufunc(
        _peak_stats_1d,
        sim,
        obs,
        time_days,
        input_core_dims=[["time"], ["time"], ["time"]],
        output_core_dims=[[], []],
        kwargs={
            "step": step,
            "threshold_quantile": threshold_quantile,
            "separation_days": separation_days,
            "window_days": window_days,
        },
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float, float],
    )


def _valid_fraction_pairs(sim: xr.DataArray, obs: xr.DataArray):
    sim, obs = _aligned_time_pair(sim, obs)
    finite = np.isfinite(sim) & np.isfinite(obs)
    # Do not treat a 0-100 percentage or an area (m2) as a 0-1 fraction.
    domain = (sim >= -1e-6) & (sim <= 1 + 1e-6) & (obs >= -1e-6) & (obs <= 1 + 1e-6)
    return sim.clip(0, 1), obs.clip(0, 1), finite, domain


def inundation_temporal_csi(sim: xr.DataArray, obs: xr.DataArray, threshold: float = 0.05):
    """Per-pixel temporal critical success index, averaged over paired times.

    Pixels where neither series is ever wet have an undefined CSI (NaN), not 1.
    Reject entire pixel series with out-of-domain paired fraction values.
    """
    if not 0.0 < threshold < 1.0:
        raise ValueError("Inundation CSI threshold must be strictly between 0 and 1")
    sim, obs, finite, domain = _valid_fraction_pairs(sim, obs)
    valid = finite & domain
    sim_wet = sim > threshold
    obs_wet = obs > threshold
    hits = (sim_wet & obs_wet & valid).sum("time")
    unions = ((sim_wet | obs_wet) & valid).sum("time")
    bad_pixel = (finite & ~domain).any("time")
    return hits / unions.where((unions > 0) & ~bad_pixel)


def inundation_spatial_csi(sim: xr.DataArray, obs: xr.DataArray, threshold: float = 0.05):
    """Area-weighted spatial inundation CSI for each matched timestamp.

    The weights cos(latitude) approximate cell area for a regular lat/lon
    grid. Caller must align model/reference to the same grid and valid domain.
    Returns a Dataset with CSI, hits, false alarms, misses, and valid weights.
    """
    if not 0.0 < threshold < 1.0:
        raise ValueError("Inundation CSI threshold must be strictly between 0 and 1")
    for axis in ("lat", "lon"):
        if any(axis not in field.coords or field[axis].dims != (axis,) for field in (sim, obs)):
            raise ValueError("Spatial inundation CSI requires a rectilinear lat/lon grid on both inputs")
        if not sim.get_index(axis).equals(obs.get_index(axis)):
            raise ValueError("Spatial inundation CSI requires matching lat/lon grids")
    sim, obs, finite, domain = _valid_fraction_pairs(sim, obs)
    weights = xr.DataArray(
        np.maximum(np.cos(np.deg2rad(sim.lat.values)), 0.0),
        dims=["lat"],
        coords={"lat": sim.lat},
    )
    valid = finite & domain
    s_wet, o_wet = sim > threshold, obs > threshold
    spatial_dims = ("lat", "lon")

    def area_of(mask):
        return xr.where(mask, weights, 0.0).sum(dim=spatial_dims)

    hits = area_of(valid & s_wet & o_wet)
    false_alarms = area_of(valid & s_wet & ~o_wet)
    misses = area_of(valid & ~s_wet & o_wet)
    valid_weight = area_of(valid)
    union = hits + false_alarms + misses
    return xr.Dataset(
        {
            "CSI_spatial": hits / union.where(union > 0),
            "hit_weight": hits,
            "false_alarm_weight": false_alarms,
            "miss_weight": misses,
            "valid_weight": valid_weight,
        }
    )
