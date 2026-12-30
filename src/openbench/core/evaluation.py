import gc
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed

from openbench.core._metric_blocks import finite_ensemble_mean
from openbench.core._overall_diagnostics import NAMES, optional_diagnostics, prepare_diagnostics, write_diagnostics
from openbench.data._station_match_cache import remember_station_field, station_field_key
from openbench.data._system_resources import effective_cpu_count, get_system_resources
from openbench.data.coordinates import snap_spatial_coords
from openbench.data.station_missing import StationDataUnavailable, requested_station_field
from openbench.data.time_utils import align_station_times, normalize_station_time

from openbench.util._nc_paths import open_nc_dataset

try:
    from openbench.util.dataset_loader import open_dataset as open_dataset_chunked
except ImportError:
    # Fallback to standard xr.open_dataset; strip use_chunking if passed
    # (only the chunked loader understands it — bare xr.open_dataset
    # would raise TypeError: unexpected keyword argument).
    def open_dataset_chunked(path, *args, **kwargs):
        kwargs.pop("use_chunking", None)
        return open_nc_dataset(xr.open_dataset, path, *args, **kwargs)


try:
    from openbench.util.parallel import (  # noqa: F401  feature-detection imports
        ParallelEngine,
        get_parallel_engine,
        parallel_decorator,
        parallel_map,
    )

    _HAS_PARALLEL_ENGINE = True
except ImportError:
    _HAS_PARALLEL_ENGINE = False
    ParallelEngine = None

    def get_parallel_engine(*args, **kwargs):
        return None

    def parallel_map(*args, **kwargs):
        # Fallback to sequential processing
        func = args[0]
        items = args[1]
        return [func(item) for item in items]


# Import CacheSystem - CacheSystem is mandatory for evaluation engine
try:
    from openbench.data.cache import get_cache_manager  # noqa: F401  feature detection

    _HAS_CACHE = True
except ImportError:
    raise RuntimeError(
        "CacheSystem is required for evaluation engine (务必使用CacheSystem). "
        "Please ensure openbench.data.cache is available."
    )

from openbench.util.converttype import Convert_Type
from openbench.util.netcdf import dataset_to_dataarray
from openbench.util.netcdf import write_file_atomic as _write_file_atomic
from openbench.util.netcdf import write_netcdf_atomic as _write_netcdf_atomic
from openbench.util.station_ids import read_station_csv
from openbench.core._visualization_bridge import visualization_callable
from openbench.core._hydrology_extreme_metrics import (
    inundation_spatial_csi,
    validate_inundation_grid,
    validate_time_pair,
)
from openbench.core.metrics import metrics
from openbench.core.registry import metrics_for_variable, result_unit_kind
from openbench.core.scores import scores


make_plot_index_grid = visualization_callable("make_plot_index_grid")
make_plot_index_stn = visualization_callable("make_plot_index_stn")
plot_stn = visualization_callable("plot_stn")

try:
    from openbench.data.climatology import ClimatologyProcessor, process_climatology_evaluation

    _HAS_CLIMATOLOGY = True
except ImportError:
    _HAS_CLIMATOLOGY = False
    ClimatologyProcessor = None

    def process_climatology_evaluation(*args, **kwargs):
        return args[0], args[1], args[2]


try:
    from openbench.util.output import ModularOutputManager, create_output_manager, save_evaluation_results

    _HAS_OUTPUT_MANAGER = True
except ImportError:
    _HAS_OUTPUT_MANAGER = False
    ModularOutputManager = object

    def create_output_manager(*args, **kwargs):
        return None

    def save_evaluation_results(*args, **kwargs):
        return ""


_MFM_METRIC_NAMES = {"MFM", "MFM_omega", "MFM_varphi", "MFM_eta"}
_ENSEMBLE_METRICS = frozenset({"CRPS", "Spread_Skill_Ratio", "Brier_Score", "BSS"})
_THRESHOLD_METRICS = frozenset({"POD", "FAR", "CSI", "ETS", "HSS", "FBI", "Brier_Score", "BSS"})


def _threshold_tag(thr: float) -> str:
    # Keep short legacy names when they identify the threshold exactly.
    value = float(thr)
    text = f"{value:g}"
    if float(text) != value:
        text = repr(value)
    return "_thr" + text.replace("-", "m").replace(".", "p")


def _forecast_options(value, default):
    """Match the primary metric's defaults for absent or empty options, preserving zero."""
    if isinstance(value, (list, tuple)):
        return value or (default,)
    return (default if value is None else value,)


def _same_acc_grid(clim: xr.DataArray, target: xr.DataArray) -> bool:
    """Only skip reindexing for identical axes without duplicate or overlapping seam cells."""
    for axis in ("lat", "lon"):
        if any(axis not in a.coords or a[axis].dims != (axis,) for a in (clim, target)):
            return False
        labels = clim[axis].values
        if not labels.size or not np.array_equal(labels, target[axis].values) or not np.isfinite(labels).all():
            return False
        if axis == "lat":
            if not clim.get_index(axis).is_unique:
                return False
        else:
            lon = np.sort(labels.astype(np.float64) % 360.0)
            if np.any(np.diff(lon, append=lon[0] + 360.0) <= 1e-6):
                return False
    return True


def _acc_spatial_axes(clim: xr.DataArray) -> xr.DataArray:
    """Resolve geographic coordinates before comparing or interpolating grid labels."""
    from openbench.data.coordinates import COORDINATE_MAP, is_spatial_index, physical_spatial_coord

    lat = physical_spatial_coord(clim, "lat")
    lon = physical_spatial_coord(clim, "lon")
    if lat is not None and lon is not None and lat.ndim == 1 and lat.dims == lon.dims:
        raise ValueError(
            "ACC requires a rectilinear grid. Regrid shared latitude and longitude cells before evaluation."
        )

    for canonical, physical in (("lat", lat), ("lon", lon)):
        dim = next((d for d in clim.dims if isinstance(d, str) and COORDINATE_MAP.get(d, d) == canonical), None)
        aux = physical.name if physical is not None and physical.name not in clim.dims else None
        if aux is not None and dim in clim.coords and not is_spatial_index(clim[dim]):
            # Explicit geographic labels can accompany zero/one-based positional indices.
            labels = clim[dim].values
            if (
                not labels.size
                or labels[0] not in (0, 1)
                or not np.array_equal(labels, np.arange(labels.size) + labels[0])
            ):
                aux = None
        if aux is not None:
            coord = clim[aux]
            if coord.ndim == 2 and dim is not None and coord.size:
                values = coord.transpose(dim, ...).values
                if np.array_equal(values, np.broadcast_to(values[:, :1], values.shape), equal_nan=True):
                    clim = clim.assign_coords({aux: (dim, values[:, 0], coord.attrs)})
            if clim[aux].ndim == 1:
                src_dim = clim[aux].dims[0]
                if src_dim in clim.dims:
                    clim = clim.swap_dims({src_dim: aux}).drop_vars([src_dim], errors="ignore")
                    dim = aux
            else:
                raise ValueError(f"ACC requires a rectilinear grid. Regrid curvilinear {aux} before evaluation.")
        if dim is not None and dim != canonical:
            if canonical in clim.coords and canonical not in clim.dims:
                clim = clim.drop_vars(canonical)
            clim = clim.rename({dim: canonical})
    return clim


def _load_climatology_for_acc(
    path: str,
    target: xr.DataArray,
    item: str | None = None,
    *,
    preferred_vars: tuple[str | None, ...] = (),
) -> xr.DataArray:
    """Load and align a climatology field onto ``target``'s time and grid for WMO ACC."""
    from openbench.data.coordinates import coordinate_roundoff, normalize_ecmwf_cds_coords
    from openbench.util.names import select_data_array

    with open_nc_dataset(xr.open_dataset, path) as ds:
        ds = normalize_ecmwf_cds_coords(ds)
        clim = select_data_array(ds, item, getattr(target, "name", None), *preferred_vars)
        clim = _acc_spatial_axes(clim)
        if _same_acc_grid(clim, target):
            clim = clim.assign_coords(lat=target["lat"].variable, lon=target["lon"].variable)
            # Subset short runs before loading. For long runs read each date once
            # before expanding the climatology over multiple years in memory.
            periods = next((clim.sizes[d] for d in ("month", "dayofyear", "time") if d in clim.dims), 0)
            if target.sizes.get("time", 0) > periods:
                clim = Convert_Type.convert_nc(clim, preserve_coords=True).load()
                return _select_acc_dates(clim, target)
            clim = _select_acc_dates(clim, target)
            return Convert_Type.convert_nc(clim, preserve_coords=True).load()
        # Keep source coordinate precision, including fine grids near 360°.
        clim = Convert_Type.convert_nc(clim, preserve_coords=True).load()

    def coordinate_tolerance(source_roundoff, dest, min_spacing):
        tolerance = source_roundoff + coordinate_roundoff(dest)
        return np.minimum(tolerance, 0.25 * min_spacing)

    if "lon" in target.coords and "lon" in clim.coords:
        clim_lon_raw = clim["lon"].values
        if clim_lon_raw.size and target["lon"].size:
            norm_lon = np.asarray(clim_lon_raw, dtype=np.float64) % 360.0
            norm_lon = np.where(norm_lon >= 360.0 - 1e-9, 0.0, norm_lon)
            order = np.argsort(norm_lon, kind="stable")
            sorted_lon = norm_lon[order]
            if sorted_lon.size > 1:
                keep_idx = [0]
                for i in range(1, sorted_lon.size):
                    if abs(sorted_lon[i] - sorted_lon[keep_idx[-1]]) > 1e-6:
                        keep_idx.append(i)
                if len(keep_idx) > 1 and abs((sorted_lon[keep_idx[-1]] - sorted_lon[keep_idx[0]]) - 360.0) <= 1e-6:
                    keep_idx.pop()
                order = order[keep_idx]
            clim_lon_raw = clim_lon_raw[order]
            clim = clim.isel(lon=order).assign_coords(lon=norm_lon[order])

    if "lat" in target.coords and "lon" in target.coords and "lat" in clim.coords and "lon" in clim.coords:
        if not clim.get_index("lat").is_unique:
            clim = clim.drop_duplicates("lat", keep="first")
        clim_lat = np.asarray(clim["lat"].values, dtype=np.float64)
        tgt_lat = np.asarray(target["lat"].values, dtype=np.float64)
        lon_vals = np.asarray(clim["lon"].values, dtype=np.float64)
        tgt_lon = np.asarray(target["lon"].values, dtype=np.float64)
        lon_n = lon_vals.size
        if lon_n >= 2:
            linear_gaps = np.diff(lon_vals)
            wrap_gap = float(lon_vals[0] + 360.0 - lon_vals[-1])
            circ_gaps = np.append(linear_gaps, wrap_gap)
            med_step = float(np.median(circ_gaps))
            max_gap_idx = int(np.argmax(circ_gaps))
            max_gap = float(circ_gaps[max_gap_idx])
            min_pos_spacing = np.min(circ_gaps[circ_gaps > 0.0], initial=np.inf)
            is_global = (lon_n == 2 and abs(wrap_gap - float(linear_gaps[0])) <= 1.0) or (
                lon_n >= 3 and med_step > 0.0 and max_gap <= 1.5 * med_step + 1e-6
            )
        else:
            max_gap_idx = 0
            min_pos_spacing = np.inf
            is_global = False

        # Align lat then lon, preserving per-point exact matches on both axes so
        # adjacent NaNs never bleed onto valid grid cells during partial interp.
        if clim_lat.size >= 1 and tgt_lat.size >= 1:
            lat_order = np.argsort(clim_lat)
            lat_sorted = clim_lat[lat_order]
            pos = np.searchsorted(lat_sorted, tgt_lat)
            cand_hi = np.clip(pos, 0, lat_sorted.size - 1)
            cand_lo = np.clip(pos - 1, 0, lat_sorted.size - 1)
            dist_hi = np.abs(lat_sorted[cand_hi] - tgt_lat)
            dist_lo = np.abs(lat_sorted[cand_lo] - tgt_lat)
            use_lo = dist_lo <= dist_hi
            best_sorted = np.where(use_lo, cand_lo, cand_hi)
            best_dist = np.where(use_lo, dist_lo, dist_hi)
            lat_gaps = np.diff(lat_sorted)
            lat_spacing = np.min(lat_gaps[lat_gaps > 0.0], initial=np.inf)
            lat_atol = coordinate_tolerance(
                coordinate_roundoff(clim["lat"].values)[lat_order[best_sorted]], target["lat"].values, lat_spacing
            )
            lat_hit = np.isfinite(best_dist) & (best_dist <= lat_atol)
            if lat_hit.all():
                clim = clim.isel(lat=lat_order[best_sorted]).assign_coords(lat=target["lat"].values)
            elif clim_lat.size < 2:
                direct_lat = clim.isel(lat=lat_order[best_sorted]).assign_coords(lat=target["lat"].values)
                nan_lat = xr.full_like(direct_lat, np.nan, dtype=np.result_type(direct_lat.dtype, np.float32))
                if lat_hit.any():
                    hit_mask = xr.DataArray(lat_hit, dims="lat", coords={"lat": target["lat"].values})
                    clim = xr.where(hit_mask, direct_lat, nan_lat).transpose(*direct_lat.dims)
                else:
                    clim = nan_lat
            else:
                interp_lat = clim.interp(lat=target["lat"])
                if lat_hit.any():
                    direct_lat = clim.isel(lat=lat_order[best_sorted]).assign_coords(lat=target["lat"].values)
                    hit_mask = xr.DataArray(lat_hit, dims="lat", coords={"lat": target["lat"].values})
                    clim = xr.where(hit_mask, direct_lat, interp_lat).transpose(*interp_lat.dims)
                else:
                    clim = interp_lat

        tgt_mod = tgt_lon % 360.0
        tgt_mod = np.where(tgt_mod >= 360.0 - 1e-9, 0.0, tgt_mod)
        if lon_n >= 1 and tgt_lon.size >= 1:
            pos = np.searchsorted(lon_vals, tgt_mod)
            cand_hi = pos % lon_n
            cand_lo = (pos - 1) % lon_n
            dist_hi = np.abs(((lon_vals[cand_hi] - tgt_mod + 180.0) % 360.0) - 180.0)
            dist_lo = np.abs(((lon_vals[cand_lo] - tgt_mod + 180.0) % 360.0) - 180.0)
            use_lo = dist_lo <= dist_hi
            best_idx = np.where(use_lo, cand_lo, cand_hi)
            best_dist = np.where(use_lo, dist_lo, dist_hi)
            lon_atol = coordinate_tolerance(
                coordinate_roundoff(clim_lon_raw)[best_idx], target["lon"].values, min_pos_spacing
            )
            lon_hit = np.isfinite(best_dist) & (best_dist <= lon_atol)
            if lon_hit.all():
                clim = clim.isel(lon=best_idx).assign_coords(lon=target["lon"].values)
            elif lon_n < 2:
                direct_lon = clim.isel(lon=best_idx).assign_coords(lon=target["lon"].values)
                nan_lon = xr.full_like(direct_lon, np.nan, dtype=np.result_type(direct_lon.dtype, np.float32))
                if lon_hit.any():
                    hit_mask = xr.DataArray(lon_hit, dims="lon", coords={"lon": target["lon"].values})
                    clim = xr.where(hit_mask, direct_lon, nan_lon).transpose(*direct_lon.dims)
                else:
                    clim = nan_lon
            else:
                direct_lon = clim.isel(lon=best_idx).assign_coords(lon=target["lon"].values) if lon_hit.any() else None
                if lon_n >= 2 and not is_global:
                    start_idx = (max_gap_idx + 1) % lon_n
                    if start_idx != 0:
                        order = np.roll(np.arange(lon_n), -start_idx)
                        clim = clim.isel(lon=order)
                        lon_vals = np.asarray(clim["lon"].values, dtype=np.float64)
                    branch_start = float(lon_vals[0])
                    unwrapped = branch_start + ((lon_vals - branch_start) % 360.0)
                    tgt_mapped = branch_start + ((tgt_lon - branch_start) % 360.0)
                else:
                    unwrapped = lon_vals
                    tgt_mapped = tgt_mod

                clim = clim.assign_coords(lon=unwrapped)
                if is_global and unwrapped.size >= 2:
                    left = clim.isel(lon=slice(-1, None)).assign_coords(lon=[unwrapped[-1] - 360.0])
                    right = clim.isel(lon=slice(0, 1)).assign_coords(lon=[unwrapped[0] + 360.0])
                    clim = xr.concat([left, clim, right], dim="lon")
                lon_query = xr.DataArray(tgt_mapped, dims="lon", coords={"lon": target["lon"].values})
                interp_lon = clim.interp(lon=lon_query).assign_coords(lon=target["lon"].values)
                if direct_lon is not None:
                    hit_mask = xr.DataArray(lon_hit, dims="lon", coords={"lon": target["lon"].values})
                    clim = xr.where(hit_mask, direct_lon, interp_lon).transpose(*interp_lon.dims)
                else:
                    clim = interp_lon

    return _select_acc_dates(clim, target)


def _select_acc_dates(clim: xr.DataArray, target: xr.DataArray) -> xr.DataArray:
    if "month" in clim.dims and "time" in target.coords:
        return clim.sel(month=target["time"].dt.month).drop_vars("month", errors="ignore")
    if "dayofyear" in clim.dims and "time" in target.coords:
        doy = target["time"].dt.dayofyear
        if int(clim.sizes["dayofyear"]) == 365:
            doy = doy.clip(max=365)
        return clim.sel(dayofyear=doy).drop_vars("dayofyear", errors="ignore")
    if "time" not in clim.dims or "time" not in target.coords:
        return clim
    n_clim = int(clim.sizes["time"])
    if not hasattr(clim["time"], "dt"):
        return clim
    if n_clim == 12 and np.array_equal(np.sort(clim["time"].dt.month.values), np.arange(1, 13)):
        clim_month = clim.assign_coords(time=clim["time"].dt.month).rename({"time": "month"})
        return clim_month.sel(month=target["time"].dt.month).drop_vars("month", errors="ignore")
    if n_clim in (365, 366) and np.array_equal(np.sort(clim["time"].dt.dayofyear.values), np.arange(1, n_clim + 1)):
        clim_doy = clim.assign_coords(time=clim["time"].dt.dayofyear).rename({"time": "dayofyear"})
        doy = target["time"].dt.dayofyear
        if n_clim == 365:
            doy = doy.clip(max=365)
        return clim_doy.sel(dayofyear=doy).drop_vars("dayofyear", errors="ignore")
    return clim


def _mfm_shared_metric_names(metric_names) -> set[str]:
    names = {name for name in metric_names if name in _MFM_METRIC_NAMES}
    return names if "MFM" in names and len(names) > 1 else set()


def _metric_worker_count(num_cores, metric_count: int, pair_nbytes: int = 0) -> int:
    """Return metric-level workers bounded by configured cores and metric count."""
    if metric_count <= 1:
        return 1
    try:
        requested = int(num_cores) if num_cores is not None else 0
    except (TypeError, ValueError):
        requested = 1
    available = effective_cpu_count(os.cpu_count() or 1)
    if requested <= 0:
        requested = available
    workers = min(max(1, requested), available, metric_count)
    if pair_nbytes > 0:
        available_bytes = get_system_resources()["available_memory_gb"] * 1024**3
        # Metric reductions commonly need several pair-sized temporaries.
        memory_workers = max(1, int((available_bytes * 0.25) // (pair_nbytes * 4)))
        workers = min(workers, memory_workers)
    return workers


def _apply_pairwise_valid_mask(s: xr.DataArray, o: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
    """Mask sim/ref arrays to their shared finite support without eager loads."""
    from openbench.core.metrics import validated_pair

    return validated_pair(s, o)


def _has_any_valid_pair(s: xr.DataArray, o: xr.DataArray) -> bool:
    """Return whether sim/ref arrays share at least one finite pair."""
    valid = np.isfinite(s) & np.isfinite(o)
    try:
        any_valid = valid.any()
        if hasattr(any_valid, "compute"):
            any_valid = any_valid.compute()
        if hasattr(any_valid, "item"):
            return bool(any_valid.item())
        return bool(any_valid)
    except Exception as exc:
        logging.debug("Could not determine valid pair count before evaluation: %s", exc)
        return True


def _station_pair_coverage(s, o):
    """Count each aligned station time slot once, even with extra dimensions."""
    valid = np.isfinite(s) & np.isfinite(o)
    other = [dim for dim in valid.dims if dim != "time"]
    slots = np.atleast_1d((valid.any(dim=other) if other else valid).values)
    count = np.count_nonzero(slots)
    index = valid.indexes.get("time")
    if not count or index is None:
        return count, slots.size, None, None
    # align_station_times returns sorted labels. Read only the two endpoints.
    first = index[slots.argmax()]
    last = index[-1 - slots[::-1].argmax()]
    return count, slots.size, getattr(first, "year", None), getattr(last, "year", None)


def _scalar_plot_value(value, *, label: str, station_id: object) -> float:
    """Return a scalar value for station plot annotations without crashing on arrays."""
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        logging.warning("Station %s %s is not numeric; using NaN for station plot", station_id, label)
        return float("nan")
    if array.size == 0:
        logging.warning("Station %s %s is empty; using NaN for station plot", station_id, label)
        return float("nan")
    if array.size == 1:
        return float(array.reshape(-1)[0])
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        logging.warning("Station %s %s has no finite values; using NaN for station plot", station_id, label)
        return float("nan")
    logging.warning(
        "Station %s %s returned %d values for a scalar plot annotation; using finite mean",
        station_id,
        label,
        array.size,
    )
    return float(np.nanmean(finite))


def _station_scalar_value(value, *, label: str, station_id: object) -> float:
    """Return a station aggregate as a scalar, rejecting ambiguous arrays."""
    array = np.asarray(value, dtype=float)
    if array.size != 1:
        raise ValueError(f"Station {station_id} {label} must be scalar after time reduction; got shape {array.shape}")
    return float(array.reshape(-1)[0])


def _grid_output_array(value, template: xr.DataArray, name: str, *, sim=None) -> xr.DataArray:
    """Return a named grid output without squeezing singleton lat/lon axes."""
    if isinstance(value, xr.DataArray):
        da = value.rename(name)
    else:
        spatial = template
        drop = {dim: 0 for dim in spatial.dims if dim not in {"lat", "lon"}}
        if drop:
            spatial = spatial.isel(drop=True, **drop)
        data = np.asarray(value)
        if data.shape == ():
            da = xr.full_like(spatial, float(data), dtype=float).rename(name)
        else:
            da = xr.DataArray(data, coords=[template.lat, template.lon], dims=["lat", "lon"], name=name)

    squeeze_dims = [dim for dim, size in da.sizes.items() if size == 1 and dim not in {"lat", "lon"}]
    if squeeze_dims:
        da = da.squeeze(squeeze_dims, drop=True)
    if "lat" in da.dims and "lon" in da.dims:
        da = da.transpose("lat", "lon", ...)
    # xarray reductions may drop the units or copy the original physical
    # variable's attributes onto an unrelated statistic, depending on version.
    unit = result_unit_kind(name)
    if unit is not None:
        da.attrs = {"long_name": name}
        if unit in {"input", "squared"}:
            source = template.attrs.get("units") or (sim.attrs.get("units") if sim is not None else None)
            unit = f"({source})^2" if source and unit == "squared" else source
        if unit:
            da.attrs["units"] = unit
    for axis in ("lat", "lon"):
        if axis in da.coords and axis in template.coords and template[axis].attrs:
            da[axis].attrs = template[axis].attrs.copy()
    return da


class _TaskMetrics(metrics, scores):
    """Share read-only inputs and composite calculations only inside one evaluation."""

    metrics: list[str]
    scores: list[str]
    _prepared_pair: tuple[xr.DataArray, xr.DataArray] | None

    def _validate_inputs(self, s, o):
        pair = getattr(self, "_prepared_pair", None)
        if pair is not None and s is pair[0] and o is pair[1]:
            return pair
        return super()._validate_inputs(s, o)

    def _unmasked_metrics(self, s, o):
        # Persistence needs obs[t-1] even when sim[t-1] is missing. Compute
        # from the aligned pair before masking either series at that time.
        return {name: getattr(self, name)(s, o) for name in ("cp", "Persistence_SS") if name in self.metrics}

    def _shared_metrics(self, s, o):
        shared: dict[str, xr.DataArray] = {}
        names = _mfm_shared_metric_names(self.metrics)
        if names:
            components = self._MFM_shared_components(s, o)
            shared.update((name, components[name]) for name in names)
        if "rSpearman" in self.metrics and "KGEnp" in self.metrics:
            shared["rSpearman"], shared["KGEnp"] = self._rank_metrics(s, o)
        peaks = ("PeakTimingError", "PeakTimingMatchRate")
        if all(name in self.metrics for name in peaks):
            from openbench.core._hydrology_extreme_metrics import peak_timing_stats

            shared.update(zip(peaks, peak_timing_stats(s, o), strict=True))
        return shared


class Evaluation_grid(_TaskMetrics):
    def _calculate_metric(self, s, o, metric, shared_metrics=None):
        """Helper method for parallel metric calculation."""
        if not hasattr(self, metric):
            logging.error("No such metric: %s; skipping", metric)
            return None
        if metric in _ENSEMBLE_METRICS and getattr(self, "_ensemble_sim", None) is not None:
            s, o = self._ensemble_sim, self._ensemble_obs
        prepared = shared_metrics[metric] if shared_metrics is not None and metric in shared_metrics else None
        self.process_metric(metric, s, o, prepared=prepared)
        return metric

    def __init__(self, info, fig_nml):
        self.name = "Evaluation_grid"
        self.version = "0.1"
        self.release = "0.1"
        self.date = "Mar 2023"
        self.author = "Zhongwang Wei / zhongwang007@gmail.com"
        self.__dict__.update(info)

        if getattr(self, "metrics", None):
            self.metrics = metrics_for_variable(getattr(self, "item", ""), self.metrics)
        self.fig_nml = fig_nml
        os.makedirs(self.casedir, exist_ok=True)

        # NOTE: the previous modular evaluation-engine experiment was not
        # wired into runtime execution. The active evaluation path is kept
        # here rather than shadowed by an unused public engine abstraction.

        if _HAS_OUTPUT_MANAGER:
            self.output_manager = create_output_manager(self.casedir)
            logging.debug("Output manager initialized")
        else:
            self.output_manager = None

        logging.info(" ")
        logging.info("╔═══════════════════════════════════════════════════════════════╗")
        logging.info("║                Evaluation processes starting!                 ║")
        logging.info("╚═══════════════════════════════════════════════════════════════╝")
        logging.info(" ")

    def _align_grid_times(self, s, o):
        """Align grid evaluation times without silently pairing mismatched timestamps."""
        if "time" not in s.coords or "time" not in o.coords:
            return s, o
        if len(s["time"]) == len(o["time"]) and np.array_equal(s["time"].values, o["time"].values):
            return s, o

        message = (
            f"time coordinate mismatch for {getattr(self, 'item', 'grid evaluation')} "
            f"(ref={len(o['time'])}, sim={len(s['time'])})"
        )
        if getattr(self, "time_alignment", "intersection") == "strict":
            raise ValueError(message)

        o_aligned, s_aligned = xr.align(o, s, join="inner")
        if "time" in o_aligned.sizes and o_aligned.sizes["time"] == 0:
            raise ValueError(f"{message}: no overlapping timestamps")
        logging.warning("%s; using %d overlapping timestamps", message, o_aligned.sizes.get("time", 0))
        return s_aligned, o_aligned

    def _save_metric_array(self, metric, pb_da, vkey=""):
        # ponytail: compute before HDF5 write; lazy source reads inside to_netcdf can hang on Windows/netCDF4.
        pb_da = pb_da.load()

        if self.output_manager:
            filename = f"{self.item}_ref_{self.ref_source}_sim_{self.sim_source}_{metric}{vkey}"
            metadata = {
                "metric": metric,
                "item": self.item,
                "ref_source": self.ref_source,
                "sim_source": self.sim_source,
                "variable_key": vkey,
            }
            self.output_manager.save_data(pb_da, "metrics", filename, "netcdf", metadata)
        else:
            output_path = os.path.join(
                self.casedir,
                "metrics",
                f"{self.item}_ref_{self.ref_source}_sim_{self.sim_source}_{metric}{vkey}.nc",
            )
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            _write_netcdf_atomic(pb_da, output_path)
            logging.info(f"Saved metric {metric} to {output_path}")

    def _save_inundation_spatial_csi(self, s, o, vkey=""):
        """Write per-time spatial IoU and its area-time pooled summary.

        Unlike the registered raster metric, these are spatial overlap scores
        computed across all valid domain cells at each matching timestamp.
        """
        if self.item != "Inundation_Fraction":
            raise ValueError("Inundation_CSI is defined for Inundation_Fraction only")
        result = inundation_spatial_csi(s, o).load()
        frame = result.to_dataframe().reset_index()
        frame["threshold_fraction"] = 0.05
        hits = float(result["hit_weight"].sum().item())
        false_alarms = float(result["false_alarm_weight"].sum().item())
        misses = float(result["miss_weight"].sum().item())
        union = hits + false_alarms + misses
        n_defined = int(np.isfinite(result["CSI_spatial"]).sum().item())
        summary = pd.DataFrame(
            [
                {
                    "threshold_fraction": 0.05,
                    "CSI_spatial_pooled": hits / union if union > 0 else np.nan,
                    "CSI_spatial_mean": float(result["CSI_spatial"].mean(skipna=True).item()) if n_defined else np.nan,
                    "n_defined_times": n_defined,
                    "n_total_times": int(result.sizes["time"]),
                }
            ]
        )
        stem = f"{self.item}_ref_{self.ref_source}_sim_{self.sim_source}_Inundation_CSI{vkey}"
        target_dir = os.path.join(self.casedir, "metrics")
        os.makedirs(target_dir, exist_ok=True)
        for filename, data in (
            (stem + "_spatial_timeseries.csv", frame),
            (stem + "_spatial_summary.csv", summary),
        ):
            path = os.path.join(target_dir, filename)
            _write_file_atomic(path, lambda tmp, table=data: table.to_csv(tmp, index=False), suffix=".tmp.csv")
            logging.info("Saved spatial inundation CSI to %s", path)

    def _save_extra_threshold_window_metrics(self, metric, s, o, vkey=""):
        """Write secondary fields first so the primary records only completed variants."""
        thresholds = [float(v) for v in _forecast_options(getattr(self, "forecast_threshold", None), 0.1)]
        windows: list[int | None] = [None]
        if metric == "FSS":
            windows = [int(v) for v in _forecast_options(getattr(self, "fss_window", None), 3)]
        units = o.attrs.get("units") or s.attrs.get("units")
        primary: dict[str, float | str] = {"forecast_threshold": thresholds[0]}
        if windows[0] is not None:
            primary["fss_window"] = windows[0]
        if units:
            primary["threshold_units"] = units
        variants = []
        for thr in thresholds:
            for win in windows:
                if (thr, win) == (thresholds[0], windows[0]):
                    continue
                suffix = _threshold_tag(thr)
                attrs = dict(primary, forecast_threshold=thr)
                if win is not None:
                    suffix += f"_w{win}"
                    attrs["fss_window"] = win
                    value = self.FSS(s, o, threshold=thr, window=win)
                else:
                    value = getattr(self, metric)(s, o, threshold=thr)
                field = _grid_output_array(value, o, metric, sim=s)
                field.attrs.update(attrs)
                self._save_metric_array(metric, field, vkey + suffix)
                variants.append(suffix)
        primary["forecast_variants"] = json.dumps(variants)
        return primary

    def process_metric(self, metric, s, o, vkey="", *, prepared=None):
        if prepared is None:
            prepared = _grid_output_array(getattr(self, metric)(s, o), o, metric, sim=s)
        if metric in _THRESHOLD_METRICS or metric == "FSS":
            prepared = prepared.assign_attrs(self._save_extra_threshold_window_metrics(metric, s, o, vkey))
        # Preserve the two-argument writer contract for unsuffixed batch results.
        suffix = (vkey,) if vkey else ()
        self._save_metric_array(metric, prepared, *suffix)
        if metric == "Inundation_CSI":
            self._save_inundation_spatial_csi(s, o, *suffix)

    def _prepare_shared_metrics(self, s, o):
        shared = self._shared_metrics(s, o)
        return xr.Dataset({name: _grid_output_array(value, o, name) for name, value in shared.items()}).load()

    def _process_metrics_in_order(self, s, o, shared_ds=None):
        if shared_ds is None:
            shared_ds = self._prepare_shared_metrics(s, o)

        for metric in self.metrics:
            self._calculate_metric(s, o, metric, shared_ds)

    def _process_chunked_metrics(self, s, o, shared, workers):
        """Share Dask input reads and finish each batch before opening output files."""
        import dask

        for start in range(0, len(self.metrics), workers):
            batch = self.metrics[start : start + workers]
            fields = {}
            for name in batch:
                if name in shared:
                    fields[name] = shared[name]
                elif hasattr(self, name):
                    if name in _ENSEMBLE_METRICS and getattr(self, "_ensemble_sim", None) is not None:
                        s_in, o_in = self._ensemble_sim, self._ensemble_obs
                    else:
                        s_in, o_in = s, o
                    fields[name] = _grid_output_array(getattr(self, name)(s_in, o_in), o_in, name, sim=s_in)
            # Separate threaded reductions from serialized NetCDF writes. Writing
            # from a metric worker can otherwise block another worker's HDF5 read.
            (ready,) = dask.compute(fields, num_workers=workers)
            for name in batch:
                self._calculate_metric(s, o, name, ready)

    def _process_scores(self, s, o):
        shared = {}
        if "Overall_Score" in self.scores and set(NAMES).intersection(self.scores):
            total, components = self._overall_score_details(s, o)
            # Compute the reduced fields together so Dask shares the upstream graph.
            fields = xr.Dataset({name: field for name, (field, _) in zip(NAMES, components, strict=True)})
            fields["Overall_Score"] = total
            fields.load()
            shared = {name: fields[name] for name in NAMES}
            shared["Overall_Score"] = (
                fields["Overall_Score"],
                [(fields[name], weight) for name, (_, weight) in zip(NAMES, components, strict=True)],
            )
        for score in self.scores:
            if not hasattr(self, score):
                logging.error("No such score: %s; skipping", score)
                continue
            logging.info("Calculating score: %s", score)
            if score in shared:
                self.process_score(score, s, o, prepared=shared[score])
            else:
                self.process_score(score, s, o)

    def process_score(self, score, s, o, vkey="", *, prepared=None):
        diagnostics = None
        if score == "Overall_Score":
            pb, components = prepared if prepared is not None else self._overall_score_details(s, o)
            with optional_diagnostics(self):
                paired_s, paired_o = xr.align(s, o, join="inner")
                paired = (np.isfinite(paired_s) & np.isfinite(paired_o)).any("time")
                diagnostics = prepare_diagnostics([a for a, _ in components], pb, paired)
                pb = diagnostics.Overall_Score
        else:
            pb = prepared if prepared is not None else getattr(self, score)(s, o)
        pb_da = _grid_output_array(pb, o, score)
        # ponytail: compute before HDF5 write; lazy source reads inside to_netcdf can hang on Windows/netCDF4.
        pb_da = pb_da.load()

        if self.output_manager:
            filename = f"{self.item}_ref_{self.ref_source}_sim_{self.sim_source}_{score}{vkey}"
            metadata = {
                "score": score,
                "item": self.item,
                "ref_source": self.ref_source,
                "sim_source": self.sim_source,
                "variable_key": vkey,
            }
            self.output_manager.save_data(pb_da, "scores", filename, "netcdf", metadata)
        else:
            output_path = os.path.join(
                self.casedir, "scores", f"{self.item}_ref_{self.ref_source}_sim_{self.sim_source}_{score}{vkey}.nc"
            )
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            _write_netcdf_atomic(pb_da, output_path)
            logging.info(f"Saved score {score} to {output_path}")

        if diagnostics is not None:
            with optional_diagnostics(self):
                write_diagnostics(self, diagnostics, vkey=vkey)

    def make_Evaluation(self, **kwargs):
        ref_ds = None
        sim_ds = None
        try:
            ref_path = getattr(self, "ref_file_override", None) or os.path.join(
                self.casedir, "data", f"{self.item}_ref_{self.ref_source}_{self.ref_varname}.nc"
            )
            sim_path = os.path.join(self.casedir, "data", f"{self.item}_sim_{self.sim_source}_{self.sim_varname}.nc")

            ref_ds = open_dataset_chunked(ref_path)
            sim_ds = open_dataset_chunked(sim_path)
            # Resolve the variable robustly: a fallback/convert may have stored
            # the data under the relabelled item name (e.g. Net_Ecosystem_Exchange)
            # rather than the configured varname (e.g. f_respc). Flat files hold a
            # single data variable, so fall back to the item name / sole variable.
            from openbench.util.names import select_data_array

            o = select_data_array(ref_ds, self.ref_varname, self.item)
            s = select_data_array(sim_ds, self.sim_varname, self.item)
            # Check original axes before float32 rounding or inner joins can
            # hide a grid mismatch or copy the other input's time index.
            if "PeakTimingError" in self.metrics or "PeakTimingMatchRate" in self.metrics:
                validate_time_pair(s, o, require_dates=True)
            if "Inundation_CSI" in self.metrics:
                validate_inundation_grid(s, o)
            o = Convert_Type.convert_nc(o, preserve_coords=True)
            s = Convert_Type.convert_nc(s, preserve_coords=True)
            s, o = snap_spatial_coords(s, o)

            if _HAS_CLIMATOLOGY:
                original_metrics = self.metrics.copy() if hasattr(self.metrics, "copy") else list(self.metrics)
                original_scores = self.scores.copy() if hasattr(self.scores, "copy") else list(self.scores)

                all_evaluations = list(self.metrics) + list(self.scores)

                compare_tim_res = getattr(self, "compare_tim_res", None)
                syear = getattr(self, "syear", None)
                if syear:
                    try:
                        syear = int(syear)
                    except (ValueError, TypeError):
                        syear = None

                o_clim, s_clim, supported_evaluations = process_climatology_evaluation(
                    ref_ds,
                    sim_ds,
                    all_evaluations,
                    compare_tim_res=compare_tim_res,
                    syear=syear,
                    ref_tim_res=getattr(self, "ref_tim_res", None),
                    sim_tim_res=getattr(self, "sim_tim_res", None),
                )

                if o_clim is not None and s_clim is not None:
                    logging.info("=" * 80)
                    logging.info("CLIMATOLOGY EVALUATION MODE DETECTED")
                    logging.info("=" * 80)

                    o = select_data_array(o_clim, self.ref_varname, self.item)
                    s = select_data_array(s_clim, self.sim_varname, self.item)
                    o = Convert_Type.convert_nc(o, preserve_coords=True)
                    s = Convert_Type.convert_nc(s, preserve_coords=True)
                    s, o = snap_spatial_coords(s, o)

                    supported_set = set(supported_evaluations)
                    skipped_metrics = set(original_metrics) - supported_set
                    skipped_scores = set(original_scores) - supported_set
                    if skipped_metrics:
                        raise ValueError(
                            f"Unsupported climatology metric(s) requested for {self.item}: {sorted(skipped_metrics)}"
                        )

                    if skipped_scores:
                        raise ValueError(
                            f"Unsupported climatology score(s) requested for {self.item}: {sorted(skipped_scores)}"
                        )

                    # Update metrics and scores after validating that no
                    # user-requested evaluation was silently dropped.
                    self.metrics = [m for m in self.metrics if m in supported_set]
                    self.scores = [sc for sc in self.scores if sc in supported_set]

                    logging.info("=" * 80)
                else:
                    s, o = self._align_grid_times(s, o)
            else:
                s, o = self._align_grid_times(s, o)

            if self.item == "Terrestrial_Water_Storage_Change":
                logging.info("Processing Terrestrial Water Storage Change...")
                # Calculate time difference on a derived object. Do not mutate
                # the source array view or write back to the preprocessed file;
                # repeated evaluations must not permanently re-difference TWS.
                s = s - s.shift(time=1)

            ens_dim = self._ensemble_dim(s)
            prev_ensemble_sim = getattr(self, "_ensemble_sim", None)
            prev_ensemble_obs = getattr(self, "_ensemble_obs", None)
            prev_climatology = getattr(self, "climatology", None)
            self._ensemble_sim = None
            self._ensemble_obs = None
            if ens_dim is not None:
                self._ensemble_sim = s
                self._ensemble_obs = o
                s = finite_ensemble_mean(s, ens_dim)
                logging.info(
                    "Detected ensemble dimension %r (size=%d); routing %s to ensemble members and deterministic metrics to ensemble mean",
                    ens_dim,
                    int(self._ensemble_sim.sizes[ens_dim]),
                    sorted(_ENSEMBLE_METRICS.intersection(self.metrics)),
                )

            clim_file = getattr(self, "climatology_file", None)
            if clim_file and "ACC" in self.metrics:
                self.climatology = _load_climatology_for_acc(
                    clim_file,
                    o,
                    item=getattr(self, "item", None),
                    preferred_vars=(getattr(self, "ref_varname", None), getattr(self, "sim_varname", None)),
                )

            if not _has_any_valid_pair(s, o):
                logging.warning(
                    "Skipping %s evaluation for sim=%s ref=%s: no shared finite sim/ref pairs",
                    self.item,
                    self.sim_source,
                    self.ref_source,
                )
                return

            logging.info("=" * 80)

            # Parallel processing of metrics if configured and beneficial.
            # Honor project.num_cores instead of the old hard-coded max=4.
            pair_nbytes = int(s.nbytes + o.nbytes)
            if self._ensemble_sim is not None:
                pair_nbytes = int(self._ensemble_sim.nbytes + o.nbytes)
            metric_workers = _metric_worker_count(
                getattr(self, "num_cores", 1),
                len(self.metrics),
                pair_nbytes,
            )
            unmasked = self._unmasked_metrics(s, o)
            if len(self.metrics) + len(self.scores) > 1 or "Overall_Score" in self.scores:
                s, o = self._prepared_pair = _apply_pairwise_valid_mask(s, o)
            shared_metrics = self._prepare_shared_metrics(s, o)
            # Keep lazy reductions in their batch so they share source reads.
            for name, field in unmasked.items():
                shared_metrics[name] = _grid_output_array(field, o, name)
            if metric_workers > 1 and (s.chunks is not None or o.chunks is not None):
                self._process_chunked_metrics(s, o, shared_metrics, metric_workers)
            elif _HAS_PARALLEL_ENGINE and metric_workers > 1:
                logging.info("Processing %d metrics in parallel with %d worker(s)", len(self.metrics), metric_workers)
                from functools import partial

                metric_func = partial(self._calculate_metric, s, o, shared_metrics=shared_metrics)
                metric_results = parallel_map(
                    metric_func,
                    self.metrics,
                    task_name="Calculating metrics",
                    show_progress=False,
                    max_workers=metric_workers,
                    backend="threading",
                )
                for metric, result in zip(self.metrics, metric_results):
                    if result is not None:
                        logging.info(f"Calculated metric: {metric}")
            else:
                # Sequential processing — log + skip unknown metrics to
                # match the parallel path (which never sys.exits). A typo
                # in one metric name should not abort an entire run.
                self._process_metrics_in_order(s, o, shared_metrics)

            self._process_scores(s, o)

            logging.info("=" * 80)
            make_plot_index_grid(self)
        finally:
            self._prepared_pair = None
            self._ensemble_sim = locals().get("prev_ensemble_sim", None)
            self._ensemble_obs = locals().get("prev_ensemble_obs", None)
            if "prev_climatology" in locals():
                self.climatology = prev_climatology
            if ref_ds is not None:
                ref_ds.close()
            if sim_ds is not None:
                sim_ds.close()
            gc.collect()  # Final cleanup


class Evaluation_stn(_TaskMetrics):
    sim_varname: str | list[str]
    ref_varname: str | list[str]

    def __init__(self, info, fig_nml):
        self.name = "Evaluation_point"
        self.version = "0.1"
        self.release = "0.1"
        self.date = "Mar 2023"
        self.author = "Zhongwang Wei / zhongwang007@gmail.com"
        self.fig_nml = fig_nml
        self.__dict__.update(info)

        if getattr(self, "metrics", None):
            self.metrics = metrics_for_variable(getattr(self, "item", ""), self.metrics)
        if isinstance(self.sim_varname, str):
            self.sim_varname = [self.sim_varname]
        if isinstance(self.ref_varname, str):
            self.ref_varname = [self.ref_varname]

        # See note in `__init__` of EvaluationGrid above — the modular
        # engine was never actually used; the dead station-side
        # assignment is removed for the same reason.

        if _HAS_OUTPUT_MANAGER:
            self.output_manager = create_output_manager(self.casedir)
            logging.debug("Output manager initialized")
        else:
            self.output_manager = None

        logging.info("Evaluation processes starting!")
        logging.info("=======================================")
        logging.info(" ")
        logging.info(" ")

    @staticmethod
    def _normalize_var_selector(selector):
        if isinstance(selector, (list, tuple)):
            return list(selector)
        if isinstance(selector, np.ndarray):
            return selector.tolist()
        return [selector]

    def _load_station_dataset(self, dataset, datasource):
        attr_name = "ref_varname" if datasource == "ref" else "sim_varname"
        selector = getattr(self, attr_name)
        selector_list = self._normalize_var_selector(selector)

        if not selector_list:
            raise KeyError(f"Variable selector for {attr_name} is empty")

        try:
            return dataset[selector_list]
        except KeyError:
            item = getattr(self, "item", None)
            if len(selector_list) == 1 and item and item in dataset.data_vars:
                logging.debug(
                    "Variable '%s' is absent from %s station data; using derived evaluation variable '%s'",
                    selector_list[0],
                    datasource,
                    item,
                )
                return dataset[[item]]

            fallback = self._apply_station_custom_filter(dataset, datasource, attr_name, selector_list[0])
            if fallback is not None:
                return fallback

            data_vars = list(dataset.data_vars)
            if len(data_vars) == 1 and getattr(self, "allow_station_single_variable_fallback", False):
                logging.warning(
                    "Variable '%s' not found in %s dataset; using sole variable '%s'",
                    selector_list[0],
                    datasource,
                    data_vars[0],
                )
                return dataset[data_vars]

            available_vars = data_vars + list(dataset.coords)
            logging.error(
                "Variable '%s' not found in %s dataset. Available variables: %s",
                selector_list[0],
                datasource,
                available_vars,
            )
            raise

    def _apply_station_custom_filter(self, dataset, datasource, attr_name, canonical_name):
        source = self.sim_source if datasource == "sim" else self.ref_source
        try:
            model = getattr(self, f"{source}_model")
        except AttributeError:
            model = source

        from openbench.data.custom import variable_filter

        _, custom_filter = variable_filter(model)
        if custom_filter is None:
            return None

        attr_value = getattr(self, attr_name)
        attr_is_sequence = isinstance(attr_value, (list, tuple, np.ndarray))
        original_attr = list(attr_value) if attr_is_sequence else attr_value

        try:
            logging.warning(
                "Variable '%s' missing in %s dataset for %s; applying custom fallback",
                canonical_name,
                datasource,
                model,
            )
            _, filtered_data = custom_filter(self, dataset)
            if filtered_data is None:
                return None
            if isinstance(filtered_data, xr.Dataset):
                filtered_data = requested_station_field(filtered_data, getattr(self, attr_name))
            if not isinstance(filtered_data, xr.DataArray):
                filtered_data = xr.DataArray(filtered_data)
            return filtered_data.to_dataset(name=canonical_name)
        finally:
            if attr_is_sequence:
                setattr(self, attr_name, list(original_attr))
            else:
                setattr(self, attr_name, original_attr)

    def _normalize_time_coordinate(self, data_array):
        return normalize_station_time(data_array, getattr(self, "compare_tim_res", ""))

    def _align_station_times(self, s, o, station_id):
        return align_station_times(s, o, station_id, getattr(self, "compare_tim_res", ""))

    def _read_station_pair(self, station_list, iik):
        sim_ds = None
        ref_ds = None
        try:
            sim_path = os.path.join(
                self.casedir,
                "data",
                f"stn_{self.ref_source}_{self.sim_source}",
                f"{self.item}_sim_{station_list['ID'][iik]}_{station_list['use_syear'][iik]}_{station_list['use_eyear'][iik]}.nc",
            )
            ref_path = os.path.join(
                self.casedir,
                "data",
                f"stn_{self.ref_source}_{self.sim_source}",
                f"{self.item}_ref_{station_list['ID'][iik]}_{station_list['use_syear'][iik]}_{station_list['use_eyear'][iik]}.nc",
            )

            if not os.path.exists(sim_path) or not os.path.exists(ref_path):
                missing = [path for path in (sim_path, ref_path) if not os.path.exists(path)]
                reasons = []
                for path in missing:
                    marker = Path(path).with_suffix(".skip.txt")
                    if not marker.is_file():
                        raise FileNotFoundError(
                            f"Preprocessed station data missing without a recorded data gap: {path}"
                        )
                    reasons.append(f"{Path(path).name}: {marker.read_text(encoding='utf-8')}")
                raise StationDataUnavailable("; ".join(reasons))

            # Open datasets (station files are small, no chunking needed)
            sim_key, ref_key = station_field_key(sim_path), station_field_key(ref_path)
            sim_ds = open_dataset_chunked(sim_path, use_chunking=False)
            ref_ds = open_dataset_chunked(ref_path, use_chunking=False)
            remember_station_field(sim_key, sim_ds)
            remember_station_field(ref_key, ref_ds)
            s_ds = self._load_station_dataset(sim_ds, "sim")
            o_ds = self._load_station_dataset(ref_ds, "ref")
            from openbench.data.vertical_datum import harmonize_station_vertical_datum

            if (
                getattr(self, "ref_vertical_datum", None) is not None
                or getattr(self, "sim_vertical_datum", None) is not None
            ):
                station = {key: station_list[key][iik] for key in ("ref_lat", "ref_lon") if key in station_list}
                s_ds, o_ds = harmonize_station_vertical_datum(
                    s_ds,
                    o_ds,
                    sim_config=getattr(self, "sim_vertical_datum", None),
                    ref_config=getattr(self, "ref_vertical_datum", None),
                    station=station,
                    item=self.item,
                )
            s = dataset_to_dataarray(s_ds)
            o = dataset_to_dataarray(o_ds)
            # Keep even a single time step indexed so data-gap checks still apply.
            s = s.squeeze([dim for dim in s.dims if dim != "time" and s.sizes[dim] == 1])
            o = o.squeeze([dim for dim in o.dims if dim != "time" and o.sizes[dim] == 1])

            # Align by common timestamps to avoid dimension conflicts
            station_id = station_list["ID"][iik]
            s, o = self._align_station_times(s, o, station_id)
            return s.load(), o.load(), sim_ds.attrs.get("native_id", "")
        finally:
            if sim_ds is not None:
                sim_ds.close()
            if ref_ds is not None:
                ref_ds.close()

    def make_evaluation_parallel(self, station_list, iik):
        try:
            s, o, native_id = self._read_station_pair(station_list, iik)
            station_id = station_list["ID"][iik]
            plot_row = (station_list, iik) if getattr(self, "station_plots", True) else None
            result = self._station_pair_metrics(s, o, station_id, plot_row=plot_row)
            if "qresv_in_zero_with_positive_obs" in result:
                result["qresv_in_native_id"] = native_id
            return result
        except StationDataUnavailable as exc:
            return {"_skip_reason": str(exc)}

    def _station_pair_metrics(self, s, o, station_id, *, plot_row=None):
        """Score one aligned station pair, optionally plotting the original evaluation."""
        row: dict[str, object] = {}
        if getattr(self, "_collect_pair_coverage", False):
            coverage = _station_pair_coverage(s, o)
            row["_pair_coverage"] = coverage
            if not coverage[0]:
                return {**row, "_skip_reason": "no shared finite sim/ref pairs"}
        elif not _has_any_valid_pair(s, o):
            raise StationDataUnavailable("no shared finite sim/ref pairs")
        s, o, columns, components = self._station_reductions(s, o)
        row.update(self._station_result(columns, components, station_id))
        if self._diagnose_reservoir_inflow():
            # This describes only the dates scored here, including a restricted comparison window.
            sim = s.values
            row["qresv_in_zero_with_positive_obs"] = bool(np.all(sim[np.isfinite(sim)] == 0) and np.any(o.values > 0))
        # One high-resolution figure per station is most of a large station
        # run; project.station_plots: false keeps the metrics and skips it.
        if plot_row is not None:
            station_list, iik = plot_row
            if "ref_lat" in station_list:
                lat_lon = [station_list["ref_lat"][iik], station_list["ref_lon"][iik]]
            else:
                lat_lon = [station_list["sim_lat"][iik], station_list["sim_lon"][iik]]
            plot_stn(
                self,
                s,
                o,
                station_id,
                self.ref_varname,
                _scalar_plot_value(row["RMSE"], label="RMSE", station_id=station_id),
                _scalar_plot_value(row["KGESS"], label="KGESS", station_id=station_id),
                _scalar_plot_value(row["correlation"], label="correlation", station_id=station_id),
                lat_lon,
            )
        return row

    def _station_reductions(self, s, o):
        """Reduce over time only. The station network is scored after all batches return."""
        try:
            # Accumulate long, gappy hourly series in double precision.
            s, o = s.astype(np.float64, copy=False), o.astype(np.float64, copy=False)
            unmasked = self._unmasked_metrics(s, o)
            s, o = self._prepared_pair = _apply_pairwise_valid_mask(s, o)

            columns = {}
            score_names = getattr(self, "scores", []) or []
            if "nSpatialScore" in score_names or "Overall_Score" in score_names:
                columns["_station_sim_mean"] = self._spatial_time_mean(s).values
                columns["_station_ref_mean"] = self._spatial_time_mean(o).values
            shared = self._shared_metrics(s, o)
            shared.update(unmasked)
            # Keep custom metrics on their normal dispatch path.
            if all(
                getattr(getattr(self, name), "__func__", None) is getattr(metrics, name)
                for name in ("KGE", "KGESS", "correlation")
            ):
                kge, corr = self._kge_and_correlation(s, o)
                shared.update(KGE=kge, KGESS=self._kgess(kge), correlation=corr)
            for metric in dict.fromkeys(("KGESS", "RMSE", "correlation", *self.metrics)):
                if not hasattr(self, metric):
                    raise ValueError(f"No such metric: {metric}")
                value = shared[metric] if metric in shared else getattr(self, metric)(s, o)
                columns[metric] = np.nan if value is None else getattr(value, "values", value)

            components = self._overall_nonspatial_components(s, o) if "Overall_Score" in score_names else []
            by_name = {name: value for name, (value, _) in zip(NAMES, components)}
            for score in score_names:
                if not hasattr(self, score):
                    raise ValueError(f"No such score: {score}")
                if score in ("nSpatialScore", "Overall_Score"):
                    # Reserve the requested CSV column order until the network is scored.
                    columns[score] = None
                    continue
                value = by_name[score] if score in by_name else getattr(self, score)(s, o)
                columns[score] = np.nan if value is None else getattr(value, "values", value)
            return s, o, columns, components
        finally:
            self._prepared_pair = None

    def _station_result(self, columns, components, station_id, index=None):
        # Match DataArray.values on a scalar. Pandas otherwise infers float64
        # columns that convert_Frame rounds to float32 before export.
        row = (
            columns
            if index is None
            else {key: np.asarray(value[index]) if value is not None else None for key, value in columns.items()}
        )
        for key in ("_station_sim_mean", "_station_ref_mean"):
            if key in row:
                row[key] = _station_scalar_value(row[key], label=key, station_id=station_id)
        if "nSpatialScore" in (getattr(self, "scores", None) or []):
            row["nSpatialScore"] = np.nan
        if components:
            values = [
                _station_scalar_value(
                    component.values if index is None else component.values[index], label=name, station_id=station_id
                )
                for name, (component, _) in zip(NAMES, components)
            ]
            row["_overall_components"] = values
            row["Overall_Score"], row["_overall_nonspatial_numerator"], row["_overall_nonspatial_denominator"] = (
                self._weighted_score_components((value, weight) for value, (_, weight) in zip(values, components))
            )
        return row

    def _diagnose_reservoir_inflow(self):
        return getattr(self, "item", None) == "Dam_Inflow" and str(self.sim_varname[0]).casefold() == "qresv_in"

    def _can_batch_stations(self):
        # Only known time reductions can discard per-station auxiliary coordinates.
        if (
            getattr(self, "station_plots", True)
            or self._diagnose_reservoir_inflow()
            or getattr(self._station_pair_metrics, "__func__", None) is not Evaluation_stn._station_pair_metrics
            or getattr(self.make_evaluation_parallel, "__func__", None) is not Evaluation_stn.make_evaluation_parallel
        ):
            return False
        supported = {
            "bias",
            "RMSE",
            "correlation",
            "KGESS",
            "KGE",
            "cp",
            "NSE",
            "MSE",
            "mean_absolute_error",
            "percent_bias",
        } | _MFM_METRIC_NAMES
        names = set(self.metrics) | {"KGESS", "RMSE", "correlation", "KGE"}
        requested = set(getattr(self, "scores", None) or [])
        if "Overall_Score" in requested:
            requested.update(NAMES)
        elif requested & {"nPhaseScore", "nIavScore"}:
            # Standalone seasonal scores use separate groupby reductions.
            return False
        if names & _MFM_METRIC_NAMES:
            names.update(_MFM_METRIC_NAMES)
        return (
            names <= supported
            and requested <= {*NAMES, "Overall_Score"}
            and all(
                getattr(getattr(self, name), "__func__", None) is getattr(owner, name)
                for owner, keys in ((metrics, names), (scores, requested))
                for name in keys
            )
        )

    def _evaluate_station_batch(self, frame):
        """Group consecutive equal clocks without padding or resampling different windows."""
        # At most 2 MiB of float64 input pairs per reduction, before masks and temporaries.
        max_slots = 131072
        results: list[dict[str, object]] = [{} for _ in range(len(frame))]
        pending: list[tuple[int, xr.DataArray, xr.DataArray]] = []

        def flush():
            if not pending:
                return
            if len(pending) == 1:
                i, s, o = pending.pop()
                results[i] = self._station_pair_metrics(s, o, frame["ID"][i])
                return
            coords = {"time": pending[0][1].indexes["time"]}
            dims = ("station", "time")
            sim = xr.DataArray(np.stack([s.values for _, s, _ in pending]), dims=dims, coords=coords)
            obs = xr.DataArray(np.stack([o.values for _, _, o in pending]), dims=dims, coords=coords)
            _, _, columns, components = self._station_reductions(sim, obs)
            for j, (i, _, _) in enumerate(pending):
                results[i].update(self._station_result(columns, components, frame["ID"][i], j))
            pending.clear()

        for i in range(len(frame)):
            try:
                s, o, _ = self._read_station_pair(frame, i)
                if not (
                    s.dims == o.dims == ("time",)
                    and isinstance(s.indexes.get("time"), pd.DatetimeIndex)
                    and s.indexes["time"].equals(o.indexes.get("time"))
                    and s.size <= max_slots
                ):
                    results[i] = self._station_pair_metrics(s, o, frame["ID"][i])
                    continue
                coverage = _station_pair_coverage(s, o)
                results[i]["_pair_coverage"] = coverage
                if not coverage[0]:
                    results[i]["_skip_reason"] = "no shared finite sim/ref pairs"
                    continue
                if pending and (
                    (len(pending) + 1) * s.size > max_slots
                    or not pending[0][1].indexes["time"].equals(s.indexes["time"])
                ):
                    flush()
                pending.append((i, s, o))
            except StationDataUnavailable as exc:
                results[i] = {"_skip_reason": str(exc)}
        flush()
        return results

    def _evaluate_station_row(self, row):
        # Same column lookup contract as a full station list, with a single row per task.
        return self.make_evaluation_parallel({key: [value] for key, value in row.items()}, 0)

    def _station_output_columns(self):
        names = list(getattr(self, "metrics", None) or []) + list(getattr(self, "scores", None) or [])
        return names or ["KGESS", "RMSE", "correlation"]

    def _finish_station_scores(self, station_list, *, station_components=None, valid_indices=None):
        """Compute network-wide scores in place on the supplied station population."""
        diagnostics = None
        score_names = getattr(self, "scores", []) or []
        uses_station_network = "nSpatialScore" in score_names or "Overall_Score" in score_names
        overall_without_temporal_support = False
        internal_columns = [
            "_overall_components",
            "_station_sim_mean",
            "_station_ref_mean",
            "_overall_nonspatial_numerator",
            "_overall_nonspatial_denominator",
        ]
        if uses_station_network and {"_station_sim_mean", "_station_ref_mean"}.issubset(station_list.columns):
            sim_means = pd.to_numeric(station_list["_station_sim_mean"], errors="coerce").to_numpy(dtype=float)
            ref_means = pd.to_numeric(station_list["_station_ref_mean"], errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(sim_means) & np.isfinite(ref_means)
            spatial_value = np.nan
            if finite.sum() >= 2:
                sim_network = xr.DataArray(sim_means[finite], dims="station")
                ref_network = xr.DataArray(ref_means[finite], dims="station")
                spatial = self._spatial_score_from_means(sim_network, ref_network, dim="station")
                spatial_value = _station_scalar_value(
                    spatial.values,
                    label="network nSpatialScore",
                    station_id="<network>",
                )

            if not np.isfinite(spatial_value):
                reason = (
                    "Station nSpatialScore requires at least two stations with finite paired means "
                    "and non-zero simulated and reference spatial standard deviations"
                )
                if "nSpatialScore" in score_names:
                    raise RuntimeError(reason)
                logging.warning("%s; omitting the spatial component from Overall_Score", reason)
            elif "nSpatialScore" in score_names:
                station_list["nSpatialScore"] = spatial_value

            if "Overall_Score" in score_names and {
                "_overall_nonspatial_numerator",
                "_overall_nonspatial_denominator",
            }.issubset(station_list.columns):
                numerator = pd.to_numeric(station_list["_overall_nonspatial_numerator"], errors="coerce").to_numpy(
                    dtype=float
                )
                denominator = pd.to_numeric(station_list["_overall_nonspatial_denominator"], errors="coerce").to_numpy(
                    dtype=float
                )
                has_nonspatial = np.isfinite(denominator) & (denominator > 0)
                overall_without_temporal_support = not has_nonspatial.any()
                if np.isfinite(spatial_value):
                    numerator = numerator + spatial_value
                    denominator = denominator + 1.0
                station_list["Overall_Score"] = np.divide(
                    numerator,
                    denominator,
                    out=np.full(numerator.shape, np.nan, dtype=float),
                    where=has_nonspatial & np.isfinite(numerator) & np.isfinite(denominator) & (denominator > 0),
                )

                if station_components is not None:
                    with optional_diagnostics(self):
                        # Retain unavailable stations in diagnostics only, in their original order.
                        fields = np.full((len(station_components), len(NAMES)), np.nan)
                        fields[valid_indices, :-1] = [station_components[i] for i in valid_indices]
                        fields[valid_indices, -1] = spatial_value
                        overall = np.full(len(station_components), np.nan)
                        overall[valid_indices] = station_list["Overall_Score"]
                        paired = np.zeros(len(station_components), dtype=bool)
                        paired[valid_indices] = finite
                        diagnostics = prepare_diagnostics(
                            [xr.DataArray(column, dims="station") for column in fields.T],
                            xr.DataArray(overall, dims="station"),
                            xr.DataArray(paired, dims="station"),
                        )

        for col in internal_columns:
            if col in station_list.columns:
                del station_list[col]
        requested_columns = self._station_output_columns()
        missing_columns = [col for col in requested_columns if col not in station_list.columns]
        if missing_columns:
            raise RuntimeError(f"Station evaluation missing requested column(s): {missing_columns}")
        station_list[requested_columns] = station_list[requested_columns].map(
            lambda value: value.item() if isinstance(value, np.ndarray) and value.ndim == 0 else value
        )
        return overall_without_temporal_support, diagnostics

    def make_evaluation_P(self):
        try:
            if hasattr(self, "ref_fulllist") and self.ref_fulllist and os.path.exists(self.ref_fulllist):
                stnlist = self.ref_fulllist
            else:
                stnlist = os.path.join(self.casedir, f"stn_{self.ref_source}_{self.sim_source}_list.txt")
            station_list = Convert_Type.convert_Frame(read_station_csv(stnlist, header=0))

            station_indices = list(range(len(station_list["ID"])))
            self._collect_pair_coverage = True
            n_jobs = getattr(self, "num_cores", -1)
            batch = self._can_batch_stations() and len(station_list) > 1
            if batch:
                tasks = [station_list.iloc[i : i + 64].reset_index(drop=True) for i in range(0, len(station_list), 64)]
                worker = self._evaluate_station_batch
            else:
                tasks = station_list.to_dict("records") if n_jobs != 1 else []
                worker = self._evaluate_station_row

            def sequential():
                if batch:
                    return [worker(task) for task in tasks]
                return [self.make_evaluation_parallel(station_list, i) for i in station_indices]

            try:
                if n_jobs == 1:
                    results = sequential()
                elif _HAS_PARALLEL_ENGINE:
                    max_workers = n_jobs if isinstance(n_jobs, int) and n_jobs > 0 else None
                    results = parallel_map(
                        worker,
                        tasks,
                        max_workers=max_workers,
                        backend="concurrent",
                        task_name="Evaluating station batches" if batch else "Evaluating stations",
                        show_progress=True,
                    )
                else:
                    results = Parallel(n_jobs=n_jobs)(delayed(worker)(task) for task in tasks)
            except (PermissionError, OSError) as exc:
                if n_jobs == 1:
                    raise
                logging.warning(
                    "Parallel station evaluation unavailable (%s). Falling back to sequential execution.", exc
                )
                results = sequential()
            if batch:
                if len(results) != len(tasks) or any(
                    not isinstance(block, list) or len(block) != len(task) for task, block in zip(tasks, results)
                ):
                    raise RuntimeError("Station evaluation returned incomplete or invalid worker results")
                results = [row for block in results for row in block]

            if len(results) != len(station_indices) or any(not isinstance(r, dict) or not r for r in results):
                raise RuntimeError("Station evaluation returned incomplete or invalid worker results")
            skipped = [
                {"station": str(station_list.iloc[i]["ID"]), "reason": result["_skip_reason"]}
                for i, result in enumerate(results)
                if "_skip_reason" in result
            ]
            for entry in skipped:
                logging.warning("Skipping station %s: %s", entry["station"], entry["reason"])
            valid_indices = [i for i, result in enumerate(results) if "_skip_reason" not in result]
            self.station_summary = {"total": len(results), "succeeded": len(valid_indices), "skipped": skipped}
            coverage = [result.pop("_pair_coverage", (0, 0, None, None)) for result in results]
            paired = [entry for entry in coverage if entry[0]]
            if len(paired) == len(valid_indices):
                years = "unknown" if paired else "none"
                if paired and all(c[2] is not None and c[3] is not None for c in paired):
                    years = f"{min(c[2] for c in paired)}-{max(c[3] for c in paired)}"
                logging.getLogger("openbench.runner.station_coverage").info(
                    "%s (%s / %s)  %d/%d stations with finite pairs, %d/%d aligned time slots, paired years %s",
                    self.item,
                    self.sim_source,
                    self.ref_source,
                    len(paired),
                    len(results),
                    sum(c[0] for c in paired),
                    sum(c[1] for c in coverage),
                    years,
                )
            # Keep unavailable sites durable for comparison-only runs without
            # changing the successful-only metric/score table contract.
            station_status = station_list.copy()
            station_status["status"] = ["unavailable" if "_skip_reason" in r else "ok" for r in results]
            station_status["reason"] = [r.get("_skip_reason", "") for r in results]
            flag = "qresv_in_zero_with_positive_obs"
            if valid_indices and flag in results[valid_indices[0]]:
                from openbench.data.routing import COLM_INFLOW_NOTE

                for key in (flag, "qresv_in_native_id"):
                    station_status[key] = [r.get(key) for r in results]
                logging.warning(
                    "%s / %s: %s %d of %d stations have all-zero paired inflow with positive observations. "
                    "Values retained. See %s in the station results.",
                    self.sim_source,
                    self.ref_source,
                    COLM_INFLOW_NOTE,
                    station_status[flag].sum(),
                    len(valid_indices),
                    flag,
                )
            status_path = os.path.join(
                self.casedir,
                "data",
                f"stn_{self.ref_source}_{self.sim_source}",
                f"{self.item}_evaluation_status.csv",
            )
            _write_file_atomic(status_path, lambda path: station_status.to_csv(path, index=False), suffix=".tmp.csv")
            if not valid_indices:
                if "nSpatialScore" in (getattr(self, "scores", []) or []):
                    raise RuntimeError(
                        "Station nSpatialScore requires at least two stations with finite paired means and "
                        "non-zero simulated and reference spatial standard deviations; no valid stations remain"
                    )
                raise RuntimeError(
                    f"Station evaluation produced no valid station results ({len(skipped)}/{len(results)} skipped)"
                )
            # Never join diagnostic fields into user-supplied station metadata.
            station_components = [result.pop("_overall_components", None) for result in results]
            station_list = pd.concat(
                [
                    station_list.iloc[valid_indices].reset_index(drop=True),
                    pd.DataFrame([results[i] for i in valid_indices]),
                ],
                axis=1,
            )
            overall_without_temporal_support, diagnostics = self._finish_station_scores(
                station_list, station_components=station_components, valid_indices=valid_indices
            )
            requested_columns = self._station_output_columns()
            numeric_results = station_list[requested_columns].apply(pd.to_numeric, errors="coerce")
            empty_columns = [
                col
                for col in requested_columns
                if not np.isfinite(numeric_results[col].to_numpy(dtype=float)).any()
                and not (col == "Overall_Score" and overall_without_temporal_support)
            ]
            if empty_columns:
                raise RuntimeError(
                    f"Station evaluation produced no finite values for requested column(s): {empty_columns}"
                )

            logging.info("Evaluation finished")
            logging.info("=======================================")

            station_list = Convert_Type.convert_Frame(station_list)

            # Save requested station outputs.  Metrics and scores share the same
            # station rows, but ``scores: []`` must not create score artifacts.
            score_vars = getattr(self, "scores", []) or []
            metric_vars = getattr(self, "metrics", None)
            write_metrics = metric_vars is None or bool(metric_vars)
            if self.output_manager:
                if score_vars:
                    scores_filename = f"{self.item}_stn_{self.ref_source}_{self.sim_source}_evaluations"
                    scores_metadata = {
                        "type": "station_evaluations_scores",
                        "item": self.item,
                        "ref_source": self.ref_source,
                        "sim_source": self.sim_source,
                    }
                    self.output_manager.save_data(station_list, "scores", scores_filename, "csv", scores_metadata)

                if write_metrics:
                    metrics_filename = f"{self.item}_stn_{self.ref_source}_{self.sim_source}_evaluations"
                    metrics_metadata = {
                        "type": "station_evaluations_metrics",
                        "item": self.item,
                        "ref_source": self.ref_source,
                        "sim_source": self.sim_source,
                    }
                    self.output_manager.save_data(station_list, "metrics", metrics_filename, "csv", metrics_metadata)
            else:
                if score_vars:
                    scores_path = os.path.join(
                        self.casedir, "scores", f"{self.item}_stn_{self.ref_source}_{self.sim_source}_evaluations.csv"
                    )
                    logging.info(f"Saving scores to {scores_path}")
                    os.makedirs(os.path.dirname(scores_path), exist_ok=True)
                    _write_file_atomic(
                        scores_path,
                        lambda tmp_path: station_list.to_csv(tmp_path, index=False),
                        suffix=".tmp.csv",
                    )

                if write_metrics:
                    metrics_path = os.path.join(
                        self.casedir, "metrics", f"{self.item}_stn_{self.ref_source}_{self.sim_source}_evaluations.csv"
                    )
                    logging.info(f"Saving metrics to {metrics_path}")
                    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
                    _write_file_atomic(
                        metrics_path,
                        lambda tmp_path: station_list.to_csv(tmp_path, index=False),
                        suffix=".tmp.csv",
                    )

            if diagnostics is not None:
                with optional_diagnostics(self):
                    write_diagnostics(self, diagnostics, stations=station_status["ID"])
            make_plot_index_stn(self)
            if skipped:
                logging.warning(
                    "Station evaluation partial success: %d/%d succeeded, %d skipped",
                    len(valid_indices),
                    len(results),
                    len(skipped),
                )

        finally:
            self.__dict__.pop("_collect_pair_coverage", None)
            gc.collect()  # Final cleanup
