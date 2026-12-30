"""Generic station matching engine using CaMA-Flood allocation data.

Replaces 19 individual station filter files that share identical logic.
Configured via ``station_matching`` block in reference_catalog.yaml.

Catalog matching methods:
- ``cama_allocation``: match stations to grid cells using CaMA allocation
  data, filter by area error and upstream area bounds.
- ``direct``: use raw station coordinates (no CaMA allocation), e.g. for
  coastal discharge datasets like Dai & Trenberth.

Both methods drop stations whose upstream area is below the minimum a river
needs to be resolved at the simulation resolution (``MIN_UPAREA_BY_RESOLUTION``).
``cama_allocation`` also drops stations whose allocation error is missing or
larger than ``MAX_CAMA_ALLOC_ERR``. Neither limit can be set in the catalog.
An explicit simulation station mapping selects ``native_id`` for that pair,
using observation IDs instead of a resolution-specific allocation.
"""

import logging
import os
from pathlib import Path
from typing import Optional
from collections import Counter

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed

from openbench.data._station_match_cache import file_stamp, lookup_match, remember_match
from openbench.data._system_resources import effective_cpu_count, station_worker_budget
from openbench.data.coordinates import valid_station_location
from openbench.data.routing import (
    ALLOCATION_MIN_AREAS,
    RESERVOIR_STATION_MATCHED_ITEMS as RESERVOIR_STATION_MATCHED_ITEMS,
    STATION_MATCHED_ITEMS as STATION_MATCHED_ITEMS,
    allocation_minutes,
    is_station_matched_item as is_station_matched_item,
)
from openbench.data.station_missing import missing_sentinels as _as_missing_sentinels
from openbench.data.station_missing import valid_station_mask as _valid_flow_mask
from openbench.util.exceptions import DataProcessingError
from openbench.util.filenames import filename_component
from openbench.util.names import get_xarray_key_case_insensitive
from openbench.util.netcdf import batch_directory_sync, write_file_atomic, write_netcdf_atomic
from openbench.util.station_ids import station_id_key

from openbench.util._nc_paths import open_nc_dataset


def _require_dataset_field(ds: xr.Dataset, requested: str, label: str, dataset_path: Path) -> str:
    key = get_xarray_key_case_insensitive(ds, requested)
    if key is not None:
        return key
    available = [*map(str, ds.data_vars), *map(str, ds.coords)]
    logging.error(
        "Station matching field %s=%r not found in %s. Available fields: %s",
        label,
        requested,
        dataset_path,
        available,
    )
    raise DataProcessingError(
        f"Station matching field '{requested}' ({label}) not found in {dataset_path.name}",
        context={"field": label, "requested": requested, "available": available[:20]},
    )


def streamflow_hii_mask(ds: xr.Dataset, station_id_var: str, max_hii: float, dataset_path: Path) -> np.ndarray:
    """Select stations with a valid HII at or below the configured limit."""
    key = get_xarray_key_case_insensitive(ds, "HII")
    if key is None:
        raise DataProcessingError(
            f"Streamflow HII filtering requires a per-station HII variable in {dataset_path}. "
            "Select a reference with HII or clear project.streamflow_max_hii."
        )
    score = ds[key]
    station_key = _require_dataset_field(ds, station_id_var, "station_id_var", dataset_path)
    station_dims = ds[station_key].dims
    if len(station_dims) != 1 or score.dims != station_dims or score.dtype.kind not in "iuf":
        raise DataProcessingError(f"HII must be a numeric variable on the station dimension in {dataset_path}")
    values = np.asarray(score.values, dtype=np.float64)
    eligible = (values >= 0.0) & (values <= max_hii)
    if not eligible.any():
        raise DataProcessingError(f"No stations have a valid HII <= {max_hii:g} in {dataset_path}")
    return eligible


def get_resolution_suffix(sim_grid_res: float) -> str:
    """Map simulation grid resolution (degrees) to CaMA resolution suffix."""
    return f"{allocation_minutes(sim_grid_res):02d}min"


MIN_UPAREA_BY_RESOLUTION = {f"{minutes:02d}min": area for minutes, area in ALLOCATION_MIN_AREAS.items()}


def resolution_min_uparea(sim_grid_res) -> float:
    """Return the enforced minimum upstream area (km²) for a simulation grid resolution."""
    try:
        suffix = get_resolution_suffix(sim_grid_res)
    except (TypeError, ValueError):
        supported = ", ".join(f"{suffix} {area:g} km2" for suffix, area in MIN_UPAREA_BY_RESOLUTION.items())
        raise ValueError(
            f"Station matching has no minimum upstream area for simulation grid resolution "
            f"{sim_grid_res!r}; supported resolutions: {supported}"
        ) from None
    return MIN_UPAREA_BY_RESOLUTION[suffix]


# Largest fractional CaMA allocation error (``cama_alloc_err_<res>``) a station
# may have. A missing (NaN) error cannot be checked, so that station is dropped.
MAX_CAMA_ALLOC_ERR = 0.2


def _alloc_err_within_limit(alloc_err) -> bool:
    # Compare at the stored precision: a float32 0.2 widens to 0.20000000298 as a
    # Python float and would otherwise fail its own limit.
    alloc_err = np.asarray(alloc_err)
    if not np.issubdtype(alloc_err.dtype, np.floating):
        alloc_err = alloc_err.astype(float)
    limit = np.asarray(MAX_CAMA_ALLOC_ERR, dtype=alloc_err.dtype)
    return bool(np.isfinite(alloc_err) and np.abs(alloc_err) <= limit)


FULL_DATASET_SUFFIX = "_full.nc"
DIST_DATASET_SUFFIX = "_dist.nc"


def station_dataset_candidates(root, dataset_file: str) -> list[Path]:
    """Return the station dataset file, then its redistributable subset.

    A ``<name>_full.nc`` dataset may be shipped only as its redistributable
    ``<name>_dist.nc`` subset, which is used when the full file is absent.
    """
    primary = Path(root) / dataset_file
    candidates = [primary]
    if primary.name.endswith(FULL_DATASET_SUFFIX):
        candidates.append(primary.with_name(primary.name[: -len(FULL_DATASET_SUFFIX)] + DIST_DATASET_SUFFIX))
    return candidates


def resolve_station_dataset(root, dataset_file: str) -> Optional[Path]:
    """Return the first station dataset candidate that exists, or None."""
    candidates = station_dataset_candidates(root, dataset_file)
    for path in candidates:
        if path.is_file():
            if path != candidates[0]:
                logging.info("Station dataset %s not found; using %s", candidates[0], path.name)
            return path
    return None


# Upstream-area names tried when a dataset lacks the configured one, e.g. an
# older OpenBench_Streamflow file that still calls it "area".
AREA_VAR_FALLBACKS = ("upstream_area", "area")


def validate_storage_unit(unit: str, declared_unit: str, path: str | Path) -> None:
    """The consolidated storage series is already converted. Ignore source_units."""
    from openbench.data.unit import file_unit_differs

    if file_unit_differs(unit, declared_unit, "Dam_Water_Storage"):
        raise DataProcessingError(f"{path}: Dam_Water_Storage has units '{unit}', expected '{declared_unit}'.")


def _station_area_key(ds: xr.Dataset, area_var: str, dataset_path: Path, min_uparea: float) -> Optional[str]:
    """Return the dataset's upstream-area variable, or None when it has none.

    An empty ``area_var`` means the dataset has no areas. A configured name that
    is missing falls back to ``AREA_VAR_FALLBACKS``; without any area the minimum
    upstream area cannot be applied, which is logged rather than skipped silently.
    """
    if not area_var:
        return None
    key = get_xarray_key_case_insensitive(ds, area_var)
    if key is not None:
        return key
    for name in AREA_VAR_FALLBACKS:
        key = get_xarray_key_case_insensitive(ds, name)
        if key is not None:
            logging.warning(
                "Station matching: %s has no %r; using %r as upstream area", dataset_path.name, area_var, key
            )
            return key
    logging.warning(
        "Station matching: %s has no upstream-area variable (%r or %s); the minimum upstream area of %g km2 "
        "is not applied",
        dataset_path.name,
        area_var,
        "/".join(AREA_VAR_FALLBACKS),
        min_uparea,
    )
    return None


def station_id_field(ds, station_id_var, dataset_path, streamflow):
    station_id_key = _require_dataset_field(ds, station_id_var, "station_id_var", dataset_path)
    if streamflow:
        # Native products label the station dimension with integer indices
        # and store the actual gauge IDs in a CF time-series coordinate.
        cf_id = ds.get("station_id")
        if (
            station_id_key == "station"
            and cf_id is not None
            and cf_id.dims == ds[station_id_key].dims
            and cf_id.attrs.get("cf_role") == "timeseries_id"
        ):
            station_id_key = "station_id"
    return station_id_key


def _station_id_to_string(value) -> str:
    """Return a stable station identifier without assuming it is numeric."""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _unique_station_ids(
    station_ids: np.ndarray, data_source_names: np.ndarray | None = None, *, require_stable: bool = False
) -> list[str]:
    """Return filename-safe station IDs that stay unique for consolidated products.

    Only duplicated IDs are qualified (by source name when available, otherwise
    by row index); unique IDs are returned unchanged.
    """
    ids = [_station_id_to_string(station_id) for station_id in station_ids]
    counts = Counter(ids)
    if len(counts) == len(ids):
        return ids

    if require_stable and data_source_names is None:
        raise ValueError("Duplicate station IDs need unique source names for native ID matching")
    qualified = []
    for idx, station_id in enumerate(ids):
        if counts[station_id] == 1:
            qualified.append(station_id)
        elif data_source_names is not None:
            source = filename_component(_station_id_to_string(data_source_names[idx]))
            qualified.append(f"{source}_{station_id}")
        else:
            qualified.append(f"{station_id}_idx{idx}")

    # A qualified ID can still collide with another row (same source, or an
    # existing ID that happens to match); fall back to the row index there.
    qualified_counts = Counter(qualified)
    if require_stable and len(qualified_counts) != len(qualified):
        raise ValueError("Duplicate station IDs after qualifying by source for native ID matching")
    return [
        f"{station_id}_idx{idx}" if qualified_counts[station_id] > 1 else station_id
        for idx, station_id in enumerate(qualified)
    ]


def _get_dim_case_insensitive(dims, requested: str | None) -> str | None:
    if not requested:
        return None
    requested_norm = requested.lower()
    for dim in dims:
        if str(dim).lower() == requested_norm:
            return dim
    return None


def _station_time_flow_values(
    discharge_da: xr.DataArray,
    *,
    station_dim: str,
    time_key: str,
    n_stations: int,
    station_indices: Optional[np.ndarray] = None,
    time_indices: Optional[np.ndarray] = None,
):
    """Return discharge values ordered as (station, time)."""
    time_dim = _get_dim_case_insensitive(discharge_da.dims, time_key) or _get_dim_case_insensitive(
        discharge_da.dims, "time"
    )
    station_dim_key = _get_dim_case_insensitive(discharge_da.dims, station_dim)
    if station_dim and station_dim_key is None:
        raise DataProcessingError(
            f"Station matching station_dim '{station_dim}' not found in discharge variable",
            context={"station_dim": station_dim, "dims": list(discharge_da.dims)},
        )
    if station_dim_key is None:
        candidates = [dim for dim in discharge_da.dims if dim != time_dim and discharge_da.sizes.get(dim) == n_stations]
        station_dim_key = candidates[0] if candidates else None
    if time_dim is None or station_dim_key is None or time_dim == station_dim_key:
        raise DataProcessingError(
            "Could not identify station/time dimensions for station matching discharge variable",
            context={"station_dim": station_dim, "time_var": time_key, "dims": list(discharge_da.dims)},
        )
    ordered = discharge_da.transpose(station_dim_key, time_dim)
    if station_indices is not None:
        ordered = ordered.isel({station_dim_key: station_indices})
    if time_indices is not None:
        ordered = ordered.isel({time_dim: time_indices})
    return ordered.values


def _target_year_window(info) -> tuple[int, int]:
    return max(int(info.sim_syear), int(info.syear)), min(int(info.sim_eyear), int(info.eyear))


def _target_time_indices(times: np.ndarray, info, time_format: Optional[str] = None) -> np.ndarray:
    start_year, end_year = _target_year_window(info)
    if time_format == "YYYYMM":
        years = np.asarray([int(str(int(t))[:4]) for t in times])
    else:
        years = pd.to_datetime(times).year
    return np.where((years >= start_year) & (years <= end_year))[0]


def _area_within_bounds(area: float, min_uparea: float, max_uparea: float) -> bool:
    return not ((area > 0 and area < min_uparea) or (area > 0 and area > max_uparea))


def _station_longitude(lon, lat, info) -> float | None:
    lon, lat = float(lon), float(lat)
    if not valid_station_location(lon, lat) or not info.min_lat <= lat <= info.max_lat:
        return None
    lon = _normalize_lon_to_range(lon, info.min_lon, info.max_lon)
    return lon if info.min_lon <= lon <= info.max_lon else None


def _direct_candidate_station_indices(
    lons: np.ndarray,
    lats: np.ndarray,
    areas: np.ndarray,
    info,
    min_uparea: float,
    max_uparea: float,
) -> np.ndarray:
    keep = []
    for idx, (lon, lat, area) in enumerate(zip(lons, lats, areas)):
        if _station_longitude(lon, lat, info) is None:
            continue
        if not _area_within_bounds(float(area), min_uparea, max_uparea):
            continue
        keep.append(idx)
    return np.asarray(keep, dtype=int)


def _cama_candidate_station_indices(
    lons: np.ndarray,
    lats: np.ndarray,
    areas: np.ndarray,
    cama_lons: np.ndarray,
    cama_lats: np.ndarray,
    alloc_errs: np.ndarray,
    info,
    min_uparea: float,
    max_uparea: float,
) -> np.ndarray:
    keep = []
    for idx, (lon, lat, area, cama_lon, cama_lat, alloc_err) in enumerate(
        zip(lons, lats, areas, cama_lons, cama_lats, alloc_errs)
    ):
        if _station_longitude(lon, lat, info) is None or not valid_station_location(float(cama_lon), float(cama_lat)):
            continue
        if not _alloc_err_within_limit(alloc_err):
            continue
        if not _area_within_bounds(float(area), min_uparea, max_uparea):
            continue
        keep.append(idx)
    return np.asarray(keep, dtype=int)


def _normalize_lon_to_range(lon: float, min_lon: float, max_lon: float) -> float:
    """Return an equivalent longitude inside the requested range when possible."""
    lon = float(lon)
    min_lon = float(min_lon)
    max_lon = float(max_lon)
    if not np.isfinite(lon) or not np.isfinite(min_lon) or not np.isfinite(max_lon):
        return lon
    if min_lon <= lon <= max_lon or max_lon - min_lon > 360:
        return lon
    for candidate in (lon - 360.0, lon + 360.0):
        if min_lon <= candidate <= max_lon:
            return candidate
    return lon


def _station_matching_jobs(n_stations: int, requested: int | None = None) -> int:
    """Choose a conservative station-matching worker count."""
    if requested is not None and requested > 0:
        return int(requested)
    env_value = os.environ.get("OPENBENCH_STATION_MATCHER_JOBS")
    if env_value:
        try:
            return max(1, int(env_value))
        except ValueError:
            logging.warning("Ignoring invalid OPENBENCH_STATION_MATCHER_JOBS=%r", env_value)
    cpu_count = effective_cpu_count(os.cpu_count() or 1)
    return max(1, min(n_stations, cpu_count, 4))


# Bound the decoded float64 payload to 16 MiB, except for a single longer series.
_MATCH_VALUES = 2**21


def _match_blocks(indices, ids, steps):
    # The merged reader ignores zero padding. Never put two equivalent
    # labels in the same file, even if their original spellings differ.
    limit = max(1, _MATCH_VALUES // steps)
    start = 0
    seen = set()
    for i, idx in enumerate(indices):
        key = station_id_key(ids[idx])
        if not key:
            raise ValueError(f"Missing station ID at source index {idx}")
        if i - start == limit or key in seen:
            yield indices[start:i]
            start = i
            seen.clear()
        seen.add(key)
    yield indices[start:]


def _match_station_rows(
    field,
    station_dim,
    time_key,
    indices,
    time_indices,
    ids,
    lons,
    lats,
    dates,
    min_year,
    sentinels,
    output_var,
    scratch_dir,
    workers,
):
    """Share a time axis per bounded group of selected observations."""
    rows = []
    years = pd.DatetimeIndex(dates).year.to_numpy()
    for part, selected in enumerate(_match_blocks(indices, ids, len(dates))):
        values = _station_time_flow_values(
            field,
            station_dim=station_dim,
            time_key=time_key,
            n_stations=len(ids),
            station_indices=selected,
            time_indices=time_indices,
        )
        # Workers only inspect in-memory slices. The parent owns both NetCDF handles.
        if workers == 1 or len(selected) == 1:
            valid = _valid_flow_mask(values, sentinels)
        else:
            valid = np.concatenate(
                Parallel(n_jobs=workers, prefer="threads")(
                    delayed(_valid_flow_mask)(chunk, sentinels)
                    for chunk in np.array_split(values, min(workers, len(selected)))
                )
            )
        first = years[valid.argmax(axis=1)]
        last = years[len(years) - 1 - valid[:, ::-1].argmax(axis=1)]
        if min_year is not None and float(min_year) > 0:
            keep = valid.any(axis=1) & (last - first + 1 >= min_year)
        else:
            keep = valid.any(axis=1)
        if not keep.any():
            continue
        clean = values[keep].astype(float, copy=False)
        clean[~valid[keep]] = np.nan
        sites = selected[keep]
        labels = [ids[i] for i in sites]
        path = scratch_dir / f"matched_{part:05d}.nc"
        if len(sites) == 1:
            output = xr.Dataset({output_var: ("time", clean[0])}, coords={"time": dates})
        else:
            output = xr.Dataset({output_var: (("station", "time"), clean)}, coords={"time": dates, "station": labels})
        write_netcdf_atomic(output, path, compression=False)
        rows.extend(
            (label, float(lons[i]), float(lats[i]), start, end, str(path))
            for i, label, start, end in zip(sites, labels, first[keep], last[keep])
        )
    return rows


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _publish_station_match(info, list_path: str, frame: pd.DataFrame) -> None:
    # The processing phase can replace this list with a filtered version,
    # especially on case-insensitive filesystems. Rebuild it from the match,
    # without repeating allocation or extracting station NetCDF files again.
    info.stn_list = frame.copy()
    info.ref_fulllist = list_path
    info.use_syear = int(frame["use_syear"].min())
    info.use_eyear = int(frame["use_eyear"].max())
    write_file_atomic(list_path, lambda tmp_path: frame.to_csv(tmp_path, index=False), suffix=".tmp.csv")


def run_station_matching(
    info,
    dataset_path: str | Path,
    method: str = "cama_allocation",
    station_id_var: str = "station",
    lon_var: str = "lon",
    lat_var: str = "lat",
    area_var: str = "area",
    discharge_var: str = "discharge",
    time_var: str = "time",
    station_dim: str = "",
    max_uparea: float = float("inf"),
    time_format: Optional[str] = None,
    scratch_subdir: Optional[str] = None,
    n_jobs: int | None = None,
    varname: Optional[str] = None,
    varname_falls_back: bool = False,
    max_hii: Optional[float] = None,
):
    """Run station matching on a consolidated reference NC file.

    Supported methods:
    - ``cama_allocation``: uses CaMA-Flood allocation data for grid matching
    - ``direct``: uses raw station coordinates
    - ``native_id``: restricts observations to explicitly mapped IDs, with no angular area threshold

    For the first two methods the minimum upstream area comes from ``info.sim_grid_res`` via
    ``MIN_UPAREA_BY_RESOLUTION``; an unsupported resolution raises ValueError.
    The allocation error limit is ``MAX_CAMA_ALLOC_ERR``.

    ``max_hii`` optionally requires a valid station HII at or below that limit.

    ``varname`` is the evaluated item's reference variable: it is read from the
    dataset and names the variable in the matched station files, which are read
    back under that name. A missing ``varname`` is an error unless
    ``varname_falls_back`` allows reading ``discharge_var`` instead, which only
    Streamflow does (older catalogs call its variable "discharge" while GRDC
    files say "Disch"); a sediment item must never read discharge in its place.

    Modifies ``info`` in-place: sets ``stn_list``, ``ref_fulllist``,
    ``use_syear``, ``use_eyear``.
    """
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Station dataset not found: {dataset_path}")
    if max_hii is not None and (isinstance(max_hii, (bool, np.bool_)) or not 0.0 <= max_hii <= 10.0):
        raise ValueError("The maximum HII must be between 0 and 10")
    selected_ids = None
    if method == "native_id":
        selected_ids = frozenset(info.native_station_ids["ids"])
        if not selected_ids:
            raise ValueError("Native ID matching requires observation IDs")
    min_uparea = 0.0 if selected_ids is not None else resolution_min_uparea(getattr(info, "sim_grid_res", None))

    ref_name = scratch_subdir or dataset_path.stem
    scratch_dir = Path(info.casedir) / "scratch" / f"{ref_name}_{info.sim_source}"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    info.station_matching_method = method
    info.min_uparea = min_uparea
    info.max_uparea = max_uparea

    list_path = f"{info.casedir}/stn_{ref_name}_{info.sim_source}_list.txt"
    source_stamp = file_stamp(dataset_path)
    from openbench.data.cama_pairs import allocation_mode, paired_allocations

    mode = allocation_mode(info) if method == "cama_allocation" else "single"
    second = None
    key = (
        mode,
        dataset_path.absolute(),
        source_stamp,
        scratch_dir.absolute(),
        method,
        station_id_var,
        lon_var,
        lat_var,
        area_var,
        discharge_var,
        time_var,
        station_dim,
        time_format,
        varname,
        varname_falls_back,
        getattr(info, "ref_varunit", None),
        getattr(info, "sim_grid_res", None),
        selected_ids,
        min_uparea,
        max_uparea,
        max_hii,
        MAX_CAMA_ALLOC_ERR,
        _target_year_window(info),
        info.min_year,
        info.min_lon,
        info.max_lon,
        info.min_lat,
        info.max_lat,
    )
    matched = lookup_match(list_path, key)
    if matched is not None:
        _publish_station_match(info, list_path, matched)
        logging.info("Reusing station matching for %s (%d stations)", dataset_path.name, len(matched))
        return

    with open_nc_dataset(xr.open_dataset, dataset_path) as ds:
        station_id_key = station_id_field(ds, station_id_var, dataset_path, varname_falls_back)
        lon_key = _require_dataset_field(ds, lon_var, "lon_var", dataset_path)
        lat_key = _require_dataset_field(ds, lat_var, "lat_var", dataset_path)
        if varname_falls_back:
            discharge_key = (
                get_xarray_key_case_insensitive(ds, varname or discharge_var)
                or get_xarray_key_case_insensitive(ds, discharge_var)
                or get_xarray_key_case_insensitive(ds, "Streamflow")
                or _require_dataset_field(ds, discharge_var, "discharge_var", dataset_path)
            )
        else:
            discharge_key = _require_dataset_field(
                ds, varname or discharge_var, "varname" if varname else "discharge_var", dataset_path
            )
        output_var = varname or "discharge"
        time_key = get_xarray_key_case_insensitive(ds, time_var) or get_xarray_key_case_insensitive(ds, "time")
        if time_key is None:
            time_key = _require_dataset_field(ds, time_var, "time_var", dataset_path)
        station_ids = ds[station_id_key].values
        source_key = get_xarray_key_case_insensitive(ds, "data_source_name")
        data_source_names = ds[source_key].values if source_key else None
        lons = ds[lon_key].values
        lats = ds[lat_key].values

        # Area variable (optional — may not exist in all datasets)
        area_key = _station_area_key(ds, area_var, dataset_path, min_uparea)
        if area_key:
            areas = ds[area_key].values
        else:
            areas = np.full(len(station_ids), np.nan)

        times = ds[time_key].values

        n_stations = len(station_ids)
        hii_eligible = None
        if max_hii is not None:
            hii_eligible = streamflow_hii_mask(ds, station_id_key, max_hii, dataset_path)
            logging.info("HII <= %g: %d/%d stations in %s", max_hii, hii_eligible.sum(), n_stations, dataset_path.name)
        discharge_da = ds[discharge_key]
        if str(discharge_key).casefold() == "dam_water_storage":
            unit = discharge_da.attrs.get("units") or discharge_da.attrs.get("unit", "")
            validate_storage_unit(unit, getattr(info, "ref_varunit", "") or "m3", dataset_path)
        missing_sentinels = _as_missing_sentinels(discharge_da.attrs, discharge_da.encoding)
        worker_count = _station_matching_jobs(n_stations, n_jobs)
        if (n_jobs is None or n_jobs <= 0) and str(getattr(info, "item", "")).casefold() == "streamflow":
            budget = getattr(info, "num_cores", None)
            automatic = getattr(info, "auto_num_cores", False) or budget is None or budget <= 0
            worker_count = min(worker_count, station_worker_budget(budget, item="Streamflow" if automatic else ""))
        output_station_ids = _unique_station_ids(
            station_ids, data_source_names, require_stable=selected_ids is not None
        )
        time_indices = _target_time_indices(times, info, time_format)
        if time_indices.size == 0:
            raise ValueError(f"No {dataset_path.name} time steps overlap target years {_target_year_window(info)}")
        target_times = times[time_indices]
        if time_format == "YYYYMM":
            target_times = pd.to_datetime([str(int(t)) for t in target_times], format="%Y%m")

        if method == "cama_allocation":
            res_suffix = get_resolution_suffix(info.sim_grid_res)
            logging.info(
                "Station matching [cama]: %s (%d stations, CaMA %s, min upstream area %g km2)",
                dataset_path.name,
                n_stations,
                res_suffix,
                min_uparea,
            )

            cama_lon_var = f"cama_lon_{res_suffix}"
            cama_lat_var = f"cama_lat_{res_suffix}"
            alloc_err_var = f"cama_alloc_err_{res_suffix}"

            cama_lon_key = _require_dataset_field(ds, cama_lon_var, "cama_lon_var", dataset_path)
            cama_lat_key = _require_dataset_field(ds, cama_lat_var, "cama_lat_var", dataset_path)
            alloc_err_key = _require_dataset_field(ds, alloc_err_var, "alloc_err_var", dataset_path)

            cama_lons = ds[cama_lon_key].values
            cama_lats = ds[cama_lat_key].values
            alloc_errs = ds[alloc_err_key].values
            if mode == "multi":
                alloc_errs, second = paired_allocations(ds, res_suffix, cama_lons, cama_lats, alloc_errs)
            station_indices = _cama_candidate_station_indices(
                lons,
                lats,
                areas,
                cama_lons,
                cama_lats,
                alloc_errs,
                info,
                min_uparea,
                max_uparea,
            )
            lons, lats = cama_lons, cama_lats
            lon_bounds = (-180.0, 180.0)
        elif method in {"direct", "native_id"}:
            logging.info(
                "Station matching [%s]: %s (%d stations, min upstream area %g km2)",
                method,
                dataset_path.name,
                n_stations,
                min_uparea,
            )
            station_indices = _direct_candidate_station_indices(lons, lats, areas, info, min_uparea, max_uparea)
            if selected_ids is not None:
                mapped = np.array([sid in selected_ids for sid in output_station_ids], dtype=bool)
                logging.info("Native ID matching excluded %d unmapped stations", n_stations - mapped.sum())
                station_indices = station_indices[mapped[station_indices]]
            lon_bounds = (info.min_lon, info.max_lon)
        else:
            raise ValueError(f"Unknown station matching method: {method}")

        if hii_eligible is not None:
            station_indices = station_indices[hii_eligible[station_indices]]
        if station_indices.size == 0:
            raise ValueError(f"No stations passed non-flow filters for {dataset_path.name}")
        logging.info(
            "Station matching candidate subset: %d/%d stations, %d/%d time steps",
            station_indices.size,
            n_stations,
            time_indices.size,
            len(times),
        )
        lons = np.asarray(lons, dtype=float).copy()
        for idx in station_indices:
            lons[idx] = _normalize_lon_to_range(lons[idx], *lon_bounds)
        with batch_directory_sync():
            rows = _match_station_rows(
                discharge_da,
                station_dim,
                time_key,
                station_indices,
                time_indices,
                output_station_ids,
                lons,
                lats,
                target_times,
                info.min_year,
                missing_sentinels,
                output_var,
                scratch_dir,
                worker_count,
            )

    if not rows:
        raise ValueError(f"No stations passed filters for {dataset_path.name}")

    df = pd.DataFrame(rows, columns=["ID", "ref_lon", "ref_lat", "use_syear", "use_eyear", "ref_dir"])
    if second is not None:
        selected = pd.Index(output_station_ids).get_indexer(df["ID"])
        df["cama_second_lon"], df["cama_second_lat"] = (values[selected] for values in second)
        df["cama_alloc_err"] = alloc_errs[selected]
    df["use_syear"] = df["use_syear"].astype(int)
    df["use_eyear"] = df["use_eyear"].astype(int)

    _publish_station_match(info, list_path, df)

    if file_stamp(dataset_path) == source_stamp:
        remember_match(list_path, key, df)

    logging.info(
        "Station matching complete: %d stations, %d-%d",
        len(df),
        info.use_syear,
        info.use_eyear,
    )
