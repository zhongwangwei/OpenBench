"""Station-data processing mixin for OpenBench datasets."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed

from openbench.data._processing_time_core import _TEMPORAL_RESOLUTION_ATTR
from openbench.data.coordinates import valid_station_location
from openbench.data.station_missing import StationDataUnavailable, mask_station_missing, record_station_skip
from openbench.util.netcdf import write_netcdf_atomic as _write_netcdf_atomic


def _processing_attr(name, fallback):
    processing = sys.modules.get("openbench.data.processing")
    return getattr(processing, name, fallback) if processing is not None else fallback


def _parallel():
    return _processing_attr("Parallel", Parallel)


def _delayed():
    return _processing_attr("delayed", delayed)


def _cyclic_lon_delta(lon_values, target_lon: float):
    """Shortest absolute distance between longitudes, accounting for wrap."""
    return np.abs((np.asarray(lon_values, dtype=float) - float(target_lon) + 180.0) % 360.0 - 180.0)


def _global_cell_tolerance(dataset: xr.Dataset, lat: str, lon: str) -> float | None:
    """A global rectangular grid can have different latitude and longitude steps."""
    if min(dataset.sizes.get(lat, 0), dataset.sizes.get(lon, 0)) < 3:
        return None
    ys, xs = dataset[lat].values, dataset[lon].values
    if ys.ndim != 1 or xs.ndim != 1:
        return None
    # Only complete grids justify widening the scalar default. A subset may
    # have gaps between selected cells, or stop short of the requested site.
    # Float32 degrees can lose precision near 360 when differencing adjacent centres.
    epsilon = float(360 * np.finfo(np.float32).eps)
    dx = 360.0 / len(xs)
    poles = np.isclose(abs(ys[0]), 90, rtol=0, atol=epsilon)
    dy = 180.0 / (len(ys) - int(poles))
    if not np.allclose(np.abs(ys[[0, -1]]), dy * (len(ys) - 1) / 2, rtol=0, atol=epsilon):
        return None
    for values, step in ((ys, dy), (xs, dx)):
        signed_step = step if values[-1] > values[0] else -step
        if not np.allclose(np.diff(values.astype(float, copy=False)), signed_step, rtol=0, atol=epsilon):
            return None
    return max(dx, dy) / 2 + epsilon


def _nearest_longitudes(index, targets):
    """Preserve pandas nearest-neighbor ties unless crossing the seam is closer."""
    cols = index.get_indexer(targets, method="nearest")
    if (cols < 0).any():
        raise ValueError("Grid index has unmatched longitudes")
    values = index.to_numpy()
    for i in np.flatnonzero((targets < values.min()) | (targets > values.max())):
        distances = _cyclic_lon_delta(values, targets[i])
        candidate = int(np.argmin(distances))
        if distances[candidate] < distances[cols[i]]:
            cols[i] = candidate
    return cols


def _station_target(station: pd.Series, datasource: str) -> tuple[float, float]:
    # This method receives the gridded side of a grid×station pair, so it
    # samples that grid at the opposing station source's coordinates.
    if datasource == "ref":
        lat_key, lon_key = "sim_lat", "sim_lon"
        fallback_lat_key, fallback_lon_key = "ref_lat", "ref_lon"
    elif datasource == "sim":
        lat_key, lon_key = "ref_lat", "ref_lon"
        fallback_lat_key, fallback_lon_key = "sim_lat", "sim_lon"
    else:
        logging.error(f"Invalid datasource: {datasource}")
        raise ValueError(f"Invalid datasource: {datasource}")

    def coordinate(key: str) -> float:
        try:
            return float(station.get(key))
        except (TypeError, ValueError, OverflowError):
            return np.nan

    lat, lon = coordinate(lat_key), coordinate(lon_key)
    if valid_station_location(lon, lat):
        return lat, lon
    # Prefer a complete fallback pair over combining different locations.
    other_lat, other_lon = coordinate(fallback_lat_key), coordinate(fallback_lon_key)
    if valid_station_location(other_lon, other_lat):
        return other_lat, other_lon
    for key, fallback in ((lat_key, fallback_lat_key), (lon_key, fallback_lon_key)):
        if key not in station and fallback not in station:
            raise KeyError(key)
    # Legacy lists can provide only one of the two axes on each side.
    lat = lat if -90 <= lat <= 90 else other_lat
    lon = lon if -360 <= lon <= 360 else other_lon
    if not valid_station_location(lon, lat):
        raise StationDataUnavailable("Missing or invalid station coordinates")
    return lat, lon


def station_targets(stations, datasource):
    """Return positional row numbers and valid coordinate pairs in table order."""
    side = {"ref": "sim", "sim": "ref"}.get(datasource)
    keys = [f"{side}_lat", f"{side}_lon"]
    if side and all(key in stations for key in keys):
        try:
            pairs = stations[keys].to_numpy(dtype=float, na_value=np.nan)
            if (np.abs(pairs) <= (90, 360)).all():
                return np.arange(len(stations)), pairs
        except (ValueError, TypeError, OverflowError):
            pass
    positions, locations = [], []
    for i, (_, row) in enumerate(stations.iterrows()):
        try:
            locations.append(_station_target(row, datasource))
            positions.append(i)
        except StationDataUnavailable:
            continue
    return np.asarray(positions, dtype=np.intp), np.asarray(locations, dtype=float).reshape(-1, 2)


class StationExtractionMixin:
    """Split station processing helpers."""

    casedir: str
    item: str
    ref_source: str
    sim_source: str
    _is_climatology_mode: Callable[[], bool]
    _resample_to_compare_resolution: Callable

    def _extract_stn_parallel(
        self,
        datasource: str,
        dataset: xr.Dataset,
        station_list: pd.DataFrame,
        index: int,
        *,
        located: bool = False,
        prepared: bool = False,
    ) -> None:
        station = station_list.iloc[index]
        try:
            station_data = dataset if located else self.extract_single_station_data(dataset, station, datasource)
            if prepared:
                self.save_extracted_data(station_data, station, datasource)
            else:
                self._save_station_point(station_data, station, datasource)
        except StationDataUnavailable as exc:
            self._skip_station_point(station, datasource, str(exc))

    def _save_station_point(self, station_data, station, datasource):
        start_year, end_year = int(station["use_syear"]), int(station["use_eyear"])
        processed = self.process_extracted_data(station_data, start_year, end_year)
        if processed is None:
            self._skip_station_point(station, datasource, f"No data in time range {start_year}-{end_year}")
        else:
            self.save_extracted_data(processed, station, datasource)

    def _skip_station_point(self, station, datasource, reason):
        output = (
            Path(self.casedir)
            / "data"
            / f"stn_{self.ref_source}_{self.sim_source}"
            / (f"{self.item}_{datasource}_{station['ID']}_{station['use_syear']}_{station['use_eyear']}.nc")
        )
        record_station_skip(output, reason)
        logging.warning("Skipping station %s (%s): %s", station["ID"], datasource, reason)

    def extract_single_station_data(self, dataset: xr.Dataset, station: pd.Series, datasource: str) -> xr.Dataset:
        if dataset is None:
            logging.error(f"Dataset is None for station {station['ID']} ({datasource})")
            raise ValueError("Dataset cannot be None when extracting station data")

        target_lat, target_lon = _station_target(station, datasource)
        if not dataset.data_vars:
            raise StationDataUnavailable("No native grid cell within station tolerance")

        from openbench.data.coordinates import find_lat_name, find_lon_name

        all_names = set(dataset.coords) | set(dataset.dims)
        lat_coord = find_lat_name(all_names) or "lat"
        lon_coord = find_lon_name(all_names) or "lon"

        tolerance = self._station_snap_tolerance(datasource, dataset, lat_coord, lon_coord)
        # Paired extraction has already located each cell. Check the snap
        # distance without rebuilding two nearest-neighbor indexers per site.
        # Leave seam crossings to the cyclic fallback below.
        if dataset.sizes.get(lat_coord) == dataset.sizes.get(lon_coord) == 1:
            indexes = dataset.indexes
            if (
                lat_coord in indexes
                and lon_coord in indexes
                and abs(float(indexes[lat_coord][0]) - target_lat) <= tolerance
                and abs(float(indexes[lon_coord][0]) - target_lon) <= tolerance
            ):
                return dataset
        try:
            # A wide tolerance may accept a farther point on this side of the seam.
            if lon_coord in dataset.indexes and dataset.sizes[lon_coord] > 1:
                index = dataset.indexes[lon_coord]
                if target_lon < index.min() or target_lon > index.max():
                    col = _nearest_longitudes(index, np.array([target_lon]))[0]
                    if _cyclic_lon_delta(index[col], target_lon) <= tolerance:
                        target_lon = float(index[col])
            return dataset.sel(
                {lat_coord: [target_lat], lon_coord: [target_lon]}, method="nearest", tolerance=tolerance
            )
        except (KeyError, ValueError, pd.errors.InvalidIndexError) as exc:
            logging.debug(
                "Coordinate selection failed for station %s (%s): %s. Falling back to manual indexing.",
                station["ID"],
                datasource,
                exc,
            )

            lat_values = dataset[lat_coord].values
            lon_values = dataset[lon_coord].values

            lat_idx = int(np.argmin(np.abs(lat_values - target_lat)))
            lon_distances = _cyclic_lon_delta(lon_values, target_lon)
            lon_idx = int(np.argmin(lon_distances))
            lat_delta = abs(float(lat_values[lat_idx]) - target_lat)
            lon_delta = float(lon_distances[lon_idx])
            if not (lat_delta <= tolerance and lon_delta <= tolerance):
                raise StationDataUnavailable(
                    f"Nearest grid cell for station {station['ID']} is outside tolerance "
                    f"({lat_delta:.6g}°, {lon_delta:.6g}° > {tolerance:.6g}°)"
                )

            data = dataset.isel({lat_coord: lat_idx, lon_coord: lon_idx})
            data = data.expand_dims({lat_coord: [lat_values[lat_idx]], lon_coord: [lon_values[lon_idx]]})
            return data

    def _station_snap_tolerance(self, datasource: str, dataset, lat, lon) -> float:
        explicit = getattr(self, "station_snap_tolerance", None)
        if explicit is not None:
            return float(explicit)
        native = _global_cell_tolerance(dataset, lat, lon)
        if native is not None:
            return native
        # Station sampling precedes remapping. Use the spacing of the sampled side.
        for attr in (f"{datasource}_grid_res", "compare_grid_res"):
            try:
                spacing = float(getattr(self, attr))
            except (AttributeError, TypeError, ValueError):
                continue
            if np.isfinite(spacing) and spacing > 0:
                return max(spacing / 2, 1e-12)
        return 0.25

    def process_extracted_data(self, data: xr.Dataset, start_year: int, end_year: int) -> xr.Dataset:
        data = mask_station_missing(data)
        # A native batch covering this site's years was clipped before reduction.
        # Slicing its labels again would discard a final bin ending next year.
        if not (
            _TEMPORAL_RESOLUTION_ATTR in data.time.attrs
            and start_year == getattr(self, "minyear", None)
            and end_year == getattr(self, "maxyear", None)
        ):
            data = data.sel(time=slice(str(start_year), str(end_year)))

        if len(data.time) == 0:
            logging.warning(f"No data available in time range {start_year}-{end_year}. Skipping this station.")
            return None

        # Skip resampling for climatology mode - handled by Mod_Climatology
        if self._is_climatology_mode():
            return data
        return self._resample_to_compare_resolution(data, "extracted station data")

    def save_extracted_data(self, data: xr.Dataset, station: pd.Series, datasource: str) -> None:
        try:
            output_file = os.path.join(
                self.casedir,
                "data",
                f"stn_{self.ref_source}_{self.sim_source}",
                f"{self.item}_{datasource}_{station['ID']}_{station['use_syear']}_{station['use_eyear']}.nc",
            )

            _write_netcdf_atomic(data, output_file, compression=False)
            Path(output_file).with_suffix(".skip.txt").unlink(missing_ok=True)
            logging.debug(f"Saved extracted station data to {output_file}")
        finally:
            if hasattr(data, "close"):
                data.close()
