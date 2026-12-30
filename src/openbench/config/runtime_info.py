# -*- coding: utf-8 -*-
"""
Configuration Processors for OpenBench

This module provides complex configuration processing classes that handle
OpenBench-specific data processing and analysis logic.

Author: Zhongwang Wei
Version: 2.0
Date: July 2025
"""

import json
import logging
import os
import re
from copy import deepcopy
from typing import Any, Dict, Tuple

from openbench.data.registry.station_names import is_station_product, station_product_path
from openbench.util.exceptions import ConfigurationError
from openbench.util.filenames import filename_component
from openbench.util.station_ids import merge_on_station_id, read_station_csv

# Heavy dependencies for data processing
try:
    import numpy as np  # noqa: F401  feature-detection import
    import pandas as pd  # noqa: F401  feature-detection import
    import xarray as xr  # noqa: F401  feature-detection import
    from joblib import Parallel, delayed  # noqa: F401  feature-detection import

    _HAS_DATA_LIBS = True
except ImportError:
    _HAS_DATA_LIBS = False
    logging.warning("Data processing libraries (numpy, pandas, xarray, joblib) not available")


class GeneralInfoReader:
    """
    Advanced configuration processor for OpenBench evaluation information.

    This class handles complex data processing tasks including time resolution
    normalization, station data filtering, and evaluation parameter processing.
    """

    # Keys that must never be overwritten by namelist data
    _PROTECTED_KEYS = frozenset(
        {
            "__class__",
            "__dict__",
            "__doc__",
            "__module__",
            "_safe_update",
            "_PROTECTED_KEYS",
            "_time_resolution_warning_shown",
        }
    )

    def _safe_update(self, data: dict) -> None:
        """Update instance attributes from dict, skipping protected/method names."""
        for key, value in data.items():
            if key.startswith("__") or key in self._PROTECTED_KEYS or callable(getattr(self, key, None)):
                logging.debug("Skipping protected/method key in namelist: %s", key)
                continue
            setattr(self, key, value)

    def __init__(
        self,
        main_nl: Dict[str, Any],
        sim_nml: Dict[str, Any],
        ref_nml: Dict[str, Any],
        metric_vars: list,
        score_vars: list,
        comparison_vars: list,
        statistic_vars: list,
        item: str,
        sim_source: str,
        ref_source: str,
    ):
        """
        Initialize the GeneralInfoReader with configuration data.

        Args:
            main_nl: Main namelist containing general settings
            sim_nml: Simulation namelist
            ref_nml: Reference namelist
            metric_vars: List of metric variables
            score_vars: List of score variables
            comparison_vars: List of comparison variables
            statistic_vars: List of statistic variables
            item: The evaluation item being processed
            sim_source: The simulation data source
            ref_source: The reference data source
        """
        if not _HAS_DATA_LIBS:
            raise ConfigurationError("Data processing libraries required for GeneralInfoReader are not available")

        self.name = self.__class__.__name__

        # Per-instance warning dedupe state. Previously these were class
        # attributes which persisted for the lifetime of the Python process,
        # silently suppressing real configuration warnings on the second
        # and subsequent evaluations in GUI / test / multi-eval contexts.
        self._time_resolution_warning_shown: bool = False

        # Frequency mapping for time resolution normalization
        self.freq_map = {
            "month": "M",
            "mon": "M",
            "monthly": "M",
            "day": "D",
            "daily": "D",
            "hour": "H",
            "Hour": "H",
            "hr": "H",
            "Hr": "H",
            "h": "H",
            "hourly": "H",
            "year": "Y",
            "yr": "Y",
            "yearly": "Y",
            "week": "W",
            "wk": "W",
            "weekly": "W",
        }

        # Coordinate mapping for standardization (shared + local extensions)
        from openbench.data.coordinates import COORDINATE_MAP_WITH_VERTICAL

        self.coordinate_map = dict(COORDINATE_MAP_WITH_VERTICAL)

        self.sim_source = sim_source
        self.ref_source = ref_source

        # Initialize processing from task-local copies. Fallback varname
        # population below mutates self.sim_nml/self.ref_nml for legacy
        # compatibility, but must not pollute the shared namelists reused by
        # subsequent evaluation tasks.
        sim_nml = deepcopy(sim_nml)
        ref_nml = deepcopy(ref_nml)
        self._initialize_attributes(main_nl, sim_nml, ref_nml, item, sim_source, ref_source)
        if self.ref_corrected_wse_from and not self.ref_varname:
            raise ConfigurationError(f"Corrected water-surface elevation source '{ref_source}' requires a field name")
        self._set_evaluation_variables(metric_vars, score_vars, comparison_vars, statistic_vars)
        self._process_data_types()
        self._process_time_resolutions()
        self._process_station_data()

        # Handle missing variable names
        if self.sim_varname is None or self.sim_varname == "":
            logging.warning(f"Warning: sim_varname is not specified in namelist. Using item name: {self.item}")
            self.sim_varname = self.item
            self.sim_nml[self.item][f"{self.sim_source}_varname"] = self.item

        if self.ref_varname is None or self.ref_varname == "":
            logging.warning(f"Warning: ref_varname is not specified in namelist. Using item name: {self.item}")
            self.ref_varname = self.item
            self.ref_nml[self.item][f"{self.ref_source}_varname"] = self.item

    def _initialize_attributes(
        self,
        main_nl: Dict[str, Any],
        sim_nml: Dict[str, Any],
        ref_nml: Dict[str, Any],
        item: str,
        sim_source: str,
        ref_source: str,
    ):
        """Initialize class attributes from namelists."""
        self._safe_update(main_nl["general"])
        self._safe_update(ref_nml.get(item, {}))
        self._safe_update(sim_nml.get(item, {}))
        self.casedir = os.path.join(self.basedir, self.basename)
        self.sim_nml, self.ref_nml, self.item = sim_nml, ref_nml, item
        self._set_source_attributes(sim_nml, ref_nml, item, sim_source, ref_source)
        self.min_year = main_nl["general"].get("min_year", 0)  # Default to 0 (disabled) if not specified

    def _set_evaluation_variables(
        self, metric_vars: list, score_vars: list, comparison_vars: list, statistic_vars: list
    ):
        """Set evaluation-related variables."""
        self.metrics, self.scores = metric_vars, score_vars
        self.comparisons, self.statistics = comparison_vars, statistic_vars

    def _set_source_attributes(
        self, sim_nml: Dict[str, Any], ref_nml: Dict[str, Any], item: str, sim_source: str, ref_source: str
    ):
        """Set attributes specific to simulation and reference sources."""
        self.ref_corrected_wse_from = ref_nml[item].get(f"{ref_source}_corrected_wse_from")
        for source_type in ["ref", "sim"]:
            source = ref_source if source_type == "ref" else sim_source
            nml = ref_nml if source_type == "ref" else sim_nml
            from openbench.data.vertical_datum import normalize_vertical_datum_spec

            datum = nml[item].get(f"{source}_vertical_datum")
            if isinstance(datum, str):
                datum = json.loads(datum)
            datum = normalize_vertical_datum_spec(datum)
            if datum is not None:
                from openbench.config.adapter import _resolved_vertical_datum

                datum = _resolved_vertical_datum(datum, nml[item].get(f"{source}_dir"))
            setattr(self, f"{source_type}_vertical_datum", datum)
            setattr(self, f"{source_type}_time_position", nml[item].get(f"{source}_time_position") or "auto")
            setattr(self, f"{source_type}_timezone", nml[item].get(f"{source}_timezone") or 0)
            attributes = [
                "data_type",
                "varname",
                "varunit",
                "data_groupby",
                "dir",
                "tim_res",
                "grid_res",
                "syear",
                "eyear",
                "convert",
            ]
            # Preserve native numeric types for attributes used arithmetically
            # downstream (year ranges, grid resolution). Coercing them to str
            # turned `max(ref_syear, sim_syear)` into lexicographic comparison
            # and `float(ref_grid_res)` into a runtime ValueError.
            numeric_attrs = {"syear", "eyear", "grid_res"}
            for attr in attributes:
                value = nml[item].get(f"{source}_{attr}")
                if value is None:
                    setattr(self, f"{source_type}_{attr}", "")
                elif attr in numeric_attrs and isinstance(value, (int, float, bool)):
                    setattr(self, f"{source_type}_{attr}", value)
                else:
                    setattr(self, f"{source_type}_{attr}", str(value))

            for attr in ["suffix", "prefix"]:
                value = nml[item].get(f"{source}_{attr}")
                setattr(self, f"{source_type}_{attr}", str(value) if value is not None else "")

            # Handle station data
            if nml[item].get(f"{source}_data_type") == "stn":
                try:
                    setattr(self, f"{source_type}_fulllist", str(nml[item][f"{source}_fulllist"]))
                except (KeyError, TypeError):
                    try:
                        setattr(self, f"{source_type}_fulllist", str(nml["general"][f"{source}_fulllist"]))
                    except (KeyError, TypeError) as e2:
                        setattr(self, f"{source_type}_fulllist", "")
                        from openbench.data.routing import is_station_matched_item

                        item_is_matched = is_station_matched_item(self.item)
                        ref_has_filter = (
                            not item_is_matched
                            and source_type == "ref"
                            and (self._uses_merged_reference() or self._get_custom_filter() is not None)
                        )
                        if not (item_is_matched or ref_has_filter):
                            logging.error("read %s_fulllist namelist error: %s", source_type, e2)

            # Handle uparea attributes for station data
            try:
                setattr(self, f"{source_type}_max_uparea", str(nml[item][f"{source}_max_uparea"]))
                setattr(self, f"{source_type}_min_uparea", str(nml[item][f"{source}_min_uparea"]))
            except (KeyError, TypeError, AttributeError):
                pass  # Optional attributes, skip if not present

        mapping = sim_nml[item].get(f"{sim_source}_station_mapping")
        if mapping is not None and self.ref_data_type == "stn" and self.sim_data_type == "grid":
            ids = mapping["by_reference"].get(ref_source)
            if not ids:
                raise ConfigurationError(f"{item}: no native station mapping for {ref_source}")
            self.native_station_ids = {"id_var": mapping["id_var"], "ids": ids}

    def _process_data_types(self):
        """Process and validate data types."""
        # Must mirror loader.VALID_SIM_DATA_TYPES — a third value here
        # would let unsupported types pass legacy validation that the
        # loader would correctly reject.
        valid_types = ["grid", "stn"]
        for data_type in [self.ref_data_type, self.sim_data_type]:
            if data_type not in valid_types:
                logging.warning(f"Unknown data type: {data_type}. Valid types: {valid_types}")

    def _process_time_resolutions(self):
        """Process and normalize time resolutions."""
        # Handle special case for GRDC data with missing time resolution
        if (
            self.ref_source == "GRDC"
            and self.ref_data_type == "stn"
            and (not self.ref_tim_res or self.ref_tim_res == "")
        ):
            self.ref_tim_res = getattr(self, "compare_tim_res", "D")
            logging.info(f"GRDC reference time resolution set to comparison resolution: {self.ref_tim_res}")

        self.ref_tim_res_normalized, self.ref_freq = self._normalize_time_resolution(self.ref_tim_res)
        self.sim_tim_res_normalized, self.sim_freq = self._normalize_time_resolution(self.sim_tim_res)
        self._check_time_resolution_consistency()
        self._set_use_years()

    def _normalize_time_resolution(self, tim_res: str) -> Tuple[str, str]:
        """
        Normalize time resolution string.

        Args:
            tim_res: Time resolution string

        Returns:
            Tuple of (normalized_resolution, frequency_code)
        """
        if not tim_res:
            return "", ""

        tim_res = tim_res.lower().strip()

        # Handle numeric prefixes (e.g., "3hour" -> "3H")
        match = re.match(r"(\d+)(.+)", tim_res)
        if match:
            number, unit = match.groups()
            freq_code = self.freq_map.get(unit.lower(), unit)
            return f"{number}{freq_code}", f"{number}{freq_code}"

        # Handle standard resolutions
        freq_code = self.freq_map.get(tim_res, tim_res)
        return tim_res, freq_code

    def _check_time_resolution_consistency(self):
        """Check if time resolutions are consistent and valid."""
        if not self._is_valid_resolution(self.ref_freq) or not self._is_valid_resolution(self.sim_freq):
            logging.warning(f"Invalid time resolution detected: ref={self.ref_freq}, sim={self.sim_freq}")

        if self.ref_freq != self.sim_freq:
            logging.info(f"Different time resolutions: ref={self.ref_freq}, sim={self.sim_freq}")
            # Try to determine if they can be aligned
            try:
                ref_td = self._resolution_to_timedelta(self.ref_freq)
                sim_td = self._resolution_to_timedelta(self.sim_freq)
                if ref_td != sim_td:
                    # Only show warning once per instance
                    if not self._time_resolution_warning_shown:
                        logging.warning("Time resolution mismatch may cause alignment issues")
                        self._time_resolution_warning_shown = True
            except (ValueError, AttributeError, TypeError) as e:
                logging.warning(f"Could not compare time resolutions: {self.ref_freq} vs {self.sim_freq} ({e})")

    def _is_valid_resolution(self, resolution: str) -> bool:
        """Check if a resolution string is valid."""
        return bool(
            resolution
            and (
                resolution in self.freq_map.values()
                or any(resolution.endswith(freq) for freq in self.freq_map.values())
            )
        )

    def _resolution_to_timedelta(self, resolution: str) -> pd.Timedelta:
        """Convert resolution string to pandas Timedelta."""
        if not resolution:
            raise ValueError("Empty resolution string")

        # Handle frequency codes
        freq_map = {"H": "hours", "D": "days", "M": "months", "Y": "years", "W": "weeks"}

        match = re.match(r"(\d*)([HDMYW])", resolution)
        if match:
            number, unit = match.groups()
            number = int(number) if number else 1
            unit_name = freq_map.get(unit, unit)

            # Handle months and years specially
            if unit == "M":
                return pd.Timedelta(days=30 * number)  # Approximate
            elif unit == "Y":
                return pd.Timedelta(days=365 * number)  # Approximate
            else:
                return pd.Timedelta(**{unit_name: number})

        raise ValueError(f"Cannot parse resolution: {resolution}")

    def _streamflow_hii_limit(self):
        limit = getattr(self, "streamflow_max_hii", None)
        return limit if limit is not None and self.item.casefold() == "streamflow" else None

    def _process_station_data(self):
        """Process station data if applicable."""

        if self._streamflow_hii_limit() is not None and self.ref_data_type != "stn":
            raise ConfigurationError("Streamflow HII filtering requires a station reference with HII.")

        if self.ref_data_type == "stn" or self.sim_data_type == "stn":
            if (
                getattr(self, "only_drawing", False)
                and getattr(self, "ref_vertical_datum", None) is None
                and getattr(self, "sim_vertical_datum", None) is None
            ):
                # Redraw reads precomputed evaluation CSVs directly; skip raw-grid
                # station matching (which fails when only_drawing skips MPAS prepare).
                cached_list = os.path.join(self.casedir, f"stn_{self.ref_source}_{self.sim_source}_list.csv")
                if os.path.exists(cached_list):
                    self.ref_fulllist = cached_list
                    self.stn_list = read_station_csv(cached_list, header=0)
                else:
                    self.stn_list = pd.DataFrame()
                self.stn_info = self.stn_list
                return
            try:
                self._read_and_merge_station_lists()
            except Exception as e:
                # Preserve the original I/O / parse error in self for the
                # downstream "No stations selected" raise so the user sees
                # the real cause (missing file, bad CSV, mismatched columns)
                # rather than a misleading empty-list message.
                self._station_list_error = e
                logging.error(f"Error processing station data: {e}")
                self.stn_list = pd.DataFrame()
            self._filter_stations()

            # Also initialize stn_info for backward compatibility
            if hasattr(self, "stn_list"):
                self.stn_info = self.stn_list
            else:
                self.stn_info = pd.DataFrame()

    def _uses_merged_reference(self):
        from openbench.data.routing import is_station_matched_item

        prefix = getattr(self, "ref_prefix", "")
        return (
            bool(prefix)
            and getattr(self, "ref_data_type", None) == "stn"
            and is_station_product(self.ref_source, prefix)
            and not (
                is_station_matched_item(self.item) and getattr(self._get_custom_filter(), "is_station_matcher", False)
            )
        )

    def _read_and_merge_station_lists(self):
        """Use a supplied selection, or index a merged reference at evaluation time."""
        ref = self.ref_data_type == "stn"
        sim = self.sim_data_type == "stn"
        if sim and not self.sim_fulllist:
            self.stn_list = pd.DataFrame()
            return
        if ref:
            if self.ref_fulllist:
                self.ref_stn_list = read_station_csv(self.ref_fulllist, header=0)
            elif self._uses_merged_reference():
                from openbench.data.merged_station_index import merged_station_list
                from openbench.data.time_position import get_time_position

                path = station_product_path(self.ref_dir, self.ref_prefix, self.ref_suffix)
                self.ref_stn_list = merged_station_list(
                    path,
                    self.ref_varname or self.item,
                    position=get_time_position(self, "ref"),
                    tim_res=self.ref_tim_res,
                )
            else:
                # River-network matching and user filters provide their own station tables.
                self.stn_list = pd.DataFrame()
                return
        if sim:
            self.sim_stn_list = read_station_csv(self.sim_fulllist, header=0)
        self._rename_station_columns(sim_only=not ref, ref_only=not sim)
        if ref and self.ref_fulllist:
            self._resolve_relative_paths(self.ref_stn_list, "ref_dir", self.ref_fulllist, getattr(self, "ref_dir", ""))
        if sim:
            self._resolve_relative_paths(self.sim_stn_list, "sim_dir", self.sim_fulllist, getattr(self, "sim_dir", ""))
        if ref and sim:
            self.stn_list = self._match_station_lists(self.sim_stn_list, self.ref_stn_list)
        elif sim:
            self.stn_list = self.sim_stn_list
        else:
            self.stn_list = self.ref_stn_list
            if "Flag" not in self.stn_list.columns:
                self.stn_list["Flag"] = True

    @staticmethod
    def _match_station_lists(
        sim_stn: pd.DataFrame, ref_stn: pd.DataFrame, spatial_threshold_deg: float = 0.01
    ) -> pd.DataFrame:
        """Match two station lists for stn×stn evaluation.

        Strategy:
        1. Inner join on ID (zero padding ignored, e.g. "0009463" == "9463")
        2. If ID match yields nothing, fall back to nearest-neighbor spatial matching
           within `spatial_threshold_deg` (~1 km at equator)

        Returns merged DataFrame with both sim and ref columns.
        """
        # 1. Try ID match
        merged = merge_on_station_id(sim_stn, ref_stn)
        if len(merged) > 0:
            n_sim = len(sim_stn)
            n_ref = len(ref_stn)
            logging.info(
                "Station matching by ID: %d matches (sim=%d, ref=%d)",
                len(merged),
                n_sim,
                n_ref,
            )
            return merged

        # 2. Fallback: spatial nearest-neighbor matching
        logging.warning(
            "No ID matches between sim (%d stations) and ref (%d stations). "
            "Attempting spatial matching (threshold=%.4f°)...",
            len(sim_stn),
            len(ref_stn),
            spatial_threshold_deg,
        )

        sim_lat = sim_stn.get("sim_lat", sim_stn.get("lat"))
        sim_lon = sim_stn.get("sim_lon", sim_stn.get("lon"))
        ref_lat = ref_stn.get("ref_lat", ref_stn.get("lat"))
        ref_lon = ref_stn.get("ref_lon", ref_stn.get("lon"))

        if sim_lat is None or sim_lon is None or ref_lat is None or ref_lon is None:
            logging.error("Cannot perform spatial matching: lat/lon columns missing")
            return pd.DataFrame()

        import numpy as np

        rows = []
        ref_lats = ref_lat.values.astype(float)
        ref_lons = ref_lon.values.astype(float)

        for idx, sim_row in sim_stn.iterrows():
            slat = float(sim_row.get("sim_lat", sim_row.get("lat", np.nan)))
            slon = float(sim_row.get("sim_lon", sim_row.get("lon", np.nan)))
            if np.isnan(slat) or np.isnan(slon):
                continue

            # Great-circle angular distance in degrees. This preserves the
            # existing threshold units while handling dateline wrap and high latitudes.
            lat1 = np.radians(slat)
            lat2 = np.radians(ref_lats)
            dlat = lat2 - lat1
            dlon = np.radians((ref_lons - slon + 180.0) % 360.0 - 180.0)
            hav = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
            dist = np.degrees(2.0 * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0))))
            min_idx = np.argmin(dist)
            min_dist = dist[min_idx]

            if min_dist <= spatial_threshold_deg:
                # Merge sim and ref rows
                ref_row = ref_stn.iloc[min_idx]
                combined = {}
                combined["ID"] = sim_row.get("ID", ref_row.get("ID", f"stn_{len(rows)}"))
                for col in sim_stn.columns:
                    if col != "ID":
                        combined[col] = sim_row[col]
                for col in ref_stn.columns:
                    if col != "ID" and col not in combined:
                        combined[col] = ref_row[col]
                # Keep the simulation ID for paired outputs, but select the reference by its own label.
                combined["ref_station_id"] = ref_row["ID"]
                rows.append(combined)

        if rows:
            result = pd.DataFrame(rows)
            logging.info("Spatial matching: %d matches found", len(result))
            return result
        else:
            logging.warning("Spatial matching found no matches within threshold")
            return pd.DataFrame()

    @staticmethod
    def _resolve_relative_paths(df: pd.DataFrame, col: str, csv_path: str, root_dir: str = "") -> None:
        """Resolve relative paths in a DataFrame column.

        Strategy: if the path is relative, try to find the file by:
        1. Resolving against the CSV directory
        2. If not found, use root_dir + basename (station files are often directly in root_dir)
        """
        if col not in df.columns or not csv_path:
            return
        csv_dir = os.path.dirname(os.path.abspath(csv_path))

        def _resolve(p):
            if pd.isna(p):
                return p
            p = os.path.expanduser(os.path.expandvars(str(p)))
            if os.path.isabs(p):
                return p
            # Try 1: resolve against CSV dir
            resolved = os.path.normpath(os.path.join(csv_dir, p))
            if os.path.exists(resolved):
                return resolved
            # Try 2: root_dir + basename
            if root_dir:
                resolved2 = os.path.join(root_dir, os.path.basename(p))
                if os.path.exists(resolved2):
                    return resolved2
            # Fallback: return the CSV-dir resolution (will fail later with clear error)
            return resolved

        df[col] = df[col].apply(_resolve)

    def _rename_station_columns(self, sim_only=False, ref_only=False):
        """Rename station columns to standard names."""

        def _ensure_side_time_columns(df: pd.DataFrame, side: str) -> None:
            syear_col = f"{side}_syear"
            eyear_col = f"{side}_eyear"
            if syear_col not in df.columns and "use_syear" in df.columns:
                df[syear_col] = df["use_syear"]
            if eyear_col not in df.columns and "use_eyear" in df.columns:
                df[eyear_col] = df["use_eyear"]

        if not ref_only and hasattr(self, "sim_stn_list"):
            self.sim_stn_list = self.sim_stn_list.rename(
                columns={
                    "SYEAR": "sim_syear",
                    "EYEAR": "sim_eyear",
                    "DIR": "sim_dir",
                    "LON": "sim_lon",
                    "LAT": "sim_lat",
                },
            )
            _ensure_side_time_columns(self.sim_stn_list, "sim")
        if not sim_only and hasattr(self, "ref_stn_list"):
            self.ref_stn_list = self.ref_stn_list.rename(
                columns={
                    "SYEAR": "ref_syear",
                    "EYEAR": "ref_eyear",
                    "DIR": "ref_dir",
                    "LON": "ref_lon",
                    "LAT": "ref_lat",
                },
            )
            _ensure_side_time_columns(self.ref_stn_list, "ref")

        # Also rename in combined station list if it exists
        if hasattr(self, "stn_list") and not self.stn_list.empty:
            # Standard column mapping for coordinates and other fields
            from openbench.data.coordinates import VERTICAL_COORDINATE_MAP

            column_mapping = {
                "id": "ID",
                "Id": "ID",
                "site_id": "ID",
                "site": "ID",
                "longitude": "lon",
                "Longitude": "lon",
                "LON": "lon",
                "Long": "lon",
                "latitude": "lat",
                "Latitude": "lat",
                "LAT": "lat",
                "Lat": "lat",
            }
            column_mapping.update(VERTICAL_COORDINATE_MAP)

            # Handle side-specific station columns based on data types.
            if self.ref_data_type == "stn" and self.sim_data_type != "stn":
                column_mapping.update({"DIR": "ref_dir", "SYEAR": "ref_syear", "EYEAR": "ref_eyear"})
            elif self.sim_data_type == "stn" and self.ref_data_type != "stn":
                column_mapping.update({"DIR": "sim_dir", "SYEAR": "sim_syear", "EYEAR": "sim_eyear"})
            self.stn_list = self.stn_list.rename(columns=column_mapping)
            # Generated station lists commonly carry use_syear/use_eyear rather
            # than side-specific names; mirror them before filtering so the
            # branches below do not fail with KeyError.
            if self.ref_data_type == "stn":
                _ensure_side_time_columns(self.stn_list, "ref")
            if self.sim_data_type == "stn":
                _ensure_side_time_columns(self.stn_list, "sim")

    def _filter_stations(self):
        """Filter stations based on criteria."""
        if not hasattr(self, "stn_list") or self.stn_list is None:
            self.stn_list = pd.DataFrame()

        if self.ref_source.lower() != "grdc" and self.stn_list.empty:
            logging.debug("No station list available for filtering; attempting to generate one.")

        initial_count = len(self.stn_list)
        mapping = getattr(self, "native_station_ids", None)
        custom_filter = self._get_custom_filter()
        if self._streamflow_hii_limit() is not None and not getattr(custom_filter, "is_station_matcher", False):
            raise ConfigurationError(
                "Streamflow HII filtering requires a consolidated station NetCDF reference with HII."
            )
        if custom_filter is not None:
            logging.info(f"Applying custom filter for {self.ref_source}")
            # A failed matcher or user selection never authorizes an unvetted list.
            custom_filter(self)
        else:
            self._apply_default_filter()

        if mapping and not self.stn_list.empty:
            ids = self.stn_list["ID"].astype(str)
            if ids.duplicated().any():
                raise ConfigurationError(f"{self.ref_source}: duplicate station IDs for native ID matching")
            keep = ids.isin(mapping["ids"])
            if not keep.all():
                logging.info("Native ID matching excluded %d unmapped stations", (~keep).sum())
                self.stn_list = self.stn_list.loc[keep].reset_index(drop=True)

        basin_mask = getattr(self, "basin_mask", None)
        if basin_mask and not self.stn_list.empty:
            from openbench.data.basin_mask import filter_stations_by_basin_mask

            before_mask = len(self.stn_list)
            self.stn_list = filter_stations_by_basin_mask(self.stn_list, basin_mask)
            logging.info("Basin mask filtering: %d -> %d stations", before_mask, len(self.stn_list))

        if hasattr(self, "stn_list"):
            if self.stn_list.empty:
                cause = getattr(self, "_station_list_error", None)
                message = "No stations selected. Check filter criteria."
                if cause is not None:
                    message = f"{message} Station list error: {cause}"
                logging.error(message)
                raise ValueError(message)

            # Always write to a case-specific path to avoid overwriting the original ref CSV
            stn_list_path = os.path.join(self.casedir, f"stn_{self.ref_source}_{self.sim_source}_list.csv")
            os.makedirs(os.path.dirname(stn_list_path), exist_ok=True)
            self.ref_fulllist = stn_list_path
            self.stn_list.to_csv(stn_list_path, index=False)
            final_count = len(self.stn_list)
            logging.info(f"Station filtering: {initial_count} -> {final_count} stations")

    def _get_custom_filter(self):
        """Get custom filter function for the reference source.

        Priority:
        1. River-network station_matching config in reference_catalog.yaml → StationMatcher engine
        2. User Python filter
        3. None → default filter
        """
        # Priority 1: station_matching config from reference catalog
        try:
            from openbench.data.registry.manager import get_registry

            mgr = get_registry()
            ref = mgr.get_reference(self.ref_source)
            if ref and ref.station_matching:
                from openbench.data.routing import RESERVOIR_STATION_MATCHED_ITEMS, is_station_matched_item

                matched_items = [name for name in ref.variables if is_station_matched_item(name)]
                if not matched_items:
                    logging.warning(
                        "Ignoring station_matching for reference %s, which has no supported river-network "
                        "variable; rescan the reference catalog to generate a station list.",
                        self.ref_source,
                    )
                elif is_station_matched_item(self.item):
                    sm = ref.station_matching
                    # A multi-item dataset or the shared reservoir NC needs
                    # separate scratch files for each evaluated variable.
                    per_item_scratch = len(matched_items) > 1 or any(
                        name.casefold() in RESERVOIR_STATION_MATCHED_ITEMS for name in matched_items
                    )

                    def _station_matcher_filter(info):
                        from openbench.data.station_matcher import (
                            DIST_DATASET_SUFFIX,
                            resolve_station_dataset,
                            run_station_matching,
                            station_dataset_candidates,
                        )

                        dataset_path = resolve_station_dataset(info.ref_dir, sm.dataset_file)
                        if dataset_path is None:
                            tried = ", ".join(str(p) for p in station_dataset_candidates(info.ref_dir, sm.dataset_file))
                            raise FileNotFoundError(f"Station dataset not found; tried {tried}")
                        varname = getattr(info, "ref_varname", None)
                        if isinstance(varname, (list, tuple)):
                            varname = varname[0] if varname else ""
                        # An explicit distribution can share its filename with another source's fallback.
                        scratch_name = dataset_path.stem
                        if sm.dataset_file.endswith(DIST_DATASET_SUFFIX):
                            scratch_name = filename_component(ref.name)
                        run_station_matching(
                            info,
                            str(dataset_path),
                            method="native_id" if getattr(info, "native_station_ids", None) else sm.method,
                            station_id_var=sm.station_id_var,
                            lon_var=sm.lon_var,
                            lat_var=sm.lat_var,
                            area_var=sm.area_var,
                            discharge_var=sm.discharge_var,
                            time_var=sm.time_var,
                            max_uparea=sm.max_uparea,
                            time_format=sm.time_format,
                            scratch_subdir=f"{scratch_name}_{info.item}" if per_item_scratch else scratch_name,
                            varname=varname or None,
                            varname_falls_back=str(info.item).casefold() == "streamflow",
                            max_hii=self._streamflow_hii_limit(),
                        )

                    _station_matcher_filter.is_station_matcher = True
                    return _station_matcher_filter
        except Exception as e:
            logging.debug("station_matching lookup failed for %s: %s", self.ref_source, e)

        from openbench.data.custom import variable_filter

        filter_source = getattr(self, "ref_corrected_wse_from", None) or self.ref_source
        _, func = variable_filter(filter_source)
        return func

    def _apply_default_filter(self):
        """Apply default station filtering criteria.

        Station data always uses per-station time intersection (max starts,
        min ends) — the time_alignment option only affects grid evaluations.
        """
        if not hasattr(self, "stn_list") or self.stn_list.empty:
            return

        default_syear = self._safe_int(self.syear, 1990)
        default_eyear = self._safe_int(self.eyear, 2020)
        n = len(self.stn_list)

        if self.ref_data_type == "stn" and self.sim_data_type == "stn":
            sim_years = pd.to_numeric(self.stn_list["sim_syear"], errors="coerce")
            ref_years = pd.to_numeric(self.stn_list["ref_syear"], errors="coerce")
            syear_series = pd.Series([default_syear] * n)
            self.use_syear = pd.concat([sim_years, ref_years, syear_series], axis=1).max(axis=1)

            sim_eyears = pd.to_numeric(self.stn_list["sim_eyear"], errors="coerce")
            ref_eyears = pd.to_numeric(self.stn_list["ref_eyear"], errors="coerce")
            eyear_series = pd.Series([default_eyear] * n)
            self.use_eyear = pd.concat([sim_eyears, ref_eyears, eyear_series], axis=1).min(axis=1)

        elif self.sim_data_type == "stn":
            sim_years = pd.to_numeric(self.stn_list["sim_syear"], errors="coerce")
            ref_syear_val = self._safe_int(self.ref_syear, default_syear)
            ref_syear = pd.Series([ref_syear_val] * n)
            syear_series = pd.Series([default_syear] * n)
            self.use_syear = pd.concat([sim_years, ref_syear, syear_series], axis=1).max(axis=1)

            sim_eyears = pd.to_numeric(self.stn_list["sim_eyear"], errors="coerce")
            ref_eyear_val = self._safe_int(self.ref_eyear, default_eyear)
            ref_eyear = pd.Series([ref_eyear_val] * n)
            eyear_series = pd.Series([default_eyear] * n)
            self.use_eyear = pd.concat([sim_eyears, ref_eyear, eyear_series], axis=1).min(axis=1)

        elif self.ref_data_type == "stn":
            ref_years = pd.to_numeric(self.stn_list["ref_syear"], errors="coerce")
            sim_syear_val = self._safe_int(self.sim_syear, default_syear)
            sim_syear = pd.Series([sim_syear_val] * n)
            syear_series = pd.Series([default_syear] * n)
            self.use_syear = pd.concat([ref_years, sim_syear, syear_series], axis=1).max(axis=1)

            ref_eyears = pd.to_numeric(self.stn_list["ref_eyear"], errors="coerce")
            sim_eyear_val = self._safe_int(self.sim_eyear, default_eyear)
            sim_eyear = pd.Series([sim_eyear_val] * n)
            eyear_series = pd.Series([default_eyear] * n)
            self.use_eyear = pd.concat([ref_eyears, sim_eyear, eyear_series], axis=1).min(axis=1)

        self.stn_list["use_syear"] = self.use_syear
        self.stn_list["use_eyear"] = self.use_eyear

        # Basic validity filter: only select stations with a meaningful time range.
        valid_time_range = (self.stn_list["use_eyear"] - self.stn_list["use_syear"]) >= 0
        self.stn_list["Flag"] = valid_time_range

        lon_col = None
        for col in ["ref_lon", "sim_lon", "lon", "LON", "longitude", "Longitude"]:
            if col in self.stn_list.columns:
                lon_col = col
                break

        lat_col = None
        for col in ["ref_lat", "sim_lat", "lat", "LAT", "latitude", "Latitude"]:
            if col in self.stn_list.columns:
                lat_col = col
                break

        if hasattr(self, "min_lon") and hasattr(self, "max_lon") and lon_col:
            lon_filter = (self.stn_list[lon_col] >= float(self.min_lon)) & (
                self.stn_list[lon_col] <= float(self.max_lon)
            )
            self.stn_list["Flag"] = self.stn_list["Flag"] & lon_filter

        if hasattr(self, "min_lat") and hasattr(self, "max_lat") and lat_col:
            lat_filter = (self.stn_list[lat_col] >= float(self.min_lat)) & (
                self.stn_list[lat_col] <= float(self.max_lat)
            )
            self.stn_list["Flag"] = self.stn_list["Flag"] & lat_filter

        if hasattr(self, "min_year") and self.min_year is not None:
            try:
                min_year_val = float(self.min_year)
                if min_year_val > 0:
                    available_years = self.stn_list["use_eyear"] - self.stn_list["use_syear"] + 1
                    year_filter = available_years >= min_year_val
                    self.stn_list["Flag"] = self.stn_list["Flag"] & year_filter
            except (ValueError, AttributeError):
                pass

        if hasattr(self, "ref_max_uparea") and hasattr(self, "ref_min_uparea"):
            try:
                max_uparea = float(self.ref_max_uparea) if self.ref_max_uparea else float("inf")
                min_uparea = float(self.ref_min_uparea) if self.ref_min_uparea else 0

                if "uparea" in self.stn_list.columns:
                    uparea_filter = (self.stn_list["uparea"] >= min_uparea) & (self.stn_list["uparea"] <= max_uparea)
                    self.stn_list["Flag"] = self.stn_list["Flag"] & uparea_filter
            except (ValueError, AttributeError):
                pass

        # For grid reference data (like GLEAM) used with station simulation data,
        # apply additional validation to ensure data availability
        if self.ref_data_type == "grid" and self.sim_data_type == "stn":
            # Check reference coverage; this is more conservative than flagging all stations as True.
            ref_sy = self._safe_int(self.ref_syear, 1900)
            ref_ey = self._safe_int(self.ref_eyear, 2100)
            ref_time_coverage = (self.stn_list["use_syear"] >= ref_sy) & (self.stn_list["use_eyear"] <= ref_ey)
            self.stn_list["Flag"] = self.stn_list["Flag"] & ref_time_coverage

        # Keep only flagged stations
        self.stn_list = self.stn_list[self.stn_list["Flag"]]
        logging.info(f"Total number of stations selected: {len(self.stn_list)}")

        # Fail fast if no stations are selected; downstream processing cannot
        # evaluate an empty station list usefully.
        if len(self.stn_list) == 0:
            logging.error("No stations selected after filtering. Check filter criteria.")
            logging.error(f"Reference data type: {self.ref_data_type}, time range: {self.ref_syear}-{self.ref_eyear}")
            logging.error(f"Simulation data type: {self.sim_data_type}")
            raise ValueError("No stations selected after filtering. Check filter criteria.")

    @staticmethod
    def _safe_int(value, default=None):
        """Safely convert a value to integer, returning default if conversion fails."""
        if value is None or value == "" or (isinstance(value, str) and value.strip() == ""):
            return default
        try:
            return int(value)
        except (ValueError, TypeError):
            return default

    def _set_use_years(self):
        """Set the use years based on the evaluation timeframe and time_alignment mode.

        Modes:
          - intersection (default): max(starts), min(ends) across ref, sim, config
          - per_pair: ref∩sim∩config for this specific pair (same formula, but the
            result is per-pair because each sim has its own syear/eyear)
          - strict: use config years exactly; warn if ref or sim doesn't fully cover
        """
        time_alignment = getattr(self, "time_alignment", "intersection")

        ref_sy = self._safe_int(self.ref_syear)
        sim_sy = self._safe_int(self.sim_syear)
        gen_sy = self._safe_int(self.syear, 1990)

        ref_ey = self._safe_int(self.ref_eyear)
        sim_ey = self._safe_int(self.sim_eyear)
        gen_ey = self._safe_int(self.eyear, 2020)

        if time_alignment == "strict":
            # Use config years exactly; validate coverage
            self.use_syear = gen_sy
            self.use_eyear = gen_ey
            if ref_sy is not None and ref_sy > gen_sy:
                logging.warning("strict mode: ref starts at %d but config requires %d", ref_sy, gen_sy)
            if ref_ey is not None and ref_ey < gen_ey:
                logging.warning("strict mode: ref ends at %d but config requires %d", ref_ey, gen_ey)
            if sim_sy is not None and sim_sy > gen_sy:
                logging.warning("strict mode: sim starts at %d but config requires %d", sim_sy, gen_sy)
            if sim_ey is not None and sim_ey < gen_ey:
                logging.warning("strict mode: sim ends at %d but config requires %d", sim_ey, gen_ey)
        else:
            # intersection and per_pair: same formula (max starts, min ends)
            # For per_pair the difference is that the runner calls this once per
            # sim-ref pair with that pair's own syear/eyear, so the result is
            # naturally per-pair.  For intersection across multiple sims, the
            # runner's _preprocess_variable iterates serially and the minyear/
            # maxyear from the first pair is reused (existing behaviour).
            syear_values = [v for v in [ref_sy, sim_sy, gen_sy] if v is not None]
            eyear_values = [v for v in [ref_ey, sim_ey, gen_ey] if v is not None]

            self.use_syear = max(syear_values) if syear_values else 1990
            self.use_eyear = min(eyear_values) if eyear_values else 2020

    # Removed dead methods: `to_dict`, `_check_station_file`, and the
    # `@cached`-decorated `_process_station_batch` had zero call sites
    # across the codebase. Their continued presence would (a) keep the
    # `joblib.Parallel` + `cached` decorator import surface live for no
    # benefit and (b) silently come back to life if anyone ever called
    # `_process_station_batch` and ran into the broken cache key state
    # documented in the audit notes.
