"""openbench check command."""

from __future__ import annotations

import functools
import os
from collections.abc import Iterable
from contextlib import contextmanager
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import click

from openbench.cli._names import resolve_variable_filters
from openbench.cli._reference_errors import emit_reference_resolution_error
from openbench.cli._simulation_validation import simulation_root_errors
from openbench.config.adapter import UNRESOLVED_ENV_RE
from openbench.config.provenance import PROVENANCE_FIELDS
from openbench.config.reference_coverage import (
    required_reference_years,
    simulation_evaluation_years,
    simulation_file_years,
)
from openbench.config.schema import ZenodoFile, evaluation_years
from openbench.config.user_settings import expand_path_with_ref_root
from openbench.data.file_lookup import file_candidate_names as _file_candidate_names
from openbench.data.path_guidance import station_product_files, station_product_status
from openbench.data.registry.schema import reference_years
from openbench.data.registry.station_names import station_distribution_filename
from openbench.data.routing import is_routing_prefix
from openbench.data.simulation_inputs import native_input_plans, needs_preparation, reference_targets
from openbench.util._nc_paths import open_nc_dataset, open_nc_header
from openbench.util.names import get_mapping_key_case_insensitive
from openbench.util.static_datasets import static_dataset_candidates, static_dataset_exists

_VALID_DATA_GROUPBY = {"year", "month", "day", "single"}
_VALID_WEIGHTS = {"area", "mass", "none"}
_BASIC_ANALYSIS_ITEMS = {"Mean", "Median", "Max", "Min", "Sum"}


def _expanded_path(raw: str, what: str) -> tuple[Path | None, str | None]:
    expanded = expand_path_with_ref_root(raw)
    if UNRESOLVED_ENV_RE.search(expanded):
        return None, f"{what} contains unresolved environment variable: {raw}"
    return Path(expanded), None


def _expanded_reference_path(raw: str) -> tuple[Path | None, str | None]:
    return _expanded_path(raw, "Reference root")


def _has_nearby_netcdf_files(path: Path) -> bool:
    from openbench.data.file_lookup import iter_netcdf_paths

    return next(iter_netcdf_paths(str(path)), None) is not None


def _figlib_names(section: str) -> set[str]:
    from importlib.resources import files

    import yaml

    # Keep this as a Traversable so it works when OpenBench is imported
    # directly from a zipped wheel.
    figlib = files("openbench.data.fignml") / "figlib.yaml"
    try:
        data = yaml.safe_load(figlib.read_text(encoding="utf-8")) or {}
    except OSError:
        return set()
    names = set()
    for key in data.get(section) or {}:
        names.add(key[:-7] if key.endswith("_source") else key)
    # Basic_source is a shared plotting template for the five basic analyses.
    return names - {"Basic"}


def _suggestion(name: str, valid: set[str]) -> str:
    if name == "Basic" and _BASIC_ANALYSIS_ITEMS <= valid:
        return " Choose Mean, Median, Min, Max or Sum."
    matches = get_close_matches(name, sorted(valid), n=1, cutoff=0.55)
    return f" Did you mean '{matches[0]}'?" if matches else ""


def _validate_string_list(raw: Any, label: str) -> tuple[list[str], list[str]]:
    if raw is None:
        return [], []
    if not isinstance(raw, list):
        return [], [f"{label} must be a list of strings, got {type(raw).__name__}"]
    errors = []
    values = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str):
            errors.append(f"{label}[{idx}] must be a string, got {type(item).__name__}")
        else:
            values.append(item)
    return values, errors


def _validate_names(kind: str, values: list[str], valid: set[str]) -> list[str]:
    errors = []
    for name in values:
        if name not in valid:
            errors.append(f"Unknown {kind} '{name}'.{_suggestion(name, valid)}")
    return errors


def _timezone_findings(value: Any, label: str) -> tuple[list[str], list[str]]:
    if value is None:
        return [], []
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return [f"{label} must be a numeric hour offset, got {type(value).__name__}"], []
    if value < -12 or value > 14:
        return [], [f"{label} timezone {value} is outside the usual [-12, 14] hour range"]
    return [], []


def _data_groupby_error(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value.lower() not in _VALID_DATA_GROUPBY:
        return f"{label} data_groupby '{value}' is invalid; expected one of Year, Month, Day, single"
    return None


def _nearest_existing_parent(path: Path) -> Path | None:
    current = path if path.exists() else path.parent
    while current != current.parent:
        if current.exists():
            return current
        current = current.parent
    return current if current.exists() else None


def _config_findings(cfg) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if cfg.project.basin_mask:
        from openbench.data.basin_mask import validate_extent_covers_basin

        configured_extent = (
            cfg.project.lon_range[0],
            cfg.project.lon_range[1],
            cfg.project.lat_range[0],
            cfg.project.lat_range[1],
        )
        try:
            validate_extent_covers_basin(configured_extent, cfg.project.basin_mask)
        except ValueError as exc:
            errors.append(str(exc))

    output_path, output_error = _expanded_path(str(cfg.project.output_dir), "project.output_dir")
    if output_error:
        errors.append(output_error)
    elif output_path is not None:
        if output_path.exists() and not output_path.is_dir():
            errors.append(f"project.output_dir exists but is not a directory: {output_path}")
        else:
            writable_target = output_path if output_path.exists() else _nearest_existing_parent(output_path)
            if writable_target is None:
                warnings.append(f"project.output_dir has no existing parent to check: {output_path}")
            elif output_path.exists() and not os.access(writable_target, os.W_OK):
                errors.append(f"project.output_dir parent is not writable: {writable_target}")
            elif not os.access(writable_target, os.W_OK):
                warnings.append(f"project.output_dir parent may not be writable: {writable_target}")

    weight = cfg.project.weight
    if weight is not None and str(weight).lower() not in _VALID_WEIGHTS:
        errors.append(f"project.weight must be one of {sorted(_VALID_WEIGHTS)}, got '{weight}'")

    tz_errors, tz_warnings = _timezone_findings(cfg.project.timezone, "project")
    errors.extend(tz_errors)
    warnings.extend(tz_warnings)

    metric_values, metric_type_errors = _validate_string_list(cfg.metrics, "metrics")
    score_values, score_type_errors = _validate_string_list(cfg.scores, "scores")
    errors.extend(metric_type_errors)
    errors.extend(score_type_errors)
    if cfg.metrics == [] and cfg.scores == []:
        errors.append("metrics and scores cannot both be empty; select at least one evaluation output")
    if metric_values:
        from openbench.core.registry import IMPLEMENTED_METRICS

        errors.extend(_validate_names("metric", metric_values, IMPLEMENTED_METRICS))
    if score_values:
        from openbench.core.registry import IMPLEMENTED_SCORES

        errors.extend(_validate_names("score", score_values, IMPLEMENTED_SCORES))

    comparison_items, comparison_type_errors = _validate_string_list(
        cfg.comparison.items,
        "comparison.items",
    )
    statistic_items, statistic_type_errors = _validate_string_list(
        cfg.statistics.items,
        "statistics.items",
    )
    errors.extend(comparison_type_errors)
    errors.extend(statistic_type_errors)
    if comparison_items:
        valid = _figlib_names("comparison_nml") | _BASIC_ANALYSIS_ITEMS
        errors.extend(_validate_names("comparison item", comparison_items, valid))
    if statistic_items:
        valid = _figlib_names("statistic_nml") | _BASIC_ANALYSIS_ITEMS | {"False_Discovery_Rate"}
        errors.extend(_validate_names("statistics item", statistic_items, valid))

    for label, entry in cfg.simulation.items():
        err = _data_groupby_error(entry.data_groupby, f"simulation.{label}")
        if err:
            errors.append(err)
        for var_name, inline in (entry.variables or {}).items():
            if not isinstance(inline, dict):
                errors.append(f"simulation.{label}.variables.{var_name} must be a mapping, got {type(inline).__name__}")
                continue
            err = _data_groupby_error(inline.get("data_groupby"), f"simulation.{label}.variables.{var_name}")
            if err:
                errors.append(err)
            tz_errors, tz_warnings = _timezone_findings(
                inline.get("timezone"),
                f"simulation.{label}.variables.{var_name}",
            )
            errors.extend(tz_errors)
            warnings.extend(tz_warnings)

    return errors, warnings


def _groupby_static_dataset_findings(cfg) -> list[str]:
    errors: list[str] = []
    groupby_requirements = {
        "IGBP_groupby": ("IGBP.nc", cfg.project.IGBP_groupby),
        "PFT_groupby": ("PFT.nc", cfg.project.PFT_groupby),
        "climate_zone_groupby": ("Climate_zone.nc", cfg.project.climate_zone_groupby),
    }
    for label, (filename, enabled) in groupby_requirements.items():
        if not enabled:
            continue
        candidates = static_dataset_candidates(filename)
        if not static_dataset_exists(filename):
            checked = ", ".join(Path(p).as_posix() for p in candidates)
            errors.append(f"{label} requires static dataset {filename} (checked: {checked})")
    return errors


# Resolved reference directories for the check() call in progress. Resolving
# one lists its data directory, and the reference, file and simulation checks
# all need it, once per simulation and variable without this.
_EFFECTIVE_REFERENCES: dict[tuple[int, int], tuple] | None = None
_FILE_INVENTORIES: dict[str, list[str]] | None = None
_UNREAD_FOLDERS: dict[str, list[str]] | None = None


@contextmanager
def _reference_resolution_cache():
    from openbench.cli._check_headers import header_cache

    global _EFFECTIVE_REFERENCES, _FILE_INVENTORIES, _UNREAD_FOLDERS
    previous = _EFFECTIVE_REFERENCES, _FILE_INVENTORIES, _UNREAD_FOLDERS
    _EFFECTIVE_REFERENCES, _FILE_INVENTORIES, _UNREAD_FOLDERS = {}, {}, {}
    try:
        with header_cache():
            yield
    finally:
        _EFFECTIVE_REFERENCES, _FILE_INVENTORIES, _UNREAD_FOLDERS = previous


def _file_inventory(directory: str) -> list[str]:
    from openbench.data.file_lookup import netcdf_inventory

    if _FILE_INVENTORIES is None:
        return netcdf_inventory(directory)
    key = os.path.normcase(os.path.abspath(directory))
    if key not in _FILE_INVENTORIES:
        _FILE_INVENTORIES[key] = netcdf_inventory(directory)
    return _FILE_INVENTORIES[key]


def _unread_folders(directory: str) -> list[str]:
    from openbench.data.file_lookup import unread_folders

    if _UNREAD_FOLDERS is None:
        return unread_folders(directory)
    key = os.path.normcase(os.path.abspath(directory))
    if key not in _UNREAD_FOLDERS:
        _UNREAD_FOLDERS[key] = unread_folders(directory)
    return _UNREAD_FOLDERS[key]


def _with_reference_resolution_cache(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with _reference_resolution_cache():
            return function(*args, **kwargs)

    return wrapper


def _effective_reference(cfg, resolved_ref):
    cache = _EFFECTIVE_REFERENCES
    key = (id(cfg), id(resolved_ref))
    if cache is not None and key in cache:
        return cache[key][2]
    result = _resolve_effective_reference(cfg, resolved_ref)
    if cache is not None:
        cache[key] = (cfg, resolved_ref, result)  # holding both keeps their ids from being reused
    return result


def _resolve_effective_reference(cfg, resolved_ref):
    from openbench.config.adapter import effective_reference_layout

    return effective_reference_layout(cfg, resolved_ref)


def _corrected_wse_field_errors(
    ref_ds, var_map, root: Path, directory: Path, dataset_path: Path | None, *, mode=None
) -> list[str]:
    from openbench.cli._check_headers import read_header, sample_paths
    from openbench.data.file_lookup import variable_names

    candidates = _file_candidate_names(getattr(var_map, "varname", None), getattr(var_map, "fallbacks", None))
    if not candidates:
        return ["Corrected water-surface elevation requires an explicit NetCDF field."]
    if dataset_path is not None:
        files = [str(dataset_path)]
    else:
        fulllist = getattr(var_map, "fulllist", None) or getattr(ref_ds, "fulllist", None)
        if not fulllist:
            return []  # A custom filter may supply the station list at runtime.
        from openbench.config.adapter import _resolve_root_relative_path
        from openbench.config.runtime_info import GeneralInfoReader
        from openbench.data.processing import StationDatasetProcessing
        from openbench.util.station_ids import read_station_csv

        list_path = _resolve_root_relative_path(fulllist, str(root))
        try:
            stations = StationDatasetProcessing._normalize_station_fulllist(read_station_csv(list_path), "ref")
        except (OSError, ValueError) as exc:
            return [f"Could not read corrected water-surface elevation station list {list_path}: {exc}"]
        if "ref_dir" not in stations or stations.empty or stations["ref_dir"].isna().any():
            return [f"Corrected water-surface elevation station list {list_path} has missing station file paths."]
        GeneralInfoReader._resolve_relative_paths(stations, "ref_dir", list_path, str(directory))
        files = list(stations["ref_dir"].unique())

    if mode == "quick":
        files = sample_paths(files)
    expected = {name.lower() for name in candidates}
    for file in files:
        if mode:
            header = read_header(str(file), mode)
            fields = frozenset(header.units) if header is not None else None
        else:
            fields = variable_names(str(file))
        if fields is None:
            return [f"Could not read corrected water-surface elevation NetCDF file {file}."]
        if expected.isdisjoint(fields):
            return [f"Corrected water-surface elevation file {file} must contain one of: {', '.join(candidates)}."]
    return []


def reference_data_findings(
    ref_ds,
    var_map,
    root: str,
    directory: str,
    *,
    max_hii: float | None = None,
    check_station_fields: bool = True,
    project_years=None,
    mode=None,
):
    """Common init/check directory and station-dataset validation."""
    if not root or not str(root).strip():
        return (
            ["Reference root is not configured; set reference.data_root or register the reference with --root-dir."],
            [],
            [],
        )
    root_path, error = _expanded_reference_path(str(root))
    path, path_error = _expanded_reference_path(str(directory))
    if error or path_error or root_path is None or path is None:
        return [error or path_error or "Reference root could not be resolved."], [], []
    info = [f"effective root: {root_path}"]
    matching = getattr(ref_ds, "station_matching", None)
    dataset_file = getattr(matching, "dataset_file", "") if matching else ""
    if max_hii is not None and (not dataset_file or ref_ds.data_type != "stn"):
        return ["Streamflow HII filtering requires a consolidated station NetCDF reference with HII."], [], info
    if dataset_file:
        path = root_path
    if not path.is_dir():
        label = "Reference data path" if getattr(var_map, "sub_dir", None) else "Reference root"
        return [f"{label} does not exist or is not a directory: {path}"], [], info
    warnings = []
    direct_path = root_path / (getattr(var_map, "sub_dir", None) or "")
    if not dataset_file and path != direct_path:
        warnings.append(f"Reference data path uses fallback: {path}")
    dataset_path = None
    if not dataset_file and getattr(ref_ds, "data_type", None) == "stn":
        product = station_product_files(ref_ds, var_map, str(root_path), path)
        if product:
            missing = [f"Missing station input: {p}" for p in product if not p.is_file()]
            if missing or not check_station_fields:
                return missing, warnings, info
            # Reading the header avoids decoding large ancillary text variables.
            nc_path = product[-1]
            candidates = _file_candidate_names(var_map.varname, getattr(var_map, "fallbacks", None))
            try:
                if mode == "deep" and len(product) == 1:
                    from openbench.data.merged_station_index import checked_station_fields

                    fields = checked_station_fields(nc_path, candidates)
                else:
                    from openbench.data.station_header_cache import station_header

                    fields = station_header(nc_path, deep=mode == "deep").fields
            except (OSError, RuntimeError, ValueError) as exc:
                return [f"Could not validate station NetCDF {nc_path}: {exc}"], warnings, info
            if not candidates or fields.isdisjoint(name.lower() for name in candidates):
                return [f"Station file {nc_path} must contain one of: {', '.join(candidates)}."], warnings, info
            if project_years and mode:
                status = station_product_status(nc_path, ref_ds, var_map, project_years, deep=mode == "deep")
                if status in ("No overlapping years", "Invalid file"):
                    return [f"{status} for {var_map.varname} in {nc_path} (project {project_years})"], warnings, info
                if status == "Partial":
                    warnings.append(f"Partial station file coverage for project {project_years}: {nc_path}")
            return [], warnings, info
    if dataset_file and matching is not None:
        from openbench.data.station_matcher import resolve_station_dataset, station_dataset_candidates

        dataset_path = resolve_station_dataset(root_path, dataset_file)
        if dataset_path is None:
            tried = " or ".join(str(p) for p in station_dataset_candidates(root_path, dataset_file))
            return [f"Reference dataset file does not exist: {tried}"], warnings, info
        if check_station_fields and station_distribution_filename(ref_ds, var_map):
            status = station_product_status(dataset_path, ref_ds, var_map, project_years, deep=mode == "deep")
            if status in ("Missing variable", "No overlapping years", "Invalid file"):
                return [f"{status} for {var_map.varname} in {dataset_path}"], warnings, info
            if status == "Partial":
                warnings.append(f"Partial station file coverage for project {project_years}: {dataset_path}")
        elif check_station_fields and mode:
            problems, alerts = _station_file_findings([dataset_path], "Reference", mode)
            warnings.extend(alerts)
            if problems:
                return problems, warnings, info
        if check_station_fields:
            from openbench.data.station_matcher import RESERVOIR_STATION_MATCHED_ITEMS, validate_storage_unit

            configured = _file_candidate_names(getattr(var_map, "varname", None))
            required = (configured or [str(getattr(matching, "discharge_var", ""))])[0]
            if required.casefold() in RESERVOIR_STATION_MATCHED_ITEMS:
                import netCDF4

                from openbench.util.exceptions import DataProcessingError
                from openbench.util.names import get_mapping_value_case_insensitive

                try:
                    with open_nc_header(netCDF4.Dataset, dataset_path, "r") as dataset:
                        field = get_mapping_value_case_insensitive(dataset.variables, required)
                        if field is None:
                            return [f"Reference dataset {dataset_path} must contain '{required}'."], warnings, info
                        if required.casefold() == "dam_water_storage":
                            unit = getattr(field, "units", "") or getattr(field, "unit", "")
                            validate_storage_unit(unit, getattr(var_map, "varunit", "") or "m3", dataset_path)
                except (OSError, ValueError, RuntimeError, DataProcessingError) as exc:
                    return [str(exc)], warnings, info
        if max_hii is not None:
            import xarray as xr

            from openbench.data.station_matcher import streamflow_hii_mask
            from openbench.util.exceptions import DataProcessingError

            try:
                with open_nc_dataset(xr.open_dataset, dataset_path, decode_times=False) as dataset:
                    streamflow_hii_mask(dataset, matching.station_id_var, max_hii, dataset_path)
            except (OSError, ValueError, DataProcessingError) as exc:
                return [str(exc)], warnings, info
    elif not _has_nearby_netcdf_files(path):
        if getattr(ref_ds, "data_type", "grid") != "stn":
            # Gridded preprocessing reads files from this tree; with none it cannot run.
            return [f"Reference data path has no NetCDF files: {path}"], warnings, info
        # Station files may be listed by a station list rather than found here.
        warnings.append(f"Reference root has no NetCDF files found near: {path}")
    if (
        check_station_fields
        and getattr(ref_ds, "data_type", None) == "stn"
        and getattr(ref_ds, "_corrected_wse_from", None)
    ):
        return _corrected_wse_field_errors(ref_ds, var_map, root_path, path, dataset_path, mode=mode), warnings, info
    return [], warnings, info


def _reference_data_findings(cfg, resolved_ref, *, mode=None) -> tuple[list[str], list[str], list[str]]:
    if resolved_ref.status != "ok" or resolved_ref.ref_ds is None:
        return [], [], []
    max_hii = cfg.project.streamflow_max_hii if resolved_ref.var_name.casefold() == "streamflow" else None
    return reference_data_findings(
        *_effective_reference(cfg, resolved_ref),
        max_hii=max_hii,
        project_years=evaluation_years(cfg.project),
        mode=mode,
    )


def _simulation_probe_years(cfg, variable, resolved_refs):
    return simulation_evaluation_years(cfg, variable, resolved_refs, resolve_layout=_effective_reference)


def _year_ranges(years: Iterable[int | None]) -> str:
    """``[2001, 2002, 2003, 2008]`` -> ``"2001–2003, 2008"``."""
    ranges: list[str] = []
    ordered = sorted({year for year in years if year is not None})
    start = previous = None
    for year in ordered + [None]:
        if year is not None and previous is not None and year == previous + 1:
            previous = year
            continue
        if start is not None:
            ranges.append(str(start) if start == previous else f"{start}–{previous}")
        start = previous = year
    return ", ".join(ranges)


def _clip_monthly_gaps(raw_gaps: list[str], lo: int, hi: int) -> list[str]:
    clipped: list[str] = []
    for token in raw_gaps:
        parts = token.split("..")
        y0, m0 = (int(v) for v in parts[0].split("-"))
        y1, m1 = (int(v) for v in parts[-1].split("-"))
        start = max(y0 * 12 + m0 - 1, lo)
        end = min(y1 * 12 + m1 - 1, hi)
        if start > end:
            continue
        first = f"{start // 12:04d}-{start % 12 + 1:02d}"
        last = f"{end // 12:04d}-{end % 12 + 1:02d}"
        clipped.append(first if start == end else f"{first}..{last}")
    return clipped


def _source_month_window(project, years, grouping, tim_res, position, zone):
    """Limit monthly diagnostics to source-clock months, including borrowed boundary months."""
    from openbench.data.time_position import timezone_shift

    if str(grouping).strip().lower() != "month" or not years:
        return None
    shift = timezone_shift(tim_res, position, zone, getattr(project, "timezone", None))
    if not shift:
        return None
    from datetime import timedelta

    from openbench.data._processing_transforms import effective_date_bounds

    first = max(years[0], project.years[0])
    last = min(years[-1], project.years[1])
    start, end = effective_date_bounds(first, last, getattr(project, "date_range", None))
    if start is None or end is None:
        return None
    start -= timedelta(hours=shift)
    end -= timedelta(hours=shift)
    return start.year * 12 + start.month - 1, end.year * 12 + end.month - 1


def data_file_findings(
    kind: str,
    data_dir: str,
    *,
    prefix: str,
    suffix: str,
    data_groupby: str,
    years: list[int],
    prefix_fallback: Any = None,
    compute: Any = None,
    stream: str | None = None,
    candidate_varnames: Any = (),
    standard_varname: str = "",
    fallback_varnames: Any = None,
    inventory: list[str] | None = None,
    mode: str | None = None,
    units: dict[str, str] | None = None,
    planned_files: tuple[str, ...] = (),
    time_position: str = "auto",
    tim_res: str | None = None,
    model: str | None = None,
    strict: bool = False,
    allocation_res: float | tuple[str | None, tuple[str, ...]] | None = None,
    mesh_file: str | None = None,
    date_range: Any = None,
    source_months: tuple[int, int] | None = None,
) -> tuple[list[str], list[str]]:
    """Check the files runtime selects, including variable-aware compute fallback."""
    from openbench.cli._check_headers import check_fields, read_header, sample_paths
    from openbench.data.compute import compute_dependency_names, compute_inputs_known, compute_required_inputs
    from openbench.data.file_lookup import (
        annual_cache_prefix,
        filter_files_by_date_range,
        inventory_branches,
        mixed_branches,
        prefix_candidates,
        select_data_files,
        year_matches,
    )

    single = str(data_groupby).strip().lower() == "single"
    dependencies = compute_dependency_names(compute) if compute else []
    if stream and dependencies and mode is None:
        mode = "quick"
    candidates = list(dict.fromkeys([*candidate_varnames, *dependencies]))
    if inventory is None:
        inventory = _file_inventory(data_dir)
    if stream:
        inventory = inventory_branches(data_dir, inventory, stream=stream)
        if compute and not prefix and not suffix:
            stream = None  # Directory-only streams may use several operand filenames here.
    layout_errors, layout_warnings = [], []
    if not single and (unread := _unread_folders(data_dir)):
        layout_warnings.append(
            f"{kind} directory {data_dir} is read through its year folders; {', '.join(unread)} "
            f"also {'holds' if len(unread) == 1 else 'hold'} NetCDF files that are not read "
            "(set sub_dir to read such a folder instead)"
        )

    # Index all years by filename before limiting the quick mode's header probes.
    indexed = (
        {}
        if single
        else {
            name: year_matches(data_dir, name, suffix, years, inventory=inventory)
            for name in prefix_candidates(prefix or "", prefix_fallback)
        }
    )
    pending = set(planned_files)

    def header_names(path):
        if not mode or path in pending:
            return None
        header = read_header(path, mode)
        return frozenset(header.units) if header is not None else None

    reader = header_names if mode else None
    selected: dict[int | None, list[str]] = {}
    computed: dict[int | None, list[str]] = {}
    windows = [None] if single else years
    sample_years = set(windows[:1] + windows[-1:])
    accepted = {name.lower() for name in candidates}
    uncertain = []
    uncertain_branches = []
    review_branches = (
        mode == "quick"
        and not dependencies
        and candidates
        and len(indexed) > 1
        and not annual_cache_prefix(list(indexed))
    )
    branch_probes = 0
    for year in windows:
        named = None if year is None else {name: matches[year] for name, matches in indexed.items()}
        inspect = mode != "quick" or year in sample_years
        if review_branches and not inspect and named and sum(bool(paths) for paths in named.values()) > 1:
            # Filename order alone cannot tell which ordinary fallback preprocessing
            # selects. Confirm a potential branch conflict before reporting it.
            if any(len(paths) > 1 and mixed_branches(data_dir, {year: paths}) for paths in named.values()):
                if branch_probes >= 3:
                    uncertain_branches.append(year)
                    continue
                branch_probes += 1
                inspect = True
        pool = inventory
        limited_pool = False
        if mode == "quick" and dependencies and not is_routing_prefix(prefix):
            # Compute inputs can have unrelated prefixes. Test every required year
            # by name, but never let the fallback lookup open the whole inventory.
            if not inspect:
                # Unsampled years are normal. Only report a gap if neither a
                # named stream nor a possible compute input covers this year.
                if not (named and any(named.values())) and (
                    stream or not any(str(year) in os.path.basename(path) for path in inventory)
                ):
                    selected[year] = []
                continue
            if not stream:
                year_files = inventory if single else [p for p in inventory if str(year) in os.path.basename(p)]
                pool = sample_paths(year_files)
                limited_pool = len(pool) < len(year_files)
            if named:
                named = {key: sample_paths(paths) for key, paths in named.items()}
        files, used_compute = select_data_files(
            data_dir,
            prefix or "",
            suffix or "",
            year,
            prefix_fallback=prefix_fallback,
            data_groupby=data_groupby,
            candidate_varnames=candidates if inspect else (),
            dependencies=dependencies if inspect else (),
            inventory=pool,
            named_matches=named,
            stream=stream,
            read_names=reader,
        )
        if limited_pool and not used_compute and not any(accepted.intersection(header_names(p) or ()) for p in files):
            # select_data_files may return the original, unrelated named files
            # when a fallback stream could not be located within the sample.
            uncertain.append(year)
            continue
        if date_range and not single and files:
            files = filter_files_by_date_range(files, date_range, data_groupby=data_groupby)
        selected[year] = files
        if used_compute:
            computed[year] = files

    if uncertain_branches:
        layout_warnings.append(
            f"{kind} has multiple candidate folders for {_year_ranges(uncertain_branches)} in {data_dir}. "
            "Use --deep to verify which files preprocessing selects."
        )
    if uncertain:
        span = "the single-file layout" if single else _year_ranges(uncertain)
        layout_warnings.append(
            f"{kind} sampled files lack the expected compute inputs for {span} in {data_dir}. Use --deep to verify."
        )
    if mesh_file:
        from openbench.data.cell_mesh import check_mesh

        mesh_inputs = sorted({path for group in selected.values() for path in group if path not in pending})
        try:
            check_mesh(
                mesh_file,
                mesh_inputs if mode == "deep" else sample_paths(mesh_inputs),
                deep=mode == "deep",
                candidates=candidates,
            )
        except (OSError, ValueError, RuntimeError, IndexError, KeyError) as exc:
            layout_errors.append(f"{kind} mesh_file {mesh_file}: {exc}")
    if mode is None and str(model).casefold() in {"wrf", "cwrf"}:
        paths = [path for group in selected.values() for path in group if path not in pending]
        for path in sample_paths(paths):
            header = read_header(path, "quick")
            if header and header.coordinate_error:
                layout_errors.append(f"{kind} {path}: {header.coordinate_error}")
    if mode or compute:
        errors, warnings = check_fields(
            kind,
            data_dir,
            data_groupby,
            selected,
            mode=mode,
            allocation_res=allocation_res,
            compute=compute,
            dependencies=dependencies,
            fallback_order=[
                *(candidate_varnames if fallback_varnames is None else fallback_varnames),
                standard_varname,
            ],
            standard=standard_varname,
            units=units or {},
            pending=pending,
            years=years,
            time_position=time_position,
            tim_res=tim_res,
            model=model,
        )
        layout_errors.extend(errors)
        layout_warnings.extend(warnings)

    for found, inputs, what in (
        (
            {year: files for year, files in selected.items() if year not in computed},
            candidates if dependencies else None,
            f"{kind} files",
        ),
        (computed, dependencies, f"{kind} files holding the compute inputs ({', '.join(dependencies)})"),
    ):
        groups: dict[tuple, list] = {}
        for year, branch_info in mixed_branches(data_dir, found, dependencies=inputs, read_names=reader).items():
            groups.setdefault(branch_info, []).append(year)
        for (branches, repeated), branch_years in groups.items():
            folders = ", ".join(f"{branch}/" for branch in branches)
            span = "" if branch_years == [None] else f" for {_year_ranges(branch_years)}"
            if repeated:
                layout_errors.append(
                    f"{what}{span} exist with the same names in several folders of {data_dir} ({folders}); "
                    "preprocessing would read them together (set sub_dir to choose one folder)"
                )
            else:
                layout_warnings.append(
                    f"{what}{span} are split across folders of {data_dir} ({folders}) and are read together; "
                    "check they belong to one dataset, or set sub_dir to choose one folder"
                )
    if mode and str(data_groupby).strip().lower() == "month":
        from openbench.data._processing_transforms import monthly_date_bounds
        from openbench.data.sim_scanner import filename_coverage

        gaps = []
        for year in years:
            limits = source_months
            if limits is None and date_range:
                eff_start, eff_end = monthly_date_bounds(year, year, date_range)
                if eff_start is None or eff_end is None:
                    continue
                limits = eff_start.year * 12 + eff_start.month - 1, eff_end.year * 12 + eff_end.month - 1
            paths = selected.get(year, [])
            if mode == "quick" and dependencies:
                # Never infer a gap from a sample or an unverified compute fallback.
                if year in computed or year in uncertain:
                    continue
                paths = next((matches[year] for matches in indexed.values() if matches[year]), [])
            if paths:
                year_gaps = filename_coverage([Path(p) for p in paths], "Month", years=(year, year))[1]
                if limits is not None:
                    year_gaps = _clip_monthly_gaps(year_gaps, *limits)
                gaps.extend(year_gaps)
        if gaps:
            summary = ", ".join(gaps[:8])
            if len(gaps) > 8:
                summary += f" and {len(gaps) - 8} more gaps"
            (layout_errors if strict else layout_warnings).append(
                f"{kind} monthly files missing in {data_dir} for {summary} (based on filenames)"
            )
    missing_years = [year for year, files in selected.items() if not files]
    if not missing_years:
        return layout_errors, layout_warnings
    naming = f"prefix '{prefix or ''}', suffix '{suffix or ''}', data_groupby {data_groupby}"
    if single:
        missing = os.path.join(data_dir, f"{prefix or ''}{suffix or ''}.nc")
        messages = [f"{kind} data file not found: {missing} ({naming})"]
        from openbench.data.coordinates import glob_nc

        nearby = get_close_matches(Path(missing).name, [p.name for p in glob_nc(Path(data_dir))], n=3, cutoff=0.4)
        if nearby:
            messages[0] += f"; nearby files: {', '.join(nearby)}"
    else:
        template = f"{prefix or ''}<year>*{suffix or ''}.nc"
        messages = [
            f"{kind} data files not found in {data_dir}: {template} for {_year_ranges(missing_years)} ({naming})"
        ]
    if compute:
        note = (
            f"; no files holding all compute inputs ({', '.join(dependencies)}) were found either"
            if dependencies
            else "; preprocessing will look for files holding the compute inputs"
        )
        findings = [f"{message}{note}" for message in messages]
        if mode and compute_inputs_known(compute) and compute_required_inputs(compute)[0]:
            return [*layout_errors, *findings], layout_warnings
        return layout_errors, [*layout_warnings, *findings]
    return [*messages, *layout_errors], layout_warnings


def _naming_origin_hint(cfg, resolved_ref, var_map) -> str | None:
    """Say where a file-naming field that differs from the bundled catalog was set."""
    from openbench.config.adapter import _source_override
    from openbench.data.registry import overlay_audit as oa
    from openbench.util.names import normalize_name

    match = oa._bundled_lookup(oa._bundled_catalog("references")).get(normalize_name(resolved_ref.resolved_name))
    if match is None:
        return None
    bundled_var = oa._raw_variable(match[1].get("variables") or {}, resolved_ref.var_name) or {}
    changed = [
        field
        for field in ("prefix", "suffix", "sub_dir")
        if (getattr(var_map, field, None) or "") != (bundled_var.get(field) or "")
    ]
    if not changed:
        return None
    override = _source_override(cfg, resolved_ref.source_name) or _source_override(cfg, resolved_ref.resolved_name)
    override_vars = override.get("variables")
    if not isinstance(override_vars, dict):
        override_vars = {}
    var_override = next(
        (value for key, value in override_vars.items() if str(key).lower() == str(resolved_ref.var_name).lower()), None
    )
    fields = ", ".join(changed)
    if isinstance(var_override, dict) and any(field in var_override for field in changed):
        return f"{fields} set in reference.overrides of this config differ from the bundled catalog"
    wanted = normalize_name(resolved_ref.resolved_name)
    files = [str(path) for name, path in oa.per_file_overrides("references") if normalize_name(name) == wanted]
    if files:
        # Separate files merge after the catalog, and reset does not edit them.
        return f"{fields} differ from the bundled catalog (set in {', '.join(files)}; edit or remove the entry there)"
    return (
        f"{fields} differ from the bundled catalog (set in your ~/.openbench registry overlay; "
        f"`openbench registry reset {resolved_ref.resolved_name}` restores the bundled values)"
    )


def _reference_file_findings(
    cfg, resolved_ref, registry=None, *, planned_files: tuple[str, ...] = (), mode=None
) -> tuple[list[str], list[str]]:
    """Check the reference files preprocessing will read for one resolved reference."""
    ref_ds, var_map, _data_root, ref_dir = _effective_reference(cfg, resolved_ref)
    if getattr(ref_ds, "data_type", None) == "stn" or var_map is None:
        return [], []
    path, error = _expanded_reference_path(str(ref_dir))
    if error or path is None or (not planned_files and (not path.is_dir() or not _has_nearby_netcdf_files(path))):
        return [], []  # the directory checks already report a missing or empty directory
    if registry is None:
        from openbench.data.registry.manager import get_registry

        registry = get_registry()
    required_years = required_reference_years(cfg, registry, resolved_ref.var_name, ref_ds, var_map)
    from openbench.cli._check_headers import declared_units
    from openbench.config.adapter import reference_time_position

    position = reference_time_position(cfg, resolved_ref)
    grouping = getattr(ref_ds, "data_groupby", "Year")
    cadence = getattr(ref_ds, "tim_res", None)
    errors, warnings = data_file_findings(
        "Reference",
        str(path),
        prefix=getattr(var_map, "prefix", ""),
        suffix=getattr(var_map, "suffix", ""),
        data_groupby=grouping,
        years=required_years,
        strict=getattr(cfg.project, "time_alignment", None) == "strict",
        time_position=position,
        tim_res=cadence,
        source_months=_source_month_window(
            cfg.project, required_years, grouping, cadence, position, getattr(ref_ds, "timezone", None)
        ),
        prefix_fallback=getattr(var_map, "prefix_fallback", None),
        compute=getattr(var_map, "compute", None),
        standard_varname=resolved_ref.var_name,
        fallback_varnames=_file_candidate_names(getattr(var_map, "varname", None))[:1]
        + _file_candidate_names([], getattr(var_map, "fallbacks", None)),
        candidate_varnames=_file_candidate_names(
            getattr(var_map, "varname", None), getattr(var_map, "fallbacks", None)
        ),
        inventory=[*_file_inventory(str(path)), *planned_files] if planned_files else None,
        mode=mode,
        units=declared_units(var_map) if mode else None,
        planned_files=planned_files,
        date_range=getattr(cfg.project, "date_range", None),
    )
    if errors or warnings:
        try:
            hint = _naming_origin_hint(cfg, resolved_ref, var_map)
        except Exception:  # a hint must never hide the finding itself
            hint = None
        if hint:
            errors = [f"{message}; {hint}" for message in errors]
            warnings = [f"{message}; {hint}" for message in warnings]
    return errors, warnings


def _tim_res_rank(value: str | None) -> int:
    from openbench.data.registry._tim_res import _tim_res_rank as scanner_tim_res_rank

    return scanner_tim_res_rank(value or "")


def _years_findings(
    name: str,
    data_years: Any,
    project_years: list[int],
    *,
    kind: str = "Reference",
    qualifier: str = "",
) -> tuple[list[str], list[str]]:
    years_label = f"{qualifier} years" if qualifier else "years"
    if not data_years:
        return [], [f"{kind} '{name}' has no registered years; using project years at runtime"]
    if not isinstance(data_years, list) or len(data_years) < 2:
        return [], [f"{kind} '{name}' {years_label} metadata is incomplete: {data_years}"]
    data_start, data_end = data_years[0], data_years[1]
    proj_start, proj_end = project_years[0], project_years[1]
    if data_end < proj_start or data_start > proj_end:
        return [
            f"{kind} '{name}' {years_label} [{data_start}, {data_end}] do not overlap "
            f"project years [{proj_start}, {proj_end}]"
        ], []
    if data_start > proj_start or data_end < proj_end:
        return [], [
            f"{kind} '{name}' {years_label} [{data_start}, {data_end}] only partially cover "
            f"project years [{proj_start}, {proj_end}]"
        ]
    return [], []


def _station_file_findings(files, label, mode):
    from openbench.cli._check_headers import _examples, read_header, sample_paths
    from openbench.data._nc_integrity import file_problem, file_problems
    from openbench.data.coordinates import is_metadata_path

    paths = list(
        dict.fromkeys(
            str(p) for p in files if str(p).lower().endswith((".nc", ".nc4")) and not is_metadata_path(Path(p))
        )
    )
    sample = sample_paths(paths) if mode == "quick" else paths
    issues = file_problems((p for p in paths if p not in sample), sample=True) if mode == "quick" else []
    for path in sample:
        if read_header(path, mode) is None:
            reason = file_problem(path) or "unreadable or missing NetCDF"
            issues.append(f"{path} ({reason})")
    if not issues:
        return [], []
    messages = [f"{label} could not read station NetCDF headers: {_examples(issues)}"]
    return (messages, []) if mode == "deep" else ([], messages)


def _fulllist_path_findings(
    raw: str, label: str, root_dir: str | None = None, *, mode=None, directory=None, side="sim"
) -> tuple[list[str], list[str]]:
    from openbench.config.adapter import _resolve_root_relative_path

    resolved = _resolve_root_relative_path(raw, root_dir)
    path, error = _expanded_path(resolved, label)
    if error:
        return [error], []
    if path is None or not path.exists() or not path.is_file():
        return [f"Station fulllist does not exist: {path or resolved}"], []
    if not os.access(path, os.R_OK):
        return [f"Station fulllist is not readable: {path}"], []
    if mode:
        from openbench.config.runtime_info import GeneralInfoReader
        from openbench.data.processing import StationDatasetProcessing
        from openbench.util.station_ids import read_station_csv

        try:
            stations = StationDatasetProcessing._normalize_station_fulllist(read_station_csv(path), side)
        except (OSError, ValueError) as exc:
            return [f"Cannot read {label} {path}: {exc}"], []
        column = f"{side}_dir"
        if column in stations:
            if mode == "quick" and len(stations) > 256:
                stations = stations.iloc[[i * (len(stations) - 1) // 255 for i in range(256)]].copy()
            GeneralInfoReader._resolve_relative_paths(stations, column, str(path), str(directory or root_dir or ""))
            return _station_file_findings(stations[column].dropna(), label, mode)
    return [], []


def _simulation_list_findings(label, var_name, layout, checked, *, mode=None):
    """Validate each effective station CSV once per simulation case."""
    path = layout["fulllist"]
    if not path or path in checked:
        return [], []
    checked.add(path)
    key = f"simulation.{label}"
    if "fulllist" in layout["inline_vars"]:
        key += f".variables.{var_name}"
    return _fulllist_path_findings(path, f"{key}.fulllist", mode=mode, directory=layout.get("dir"))


def _station_selection_findings(ref_ds, var_map, root, directory, *, mode=None):
    from openbench.data.custom import has_variable_filter
    from openbench.data.file_lookup import single_file_paths

    if getattr(ref_ds, "data_type", None) != "stn":
        return [], []
    fulllist = getattr(var_map, "fulllist", None) or getattr(ref_ds, "fulllist", None)
    if fulllist:
        return _fulllist_path_findings(
            str(fulllist), f"reference.{ref_ds.name}.fulllist", root, mode=mode, directory=directory, side="ref"
        )
    if getattr(ref_ds, "station_matching", None) or station_product_files(ref_ds, var_map, root, directory):
        return [], []
    source = getattr(ref_ds, "_corrected_wse_from", None) or ref_ds.name
    if has_variable_filter(source):
        return [], []
    message = f"Station reference '{ref_ds.name}' has no fulllist"
    if (
        str(getattr(ref_ds, "data_groupby", "")).lower() == "single"
        and directory
        and single_file_paths(
            str(directory), getattr(var_map, "prefix", "") or "", getattr(var_map, "suffix", "") or ""
        )
    ):
        return [
            f"{message} or station filter. Supply a station CSV with fulllist or run "
            "`openbench ref scan DIR --rescan` using the standard station layout."
        ], []
    return [], [f"{message}; runtime will rely on station matching or custom filters"]


def _reference_metadata_findings(
    cfg,
    resolved_ref,
    target_tim_res: str | None,
    *,
    file_checks: bool = True,
    mode=None,
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if resolved_ref.status != "ok" or resolved_ref.ref_ds is None:
        return errors, warnings

    from openbench.data.path_guidance import station_product_notice

    ref_ds, _var_map, _root, _directory = _effective_reference(cfg, resolved_ref)
    if notice := station_product_notice(ref_ds, _var_map):
        warnings.append(notice)
    ref_name = resolved_ref.resolved_name
    ref_tim_res = getattr(ref_ds, "tim_res", None)
    if ref_tim_res and target_tim_res:
        ref_rank = _tim_res_rank(ref_tim_res)
        target_rank = _tim_res_rank(target_tim_res)
        if ref_rank < 0:
            warnings.append(f"Reference '{ref_name}' time resolution '{ref_tim_res}' is not recognized")
        elif target_rank >= 0 and ref_rank < target_rank:
            errors.append(
                f"Reference '{ref_name}' time resolution {ref_tim_res} is coarser than target {target_tim_res}"
            )

    err = _data_groupby_error(getattr(ref_ds, "data_groupby", None), f"reference.{ref_name}")
    if err:
        errors.append(err)

    tz_errors, tz_warnings = _timezone_findings(getattr(ref_ds, "timezone", None), f"reference.{ref_name}")
    errors.extend(tz_errors)
    warnings.extend(tz_warnings)

    year_errors, year_warnings = _years_findings(
        ref_name, reference_years(ref_ds, _var_map), evaluation_years(cfg.project)
    )
    errors.extend(year_errors)
    warnings.extend(year_warnings)

    if file_checks:
        list_errors, list_warnings = _station_selection_findings(ref_ds, _var_map, _root, _directory, mode=mode)
        errors.extend(list_errors)
        warnings.extend(list_warnings)

    return errors, warnings


def _effective_sim_values(
    entry,
    model_profile,
    var_name: str,
    *,
    native_years=(),
    native_project=None,
    native_station=False,
    deep=False,
    allocation=False,
    allow_partial=False,
) -> dict[str, Any]:
    from openbench.config.adapter import simulation_file_layout

    layout = simulation_file_layout(
        entry,
        model_profile,
        var_name,
        native_years=native_years,
        native_project=native_project,
        native_station=native_station,
        deep=deep,
        allocation=allocation,
        allow_partial=allow_partial,
    )
    return {
        **layout,
        "item": var_name,
        "inline": layout["inline_vars"],
        "candidate_varnames": tuple(_simulation_candidate_names(layout)),
    }


def _simulation_data_years(entry, values: dict[str, Any], *, mode: str | None = None) -> list[int] | None:
    """Use the same interval-aware probe for check and run --dry-run."""
    from openbench.cli._check_time import simulation_years

    if str(values["data_type"]).lower() == "stn":
        return None
    root, error = _expanded_path(str(values["dir"]), "Simulation root")
    if error or root is None:
        return None
    return simulation_years(
        root, _file_inventory(str(root)), {**values, "model": getattr(entry, "model", None)}, mode=mode or "quick"
    )


def _append_simulation_model_findings(
    findings: dict[str, dict[str, list[str]]], cfg, registry, *, output_only: bool = False
) -> None:
    for label, entry in cfg.simulation.items():
        can_validate_model = hasattr(registry, "get_model")
        model_profile = registry.get_model(entry.model) if can_validate_model else None
        if needs_preparation(entry):
            continue
        if can_validate_model and model_profile is None:
            inline_variables = entry.variables or {}
            missing_inline = []
            for var_name in cfg.evaluation.variables:
                inline_key = get_mapping_key_case_insensitive(inline_variables, var_name)
                inline = inline_variables.get(inline_key, {}) if inline_key is not None else {}
                if not inline.get("varname"):
                    missing_inline.append(var_name)
            if missing_inline:
                findings[label]["errors"].append(
                    f"Model '{entry.model}' is not registered and lacks inline varname for: {', '.join(missing_inline)}"
                )
            else:
                findings[label]["info"].append(
                    f"Model '{entry.model}' has no registry profile; using inline variable mappings"
                )
        elif model_profile is not None:
            profile_name = getattr(model_profile, "name", entry.model)
            if str(profile_name).lower() != str(entry.model).lower():
                findings[label]["info"].append(f"model alias '{entry.model}' resolved to '{profile_name}'")

        if output_only:
            continue
        for var_name in cfg.evaluation.variables:
            inline_variables = entry.variables or {}
            inline_key = get_mapping_key_case_insensitive(inline_variables, var_name)
            inline = inline_variables.get(inline_key, {}) if inline_key is not None else {}
            profile_variables = getattr(model_profile, "variables", {}) if model_profile is not None else {}
            profile_key = (
                get_mapping_key_case_insensitive(profile_variables, var_name) if model_profile is not None else None
            )
            profile_var = profile_variables.get(profile_key) if profile_key is not None else None
            has_inline_mapping = bool(inline.get("varname") or inline.get("fallbacks") or inline.get("compute"))
            if profile_key is None:
                if model_profile is not None and not inline:
                    findings[label]["errors"].append(
                        f"Variable '{var_name}' is not defined in model profile "
                        f"'{getattr(model_profile, 'name', entry.model)}'"
                    )
            else:
                has_profile_mapping = profile_var is not None and bool(
                    getattr(profile_var, "varname", None)
                    or getattr(profile_var, "fallbacks", None)
                    or getattr(profile_var, "compute", None)
                )
                if model_profile is not None and not has_profile_mapping and not has_inline_mapping:
                    findings[label]["errors"].append(
                        f"Variable '{var_name}' is not defined in model profile "
                        f"'{getattr(model_profile, 'name', entry.model)}'"
                    )


def _simulation_model_error_messages(cfg, registry, *, output_only: bool = False) -> list[str]:
    findings: dict[str, dict[str, list[str]]] = {
        label: {"errors": [], "warnings": [], "info": []} for label in cfg.simulation
    }
    _append_simulation_model_findings(findings, cfg, registry, output_only=output_only)
    return [message for label in cfg.simulation for message in findings[label]["errors"]]


def _simulation_findings(
    cfg,
    registry,
    *,
    comparison_only: bool,
    only_drawing: bool = False,
    resolved_refs=None,
    mode=None,
    planned_downloads=(),
) -> dict[str, dict[str, list[str]]]:
    findings: dict[str, dict[str, list[str]]] = {
        label: {"errors": [], "warnings": [], "info": []} for label in cfg.simulation
    }

    output_only = comparison_only or only_drawing
    root_errors = set()
    if not output_only:
        for label, message in simulation_root_errors(cfg):
            root_errors.add(label)
            findings[label]["errors"].append(message)

    _append_simulation_model_findings(findings, cfg, registry, output_only=output_only)

    if output_only:
        return findings

    from openbench.cli._check_headers import declared_units
    from openbench.config.adapter import simulation_mesh_file
    from openbench.config.resolver import resolve_all_references

    if resolved_refs is None:
        resolved_refs = (
            resolve_all_references(cfg, registry, strict=False) if hasattr(registry, "get_reference") else []
        )

    targets = reference_targets(cfg, resolved_refs)
    allocation_vars = targets.allocations
    plans = native_input_plans(cfg, targets=targets)
    probe_years = {
        var_name: tuple(_simulation_probe_years(cfg, var_name, resolved_refs)) for var_name in cfg.evaluation.variables
    }
    year_cache: dict[tuple, list[int] | None] = {}
    file_cache: dict[tuple, tuple[list[str], list[str]]] = {}
    inventory_cache: dict[str, list[str]] = {}
    for label, entry in cfg.simulation.items():
        can_validate_model = hasattr(registry, "get_model")
        model_profile = registry.get_model(entry.model) if can_validate_model else None
        if label in plans:
            try:
                plans[label](mode="deep" if mode == "deep" else "quick", warnings=findings[label]["warnings"])
                kind = "Rolling forecast" if getattr(entry, "forecast", None) else "Native"
                suffix_label = "lead slice" if getattr(entry, "forecast", None) else "streams"
                findings[label]["info"].append(f"{kind} {entry.model} {suffix_label}, target {cfg.project.tim_res}")
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                findings[label]["errors"].append(str(exc))
            continue
        checked_lists: set[str] = set()
        for var_name in cfg.evaluation.variables:
            values = _effective_sim_values(
                entry,
                model_profile,
                var_name,
                native_years=probe_years[var_name],
                native_project=cfg.project,
                native_station=targets.stations.get(var_name) == "native",
                deep=mode == "deep",
                allocation=var_name in allocation_vars,
                allow_partial=bool(getattr(cfg.project, "date_range", None)),
            )
            values["required_years"] = tuple(simulation_file_years(cfg.project, probe_years[var_name], values))
            if values["routing_error"]:
                findings[label]["errors"].append(f"{var_name}: {values['routing_error']}")
                continue
            allocation_res = values["grid_res"] if var_name in allocation_vars else None
            if values["inline"].get("station_mapping"):
                from openbench.config.adapter import station_mapping_for_references

                try:
                    mapping = station_mapping_for_references(
                        cfg,
                        resolved_refs,
                        var_name,
                        values,
                        info=findings[label]["info"],
                        planned_downloads=planned_downloads,
                    )
                except ValueError as exc:
                    findings[label]["errors"].append(f"{var_name}: {exc}")
                    continue
                if mapping:
                    ids = {target for pairs in mapping["by_reference"].values() for target in pairs.values()}
                    allocation_res = (mapping["id_var"], tuple(sorted(ids)))
                    if var_name == "Dam_Inflow" and str(values["inline"].get("varname")).casefold() == "qresv_in":
                        from openbench.data.routing import COLM_INFLOW_NOTE

                        findings[label]["warnings"].append(f"{var_name}: {COLM_INFLOW_NOTE}")
            if fmt := values["inline"].get("cama_format"):
                findings[label]["info"].append(
                    f"{var_name}: native CaMa-Flood {fmt}, {values['tim_res']}, {values['grid_res']}°"
                )
                continue
            cache_key = (
                str(entry.root_dir),
                str(values["sub_dir"] or ""),
                values.get("stream"),
                str(values["prefix"] or ""),
                str(values["suffix"] or ""),
                str(values["data_groupby"] or ""),
                str(values["prefix_fallback"] or ""),
                (str(values["compute"]), values["candidate_varnames"], values["required_years"])
                if values["compute"] or str(values["data_groupby"]).lower() == "single"
                else None,
                values["data_type"],
                values["time_position"],
                values["tim_res"],
                entry.model,
                var_name
                if values["time_position"] == "auto" and (mode == "deep" or getattr(model_profile, "time_offset", None))
                else None,
            )
            if cache_key not in year_cache:
                try:
                    year_cache[cache_key] = _simulation_data_years(entry, values, mode=mode)
                except (ValueError, OverflowError) as exc:
                    findings[label]["errors"].append(f"{var_name}: {exc}")
                    continue
            data_years = year_cache[cache_key]
            if data_years:
                year_errors, year_warnings = _years_findings(
                    label,
                    data_years,
                    evaluation_years(cfg.project),
                    kind="Simulation",
                    qualifier="data",
                )
                for message in year_errors:
                    if message not in findings[label]["errors"]:
                        findings[label]["errors"].append(message)
                for message in year_warnings:
                    if message not in findings[label]["warnings"]:
                        findings[label]["warnings"].append(message)
            layout = values
            if label not in root_errors and str(layout["data_type"]).lower() != "stn":
                mesh_file = (
                    simulation_mesh_file(entry)
                    if targets.stations.get(var_name) != "native"
                    and getattr(cfg.project, "regrid_backend", "openbench_conservative") == "openbench_conservative"
                    else None
                )
                date_range = getattr(cfg.project, "date_range", None)
                source_months = _source_month_window(
                    cfg.project,
                    probe_years[var_name],
                    layout["data_groupby"],
                    values["tim_res"],
                    values["time_position"],
                    values["inline_vars"].get("timezone"),
                )
                file_key = (
                    source_months,
                    mesh_file,
                    allocation_res,
                    str(layout["dir"]),
                    layout.get("stream"),
                    str(layout["prefix"] or ""),
                    str(layout["suffix"] or ""),
                    str(layout["data_groupby"] or ""),
                    (layout["prefix_fallback"],)
                    if isinstance(layout["prefix_fallback"], str)
                    else tuple(layout["prefix_fallback"] or ()),
                    var_name,
                    str(layout["compute"] or ""),
                    values["candidate_varnames"],
                    tuple(declared_units(layout["profile_var"], layout["inline_vars"]).items()) if mode else (),
                    values["time_position"],
                    values["tim_res"],
                    entry.model,
                    tuple(date_range) if date_range else None,
                    values["required_years"],
                )
                if file_key not in file_cache:
                    file_cache[file_key] = _simulation_file_findings(
                        layout,
                        values["required_years"],
                        mesh_file=mesh_file,
                        allocation_res=allocation_res,
                        inventory_cache=inventory_cache,
                        standard_varname=var_name,
                        mode=mode,
                        tim_res=values["tim_res"],
                        model=entry.model,
                        strict=getattr(cfg.project, "time_alignment", None) == "strict",
                        date_range=date_range,
                        source_months=source_months,
                    )
                file_errors, file_warnings = file_cache[file_key]
                for message in file_errors:
                    message = f"{var_name}: {message}"
                    if message not in findings[label]["errors"]:
                        findings[label]["errors"].append(message)
                for message in file_warnings:
                    message = f"{var_name}: {message}"
                    if message not in findings[label]["warnings"]:
                        findings[label]["warnings"].append(message)
            if str(values["data_type"]).lower() == "stn":
                if layout["fulllist"]:
                    list_errors, list_warnings = _simulation_list_findings(
                        label, var_name, layout, checked_lists, mode=mode
                    )
                    findings[label]["errors"].extend(list_errors)
                    findings[label]["warnings"].extend(list_warnings)
                else:
                    directory = str(layout["dir"])
                    if mode and directory not in checked_lists and os.path.isdir(directory):
                        checked_lists.add(directory)
                        errors, warnings = _station_file_findings(_file_inventory(directory), label, mode)
                        findings[label]["errors"].extend(errors)
                        findings[label]["warnings"].extend(warnings)
                    findings[label]["warnings"].append(
                        f"Station simulation '{label}' variable '{var_name}' has no fulllist; "
                        "runtime will rely on station auto-scan or custom filters"
                    )

    return findings


def _simulation_candidate_names(layout) -> list[str]:
    profile_var = layout.get("profile_var")
    inline = layout.get("inline_vars", {})
    if inline.get("station_mapping"):
        return _file_candidate_names(inline.get("varname"))
    return [
        *_file_candidate_names(getattr(profile_var, "varname", None), getattr(profile_var, "fallbacks", None)),
        *_file_candidate_names(inline.get("varname"), inline.get("fallbacks")),
    ]


def _simulation_file_findings(
    layout: dict[str, Any],
    years: tuple[int, ...],
    *,
    inventory_cache: dict[str, list[str]] | None = None,
    standard_varname: str = "",
    mode=None,
    tim_res=None,
    model=None,
    strict=False,
    allocation_res=None,
    mesh_file=None,
    date_range=None,
    source_months=None,
) -> tuple[list[str], list[str]]:
    """Check the simulation files preprocessing will read for one variable layout."""
    if layout.get("routing_error"):
        return [layout["routing_error"]], []
    path, error = _expanded_path(str(layout["dir"]), "Simulation data directory")
    if error or path is None:
        return [error] if error else [], []
    if not path.is_dir():
        return [f"Simulation data directory does not exist: {path}"], []
    if inventory_cache is None:
        inventory_cache = {}
    if str(path) not in inventory_cache:
        inventory_cache[str(path)] = _file_inventory(str(path))
    inventory = inventory_cache[str(path)]
    if not inventory:
        return [f"Simulation data directory has no NetCDF files: {path}"], []
    from openbench.cli._check_headers import declared_units

    return data_file_findings(
        "Simulation",
        str(path),
        prefix=layout["prefix"],
        suffix=layout["suffix"],
        data_groupby=layout["data_groupby"],
        years=list(years),
        mesh_file=mesh_file,
        allocation_res=allocation_res,
        strict=strict,
        time_position=layout.get("time_position", "auto"),
        tim_res=tim_res,
        model=model,
        prefix_fallback=layout["prefix_fallback"],
        compute=layout["compute"],
        stream=layout.get("stream"),
        candidate_varnames=_simulation_candidate_names(layout),
        standard_varname=standard_varname,
        fallback_varnames=_file_candidate_names(
            layout.get("inline_vars", {}).get("varname", getattr(layout.get("profile_var"), "varname", None))
        )[:1]
        + _file_candidate_names([], layout.get("inline_vars", {}).get("fallbacks"))
        + _file_candidate_names([], getattr(layout.get("profile_var"), "fallbacks", None)),
        inventory=inventory,
        mode=mode,
        units=declared_units(layout.get("profile_var"), layout.get("inline_vars")) if mode else None,
        date_range=date_range,
        source_months=source_months,
    )


@_with_reference_resolution_cache
def data_file_errors(cfg, resolved, registry, *, reference_info: list[str] | None = None) -> list[str]:
    """Raw-data errors ``openbench check`` reports, for ``openbench run --dry-run``.

    The reference and simulation lookups are the ones check and preprocessing
    use, so a dry run no longer accepts a configuration whose files are missing.
    """
    errors: list[str] = []
    downloads: dict[Path, ZenodoFile] = {}
    for r in resolved or []:
        if getattr(r, "status", "ok") != "ok":
            continue  # the resolver preflight already reports it
        ref_errors, _warnings, info = _reference_input_findings(cfg, r, registry, downloads)
        list_errors, _ = _station_selection_findings(*_effective_reference(cfg, r))
        ref_errors.extend(list_errors)
        errors.extend(f"{r.var_name} → {r.source_name}: {message}" for message in ref_errors)
        if reference_info is not None:
            reference_info.extend(info)
    if downloads and reference_info is not None:
        reference_info.append(_download_summary(downloads))
    findings = _simulation_findings(
        cfg, registry, comparison_only=False, resolved_refs=resolved, planned_downloads=downloads
    )
    for label, label_findings in findings.items():
        errors.extend(f"{label}: {message}" for message in label_findings["errors"])
    return errors


def _download_summary(downloads):
    from openbench.cli.cache import _format_bytes

    size = sum(source.size for source in downloads.values())
    unit = "file" if len(downloads) == 1 else "files"
    return f"Zenodo download: {len(downloads)} {unit}, {_format_bytes(size)}"


def _reference_input_findings(cfg, resolved_ref, registry, downloads, *, mode=None):
    from openbench.config.zenodo import (
        configured_zenodo_files,
        reference_download_plan,
        register_download,
        zenodo_version,
    )
    from openbench.util.exceptions import DataProcessingError

    manifest = configured_zenodo_files(cfg, resolved_ref)
    version = zenodo_version(cfg, resolved_ref.resolved_name, resolved_ref.var_name)
    info = [f"Zenodo version {doi}" for doi in version.dois] if version is not None else []
    if manifest is not None:
        layout = _effective_reference(cfg, resolved_ref)
        annual = isinstance(manifest, dict)
        try:
            targets, errors = reference_download_plan(
                cfg,
                resolved_ref,
                layout,
                registry,
                inventory=_file_inventory(layout[3]) if annual else None,
                verify_existing=mode == "deep",
            )
        except DataProcessingError as exc:
            return [str(exc)], [], info
        for source, path in targets:
            try:
                if register_download(downloads, source, path):
                    info.append(f"Zenodo record {source.record_id} will supply {path} ({source.size} bytes)")
            except DataProcessingError as exc:
                errors.append(str(exc))
        if errors:
            return errors, [], info
        if targets:
            if not annual:
                return [], [], info
            planned_files = tuple(str(path) for _, path in targets)
            errors, warnings = _reference_file_findings(
                cfg, resolved_ref, registry, planned_files=planned_files, mode=mode
            )
            return errors, warnings, info
    errors, warnings, local_info = _reference_data_findings(cfg, resolved_ref, mode=mode)
    if not errors:
        file_errors, file_warnings = _reference_file_findings(cfg, resolved_ref, registry, mode=mode)
        errors.extend(file_errors)
        warnings.extend(file_warnings)
    return errors, warnings, info + local_info


def _zenodo_update_message(check):
    if isinstance(check, str):
        return check
    selected, latest, years = check
    label = f"Download receipts {', '.join(selected.dois)}. Latest Zenodo publication {', '.join(latest.dois)}"
    if (selected.file is None) != (latest.file is None):
        return f"{label}. File layout changed. Compare the records before switching."
    if selected.file is not None:
        if selected.file.sha256 == latest.file.sha256 and selected.coverage == latest.coverage:
            return f"{label}. Download receipt matches the published file."
        change = f"Updated file or coverage: {latest.file.filename}."
    else:
        if not years <= selected.years.keys():
            return "Zenodo update check unavailable: incomplete download receipt."
        missing = years - latest.years.keys()
        changed = {y for y in years - missing if selected.years[y].sha256 != latest.years[y].sha256}
        if not changed and not missing:
            return f"{label}. Download receipts match the selected years."
        change = f"Changed years: {_year_ranges(changed)}." if changed else ""
        if missing:
            prefix = f"{label}. {change}".rstrip()
            return f"{prefix} Years absent from latest: {_year_ranges(missing)}. Keep the local files."
    return f"{label}. {change} Use a separate reference directory to download the new version."


def _format_optional_list(value: Any) -> str:
    if value is None:
        return "all"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    return str(value)


@click.command()
@click.option(
    "--zenodo-updates",
    is_flag=True,
    help="Compare selected automatic download receipts with current Zenodo manifests. No data files are downloaded.",
)
@click.option(
    "--deep",
    is_flag=True,
    help="Inspect selected grid and station headers, compute inputs and simulation time axes. "
    "Verify existing Zenodo files against their declared checksums.",
)
@click.option(
    "--comparison-only",
    is_flag=True,
    help="Validate for comparison-only runs and skip local simulation root checks.",
)
@click.option(
    "--strict-reference",
    "--strict",
    is_flag=True,
    help="Treat low-confidence reference metadata as errors without editing the YAML.",
)
@click.option(
    "--variable",
    "--variables",
    "variables",
    multiple=True,
    help="Validate only specified evaluation variable (repeatable). --variables retained as alias.",
)
@click.argument("config", required=False, type=click.Path(exists=True, file_okay=True, dir_okay=False))
@_with_reference_resolution_cache
def check(config, comparison_only=False, strict_reference=False, variables=(), deep=False, zenodo_updates=False):
    """Validate config and check data files for every required evaluation year.

    Omit CONFIG for guided project, variable and check mode selection.
    """
    from openbench.cli.run import _expand_config_paths
    from openbench.config import ConfigError, load_config

    if config is None:
        from openbench.cli._project_wizard import choose_project

        choice = choose_project(run=False)
        if choice is None:
            return
        cfg, selected_mode = choice
        comparison_only = selected_mode == "comparison"
        deep = selected_mode == "deep"
    else:
        try:
            cfg = load_config(config)
        except ConfigError as e:
            click.secho(f"✗ Config error: {e}", fg="red", bold=True)
            raise SystemExit(1) from e
    _expand_config_paths(cfg)
    mode = "deep" if deep else "quick"
    if variables:
        cfg.evaluation.variables = resolve_variable_filters(variables, cfg.evaluation.variables)

    click.secho("Config validation:", bold=True)
    if not (comparison_only or cfg.project.only_drawing):
        if deep:
            click.echo("  Deep check · selected grid and station headers, simulation time axes and Zenodo checksums")
        else:
            click.echo("  Quick check · all required years by filename, sampled headers. Use --deep for full checks.")
    click.secho("  ✓ YAML syntax valid", fg="green")
    click.secho("  ✓ Schema validation passed", fg="green")
    click.secho(
        f"  ✓ Year range [{cfg.project.years[0]}, {cfg.project.years[1]}] valid",
        fg="green",
    )

    has_errors = False
    config_errors, config_warnings = _config_findings(cfg)
    for message in config_errors:
        click.secho(f"  ✗ {message}", fg="red")
        has_errors = True
    for message in config_warnings:
        click.secho(f"  ⚠ {message}", fg="yellow")

    _n_ref_total = sum(1 if isinstance(v, str) else len(v) for v in cfg.reference.sources.values())
    _n_ref_vars = len(cfg.reference.sources)
    _ref_summary = (
        f"{_n_ref_total} sources for {_n_ref_vars} variables"
        if _n_ref_total != _n_ref_vars
        else f"{_n_ref_vars} sources"
    )
    click.secho(f"\nReference data ({_ref_summary}):", bold=True)
    from openbench.config.resolver import (
        PROVENANCE_LOW,
        PROVENANCE_MEDIUM,
        derive_target_resolution_context,
        resolve_all_references,
    )
    from openbench.config.zenodo import prepare_zenodo
    from openbench.data.registry.manager import get_registry

    mgr = get_registry()
    strict = cfg.project.strict_reference or strict_reference
    updates: dict[tuple[str, str], str | tuple] | None = (
        {} if zenodo_updates and not (comparison_only or cfg.project.only_drawing) else None
    )

    try:
        resolved = resolve_all_references(cfg, mgr, strict=strict)
        cfg = prepare_zenodo(
            cfg, resolved=resolved, output_only=comparison_only or cfg.project.only_drawing, update_checks=updates
        )
    except Exception as e:
        # Report resolver guidance without Click adding a second error message.
        emit_reference_resolution_error(str(e), prefix="  ✗ ")
        raise SystemExit(1) from e

    if updates == {}:
        click.echo("  No automatic Zenodo download receipts to compare for this selection.")
    downloads: dict[Path, ZenodoFile] = {}
    for r in resolved:
        if r.status == "ok" and r.ref_ds is not None:
            if r.resolved_name != r.source_name:
                click.secho(
                    f"  • {r.var_name} → {r.source_name} → {r.resolved_name} "
                    f"({r.ref_ds.data_type}, {r.ref_ds.tim_res}, "
                    f"{f'{r.ref_ds.grid_res}°' if r.ref_ds.grid_res is not None else 'N/A'})",
                    fg="cyan",
                )
            else:
                click.secho(
                    f"  • {r.var_name} → {r.source_name} ({r.ref_ds.data_type}, {r.ref_ds.tim_res})",
                    fg="cyan",
                )
            ds_prov = getattr(r.ref_ds, "_provenance", None) or {}
            for fld in PROVENANCE_FIELDS:
                source = ds_prov.get(fld)
                if not source:
                    continue
                value = getattr(r.ref_ds, fld, "?")
                if source in PROVENANCE_LOW:
                    if strict:
                        click.secho(
                            f"    ✗ {fld}: {value} (unconfirmed default)",
                            fg="red",
                        )
                        has_errors = True
                    else:
                        click.secho(
                            f"    ⚠ {fld}: {value} (default - not confirmed from NC or profile)",
                            fg="yellow",
                        )
                elif source in PROVENANCE_MEDIUM:
                    click.secho(
                        f"    ~ {fld}: {value} (inferred from directory structure)",
                        fg="cyan",
                    )

            try:
                target_ctx = derive_target_resolution_context(cfg, mgr, var_name=r.var_name)
            except ConfigError:
                target_ctx = None
            target_tim_res = target_ctx.tim_res if target_ctx is not None else None
            ref_meta_errors, ref_meta_warnings = _reference_metadata_findings(
                cfg,
                r,
                target_tim_res,
                file_checks=not (comparison_only or cfg.project.only_drawing),
                mode=mode,
            )
            if comparison_only or cfg.project.only_drawing:
                # Output-only modes read existing results, not the raw reference files.
                ref_errors, ref_warnings, ref_info = [], [], []
            else:
                ref_errors, ref_warnings, ref_info = _reference_input_findings(cfg, r, mgr, downloads, mode=mode)
            for message in ref_info:
                click.echo(f"    {message}")
            if updates and (r.resolved_name, r.var_name) in updates:
                click.echo("    " + _zenodo_update_message(updates[r.resolved_name, r.var_name]))
            for message in [*ref_meta_errors, *ref_errors]:
                click.secho(f"    ✗ {message}", fg="red")
                has_errors = True
            for message in [*ref_meta_warnings, *ref_warnings]:
                click.secho(f"    ⚠ {message}", fg="yellow")
        elif r.status == "no_variable":
            click.secho(f"  ✗ {r.var_name} → {r.resolved_name}: {r.message}", fg="red")
            has_errors = True
        elif r.status == "ambiguous":
            click.secho(f"  ✗ {r.var_name} → {r.source_name}", fg="red")
            click.echo(f"    {r.message}")
            has_errors = True
        elif r.status == "not_found":
            if r.source_name:
                click.secho(
                    f"  ✗ {r.var_name} → {r.source_name} "
                    "(not in registry; runtime fallback would use minimal defaults)",
                    fg="red",
                )
                has_errors = True
            else:
                click.secho(f"  ✗ {r.var_name}: no reference configured", fg="red")
                has_errors = True

    if downloads and not has_errors:
        click.echo(f"  {_download_summary(downloads)}")
    n_tasks = len(resolved) * len(cfg.simulation)
    if n_tasks:
        click.echo(f"  Evaluation tasks: {n_tasks} ({len(resolved)} references × {len(cfg.simulation)} simulations)")

    click.secho(f"\nSimulation data ({len(cfg.simulation)} models):", bold=True)
    sim_findings = _simulation_findings(
        cfg,
        mgr,
        comparison_only=comparison_only,
        only_drawing=cfg.project.only_drawing,
        resolved_refs=resolved,
        mode=mode,
        planned_downloads=downloads,
    )
    for label, entry in cfg.simulation.items():
        label_findings = sim_findings[label]
        if label_findings["errors"]:
            click.secho(
                f"  ✗ {label} (model: {entry.model}, root: {entry.root_dir})",
                fg="red",
            )
            has_errors = True
        else:
            click.secho(f"  ✓ {label} (model: {entry.model}, root: {entry.root_dir})", fg="green")
        for message in label_findings["info"]:
            click.secho(f"    ~ {message}", fg="cyan")
        for message in label_findings["errors"]:
            click.echo(f"    {message}")
        for message in label_findings["warnings"]:
            click.secho(f"    ⚠ {message}", fg="yellow")

    if cfg.metrics is not None:
        click.secho(f"\nMetrics: {_format_optional_list(cfg.metrics)}", bold=True)
    if cfg.scores is not None:
        click.secho(f"Scores: {_format_optional_list(cfg.scores)}", bold=True)

    # Fail before evaluation when the configuration alone proves that a
    # requested metric or score cannot be calculated. Data-dependent
    # requirements remain runtime checks.
    if not (comparison_only or cfg.project.only_drawing):
        from openbench.cli._metric_guidance import effective_metric_tim_res, metric_score_errors

        applicability_errors = metric_score_errors(cfg, effective_metric_tim_res(cfg, mgr))
        if applicability_errors:
            click.secho("\nMetric/score applicability errors:", bold=True)
            for message in applicability_errors:
                click.secho(f"  ✗ {message}", fg="red")
            has_errors = True

    click.secho("\nOptions:", bold=True)
    click.secho(f"  Time alignment: {cfg.project.time_alignment}")
    click.secho(f"  Unified mask: {cfg.project.unified_mask}")
    click.secho(f"  Comparison: {cfg.comparison.enabled}")
    click.secho(f"  Statistics: {cfg.statistics.enabled}")
    if comparison_only and cfg.project.only_drawing:
        click.secho(
            "  ✗ --comparison-only conflicts with project.only_drawing=true; choose one mode",
            fg="red",
        )
        has_errors = True
    if comparison_only:
        click.secho("  Check mode: comparison-only")
        if not cfg.comparison.enabled:
            click.secho("  ✗ comparison-only mode requires comparison.enabled: true", fg="red")
            has_errors = True
        else:
            from openbench.runner.local import comparison_only_preflight_errors

            for error in comparison_only_preflight_errors(cfg):
                click.secho(f"  ✗ {error.get('message', 'comparison-only preflight failed')}", fg="red")
                has_errors = True
    elif cfg.project.only_drawing:
        click.secho("  Check mode: only-drawing")
        from openbench.runner.local import existing_output_preflight_errors

        for error in existing_output_preflight_errors(cfg):
            click.secho(f"  ✗ {error.get('message', 'only-drawing preflight failed')}", fg="red")
            has_errors = True

    for message in _groupby_static_dataset_findings(cfg):
        click.secho(f"  ✗ {message}", fg="red")
        has_errors = True

    if has_errors:
        click.secho("\n✗ Config has errors. Please fix and re-check.", fg="red", bold=True)
        raise SystemExit(1)

    n_refs = len(resolved) if resolved else 0
    n_sims = len(cfg.simulation) if cfg.simulation else 0
    n_vars = len(cfg.evaluation.variables) if cfg.evaluation.variables else 0
    summary = "Ready to run." if deep or comparison_only or cfg.project.only_drawing else ""
    click.secho(
        f"\n✓ Config valid ({n_vars} variables, {n_refs} references, {n_sims} simulations). {summary}".rstrip(),
        fg="green",
        bold=True,
    )
