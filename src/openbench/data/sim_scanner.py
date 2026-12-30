"""Simulation output scanner for generating OpenBench config fragments."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime
from fnmatch import fnmatch
from functools import lru_cache
from hashlib import blake2s
from multiprocessing import get_context
import logging
import os
from pathlib import Path
import re
import unicodedata
from typing import TYPE_CHECKING, Any

from openbench.data._nc_integrity import file_problems
from openbench.util.names import TODAYS_EARTH, TODAYS_EARTH_TITLE
from openbench.data.routing import (
    CAMA_MODELS,
    allocation_label,
    ROUTING_MODELS,
    is_colm_history,
    is_routing_prefix,
    routing_variable,
    simulation_model_name,
)
from openbench.data.compute import compute_dependency_names
from openbench.data.mpas_discovery import has_native_snapshots, is_native_filename
from openbench.data.coordinates import (
    LAT_NAMES,
    LON_NAMES,
    glob_nc,
    mesh_location,
    is_metadata_name,
    nc_stem,
    native_field_dims,
    list_nc_directory,
    sample_grid_spacing,
)
from openbench.data.registry.scanner import (
    _inspect_sample_coordinates,
    detect_open_data_type,
    is_native_identifier,
    native_id_fields,
    scan_geometry,
    filename_split_match,
    inspect_nc_file,
    is_year_range_endpoint,
    most_specific_date_matches,
)

from openbench.util._nc_paths import open_nc_dataset, open_nc_header

if TYPE_CHECKING:
    from openbench.data._station_header import StationIndex, StationMetadata

logger = logging.getLogger(__name__)

DEFAULT_CASE_DEPTH = 5
_QUICK_HEADER_LIMIT = 3
_SCAN_CACHE: ContextVar[dict | None] = ContextVar("openbench_sim_scan_cache", default=None)


def _quick_scan() -> bool:
    cache = _SCAN_CACHE.get()
    return bool(cache and cache.get("quick"))


def _child_directories(directory: Path) -> list[Path]:
    cache = _SCAN_CACHE.get()
    if not cache or not (cache.get("quick") or cache.get("sample_files")):
        excluded = (cache or {}).get("exclude", ())
        return sorted(child for child in directory.iterdir() if child.is_dir() and not _is_excluded(child, excluded))
    _glob_nc(directory)
    return cache[("children", directory)]


def _glob_nc(directory: Path) -> list[Path]:
    cache = _SCAN_CACHE.get()
    key = ("glob_nc", Path(directory))
    if cache is not None and key in cache:
        return cache[key]
    if cache and (cache.get("quick") or cache.get("sample_files")):
        children, filenames = list_nc_directory(directory)
        # Apply exclusions before probing children for station layouts.
        excluded = cache.get("exclude", ())
        cache[("children", directory)] = [child for child in children if not _is_excluded(child, excluded)]
        result = [directory / name for name in filenames]
    else:
        result = glob_nc(directory)
    if cache is not None:
        if any(".CHRTOUT_DOMAIN" in p.name for p in result):
            tables = [p for p in result if p.name.casefold().startswith("routelink") and p.suffix.lower() == ".nc"]
            if tables:
                cache[("routelinks", directory)] = tables
                result = [p for p in result if p not in tables]
        cache[key] = result
    return result


def _scan_nc_info(directory: Path, *, probe_limit: int = _QUICK_HEADER_LIMIT, preferred: Sequence[Path] = ()) -> dict:
    cache = _SCAN_CACHE.get()
    pref_key = tuple(preferred)
    key = ("scan_nc_info", Path(directory), pref_key) if pref_key else ("scan_nc_info", Path(directory))
    if cache is not None and key in cache:
        return dict(cache[key])
    if cache and (cache.get("quick") or cache.get("sample_files")):
        result: dict[str, Any] = {}
        candidates = _glob_nc(directory)
        if pref_key:
            candidate_set = set(candidates)
            ordered_pref = [p for p in pref_key if p in candidate_set]
            seen_pref = set(ordered_pref)
            candidates = [*ordered_pref, *(p for p in candidates if p not in seen_pref)]
        for attempt, path in enumerate(candidates[:probe_limit], 1):
            header = _quick_header(path, sample_spacing=True)
            result["_probes"] = attempt
            if header:
                result.update(header)
                result["_sample"] = path
                result["prefix"], result["suffix"] = _filename_pattern_for_file(path)
                break
        # A nested station probe may have only part of a case's budget left.
        if not result.get("_sample") and probe_limit < _QUICK_HEADER_LIMIT:
            return result
        if cache.get("sample_files"):
            if not result.get("detected_data_type") or not result.get("all_data_vars"):
                result = inspect_nc_file(directory)
            elif result["detected_data_type"] == "grid":
                result["all_data_vars"] = [v for v in result["all_data_vars"] if len(v["dims"]) >= 2]
    elif cache and cache.get(("routelinks", directory)):
        result = inspect_nc_file(directory, file_glob="*.CHRTOUT_DOMAIN*")
    else:
        result = inspect_nc_file(directory)
    if cache is not None:
        cache[key] = dict(result)
    return result


_DEFAULT_EXCLUDES = {
    "__pycache__",
    "backup",
    "cache",
    "debug",
    "derived",
    "figure",
    "figures",
    "log",
    "logs",
    "plot",
    "plots",
    "restart",
    "restarts",
    "rest",
    "tmp",
    "*_derived",
}

_DATA_DIR_HINTS = {
    "data",
    "hist",
    "history",
    "lnd",
    "nc",
    "output",
    "outputs",
}


@dataclass
class SimulationCase:
    """A discovered simulation case."""

    label: str
    root_dir: Path
    model: str
    depth: int
    source_root: Path | None = None
    data_type: str | None = None
    tim_res: str | None = None
    grid_res: float | None = None
    data_groupby: str | None = None
    temporal_kind: str | None = None
    temporal_kind_candidate: str | None = None
    fulllist: Path | None = None
    station_layout: str | None = None
    station_count: int | None = None
    station_dropped_sites: list[str] = field(default_factory=list)
    damaged_files: list[str] = field(default_factory=list)
    merged_dir: Path | None = None
    years: list[int] | None = None
    time_start: str | None = None
    time_end: str | None = None
    time_count: int | None = None
    time_span_days: int | None = None
    prefix: str = ""
    suffix: str = ""
    variables: list[str] = field(default_factory=list)
    variable_metadata: list[dict[str, Any]] = field(default_factory=list)
    variable_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    unresolved: list[str] = field(default_factory=list)
    provenance: dict[str, str] = field(default_factory=dict)
    streams: dict = field(default_factory=dict)
    mpas: dict | None = None
    mesh_file: str | None = None
    routing_choices: dict[str, dict[str, Any]] = field(default_factory=dict)
    time_position: str | None = None
    sampled_timestamp: str | None = None
    coverage_periods: list[str] = field(default_factory=list)
    coverage_gaps: list[str] = field(default_factory=list)
    time_count_kind: str | None = None
    lon_res: float | None = None
    excluded_files: list[str] = field(default_factory=list)
    native_id_fields: dict[str, list[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class _StationFile:
    """Only compact metadata survives the gap between discovery and confirmation."""

    stamp: tuple[int, ...]
    metadata: StationMetadata
    coverage: dict


def _file_stamp(path: Path) -> tuple[int, ...] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@dataclass
class SimulationScanResult:
    """Result of scanning one or more simulation roots."""

    roots: list[Path]
    cases: list[SimulationCase]
    unresolved: list[SimulationCase] = field(default_factory=list)
    _station_files: dict[Path, dict[Path, _StationFile]] = field(default_factory=dict, repr=False, compare=False)
    _station_indexes: dict[Path, StationIndex] = field(default_factory=dict, repr=False, compare=False)
    _exclude: tuple[str, ...] = field(default=(), repr=False, compare=False)


def scan_simulation_roots(
    roots: Sequence[str | Path],
    *,
    model_name: str = "auto",
    case_depth: int = DEFAULT_CASE_DEPTH,
    case_pattern: str | None = None,
    exclude: tuple[str, ...] | list[str] = (),
    climatology: str = "auto",
    quick: bool = False,
    quick_variables: Sequence[str] = (),
    time_position: str | None = None,
    sample_files: bool = False,
    progress: Callable[[str], None] | None = None,
) -> SimulationScanResult:
    """Discover simulation cases below roots.

    A case is a directory containing NetCDF files or native CaMa-Flood output. The traversal is
    bounded by ``case_depth`` from each input root. Directories named like
    ``history`` or ``output`` use their parent directory as the case label.
    Quick mode samples up to three headers per case, up to nine points per spatial axis
    and up to three time coordinates per sampled grid. Prefer streams matching
    quick_variables. Never load model fields.
    For configuration writes, sample_files keeps separate streams and defers
    unsampled single-site metadata to station list generation.
    """
    root_paths = [Path(root).expanduser() for root in roots]
    exclude_patterns = tuple(_DEFAULT_EXCLUDES | {str(item) for item in exclude})
    cases: list[SimulationCase] = []

    station_files: dict[Path, dict[Path, _StationFile]] = {}
    station_indexes: dict[Path, StationIndex] = {}
    token = _SCAN_CACHE.set(
        {
            "quick": quick,
            "time_position": time_position,
            "cama_enabled": model_name.casefold() in {"auto", *CAMA_MODELS},
            "progress": progress,
            "station_files": station_files,
            "station_indexes": station_indexes,
            "sample_files": sample_files,
            "exclude": exclude_patterns,
        }
    )
    try:
        for root in root_paths:
            if progress:
                progress(f"Scanning {root}")
            for case_dir, metadata_dir, depth, station_layout in _iter_case_dirs(root, case_depth):
                label = _derive_case_label(root, case_dir)
                if case_pattern and not fnmatch(label, case_pattern):
                    continue
                if progress:
                    progress(f"Inspecting case {len(cases) + 1}: {label}")
                cases.append(
                    _build_case(
                        root,
                        case_dir,
                        metadata_dir,
                        label,
                        depth,
                        model_name,
                        climatology,
                        station_layout=station_layout,
                        quick_variables=quick_variables if quick else (),
                    )
                )
    finally:
        _SCAN_CACHE.reset(token)

    if time_position:
        for case in cases:
            case.time_position = time_position
    cases.sort(key=lambda case: (case.label, str(case.root_dir)))
    _deduplicate_case_labels(cases)
    unresolved = [case for case in cases if case.unresolved]
    return SimulationScanResult(
        roots=root_paths,
        cases=cases,
        unresolved=unresolved,
        _station_files=station_files,
        _station_indexes=station_indexes,
        _exclude=exclude_patterns,
    )


def _build_case(
    root: Path,
    case_dir: Path,
    metadata_dir: Path,
    label: str,
    depth: int,
    model_name: str,
    climatology: str,
    *,
    station_layout: str | None = None,
    quick_variables: Sequence[str] = (),
) -> SimulationCase:
    if not station_layout and (
        (case_dir / "streams.atmosphere").is_file() or any(is_native_filename(p.name) for p in _glob_nc(metadata_dir))
    ):
        from openbench.data.mpas import scan_native

        try:
            native = scan_native(root, case_dir, label, depth)
        except (ValueError, OSError, RuntimeError) as exc:
            return SimulationCase(
                label=label,
                root_dir=case_dir,
                model="MPAS",
                depth=depth,
                source_root=root,
                unresolved=[str(exc)],
                provenance={"model": "MPAS", "unresolved_detail": str(exc)},
            )
        if native is not None:
            return native
    if not station_layout and case_dir == metadata_dir and model_name.casefold() in {"auto", *ROUTING_MODELS}:
        independent = _has_cama_outputs(case_dir)
        groups = _stream_files(case_dir)
        routes = {prefix: [] for prefix, _ in groups if is_routing_prefix(prefix)}
        if model_name.casefold() in {"colm", "colm2024"} and len(groups) > 1:
            # An explicit CoLM profile disables native discovery. Still isolate its
            # histories from standalone output that shares the same directory.
            from openbench.data.cama import is_cama_filename

            independent = any(is_cama_filename(files[0].name) for files in groups.values())
        if independent or len(routes) > 1:
            from openbench.data.cama import native_case

            land = []
            for (prefix, _), files in groups.items():
                if prefix in routes:
                    routes[prefix].extend(files)
                elif is_colm_history(prefix):
                    land.extend(files)

            def colm_case(files):
                with _routing_view(case_dir, files):
                    return _build_netcdf_case(
                        root,
                        case_dir,
                        case_dir,
                        label,
                        depth,
                        "CoLM" if model_name == "auto" else model_name,
                        climatology,
                        None,
                        quick_variables,
                    )

            selected = {v.casefold() for v in quick_variables}
            if selected and land and model_name.casefold() in {"auto", "colm", "colm2024"}:
                profile = _model_profile("CoLM")
                if profile and selected <= {
                    v.casefold() for v, m in profile.variables.items() if not routing_variable("CoLM", m)
                }:
                    return colm_case(land)
            native = native_case(root, case_dir, label, depth, model_name) if independent else None
            if native and (model_name != "auto" or not (routes or land)):
                return native
            candidates = {}
            for prefix, files in routes.items():
                source = "CoLM-CaMa-Flood" if "hist_cama_" in prefix.lower() else "CoLM River & Lake Routing"
                case = colm_case(land + files)
                case.provenance["routing_prefix"] = prefix
                candidates[f"{source} ({prefix})"] = case
            if not routes and land:
                case = colm_case(land)
                case.provenance["routing_prefix"] = case.prefix
                candidates[f"CoLM land history ({case.prefix})"] = case
            if native and selected <= {name.casefold() for name in native.variable_overrides}:
                native.provenance["routing_prefix"] = native.prefix
                candidates[f"Standalone CaMa-Flood ({native.provenance['cama_format']}, {native.prefix})"] = native
            if candidates:
                return _choice_case(candidates)
    if not station_layout and (archive := _clm_monthly_subset(metadata_dir)):
        with _routing_view(metadata_dir, [p for p in _glob_nc(metadata_dir) if p != archive]):
            case = _build_netcdf_case(
                root, case_dir, metadata_dir, label, depth, model_name, climatology, station_layout, quick_variables
            )
            case.excluded_files = [archive.name]
            return case
    return _build_netcdf_case(
        root, case_dir, metadata_dir, label, depth, model_name, climatology, station_layout, quick_variables
    )


def _clm_inventory(nc, path: Path, header: dict) -> None:
    """Capture comparable CLM grid fields and bounded clock evidence on existing probes."""
    if not (path.stem.lower().startswith("mergetime") or ".clm2.h0." in path.name):
        return
    inventory = (_SCAN_CACHE.get() or {}).get(("glob_nc", path.parent), ())
    if not any(p.name.lower().startswith("mergetime") for p in inventory) or not any(
        ".clm2.h0." in p.name for p in inventory
    ):
        return
    import netCDF4
    from openbench.data.time_coverage import canonical_calendar

    try:
        axis = nc.variables["time"]
        size = len(axis)
        if ".clm2.h0." in path.name and size != 1:
            return
        indexes = sorted({0, size // 2, size - 1})
        calendar = canonical_calendar(getattr(axis, "calendar", "standard"))
        stamps = netCDF4.num2date(axis[indexes], axis.units, calendar=calendar)
        dates = [date.year * 12 + date.month - 1 for date in stamps]
        if not all(month == dates[0] + i for month, i in zip(dates, indexes)):
            return
        fields = {
            (name, tuple((dim, nc.dimensions[dim].size) for dim in var.dimensions if dim != "time"))
            for name, var in nc.variables.items()
            if "time" in var.dimensions and len(var.dimensions) > 1 and name not in {"time_bnds", "time_bounds"}
        }
        header["clm_inventory"] = (dates[0], size, calendar, fields)
    except (KeyError, AttributeError, OSError, RuntimeError, ValueError, TypeError, IndexError, OverflowError):
        return


def _clm_monthly_subset(directory: Path) -> Path | None:
    """Prefer original h0 files only when their inventory covers the merged archive."""
    files = _glob_nc(directory)
    archives = [path for path in files if path.name.lower().startswith("mergetime")]
    if len(archives) != 1:
        return None
    groups = _stream_files(directory)
    monthly = [paths for (prefix, suffix), paths in groups.items() if prefix.endswith(".clm2.h0.") and not suffix]
    if len(monthly) != 1 or (_quick_scan() and len(groups) > _QUICK_HEADER_LIMIT):
        return None
    paths = monthly[0]
    dates = _filename_time_values(paths)
    if len(dates) != len(paths) or _infer_file_grouping_for_files(paths)[0] != "Month":
        return None
    months = {date.year * 12 + date.month - 1 for date in dates}
    if len(months) != len(paths):
        return None

    def probe(path):
        return _quick_header(path, sample_spacing=True) if _quick_scan() else _stream_header(path)

    original, merged = probe(paths[0]), probe(archives[0])
    if not original.get("clm_inventory") or not merged.get("clm_inventory"):
        return None
    first, size, calendar, fields = original["clm_inventory"]
    start, count, other_calendar, other_fields = merged["clm_inventory"]
    offset = first - (dates[0].year * 12 + dates[0].month - 1)
    if size != 1 or offset not in {0, 1} or count > len(months) or calendar != other_calendar:
        return None
    if not other_fields or not other_fields <= fields:
        return None
    if any(original.get(key) != merged.get(key) for key in ("detected_grid_res", "lon_res", "grid_axes")):
        return None
    if all(month in months for month in range(start - offset, start - offset + count)):
        return archives[0]
    return None


def _choice_case(candidates):
    available = {title: case for title, case in candidates.items() if "missing_routing" not in case.unresolved}
    if available:
        candidates = available
    first = next(iter(candidates.values()))
    if len(candidates) == 1:
        return first
    choices = {
        name: {
            key: value
            for key, value in vars(case).items()
            if key not in {"root_dir", "source_root", "label", "depth", "routing_choices"}
        }
        for name, case in candidates.items()
    }
    return replace(
        first, routing_choices=choices, prefix="", suffix="", variable_overrides={}, unresolved=["ambiguous_routing"]
    )


@contextmanager
def _routing_view(directory, files):
    """Share file headers across options, isolating only the directory inventory."""
    cache = _SCAN_CACHE.get()
    assert cache is not None
    keys = [(kind, directory) for kind in ("glob_nc", "streams", "stream_files", "scan_nc_info")]
    previous = {key: cache.pop(key) for key in keys if key in cache}
    try:
        cache["glob_nc", directory] = files
        if not _quick_scan():
            prefix, suffix = _filename_pattern_for_file(files[0])
            cache["scan_nc_info", directory] = dict(_stream_header(files[0]), prefix=prefix, suffix=suffix)
        yield
    finally:
        for key in keys:
            cache.pop(key, None)
        cache.update(previous)


def _nested_station_files(site: Path) -> list[Path]:
    # Include unreadable sites that the time-axis layout probe skipped.
    history = site / "history"
    return _glob_nc(history if history.is_dir() else site)


def _build_netcdf_case(
    root, case_dir, metadata_dir, label, depth, model_name, climatology, station_layout, quick_variables
):
    quick = _quick_scan()
    representatives = [] if station_layout else _stream_representatives(metadata_dir)
    early_preferred: list[Path] = []
    if quick and quick_variables and len(representatives) > _QUICK_HEADER_LIMIT:
        early_model, _, _ = _resolve_model(model_name, root, case_dir, label, [])
        if early_model and early_model != "UNRESOLVED":
            early_set = _requested_streams(metadata_dir, early_model, quick_variables)
            early_preferred = sorted(early_set, key=lambda p: (is_routing_prefix(p.name), p.as_posix()))
    info = _scan_nc_info(metadata_dir, preferred=early_preferred)
    date_subdir_files = _date_subdir_files(case_dir, metadata_dir)
    multi_undated = _has_multiple_no_date_files(metadata_dir) and not station_layout
    if multi_undated:
        common_prefix, common_suffix = _common_stem_affixes(_glob_nc(metadata_dir))
        info["prefix"] = common_prefix
        info["suffix"] = common_suffix
    native_files = {path for path in representatives if is_routing_prefix(path.name)}
    preferred: set[Path] = set()
    if quick_variables and len(representatives) > _QUICK_HEADER_LIMIT:
        # Resolve an automatic model early only when it helps choose between
        # more streams than the remaining sample can cover.
        names = [item["name"] for item in info.get("all_data_vars", [])]
        stream_model, _, _ = _resolve_model(model_name, root, case_dir, label, names)
        preferred = _requested_streams(metadata_dir, stream_model, quick_variables)
    if not preferred:
        preferred = native_files
    if quick and not preferred and len(representatives) > _QUICK_HEADER_LIMIT:
        # TE stores routing on GLB025 alongside GLB050 land variables.
        preferred = {p for p in representatives if re.search(r"_outflw_M\d{4}_GLB\d+$", p.stem, re.I)}
    # Annual per-field files encode the variable and grid in their names. Probe
    # registered bindings and the primary stream, leaving the full inventory to --deep.
    cache = _SCAN_CACHE.get() or {}
    if (
        cache.get("sample_files")
        and len(representatives) > _QUICK_HEADER_LIMIT
        and all(re.search(r"_M\d{4}_GLB\d+$", p.stem, re.I) for p in representatives)
    ):
        detected, _, _ = _resolve_model(
            model_name, root, case_dir, label, [v["name"] for v in info.get("all_data_vars", [])]
        )
        profile = _model_profile(detected) if detected == TODAYS_EARTH else None
        if profile and (bound := _requested_streams(metadata_dir, detected, list(profile.variables))):
            bound.add(info.get("_sample", representatives[0]))
            if len(bound) < len(representatives):
                info["bound_streams"] = bound
    variable_metadata, stream_fields = _per_bucket_variable_metadata(
        metadata_dir, info=info, station_layout=station_layout, preferred=preferred
    )
    variables = [item["name"] for item in variable_metadata]
    model, model_source, model_unresolved = _resolve_model(
        model_name, root, case_dir, label, variables, nc_source=info.get("nc_source", "")
    )
    model = simulation_model_name(model)
    if (
        model_name == "auto"
        and info.get("geometry") == "indexed"
        and info.get("suffix", "").startswith(".CHRTOUT_DOMAIN")
        and "wrf-hydro" in str(info.get("title", "")).casefold()
        and "streamflow" in variables
    ):
        model, model_source, model_unresolved = "WRF-Hydro", "channel routing", None
    if model_name == "auto" and info.get("geometry") == "curvilinear" and info.get("prefix", "").startswith("wrfout_"):
        header = info if quick else _stream_header(_glob_nc(metadata_dir)[0])
        model, model_source, model_unresolved = header.get("wrf_model", "WRF"), "wrfout", None
    if model_name == "auto" and info.get("geometry") == "unstructured":
        if "icon" in _name_tokens(f"{info.get('nc_source', '')} {info.get('prefix', '')} {label}"):
            model, model_source, model_unresolved = "ICON", "unstructured", None
    mesh_file: str | None = None
    mesh_provenance: str | None = None
    mesh_unresolved_detail: str | None = None
    is_elm = bool(info.get("elmindex"))
    sample_file = info.get("_sample")
    if sample_file is None:
        nc_files = _glob_nc(metadata_dir)
        sample_file = nc_files[0] if nc_files else None
    if (
        not is_elm
        and not station_layout
        and info.get("geometry") == "curvilinear"
        and not str(info.get("prefix", "")).startswith("wrfout_")
        and sample_file is not None
    ):
        import netCDF4

        from openbench.data.colm_unstructured import is_elmindex_dataset

        try:
            with open_nc_header(netCDF4.Dataset, str(sample_file), "r") as nc:
                is_elm = is_elmindex_dataset(nc)
        except (OSError, RuntimeError, ValueError):
            is_elm = False
    if is_elm and not station_layout:
        import os

        from openbench.data.colm_unstructured import discover_coupled_cwrf_mesh

        discovered = discover_coupled_cwrf_mesh(metadata_dir, sample_file)
        if discovered is not None:
            mesh_file = Path(os.path.relpath(discovered.resolve(), case_dir.resolve())).as_posix()
            mesh_provenance = "sibling-cwrf"
        else:
            mesh_unresolved_detail = "Unstructured CoLM (element/elmindex) output requires mesh_file pointing to the coupled CWRF wrfout file"
    if model_name == "auto" and native_files and model != "CoLM":
        model, model_source, model_unresolved = "CoLM", "routing", None
    if (
        model in {"WRF", "CWRF", "ICON"}
        and not station_layout
        and info.get("geometry") in {"curvilinear", "unstructured"}
    ):
        # A static map such as WRF LAI cannot provide a history series.
        variable_metadata = [v for v in variable_metadata if any(d.lower() == "time" for d in v["dims"])]
        variables = [v["name"] for v in variable_metadata]
    missing_routing = False
    if str(model).casefold() in ROUTING_MODELS and any(is_colm_history(p.stem) for p in representatives):
        variable_metadata, missing_routing = _filter_routing_fields(
            model, representatives, variable_metadata, stream_fields, quick_variables
        )
        variables = [item["name"] for item in variable_metadata]
    requested: set[Path] = set()
    if quick_variables and not station_layout and len(_stream_representatives(metadata_dir)) > 1:
        # A case's defaults must describe a selected stream, even when the
        # alphabetically first file is an unrelated history stream or when
        # Windows case-insensitive directory order puts a routing stream first.
        requested = _requested_streams(metadata_dir, model, quick_variables, stream_fields)
        cache = _SCAN_CACHE.get() or {}
        for path in sorted(requested, key=lambda p: (is_routing_prefix(p.name), p.as_posix())):
            header = cache.get(("header", path))
            if header:
                if path != info.get("_sample"):
                    info = dict(header, _sample=path)
                    info["prefix"], info["suffix"] = _filename_pattern_for_file(path)
                break
    selected_files = date_subdir_files or _glob_nc(metadata_dir)
    if station_layout:
        data_groupby = "Single"
        filename_years = (
            _years_from_files(_glob_nc(metadata_dir)) if quick else _years_from_station_collection(case_dir)
        )
    elif date_subdir_files:
        data_groupby, filename_years = _infer_date_subdir_grouping(date_subdir_files)
    elif requested and info.get("_sample"):
        patterns = {_filename_pattern_for_file(path) for path in requested}
        selected_files = [p for p in _glob_nc(metadata_dir) if _filename_pattern_for_file(p) in patterns]
        data_groupby, _ = _infer_file_grouping_for_files([info["_sample"]])
        filename_years = _years_from_files(selected_files)
    else:
        data_groupby, filename_years = _infer_file_grouping(metadata_dir)
        if quick and info.get("_sample") and len(_stream_representatives(metadata_dir)) > 1:
            # The time dimension belongs to the sampled stream, not to the
            # finest date token in a different stream in the same directory.
            data_groupby, _ = _infer_file_grouping_for_files([info["_sample"]])
        elif not quick and (native_files or model in {TODAYS_EARTH, "CAM6"}) and len(representatives) > 1:
            primary = _stream_files(metadata_dir).get((info.get("prefix", ""), info.get("suffix", "")))
            if primary:
                data_groupby, filename_years = _infer_file_grouping_for_files(primary)
                # Directory-wide grid medians overrepresent streams with more files.
                info["detected_grid_res"] = _stream_header(primary[0]).get("detected_grid_res")
    if quick:
        count = info.get("time_size")
        time_coverage: dict[str, Any] = {"file_time_counts": [count] if count else []}
        if not station_layout and not date_subdir_files and len(_glob_nc(metadata_dir)) == 1 and count is not None:
            time_coverage.update(time_count=count, has_time=info["has_time"])
    elif station_layout:
        time_coverage = _infer_station_time_coverage(case_dir, metadata_dir, station_layout)
    else:
        time_coverage = _grid_stream_coverage(case_dir, metadata_dir, date_subdir_files, info, data_groupby, model)
    temporal_kind, temporal_kind_candidate, temporal_source = _infer_temporal_kind(
        metadata_dir,
        data_groupby=data_groupby,
        time_coverage=time_coverage,
        climatology=climatology,
    )
    if "time_coordinate_mismatch" in time_coverage.get("issues", ()):
        filename_years = None
    years = filename_years or time_coverage.get("years")
    if info.get("geometry") == "indexed" and info.get("suffix", "").startswith(".CHRTOUT_DOMAIN"):
        selected_files = _files_for_filename_pattern(metadata_dir, info["prefix"], info["suffix"])
        info["sampled_tim_res"] = _uniform_cadence(_filename_time_values(selected_files))
        info["filename_cadence"] = True
    if model in {"WRF", "CWRF"} and not station_layout and selected_files:
        if not quick:
            info.update(_stream_header(selected_files[0]))
        if info.get("time_size") == 1 and len(selected_files) > 1 and info.get("sampled_timestamp"):
            values = _filename_time_values(selected_files)
            if len(values) == len(selected_files):
                info["sampled_tim_res"] = _uniform_cadence(values)
                info["filename_cadence"] = True
    tim_res, tim_res_source = _infer_tim_res(
        metadata_dir,
        info=info,
        temporal_kind=temporal_kind,
        time_coverage=time_coverage,
        data_groupby=data_groupby,
    )
    case_data_type = "stn" if station_layout else info.get("detected_data_type")
    streams = (
        _StreamBindings()
        if station_layout
        else _infer_variable_file_overrides(
            metadata_dir,
            model=model,
            fields=stream_fields,
            selected=quick_variables,
            default_grid_res=info.get("detected_grid_res"),
            default_tim_res=tim_res,
            default_data_type=case_data_type,
            default_data_groupby=data_groupby,
        )
    )

    variable_overrides = streams.overrides
    unresolved = []
    if missing_routing:
        unresolved.append("missing_routing")
    if model_unresolved:
        unresolved.append(model_unresolved)
    if mesh_unresolved_detail:
        unresolved.append("mesh_file")
    if multi_undated:
        unresolved.append("multi_undated_files")
    if quick and not info.get("_sample"):
        unresolved.append("unreadable_headers")
    if not quick and not station_layout:
        issues = set(time_coverage.get("issues", ()))
        if not case_data_type or not (variable_metadata or info.get("all_data_vars")) or info.get("unreadable_streams"):
            issues.add("unreadable_headers")
        unresolved.extend(sorted(issues))
        if "grid_layout_inconsistent" in issues:
            info["detected_grid_res"] = None
    routing_prefixes = {
        fields["prefix"]
        for fields in variable_overrides.values()
        if is_routing_prefix(fields.get("prefix"))
        and case_data_type == "grid"
        and not fields.get("data_type")
        and fields.get("grid_res", info.get("detected_grid_res"))
        and fields.get("tim_res", tim_res)
    }
    inconsistent = streams.grid_mismatch or (
        not quick_variables
        and any(
            override.get("tim_res") or override.get("data_type") or override.get("data_groupby")
            for override in variable_overrides.values()
            if override.get("prefix") not in routing_prefixes
        )
    )

    variable_source = {"variables": "sample"} if info.get("bound_streams") else {}
    # Only the wizard knows the reference ID namespace. A scan alone cannot bind a station table.
    tables = (_SCAN_CACHE.get() or {}).get(("routelinks", metadata_dir), ())
    if model == "WRF-Hydro" and len(tables) == 1:
        variable_source["routelink"] = tables[0].relative_to(case_dir).as_posix()
    if info.get("geometry"):
        variable_source["geometry"] = info["geometry"]
        if info["geometry"] == "unstructured":
            locations = {mesh_location((dim,)) for field in variable_metadata for dim in field["dims"]}
            if "edge" in locations:
                variable_source["mesh_location"] = "+".join(k for k in ("cell", "node", "edge") if k in locations)
            elif "node" in locations:
                variable_source["mesh_location"] = "mixed" if "cell" in locations else "node"
    if quick:
        cache = _SCAN_CACHE.get() or {}
        files = _glob_nc(metadata_dir)
        unsampled = []
        if not temporal_kind and "sampled_tim_res" in info and not info["sampled_tim_res"]:
            streams.unverified = True
        # Check the files used by the selection, including individual inputs
        # to derived variables. Other streams remain available as overrides.
        for path in sorted(requested, key=lambda p: p.as_posix()):
            key = ("header", path)
            if key not in cache:
                unsampled.append(path.name)
                continue
            header = cache[key]
            if not header or not _stream_metadata_known(info, header, data_groupby):
                streams.unverified = True
                break
            if path != info.get("_sample"):
                grouping, _ = _infer_file_grouping_for_files([path])
                cadence = _tim_res_from_time_info(header, data_groupby=grouping)
                if (
                    _filename_pattern_for_file(path)[0] in routing_prefixes
                    and cadence
                    and header.get("detected_grid_res")
                ):
                    continue
                if grouping != data_groupby or header.get("detected_data_type") != case_data_type or cadence != tim_res:
                    inconsistent = True
        if unsampled:
            variable_source["unsampled_streams"] = ", ".join(unsampled)
        sampled = (
            station_layout
            or date_subdir_files
            or len(files) > _QUICK_HEADER_LIMIT
            or any(not cache.get(("header", path)) for path in files)
        )
        variable_source["variables"] = "sample" if sampled or not variable_metadata else "header"
        if (
            station_layout in {"nested_single", "nested_multi"}
            and len(_child_directories(case_dir)) > _QUICK_HEADER_LIMIT
        ):
            variable_source["station_layout"] = "sample"

    if inconsistent:
        unresolved.append("variable_stream_inconsistent")
    if streams.ambiguous_routing:
        unresolved.append("ambiguous_routing")
    if streams.unverified:
        unresolved.append("unverified_streams")
    periods, gaps = [], []
    lon_res = info.get("lon_res")
    if not station_layout:
        primary = _stream_files(metadata_dir).get((info.get("prefix", ""), info.get("suffix", "")), [])
        if primary and not quick:
            lon_res = (_SCAN_CACHE.get() or {}).get(("stream_header", primary[0]), {}).get("lon_res", lon_res)
        dated_files = [Path(path.parent.name) for path in date_subdir_files] if date_subdir_files else primary
        periods, gaps = filename_coverage(dated_files, data_groupby)
    if lon_res == info.get("detected_grid_res"):
        lon_res = None
    count_kind = None
    if time_coverage.get("time_count") is not None:
        count_kind = "sample" if station_layout else time_coverage.get("time_count_kind", "measured")
    cache = _SCAN_CACHE.get() or {}
    sample = quick or bool(cache.get("sample_files"))
    failed = []
    if sample:
        kind = "header" if quick else "stream_header"
        failed = [path for path in selected_files if cache.get((kind, path)) == {}]
    elif station_layout in {"nested_single", "nested_multi"}:
        selected_files = [p for site in _child_directories(case_dir) for p in _nested_station_files(site)]
    damaged_files = file_problems(selected_files, sample=sample, root=case_dir, failed=failed)
    if damaged_files and case_data_type != "stn":
        unresolved.append("damaged_files")
    return SimulationCase(
        damaged_files=damaged_files,
        label=label,
        root_dir=case_dir,
        source_root=root,
        model=model,
        depth=depth,
        data_type=case_data_type,
        tim_res=tim_res,
        grid_res=info.get("detected_grid_res"),
        data_groupby=data_groupby,
        temporal_kind=temporal_kind,
        temporal_kind_candidate=temporal_kind_candidate,
        station_layout=station_layout,
        years=years,
        sampled_timestamp=info.get("sampled_timestamp") or time_coverage.get("sampled_timestamp"),
        time_start=time_coverage.get("time_start"),
        time_end=time_coverage.get("time_end"),
        time_count=time_coverage.get("time_count"),
        time_count_kind=count_kind,
        coverage_periods=periods,
        coverage_gaps=gaps,
        lon_res=lon_res,
        time_span_days=time_coverage.get("time_span_days"),
        prefix=info.get("prefix", ""),
        suffix=info.get("suffix", ""),
        variables=variables,
        variable_metadata=variable_metadata,
        excluded_files=[table.name for table in tables],
        native_id_fields={v["name"]: v["id_vars"] for v in variable_metadata if v.get("id_vars")},
        streams={},
        mesh_file=mesh_file,
        variable_overrides=variable_overrides,
        unresolved=unresolved,
        provenance={
            **variable_source,
            **({"mesh_file": mesh_provenance} if mesh_provenance else {}),
            **({"unresolved_detail": mesh_unresolved_detail} if mesh_unresolved_detail else {}),
            "root_dir": "scan",
            "model": model_source,
            "data_type": "nc" if info.get("detected_data_type") else "unknown",
            "tim_res": tim_res_source,
            "grid_res": "nc" if info.get("detected_grid_res") else "unknown",
            "data_groupby": "directory" if date_subdir_files else "filename",
            "temporal_kind": temporal_source,
            "years": "filename" if filename_years else ("nc" if time_coverage.get("years") else "unknown"),
            "time_coverage": time_coverage.get("source", "nc" if time_coverage.get("time_start") else "unknown"),
            "variable_overrides": "filename" if variable_overrides else "none",
        },
    )


def _grid_stream_coverage(
    case_dir: Path, metadata_dir: Path, date_subdir_files: list[Path], info: dict, grouping: str, model: str | None
) -> dict:
    """Check each stream independently, retaining counts only from the primary one."""
    if date_subdir_files:
        # The date may appear in both the directory and the filename.
        # Keep run_2000-01.nc and run_2000-02.nc in the same stream.
        subdirs: dict[tuple[str, str], list[Path]] = {}
        for path in date_subdir_files:
            subdirs.setdefault(_filename_pattern_for_file(path), []).append(path)
        streams = list(subdirs.values())
    else:
        buckets = _stream_files(metadata_dir)
        if len(buckets) <= 1 or _has_multiple_no_date_files(metadata_dir):
            return _infer_time_coverage(metadata_dir, data_groupby=grouping, model=model)
        primary = (info.get("prefix", ""), info.get("suffix", ""))
        selected = info.get("bound_streams")
        streams = [
            buckets[key]
            for key in sorted(buckets, key=lambda key: key != primary)
            if not selected or key == primary or buckets[key][0] in selected
        ]

    coverage: dict = {}
    issues: set[str] = set()
    for index, files in enumerate(streams):
        stream_grouping = grouping if date_subdir_files else _infer_file_grouping_for_files(files)[0]
        measured = _infer_time_coverage(
            case_dir if date_subdir_files else metadata_dir,
            files=files,
            model=model,
            data_groupby=stream_grouping,
        )
        if index == 0:
            coverage = measured
        issues.update(measured.get("issues", ()))
    if issues:
        coverage["issues"] = sorted(issues)
    return coverage


def _infer_time_coverage(
    nc_dir: Path,
    *,
    files: list[Path] | None = None,
    data_groupby: str | None = None,
    max_workers: int | None = None,
    model: str | None = None,
) -> dict:
    files = files if files is not None else _glob_nc(nc_dir)
    if not files:
        return {}

    issues: set[str] = set()
    # A WRF file may contain several records, and several files can share a day.
    if model in {"WRF", "CWRF"} and data_groupby == "Day" and files[0].name.startswith("wrfout_"):
        limit = _QUICK_HEADER_LIMIT if (_SCAN_CACHE.get() or {}).get("sample_files") else 12
        paths = _select_time_sample_files(files, limit=limit)
        for path in paths:
            _stream_header(path)
        clocks = [_time_info_from_file(path) for path in paths]
        coverage = _summarize_time_coverage(clocks, [], len(paths) == len(files), data_groupby)
        counts = {clock.get("time_size") for clock in clocks}
        for path, clock in zip(paths, clocks):
            token = filename_split_match(path.stem)
            if not clock.get("bounds") or (
                token and token.group("hour") and _filename_time_values([path]) != [clock["bounds"][0]]
            ):
                coverage["issues"] = ["time_coordinate_mismatch"]
                break
        if len(paths) < len(files):
            coverage["source"] = "sample"
            coverage.pop("time_count", None)
            if len(counts) == 1 and clocks[0].get("time_size"):
                coverage["time_count"] = len(files) * clocks[0]["time_size"]
        return coverage
    if data_groupby in ("Day", "Month", "Year"):
        sampled = _sample_dated_grid(nc_dir, files, data_groupby, issues, model)
        if sampled:
            return sampled

    filename_values = _filename_time_values(files)
    dated = filename_values or issues or data_groupby in ("Day", "Month", "Year")
    sample_files = _select_time_sample_files(files) if dated else files
    time_infos: Iterable[dict]
    workers = max(1, int(max_workers or 1))
    if workers > 1 and len(sample_files) > 1:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(sample_files)),
            mp_context=get_context("spawn"),
        ) as executor:
            time_infos = list(executor.map(_time_info_from_file, sample_files))
    else:
        time_infos = (_time_info_from_file(file_path) for file_path in sample_files)

    read_all = len(sample_files) == len(files)
    if issues:
        # Never replace a measured discrepancy with an estimate from filenames.
        filename_values = []
    coverage = _summarize_time_coverage(time_infos, filename_values, read_all, data_groupby)
    if not read_all:
        coverage["source"] = "filename" if filename_values else "sample"
        if not filename_values:
            coverage.pop("time_count", None)
    if issues:
        coverage["issues"] = sorted(issues.union(coverage.get("issues", ())))
    return coverage


def _grid_period_label(stamp, path: Path, grouping: str, model: str | None, header: dict):
    """Use CF interval bounds or the runtime clock for a sample whose label falls outside its file period."""
    import netCDF4

    from openbench.data.time_coverage import endpoint_bounds
    from openbench.data.time_position import position_labels, variable_position

    profile = _model_profile(model) if model else None
    fields = header["all_data_vars"]
    field = next((v for v in fields if "time" in v.get("dims", ()) and len(v["dims"]) >= 3), fields[0])
    native = field["name"]
    item = next(
        (
            name
            for name, mapping in getattr(profile, "variables", {}).items()
            if native in _mapping_candidate_varnames(mapping)
        ),
        "",
    )
    mapping = profile.variables.get(item) if profile else None
    position = (
        (_SCAN_CACHE.get() or {}).get("time_position")
        or getattr(mapping, "time_position", None)
        or getattr(profile, "time_position", None)
        or "auto"
    )
    position = variable_position(
        position, model=profile, native_name=native, tim_res=grouping, cell_methods=field.get("cell_methods", "")
    )
    if position == "auto" and header.get("has_time_bounds"):
        try:
            with open_nc_header(netCDF4.Dataset, str(path), "r") as nc:
                axis = nc.variables.get("time")
                if axis is not None and len(axis) == 1:
                    bounds = endpoint_bounds(nc, axis)
                    if bounds:
                        b_start, b_end = bounds[0]
                        if b_start < b_end and (
                            b_end.year,
                            b_end.month,
                            b_end.day,
                            b_end.hour,
                            b_end.minute,
                            b_end.second,
                        ) == (stamp.year, stamp.month, stamp.day, stamp.hour, stamp.minute, stamp.second):
                            return b_start
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError):
            pass
    if header.get("calendar") in {"noleap", "365_day"}:
        from cftime import DatetimeNoLeap

        stamp = DatetimeNoLeap(stamp.year, stamp.month, stamp.day, stamp.hour, stamp.minute, stamp.second)
    return position_labels(
        [stamp],
        grouping,
        position=position,
        source_files=path,
        model=profile,
        item=item,
        native_name=native,
        cell_methods=field.get("cell_methods", ""),
    )[0]


def _sample_dated_grid(
    nc_dir: Path, files: list[Path], grouping: str, issues: set[str], model: str | None = None
) -> dict | None:
    """Estimate from matching single steps or complete months of daily samples."""
    subdirs = files[0].parent != nc_dir
    check_filename = subdirs and any(p.name != files[0].name for p in files[1:])

    precision = {"Year": 1, "Month": 2, "Day": 3}[grouping]
    dated = {}
    for path in files:
        if subdirs:
            matches = most_specific_date_matches(path.parent.name)
            if len(matches) != 1:
                return None
            token_match = matches[0]
        else:
            token_match = filename_split_match(path.stem)
            if token_match is None:
                return None
        year, month, day = token_match.group("year", "month", "day")
        if (3 if day else 2 if month else 1) != precision:
            return None
        # A filename may legitimately contain February 30 on a 360-day grid.
        date = (int(year), int(month or 1), int(day or 1))[:precision]
        if check_filename:
            token = filename_split_match(path.stem)
            if token is not None:
                named = tuple(int(token.group(part)) for part in ("year", "month", "day") if token.group(part))
                if named[:precision] != date[: len(named)]:
                    logger.warning("Date in filename conflicts with parent directory: %s", path)
                    issues.add("time_coordinate_mismatch")
                    return None
        if date in dated:
            return None
        dated[date] = path

    dates = sorted(dated)
    infos = []
    daily_months = []
    first_layout = None
    shifted_clock = None
    first_timestamp = None
    limit = 3 if (_SCAN_CACHE.get() or {}).get("sample_files") else 12
    indexes = _time_sample_indexes(len(dates), limit)
    for index in indexes:
        date = dates[index]
        path = dated[date]
        header = _stream_header(path)
        if not header.get("detected_data_type") or not header.get("all_data_vars"):
            logger.warning("Cannot inspect grid sample %s", path)
            issues.add("unreadable_headers")
            continue
        layout = (
            header["detected_data_type"],
            header.get("detected_grid_res"),
            header.get("grid_shape"),
            header.get("grid_axes"),
        )
        if first_layout is None:
            first_layout = layout
        elif layout != first_layout:
            logger.warning("Grid layout differs between %s and %s", dated[dates[0]], path)
            issues.add("grid_layout_inconsistent")
        info = _time_info_from_file(path)
        if info.get("invalid_cf_clock"):
            issues.add("time_coordinate_mismatch")
            continue
        if info.get("time_size") != 1 or info.get("valid_count") != 1:
            if info.get("bounds"):
                # Multi-step files may cross period boundaries. Only reject a
                # disjoint interval after accounting for allowed model offsets.
                start, end = info["bounds"]
                first = (start.year, start.month, start.day)[:precision]
                last = (end.year, end.month, end.day)[:precision]
                if grouping == "Month" and info.get("daily") and first == last == date:
                    from calendar import monthrange

                    days = 28 if date[1] == 2 and info.get("calendar") == "noleap" else monthrange(*date)[1]
                    if start.day == 1 and end.day == days == info.get("valid_count") == info["time_size"]:
                        daily_months.append(info)
                if not first <= date <= last and not any(
                    (label.year, label.month, label.day)[:precision] == date
                    for label in (_grid_period_label(t, path, grouping, model, header) for t in (start, end))
                ):
                    logger.warning("Time range %s to %s conflicts with the date in %s", start, end, path)
                    issues.add("time_coordinate_mismatch")
            continue
        stamp = info["bounds"][0]
        if first_timestamp is None:
            first_timestamp = _format_time(stamp)
        shifted = (stamp.year, stamp.month, stamp.day)[:precision] != date
        if shifted_clock is None:
            shifted_clock = shifted
        mismatch = shifted != shifted_clock
        if shifted:
            label = _grid_period_label(stamp, path, grouping, model, header)
            if (label.year, label.month, label.day)[:precision] == date:
                info = {**info, "bounds": (label, label), "months": {label.month}}
            else:
                mismatch = True
        if mismatch:
            logger.warning("Time coordinate %s conflicts with the date in %s", stamp, path)
            issues.add("time_coordinate_mismatch")
        infos.append(info)

    # Keep measured coverage for small inventories and widen ambiguous samples.
    if not issues and limit == 3 and len(files) > 12 and len(daily_months) == len(indexes):
        values = _filename_time_values(files)
        if subdirs or len(values) != len(files):
            return None
        coverage = _summarize_time_coverage(daily_months, values, False, grouping)
        coverage["source"] = "filename"
        return coverage
    if issues or len(infos) != len(indexes):
        return None

    # Keep the sampled endpoints (e.g. mid-month timestamps) and count gaps correctly.
    coverage = _summarize_time_coverage(infos, [], True, grouping)
    coverage["time_count"] = len(files)
    if len(indexes) < len(files):
        coverage["time_count_kind"] = "estimated"
    coverage["sampled_timestamp"] = first_timestamp
    if precision >= 2:
        coverage["months"] = sorted({date[1] for date in dates})
    return coverage


def _summarize_time_coverage(
    time_infos: Iterable[dict], filename_values: list[datetime], read_all_files: bool, data_groupby: str | None
) -> dict:
    calendars = set()
    filename_value_count = len(filename_values)
    bounds = []
    months = set()
    valid_count = 0
    time_sizes = []
    time_units = []
    raw_time_steps = []
    raw_time_units = []
    readable_count = 0
    no_time_count = 0
    for info in time_infos:
        if info.get("invalid_cf_clock") and data_groupby:
            return {"issues": ["time_coordinate_mismatch"], "has_time": True}
        if not info.get("readable"):
            continue
        readable_count += 1
        if not info.get("has_time"):
            no_time_count += 1
            continue
        if info.get("calendar"):
            calendars.add(info["calendar"])
        if info.get("time_size") is not None:
            time_sizes.append(int(info["time_size"]))
        if info.get("time_units"):
            time_units.append(str(info["time_units"]))
        if info.get("raw_time_step") is not None:
            raw_time_steps.append(float(info["raw_time_step"]))
        if info.get("raw_time_units"):
            raw_time_units.append(str(info["raw_time_units"]))
        if info.get("valid_count"):
            bounds.extend(info["bounds"])
            valid_count += info["valid_count"]
            months.update(info["months"])
    if len(calendars) > 1:
        logger.warning("Cannot combine time coordinates from different calendars")
        return {"issues": ["time_coordinate_mismatch"], "has_time": True}
    if filename_values and (not bounds or not read_all_files):
        start, end = min(filename_values), max(filename_values)
        median_size = _median_positive_int(time_sizes) or 1
        end = _expand_filename_time_end(
            end,
            median_size=median_size,
            units=time_units + raw_time_units,
            data_groupby=data_groupby,
        )
        time_count = filename_value_count * median_size
        if (
            data_groupby == "Month"
            and time_sizes
            and all(28 <= n <= 31 for n in time_sizes)
            and len(raw_time_steps) == len(raw_time_units) == len(time_sizes)
            and all(
                unit.strip()
                and step
                == {"day": 1, "hour": 24, "minute": 1440, "second": 86400}.get(
                    unit.lower().split()[0].removesuffix("s")
                )
                for unit, step in zip(raw_time_units, raw_time_steps)
            )
        ):
            from calendar import monthrange

            def month_days(value):
                if "360_day" in calendars:
                    return 30
                if value.month == 2:
                    if calendars & {"noleap", "365_day"}:
                        return 28
                    if calendars & {"all_leap", "366_day"}:
                        return 29
                return monthrange(value.year, value.month)[1]

            time_count = sum(month_days(value) for value in filename_values)
            if calendars & {"360_day", "all_leap"}:
                import cftime

                calendar = next(iter(calendars))
                start = cftime.datetime(start.year, start.month, 1, calendar=calendar)
                end = cftime.datetime(end.year, end.month, month_days(end), calendar=calendar)
            else:
                end = end.replace(day=month_days(end))
    elif bounds:
        start, end = min(bounds), max(bounds)
        time_count = valid_count
    elif readable_count and no_time_count == readable_count:
        return {"has_time": False, "time_count": 0}
    elif time_sizes:
        # Without date tokens the scanner visits every file.
        return {
            "has_time": True,
            "time_count": sum(time_sizes),
            "file_time_counts": time_sizes,
            "time_units": time_units,
            "raw_time_steps": raw_time_steps,
            "raw_time_units": raw_time_units,
        }
    else:
        return {}
    return {
        "time_start": _format_time(start),
        "time_end": _format_time(end),
        "time_count": time_count,
        "time_count_kind": "measured" if read_all_files and bounds else "estimated",
        "time_span_days": int((end - start).days),
        "time_span_seconds": int((end - start).total_seconds()),
        "years": [start.year, end.year],
        "has_time": True,
        "months": sorted({value.month for value in filename_values} if filename_values else months),
        "file_time_counts": time_sizes,
        "time_units": time_units,
        "raw_time_steps": raw_time_steps,
        "raw_time_units": raw_time_units,
    }


def _infer_station_time_coverage(case_dir: Path, metadata_dir: Path, station_layout: str) -> dict:
    cache = _SCAN_CACHE.get() or {}
    progress = cache.get("progress")
    snapshots = cache.setdefault("station_files", {}).setdefault(case_dir, {})
    flat = station_layout == "flat"
    sites = _glob_nc(metadata_dir) if flat else _station_child_nc_dirs(case_dir)
    sample = cache.get("sample_files")
    climatology_hint = sample and _has_climatology_hint(metadata_dir)
    simple = sample and not climatology_hint and _scan_nc_info(metadata_dir).get("detected_tim_res")
    station_index = None
    if sample:
        from openbench.data._station_header import StationIndex

        station_index = StationIndex(case_dir)
        cache["station_indexes"][case_dir] = station_index
    remaining = []
    if sample and len(sites) > _QUICK_HEADER_LIMIT:
        selected = [sites[0], sites[len(sites) // 2], sites[-1]]
        remaining = [site for site in sites if site not in selected]
        sites = selected

    def inspect_site(site: Path) -> dict:
        files = [site] if flat else _glob_nc(site)
        if len(files) == 1:
            return _read_station_snapshot(files[0], snapshots, index=station_index if simple else None)
        if not sample:
            return _infer_time_coverage(site, files=files, data_groupby="Single")
        # Save measured metadata for the merge. The materializer verifies
        # every other file and replaces provisional bounds from the merged data.
        selected_files = _select_time_sample_files(files)
        parts = [_read_station_snapshot(path, snapshots, index=station_index) for path in selected_files]
        coverage = _combine_station_time_coverages(parts)
        counts = [part.get("time_count", 0) for part in parts]
        if len(files) == len(parts):
            coverage["time_count"] = sum(counts)
        elif counts and len(set(counts)) == 1:
            coverage["time_count"] = counts[0] * len(files)
        return coverage

    coverages = []
    for index, site in enumerate(sites, 1):
        if progress:
            progress(f"Reading stations {index}/{len(sites)} in {case_dir.name}")
        coverages.append(inspect_site(site))
    # A sparse sample must not turn a multi-year collection into a climatology.
    if remaining and (climatology_hint or any(c.get("time_count", 0) <= 1 for c in coverages)):
        for site in remaining:
            coverages.append(inspect_site(site))
    return _combine_station_time_coverages(coverages)


def _read_station_snapshot(
    path: Path, snapshots: dict[Path, _StationFile], *, index: StationIndex | None = None, clock: dict | None = None
) -> dict:
    stamp = _file_stamp(path)
    if index and stamp:
        from openbench.data._station_header import fast_station_header

        measured = index.lookup(path, stamp) or fast_station_header(path)
        if measured is not None and stamp == _file_stamp(path):
            metadata, coverage = measured
            snapshots[path] = _StationFile(stamp, metadata, coverage)
            return coverage
    info = _read_time_info(path, station=True, clock=clock)
    coverage = _summarize_time_coverage([info], _filename_time_values([path]), True, "Single")
    if stamp and "station" in info and stamp == _file_stamp(path):
        snapshots[path] = _StationFile(stamp, info["station"], coverage)
    return coverage


def _select_time_sample_files(files: list[Path], *, limit: int = 12) -> list[Path]:
    if len(files) <= limit:
        return files
    ordered = sorted(files, key=_filename_time_sort_key)
    return [ordered[index] for index in _time_sample_indexes(len(ordered), limit)]


def _time_sample_indexes(size: int, limit: int) -> list[int]:
    if size <= limit:
        return list(range(size))
    indexes = [round(index * (size - 1) / (limit - 1)) for index in range(limit)]
    # Preserve the middle probe when widening an even-sized sample.
    if limit >= 3:
        indexes[limit // 2] = size // 2
    return indexes


def _filename_time_sort_key(file_path: Path) -> tuple[tuple[int, int, int], str]:
    dates = most_specific_date_matches(file_path.stem)
    if not dates:
        return (9999, 12, 31), file_path.name
    year, month, day = dates[0].group("year", "month", "day")
    return (int(year), int(month or 1), int(day or 1)), file_path.name


def filename_coverage(
    files: list[Path], grouping: str, *, years: tuple[int, int] | None = None
) -> tuple[list[str], list[str]]:
    """Compact dated file inventory, independent of the sampled NetCDF clock."""
    if grouping not in {"Year", "Month", "Day"}:
        return [], []
    keys = set()
    for path in files:
        match = filename_split_match(path.stem)
        if not match or (grouping != "Year" and not match.group("month")):
            return [], []
        year = int(match.group("year"))
        if years and not years[0] <= year <= years[1]:
            continue
        if grouping == "Year":
            keys.add(year)
        elif grouping == "Month":
            keys.add(year * 12 + int(match.group("month")) - 1)
        else:
            if not match.group("day"):
                return [], []
            try:
                keys.add(datetime(year, int(match.group("month")), int(match.group("day"))).toordinal())
            except ValueError:
                return [], []
    if not keys:
        return [], []

    def label(value):
        if grouping == "Year":
            return str(value)
        if grouping == "Month":
            return f"{value // 12:04d}-{value % 12 + 1:02d}"
        return datetime.fromordinal(value).date().isoformat()

    def span(first, last):
        return label(first) if first == last else f"{label(first)}..{label(last)}"

    periods, gaps = [], []
    ordered = sorted(keys)
    first = last = ordered[0]
    if years and grouping != "Day":
        lower = years[0] * 12 if grouping == "Month" else years[0]
        if lower < first:
            gaps.append(span(lower, first - 1))
    for key in ordered[1:]:
        if key > last + 1:
            periods.append(span(first, last))
            gaps.append(span(last + 1, key - 1))
            first = key
        last = key
    periods.append(span(first, last))
    if years and grouping != "Day":
        upper = years[1] * 12 + 11 if grouping == "Month" else years[1]
        if upper > last:
            gaps.append(span(last + 1, upper))
    return periods, gaps


def _filename_time_values(files: list[Path]) -> list[datetime]:
    values = []
    for file_path in files:
        stem = nc_stem(file_path)
        for match in most_specific_date_matches(stem):
            year = int(match.group("year"))
            month = int(match.group("month") or 1)
            day = int(match.group("day") or 1)
            try:
                values.append(
                    datetime(year, month, day, *(int(match.group(part) or 0) for part in ("hour", "minute", "second")))
                )
            except ValueError:
                # Never coerce non-Gregorian dates into a different day. Use the decoded clock.
                return []
    return values


def _expand_filename_time_end(
    end: datetime,
    *,
    median_size: int,
    units: list[str],
    data_groupby: str | None,
) -> datetime:
    if data_groupby != "Year" or not 10 <= median_size <= 13:
        return end
    if not any("month" in str(unit).lower() for unit in units):
        return end
    return _add_months(end, median_size - 1)


def _add_months(value: datetime, months: int) -> datetime:
    month_index = value.month - 1 + months
    year = value.year + month_index // 12
    month = month_index % 12 + 1
    return value.replace(year=year, month=month)


def _files_for_filename_pattern(nc_dir: Path, prefix: str, suffix: str) -> list[Path]:
    return _stream_files(nc_dir).get((prefix, suffix), [])


def _stream_files(directory: Path) -> dict[tuple[str, str], list[Path]]:
    """Group each filename once even when many variables share a history stream."""
    cache = _SCAN_CACHE.get()
    key = ("stream_files", directory)
    if cache is not None and key in cache:
        return cache[key]
    groups: dict[tuple[str, str], list[Path]] = {}
    for path in _glob_nc(directory):
        groups.setdefault(_filename_pattern_for_file(path), []).append(path)
    if cache is not None:
        cache[key] = groups
    return groups


def _has_multiple_no_date_files(nc_dir: Path) -> bool:
    files = _glob_nc(nc_dir)
    if len(files) <= 1:
        return False
    return not any(most_specific_date_matches(file_path.stem) for file_path in files)


def _common_stem_affixes(files: list[Path]) -> tuple[str, str]:
    """Return the longest common prefix/suffix of NC stems."""
    stems = [file_path.stem for file_path in files]
    if not stems:
        return "", ""
    if len(stems) == 1:
        return stems[0], ""
    import os.path as _os_path

    prefix = _os_path.commonprefix(stems)
    suffix = _os_path.commonprefix([stem[::-1] for stem in stems])[::-1]
    if len(prefix) + len(suffix) >= max(len(stem) for stem in stems):
        suffix = ""
    return prefix, suffix


def _stream_metadata_known(primary: dict, header: dict, grouping: str) -> bool:
    """Never inherit case defaults when a different stream cannot be classified."""
    if primary.get("detected_grid_res") and header.get("detected_data_type") == "grid":
        if header.get("detected_grid_res") is None:
            return False
    if any("sampled_tim_res" in item and not item["sampled_tim_res"] for item in (primary, header)):
        return False
    if primary.get("time_size") != header.get("time_size"):
        # A partial year can start with valid monthly spacing without covering
        # the same months as the other stream.
        if grouping == "Year" and primary.get("sampled_tim_res") == header.get("sampled_tim_res") == "Month":
            return False
        return all(_tim_res_from_time_info(item, data_groupby=grouping) for item in (primary, header))
    return True


def _model_profile(model: str):
    try:
        from openbench.data.registry.manager import get_registry

        return get_registry().get_model(model)
    except Exception:
        return None


def _filter_routing_fields(model, files, metadata, fields, selected):
    """Discard interpolated river fields before matching primary names or aliases."""
    from openbench.util.names import canonical_variable_name

    profile = _model_profile(model)
    if not profile:
        return metadata, False
    routing = {
        variable.casefold(): {name.casefold() for name in (*_mapping_candidate_varnames(mapping), variable)}
        for variable, mapping in profile.variables.items()
        if routing_variable(model, mapping)
    }
    excluded = set()
    for name in set().union(*routing.values()):
        paths = fields.get(name, files if len(files) == 1 else [])
        if not paths:
            continue
        native = [path for path in paths if is_routing_prefix(path.name)]
        if not native:
            fields.pop(name, None)
            excluded.add(name)
        elif name in fields:
            fields[name] = native
    visible = [item for item in metadata if item["name"].casefold() not in excluded]
    present = {item["name"].casefold() for item in visible}
    missing = any(
        names.isdisjoint(present)
        for item in selected
        if (names := routing.get(canonical_variable_name(item).casefold()))
    )
    return visible, missing


def _matching_streams(
    files: list[Path], mapping, variable_name: str, fields: dict[str, list[Path]], *, routing: bool
) -> tuple[list[Path], str]:
    if routing:
        # A primary name in CaMa and its alias in UnitCat are two different simulations.
        matches = {}
        for name in [*_mapping_candidate_varnames(mapping), variable_name]:
            for path in fields.get(name.casefold(), ()):
                matches.setdefault(path, name)
        if matches:
            return list(matches), next(iter(matches.values()))
        if any(is_colm_history(path.stem) for path in files):
            return [], ""
    if matched := _match_profile_variable_file(files, mapping):
        return [matched[0]], matched[1]
    # CLM history files identify the stream, not its variables.
    for candidate in [*_mapping_candidate_varnames(mapping), variable_name]:
        if paths := fields.get(candidate.casefold()):
            return paths, candidate
    return [], ""


def _compute_streams(files: list[Path], mapping, fields: dict[str, list[Path]]) -> set[Path]:
    paths: set[Path] = set()
    for dep in compute_dependency_names(mapping.compute):
        paths.update(fields.get(dep.casefold()) or [p for p in files if _stem_contains_var_token(p.stem, dep)])
    return paths


def _mapping_has_binding(mapping) -> bool:
    """Return True when a profile variable mapping defines a real field, fallback, or expression."""
    return bool(
        mapping is not None
        and (
            _primary_mapping_varname(mapping)
            or getattr(mapping, "fallbacks", None)
            or getattr(mapping, "compute", None)
        )
    )


def _requested_streams(
    nc_dir: Path, model: str, variables: Sequence[str], fields: dict[str, list[Path]] | None = None
) -> set[Path]:
    """Find the streams that must be checked before init writes a configuration."""
    from openbench.util.names import canonical_variable_name, get_mapping_value_case_insensitive

    files = _stream_representatives(nc_dir)
    profile = _model_profile(model)
    if not profile or len(files) < 2:
        return set()
    requested: set[Path] = set()
    fields = fields or {}
    for variable in variables:
        name = canonical_variable_name(variable)
        mapping = get_mapping_value_case_insensitive(profile.variables, name)
        if not _mapping_has_binding(mapping):
            continue
        routing = routing_variable(model, mapping)
        if (
            not routing
            and getattr(mapping, "compute", None)
            and _compute_dependencies_span_file_patterns(files, mapping)
        ):
            requested.update(_compute_streams(files, mapping, fields))
        else:
            if not fields and routing:
                requested.update(path for path in files if is_routing_prefix(path.name))
                continue
            paths, _ = _matching_streams(files, mapping, name, fields, routing=routing)
            requested.update(paths)
    return requested


@dataclass
class _StreamBindings:
    overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    unverified: bool = False
    grid_mismatch: bool = False
    ambiguous_routing: bool = False


def _infer_variable_file_overrides(
    nc_dir: Path,
    *,
    model: str,
    fields: dict[str, list[Path]],
    selected: Sequence[str],
    default_grid_res: float | None,
    default_tim_res: str | None = None,
    default_data_type: str | None = None,
    default_data_groupby: str | None = None,
) -> _StreamBindings:
    from openbench.util.names import canonical_variable_name

    result = _StreamBindings()
    if not model or model == "UNRESOLVED":
        return result
    representatives = _stream_representatives(nc_dir)
    if len(representatives) < 2:
        return result
    quick = _quick_scan()
    # All files in a bucket have the same prefix and suffix. Comparing every
    # date against every model variable makes work grow with the time span.
    files = representatives
    profile = _model_profile(model)
    if not profile:
        return result

    requested = {canonical_variable_name(name).casefold() for name in selected}
    cache = _SCAN_CACHE.get() or {}
    incomplete = quick and any(not cache.get(("header", path)) for path in representatives)
    overrides = result.overrides
    stream_overrides: dict[Path, dict[str, Any]] = {}
    for variable_name, mapping in profile.variables.items():
        if not _mapping_has_binding(mapping):
            continue
        needed = variable_name.casefold() in requested
        routing = routing_variable(model, mapping)
        if (
            not routing
            and getattr(mapping, "compute", None)
            and _compute_dependencies_span_file_patterns(files, mapping)
        ):
            overrides[variable_name] = {"prefix": "", "suffix": ""}
            if needed:
                # A single expression cannot combine inputs on different grids.
                # Compare only its operands, not unrelated selected variables.
                grids = {
                    cache.get(("header", path), {}).get("detected_grid_res")
                    for path in _compute_streams(files, mapping, fields)
                }
                grids.discard(None)
                if len(grids) > 1:
                    result.grid_mismatch = True
                elif grids and default_grid_res not in grids:
                    overrides[variable_name]["grid_res"] = grids.pop()
            continue
        paths, candidate = _matching_streams(files, mapping, variable_name, fields, routing=routing)
        if len(paths) > 1 and routing and (needed or not requested) and all(is_routing_prefix(p.name) for p in paths):
            result.ambiguous_routing = True
            continue
        if len(paths) != 1:
            if (paths and (needed or not requested)) or (
                needed and incomplete and not getattr(mapping, "compute", None)
            ):
                result.unverified = True
            continue
        file_path = paths[0]
        prefix, suffix = _filename_pattern_for_file(file_path)
        override: dict[str, Any] = {"prefix": prefix}
        if suffix:
            override["suffix"] = suffix

        # Filename matches remain useful even outside the header sample.
        actual_var = None
        header = cache.get(("header", file_path))
        if not quick or header:
            actual_var = _matching_data_var(file_path, candidate)
        if actual_var and not getattr(mapping, "compute", None):
            primary = _primary_mapping_varname(mapping)
            # Keep simple aliases explicit. Let the adapter resolve unit-changing fallbacks.
            needs_conversion = any(
                fb.varname.casefold() == actual_var.casefold() and (fb.convert or fb.varunit != mapping.varunit)
                for fb in getattr(mapping, "fallbacks", None) or ()
            )
            if actual_var != primary and not needs_conversion:
                override["varname"] = actual_var

        # History streams often contain dozens of variables. Infer their
        # shared grid and timing only once per representative.
        if file_path in stream_overrides:
            override.update(stream_overrides[file_path])
            overrides[variable_name] = _ordered_variable_override(override)
            continue
        if quick:
            # A representative carries the date pattern of its stream. Use the
            # cached coordinate samples and header without reopening the file.
            bucket_groupby, _ = _infer_file_grouping_for_files([file_path])
            time_info = header or {}
            grid_res = time_info.get("detected_grid_res")
            file_data_type = time_info.get("detected_data_type")
        else:
            details = _stream_header(file_path)
            grid_res = details.get("detected_grid_res")
            file_data_type = details.get("detected_data_type")
            bucket_files = _files_for_filename_pattern(nc_dir, prefix, suffix) or [file_path]
            bucket_groupby, _ = _infer_file_grouping_for_files(bucket_files)
            time_info = _time_info_from_file(file_path)
            if not time_info.get("has_time"):
                time_info = next(
                    (
                        info
                        for path in _select_time_sample_files(bucket_files)
                        if (info := _time_info_from_file(path)).get("has_time")
                    ),
                    {},
                )
        if grid_res is not None and (default_grid_res is None or abs(float(grid_res) - float(default_grid_res)) > 1e-6):
            override["grid_res"] = grid_res
        if file_data_type and default_data_type and file_data_type != default_data_type:
            override["data_type"] = file_data_type
        if bucket_groupby and default_data_groupby and bucket_groupby != default_data_groupby:
            override["data_groupby"] = bucket_groupby
        bucket_tim_res = _tim_res_from_time_info(time_info, data_groupby=bucket_groupby or default_data_groupby)
        if bucket_tim_res and default_tim_res and bucket_tim_res != default_tim_res:
            override["tim_res"] = bucket_tim_res

        stream_overrides[file_path] = {key: value for key, value in override.items() if key != "varname"}
        overrides[variable_name] = _ordered_variable_override(override)
    return result


def _infer_file_grouping_for_files(
    files: list[Path], *, include_range_grouping: bool = False
) -> tuple[str, list[int] | None]:
    """Derive the finest date token and year bounds in one pass."""
    precision = 0
    years = []
    for file_path in files:
        stem = file_path.stem
        split = filename_split_match(stem)
        matches = (split,) if split is not None else most_specific_date_matches(stem)
        for match in matches:
            if is_year_range_endpoint(stem, match):
                # Preserve legacy case grouping without treating experiment
                # ranges as data coverage or stream dates.
                if include_range_grouping:
                    precision = max(precision, 1)
                continue
            precision = max(precision, 3 if match.group("day") else 2 if match.group("month") else 1)
            years.append(int(match.group("year")))
    return ("Single", "Year", "Month", "Day")[precision], [min(years), max(years)] if years else None


def _tim_res_from_time_info(info: dict, *, data_groupby: str | None) -> str | None:
    """Best-effort tim_res inference from a single file's time metadata."""
    if not info or not info.get("has_time"):
        return None
    if "sampled_tim_res" in info:
        return info["sampled_tim_res"]
    units = " ".join(
        [
            info.get("time_units") or "",
            info.get("raw_time_units") or "",
        ]
    ).lower()
    raw_step = info.get("raw_time_step")
    if "hour" in units and raw_step:
        int(round(float(raw_step)))
        if abs(float(raw_step) - 1) < 0.2:
            return "Hour"
        if abs(float(raw_step) - 3) < 0.5:
            return "3Hour"
        if abs(float(raw_step) - 6) < 1.0:
            return "6Hour"
        if abs(float(raw_step) - 24) < 2.0:
            return "Day"
    if "day" in units and raw_step:
        if abs(float(raw_step) - 1) < 0.2:
            return "Day"
        if abs(float(raw_step) - 8) < 1.0:
            return "8Day"
        if 28 <= float(raw_step) <= 32:
            return "Month"
    if "month" in units:
        return "Month"
    coverage = {
        "file_time_counts": [info["time_size"]] if info.get("time_size") is not None else [],
        "time_units": [info.get("time_units")] if info.get("time_units") else [],
        "raw_time_units": [info.get("raw_time_units")] if info.get("raw_time_units") else [],
        "raw_time_steps": [info["raw_time_step"]] if info.get("raw_time_step") is not None else [],
    }
    return _infer_tim_res_from_time_shape(coverage, data_groupby=data_groupby or "Year")


def _filename_pattern_for_file(file_path: Path) -> tuple[str, str]:
    stem = nc_stem(file_path)
    date_match = filename_split_match(stem)
    if not date_match:
        return stem, ""
    return stem[: date_match.start("token")], stem[date_match.end("token") :]


def _compute_dependencies_span_file_patterns(files: list[Path], mapping) -> bool:
    deps = compute_dependency_names(getattr(mapping, "compute", ""))
    if len(deps) < 2:
        return False
    patterns: set[tuple[str, str]] = set()
    for dep in deps:
        matched = [path for path in files if _stem_contains_var_token(path.stem, dep)]
        if not matched:
            return True
        patterns.update(_filename_pattern_for_file(path) for path in matched)
    return len(patterns) > 1


def _match_profile_variable_file(files: list[Path], mapping) -> tuple[Path, str] | None:
    candidates = _mapping_candidate_varnames(mapping)
    if not candidates:
        return None
    for candidate in candidates:
        for file_path in files:
            if _stem_contains_var_token(file_path.stem, candidate):
                return file_path, candidate
    return None


def _mapping_candidate_varnames(mapping) -> list[str]:
    candidates: list[str] = []
    varname = getattr(mapping, "varname", None)
    if isinstance(varname, str):
        if varname:
            candidates.append(varname)
    elif varname:
        candidates.extend(str(item) for item in varname if item)

    for fallback in getattr(mapping, "fallbacks", None) or []:
        fallback_name = getattr(fallback, "varname", None)
        if fallback_name:
            candidates.append(str(fallback_name))

    compute = getattr(mapping, "compute", None)
    if compute:
        candidates.extend(compute_dependency_names(compute))

    seen: set[str] = set()
    unique = []
    for candidate in candidates:
        key = candidate.lower()
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def _primary_mapping_varname(mapping) -> str | None:
    varname = getattr(mapping, "varname", None)
    if isinstance(varname, str):
        return varname or None
    if varname:
        for item in varname:
            if item:
                return str(item)
    return None


def _stem_contains_var_token(stem: str, candidate: str) -> bool:
    pattern = rf"(^|[^A-Za-z0-9]){re.escape(candidate)}(?=[^A-Za-z0-9]|$)"
    return re.search(pattern, stem, flags=re.IGNORECASE) is not None


def _matching_data_var(file_path: Path, candidate: str) -> str | None:
    data_vars = _data_vars_from_file(file_path)
    for name in data_vars:
        if name == candidate:
            return name
    candidate_lower = candidate.lower()
    for name in data_vars:
        if name.lower() == candidate_lower:
            return name
    return data_vars[0] if len(data_vars) == 1 else None


def _data_vars_from_file(file_path: Path) -> list[str]:
    return [item["name"] for item in _data_var_metadata_from_file(file_path)]


def _sample_grid_cadence(coord, size: int, header: dict, file_path: Path) -> str | None:
    """Read two or three adjacent CF dates, leaving at least one value unread."""
    import netCDF4
    import numpy as np

    try:
        units = str(getattr(coord, "units", ""))
        values = np.ma.asarray(coord[0 : min(3, size - 1)])
        if np.ma.is_masked(values) or not np.all(np.isfinite(values)):
            return None
        if units.lower().startswith(("month", "calendar month")):
            # Annual TE MYYYY exports use 0, 3, ..., 33 for the twelve months.
            annual = re.search(r"(?:^|[^a-zA-Z0-9])M(\d{4})(?:[^a-zA-Z0-9]|$)", file_path.stem)
            if (
                size == 12
                and annual
                and re.search(rf"since\s+{annual[1]}-01-01\b", units, re.I)
                and np.allclose(values, [0, 3, 6])
            ):
                return "Month"
            return "Month" if np.allclose(np.diff(values), 1) else None
        relative = units.strip().lower().rstrip("s") in {"second", "minute", "hour", "day"}
        if relative:
            # Relative units have no epoch. Only elapsed differences are meaningful.
            units = units.strip() + " since 2000-01-01"
        dates = netCDF4.num2date(values, units=units, calendar=getattr(coord, "calendar", "standard"))
        if not relative:
            header["sampled_timestamp"] = dates[0].isoformat()
        return _uniform_cadence(dates)
    except (OSError, RuntimeError, TypeError, ValueError, IndexError, OverflowError):
        return None


def _uniform_cadence(dates):
    resolutions = {
        _infer_tim_res_from_time_coverage({"time_count": 2, "time_span_seconds": (b - a).total_seconds()})
        for a, b in zip(dates, dates[1:])
    }
    return resolutions.pop() if len(resolutions) == 1 else None


def _wrf_clock(nc, header, *, quick=False):
    from openbench.data.wrf import is_cwrf, read_wrf_time

    # The one-dimensional diagnostic clock is omitted from gridded variable previews.
    header["wrf_model"] = "CWRF" if is_cwrf(nc.variables) else "WRF"
    size = nc.dimensions["Time"].size
    raw = read_wrf_time(nc, range(min(size, 3)) if quick else None)
    if raw is None:
        return None
    dates = raw.astype("datetime64[us]").tolist()
    header.update(has_time=True, time_size=size, sampled_timestamp=dates[0].isoformat())
    if size > 1:
        header["sampled_tim_res"] = _uniform_cadence(dates)
    return dict(
        has_time=True,
        time_size=size,
        readable=True,
        valid_count=len(dates),
        bounds=(min(dates), max(dates)),
        months={d.month for d in dates},
        calendar="standard",
    )


def _has_time_axis(nc) -> bool:
    return any(
        name.lower() in {"time", "t"}
        and dim.size > 0
        and name in nc.variables
        and nc.variables[name].dimensions == (name,)
        for name, dim in nc.dimensions.items()
    )


def _quick_header(file_path: Path, *, sample_spacing: bool = False) -> dict:
    """Reuse discovery probes, including grid spacing for sampled streams."""
    cache = _SCAN_CACHE.get()
    if cache is None:
        cache = {}
    key = ("header", file_path)
    if key in cache:
        header = cache[key]
        # Absent means not yet sampled. A cached None means the sample was inconclusive.
        if not sample_spacing or header.get("detected_data_type") != "grid" or "detected_grid_res" in header:
            return header
    try:
        # Detailed scans also populate time/layout state. CLM probes depend on sibling files.
        clm = file_path.stem.lower().startswith("mergetime") or ".clm2.h0." in file_path.name
        stamp = _file_stamp(file_path) if _quick_scan() and not cache.get("sample_files") and not clm else None
        if stamp is not None:
            result = deepcopy(_cached_preview(file_path.absolute(), sample_spacing, stamp))
        else:
            result = _read_quick_header(file_path, sample_spacing, cache)
    except (OSError, RuntimeError, TypeError, ValueError, IndexError, AttributeError):
        result = dict(cache[key], detected_grid_res=None) if key in cache else {}
    cache[key] = result
    return result


@lru_cache(maxsize=128)
def _cached_preview(path, sample_spacing, stamp):
    from openbench.data._preview_cache import cached_preview

    kind = "sim-spacing" if sample_spacing else "sim-header"
    return cached_preview(path, stamp, kind, lambda: _read_quick_header(path, sample_spacing, {}))


def _read_quick_header(file_path, sample_spacing, cache):
    import netCDF4

    from openbench.data.coordinates import LAT_NAMES, LON_NAMES, STN_DIM_NAMES

    with open_nc_header(netCDF4.Dataset, str(file_path), "r") as nc:
        dims = {name.lower(): dim.size for name, dim in nc.dimensions.items()}
        spatial = any(dims.get(name.lower(), 0) > 1 for name in (*LAT_NAMES, *LON_NAMES))
        unstructured = any(dims.get(name, 0) > 1 for name in ("grid_index", "grid_cell", "cell", "ncol"))
        geometry = scan_geometry(nc)
        if STN_DIM_NAMES.intersection(dims):
            data_type = "stn"
        elif spatial or unstructured or geometry:
            data_type = "grid"
        elif "time" in dims or "t" in dims:
            data_type = "stn"
        else:
            data_type = None
        time_var = nc.variables.get("time")
        has_time_bounds = bool(
            time_var is not None
            and (
                (getattr(time_var, "bounds", None) or "") in nc.variables
                or "time_bnds" in nc.variables
                or "time_bounds" in nc.variables
            )
        )
        result = {
            "all_data_vars": _data_var_metadata(nc),
            "detected_data_type": data_type,
            "time_size": dims.get("time", dims.get("t", 0)),
            "has_time": _has_time_axis(nc),
            "has_time_bounds": has_time_bounds,
            "station_id": getattr(nc, "station_id", None) or getattr(nc, "site_id", None),
        }
        if geometry and data_type == "grid":
            result.update(geometry=geometry, nc_source=getattr(nc, "source", ""))
            if geometry == "indexed":
                result["title"] = getattr(nc, "TITLE", "")
        elif data_type == "grid":
            result["nc_source"] = getattr(nc, "source", "")
        from openbench.data.colm_unstructured import is_elmindex_dataset

        if is_elmindex_dataset(nc):
            result["elmindex"] = True
        if cache.get("sample_files"):
            data_type = result["detected_data_type"] = detect_open_data_type(nc)
            if data_type == "stn":
                _inspect_sample_coordinates([nc], file_path.parent, [file_path], result)
            else:
                from openbench.data._grid_time import grid_time_info

                _read_stream_layout(nc, file_path, result)
                cache["time", file_path] = (
                    _wrf_clock(nc, result) if "south_north" in dims and "Time" in nc.dimensions else grid_time_info(nc)
                )
        elif sample_spacing and data_type == "grid":
            if geometry:
                result["detected_grid_res"] = None
            else:
                result["detected_grid_res"] = sample_grid_spacing(nc)
                result["lon_res"] = sample_grid_spacing(nc, LON_NAMES)
            if "south_north" in dims and "Time" in nc.dimensions:
                _wrf_clock(nc, result, quick=True)
            _clm_inventory(nc, file_path, result)
            size = result["time_size"]
            if size >= 3 and "clm_inventory" not in result:
                # Legacy outputs without a CF time coordinate keep their
                # shape-based inference. An unrecognised CF step is unsafe.
                for name, coord in nc.variables.items():
                    if (
                        name.lower() in {"time", "t"}
                        and coord.dimensions == (name,)
                        and nc.dimensions[name].size == size
                        and getattr(coord, "units", "")
                    ):
                        result["sampled_tim_res"] = _sample_grid_cadence(coord, size, result, file_path)
                        break
    return result


def _stream_representatives(directory: Path) -> list[Path]:
    cache = _SCAN_CACHE.get()
    key = ("streams", directory)
    if cache is not None and key in cache:
        return cache[key]
    result = []
    for paths in _stream_files(directory).values():
        # A quick probe may skip an unreadable first file.
        sample = paths[0]
        if cache and cache.get("quick"):
            sample = next((path for path in paths if cache.get(("header", path))), sample)
        result.append(sample)
    if cache is not None:
        cache[key] = result
    return result


def _data_var_metadata(nc) -> list[dict[str, Any]]:
    skip_vars = {
        "Times",
        "XTIME",
        "XLAT",
        "XLONG",
        "time_bnds",
        "time_bounds",
        "lat_bnds",
        "lon_bnds",
        "lat_bounds",
        "lon_bounds",
        "crs",
        "spatial_ref",
        "geolat_t",
        "geolon_t",
        "geolat",
        "geolon",
    }
    known_coord_var_names = {
        "clat",
        "clon",
        "vlat",
        "vlon",
        "latvertex",
        "lonvertex",
        "nodeid",
        "indextovertexid",
        "bdymaskvertex",
        "bdymaskedge",
        "latedge",
        "lonedge",
        "elat",
        "elon",
        "lat",
        "latitude",
        "lon",
        "longitude",
        "x",
        "y",
        "z",
        "depth",
        "level",
        "elev",
        "elevation",
        "altitude",
        "alt",
        "height",
        "station",
        "station_id",
        "station_name",
        "site",
        "site_id",
        "site_name",
        "id",
        "time",
        "t",
        "geolat_t",
        "geolon_t",
        "geolat",
        "geolon",
        "grid_index",
        "elmindex",
    }
    coord_names = set(nc.dimensions.keys())
    metadata: list[dict[str, Any]] = []
    ids = native_id_fields(nc)
    for name in nc.variables:
        if name in skip_vars or name in coord_names or name.lower() in known_coord_var_names:
            continue
        var = nc.variables[name]
        if (
            not var.dimensions
            or is_native_identifier(name, var.dimensions)
            or (name == "order" and var.dimensions == ("feature_id",))
            or (name in {"valid", "cellID"} and mesh_location(var.dimensions))
        ):
            continue
        unit = getattr(var, "units", getattr(var, "unit", ""))
        unit = str(unit).replace(".", " ").strip() if unit else ""
        metadata.append(
            {
                "name": name,
                "unit": unit,
                "dims": list(native_field_dims(nc.variables, name)),
                **({"id_vars": ids[name]} if name in ids else {}),
                "long_name": getattr(var, "long_name", ""),
                "standard_name": getattr(var, "standard_name", ""),
                **({"cell_methods": methods} if (methods := getattr(var, "cell_methods", "")) else {}),
            }
        )
    return metadata


def _data_var_metadata_from_file(file_path: Path) -> list[dict[str, Any]]:
    if _quick_scan():
        return _quick_header(file_path).get("all_data_vars", [])
    return _stream_header(file_path).get("all_data_vars", [])


def _read_stream_layout(nc, file_path, details):
    from openbench.data.colm_unstructured import is_elmindex_dataset

    details["calendar"] = getattr(nc.variables.get("time"), "calendar", "standard")
    details["nc_source"] = getattr(nc, "source", "")
    if is_elmindex_dataset(nc):
        details["elmindex"] = True
    details["grid_shape"] = tuple(
        (dim, axis.size)
        for dim, axis in sorted(nc.dimensions.items())
        if dim in LAT_NAMES or dim in LON_NAMES or mesh_location((dim,)) or dim == "element"
    )
    axes: dict[str, bytes] = {}
    details["detected_grid_res"] = _grid_res_from_dataset(nc, axes)
    details["grid_axes"] = axes
    geometry = scan_geometry(nc)
    if geometry:
        details.update(geometry=geometry, detected_grid_res=None)
    else:
        details["lon_res"] = sample_grid_spacing(nc, LON_NAMES)
    _clm_inventory(nc, file_path, details)


def _stream_header(file_path: Path) -> dict:
    """Keep variables, layout and spacing together for each detailed stream probe."""
    import netCDF4

    cache = _SCAN_CACHE.get()
    key = ("stream_header", file_path)
    if cache is not None and key in cache:
        return cache[key]
    if cache and cache.get("sample_files"):
        details = _quick_header(file_path, sample_spacing=True)
        cache[key] = details
        return details
    details: dict[str, Any] = {}
    try:
        with open_nc_header(netCDF4.Dataset, str(file_path), "r") as nc:
            details["all_data_vars"] = _data_var_metadata(nc)
            details["detected_data_type"] = detect_open_data_type(nc)
            details["has_time"] = _has_time_axis(nc)
            details["station_id"] = getattr(nc, "station_id", None) or getattr(nc, "site_id", None)
            _read_stream_layout(nc, file_path, details)
            if "south_north" in nc.dimensions and "Time" in nc.dimensions:
                clock = _wrf_clock(nc, details)
                if cache is not None:
                    cache["time", file_path] = clock
    except (OSError, RuntimeError, TypeError, ValueError, IndexError) as exc:
        # A bad coordinate should not hide variables that were readable.
        logger.debug("Incomplete stream header for %s: %s", file_path, exc)
    if cache is not None:
        cache[key] = details
    return details


def _per_bucket_variable_metadata(
    metadata_dir: Path,
    *,
    info: dict,
    station_layout: str | None,
    preferred: set[Path],
) -> tuple[list[dict[str, Any]], dict[str, list[Path]]]:
    """Collect variable metadata across distinct prefix/suffix buckets.

    A directory with one file per variable (e.g. CTSM ``*.h0.QFLX.nc``,
    ``*.h0.QSOIL.nc``) cannot be summarised by inspecting the alphabetically
    first file. Group files by their non-date stem, sample one file per group,
    and union the resulting variable lists so model inference and
    register-model see the full set.
    """
    base_metadata = list(info.get("all_data_vars", []))
    if station_layout:
        return base_metadata, {}

    representatives = _stream_representatives(metadata_dir)
    if len(representatives) <= 1:
        return base_metadata, {}
    if selected := info.get("bound_streams"):
        representatives = [p for p in representatives if p in selected]
    fields: dict[str, list[Path]] = {}
    quick = _quick_scan()
    if quick:
        for entry in base_metadata:
            fields.setdefault(entry["name"].casefold(), []).append(info["_sample"])
        cache = _SCAN_CACHE.get() or {}
        remaining = _QUICK_HEADER_LIMIT - info["_probes"]
        representatives = [
            path for path in representatives if path != info.get("_sample") and cache.get(("header", path)) != {}
        ]
        if preferred and len(representatives) > remaining:
            representatives.sort(key=lambda path: path not in preferred)
        representatives = representatives[:remaining]

    seen: dict[str, dict[str, Any]] = {item["name"]: dict(item) for item in base_metadata}
    progress = (_SCAN_CACHE.get() or {}).get("progress")
    for index, representative in enumerate(representatives, 1):
        if progress:
            progress(f"Inspecting streams {index}/{len(representatives)} in {metadata_dir.name}")
        if not quick and not _stream_header(representative).get("all_data_vars"):
            logger.warning("Cannot inspect stream header %s", representative)
            info["unreadable_streams"] = True
            paths = _stream_files(metadata_dir)[_filename_pattern_for_file(representative)]
            # Keep the original diagnostic while recovering bindings from the same stream.
            for candidate in _select_time_sample_files(paths[1:]):
                if _stream_header(candidate).get("all_data_vars"):
                    representative = candidate
                    representatives[index - 1] = candidate
                    break
        entries = (
            _quick_header(representative, sample_spacing=True).get("all_data_vars", [])
            if quick
            else _data_var_metadata_from_file(representative)
        )
        for entry in entries:
            fields.setdefault(entry["name"].casefold(), []).append(representative)
            seen.setdefault(entry["name"], entry)
    return list(seen.values()), fields


def _grid_res_from_dataset(nc, axes: dict[str, bytes] | None = None) -> float | None:
    import numpy as np

    spacing = None
    for name in (*LAT_NAMES, *LON_NAMES, "geolat", "geolon", "geolat_t", "geolon_t"):
        var = nc.variables.get(name)
        if var is None:
            continue
        if var.dimensions == (name,):
            raw = var[:]
        elif axes is not None and mesh_location(var.dimensions) and var.size:
            # A few paired centres can reveal cell reordering, never axis spacing.
            raw = var[_time_sample_indexes(var.size, 9)]
        elif axes is not None and len(var.dimensions) == 2 and all(var.shape):
            # Orthogonal indexing reads at most nine cells from a curvilinear grid.
            rows, cols = (_time_sample_indexes(size, 3) for size in var.shape)
            raw = var[rows, cols]
        else:
            continue
        values = np.ma.asarray(raw, dtype=float).filled(np.nan)
        if axes is not None:
            # Normalize coordinate storage precision without keeping arrays in the cache.
            axes[name] = blake2s(values.astype("f4").tobytes()).digest()
        if spacing is not None or name not in LAT_NAMES or var.dimensions != (name,) or values.size < 2:
            continue
        diffs = np.diff(values)
        diffs = diffs[np.isfinite(diffs)]
        if diffs.size:
            step = round(abs(float(np.median(diffs))), 4)
            if 0.001 < step < 10:
                spacing = step
    return spacing


def _ordered_variable_override(override: dict[str, Any]) -> dict[str, Any]:
    ordered: dict[str, Any] = {}
    for key in ("varname", "prefix", "suffix", "grid_res", "tim_res", "data_groupby"):
        if key in override:
            ordered[key] = override[key]
    for key, value in override.items():
        if key not in ordered:
            ordered[key] = value
    return ordered


def _median_positive_int(values: list[int]) -> int | None:
    positive = sorted(int(value) for value in values if int(value) > 0)
    if not positive:
        return None
    return positive[len(positive) // 2]


def _median_positive_float(values: list[float]) -> float | None:
    positive = sorted(float(value) for value in values if float(value) > 0)
    if not positive:
        return None
    return positive[len(positive) // 2]


def _time_info_from_file(file_path: Path) -> dict:
    """Share a small time summary across case, stream and override checks."""
    cache = _SCAN_CACHE.get()
    if cache is None:
        return _read_time_info(file_path)
    key = ("time", file_path)
    if key not in cache and cache.get("sample_files"):
        import netCDF4

        from openbench.data._grid_time import grid_time_info

        try:
            with open_nc_header(netCDF4.Dataset, str(file_path), "r") as nc:
                cache[key] = grid_time_info(nc)
        except (OSError, RuntimeError, ValueError):
            pass
    if cache.get(key) is None:
        cache[key] = _read_time_info(file_path)
    return cache[key]


def _read_time_info(file_path: Path, *, station: bool = False, clock: dict | None = None) -> dict:
    """Read the raw axis once and decode it in memory. Never retain an open dataset."""
    import xarray as xr

    try:
        with open_nc_dataset(xr.open_dataset, file_path, decode_times=False, decode_timedelta=False) as ds:
            if station and detect_open_data_type(ds, xarray=True) == "grid":
                from openbench.data._station_header import MixedStationLayout

                raise MixedStationLayout(
                    f"Found a grid among station files: {file_path}. "
                    "Scan separate case directories or retry with --deep."
                )
            # Decode in memory after reading the raw coordinate. Station discovery
            # validates CF metadata just like a standalone station scan.
            if "south_north" in ds.dims and "Time" in ds.dims:
                from openbench.data.wrf import normalize_clock

                ds = normalize_clock(ds)
            if "time" not in ds.variables:
                return {"readable": True, "has_time": False}
            ds["time"].load()
            try:
                decoded = xr.decode_cf(
                    ds if station else ds[["time"]],
                    decode_timedelta=False,
                    mask_and_scale=False,
                    concat_characters=False,
                )
            except (ValueError, TypeError, OverflowError, KeyError, IndexError) as exc:
                logger.debug("Using raw time metadata for %s: %s", file_path, exc)
                info = _time_summary(ds, None)
                units = info.get("time_units", "").strip().lower()
                if not station and "since" in units:
                    from openbench.data.time_utils import decode_nonstandard_time

                    # Keep legacy cadence inference only for clocks the runtime
                    # can actually decode (for example "calendar months since").
                    if info["calendar"] in {"standard", "proleptic_gregorian"}:
                        try:
                            legacy = decode_nonstandard_time(ds["time"], source_path=str(file_path))
                            if hasattr(legacy["time"], "dt") and not legacy["time"].isnull().any():
                                return _time_summary(ds, legacy["time"].values, grid=True)
                        except (ValueError, TypeError, OverflowError, IndexError):
                            pass
                    logger.warning("Cannot decode CF time in %s: %s", file_path, exc)
                    info["invalid_cf_clock"] = True
                return info
            if station:
                from openbench.data.station_scanner import station_clock, station_metadata

                decoded = station_clock(decoded, **(clock or {}))
            info = _time_summary(ds, decoded["time"].values, grid=not station)
            if not station and "since" in info["time_units"].lower() and info.get("valid_count") != info["time_size"]:
                logger.warning("Incomplete CF time coordinate in %s", file_path)
                info["invalid_cf_clock"] = True
            if station:
                info["station"] = station_metadata(decoded)
            return info
    except (OSError, RuntimeError, ValueError, OverflowError, IndexError) as exc:
        logger.debug("Cannot read time metadata from %s: %s", file_path, exc)
        return {"readable": False, "has_time": False}


def _time_summary(ds, decoded, *, grid=False) -> dict:
    import numpy as np

    from openbench.data._grid_time import raw_time_summary

    time_var = ds["time"]
    raw = np.asarray(time_var.values).reshape(-1)
    units = str(time_var.attrs.get("units", ""))
    info = raw_time_summary(raw, units, str(time_var.attrs.get("calendar", "standard")))
    if np.issubdtype(raw.dtype, np.number) and not units.strip():
        return info
    try:
        if decoded is None or np.issubdtype(decoded.dtype, np.number):
            return info
        if np.issubdtype(decoded.dtype, np.datetime64):
            # A multi-year hourly axis only needs two Python datetimes.
            valid = decoded[~np.isnat(decoded)]
            if valid.size:
                start, end = _datetime_values_from_time_values(np.array([valid.min(), valid.max()]))
                months = np.unique(valid.astype("datetime64[M]").astype("int64") % 12 + 1)
                info.update(valid_count=int(valid.size), bounds=(start, end), months=set(months.tolist()))
            return info
        if grid and decoded.size and getattr(decoded.flat[0], "calendar", None) in {"360_day", "all_leap", "julian"}:
            values = list(decoded.flat)
        else:
            values = _datetime_values_from_time_values(decoded)
    except (ValueError, TypeError, OverflowError, KeyError, IndexError):
        # Some valid model calendars have dates outside Python's date range.
        return info
    if values:
        info.update(valid_count=len(values), bounds=(min(values), max(values)), months={v.month for v in values})
    return info


def _datetime_values_from_time_values(raw_values) -> list[datetime]:
    import calendar

    import pandas as pd

    values = []
    for value in getattr(raw_values, "reshape", lambda *_: raw_values)(-1):
        if pd.isna(value):
            continue
        if all(hasattr(value, attr) for attr in ("year", "month", "day")):
            year, month = int(value.year), int(value.month)
            day = min(int(value.day), calendar.monthrange(year, month)[1])
            values.append(
                datetime(
                    year,
                    month,
                    day,
                    getattr(value, "hour", 0),
                    getattr(value, "minute", 0),
                    getattr(value, "second", 0),
                    getattr(value, "microsecond", 0),
                )
            )
        else:
            values.append(pd.Timestamp(value).to_pydatetime().replace(tzinfo=None))
    return values


def _format_time(value: datetime) -> str:
    return value.replace(microsecond=0).isoformat()


def _infer_tim_res(
    nc_dir: Path,
    *,
    info: dict,
    temporal_kind: str | None,
    time_coverage: dict,
    data_groupby: str,
) -> tuple[str | None, str]:
    if temporal_kind:
        return temporal_kind, "climatology"
    # One dated wrfout file can hold one snapshot at any interval.
    if info.get("prefix", "").startswith("wrfout_") and time_coverage.get("time_count") == 1:
        return None, "unknown"
    if "sampled_tim_res" in info:
        source = "filename" if info.get("filename_cadence") else "time"
        return info["sampled_tim_res"], source if info["sampled_tim_res"] else "unknown"
    if info.get("detected_tim_res"):
        return info["detected_tim_res"], "nc"

    if data_groupby != "Single":
        from_shape = _infer_tim_res_from_time_shape(time_coverage, data_groupby=data_groupby)
        if from_shape:
            return from_shape, "time"

    from_coverage = _infer_tim_res_from_time_coverage(time_coverage)
    if from_coverage:
        return from_coverage, "time"

    if data_groupby == "Single":
        from_shape = _infer_tim_res_from_time_shape(time_coverage, data_groupby=data_groupby)
        if from_shape:
            return from_shape, "time"

    from_filename = _infer_tim_res_from_filename(nc_dir)
    if from_filename:
        return from_filename, "filename"

    return None, "unknown"


def _infer_tim_res_from_time_coverage(time_coverage: dict) -> str | None:
    time_count = time_coverage.get("time_count")
    span_seconds = time_coverage.get("time_span_seconds")
    if not time_count or time_count <= 1 or span_seconds is None:
        return None

    step_seconds = span_seconds / max(time_count - 1, 1)
    if abs(step_seconds - 3600) < 600:
        return "Hour"
    if abs(step_seconds - 3 * 3600) < 1800:
        return "3Hour"
    if abs(step_seconds - 6 * 3600) < 3600:
        return "6Hour"
    if abs(step_seconds - 24 * 3600) < 7200:
        return "Day"
    if abs(step_seconds - 8 * 24 * 3600) < 24 * 3600:
        return "8Day"
    if 28 * 24 * 3600 <= step_seconds <= 32 * 24 * 3600:
        return "Month"
    if abs(step_seconds - 365 * 24 * 3600) < 30 * 24 * 3600:
        return "Year"
    return None


def _infer_tim_res_from_time_shape(time_coverage: dict, *, data_groupby: str) -> str | None:
    counts = [int(count) for count in time_coverage.get("file_time_counts", []) if int(count) > 0]
    count = sorted(counts)[len(counts) // 2] if counts else None
    units = " ".join(
        [
            *time_coverage.get("time_units", []),
            *time_coverage.get("raw_time_units", []),
        ]
    ).lower()
    raw_step = _median_positive_float(
        [float(step) for step in time_coverage.get("raw_time_steps", []) if float(step) > 0]
    )
    if "month" in units:
        if data_groupby == "Year" and count is not None and 10 <= count <= 13:
            return "Month"
        if raw_step is not None:
            rounded = int(round(raw_step))
            if abs(raw_step - 1) < 0.2:
                return "Month"
            if rounded > 1 and abs(raw_step - rounded) < 0.2:
                return f"{rounded}month"
        return "Month"
    if count is None:
        return None

    if data_groupby == "Year":
        if 10 <= count <= 13:
            return "Month"
        if 350 <= count <= 370:
            return "Day"
        if 8000 <= count <= 9000:
            return "Hour"
    if data_groupby == "Month":
        if 27 <= count <= 32:
            return "Day"
        if 650 <= count <= 750:
            return "Hour"
        if count == 1:
            return "Month"
    if data_groupby == "Day":
        if 20 <= count <= 25:
            return "Hour"
        if count == 1:
            return "Day"
    return None


def _infer_tim_res_from_filename(nc_dir: Path) -> str | None:
    """Match unambiguous frequency tokens; single-letter ``m/d/h`` are excluded
    because filename labels (config codes, experiment IDs) trigger them too
    aggressively. ``hr`` is kept because it is widely used as ``3hr/6hr``."""
    stems = [file_path.stem.lower() for file_path in _glob_nc(nc_dir)]
    for stem in stems:
        if re.search(r"(^|[^a-z0-9])(hourly|hour|hr)(?=[^a-z0-9]|$)", stem):
            return "Hour"
    for stem in stems:
        if re.search(r"(^|[^a-z0-9])(monthly|month|mon)(?=[^a-z0-9]|$)", stem):
            return "Month"
    for stem in stems:
        if re.search(r"(^|[^a-z0-9])(daily|day)(?=[^a-z0-9]|$)", stem):
            return "Day"
    return None


def _infer_temporal_kind(
    nc_dir: Path,
    *,
    data_groupby: str,
    time_coverage: dict,
    climatology: str,
) -> tuple[str | None, str | None, str]:
    mode = str(climatology or "auto").lower()
    if mode == "off":
        return None, None, "user"
    if mode == "year":
        return "climatology-year", None, "user"
    if mode == "month":
        return "climatology-month", None, "user"

    time_count = time_coverage.get("time_count")
    has_climatology_hint = _has_climatology_hint(nc_dir)

    if data_groupby == "Single":
        if time_count == 0 and time_coverage.get("has_time") is False:
            return "climatology-year", None, "auto"
        if time_count == 1:
            return "climatology-year", None, "auto"
        if time_count == 12 and set(time_coverage.get("months", [])) == set(range(1, 13)) and has_climatology_hint:
            return None, "climatology-month", "candidate"
        return None, None, "auto"

    # Non-Single groupings: only treat single-timestep / 12-month aggregates as
    # climatology candidates when the directory or filenames hint at it.
    if has_climatology_hint:
        if time_count in (0, 1) or time_coverage.get("has_time") is False:
            return "climatology-year", None, "auto"
        if time_count == 12 and set(time_coverage.get("months", [])) == set(range(1, 13)):
            return None, "climatology-month", "candidate"

    return None, None, "auto"


def _has_climatology_hint(nc_dir: Path) -> bool:
    parts = [part.lower() for part in nc_dir.parts]
    parts.extend(file_path.stem.lower() for file_path in _glob_nc(nc_dir))
    hints = ("clim", "climatology", "climatological")
    return any(any(hint in part for hint in hints) for part in parts)


def _infer_file_grouping(nc_dir: Path) -> tuple[str, list[int] | None]:
    return _infer_file_grouping_for_files(_glob_nc(nc_dir), include_range_grouping=True)


def _deduplicate_case_labels(cases: list[SimulationCase]) -> None:
    """Make case labels unique so YAML generation cannot silently overwrite.

    On collision prefer ``<base>__<root_token>`` (root-name suffix) so multi-root
    scans can trace each entry back to its input root. Fall back to
    ``<base>_<n>`` when the root token is missing or already taken.
    """
    used: set[str] = set()
    counters: dict[str, int] = {}
    for case in cases:
        base = case.label or "case"
        label = base
        if label in used:
            root_token = _safe_path_label(case.source_root.name) if case.source_root else ""
            candidate = f"{base}__{root_token}" if root_token and root_token != base else ""
            if candidate and candidate not in used:
                label = candidate
                case.provenance["label"] = "deduplicated_by_root"
            else:
                next_index = counters.get(base, 1) + 1
                while f"{base}_{next_index}" in used:
                    next_index += 1
                counters[base] = next_index
                label = f"{base}_{next_index}"
                case.provenance["label"] = "deduplicated"
            case.provenance["original_label"] = base
        else:
            counters.setdefault(base, 1)
        case.label = label
        used.add(label)


def _years_from_files(files: list[Path]) -> list[int] | None:
    return _infer_file_grouping_for_files(files)[1]


def _years_from_station_collection(case_dir: Path) -> list[int] | None:
    years = []
    direct_years = _years_from_files(_glob_nc(case_dir))
    if direct_years:
        years.extend(direct_years)
    for nc_dir in _station_child_nc_dirs(case_dir):
        file_years = _years_from_files(_glob_nc(nc_dir))
        if file_years:
            years.extend(file_years)
    if not years:
        return None
    return [min(years), max(years)]


def _resolve_model(
    model_name: str,
    root: Path,
    nc_dir: Path,
    label: str,
    variables: list[str],
    *,
    nc_source: str = "",
) -> tuple[str, str, str | None]:
    if model_name != "auto":
        return simulation_model_name(model_name), "user", None

    try:
        from openbench.data.registry.manager import canonical_model_key, get_registry

        # These models require geometry checks. Their field names alone are ambiguous.
        models = [
            m
            for m in get_registry().list_models()
            if canonical_model_key(m.name) not in {"mpas", "mpas_colm", "icon", "wrf-hydro"}
        ]
    except Exception:
        models = []

    path_tokens = set(_name_tokens(" ".join([label, *[part for part in nc_dir.relative_to(root).parts]])))
    if "colm2024" in path_tokens:
        path_tokens.add("colm")
    path_matches = [model for model in models if _model_name_matches_path_tokens(model.name, path_tokens)]

    variable_set = {variable.lower() for variable in variables}
    scored = []
    score_by_model = {}
    for model in models:
        model_varnames = {name.lower() for name in _model_varnames(model)}
        score = len(variable_set & model_varnames)
        score_by_model[model.name] = score
        if score:
            scored.append((score, model.name))

    if path_matches:
        path_matches.sort(key=lambda model: len(model.name), reverse=True)
        best_path = path_matches[0]
        if scored:
            scored.sort(reverse=True)
            best_score, best_name = scored[0]
            runner_up_score = scored[1][0] if len(scored) > 1 else 0
            path_score = score_by_model.get(best_path.name, 0)
            if best_name != best_path.name and best_score > runner_up_score and best_score >= path_score + 2:
                return best_name, "variables", None
        return best_path.name, "path", None

    if str(nc_source or "").strip().upper() == "CAM" and any(m.name == "CAM6" for m in models):
        return "CAM6", "nc_source", None

    if scored:
        scored.sort(reverse=True)
        if len(scored) == 1 or scored[0][0] > scored[1][0]:
            return scored[0][1], "variables", None

    return "UNRESOLVED", "unresolved", "model"


def _model_name_matches_path_tokens(model_name: str, path_tokens: set[str]) -> bool:
    if model_name == TODAYS_EARTH and ("te" in path_tokens or path_tokens.issuperset(_name_tokens(TODAYS_EARTH_TITLE))):
        return True
    model_tokens = _name_tokens(model_name)
    return bool(model_tokens) and all(token in path_tokens for token in model_tokens)


def _name_tokens(value: str) -> list[str]:
    return [token for token in re.split(r"[^A-Za-z0-9]+", value.lower()) if token]


def _model_varnames(model) -> set[str]:
    names: set[str] = set()
    for mapping in model.variables.values():
        varname = mapping.varname
        if varname is None:
            pass
        elif isinstance(varname, str):
            if varname:
                names.add(varname)
        else:
            names.update(item for item in varname if item)
        if mapping.fallbacks:
            names.update(fallback.varname for fallback in mapping.fallbacks if fallback.varname)
    return names


def _single_station_reader(index: StationIndex | None, snapshots: dict[Path, _StationFile], clock: dict):
    """Fill the unsampled portion only after the user accepts the case."""

    def read(path: Path) -> StationMetadata | None:
        # A matching CSV cannot establish that this source is a station.
        _read_station_snapshot(path, snapshots, index=index, clock=clock)
        return snapshots[path].metadata if path in snapshots else None

    return read


def case_time_position(case):
    """Return the case default without freezing inheritance in generated YAML."""
    return getattr(case, "time_position", None) or getattr(_model_profile(case.model), "time_position", None) or "auto"


def station_case_labels(cases):
    """Use the same collision-safe names for creating and reusing station tables."""
    artifact_names: set[str] = set()
    for case in cases:
        if not case.station_layout:
            continue
        base = case_label = _safe_path_label(case.label)
        suffix = 1
        while case_label.casefold() in artifact_names:
            suffix += 1
            case_label = f"{base}_{suffix}"
        artifact_names.add(case_label.casefold())
        yield case, case_label


def materialize_station_cases(
    result: SimulationScanResult,
    output_dir: str | Path,
    *,
    num_workers: int = 4,
    allow_partial: bool = False,
    progress: Callable[[str], None] | None = None,
) -> None:
    """Generate station fulllist files and merged per-station NC files.

    When ``allow_partial`` is False (default) any dropped sites mark the case
    as unresolved so the CLI can surface a hard error instead of silently
    publishing a configuration that ran on fewer stations than were on disk.
    """
    output_root = Path(output_dir).expanduser().resolve()
    station_cases = [case for case in result.cases if case.station_layout]
    if not station_cases:
        return

    from openbench.data.station_scanner import scan_station_sim_dir
    from openbench.util.netcdf import write_file_atomic

    for case, case_label in station_case_labels(station_cases):
        if progress:
            progress(f"Preparing station list for {case.label}")
        case_output_dir = output_root / case_label
        case_output_dir.mkdir(parents=True, exist_ok=True)

        merged_dir = case_output_dir / "merged"
        snapshots = {
            path: entry
            for path, entry in result._station_files.get(case.root_dir, {}).items()
            if _file_stamp(path) == entry.stamp
        }
        options: dict[str, Any] = {}
        if result._exclude and case.station_layout != "flat":
            options["is_excluded"] = lambda path: _is_excluded(path, result._exclude)
        index = result._station_indexes.get(case.root_dir)
        clock = {}
        position = case_time_position(case)
        if position == "end" and not case.tim_res:
            logger.warning("Station %s has no native cadence. Set tim_res before evaluating end labels.", case.label)
        elif position != "auto":
            # Discovery and the reusable index describe the automatic convention.
            # Recompute only for an explicit override and keep that result private.
            snapshots = {}
            index = None
            clock = {"position": position, "tim_res": case.tim_res}
            options["clock"] = clock
        if index or clock:
            options["read_single"] = _single_station_reader(index, snapshots, clock)
        if snapshots:
            options["metadata_by_path"] = {path: entry.metadata for path, entry in snapshots.items()}
        if progress:
            options["progress"] = progress
        df, dropped = scan_station_sim_dir(
            str(case.root_dir),
            output_dir=str(merged_dir),
            num_workers=num_workers,
            return_dropped=True,
            **options,
        )
        case.station_count = int(len(df))
        case.station_dropped_sites = list(dropped)
        if dropped:
            # Inspect failed inputs only. A station can also be dropped for
            # unrelated reasons, such as an invalid time coordinate.
            if case.station_layout == "flat":
                stems = set(dropped)
                failed = [p for p in _glob_nc(case.root_dir) if p.stem in stems]
            else:
                failed = [p for site in dropped for p in _nested_station_files(case.root_dir / site)]
            damage = file_problems(failed, sample=False, root=case.root_dir)
            case.damaged_files = list(dict.fromkeys([*case.damaged_files, *damage]))
        case.merged_dir = merged_dir if merged_dir.exists() else None
        if dropped and not allow_partial:
            # Keep any previously accepted list intact and return only diagnostics.
            case.fulllist = None
            case.provenance.pop("fulllist", None)
            case.unresolved.append("station_partial")
            case.provenance["station_partial"] = ",".join(sorted(dropped))
            if case not in result.unresolved:
                result.unresolved.append(case)
            continue

        time_coverage = _infer_station_dataframe_time_coverage(df, snapshots, clock)
        fulllist = case_output_dir / f"{case_label}_stations.csv"
        write_file_atomic(fulllist, lambda path: df.to_csv(path, index=False))
        case.fulllist = fulllist
        if time_coverage:
            case.years = time_coverage.get("years") or case.years
            case.time_start = time_coverage.get("time_start") or case.time_start
            case.time_end = time_coverage.get("time_end") or case.time_end
            case.time_count = time_coverage.get("time_count") or case.time_count
            case.time_count_kind = "sample" if case.time_count is not None else None
            case.time_span_days = time_coverage.get("time_span_days") or case.time_span_days
        case.provenance["fulllist"] = "station-scan"
        if time_coverage:
            case.provenance["time_coverage"] = "station-materialized"
        if index:
            for path, entry in snapshots.items():
                index.remember(path, entry.stamp, entry.metadata, entry.coverage)
            index.save()


def _safe_path_label(label: str) -> str:
    text = unicodedata.normalize("NFKC", str(label))
    chars = []
    last_was_sep = False
    for char in text:
        if char.isalnum() or char in "._-":
            chars.append(char)
            last_was_sep = False
            continue
        if not last_was_sep:
            chars.append("_")
            last_was_sep = True

    safe = "".join(chars).strip("._")
    if safe:
        return safe
    digest = blake2s(text.encode("utf-8"), digest_size=4).hexdigest()
    return f"case_{digest}"


def _infer_station_dataframe_time_coverage(df, snapshots: dict[Path, _StationFile], clock: dict) -> dict:
    if df is None or "sim_dir" not in getattr(df, "columns", []):
        return {}
    coverages = []
    for value in df["sim_dir"].dropna().astype(str):
        path = Path(value).expanduser()
        if path in snapshots:
            coverages.append(snapshots[path].coverage)
        elif path.is_file():
            coverages.append(_read_station_snapshot(path, snapshots, clock=clock))
    return _combine_station_time_coverages(coverages)


def _combine_station_time_coverages(coverages: list[dict]) -> dict:
    coverages = [coverage for coverage in coverages if coverage]
    if not coverages:
        return {}

    counts = [int(coverage["time_count"]) for coverage in coverages if coverage.get("time_count")]
    starts = [datetime.fromisoformat(coverage["time_start"]) for coverage in coverages if coverage.get("time_start")]
    ends = [datetime.fromisoformat(coverage["time_end"]) for coverage in coverages if coverage.get("time_end")]
    months = sorted({month for coverage in coverages for month in (coverage.get("months") or [])})
    years = [year for coverage in coverages for year in (coverage.get("years") or []) if year is not None]
    file_time_counts = [
        int(count) for coverage in coverages for count in (coverage.get("file_time_counts") or []) if int(count) > 0
    ]

    result: dict[str, Any] = {
        "has_time": any(coverage.get("has_time") for coverage in coverages),
    }
    if counts:
        result["time_count"] = _median_positive_int(counts)
    if starts and ends:
        start = min(starts)
        end = max(ends)
        result.update(
            {
                "time_start": _format_time(start),
                "time_end": _format_time(end),
                "time_span_days": int((end - start).days),
                "time_span_seconds": int((end - start).total_seconds()),
            }
        )
    if years:
        result["years"] = [min(years), max(years)]
    if months:
        result["months"] = months
    if file_time_counts:
        result["file_time_counts"] = file_time_counts
    for key in ("time_units", "raw_time_steps", "raw_time_units"):
        values = [value for coverage in coverages for value in (coverage.get(key) or [])]
        if values:
            result[key] = values
    return result


_DATE_DIR_NAME_RE = re.compile(r"^(?:19|20)\d{2}(?:[-_]?(?:0[1-9]|1[0-2])(?:[-_]?(?:0[1-9]|[12]\d|3[01]))?)?$")


def _is_date_dir_name(name: str) -> bool:
    return bool(_DATE_DIR_NAME_RE.fullmatch(name))


def _children_are_date_subdir_layout(children: list[Path]) -> bool:
    """Return True when sibling directories are date-named and each has NC files."""
    if len(children) < 2:
        return False
    found_with_nc = False
    for child in children:
        if not _is_date_dir_name(child.name):
            return False
        if _glob_nc(child):
            found_with_nc = True
        else:
            return False
    return found_with_nc


def _date_subdir_files(case_dir: Path, metadata_dir: Path) -> list[Path]:
    if metadata_dir.parent != case_dir:
        return []
    children = _child_directories(case_dir)
    if not _children_are_date_subdir_layout(children):
        return []
    return [file_path for child in children for file_path in _glob_nc(child)]


def _infer_date_subdir_grouping(files: list[Path]) -> tuple[str, list[int]]:
    names = {file_path.parent.name for file_path in files}
    digit_counts = [len(re.sub(r"\D", "", name)) for name in names]
    year_numbers = [int(re.sub(r"\D", "", name)[:4]) for name in names]
    years = [min(year_numbers), max(year_numbers)]
    if max(digit_counts) >= 8:
        return "Day", years
    if max(digit_counts) >= 6:
        return "Month", years
    return "Year", years


def _has_cama_outputs(directory: Path) -> bool:
    """Identify native output without inspecting restart files or model fields."""
    cache = _SCAN_CACHE.get()
    if cache is None or not cache.get("cama_enabled"):
        return False
    key = ("cama", directory)
    if key not in cache:
        from openbench.data.cama import is_cama_filename

        files = _glob_nc(directory)
        native = any(is_cama_filename(path.name) for path in files)
        if not native and (directory / "input_cmf.nam").is_file():
            native = any(is_cama_filename(path.name) for path in directory.glob("*.bin"))
            if not native and files and all(path.name.lower().startswith("restart") for path in files):
                cache[("glob_nc", directory)] = []
        cache[key] = native
    return cache[key]


def cama_preview(format_name, grid_res):
    """Same native output label for init, sim scan and GUI."""
    spacing = f"{grid_res:g}°" if isinstance(grid_res, (int, float)) else "auto"
    return f"River & Lake Routing · CaMa-Flood ({format_name}, native grid {spacing}){allocation_label(grid_res)}"


def _iter_case_dirs(
    root: Path,
    max_depth: int,
):
    def _resolve_dir(path: Path) -> Path:
        try:
            return path.resolve(strict=False)
        except OSError:
            return path.absolute()

    visited: set[Path] = set()
    stack = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        current_real = _resolve_dir(current)
        if current_real in visited:
            continue
        visited.add(current_real)

        # Native MPAS roots can contain tens of thousands of snapshots and a nested river grid.
        if has_native_snapshots(current) or _has_cama_outputs(current):
            yield current, current, depth, None
            continue
        station_layout, station_metadata_dir = _station_collection_info(current)
        if station_layout and station_metadata_dir is not None:
            yield current, station_metadata_dir, depth, station_layout
            continue

        children = [child for child in _child_directories(current) if _resolve_dir(child) not in visited]
        direct_nc = bool(_glob_nc(current))

        if not direct_nc and _children_are_date_subdir_layout(children):
            yield current, children[0], depth, None
            continue

        if direct_nc:
            sibling_cases = [
                child
                for child in children
                if _glob_nc(child) or _has_cama_outputs(child) or _station_collection_info(child)[0]
            ]
            if len(sibling_cases) >= 2 and depth < max_depth:
                for child in reversed(children):
                    stack.append((child, depth + 1))
                continue
            yield current, current, depth, None
            continue

        if depth >= max_depth:
            continue
        for child in reversed(children):
            stack.append((child, depth + 1))


def _station_collection_info(path: Path) -> tuple[str | None, Path | None]:
    direct_files = _glob_nc(path)
    if direct_files:
        info = _scan_nc_info(path)
        if info.get("detected_data_type") == "stn":
            return "flat", path
        return None, None

    if not _quick_scan():
        children = _child_directories(path)
        if (
            _children_are_date_subdir_layout(children)
            and _scan_nc_info(children[0]).get("detected_data_type") == "grid"
        ):
            return None, None

    child_dirs = _station_child_nc_dirs(path)
    if not child_dirs:
        return None, None

    named_sites = not _quick_scan() and all(
        _looks_like_station_site_name(_station_site_name(path, d)) for d in child_dirs
    )
    inspected = []
    sampled_dirs = child_dirs
    if (_SCAN_CACHE.get() or {}).get("sample_files") and len(child_dirs) > _QUICK_HEADER_LIMIT:
        sampled_dirs = [child_dirs[0], child_dirs[len(child_dirs) // 2], child_dirs[-1]]
        if named_sites and any(_scan_nc_info(d).get("detected_data_type") != "stn" for d in sampled_dirs):
            # Recheck the layout using all readable sites when a sample fails.
            sampled_dirs = child_dirs
    grid_dir = None
    for nc_dir in sampled_dirs:
        info = _scan_nc_info(nc_dir)
        if info.get("detected_data_type") != "stn":
            if not named_sites:
                return None, None
            # Unreadable sites are reported as dropped during materialization.
            if info.get("detected_data_type") == "grid":
                grid_dir = nc_dir
            continue
        inspected.append((nc_dir, len(_glob_nc(nc_dir)), info))

    if not inspected:
        return None, None
    if grid_dir is not None:
        from openbench.data._station_header import MixedStationLayout

        raise MixedStationLayout(f"Found a grid among station directories: {grid_dir}. Scan the cases separately.")

    site_names = [_station_site_name(path, nc_dir) for nc_dir, _count, _info in inspected]
    has_direct_history_layout = any(
        nc_dir.name.lower() == "history" and len(_station_relative_parts(path, nc_dir)) == 1
        for nc_dir, _count, _info in inspected
    )
    has_named_site = any(_looks_like_station_site_name(name) for name in site_names)
    has_direct_site_identity = (
        not has_direct_history_layout
        and not has_named_site
        and len(inspected) >= 2
        and _station_dirs_are_homogeneous(inspected)
        and all(_station_dir_matches_site_identity(path, nc_dir) for nc_dir, _count, _info in inspected)
    )
    if not has_direct_history_layout and not has_named_site and not has_direct_site_identity:
        return None, None

    layout = "nested_multi" if any(len(_glob_nc(d)) > 1 for d in child_dirs) else "nested_single"
    return layout, inspected[0][0]


def _station_child_nc_dirs(path: Path) -> list[Path]:
    children = _child_directories(path)

    quick = _quick_scan()
    if quick and len(children) >= 2 and all(_is_date_dir_name(c.name) for c in children):
        return []
    if quick and len(children) > _QUICK_HEADER_LIMIT:
        # Spread probes across the tree, including the end after a block of
        # similarly named sites or static auxiliaries. Skip empty directories.
        first = children[0]
        named = _looks_like_station_site_name(first.name)
        other = next((child for child in children if _looks_like_station_site_name(child.name) != named), None)
        priority = [first, children[-1], other or children[len(children) // 2]]
        children = list(dict.fromkeys([*priority, *reversed(children)]))

    nc_dirs = []
    probes = 0
    sample = (_SCAN_CACHE.get() or {}).get("sample_files")
    for index, child in enumerate(children):
        if index < _QUICK_HEADER_LIMIT and (has_native_snapshots(child) or _has_cama_outputs(child)):
            return []
        if sample:
            history = child / "history"
            candidate = history if history in _child_directories(child) and _glob_nc(history) else child
            files = _glob_nc(candidate)
            if not files:
                continue
            if probes < _QUICK_HEADER_LIMIT and not _looks_like_station_site_name(child.name):
                header = _stream_header(files[0])
                probes += 1
                if header and not header.get("has_time"):
                    continue
                if header.get("detected_data_type") == "grid":
                    return []
            nc_dirs.append(candidate)
            continue
        if quick:
            # Count static and unreadable candidates against the same budget.
            history = child / "history"
            candidate = history if history in _child_directories(child) and _glob_nc(history) else child
            if _glob_nc(candidate):
                info = _scan_nc_info(candidate, probe_limit=_QUICK_HEADER_LIMIT - probes)
                probes += info["_probes"]
                if info.get("has_time"):
                    if info.get("detected_data_type") != "stn":
                        return []
                    nc_dirs.append(candidate)
                if probes >= _QUICK_HEADER_LIMIT:
                    break
            continue
        history = child / "history"
        if history.is_dir() and _station_nc_dir_has_time(history):
            nc_dirs.append(history)
        elif _station_nc_dir_has_time(child):
            nc_dirs.append(child)
    return nc_dirs


def _station_nc_dir_has_time(nc_dir: Path) -> bool:
    """Validate the first file's clock during detailed directory discovery."""
    files = _glob_nc(nc_dir)
    if not files:
        return False
    cache = _SCAN_CACHE.get()
    key = ("has_time", files[0])
    if cache is not None and key in cache:
        return cache[key]
    import netCDF4
    import numpy as np

    try:
        with open_nc_header(netCDF4.Dataset, str(files[0]), "r") as nc:
            has_time = _has_time_axis(nc)
            if has_time and "time" in nc.variables:
                axis = nc.variables["time"]
                units = str(getattr(axis, "units", ""))
                if "since" in units.lower():
                    raw = axis[:]
                    has_time = not np.ma.is_masked(raw) and bool(np.isfinite(raw).all())
                    if has_time:
                        netCDF4.num2date([raw.min(), raw.max()], units, getattr(axis, "calendar", "standard"))
    except (OSError, RuntimeError, ValueError, TypeError, OverflowError, IndexError):
        has_time = False
    if cache is not None:
        cache[key] = has_time
    return has_time


def _station_site_name(collection_root: Path, nc_dir: Path) -> str:
    """Return the child directory that would represent a station/site."""
    rel_parts = _station_relative_parts(collection_root, nc_dir)
    if not rel_parts:
        return nc_dir.name
    return rel_parts[0]


def _station_relative_parts(collection_root: Path, nc_dir: Path) -> tuple[str, ...]:
    try:
        return nc_dir.relative_to(collection_root).parts
    except ValueError:
        return (nc_dir.name,)


def _looks_like_station_site_name(name: str) -> bool:
    lower = name.lower()
    if re.match(r"^[a-z]{2}[-_][a-z0-9]+$", lower):
        return True
    if lower.startswith(("site", "stn", "station")):
        return True
    return bool(re.fullmatch(r"\d{3,}", lower))


def _station_dirs_are_homogeneous(inspected: list[tuple[Path, int, dict]]) -> bool:
    signatures = {
        tuple((item.get("name"), tuple(item.get("dims", []))) for item in info.get("all_data_vars", []))
        for _nc_dir, _count, info in inspected
    }
    return len(signatures) == 1


def _station_dir_matches_site_identity(collection_root: Path, nc_dir: Path) -> bool:
    site_name = _station_site_name(collection_root, nc_dir)
    normalized_site = _identity_token(site_name)
    if not normalized_site:
        return False

    if _quick_scan():
        station_id = _scan_nc_info(nc_dir).get("station_id")
        return bool(station_id and _identity_token(str(station_id)) == normalized_site)
    if (_SCAN_CACHE.get() or {}).get("sample_files"):
        header = _stream_header(_glob_nc(nc_dir)[0])
        if station_id := header.get("station_id"):
            return _identity_token(str(station_id)) == normalized_site
    for file_path in _glob_nc(nc_dir):
        station_id = _station_identity_from_nc(file_path)
        if station_id and _identity_token(station_id) == normalized_site:
            return True
    return False


def _station_identity_from_nc(file_path: Path) -> str | None:
    try:
        import xarray as xr

        with open_nc_dataset(xr.open_dataset, file_path, decode_times=False) as ds:
            for key in ("station_id", "site_id", "station", "site"):
                value = ds.attrs.get(key)
                if value:
                    return str(value)
                if key in ds.variables:
                    raw = ds[key].values
                    if getattr(raw, "ndim", 0) == 0:
                        return str(raw.item())
    except Exception:
        return None
    return None


def _identity_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _is_excluded(path: Path, exclude_patterns: tuple[str, ...]) -> bool:
    name = path.name
    if is_metadata_name(name):
        return True
    lower_name = name.lower()
    return any(fnmatch(name, pattern) or fnmatch(lower_name, pattern.lower()) for pattern in exclude_patterns)


def _derive_case_label(root: Path, nc_dir: Path) -> str:
    if isinstance(root, Path):
        root = Path(os.path.abspath(str(root)))
    if isinstance(nc_dir, Path):
        nc_dir = Path(os.path.abspath(str(nc_dir)))
    try:
        parts = nc_dir.relative_to(root).parts
    except ValueError:
        parts = nc_dir.parts
    if not parts:
        if root.name.lower() in _DATA_DIR_HINTS and root.parent.name:
            return root.parent.name
        return nc_dir.name or root.name
    if parts[-1].lower() in _DATA_DIR_HINTS:
        if len(parts) >= 2:
            return parts[-2]
        return root.name or parts[-1]
    return parts[-1]
