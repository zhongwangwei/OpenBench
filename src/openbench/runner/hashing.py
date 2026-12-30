"""Task-hash payload construction for the local runner.

This module owns restart/cache invalidation inputs that are independent of the
runner orchestration loop: package/algorithm versions, regrid environment
signatures, raw-input file signatures, and the final per-task hash payload.
"""

from __future__ import annotations

import csv
import glob
import hashlib
import importlib
import inspect
import json
import logging
import os
import shutil
import stat
from dataclasses import asdict, dataclass, field, is_dataclass
from functools import lru_cache
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Callable

import openbench
from openbench.config.schema import OpenBenchConfig, SimulationEntry
from openbench.data.coordinates import is_metadata_path, is_nc_name, nc_stem
from openbench.data.file_lookup import iter_netcdf_paths, prefix_candidates, single_file_paths
from openbench.data.routing import RESERVOIR_STATION_MATCHED_ITEMS, is_station_matched_item

logger = logging.getLogger(__name__)

OPENBENCH_ALGORITHM_VERSION = "2026-10-04.item-aware-heat-units-v5"
NUMERIC_STACK_PACKAGES = ("numpy", "pandas", "xarray", "cftime")
COMMON_ALGORITHM_SOURCE_MODULES = (
    "openbench.core.evaluation",
    "openbench.core.comparison",
    "openbench.core._comparison_basic",
    "openbench.core._comparison_common",
    "openbench.core._comparison_diagrams",
    "openbench.core._comparison_diff",
    "openbench.core._comparison_diff_grid",
    "openbench.core._comparison_diff_plot",
    "openbench.core._comparison_diff_station",
    "openbench.core._comparison_distributions",
    "openbench.core._comparison_heatmap",
    "openbench.core._comparison_helpers",
    "openbench.core._comparison_lead_time",
    "openbench.core._comparison_parallel",
    "openbench.core._comparison_portrait",
    "openbench.core._comparison_portrait_calculations",
    "openbench.core._comparison_portrait_seasonal",
    "openbench.core._comparison_relative",
    "openbench.core._comparison_smpi",
    "openbench.core._comparison_stations",
    "openbench.core._smpi_bootstrap",
    "openbench.core._comparison_tail",
    "openbench.core._comparison_target",
    "openbench.core._comparison_taylor",
    "openbench.core.metrics",
    "openbench.core._metric_blocks",
    "openbench.core._hydrology_extreme_metrics",
    "openbench.core.registry",
    "openbench.core.scores",
    "openbench.core._overall_diagnostics",
    "openbench.core.statistics.Mod_Statistics",
    "openbench.core.statistics.base",
    "openbench.core.statistics.stat_Basic",
    "openbench.core.statistics.stat_False_Discovery_Rate",
    "openbench.core.statistics.stat_anova",
    "openbench.core.statistics.stat_autocorrelation",
    "openbench.core.statistics.stat_correlation",
    "openbench.core.statistics.stat_covariance",
    "openbench.core.statistics.stat_diff",
    "openbench.core.statistics.stat_functional_response",
    "openbench.core.statistics.stat_hellinger_distance",
    "openbench.core.statistics.stat_mann_kendall_trend_test",
    "openbench.core.statistics.stat_partial_least_squares_regression",
    "openbench.core.statistics.stat_resample",
    "openbench.core.statistics.stat_rolling",
    "openbench.core.statistics.stat_standard_deviation",
    "openbench.core.statistics.stat_three_cornered_hat",
    "openbench.core.statistics.stat_variance",
    "openbench.core.statistics.stat_z_score",
    "openbench.runner.masking",
    "openbench.runner.preprocessing",
    "openbench.data.climatology",
    "openbench.data.compute",
    "openbench.data.file_lookup",
    "openbench.data.coordinates",
    "openbench.data.field_metadata",
    "openbench.data.interval_aggregation",
    "openbench.data.mpas",
    "openbench.data.mpas_discovery",
    "openbench.data.mpas_mesh",
    "openbench.data.mpas_monthly",
    "openbench.data.mpas_output",
    "openbench.data.mpas_river",
    "openbench.data.mpas_wind",
    "openbench.data.simulation_inputs",
    "openbench.data.routing",
    "openbench.data.wrf",
    "openbench.data.basin_mask",
    "openbench.data.processing",
    "openbench.data._processing_base",
    "openbench.data._processing_config",
    "openbench.data._processing_selection",
    "openbench.data._processing_time",
    "openbench.data._processing_time_adjustments",
    "openbench.data._processing_time_core",
    "openbench.data._processing_time_integrity",
    "openbench.data._processing_transforms",
    "openbench.data._processing_utils",
    "openbench.data._processing_yearly",
    "openbench.data.forecast",
    "openbench.data.time_coverage",
    "openbench.data.time_utils",
    "openbench.data.time_position",
    "openbench.util.station_ids",
    "openbench.data.unit",
    "openbench.data.vertical_datum",
    "openbench.util.groupby",
)

GRID_ALGORITHM_SOURCE_MODULES = (
    "openbench.data.cama",
    "openbench.data.cell_mesh",
    "openbench.data.colm_unstructured",
    "openbench.data.native_intervals",
    "openbench.data.unstructured",
    "openbench.data.regrid",
    "openbench.data.regrid.regrid",
    "openbench.data.regrid.regrid_wgs84",
    "openbench.data.regrid.utils",
    "openbench.data.regrid.methods._shared",
    "openbench.data.regrid.methods.conservative",
    "openbench.data.regrid.methods.categorical",
    "openbench.data.regrid.methods.interp",
    "openbench.data._processing_grid",
    "openbench.data._processing_grid_core",
    "openbench.data._processing_grid_regrid",
    "openbench.core.landcover_groupby",
    "openbench.core.climatezone_groupby",
)

STATION_ALGORITHM_SOURCE_MODULES = (
    "openbench.data.merged_station_index",
    "openbench.data.native_ids",
    "openbench.data.mpas_stations",
    "openbench.data._processing_station",
    "openbench.data._processing_station_core",
    "openbench.data._processing_station_extract",
    "openbench.data.station_matcher",
    "openbench.data.station_missing",
    "openbench.data.station_scanner",
)

ALGORITHM_SOURCE_MODULES = tuple(
    dict.fromkeys((*COMMON_ALGORITHM_SOURCE_MODULES, *GRID_ALGORITHM_SOURCE_MODULES, *STATION_ALGORITHM_SOURCE_MODULES))
)


def source_specific_section(
    section: dict[str, Any],
    source: str,
    *,
    all_sources: list[str] | tuple[str, ...] | set[str] = (),
) -> dict[str, Any]:
    """Return legacy namelist keys owned by one reference/simulation source."""
    prefix = f"{source}_"
    nested_prefixes = tuple(
        f"{candidate}_" for candidate in all_sources if candidate != source and str(candidate).startswith(prefix)
    )
    return {
        key: value
        for key, value in section.items()
        if str(key).startswith(prefix) and not str(key).startswith(nested_prefixes)
    }


def legacy_source_value(section: dict[str, Any], source: str, field: str, default: Any = "") -> Any:
    return section.get(f"{source}_{field}", default)


def file_sample_sha256(path: Path, *, chunk_bytes: int = 8192) -> str | None:
    """Return a cheap content digest sampled from head/middle/tail blocks.

    NetCDF rewrites often leave headers unchanged.  Hashing only the first
    block misses in-place data-section edits when size and mtime are preserved
    by tools such as rsync --times or NCO.  A sampled digest remains cheap for
    large climate files while catching edits outside the header.
    """
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size <= chunk_bytes * 3:
                return hashlib.sha256(handle.read()).hexdigest()[:24]

            digest = hashlib.sha256()
            offsets = (0, max(0, size // 2 - chunk_bytes // 2), max(0, size - chunk_bytes))
            for offset in offsets:
                handle.seek(offset)
                digest.update(offset.to_bytes(8, "big", signed=False))
                digest.update(handle.read(chunk_bytes))
            return digest.hexdigest()[:24]
    except OSError as exc:
        logger.debug("Could not hash input file %s for cache signature: %s", path, exc)
        return None


def package_version(package: str) -> str | None:
    try:
        return importlib_metadata.version(package)
    except importlib_metadata.PackageNotFoundError:
        return None


def openbench_version() -> str:
    """Return installed distribution version, falling back to package version."""
    for package in ("colm-openbench", "openbench"):
        version = package_version(package)
        if version:
            return version
    return getattr(openbench, "__version__", "unknown")


def algorithm_source_modules_for_task(ref_data_type: str, sim_data_type: str) -> tuple[str, ...]:
    """Return source modules that can affect one task kind."""
    modules = list(COMMON_ALGORITHM_SOURCE_MODULES)
    if ref_data_type != "stn" or sim_data_type != "stn":
        modules.extend(GRID_ALGORITHM_SOURCE_MODULES)
    if ref_data_type == "stn" or sim_data_type == "stn":
        modules.extend(STATION_ALGORITHM_SOURCE_MODULES)
    return tuple(dict.fromkeys(modules))


@lru_cache(maxsize=16)
def algorithm_source_fingerprint(modules: tuple[str, ...] = ALGORITHM_SOURCE_MODULES) -> str:
    """Return a digest of source modules that define metric/score semantics."""
    digest = hashlib.sha256()
    for module_name in modules:
        digest.update(module_name.encode("utf-8"))
        try:
            module = importlib.import_module(module_name)
            source = inspect.getsource(module)
        except (ImportError, OSError, TypeError) as exc:
            logger.warning("Could not fingerprint algorithm source module %s: %s", module_name, exc)
            source = f"<unavailable:{type(exc).__name__}>"
        digest.update(source.encode("utf-8"))
    return digest.hexdigest()[:24]


def regrid_backend_signature() -> dict[str, Any]:
    """Return environment-sensitive regrid backend data for cache hashes."""
    cdo_path = shutil.which("cdo")
    return {
        "available_backends": [
            "openbench_conservative",
            "cdo_remapcon",
            "xesmf_conservative",
            "basic_interpolation",
        ],
        "openbench_conservative": True,
        "cdo": {"available": cdo_path is not None, "path": cdo_path},
        "xesmf": {"version": package_version("xesmf")},
        "scipy": {"version": package_version("scipy")},
    }


def selected_regrid_backend_signature(selected_backend: str, signature: dict[str, Any]) -> dict[str, Any]:
    """Return only the environment fields that can affect the selected backend."""
    selected = str(selected_backend or "openbench_conservative")
    if selected == "cdo_remapcon":
        return {"cdo": signature.get("cdo", {})}
    if selected == "xesmf_conservative":
        return {"xesmf": signature.get("xesmf", {})}
    if selected == "basic_interpolation":
        return {"scipy": signature.get("scipy", {})}
    return {"openbench_conservative": signature.get("openbench_conservative", True)}


def configured_regrid_backend(cfg: OpenBenchConfig, general: dict[str, Any]) -> str:
    """Return the deterministic regrid backend selected for this run."""
    return str(
        general.get("regrid_backend")
        or getattr(getattr(cfg, "project", None), "regrid_backend", None)
        or "openbench_conservative"
    )


def _resolve_station_path(raw_path: str, *, list_path: Path, root_path: Path) -> Path:
    expanded = Path(os.path.expanduser(os.path.expandvars(str(raw_path))))
    if expanded.is_absolute():
        return expanded

    csv_relative = (list_path.parent / expanded).resolve()
    if csv_relative.exists():
        return csv_relative

    root_relative = (root_path / expanded.name).resolve()
    if str(root_path) and root_relative.exists():
        return root_relative

    return csv_relative


def _sniff_station_dialect(sample: str) -> csv.Dialect:
    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t; ")
    except csv.Error:
        return csv.excel


def _station_fulllist_files(list_path: Path, root_path: Path) -> set[Path]:
    """Return station data files referenced by a station list CSV/TXT."""
    try:
        sample = list_path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        logger.debug("Could not read station list %s for cache signature: %s", list_path, exc)
        return set()

    dialect = _sniff_station_dialect(sample[:4096])
    rows = csv.DictReader(sample.splitlines(), dialect=dialect)
    if not rows.fieldnames:
        return set()

    path_columns = {
        name
        for name in rows.fieldnames
        if str(name).strip().lower() in {"sim_dir", "ref_dir", "dir", "path", "file", "filename"}
    }
    files: set[Path] = set()
    for row in rows:
        for column in path_columns:
            value = row.get(column)
            if value and str(value).strip():
                files.add(_resolve_station_path(str(value).strip(), list_path=list_path, root_path=root_path))
    return files


@dataclass
class InputSnapshot:
    """Reuse input discovery and sample reads only while constructing one task plan."""

    selections: dict[tuple[object, ...], dict[str, Any]] = field(default_factory=dict)
    directories: dict[tuple[Path, Path], list[Path]] = field(default_factory=dict)
    station_lists: dict[tuple[Path, Path], set[Path]] = field(default_factory=dict)
    signatures: dict[Path, dict[str, Any]] = field(default_factory=dict)
    years: tuple[int, int] | list[int] | None = None

    def netcdf_files(self, root: Path, subdir: Path = Path(".")) -> list[Path]:
        key = (root, subdir)
        if key not in self.directories:
            if is_metadata_path(root):
                return []
            if subdir.parts:
                # Configured subdirectories can explicitly refer to symlinks.
                files = root.rglob(str(subdir / "*"))
                self.directories[key] = [p for p in files if is_nc_name(p.name) and not is_metadata_path(p)]
            else:
                self.directories[key] = [Path(path) for path in iter_netcdf_paths(str(root))]
        return self.directories[key]

    def signature(self, path: Path) -> dict[str, Any] | None:
        if path not in self.signatures:
            try:
                info = path.stat()
            except OSError:
                return None
            if not stat.S_ISREG(info.st_mode):
                return None
            self.signatures[path] = {
                "path": str(path.resolve()),
                "size": info.st_size,
                "mtime_ns": info.st_mtime_ns,
                "ctime_ns": info.st_ctime_ns,
                "sample_sha256": file_sample_sha256(path),
            }
        return self.signatures[path]


def input_file_signature(
    section: dict[str, Any], source: str, *, snapshot: InputSnapshot | None = None
) -> dict[str, Any]:
    """Return a current signature. Standalone calls always rediscover files."""
    if snapshot is None:
        snapshot = InputSnapshot()
    root = str(legacy_source_value(section, source, "dir") or "")
    fulllist = str(legacy_source_value(section, source, "fulllist") or "")
    prefix = str(legacy_source_value(section, source, "prefix", "") or "")
    suffix = str(legacy_source_value(section, source, "suffix", "") or "")
    varname = str(legacy_source_value(section, source, "varname", "") or "")
    datum = legacy_source_value(section, source, "vertical_datum")
    if not root and not datum:
        return {"files": []}

    # Different variables or source names can refer to exactly the same inputs.
    cama_format = section.get(f"{source}_cama_format")
    mesh_file = section.get(f"{source}_mesh_file")
    grouping = str(section.get(f"{source}_data_groupby", "")).strip().lower()
    grid = not (fulllist or cama_format) and section.get(f"{source}_data_type") == "grid"
    compute = grid and bool(section.get(f"{source}_compute"))
    single = grid and grouping == "single"
    prefixes: tuple[str, ...] = ()
    if single or compute or (grid and grouping in {"year", "month", "day"}):
        # A grid variable may only appear in the header, even when another filename contains it.
        prefixes = tuple(prefix_candidates(prefix, section.get(f"{source}_prefix_fallback")))
        varname = ""
    selection = (
        root,
        fulllist,
        prefix,
        suffix,
        varname,
        repr(datum),
        cama_format,
        mesh_file,
        prefixes,
        single,
        compute,
    )
    if selection in snapshot.selections:
        return snapshot.selections[selection]

    root_path = Path(os.path.expanduser(os.path.expandvars(str(root))))
    candidates: set[Path] = set()

    if fulllist:
        list_path = Path(os.path.expanduser(os.path.expandvars(str(fulllist))))
        if not list_path.is_absolute():
            list_path = root_path / list_path
        candidates.add(list_path)
        list_key = (list_path, root_path)
        if list_key not in snapshot.station_lists:
            snapshot.station_lists[list_key] = _station_fulllist_files(list_path, root_path)
        candidates.update(snapshot.station_lists[list_key])

    if root and cama_format:
        from openbench.data.cama import metadata_files

        candidates.update(root_path.glob(f"{prefix}????.{cama_format}"))
        candidates.update(metadata_files(root_path))
    elif root and single:
        for candidate in prefixes:
            for filename in single_file_paths(str(root_path), candidate, suffix):
                # Case-insensitive filesystems can return the same file for .nc and .NC.
                if not any(existing.samefile(filename) for existing in candidates):
                    candidates.add(Path(filename))
        if not candidates and not compute:
            candidates.update(snapshot.netcdf_files(root_path))
    elif root and suffix.startswith(".CHRTOUT_DOMAIN"):
        # The domain is the complete extension. The field name appears only in the header.
        matcher = Path(glob.escape(prefix) + "*" + glob.escape(suffix))
        inventory = snapshot.netcdf_files(root_path, matcher.parent)
        candidates.update(path for path in inventory if Path(nc_stem(path)).match(matcher.name))
    elif root:
        for candidate in prefixes or (prefix,):
            pattern = "*".join(glob.escape(part) for part in (candidate, varname, suffix, ""))
            while "**" in pattern:
                pattern = pattern.replace("**", "*")
            matcher = Path(pattern)
            inventory = snapshot.netcdf_files(root_path, matcher.parent)
            candidates.update(path for path in inventory if path.match(matcher.name + path.suffix))
        if not candidates and not compute:
            # Fall back to every NetCDF when the filename omits the configured variable.
            candidates.update(snapshot.netcdf_files(root_path))
        if prefixes and snapshot.years and not (compute or mesh_file):
            from openbench.data.registry._filename_dates import _DATE_TOKEN

            # Only prune unambiguous flat partitions. Adjacent years can supply
            # clock boundaries and accumulated totals even for a single-year run.
            first, last = snapshot.years
            for path in list(candidates):
                stem = nc_stem(path)
                if path.parent != root_path or not stem.endswith(suffix):
                    continue
                years = {
                    int(stamp["year"])
                    for candidate in prefixes
                    if stem.startswith(candidate)
                    and (stamp := _DATE_TOKEN.fullmatch(stem[len(candidate) : len(stem) - len(suffix)]))
                }
                if years and not any(first - 1 <= year <= last + 1 for year in years):
                    candidates.remove(path)

    if root and compute:
        # compute_input_files can select other prefixes by header. Bound that search
        # by the same filename years, including neighbours, without opening headers.
        pool = snapshot.netcdf_files(root_path)
        if snapshot.years and not single:
            first, last = snapshot.years
            years_in_scope = tuple(map(str, range(first - 1, last + 2)))
            candidates.update(path for path in pool if any(year in path.name for year in years_in_scope))
        else:
            candidates.update(pool)

    if mesh_file:
        candidates.add(Path(mesh_file))

    if datum:
        from openbench.data.vertical_datum import normalize_vertical_datum_spec

        spec = normalize_vertical_datum_spec(json.loads(datum) if isinstance(datum, str) else datum)
        for key in ("source_geoid", "target_geoid"):
            if key in spec:
                path = Path(os.path.expanduser(os.path.expandvars(spec[key])))
                candidates.add(path if path.is_absolute() else root_path / path)

    files = [entry for path in sorted(candidates, key=str) if (entry := snapshot.signature(path)) is not None]
    snapshot.selections[selection] = {"files": files}
    return snapshot.selections[selection]


def single_file_signature(path_value: str | None) -> dict[str, Any]:
    """Return a cache signature for one optional configured input file."""
    if not path_value:
        return {"path": None, "exists": False}

    path = Path(os.path.expanduser(os.path.expandvars(str(path_value))))
    try:
        stat = path.stat()
    except OSError:
        return {"path": str(path), "exists": False}
    if not path.is_file():
        return {"path": str(path.resolve()), "exists": False}
    return {
        "path": str(path.resolve()),
        "exists": True,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
        "sample_sha256": file_sample_sha256(path),
    }


def clear_hashing_caches() -> None:
    """Reset process-stable hashing memoization before planning a new evaluation."""
    algorithm_source_fingerprint.cache_clear()
    numeric_stack_signature.cache_clear()


@lru_cache(maxsize=1)
def numeric_stack_signature() -> dict[str, str]:
    """Return versions of libraries that can change numerical/time semantics."""
    versions = {}
    for package in NUMERIC_STACK_PACKAGES:
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    return versions


def stable_hash_data(value: Any) -> Any:
    """Convert dataclass-rich config objects into JSON-stable data."""
    if is_dataclass(value) and not isinstance(value, type):
        fields = asdict(value)
        if isinstance(value, SimulationEntry):
            # Omitted fields preserve legacy keys. Explicit auto overrides profile clocks.
            for key in ("streams", "mpas", "forecast", "time_position", "mesh_file"):
                if fields[key] is None:
                    del fields[key]
        elif value.__class__.__name__ == "ProjectConfig":
            for key in ("date_range", "forecast_threshold", "fss_window"):
                if fields.get(key) is None:
                    fields.pop(key, None)
        return stable_hash_data(fields)
    if isinstance(value, dict):
        return {key: stable_hash_data(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [stable_hash_data(item) for item in value]
    return value


def effective_model_time_offset(model_name: str | None) -> dict | None:
    """Return merged model registry rules, including user override layers."""
    if not model_name:
        return None
    from openbench.data.registry.manager import get_registry

    profile = get_registry().get_model(str(model_name))
    return stable_hash_data(profile.time_offset) if profile is not None else None


def shared_mask_peer_payload(
    *,
    cfg: OpenBenchConfig,
    bindings: Any,
    var_name: str,
    ref_source: str,
    input_file_signature_fn: Callable[[dict[str, Any], str], dict[str, Any]] = input_file_signature,
) -> dict[str, Any] | None:
    """Return peer simulations that affect shared spatial or temporal support."""
    alignment = getattr(cfg.project, "time_alignment", "intersection")
    shared_spatial_mask = getattr(cfg.project, "unified_mask", True) and alignment in {"intersection", "strict"}
    shared_time_support = alignment == "intersection"
    if not (shared_spatial_mask or shared_time_support):
        return None

    namelists = getattr(bindings, "namelists", None)
    ref_section: dict[str, Any] = {}
    sim_section: dict[str, Any] = {}
    sim_general: dict[str, Any] = {}
    if namelists is not None:
        ref_section = namelists.reference.get(var_name, {})
        sim_section = namelists.simulation.get(var_name, {})
        sim_general = namelists.simulation.get("general", {})

    ref_dtype = str(ref_section.get(f"{ref_source}_data_type", "grid"))
    if ref_dtype == "stn":
        return None

    sim_sources = sim_general.get(f"{var_name}_sim_source")
    if isinstance(sim_sources, str):
        candidate_sources = [sim_sources]
    elif sim_sources:
        candidate_sources = list(sim_sources)
    else:
        candidate_sources = list(cfg.simulation.keys())

    peers: list[dict[str, Any]] = []
    for peer_source in sorted(str(source) for source in candidate_sources):
        sim_entry = cfg.simulation.get(peer_source)
        if sim_entry is None:
            continue
        sim_dtype = str(
            sim_section.get(
                f"{peer_source}_data_type",
                getattr(sim_entry, "data_type", None) or "grid",
            )
        )
        if sim_dtype == "stn":
            continue
        peers.append(
            {
                "sim_source": peer_source,
                "config": stable_hash_data(sim_entry),
                "namelist": stable_hash_data(
                    source_specific_section(sim_section, peer_source, all_sources=candidate_sources)
                ),
                "inputs": input_file_signature_fn(sim_section, peer_source),
                "effective_time_offset": effective_model_time_offset(
                    sim_section.get(f"{peer_source}_model") or getattr(sim_entry, "model", None)
                ),
            }
        )

    if not peers:
        return None

    return {
        "mode": alignment,
        "ref_source": ref_source,
        "ref_data_type": ref_dtype,
        "peers": peers,
    }


def task_hash_payload(
    *,
    cfg: OpenBenchConfig,
    bindings: Any,
    var_name: str,
    sim_source: str,
    ref_source: str,
    metric_vars: list[str],
    score_vars: list[str],
    comparison_vars: list[str],
    statistic_vars: list[str],
    openbench_version_fn: Callable[[], str] = openbench_version,
    regrid_backend_signature_fn: Callable[[], dict[str, Any]] = regrid_backend_signature,
    input_file_signature_fn: Callable[[dict[str, Any], str], dict[str, Any]] = input_file_signature,
) -> dict[str, Any]:
    """Build the runtime-sensitive payload used for one task's cache hash."""
    runner_cfg = bindings.runner_cfg
    general = runner_cfg.general
    namelists = getattr(bindings, "namelists", None)
    ref_section = {}
    sim_section = {}
    if namelists is not None:
        configured_refs = cfg.reference.sources.get(var_name, [])
        ref_sources = [configured_refs] if isinstance(configured_refs, str) else list(configured_refs)
        ref_section = source_specific_section(
            namelists.reference.get(var_name, {}),
            ref_source,
            all_sources=ref_sources,
        )
        sim_section = source_specific_section(
            namelists.simulation.get(var_name, {}),
            sim_source,
            all_sources=list(cfg.simulation),
        )

    general_keys = (
        "syear",
        "eyear",
        "min_year",
        "min_lat",
        "max_lat",
        "min_lon",
        "max_lon",
        "basin_mask",
        "compare_tim_res",
        "compare_grid_res",
        "compare_tzone",
        "weight",
        "unified_mask",
        "time_alignment",
        "regrid_backend",
        "only_drawing",
        "station_plots",
    )
    optional_general_keys = ("date_range", "forecast_threshold", "fss_window")
    general_payload = {key: general.get(key) for key in general_keys}
    for key in optional_general_keys:
        val = general.get(key)
        if val is None and hasattr(cfg.project, key):
            val = getattr(cfg.project, key)
        if val is not None:
            general_payload[key] = stable_hash_data(val)

    sim_entry = cfg.simulation.get(sim_source)
    selected_regrid_backend = configured_regrid_backend(cfg, general)
    ref_data_type = str(ref_section.get(f"{ref_source}_data_type", "grid"))
    sim_data_type = str(sim_section.get(f"{sim_source}_data_type", getattr(sim_entry, "data_type", None) or "grid"))
    source_modules = algorithm_source_modules_for_task(ref_data_type, sim_data_type)
    return {
        "variable": var_name,
        "sim_source": sim_source,
        "ref_source": ref_source,
        "metrics": metric_vars,
        "scores": score_vars,
        "openbench": {
            "version": openbench_version_fn(),
            "algorithm_version": OPENBENCH_ALGORITHM_VERSION,
            "source_fingerprint": algorithm_source_fingerprint(source_modules),
            # Preprocessing code alone: ``--resume`` reuses preprocessed inputs
            # across evaluation-code changes, but not across changes to this.
            "preprocessing_fingerprint": algorithm_source_fingerprint(
                tuple(
                    module
                    for module in source_modules
                    if module.startswith("openbench.data.") or module == "openbench.runner.preprocessing"
                )
            ),
            "source_modules": source_modules,
            "numeric_stack": numeric_stack_signature(),
        },
        # Comparison/statistics selections consume evaluation outputs but do
        # not change them; keeping them out avoids expensive metric reruns.
        "output_io": {
            "netcdf_compression": bool(cfg.project.io.netcdf_compression),
            "netcdf_compression_level": int(cfg.project.io.netcdf_compression_level),
        },
        "general": general_payload,
        "project": {
            "years": list(cfg.project.years),
            "lat_range": list(cfg.project.lat_range),
            "lon_range": list(cfg.project.lon_range),
            "tim_res": cfg.project.tim_res,
            "grid_res": cfg.project.grid_res,
            "timezone": cfg.project.timezone,
            "weight": cfg.project.weight,
            "min_year_threshold": cfg.project.min_year_threshold,
            "unified_mask": cfg.project.unified_mask,
            "time_alignment": cfg.project.time_alignment,
            "regrid_backend": cfg.project.regrid_backend,
            "only_drawing": cfg.project.only_drawing,
            "basin_mask": cfg.project.basin_mask,
            "basin_mask_signature": single_file_signature(cfg.project.basin_mask),
            **(
                {"date_range": stable_hash_data(cfg.project.date_range)}
                if getattr(cfg.project, "date_range", None) is not None
                else {}
            ),
            **(
                {"forecast_threshold": stable_hash_data(cfg.project.forecast_threshold)}
                if getattr(cfg.project, "forecast_threshold", None) is not None
                else {}
            ),
            **(
                {"fss_window": stable_hash_data(cfg.project.fss_window)}
                if getattr(cfg.project, "fss_window", None) is not None
                else {}
            ),
            **(
                {"cama_allocation_mode": cfg.project.cama_allocation_mode}
                if is_station_matched_item(var_name) and var_name.casefold() not in RESERVOIR_STATION_MATCHED_ITEMS
                else {}
            ),
            **(
                {"streamflow_max_hii": cfg.project.streamflow_max_hii}
                if var_name.casefold() == "streamflow" and cfg.project.streamflow_max_hii is not None
                else {}
            ),
            **(
                {
                    "climatology_file": clim_file,
                    "climatology_signature": single_file_signature(clim_file),
                }
                if (
                    cfg.evaluation.climatology
                    and (
                        clim_file := next(
                            (v for k, v in cfg.evaluation.climatology.items() if k.casefold() == var_name.casefold()),
                            None,
                        )
                    )
                )
                else {}
            ),
        },
        "regrid_backend": {
            "selected": selected_regrid_backend,
            "environment": selected_regrid_backend_signature(
                selected_regrid_backend,
                regrid_backend_signature_fn(),
            ),
        },
        "reference": {
            "data_root": cfg.reference.data_root,
            "source": cfg.reference.sources.get(var_name),
            "namelist": ref_section,
            "inputs": input_file_signature_fn(
                namelists.reference.get(var_name, {}) if namelists is not None else {},
                ref_source,
            ),
        },
        "simulation": {
            "model_time_offset": effective_model_time_offset(
                sim_section.get(f"{sim_source}_model") or getattr(sim_entry, "model", None)
            ),
            "config": stable_hash_data(sim_entry),
            "namelist": sim_section,
            "inputs": input_file_signature_fn(
                namelists.simulation.get(var_name, {}) if namelists is not None else {},
                sim_source,
            ),
        },
        "shared_unified_mask": shared_mask_peer_payload(
            cfg=cfg,
            bindings=bindings,
            var_name=var_name,
            ref_source=ref_source,
            input_file_signature_fn=input_file_signature_fn,
        ),
    }
