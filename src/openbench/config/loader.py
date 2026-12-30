"""YAML configuration loader with validation and _defaults merge.

Public API:
    load_config(path) -> OpenBenchConfig
    ConfigError - raised on validation failure
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
from difflib import get_close_matches
from importlib.resources import files
from pathlib import Path
from typing import Any, overload

import yaml

from openbench.config.schema import (
    ComparisonConfig,
    DaskConfig,
    EvaluationConfig,
    IOConfig,
    OpenBenchConfig,
    ProjectConfig,
    ReferenceConfig,
    SimulationEntry,
    StatisticsConfig,
    ZenodoConceptOptions,
    ZenodoConcepts,
    ZenodoFile,
    is_simple_project_name,
)
from openbench.util.names import (
    AmbiguousNameError,
    canonical_variable_name,
    get_mapping_key_case_insensitive,
    normalize_name,
)

logger = logging.getLogger(__name__)

VALID_TIME_ALIGNMENTS = {"intersection", "per_pair", "strict"}
VALID_SIM_DATA_TYPES = {"grid", "stn"}
VALID_PROJECT_WEIGHTS = {"none", "area", "mass"}
VALID_REGRID_BACKENDS = {
    "openbench_conservative",
    "cdo_remapcon",
    "xesmf_conservative",
    "basic_interpolation",
}
VALID_TIM_RES_VALUES = {
    "Month",
    "Day",
    "Hour",
    "Year",
    "3Hour",
    "6Hour",
    "8Day",
    "climatology-month",
    "climatology-year",
}
_MULTI_MONTH_RE = re.compile(r"[1-9]\d*month")
_MULTI_HOUR_RE = re.compile(r"([1-9]\d*)hour", re.IGNORECASE)


class ConfigError(Exception):
    """Raised when config loading or validation fails."""


_TOP_LEVEL_KEYS = {
    "project",
    "evaluation",
    "reference",
    "simulation",
    "metrics",
    "scores",
    "comparison",
    "statistics",
    "options",
}
_PROJECT_KEYS = {
    "name",
    "output_dir",
    "years",
    "date_range",
    "min_year_threshold",
    "lat_range",
    "lon_range",
    "basin_mask",
    "streamflow_max_hii",
    "cama_allocation_mode",
    "forecast_threshold",
    "fss_window",
    "tim_res",
    "grid_res",
    "timezone",
    "weight",
    "num_cores",
    "time_alignment",
    "regrid_backend",
    "unified_mask",
    "generate_report",
    "standalone_report",
    "station_plots",
    "IGBP_groupby",
    "PFT_groupby",
    "climate_zone_groupby",
    "debug_mode",
    "only_drawing",
    "force",
    "strict_reference",
    "dask",
    "io",
}
_SIMULATION_KEYS = {
    "model",
    "root_dir",
    "data_type",
    "grid_res",
    "tim_res",
    "time_position",
    "data_groupby",
    "prefix",
    "suffix",
    "fulllist",
    "variables",
    "streams",
    "mpas",
    "forecast",
    "mesh_file",
}
_VARIABLE_OVERRIDE_KEYS = {
    "varname",
    "varunit",
    "convert",
    "prefix",
    "suffix",
    "data_type",
    "grid_res",
    "tim_res",
    "time_position",
    "data_groupby",
    "timezone",
    "fulllist",
    "max_uparea",
    "min_uparea",
    "sub_dir",
    "fallbacks",
    "compute",
    "accumulated",
    "prefix_fallback",
    "pressure_level",
    "filter_by_keys",
}


def _reject_unknown_keys(raw: dict[str, Any], allowed: set[str], path: str = "") -> None:
    """Reject misspelled configuration keys instead of silently ignoring them."""
    for key in raw:
        if key in allowed:
            continue
        full_path = f"{path}.{key}" if path else key
        match = get_close_matches(str(key), sorted(allowed), n=1)
        hint = f" Did you mean '{match[0]}'?" if match else ""
        raise ConfigError(f"Unknown configuration key '{full_path}'.{hint}")


class _IncludeLoader(yaml.SafeLoader):
    """YAML loader with !include tag support."""


_INCLUDE_STACK: list[Path] = []
_INCLUDE_ROOTS_STACK: list[tuple[Path, ...]] = []
_INCLUDE_COLLECTOR_STACK: list[list[Path]] = []
_INCLUDE_LOCK = threading.RLock()


def _path_is_relative_to(path: Path, root: Path) -> bool:
    """Return whether path is inside root, compatible with py>=3.10."""
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _include_roots_for_config(config_path: Path) -> tuple[Path, ...]:
    """Allowed roots for !include targets.

    Includes are resolved relative to the including YAML file, but may only
    read files under an explicit trust boundary:
      * the config file's own directory (always);
      * the current project directory when the config file is inside it, so
        ../shared.yaml works for configs in subdirectories;
      * optional extra roots from OPENBENCH_INCLUDE_ROOTS (os.pathsep list).

    This permits intentional ``..`` traversal within the project tree while
    blocking escapes such as ``../../etc/passwd``.
    """
    resolved = config_path.resolve()
    roots = [resolved.parent]

    cwd = Path.cwd().resolve()
    if cwd != cwd.parent and _path_is_relative_to(resolved, cwd):
        roots.append(cwd)

    for entry in os.environ.get("OPENBENCH_INCLUDE_ROOTS", "").split(os.pathsep):
        if entry.strip():
            roots.append(Path(entry).expanduser().resolve())

    deduped: list[Path] = []
    for root in roots:
        if root not in deduped:
            deduped.append(root)
    return tuple(deduped)


def _assert_include_allowed(target: Path) -> Path:
    """Resolve and validate an include target against the active roots."""
    resolved = target.resolve()
    roots = _INCLUDE_ROOTS_STACK[-1] if _INCLUDE_ROOTS_STACK else (Path.cwd().resolve(),)
    if not any(_path_is_relative_to(resolved, root) for root in roots):
        allowed = ", ".join(str(root) for root in roots)
        raise ConfigError(f"!include path is outside allowed roots: {resolved} (allowed roots: {allowed})")
    return resolved


def _record_included_path(path: Path) -> None:
    """Record an include dependency for collect_include_files(), preserving order."""
    if not _INCLUDE_COLLECTOR_STACK:
        return
    collector = _INCLUDE_COLLECTOR_STACK[-1]
    if path not in collector:
        collector.append(path)


def _include_constructor(loader: _IncludeLoader, node: yaml.Node) -> Any:
    """Handle !include tags in YAML files."""
    path_str = loader.construct_scalar(node)
    # Resolve relative to the YAML file currently being parsed.
    if _INCLUDE_STACK:
        base_dir = _INCLUDE_STACK[-1].parent
    elif hasattr(loader, "name"):
        base_dir = Path(loader.name).parent
    else:
        base_dir = Path(".")
    target = base_dir / path_str

    if "*" in path_str:
        # Glob pattern: !include sim/*.yaml
        import glob

        matches = sorted(glob.glob(str(target)))
        if not matches:
            raise ConfigError(f"!include pattern '{path_str}' matched no files (resolved to {target})")

        result = {}
        for match in matches:
            resolved_match = _assert_include_allowed(Path(match))
            _record_included_path(resolved_match)
            if resolved_match in _INCLUDE_STACK:
                chain = " -> ".join(str(p) for p in [*_INCLUDE_STACK, resolved_match])
                raise ConfigError(f"Recursive !include detected: {chain}")
            try:
                # Use _IncludeLoader so nested !include directives resolve;
                # plain yaml.safe_load would raise ConstructorError on
                # encountering !include in an included file.
                _INCLUDE_STACK.append(resolved_match)
                with open(resolved_match, encoding="utf-8-sig") as f:
                    data = yaml.load(f, Loader=_IncludeLoader)
                    if isinstance(data, dict):
                        result.update(data)
            except ConfigError:
                raise
            except Exception as e:
                raise ConfigError(f"!include failed to read '{match}': {e}") from e
            finally:
                if _INCLUDE_STACK and _INCLUDE_STACK[-1] == resolved_match:
                    _INCLUDE_STACK.pop()
        return result
    else:
        # Single file: !include ref.yaml
        if not target.exists():
            raise ConfigError(f"!include file not found: '{path_str}' (resolved to {target})")
        resolved_target = _assert_include_allowed(target)
        _record_included_path(resolved_target)
        if resolved_target in _INCLUDE_STACK:
            chain = " -> ".join(str(p) for p in [*_INCLUDE_STACK, resolved_target])
            raise ConfigError(f"Recursive !include detected: {chain}")
        try:
            _INCLUDE_STACK.append(resolved_target)
            with open(resolved_target, encoding="utf-8-sig") as f:
                # Same recursive-include-aware loader as the multi-file branch.
                return yaml.load(f, Loader=_IncludeLoader)
        except ConfigError:
            raise
        except Exception as e:
            raise ConfigError(f"!include failed to read '{target}': {e}") from e
        finally:
            if _INCLUDE_STACK and _INCLUDE_STACK[-1] == resolved_target:
                _INCLUDE_STACK.pop()


_IncludeLoader.add_constructor("!include", _include_constructor)


def _merge_variable_defaults(
    defaults: dict[str, Any] | None,
    overrides: dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge variable or stream layouts by case-insensitive name without applying variable aliases."""
    merged: dict[str, Any] = dict(defaults or {})

    for var_name, override_value in (overrides or {}).items():
        try:
            merged_key = get_mapping_key_case_insensitive(merged, var_name)
        except AmbiguousNameError as exc:
            raise ConfigError(f"simulation variable defaults are ambiguous: {exc}") from exc
        target_key = merged_key or var_name
        default_value = merged.get(target_key)
        if isinstance(default_value, dict) and isinstance(override_value, dict):
            merged[target_key] = {**default_value, **override_value}
        else:
            merged[target_key] = override_value

    return merged


def _evaluation_variable_lookup(variables: list[str]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for var in variables:
        if not isinstance(var, str) or not var.strip():
            raise ConfigError("evaluation.variables entries must be non-empty strings")
        key = normalize_name(var)
        if key in lookup and lookup[key] != var:
            raise ConfigError(f"evaluation.variables contains duplicate names ignoring case: {lookup[key]}, {var}")
        lookup[key] = var
    return lookup


def _canonical_evaluation_variable(name: str, lookup: dict[str, str]) -> str | None:
    return lookup.get(normalize_name(canonical_variable_name(name)))


def _merge_reference_sources(previous: str | list[str], current: str | list[str]) -> str | list[str]:
    ordered: dict[str, str] = {}
    for value in (previous, current):
        for source in [value] if isinstance(value, str) else value:
            ordered.setdefault(normalize_name(source), source)
    sources = list(ordered.values())
    return sources[0] if len(sources) == 1 else sources


def _canonicalize_variable_mapping_keys(
    raw: dict[str, Any] | None,
    lookup: dict[str, str],
    *,
    path: str,
    merge_sources: bool = False,
) -> dict[str, Any] | None:
    if raw is None:
        return None
    result: dict[str, Any] = {}
    original_keys: dict[str, str] = {}
    first_spellings: dict[str, tuple[str, str]] = {}
    for key, value in raw.items():
        normalized = normalize_name(key)
        if normalized in original_keys:
            raise ConfigError(
                f"{path} contains duplicate variable keys ignoring case: {original_keys[normalized]}, {key}"
            )
        original_keys[normalized] = key

        canonical = _canonical_evaluation_variable(str(key), lookup) or canonical_variable_name(key)
        first_key, canonical = first_spellings.setdefault(normalize_name(canonical), (key, canonical))
        if first_key != key:
            if merge_sources:
                value = _merge_reference_sources(result[canonical], value)
            elif result[canonical] != value:
                raise ConfigError(
                    f"{path} contains conflicting duplicate variable aliases: {first_key}, {key}. "
                    f"Keep one override for '{canonical}'."
                )
        result[canonical] = value
    return result


def _validated_numeric_pair(
    raw: Any,
    field_name: str,
    default: list[float],
    *,
    lower: float,
    upper: float,
) -> list[float]:
    """Validate a two-number inclusive range from project config."""
    value = default if raw is None else raw
    if not isinstance(value, list) or len(value) != 2:
        raise ConfigError(f"project.{field_name} must be a list of [min, max]")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        raise ConfigError(f"project.{field_name} values must be numeric")
    if value[0] > value[1]:
        raise ConfigError(f"project.{field_name} minimum ({value[0]}) must be <= maximum ({value[1]})")
    if value[0] < lower or value[1] > upper:
        raise ConfigError(f"project.{field_name} must be within [{lower}, {upper}]")
    return list(value)


@overload
def _validated_optional_bool(raw: Any, path: str, *, default: bool) -> bool: ...


@overload
def _validated_optional_bool(raw: Any, path: str, *, default: None = None) -> bool | None: ...


def _validated_optional_bool(raw: Any, path: str, *, default: bool | None = None) -> bool | None:
    if raw is None:
        return default
    if not isinstance(raw, bool):
        raise ConfigError(f"{path} must be a boolean")
    return raw


def _validated_optional_nonnegative_int(raw: Any, path: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ConfigError(f"{path} must be an integer >= 0 or null")
    if raw < 0:
        raise ConfigError(f"{path} must be >= 0, got {raw}")
    return raw


def _validated_optional_positive_int(raw: Any, path: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ConfigError(f"{path} must be an integer > 0 or null")
    if raw <= 0:
        raise ConfigError(f"{path} must be > 0, got {raw}")
    return raw


def _validated_optional_float_range(raw: Any, path: str, *, lower: float, upper: float) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ConfigError(f"{path} must be a number between {lower} and {upper}")
    value = float(raw)
    if not lower <= value <= upper:
        raise ConfigError(f"{path} must be between {lower} and {upper}, got {raw}")
    return value


def _validated_compression_level(raw: Any, path: str) -> int:
    if raw is None:
        return 1
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ConfigError(f"{path} must be an integer between 0 and 9")
    if raw < 0 or raw > 9:
        raise ConfigError(f"{path} must be between 0 and 9, got {raw}")
    return raw


def _validated_mfdataset_batch_size(raw: Any, path: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip().lower() == "auto":
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ConfigError(f"{path} must be an integer >= 0, 'auto', or null")
    if raw < 0:
        raise ConfigError(f"{path} must be >= 0, got {raw}")
    return raw


def _build_io(raw: Any) -> IOConfig:
    if raw is None or raw == {}:
        return IOConfig()
    if not isinstance(raw, dict):
        raise ConfigError(f"project.io must be a mapping, got {type(raw).__name__}")
    _reject_unknown_keys(
        raw,
        {
            "netcdf_compression",
            "compression",
            "netcdf_compression_level",
            "compression_level",
            "mfdataset_batch_size",
            "mfdataset_auto_batch_min_files",
            "mfdataset_auto_batch_min_size_mb",
            "mfdataset_auto_batch_min_size",
            "mfdataset_auto_batch_max_size",
            "mfdataset_auto_batch_memory_fraction",
        },
        "project.io",
    )

    netcdf_compression = _validated_optional_bool(
        raw.get("netcdf_compression", raw.get("compression")),
        "project.io.netcdf_compression",
        default=False,
    )
    return IOConfig(
        netcdf_compression=bool(netcdf_compression),
        netcdf_compression_level=_validated_compression_level(
            raw.get("netcdf_compression_level", raw.get("compression_level")),
            "project.io.netcdf_compression_level",
        ),
        mfdataset_batch_size=_validated_mfdataset_batch_size(
            raw.get("mfdataset_batch_size"),
            "project.io.mfdataset_batch_size",
        ),
        mfdataset_auto_batch_min_files=_validated_optional_positive_int(
            raw.get("mfdataset_auto_batch_min_files"),
            "project.io.mfdataset_auto_batch_min_files",
        ),
        mfdataset_auto_batch_min_size_mb=_validated_optional_nonnegative_int(
            raw.get("mfdataset_auto_batch_min_size_mb"),
            "project.io.mfdataset_auto_batch_min_size_mb",
        ),
        mfdataset_auto_batch_min_size=_validated_optional_positive_int(
            raw.get("mfdataset_auto_batch_min_size"),
            "project.io.mfdataset_auto_batch_min_size",
        ),
        mfdataset_auto_batch_max_size=_validated_optional_positive_int(
            raw.get("mfdataset_auto_batch_max_size"),
            "project.io.mfdataset_auto_batch_max_size",
        ),
        mfdataset_auto_batch_memory_fraction=_validated_optional_float_range(
            raw.get("mfdataset_auto_batch_memory_fraction"),
            "project.io.mfdataset_auto_batch_memory_fraction",
            lower=0.01,
            upper=1.0,
        ),
    )


def _build_dask(raw: Any) -> DaskConfig:
    if raw is None or raw == {}:
        return DaskConfig()
    if not isinstance(raw, dict):
        raise ConfigError(f"project.dask must be a mapping, got {type(raw).__name__}")
    _reject_unknown_keys(
        raw,
        {
            "enabled",
            "scheduler",
            "n_workers",
            "workers",
            "threads_per_worker",
            "processes",
            "memory_limit",
            "dashboard_address",
            "local_directory",
        },
        "project.dask",
    )

    enabled = _validated_optional_bool(raw.get("enabled"), "project.dask.enabled", default=False)
    scheduler = _validated_optional_string(raw.get("scheduler"), "project.dask.scheduler")
    n_workers = _validated_optional_nonnegative_int(
        raw.get("n_workers", raw.get("workers")),
        "project.dask.n_workers",
    )
    threads_per_worker = _validated_optional_nonnegative_int(
        raw.get("threads_per_worker"),
        "project.dask.threads_per_worker",
    )
    processes = _validated_optional_bool(raw.get("processes"), "project.dask.processes", default=True)
    memory_limit = _validated_optional_string(raw.get("memory_limit", "auto"), "project.dask.memory_limit") or "auto"
    dashboard_address = _validated_optional_string(
        raw.get("dashboard_address"),
        "project.dask.dashboard_address",
    )
    local_directory = _validated_optional_string(raw.get("local_directory"), "project.dask.local_directory")

    return DaskConfig(
        enabled=bool(enabled),
        scheduler=scheduler,
        n_workers=n_workers,
        threads_per_worker=1 if threads_per_worker is None else threads_per_worker,
        processes=True if processes is None else processes,
        memory_limit=memory_limit,
        dashboard_address=dashboard_address,
        local_directory=local_directory,
    )


def _validate_years(years: Any, path: str) -> None:
    if not isinstance(years, list) or len(years) != 2:
        raise ConfigError(f"{path} must be a list of [start_year, end_year]")
    if not all(isinstance(y, int) and not isinstance(y, bool) for y in years):
        raise ConfigError(f"{path} must be integers, got {[type(y).__name__ for y in years]}")
    if years[0] > years[1]:
        raise ConfigError(f"{path} start year ({years[0]}) must be <= end year ({years[1]})")


def _validated_time_position(value: Any, path: str) -> str:
    from openbench.data.time_position import TIME_POSITIONS

    position = _validated_required_string(value, path).strip().lower()
    if position not in TIME_POSITIONS:
        raise ConfigError(f"{path} must be one of: {', '.join(TIME_POSITIONS)}")
    return position


def _validated_variables_mapping(raw: Any, path: str, *, reference: bool = False) -> dict[str, dict[str, Any]] | None:
    """Validate variable overrides; coverage windows apply only to references."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must be a mapping of variable name to override mapping")
    for var_name, override in raw.items():
        if not isinstance(var_name, str):
            raise ConfigError(f"{path} keys must be variable names (strings)")
        if not isinstance(override, dict):
            raise ConfigError(f"{path}.{var_name} must be a mapping")
        if not reference and "vertical_datum" in override:
            raise ConfigError(
                f"{path}.{var_name}.vertical_datum is reference-only; configure it on "
                "Water_Surface_Elevation station observations, not simulation"
            )
        allowed = _VARIABLE_OVERRIDE_KEYS | (
            {"years", "vertical_datum"} if reference else {"stream", "station_mapping"}
        )
        _reject_unknown_keys(override, allowed, f"{path}.{var_name}")
        if "timezone" in override:
            _validated_optional_number(override["timezone"], f"{path}.{var_name}.timezone")
        if "station_mapping" in override:
            spec = override["station_mapping"]
            key = f"{path}.{var_name}.station_mapping"
            if not isinstance(spec, dict) or ("file" in spec) == ("reference_id_var" in spec):
                raise ConfigError(f"{key} must specify exactly one of file or reference_id_var")
            _reject_unknown_keys(spec, {"file", "id_var", "reference_id_var"}, key)
            if "reference_id_var" in spec and "id_var" not in spec:
                raise ConfigError(f"{key}.reference_id_var requires id_var")
            for field, value in spec.items():
                _validated_required_string(value, f"{key}.{field}")
        # A null variable window clears the catalog binding and inherits its dataset window.
        if "years" in override and override["years"] is not None:
            _validate_years(override["years"], f"{path}.{var_name}.years")
        if "vertical_datum" in override:
            from openbench.data.vertical_datum import normalize_vertical_datum_spec

            try:
                normalize_vertical_datum_spec(override["vertical_datum"], context=f"{path}.{var_name}.vertical_datum")
            except ValueError as exc:
                raise ConfigError(str(exc)) from exc
        accumulated = override.get("accumulated")
        if accumulated is not None and str(accumulated).strip().lower() not in ("year", "day", "run"):
            raise ConfigError(f"{path}.{var_name}.accumulated must be 'year', 'day', or 'run', got {accumulated!r}")
        if "pressure_level" in override and override["pressure_level"] is not None:
            pl = override["pressure_level"]
            if (
                isinstance(pl, bool)
                or not isinstance(pl, (int, float))
                or not math.isfinite(float(pl))
                or float(pl) <= 0
            ):
                raise ConfigError(
                    f"{path}.{var_name}.pressure_level must be a positive finite number in hPa, got {pl!r}"
                )
        if "filter_by_keys" in override and override["filter_by_keys"] is not None:
            if not isinstance(override["filter_by_keys"], dict):
                raise ConfigError(f"{path}.{var_name}.filter_by_keys must be a mapping")
        fallbacks = override.get("fallbacks")
        if fallbacks is not None:
            if not isinstance(fallbacks, list):
                raise ConfigError(f"{path}.{var_name}.fallbacks must be a list")
            for index, fallback in enumerate(fallbacks):
                if not isinstance(fallback, dict):
                    raise ConfigError(f"{path}.{var_name}.fallbacks[{index}] must be a mapping")
                _reject_unknown_keys(
                    fallback,
                    {"varname", "varunit", "convert"},
                    f"{path}.{var_name}.fallbacks[{index}]",
                )
    variables = _canonicalize_variable_mapping_keys(raw, {}, path=path) or {}
    for name, fields in variables.items():
        if "time_position" in fields:
            position = _validated_time_position(fields["time_position"], f"{path}.{name}.time_position")
            variables[name] = {**fields, "time_position": position}
    return variables


def _validated_required_string(raw: Any, path: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ConfigError(f"{path} must be a non-empty string")
    return raw


def _validated_optional_string(raw: Any, path: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ConfigError(f"{path} must be a string")
    return raw


def _validated_optional_string_list(raw: Any, path: str) -> list[str] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ConfigError(f"{path} must be a list of strings")
    for idx, item in enumerate(raw):
        if not isinstance(item, str):
            raise ConfigError(f"{path}[{idx}] must be a string")
    return list(raw)


def _validated_optional_choice(raw: Any, path: str, choices: set[str]) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ConfigError(f"{path} must be a string")
    if raw.lower() not in choices:
        valid = ", ".join(sorted(choices))
        raise ConfigError(f"{path} must be one of: {valid}")
    return raw.lower()


def validated_cama_allocation_mode(raw: Any) -> str:
    return _validated_optional_choice(raw, "project.cama_allocation_mode", {"multi", "single"}) or "multi"


def _normalized_optional_lower_choice(raw: Any, path: str, choices: set[str]) -> Any:
    if raw is None:
        return None
    if isinstance(raw, str) and raw.lower() in choices:
        return raw.lower()
    return raw


_TIM_RES_CANONICAL = {v.lower(): v for v in VALID_TIM_RES_VALUES}


def _validated_optional_tim_res(raw: Any, path: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ConfigError(f"{path} must be a string")
    # Match `_validated_optional_choice` behaviour: accept any case but
    # return the canonical Title-case form. Otherwise users would have
    # `data_type: GRID` accepted but `tim_res: month` rejected, which is
    # arbitrary and surprising.
    canonical = _TIM_RES_CANONICAL.get(raw.lower())
    if canonical is not None:
        return canonical
    if _MULTI_MONTH_RE.fullmatch(raw):
        return raw
    if hour_match := _MULTI_HOUR_RE.fullmatch(raw):
        return f"{int(hour_match.group(1))}Hour"
    valid = ", ".join([*sorted(VALID_TIM_RES_VALUES), "Nmonth", "Nhour"])
    raise ConfigError(f"{path} must be a supported time resolution: {valid}")


def _validated_optional_positive_number(raw: Any, path: str) -> float | int | None:
    if raw is None:
        return None
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        raise ConfigError(f"{path} must be a positive number")
    if raw <= 0:
        raise ConfigError(f"{path} must be a positive number")
    return raw


def _validated_optional_number(raw: Any, path: str) -> float | int | None:
    if raw is None:
        return None
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        raise ConfigError(f"{path} must be a number")
    if not math.isfinite(raw):
        raise ConfigError(f"{path} must be finite")
    return raw


def load_config(path: str | Path) -> OpenBenchConfig:
    """Load and validate an openbench.yaml config file.

    Args:
        path: Path to the YAML config file.

    Returns:
        Validated OpenBenchConfig instance.

    Raises:
        ConfigError: If the file is invalid or validation fails.
    """
    path = Path(path)

    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")

    if path.suffix.lower() not in (".yaml", ".yml"):
        raise ConfigError(
            f"Only YAML config files are supported (got {path.suffix}). "
            "Use 'openbench migrate' to convert old JSON/NML configs."
        )

    resolved_path = path.resolve()
    include_roots = _include_roots_for_config(resolved_path)
    _INCLUDE_LOCK.acquire()
    try:
        _INCLUDE_STACK.append(resolved_path)
        _INCLUDE_ROOTS_STACK.append(include_roots)
        with open(resolved_path, encoding="utf-8-sig") as f:
            raw = yaml.load(f, Loader=_IncludeLoader)
    except (OSError, UnicodeError) as e:
        raise ConfigError(f"Failed to read config file {path}: {e}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"YAML parse error in {path}: {e}") from e
    finally:
        if _INCLUDE_STACK and _INCLUDE_STACK[-1] == resolved_path:
            _INCLUDE_STACK.pop()
        if _INCLUDE_ROOTS_STACK and _INCLUDE_ROOTS_STACK[-1] == include_roots:
            _INCLUDE_ROOTS_STACK.pop()
        _INCLUDE_LOCK.release()

    if not isinstance(raw, dict):
        raise ConfigError(f"Config file must be a YAML mapping, got {type(raw).__name__}")

    return _build_config(raw)


def collect_include_files(path: str | Path) -> list[Path]:
    """Return resolved files referenced by YAML ``!include`` tags.

    This uses the same loader, path trust roots, glob expansion, and recursion
    checks as load_config(), but does not validate the OpenBench schema. It is
    meant for callers such as the GUI remote runner that need to stage exactly
    the files the active config includes.
    """
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    if path.suffix.lower() not in (".yaml", ".yml"):
        raise ConfigError(f"Only YAML config files are supported (got {path.suffix}).")

    resolved_path = path.resolve()
    include_roots = _include_roots_for_config(resolved_path)
    included: list[Path] = []
    _INCLUDE_LOCK.acquire()
    try:
        _INCLUDE_STACK.append(resolved_path)
        _INCLUDE_ROOTS_STACK.append(include_roots)
        _INCLUDE_COLLECTOR_STACK.append(included)
        with open(resolved_path, encoding="utf-8-sig") as f:
            yaml.load(f, Loader=_IncludeLoader)
    except (OSError, UnicodeError) as e:
        raise ConfigError(f"Failed to read config file {path}: {e}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"YAML parse error in {path}: {e}") from e
    finally:
        if _INCLUDE_COLLECTOR_STACK and _INCLUDE_COLLECTOR_STACK[-1] is included:
            _INCLUDE_COLLECTOR_STACK.pop()
        if _INCLUDE_STACK and _INCLUDE_STACK[-1] == resolved_path:
            _INCLUDE_STACK.pop()
        if _INCLUDE_ROOTS_STACK and _INCLUDE_ROOTS_STACK[-1] == include_roots:
            _INCLUDE_ROOTS_STACK.pop()
        _INCLUDE_LOCK.release()

    return included


def _build_config(raw: dict[str, Any]) -> OpenBenchConfig:
    """Build and validate an OpenBenchConfig from a raw dict."""
    _reject_unknown_keys(raw, _TOP_LEVEL_KEYS)

    if "project" not in raw:
        raise ConfigError("Missing required section: 'project'")
    if not isinstance(raw["project"], dict):
        raise ConfigError("'project' must be a mapping")

    # Backward compatibility: merge old 'options' section into project
    raw_project = dict(raw["project"])
    if "options" in raw:
        if not isinstance(raw["options"], dict):
            raise ConfigError("'options' must be a mapping")
        _reject_unknown_keys(raw["options"], _PROJECT_KEYS | {"data_root"}, "options")
        migrated_keys = [k for k in raw["options"] if k != "data_root" and k not in raw_project]
        if migrated_keys:
            logger.warning(
                "Deprecated 'options' section detected — migrating keys %s into 'project'. "
                "Please move them to 'project' directly or run 'openbench migrate'.",
                migrated_keys,
            )
        for key, value in raw["options"].items():
            if key != "data_root" and key not in raw_project:
                raw_project[key] = value

    # Backward compatibility: merge old comparison resolution fields into project
    raw_comparison = raw.get("comparison", {}) or {}
    migrated_comp = [
        k for k in ("tim_res", "grid_res", "timezone", "weight") if k in raw_comparison and k not in raw_project
    ]
    if migrated_comp:
        logger.warning(
            "Deprecated comparison-level keys %s detected — migrating into 'project'. "
            "Please move them to 'project' directly or run 'openbench migrate'.",
            migrated_comp,
        )
    for key in ("tim_res", "grid_res", "timezone", "weight"):
        if key in raw_comparison and key not in raw_project:
            raw_project[key] = raw_comparison[key]

    project = _build_project(raw_project)

    if "evaluation" not in raw:
        raise ConfigError("Missing required section: 'evaluation'")
    if not isinstance(raw["evaluation"], dict):
        raise ConfigError("'evaluation' must be a mapping")
    evaluation = _build_evaluation(raw["evaluation"])
    evaluation_lookup = _evaluation_variable_lookup(evaluation.variables)

    if "reference" not in raw:
        raise ConfigError("Missing required section: 'reference'")
    if not isinstance(raw["reference"], dict):
        raise ConfigError("'reference' must be a mapping")
    raw_reference = dict(raw["reference"])
    # Backward compatibility: old options.data_root → reference.data_root
    if "data_root" not in raw_reference:
        old_data_root = (raw.get("options") or {}).get("data_root")
        if old_data_root:
            logger.warning(
                "Deprecated 'options.data_root' detected — migrating to 'reference.data_root'. "
                "Please move it to 'reference.data_root' directly or run 'openbench migrate'.",
            )
            raw_reference["data_root"] = old_data_root
    reference = _build_reference(raw_reference, evaluation_lookup)

    for var in evaluation.variables:
        if var not in reference.sources:
            raise ConfigError(
                f"Variable '{var}' is in evaluation.variables but has no entry in 'reference'. "
                f"Add: reference.{var}: <source_name>"
            )

    if "simulation" not in raw:
        raise ConfigError("Missing required section: 'simulation'")
    if not isinstance(raw["simulation"], dict):
        raise ConfigError("'simulation' must be a mapping")
    simulation = _build_simulation(raw["simulation"])
    for label, entry in simulation.items():
        entry.variables = _canonicalize_variable_mapping_keys(
            entry.variables,
            evaluation_lookup,
            path=f"simulation.{label}.variables",
        )
        if entry.streams and len(entry.streams) > 1 and not entry.mpas:
            from openbench.config.adapter import simulation_file_layout
            from openbench.data.registry.manager import get_registry

            profile = get_registry().get_model(entry.model)
            for variable in evaluation.variables:
                simulation_file_layout(entry, profile, variable, inspect_files=False)

    metrics = _validated_optional_string_list(raw.get("metrics"), "metrics")
    scores = _validated_optional_string_list(raw.get("scores"), "scores")
    if metrics == [] and scores == []:
        raise ConfigError("metrics and scores cannot both be empty; select at least one evaluation output")
    comparison = _build_comparison(raw.get("comparison", {}))
    statistics = _build_statistics(raw.get("statistics", {}))

    return OpenBenchConfig(
        project=project,
        evaluation=evaluation,
        reference=reference,
        simulation=simulation,
        metrics=metrics,
        scores=scores,
        comparison=comparison,
        statistics=statistics,
    )


def _validated_date_range(raw: Any, path: str, *, timezone=0) -> tuple[list[str], Any, Any]:
    """Validate an ISO [start, end] date/datetime range and return normalized strings and timestamps."""
    import pandas as pd

    if not isinstance(raw, list) or len(raw) != 2:
        raise ConfigError(f"{path} must be a list of two ISO date/datetime strings [start, end]")
    start_raw, end_raw = raw
    if not isinstance(start_raw, str) or not start_raw.strip():
        raise ConfigError(f"{path}[0] must be a non-empty ISO date/datetime string")
    if not isinstance(end_raw, str) or not end_raw.strip():
        raise ConfigError(f"{path}[1] must be a non-empty ISO date/datetime string")
    start_str, end_str = start_raw.strip(), end_raw.strip()
    try:
        start_ts = pd.Timestamp(start_str)
    except Exception as exc:
        raise ConfigError(f"{path}[0] is not a valid ISO date/datetime: {start_str!r}") from exc
    try:
        end_ts = pd.Timestamp(end_str)
    except Exception as exc:
        raise ConfigError(f"{path}[1] is not a valid ISO date/datetime: {end_str!r}") from exc
    if pd.isna(start_ts) or pd.isna(end_ts):
        raise ConfigError(f"{path} must contain valid ISO dates, not NaT: {raw!r}")
    if start_ts.tzinfo is not None:
        start_ts = start_ts.tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=timezone)
        if timezone:
            start_str = start_ts.isoformat()
    if end_ts.tzinfo is not None:
        end_ts = end_ts.tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=timezone)
        if timezone:
            end_str = end_ts.isoformat()
    # Both the init wizard and loader derive years from the effective project window.
    from openbench.data._processing_transforms import effective_date_bounds

    labels = [start_str, end_str]
    start, end = effective_date_bounds(start_ts.year, end_ts.year, labels)
    if start is None or end is None:
        raise ConfigError(f"{path} start ({start_str}) must be <= end ({end_str})")
    return labels, start, end


def _build_project(raw: dict[str, Any]) -> ProjectConfig:
    """Build and validate ProjectConfig (includes former options fields)."""
    _reject_unknown_keys(raw, _PROJECT_KEYS, "project")

    for key in ("name", "output_dir"):
        if key not in raw:
            raise ConfigError(f"Missing required field: project.{key}")

    name = raw["name"]
    if not is_simple_project_name(name):
        raise ConfigError("project.name must be a simple directory name, not a path.")

    timezone = _validated_optional_number(raw.get("timezone"), "project.timezone")
    years = raw.get("years")
    if years is not None:
        _validate_years(years, "project.years")
    date_range: list[str] | None = None
    if raw.get("date_range") is not None:
        date_range, dr_start, dr_end = _validated_date_range(
            raw["date_range"], "project.date_range", timezone=timezone or 0
        )
        if years is None:
            years = [int(dr_start.year), int(dr_end.year)]
        elif dr_start.year < years[0] or dr_end.year > years[1]:
            raise ConfigError(
                f"project.date_range ({date_range[0]}..{date_range[1]}) falls outside project.years ({years})"
            )
    if years is None:
        raise ConfigError("Missing required field: project.years")

    time_alignment = raw.get("time_alignment", "intersection")
    if time_alignment not in VALID_TIME_ALIGNMENTS:
        raise ConfigError(f"project.time_alignment must be one of {VALID_TIME_ALIGNMENTS}, got '{time_alignment}'")

    num_cores = raw.get("num_cores")
    if num_cores is not None:
        if isinstance(num_cores, bool) or not isinstance(num_cores, int):
            raise ConfigError(f"project.num_cores must be an integer >= 0 or null, got {type(num_cores).__name__}")
        if num_cores < 0:
            raise ConfigError(f"project.num_cores must be >= 0, got {num_cores}")

    lat_range = _validated_numeric_pair(
        raw.get("lat_range"),
        "lat_range",
        [-90.0, 90.0],
        lower=-90.0,
        upper=90.0,
    )
    lon_range = _validated_numeric_pair(
        raw.get("lon_range"),
        "lon_range",
        [-180.0, 180.0],
        lower=-180.0,
        upper=180.0,
    )
    basin_mask = _validated_optional_string(raw.get("basin_mask"), "project.basin_mask")
    if basin_mask is not None:
        if not basin_mask.strip():
            raise ConfigError("project.basin_mask must be a non-empty path")
        basin_mask = Path(os.path.expandvars(basin_mask)).expanduser().as_posix()

    min_year_raw = raw.get("min_year_threshold", 0)
    if min_year_raw is None:
        min_year_threshold: int | float = 0
    elif isinstance(min_year_raw, bool) or not isinstance(min_year_raw, (int, float)):
        raise ConfigError(
            f"project.min_year_threshold must be a non-negative number or null, got {type(min_year_raw).__name__}"
        )
    elif min_year_raw < 0:
        raise ConfigError(f"project.min_year_threshold must be >= 0, got {min_year_raw}")
    else:
        min_year_threshold = min_year_raw
    forecast_threshold = raw.get("forecast_threshold")
    if forecast_threshold is not None:
        if isinstance(forecast_threshold, list):
            if not forecast_threshold:
                raise ConfigError("project.forecast_threshold list must not be empty")
            parsed_thr: list[float] = []
            for item in forecast_threshold:
                if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                    raise ConfigError(f"project.forecast_threshold entries must be finite numbers, got {item!r}")
                val = float(item)
                if val not in parsed_thr:
                    parsed_thr.append(val)
            forecast_threshold = parsed_thr[0] if len(parsed_thr) == 1 else parsed_thr
        else:
            if isinstance(forecast_threshold, bool) or not isinstance(forecast_threshold, (int, float)):
                raise ConfigError(
                    "project.forecast_threshold must be a finite number, list of finite numbers, or null, "
                    f"got {type(forecast_threshold).__name__}"
                )
            if not math.isfinite(float(forecast_threshold)):
                raise ConfigError(f"project.forecast_threshold must be finite, got {forecast_threshold!r}")
            forecast_threshold = float(forecast_threshold)
    fss_window = raw.get("fss_window")
    if fss_window is not None:
        if isinstance(fss_window, list):
            if not fss_window:
                raise ConfigError("project.fss_window list must not be empty")
            parsed_win: list[int] = []
            for item in fss_window:
                if isinstance(item, bool) or not isinstance(item, int) or item < 1 or item % 2 == 0:
                    raise ConfigError(f"project.fss_window entries must be positive odd integers, got {item!r}")
                if item not in parsed_win:
                    parsed_win.append(item)
            fss_window = parsed_win[0] if len(parsed_win) == 1 else parsed_win
        elif isinstance(fss_window, bool) or not isinstance(fss_window, int) or fss_window < 1 or fss_window % 2 == 0:
            raise ConfigError(
                f"project.fss_window must be a positive odd integer, list of odd integers, or null, got {fss_window!r}"
            )
    return ProjectConfig(
        name=str(name),
        # Expand $VAR and ~ first; without expandvars, `output_dir: $SCRATCH/results` would be taken
        # literally and fail at directory creation time on HPC.
        output_dir=str(Path(os.path.expandvars(str(raw["output_dir"]))).expanduser()),
        years=years,
        date_range=date_range,
        min_year_threshold=min_year_threshold,
        lat_range=lat_range,
        lon_range=lon_range,
        basin_mask=basin_mask,
        cama_allocation_mode=validated_cama_allocation_mode(raw.get("cama_allocation_mode")),
        streamflow_max_hii=_validated_optional_float_range(
            raw.get("streamflow_max_hii"), "project.streamflow_max_hii", lower=0.0, upper=10.0
        ),
        forecast_threshold=forecast_threshold,
        fss_window=fss_window,
        tim_res=_validated_optional_tim_res(raw.get("tim_res"), "project.tim_res"),
        grid_res=_validated_optional_positive_number(raw.get("grid_res"), "project.grid_res"),
        timezone=timezone,
        weight=_validated_optional_choice(raw.get("weight"), "project.weight", VALID_PROJECT_WEIGHTS),
        # Runtime
        num_cores=num_cores,
        time_alignment=time_alignment,
        regrid_backend=_validated_optional_choice(
            raw.get("regrid_backend"),
            "project.regrid_backend",
            VALID_REGRID_BACKENDS,
        )
        or "openbench_conservative",
        unified_mask=_validated_optional_bool(raw.get("unified_mask"), "project.unified_mask", default=True),
        generate_report=_validated_optional_bool(raw.get("generate_report"), "project.generate_report", default=True),
        standalone_report=_validated_optional_bool(
            raw.get("standalone_report"), "project.standalone_report", default=False
        ),
        station_plots=_validated_optional_bool(raw.get("station_plots"), "project.station_plots", default=True),
        # Groupby
        IGBP_groupby=_validated_optional_bool(raw.get("IGBP_groupby"), "project.IGBP_groupby", default=False),
        PFT_groupby=_validated_optional_bool(raw.get("PFT_groupby"), "project.PFT_groupby", default=False),
        climate_zone_groupby=_validated_optional_bool(
            raw.get("climate_zone_groupby"), "project.climate_zone_groupby", default=False
        ),
        # Advanced
        debug_mode=_validated_optional_bool(raw.get("debug_mode"), "project.debug_mode", default=False),
        only_drawing=_validated_optional_bool(raw.get("only_drawing"), "project.only_drawing", default=False),
        force=_validated_optional_bool(raw.get("force"), "project.force", default=False),
        strict_reference=_validated_optional_bool(
            raw.get("strict_reference"), "project.strict_reference", default=False
        ),
        dask=_build_dask(raw.get("dask")),
        io=_build_io(raw.get("io")),
    )


def _build_evaluation(raw: dict[str, Any]) -> EvaluationConfig:
    """Build and validate EvaluationConfig."""
    _reject_unknown_keys(raw, {"variables", "climatology"}, "evaluation")
    if "variables" not in raw:
        raise ConfigError("Missing required field: evaluation.variables")
    variables = raw["variables"]
    if not isinstance(variables, list) or len(variables) == 0:
        raise ConfigError("evaluation.variables must be a non-empty list")
    _evaluation_variable_lookup(variables)
    climatology: dict[str, str] | None = None
    if raw.get("climatology") is not None:
        raw_clim = raw["climatology"]
        if not isinstance(raw_clim, dict):
            raise ConfigError("evaluation.climatology must be a mapping of variable name to NetCDF path")
        climatology = {}
        for var_name, clim_path in raw_clim.items():
            key = canonical_variable_name(str(var_name))
            raw_path = _validated_required_string(clim_path, f"evaluation.climatology.{var_name}")
            climatology[key] = os.path.expanduser(os.path.expandvars(raw_path))
    return EvaluationConfig(
        variables=list(dict.fromkeys(canonical_variable_name(var) for var in variables)),
        climatology=climatology or None,
    )


_UNSAFE_SOURCE_CHARS = set('<>:"/\\|?*')
_WINDOWS_RESERVED_SOURCE_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def _validate_path_safe_source_name(source: str, path: str) -> str:
    text = source.strip()
    if not text:
        raise ConfigError(f"{path} must not be empty")
    if source != text or (
        any(ch in _UNSAFE_SOURCE_CHARS or ord(ch) < 32 for ch in text)
        or text.endswith((".",))
        or text.split(".", 1)[0].upper() in _WINDOWS_RESERVED_SOURCE_NAMES
    ):
        raise ConfigError(f"{path} must be a path-safe source name")
    return text


def _validate_reference_overrides(raw: Any) -> dict[str, dict[str, Any]]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError("reference.overrides must be a mapping")
    allowed_dataset = {
        "root_dir",
        "data_type",
        "tim_res",
        "time_position",
        "data_groupby",
        "timezone",
        "years",
        "grid_res",
        "fulllist",
        "variables",
    }
    result: dict[str, dict[str, Any]] = {}
    for source, override in raw.items():
        safe_source = _validate_path_safe_source_name(str(source), f"reference.overrides.{source}")
        if not isinstance(override, dict):
            raise ConfigError(f"reference.overrides.{source} must be a mapping")
        _reject_unknown_keys(override, allowed_dataset, f"reference.overrides.{source}")
        if "root_dir" in override:
            _validated_required_string(override["root_dir"], f"reference.overrides.{source}.root_dir")
        if override.get("years") is not None:
            _validate_years(override["years"], f"reference.overrides.{source}.years")
        if "timezone" in override:
            _validated_optional_number(override["timezone"], f"reference.overrides.{source}.timezone")
        variables = override.get("variables")
        result[safe_source] = dict(override)
        if "time_position" in override:
            result[safe_source]["time_position"] = _validated_time_position(
                override["time_position"], f"reference.overrides.{source}.time_position"
            )
        # Legacy dataset null means no override, unlike a variable null which clears its binding.
        if override.get("years") is None:
            result[safe_source].pop("years", None)
        if variables is not None:
            result[safe_source]["variables"] = _validated_variables_mapping(
                variables, f"reference.overrides.{source}.variables", reference=True
            )
    return result


def _validate_zenodo_fingerprint(entry: dict[str, Any], path: str) -> tuple[int, str]:
    size = entry["size"]
    if type(size) is not int or size <= 0:
        raise ConfigError(f"{path}.size must be a positive integer")
    sha256 = entry["sha256"]
    if not isinstance(sha256, str) or not re.fullmatch(r"[0-9A-Fa-f]{64}", sha256):
        raise ConfigError(f"{path}.sha256 must be a 64-character hexadecimal digest")
    return size, sha256.lower()


def _validate_zenodo_file(entry: dict[str, Any], record_id: int, path: str) -> ZenodoFile:
    size, sha256 = _validate_zenodo_fingerprint(entry, path)
    filename = entry["filename"]
    if not isinstance(filename, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.(?i:nc4?)", filename):
        raise ConfigError(f"{path}.filename must be a plain NetCDF filename")
    _validate_path_safe_source_name(filename, f"{path}.filename")
    if "archive" in entry:
        archive = entry["archive"]
        if "parts" in entry or not isinstance(archive, dict) or set(archive) != _ZENODO_FILE_FIELDS:
            raise ConfigError(f"{path}.archive requires filename, size and sha256 without parts")
        name = archive["filename"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.(?i:zip)", name):
            raise ConfigError(f"{path}.archive.filename must be a plain ZIP filename")
        _validate_path_safe_source_name(name, f"{path}.archive.filename")
        payload = ZenodoFile(record_id, name, *_validate_zenodo_fingerprint(archive, f"{path}.archive"))
        return ZenodoFile(record_id, filename, size, sha256, archive=payload)
    if "parts" not in entry:
        return ZenodoFile(record_id, filename, size, sha256)

    entries = entry["parts"]
    if not isinstance(entries, list) or not 2 <= len(entries) <= 99:
        raise ConfigError(f"{path}.parts must contain between 2 and 99 objects")
    parts = []
    for index, part in enumerate(entries, start=1):
        part_path = f"{path}.parts[{index}]"
        if not isinstance(part, dict) or set(part) != {"size", "sha256"}:
            raise ConfigError(f"{part_path} requires size and sha256")
        part_size, part_sha256 = _validate_zenodo_fingerprint(part, part_path)
        parts.append(ZenodoFile(record_id, f"{filename}.part{index:02d}", part_size, part_sha256))
    if sum(part.size for part in parts) != size:
        raise ConfigError(f"{path}.parts sizes must add up to {size} bytes")
    return ZenodoFile(record_id, filename, size, sha256, tuple(parts))


_ZENODO_FILE_FIELDS = {"filename", "size", "sha256"}


def _validate_zenodo_years(years: Any, record_id: int, path: str) -> dict[int, ZenodoFile]:
    if not isinstance(years, dict) or not years:
        raise ConfigError(f"{path}.years must be a non-empty mapping")
    annual_files: dict[int, ZenodoFile] = {}
    filenames: set[str] = set()
    for year, file_entry in years.items():
        if isinstance(year, str) and re.fullmatch(r"[0-9]{4}", year):
            year = int(year)
        if type(year) is not int or not 1000 <= year <= 9999:
            raise ConfigError(f"{path}.years keys must be four-digit years")
        if year in annual_files:
            raise ConfigError(f"{path}.years contains duplicate year {year}")
        file_path = f"{path}.years.{year}"
        if not isinstance(file_entry, dict) or set(file_entry) not in (
            _ZENODO_FILE_FIELDS,
            _ZENODO_FILE_FIELDS | {"parts"},
        ):
            raise ConfigError(f"{file_path} requires filename, size and sha256 with optional parts")
        file = _validate_zenodo_file(file_entry, record_id, file_path)
        filename_key = file.filename.casefold()
        if filename_key in filenames:
            raise ConfigError(f"{file_path} has duplicate filename {file.filename}")
        filenames.add(filename_key)
        annual_files[year] = file
    return annual_files


def _validate_zenodo_concept_doi(doi, path: str) -> str:
    if isinstance(doi, str):
        doi = doi.strip().removeprefix("https://doi.org/")
    if not isinstance(doi, str) or not re.fullmatch(r"10\.5281/zenodo\.[1-9][0-9]{0,18}", doi):
        raise ConfigError(f"{path} must be a Zenodo Concept DOI or DOI URL")
    return doi


def _validate_zenodo_concepts(entry, evaluation_lookup: dict[str, str], path: str, *, fallback=False) -> ZenodoConcepts:
    variables = entry["variables"]
    if not isinstance(variables, dict) or not variables:
        raise ConfigError(f"{path}.variables must be a non-empty mapping")
    normalized: dict[str, ZenodoConceptOptions] = {}
    doi_keys = {"concept_doi", "concept_dois"}
    permitted = doi_keys | {"manifest_dataset"}
    if fallback:
        permitted.update({"grid_res", "annual_cache", "annual_prefix", "last_month"})
    for variable, value in variables.items():
        if not isinstance(variable, str) or not variable.strip():
            raise ConfigError(f"{path}.variables keys must be variable names")
        variable_path = f"{path}.variables.{variable}"
        if not isinstance(value, dict) or len(set(value) & doi_keys) != 1 or set(value) - permitted:
            raise ConfigError(
                f"{variable_path} requires either concept_doi or concept_dois and allows manifest_dataset"
            )
        if "concept_doi" in value:
            normalized[variable] = {
                "concept_doi": _validate_zenodo_concept_doi(value["concept_doi"], f"{variable_path}.concept_doi")
            }
        else:
            dois = value["concept_dois"]
            doi_path = f"{variable_path}.concept_dois"
            if not isinstance(dois, list) or len(dois) < 2:
                raise ConfigError(f"{doi_path} must be a list of at least two Concept DOIs")
            normalized_dois = [
                _validate_zenodo_concept_doi(doi, f"{doi_path}[{index}]") for index, doi in enumerate(dois)
            ]
            if len(set(normalized_dois)) != len(normalized_dois):
                raise ConfigError(f"{doi_path} contains duplicate Concept DOIs")
            normalized[variable] = {"concept_dois": normalized_dois}
        if "manifest_dataset" in value:
            source = value["manifest_dataset"]
            source_path = f"{variable_path}.manifest_dataset"
            if not isinstance(source, str):
                raise ConfigError(f"{source_path} must be a dataset name")
            normalized[variable]["manifest_dataset"] = _validate_path_safe_source_name(source, source_path)
        if "grid_res" in value:
            grid_res = value["grid_res"]
            if type(grid_res) not in (int, float) or not 0 < grid_res <= 180:
                raise ConfigError(f"{variable_path}.grid_res must be a grid spacing in degrees")
            normalized[variable]["grid_res"] = float(grid_res)
        if "annual_cache" in value:
            if type(value["annual_cache"]) is not bool:
                raise ConfigError(f"{variable_path}.annual_cache must be a boolean")
            normalized[variable]["annual_cache"] = value["annual_cache"]
        if "annual_prefix" in value:
            prefix = value["annual_prefix"]
            if (
                not normalized[variable].get("annual_cache")
                or not isinstance(prefix, str)
                or re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", prefix) is None
            ):
                raise ConfigError(f"{variable_path}.annual_prefix requires annual_cache and a plain filename prefix")
            normalized[variable]["annual_prefix"] = prefix
        if "last_month" in value:
            last = value["last_month"]
            if (
                not normalized[variable].get("annual_cache")
                or not isinstance(last, str)
                or re.fullmatch(r"[1-9][0-9]{3}-(0[1-9]|1[0-2])", last) is None
            ):
                raise ConfigError(f"{variable_path}.last_month requires annual_cache and a YYYY-MM date")
            normalized[variable]["last_month"] = last
    canonical = _canonicalize_variable_mapping_keys(normalized, evaluation_lookup, path=f"{path}.variables")
    return ZenodoConcepts(canonical or {}, fallback=fallback)


def load_zenodo_catalog(evaluation_lookup: dict[str, str] | None = None) -> dict[str, ZenodoConcepts]:
    """Read the bundled download options without resolving any DOIs."""
    catalog = files("openbench.config").joinpath("zenodo_catalog.yaml")
    entries = yaml.safe_load(catalog.read_text(encoding="utf-8"))
    return {
        name: _validate_zenodo_concepts(entry, evaluation_lookup or {}, name, fallback=True)
        for name, entry in entries.items()
    }


def _validate_zenodo_files(
    raw: Any, evaluation_lookup: dict[str, str]
) -> dict[str, ZenodoFile | dict[int, ZenodoFile] | ZenodoConcepts]:
    if raw == "auto":
        return dict(load_zenodo_catalog(evaluation_lookup))
    if not isinstance(raw, dict):
        raise ConfigError("reference.zenodo must be auto or map resolved dataset names to Zenodo files")
    result: dict[str, ZenodoFile | dict[int, ZenodoFile] | ZenodoConcepts] = {}
    for name, entry in raw.items():
        if not isinstance(name, str):
            raise ConfigError("reference.zenodo keys must be resolved dataset names")
        path = f"reference.zenodo.{name}"
        _validate_path_safe_source_name(name, path)
        if isinstance(entry, dict) and set(entry) == {"variables"}:
            result[name] = _validate_zenodo_concepts(entry, evaluation_lookup, path)
            continue
        if not isinstance(entry, dict) or set(entry) not in (
            _ZENODO_FILE_FIELDS | {"record_id"},
            {"record_id", "years"},
        ):
            raise ConfigError(
                f"{path} requires record_id with either filename, size and sha256 or a years mapping, "
                "or variables with concept_doi or concept_dois"
            )
        record_id = entry["record_id"]
        if type(record_id) is not int or record_id <= 0:
            raise ConfigError(f"{path}.record_id must be a positive integer")
        if "years" in entry:
            result[name] = _validate_zenodo_years(entry["years"], record_id, path)
        else:
            result[name] = _validate_zenodo_file(entry, record_id, path)
    return result


def _build_reference(raw: Any, evaluation_lookup: dict[str, str]) -> ReferenceConfig:
    """Build ReferenceConfig: extract data_root, treat rest as variable→source mappings.

    Each variable's value may be a single source string OR a list of source
    strings (multi-reference comparison, matching v2.x behavior). Comma-
    separated strings (from old Fortran namelist migration) are auto-split.
    """
    if not isinstance(raw, dict):
        raise ConfigError("'reference' must be a mapping")

    raw_copy = dict(raw)
    data_root = raw_copy.pop("data_root", None)
    overrides = _validate_reference_overrides(raw_copy.pop("overrides", None))
    zenodo = _validate_zenodo_files(raw_copy.pop("zenodo", {}), evaluation_lookup)
    if data_root is not None:
        if not isinstance(data_root, str):
            raise ConfigError(f"reference.data_root must be a string, got {type(data_root).__name__}")
        data_root = data_root.strip()
        if not data_root:
            raise ConfigError("reference.data_root must not be empty")

    # Remaining keys are variable → source mappings (str or list[str])
    sources: dict[str, str | list[str]] = {}
    for key, value in raw_copy.items():
        if isinstance(value, str):
            # Auto-split comma-separated strings (legacy NML form)
            if "," in value:
                parts = [_validate_path_safe_source_name(s, f"reference.{key}") for s in value.split(",") if s.strip()]
                if not parts:
                    raise ConfigError(f"reference.{key} must include at least one source name")
                if len(set(map(str.lower, parts))) != len(parts):
                    raise ConfigError(f"reference.{key} contains duplicate reference source")
                sources[key] = parts if len(parts) > 1 else parts[0]
            else:
                sources[key] = _validate_path_safe_source_name(value, f"reference.{key}")
        elif isinstance(value, list):
            for i, item in enumerate(value):
                if not isinstance(item, str):
                    raise ConfigError(f"reference.{key}[{i}] must be a string (source name), got {type(item).__name__}")
                _validate_path_safe_source_name(item, f"reference.{key}[{i}]")
            if not value:
                raise ConfigError(f"reference.{key} must not be an empty list")
            # Single-item list collapses to plain string for downstream simplicity
            clean = [_validate_path_safe_source_name(item, f"reference.{key}[{i}]") for i, item in enumerate(value)]
            if len(set(map(str.lower, clean))) != len(clean):
                raise ConfigError(f"reference.{key} contains duplicate reference source")
            sources[key] = clean[0] if len(clean) == 1 else clean
        else:
            raise ConfigError(
                f"reference.{key} must be a string or list of strings (source name), got {type(value).__name__}"
            )

    merged_sources = (
        _canonicalize_variable_mapping_keys(sources, evaluation_lookup, path="reference", merge_sources=True) or {}
    )
    from openbench.data.registry.station_names import canonical_station_name, canonical_station_overlays

    for variable, source in merged_sources.items():
        if isinstance(source, list):
            names = [canonical_station_name(item, variable) for item in source]
            if len(set(map(str.casefold, names))) != len(names):
                raise ConfigError(f"reference.{variable} contains duplicate reference source")
            merged_sources[variable] = names
        else:
            merged_sources[variable] = canonical_station_name(source, variable)
    try:
        overrides = canonical_station_overlays(overrides)
    except ValueError as exc:
        raise ConfigError(f"reference.overrides: {exc}") from exc
    return ReferenceConfig(data_root=data_root, sources=merged_sources, overrides=overrides, zenodo=zenodo)


def _is_nonneg_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _normalize_hour(value: int | float) -> int | float:
    rounded = round(float(value))
    if abs(float(value) - rounded) <= 1e-9:
        return int(rounded)
    return float(value)


def _expand_lead_hours_range(spec: dict[str, Any], path: str) -> list[int | float]:
    _reject_unknown_keys(spec, {"start", "end", "step"}, path)
    for key in ("start", "end", "step"):
        if key not in spec:
            raise ConfigError(f"{path} range requires '{key}'")
    start, end, step = spec["start"], spec["end"], spec["step"]
    if not _is_nonneg_number(start) or not _is_nonneg_number(end) or not _is_nonneg_number(step) or step <= 0:
        raise ConfigError(f"{path} range requires start >= 0, end >= start, and step > 0")
    if end < start:
        raise ConfigError(f"{path} range requires end ({end}) >= start ({start})")
    count = int(math.floor((float(end) - float(start) + 1e-9) / float(step))) + 1
    if count > 500:
        raise ConfigError(f"{path} range expands to {count} lead times (maximum 500)")
    return [_normalize_hour(float(start) + i * float(step)) for i in range(count)]


def _expand_lead_windows_mapping(spec: dict[str, Any], path: str) -> list[list[int | float]]:
    if "edges" in spec:
        _reject_unknown_keys(spec, {"edges"}, path)
        edges = spec["edges"]
        if not isinstance(edges, list) or len(edges) < 2 or not all(_is_nonneg_number(x) for x in edges):
            raise ConfigError(f"{path}.edges must be a list of at least 2 non-negative numbers")
        if any(float(edges[i + 1]) <= float(edges[i]) for i in range(len(edges) - 1)):
            raise ConfigError(f"{path}.edges must be strictly increasing")
        if len(edges) - 1 > 500:
            raise ConfigError(f"{path}.edges expands to {len(edges) - 1} windows (maximum 500)")
        return [[_normalize_hour(edges[i]), _normalize_hour(edges[i + 1])] for i in range(len(edges) - 1)]

    _reject_unknown_keys(spec, {"start", "end", "step", "width"}, path)
    for key in ("start", "end", "step"):
        if key not in spec:
            raise ConfigError(f"{path} range requires '{key}' (or provide 'edges')")
    start, end, step = spec["start"], spec["end"], spec["step"]
    width = spec.get("width", step)
    if (
        not _is_nonneg_number(start)
        or not _is_nonneg_number(end)
        or not _is_nonneg_number(step)
        or not _is_nonneg_number(width)
        or step <= 0
        or width <= 0
    ):
        raise ConfigError(f"{path} range requires start >= 0, end > start, step > 0, and width > 0")
    if float(start) + float(width) > float(end) + 1e-9:
        raise ConfigError(f"{path} range produces no windows: start ({start}) + width ({width}) > end ({end})")
    count = int(math.floor((float(end) - float(start) - float(width) + 1e-9) / float(step))) + 1
    if count > 500:
        raise ConfigError(f"{path} range expands to {count} lead windows (maximum 500)")
    return [
        [
            _normalize_hour(float(start) + i * float(step)),
            _normalize_hour(float(start) + i * float(step) + float(width)),
        ]
        for i in range(count)
    ]


def _validated_forecast(raw: Any, path: str) -> dict[str, Any]:
    """Validate a generic rolling-forecast configuration block."""
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must be a mapping")
    allowed = {
        "layout",
        "lead_hours",
        "lead_window",
        "lead_windows",
        "init_hours",
        "init_pattern",
        "member",
        "agg",
        "sub_dir",
        "file_glob",
    }
    _reject_unknown_keys(raw, allowed, path)
    lead_keys = [k for k in ("lead_hours", "lead_window", "lead_windows") if k in raw and raw[k] is not None]
    if len(lead_keys) != 1:
        raise ConfigError(f"{path} must specify exactly one of lead_hours, lead_window, or lead_windows")
    options: dict[str, Any] = {}
    layout = raw.get("layout", "auto")
    valid_layouts = {"auto", "dir_per_init", "file_per_init", "file_per_init_step", "multi_init_dataset"}
    if layout not in valid_layouts:
        raise ConfigError(f"{path}.layout must be one of {sorted(valid_layouts)}, got {layout!r}")
    options["layout"] = layout
    if "lead_hours" in lead_keys:
        val = raw["lead_hours"]
        if _is_nonneg_number(val):
            options["lead_hours"] = _normalize_hour(val)
        elif isinstance(val, list) and val and all(_is_nonneg_number(item) for item in val):
            options["lead_hours"] = [_normalize_hour(item) for item in val]
        elif isinstance(val, dict):
            options["lead_hours"] = _expand_lead_hours_range(val, f"{path}.lead_hours")
        else:
            raise ConfigError(
                f"{path}.lead_hours must be a non-negative number, non-empty list, or {{start, end, step}} mapping"
            )
    elif "lead_window" in lead_keys:
        win = raw["lead_window"]
        if not isinstance(win, list) or len(win) != 2 or not all(_is_nonneg_number(x) for x in win) or win[0] >= win[1]:
            raise ConfigError(f"{path}.lead_window must be [start_h, end_h] with 0 <= start_h < end_h")
        options["lead_window"] = [_normalize_hour(x) for x in win]
    else:
        wins = raw["lead_windows"]
        if isinstance(wins, dict):
            options["lead_windows"] = _expand_lead_windows_mapping(wins, f"{path}.lead_windows")
        elif isinstance(wins, list) and wins:
            parsed = []
            for idx, win in enumerate(wins):
                if (
                    not isinstance(win, list)
                    or len(win) != 2
                    or not all(_is_nonneg_number(x) for x in win)
                    or win[0] >= win[1]
                ):
                    raise ConfigError(f"{path}.lead_windows[{idx}] must be [start_h, end_h] with 0 <= start_h < end_h")
                parsed.append([_normalize_hour(x) for x in win])
            options["lead_windows"] = parsed
        else:
            raise ConfigError(
                f"{path}.lead_windows must be a non-empty list of [start_h, end_h] pairs, "
                "a {start, end, step[, width]} range, or an {edges: [...]} mapping"
            )
    if raw.get("init_hours") is not None:
        ih = raw["init_hours"]
        if not isinstance(ih, list) or not ih or not all(type(h) is int and 0 <= h <= 23 for h in ih):
            raise ConfigError(f"{path}.init_hours must be a non-empty list of integers in 0..23")
        options["init_hours"] = list(dict.fromkeys(ih))
    if raw.get("init_pattern") is not None:
        options["init_pattern"] = _validated_required_string(raw["init_pattern"], f"{path}.init_pattern")
    if raw.get("sub_dir") is not None:
        options["sub_dir"] = _validated_required_string(raw["sub_dir"], f"{path}.sub_dir")
    if raw.get("file_glob") is not None:
        options["file_glob"] = _validated_required_string(raw["file_glob"], f"{path}.file_glob")
    if "member" in raw and raw["member"] is not None:
        member = raw["member"]
        if isinstance(member, bool):
            raise ConfigError(f"{path}.member must be an integer, 'mean', 'median', or null")
        if isinstance(member, int):
            options["member"] = member
        elif isinstance(member, str) and member.strip().lower() in {"mean", "median", "all"}:
            options["member"] = member.strip().lower()
        else:
            raise ConfigError(f"{path}.member must be an integer, 'mean', 'median', 'all', or null, got {member!r}")
    agg = raw.get("agg", "mean")
    if agg not in {"mean", "sum", "last"}:
        raise ConfigError(f"{path}.agg must be one of 'mean', 'sum', 'last', got {agg!r}")
    options["agg"] = agg
    return options


def _format_hour_token(value: int | float) -> str:
    return f"{value:g}".replace(".", "p")


def _expand_forecast_entries(label: str, forecast: dict[str, Any] | None) -> list[tuple[str, dict[str, Any] | None]]:
    """Expand multi-lead forecast lists into distinct per-lead simulation entries."""
    if not forecast:
        return [(label, forecast)]
    if isinstance(forecast.get("lead_hours"), list):
        expanded = []
        for h in forecast["lead_hours"]:
            item_label = f"{label}_{_format_hour_token(h)}h"
            _validate_path_safe_source_name(item_label, f"simulation.{item_label}")
            expanded.append((item_label, {**forecast, "lead_hours": h}))
        return expanded
    if "lead_windows" in forecast:
        expanded = []
        for start_h, end_h in forecast["lead_windows"]:
            item_label = f"{label}_{_format_hour_token(start_h)}h_{_format_hour_token(end_h)}h"
            _validate_path_safe_source_name(item_label, f"simulation.{item_label}")
            single = {k: v for k, v in forecast.items() if k != "lead_windows"}
            single["lead_window"] = [start_h, end_h]
            expanded.append((item_label, single))
        return expanded
    return [(label, forecast)]


def _validated_mpas(raw: Any, path: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must be a mapping")
    _reject_unknown_keys(raw, {"mesh_file", "land_only", "signed_udrunoff", "remap", "wind_level"}, path)
    if "wind_level" in raw and _validated_optional_nonnegative_int(raw["wind_level"], f"{path}.wind_level") is None:
        raise ConfigError(f"{path}.wind_level must be a zero-based model level")
    _validated_required_string(raw.get("mesh_file"), f"{path}.mesh_file")
    options = {"land_only": True, "signed_udrunoff": False, **raw}
    if "remap" in options:
        method = _validated_optional_choice(options["remap"], f"{path}.remap", {"auto", "nearest", "conservative"})
        if method is None:
            raise ConfigError(f"{path}.remap must specify a remapping method")
        options["remap"] = method
    for key in ("land_only", "signed_udrunoff"):
        if not isinstance(options[key], bool):
            raise ConfigError(f"{path}.{key} must be a boolean")
    return options


def _validated_streams(raw: Any, path: str) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must be a mapping")
    streams: dict[str, dict[str, Any]] = {}
    for name, fields in raw.items():
        _validated_required_string(name, path)
        if get_mapping_key_case_insensitive(streams, name) is not None:
            raise ConfigError(f"{path} contains duplicate stream names ignoring case: {name}")
        location = f"{path}.{name}"
        if not isinstance(fields, dict):
            raise ConfigError(f"{location} must be a mapping")
        _reject_unknown_keys(
            fields, {"sub_dir", "prefix", "suffix", "data_groupby", "tim_res", "time_position", "grid_res"}, location
        )
        layout = {}
        for key, value in fields.items():
            field_path = f"{location}.{key}"
            if key == "tim_res":
                value = _validated_optional_tim_res(value, field_path)
            elif key == "time_position":
                value = None if value is None else _validated_time_position(value, field_path)
            elif key == "grid_res":
                value = _validated_optional_positive_number(value, field_path)
            elif key == "data_groupby":
                _validated_optional_choice(value, field_path, {"day", "month", "year", "single"})
            else:
                _validated_optional_string(value, field_path)
            if value is not None:
                layout[key] = value
        streams[name] = layout
    return streams


def _bind_stream(fields, streams, name, path):
    """Apply one named layout without treating stream names as variable aliases."""
    key = get_mapping_key_case_insensitive(streams, name)
    if key is None:
        raise ConfigError(f"{path} refers to unknown stream {name!r}")
    return {**streams[key], **fields, "stream": key}


def _build_simulation(raw: dict[str, Any]) -> dict[str, SimulationEntry]:
    """Build simulation entries with _defaults merge."""
    if not isinstance(raw, dict):
        raise ConfigError("'simulation' must be a mapping")

    raw_copy = dict(raw)
    defaults = raw_copy.pop("_defaults", {})
    if defaults is None:
        defaults = {}
    if not isinstance(defaults, dict):
        raise ConfigError(f"simulation._defaults must be a mapping, got {type(defaults).__name__}")
    _reject_unknown_keys(defaults, _SIMULATION_KEYS, "simulation._defaults")
    default_raw_streams = defaults.get("streams", {})
    default_streams = _validated_streams(
        {} if default_raw_streams is None else default_raw_streams, "simulation._defaults.streams"
    )
    if not raw_copy:
        raise ConfigError("'simulation' must contain at least one simulation entry (not just _defaults)")
    result = {}

    for label, entry in raw_copy.items():
        _validate_path_safe_source_name(str(label), f"simulation.{label}")
        if not isinstance(entry, dict):
            raise ConfigError(f"simulation.{label} must be a mapping")
        _reject_unknown_keys(entry, _SIMULATION_KEYS, f"simulation.{label}")

        default_variables = _validated_variables_mapping(
            defaults.get("variables"),
            "simulation._defaults.variables",
        )
        entry_variables = _validated_variables_mapping(
            entry.get("variables"),
            f"simulation.{label}.variables",
        )

        # Merge defaults: defaults are base, entry overrides
        merged = {**defaults, **entry}

        # For 'variables', merge per variable so partial overrides keep defaults
        if "variables" in defaults or "variables" in entry:
            merged["variables"] = _merge_variable_defaults(
                default_variables,
                entry_variables,
            )

        if "streams" in entry and entry["streams"] is None:
            streams = {}
        else:
            entry_raw_streams = entry.get("streams", {})
            streams = _merge_variable_defaults(
                default_streams,
                _validated_streams(entry_raw_streams, f"simulation.{label}.streams"),
            )
        if "model" not in merged:
            raise ConfigError(f"simulation.{label} must have a 'model' field")
        if "root_dir" not in merged:
            raise ConfigError(f"simulation.{label} must have a 'root_dir' field")

        model = _validated_required_string(merged["model"], f"simulation.{label}.model")
        for var, fields in merged.get("variables", {}).items():
            if "stream" not in fields:
                continue
            path = f"simulation.{label}.variables.{var}.stream"
            name = _validated_required_string(fields["stream"], path)
            key = get_mapping_key_case_insensitive(streams, name)
            if key is None:
                from openbench.data.registry.manager import get_registry

                # Validate the reference, but keep model defaults out of project overrides.
                registered = getattr(get_registry().get_model(model), "streams", {})
                if get_mapping_key_case_insensitive(registered, name) is None:
                    raise ConfigError(f"{path} refers to unknown stream {name!r}")
            else:
                # Keep inherited fields out of serialized variable overrides.
                merged["variables"][var] = {**fields, "stream": key}

        root_dir = _validated_required_string(merged["root_dir"], f"simulation.{label}.root_dir")
        data_type = _validated_optional_choice(
            merged.get("data_type"),
            f"simulation.{label}.data_type",
            VALID_SIM_DATA_TYPES,
        )
        grid_res = _validated_optional_positive_number(
            merged.get("grid_res"),
            f"simulation.{label}.grid_res",
        )
        tim_res = _validated_optional_tim_res(
            merged.get("tim_res"),
            f"simulation.{label}.tim_res",
        )
        # data_groupby is validated by `cli/check.py:_data_groupby_error`
        # so check can report bad values alongside other config errors in
        # one pass. We keep the loader-level type check here but defer
        # value-set validation so the multi-error preflight UX works.
        data_groupby = _validated_optional_string(
            merged.get("data_groupby"),
            f"simulation.{label}.data_groupby",
        )
        prefix = _validated_optional_string(merged.get("prefix"), f"simulation.{label}.prefix")
        suffix = _validated_optional_string(merged.get("suffix"), f"simulation.{label}.suffix")
        fulllist = _validated_optional_string(merged.get("fulllist"), f"simulation.{label}.fulllist")

        time_position = (
            _validated_time_position(merged["time_position"], f"simulation.{label}.time_position")
            if merged.get("time_position") is not None
            else None
        )
        if "mpas" in merged and merged["mpas"] is None and "mpas" in defaults and "mpas" in entry:
            mpas = None
        else:
            mpas = _validated_mpas(merged["mpas"], f"simulation.{label}.mpas") if "mpas" in merged else None
        if "forecast" in entry and entry["forecast"] is None:
            forecast = None
        elif "forecast" in merged and merged["forecast"] is not None:
            forecast = _validated_forecast(merged["forecast"], f"simulation.{label}.forecast")
        else:
            forecast = None
        mesh_file = None
        if "mesh_file" in merged:
            if merged["mesh_file"] is None and "mesh_file" in defaults and "mesh_file" in entry:
                mesh_file = None
            else:
                mesh_file = _validated_required_string(merged["mesh_file"], f"simulation.{label}.mesh_file")
                if mpas:
                    raise ConfigError(f"simulation.{label}: cannot use both mesh_file and mpas.mesh_file")
        if mpas:
            # Native MPAS integrates snapshots before the regular preprocessing path.
            # Its materialized fields already carry the target period labels.
            layouts = [*streams.values(), *(merged.get("variables") or {}).values()]
            if any("station_mapping" in v for v in layouts):
                raise ConfigError(
                    f"simulation.{label}: station_mapping needs direct NetCDF input, not MPAS preparation"
                )
            if time_position not in (None, "auto"):
                raise ConfigError(f"simulation.{label}: native MPAS requires time_position: auto")
            time_position = "auto"
            # Only the companion discharge stream carries ordinary NetCDF interval labels.
            for group, routing in ((streams, "riverlake"), (merged.get("variables") or {}, "streamflow")):
                for name, layout in group.items():
                    if name.lower() == routing:
                        continue
                    if layout.get("time_position", "auto") != "auto":
                        raise ConfigError(f"simulation.{label}.{name}: native MPAS requires time_position: auto")
                    if "time_position" in layout:
                        group[name] = {k: v for k, v in layout.items() if k != "time_position"}

        for expanded_label, expanded_forecast in _expand_forecast_entries(label, forecast):
            if expanded_label in result:
                raise ConfigError(
                    f"simulation.{label}.forecast expands to duplicate simulation label '{expanded_label}'"
                )
            result[expanded_label] = SimulationEntry(
                model=model,
                root_dir=root_dir,
                data_type=data_type,
                grid_res=grid_res,
                tim_res=tim_res,
                data_groupby=data_groupby,
                prefix=prefix,
                suffix=suffix,
                fulllist=fulllist,
                variables=merged.get("variables"),
                streams=streams or None,
                time_position=time_position,
                mpas=mpas,
                forecast=expanded_forecast,
                mesh_file=mesh_file,
            )

    return result


def _build_comparison(raw: Any) -> ComparisonConfig:
    """Build ComparisonConfig — only enabled + items."""
    if raw is None or raw == {}:
        return ComparisonConfig()
    if not isinstance(raw, dict):
        raise ConfigError(f"'comparison' must be a mapping, got {type(raw).__name__}")
    _reject_unknown_keys(
        raw,
        {"enabled", "items", "tim_res", "grid_res", "timezone", "weight"},
        "comparison",
    )
    return ComparisonConfig(
        enabled=_validated_optional_bool(raw.get("enabled"), "comparison.enabled", default=False),
        items=_validated_optional_string_list(raw.get("items"), "comparison.items"),
    )


def _build_statistics(raw: Any) -> StatisticsConfig:
    """Build StatisticsConfig from raw dict or None."""
    if raw is None or raw == {}:
        return StatisticsConfig()
    if not isinstance(raw, dict):
        raise ConfigError(f"'statistics' must be a mapping, got {type(raw).__name__}")
    _reject_unknown_keys(raw, {"enabled", "items"}, "statistics")
    return StatisticsConfig(
        enabled=_validated_optional_bool(raw.get("enabled"), "statistics.enabled", default=False),
        items=_validated_optional_string_list(raw.get("items"), "statistics.items"),
    )
