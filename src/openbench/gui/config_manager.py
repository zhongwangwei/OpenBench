# -*- coding: utf-8 -*-
"""
Configuration manager for loading, saving, and validating NML configs.
"""

import os
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from pathlib import Path

import yaml

from openbench.config._legacy_text import read_legacy_text
from openbench.config.loader import _merge_reference_sources, validated_cama_allocation_mode
from openbench.config.schema import DEFAULT_NUM_CORES, is_simple_project_name
from openbench.core.evaluation_items import (
    LEGACY_CORRECTED_WSE,
    WATER_SURFACE_ELEVATION,
    corrected_wse_source_name,
    selection_variable_name,
)
from openbench.data.routing import simulation_model_name
from openbench.gui.path_utils import (
    convert_paths_in_dict,
    get_openbench_root,
    is_windows_absolute_path,
    remote_join,
    to_absolute_path,
)
from openbench.util.names import get_mapping_key_case_insensitive, get_mapping_value_case_insensitive, normalize_name

_BUILTIN_MODEL_KEYS: Optional[Set[str]] = None
_LEGACY_WSE_SOURCES = "_legacy_corrected_wse_sources"


def _read_definition(path: str) -> dict:
    """Read legacy YAML without silently dropping an unreadable definition."""
    try:
        data = yaml.safe_load(read_legacy_text(Path(path)))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot read definition {path}. Check the YAML and save it as UTF-8. {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("general", {}), dict):
        raise ValueError(f"Invalid definition {path}. Expected a YAML mapping and a mapping for general.")
    return data


def _definition_path(path: str, openbench_root: Optional[str]) -> str:
    """Use the same project-relative legacy path for export and copying."""
    resolved = to_absolute_path(str(path), openbench_root)
    if not os.path.exists(resolved):
        alternate = Path(resolved.replace("nml-Fortran", "nml-yaml"))
        if alternate.suffix.lower() == ".nml":
            alternate = alternate.with_suffix(".yaml")
        if alternate.is_file():
            return str(alternate)
    return resolved


def _simulation_general(sim_data: dict, source_name: str, openbench_root: Optional[str] = None) -> dict:
    """Use the same source settings for validation and export."""
    source = (sim_data.get("source_configs") or {}).get(source_name)
    general = source.get("general", {}) if isinstance(source, dict) else {}
    path = (sim_data.get("def_nml") or {}).get(source_name)
    if not general and path:
        general = _read_definition(_definition_path(path, openbench_root)).get("general")
        if not general:
            raise ValueError(f"Missing general settings in simulation definition {path}.")
    if not isinstance(general, dict):
        raise ValueError(f"Simulation source '{source_name}' is missing configuration")
    return general


def _reference_general_overrides(source: dict) -> dict:
    """Keep explicit project values while omitting untouched registry defaults."""
    general = source.get("general")
    if not isinstance(general, dict):
        return {}
    defaults = source.get("_registry_general", {})
    overrides = {key: value for key, value in general.items() if key not in defaults or value != defaults[key]}
    # A coverage override is always a pair, even when only one endpoint changed.
    if "syear" in overrides or "eyear" in overrides:
        overrides.update({key: general[key] for key in ("syear", "eyear") if key in general})
    return overrides


def _merge_corrected_wse_overrides(previous: dict, current: dict, path: str) -> dict:
    merged = dict(previous)
    for key, value in current.items():
        if key in merged and merged[key] != value:
            if not isinstance(merged[key], dict) or not isinstance(value, dict):
                raise ValueError(f"Conflicting corrected water surface elevation overrides at {path}.{key}")
            value = _merge_corrected_wse_overrides(merged[key], value, f"{path}.{key}")
        merged[key] = value
    return merged


def _restore_legacy_wse_execution(output: dict, original_sources: dict) -> None:
    reference = output["reference"]
    source_selection = reference.get(WATER_SURFACE_ELEVATION)
    selected = [source_selection] if isinstance(source_selection, str) else source_selection or []
    legacy_sources = {
        source: original
        for source in selected
        if (original := get_mapping_value_case_insensitive(original_sources, source)) is not None
    }
    if not legacy_sources:
        return

    retained = [source for source in selected if source not in legacy_sources]
    legacy = list(legacy_sources.values())
    legacy_selection = legacy[0] if len(legacy) == 1 else legacy
    variables = output["evaluation"]["variables"]
    position = variables.index(WATER_SURFACE_ELEVATION)
    if retained:
        retained_selection = retained[0] if len(retained) == 1 else retained
        if selected[0] in legacy_sources:
            reference.pop(WATER_SURFACE_ELEVATION)
            reference[LEGACY_CORRECTED_WSE] = legacy_selection
            variables.insert(position, LEGACY_CORRECTED_WSE)
        else:
            variables.insert(position + 1, LEGACY_CORRECTED_WSE)
        reference[WATER_SURFACE_ELEVATION] = retained_selection
    else:
        reference.pop(WATER_SURFACE_ELEVATION)
        variables[position] = LEGACY_CORRECTED_WSE
    reference[LEGACY_CORRECTED_WSE] = legacy_selection

    overrides = reference.get("overrides", {})
    for source, original in legacy_sources.items():
        override = overrides.pop(source, None)
        if override is None:
            continue
        mapping = override.get("variables", {})
        if WATER_SURFACE_ELEVATION in mapping:
            mapping[LEGACY_CORRECTED_WSE] = mapping.pop(WATER_SURFACE_ELEVATION)
        original_key = get_mapping_key_case_insensitive(overrides, original) or original
        overrides[original_key] = _merge_corrected_wse_overrides(
            overrides.get(original_key, {}), override, f"reference.overrides.{original_key}"
        )

    for entry in output["simulation"].values():
        mapping = entry.get("variables", {})
        if WATER_SURFACE_ELEVATION in mapping:
            mapping[LEGACY_CORRECTED_WSE] = mapping[WATER_SURFACE_ELEVATION]
            if not retained:
                mapping.pop(WATER_SURFACE_ELEVATION)


def _transform_vertical_datum(value, transform, root_dir=None):
    """Preserve the declaration while mapping both external geoid paths."""
    if value is None:
        return None
    from openbench.data.vertical_datum import normalize_vertical_datum_spec

    spec = normalize_vertical_datum_spec(value)
    for key in ("source_geoid", "target_geoid"):
        if key in spec:
            path = os.path.expanduser(os.path.expandvars(spec[key]))
            if not (path.startswith("/") or is_windows_absolute_path(path) or os.path.isabs(path)):
                if not root_dir:
                    # Catalog-only roots are resolved later; never invent a repository-relative geoid path.
                    spec[key] = path
                    continue
                root = os.path.expanduser(os.path.expandvars(root_dir))
                # Remote POSIX roots must not inherit the Windows client separator.
                join = remote_join if root.startswith("/") and not is_windows_absolute_path(root) else os.path.join
                path = join(root, path)
            spec[key] = transform(path)
    return spec


def _source_binding_time_range(source_config: dict, source_bindings: list[dict]) -> dict:
    """Translate a GUI binding window to split namelist fields without losing scope."""
    general = source_config.get("general", {})
    dataset_years = next(
        (
            [cfg["general"].get("syear"), cfg["general"].get("eyear")]
            for cfg in source_bindings
            if cfg.get("_years_scope") != "variable"
            and not cfg.get("general", {}).get("per_var_time_range")
            and any(cfg.get("general", {}).get(key) not in (None, "") for key in ("syear", "eyear"))
        ),
        None,
    )
    years = [general.get("syear"), general.get("eyear")]
    if not general.get("per_var_time_range"):
        years = dataset_years or years
    if "years" in source_config:
        fallback = dataset_years
        if fallback is None:
            if source_config.get("_years_scope") == "variable":
                if "_dataset_years" not in source_config and not source_config["years"]:
                    raise ValueError(
                        "Cannot clear binding years without registry dataset coverage; reload the reference"
                    )
                fallback = source_config.get("_dataset_years") or []
            else:
                fallback = years
        years = source_config["years"] or fallback
    result = {"per_var_time_range": True}
    for key, value in zip(("syear", "eyear"), years):
        if value not in (None, ""):
            result[key] = value
    return result


def migrate_gui_variable_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Copy *config* and migrate legacy logical variable keys."""
    import copy

    migrated = copy.deepcopy(config or {})
    legacy_wse_sources = migrated.get(_LEGACY_WSE_SOURCES, {})

    def unique_list(items: List[Any]) -> List[Any]:
        result: List[Any] = []
        for item in items:
            if item not in (None, "") and item not in result:
                result.append(item)
        return result

    def merge_values(old: Any, new: Any, path: str, *, merge_lists: bool = False, merge_bool: bool = False) -> Any:
        if old in (None, "", [], {}):
            return new
        if new in (None, "", [], {}):
            return old
        if merge_bool and isinstance(old, bool) and isinstance(new, bool):
            return old or new
        if old == new:
            return new
        if merge_lists and (isinstance(old, list) or isinstance(new, list)):
            items = list(old) if isinstance(old, list) else [old]
            items += new if isinstance(new, list) else [new]
            return unique_list(items)
        if merge_lists and not isinstance(old, dict) and not isinstance(new, dict):
            return unique_list([old, new])
        if isinstance(old, dict) and isinstance(new, dict):
            merged = dict(new)
            for key, value in old.items():
                merged[key] = (
                    merge_values(
                        value,
                        merged[key],
                        f"{path}.{key}",
                        merge_lists=merge_lists,
                        merge_bool=merge_bool,
                    )
                    if key in merged
                    else value
                )
            return merged
        raise ValueError(f"Conflicting values while migrating legacy GUI variable config at {path}")

    def is_legacy_corrected(name: str) -> bool:
        return normalize_name(name) == normalize_name(LEGACY_CORRECTED_WSE)

    def source_names(value: Any) -> list[str]:
        if isinstance(value, str):
            return [source.strip() for source in value.split(",") if source.strip()]
        return value if isinstance(value, list) else []

    def corrected_selection(value: Any) -> str | list[str]:
        corrected = []
        for source in source_names(value):
            corrected_name = corrected_wse_source_name(source)
            legacy_wse_sources.setdefault(corrected_name, source)
            corrected.append(corrected_name)
        return corrected[0] if len(corrected) == 1 and isinstance(value, str) else corrected

    def rename_mapping_keys(
        mapping: Any,
        path: str,
        *,
        merge_sources: bool = False,
        merge_bool: bool = False,
        reference_override: bool = False,
    ) -> None:
        if not isinstance(mapping, dict):
            return
        renamed = {}
        for key, value in mapping.items():
            new_key = key if reference_override and is_legacy_corrected(key) else selection_variable_name(key)
            if merge_sources:
                if is_legacy_corrected(key):
                    value = corrected_selection(value)
                elif isinstance(value, str) and "," in value:
                    value = source_names(value)
            if new_key in renamed:
                value = (
                    _merge_reference_sources(renamed[new_key] or [], value or [])
                    if merge_sources
                    else merge_values(renamed[new_key], value, f"{path}.{new_key}", merge_bool=merge_bool)
                )
            renamed[new_key] = value
        mapping.clear()
        mapping.update(renamed)

    def rename_variable_list(container: Any, key: str, path: str) -> None:
        if not isinstance(container, dict) or key not in container:
            return
        value = container[key]
        if isinstance(value, list):
            container[key] = unique_list([selection_variable_name(item) for item in value])
        elif isinstance(value, dict):
            rename_mapping_keys(value, f"{path}.{key}")

    def rename_source_general(general: Any, suffix: str, path: str) -> None:
        if not isinstance(general, dict):
            return
        for key in list(general):
            if not key.endswith(suffix):
                continue
            var_name = key[: -len(suffix)]
            new_key = f"{selection_variable_name(var_name)}{suffix}"
            if new_key == key:
                continue
            value = general.pop(key)
            if suffix == "_ref_source" and is_legacy_corrected(var_name):
                value = corrected_selection(value)
            general[new_key] = (
                merge_values(value, general[new_key], f"{path}.{new_key}", merge_lists=True)
                if new_key in general
                else value
            )

    def rename_compound_source_configs(source_configs: Any, path: str) -> None:
        if not isinstance(source_configs, dict):
            return
        for source_cfg in source_configs.values():
            if isinstance(source_cfg, dict) and isinstance(source_cfg.get("_var_name"), str):
                source_cfg["_var_name"] = selection_variable_name(source_cfg["_var_name"])
        for key in list(source_configs):
            if "::" not in key:
                source_cfg = source_configs[key]
                if isinstance(source_cfg, dict):
                    rename_mapping_keys(source_cfg, f"{path}.{key}")
                continue
            var_name, source_name = key.split("::", 1)
            new_var = selection_variable_name(var_name)
            if new_var == var_name:
                continue
            value = source_configs.pop(key)
            if isinstance(value, dict):
                value["_var_name"] = new_var
            if is_legacy_corrected(var_name):
                source_name = corrected_wse_source_name(source_name)
            new_key = f"{new_var}::{source_name}"
            source_configs[new_key] = (
                merge_values(value, source_configs[new_key], f"{path}.{new_key}")
                if new_key in source_configs
                else value
            )

    def rename_variable_overrides(sections: Any, path: str, *, reference: bool = False) -> None:
        if isinstance(sections, dict):
            for name, section in sections.items():
                if isinstance(section, dict):
                    rename_mapping_keys(
                        section.get("variables"), f"{path}.{name}.variables", reference_override=reference
                    )

    rename_variable_list(migrated.get("evaluation"), "variables", "evaluation")
    reference = migrated.get("reference")
    if isinstance(reference, dict):
        sources = reference.get("sources")
        sources = sources if isinstance(sources, dict) else reference
        overrides = reference.get("overrides")
        if isinstance(overrides, dict):
            for source in source_names(get_mapping_value_case_insensitive(sources, LEGACY_CORRECTED_WSE)):
                original_key = get_mapping_key_case_insensitive(overrides, source)
                override = overrides.get(original_key)
                if not isinstance(override, dict):
                    continue
                corrected = {key: value for key, value in override.items() if key != "variables"}
                variables = override.get("variables")
                if isinstance(variables, dict):
                    legacy_key = get_mapping_key_case_insensitive(variables, LEGACY_CORRECTED_WSE)
                    if legacy_key is not None:
                        corrected["variables"] = {WATER_SURFACE_ELEVATION: variables[legacy_key]}
                        overrides[original_key] = {
                            **override,
                            "variables": {key: value for key, value in variables.items() if key != legacy_key},
                        }
                corrected_name = corrected_wse_source_name(source)
                if corrected:
                    override_key = get_mapping_key_case_insensitive(overrides, corrected_name) or corrected_name
                    overrides[override_key] = _merge_corrected_wse_overrides(
                        corrected, overrides.get(override_key) or {}, f"reference.overrides.{override_key}"
                    )
        rename_mapping_keys(sources, "reference", merge_sources=True)
        rename_variable_overrides(reference.get("overrides"), "reference.overrides", reference=True)
    rename_variable_overrides(migrated.get("simulation"), "simulation")

    rename_mapping_keys(migrated.get("evaluation_items"), "evaluation_items", merge_bool=True)

    ref_data = migrated.get("ref_data") if isinstance(migrated.get("ref_data"), dict) else {}
    ref_general = ref_data.get("general")
    definitions = ref_data.get("def_nml")
    if isinstance(ref_general, dict) and isinstance(definitions, dict):
        legacy_sources = get_mapping_value_case_insensitive(ref_general, f"{LEGACY_CORRECTED_WSE}_ref_source")
        for source in source_names(legacy_sources):
            path = get_mapping_value_case_insensitive(definitions, source)
            corrected = corrected_wse_source_name(source)
            if not path:
                continue
            corrected_key = get_mapping_key_case_insensitive(definitions, corrected) or corrected
            corrected_path = definitions.get(corrected_key)
            if corrected_path and corrected_path != path:
                raise ValueError(
                    f"Conflicting reference definition paths for '{source}' and '{corrected_key}': "
                    f"'{path}' and '{corrected_path}'."
                )
            definitions[corrected_key] = path
            ref_data.setdefault("_legacy_corrected_wse_def_nml", {})[corrected] = path
    rename_source_general(ref_general, "_ref_source", "ref_data.general")
    rename_compound_source_configs(ref_data.get("source_configs"), "ref_data.source_configs")
    rename_mapping_keys(ref_data, "ref_data")

    sim_data = migrated.get("sim_data") if isinstance(migrated.get("sim_data"), dict) else {}
    rename_source_general(sim_data.get("general"), "_sim_source", "sim_data.general")
    rename_mapping_keys(sim_data, "sim_data")
    for source_name, source_cfg in (sim_data.get("source_configs") or {}).items():
        if isinstance(source_cfg, dict):
            rename_mapping_keys(source_cfg.get("variables"), f"sim_data.source_configs.{source_name}.variables")
    for index, case in enumerate(sim_data.get("_scanned_cases") or []):
        if not isinstance(case, dict):
            continue
        rename_variable_list(case, "variables", f"sim_data._scanned_cases[{index}]")
        rename_mapping_keys(case.get("variable_overrides"), f"sim_data._scanned_cases[{index}].variable_overrides")
        metadata = case.get("metadata") if isinstance(case.get("metadata"), dict) else case.get("scan_metadata")
        if isinstance(metadata, dict):
            rename_variable_list(metadata, "variables", f"sim_data._scanned_cases[{index}].metadata")
            rename_mapping_keys(
                metadata.get("variable_overrides"),
                f"sim_data._scanned_cases[{index}].metadata.variable_overrides",
            )

    if legacy_wse_sources:
        migrated[_LEGACY_WSE_SOURCES] = legacy_wse_sources
    return migrated


def registry_model_profile(model_name: str, registry=None):
    """Return the registry ModelProfile for a bare model name, else None.

    The scan-based Simulation Data page stores registry model names (e.g.
    ``CoLM``) in ``model_namelist``, not file paths. Anything that looks
    like a path or a definition file is not resolved here.
    """
    name = str(model_name or "")
    if not name or "/" in name or "\\" in name or name.endswith((".yaml", ".nml")):
        return None
    try:
        if registry is None:
            from openbench.data.registry.manager import get_registry

            registry = get_registry()
        return registry.get_model(name)
    except Exception:
        return None


def model_definition_from_registry(
    model_name: str,
    selected_items: Optional[List[str]] = None,
    registry=None,
) -> Optional[Dict[str, Any]]:
    """Build a model definition dict from the registry for export.

    Returns the legacy-shaped mapping (``general`` + one section per
    evaluation item) used by the exported ``nml/sim/models/*.yaml`` files,
    or None when ``model_name`` is not a bare registry model name.
    """
    profile = registry_model_profile(model_name, registry)
    if profile is None:
        return None
    content: Dict[str, Any] = {"general": {"model": simulation_model_name(getattr(profile, "name", model_name))}}
    variables = getattr(profile, "variables", {}) or {}
    for item in selected_items or sorted(variables):
        mapping = variables.get(item)
        if mapping is not None:
            content[item] = mapping.to_dict()
    return content


def is_builtin_model(model_name: str) -> bool:
    """True when the model ships with the OpenBench package registry.

    Built-in models exist on every install (including remote servers), so
    they never need their profile uploaded; user-registered models do.
    """
    global _BUILTIN_MODEL_KEYS
    if _BUILTIN_MODEL_KEYS is None:
        names: Set[str] = set()
        try:
            from openbench.data.registry.manager import REGISTRY_DIR
            from openbench.util.names import normalize_name

            catalog = REGISTRY_DIR / "model_catalog.yaml"
            if catalog.is_file():
                data = yaml.safe_load(catalog.read_text(encoding="utf-8")) or {}
                names.update(normalize_name(key) for key in data)
            models_dir = REGISTRY_DIR / "models"
            if models_dir.is_dir():
                for entry in models_dir.iterdir():
                    if entry.name.endswith(".yaml"):
                        names.add(normalize_name(entry.name[: -len(".yaml")]))
        except Exception:
            return False
        _BUILTIN_MODEL_KEYS = names | {simulation_model_name(name).casefold() for name in names}
    try:
        from openbench.util.names import normalize_name

        return normalize_name(simulation_model_name(str(model_name or ""))) in _BUILTIN_MODEL_KEYS
    except Exception:
        return False


class ConfigManager:
    """Manages NML configuration loading, saving, and validation."""

    def __init__(self):
        self._last_dir = os.path.expanduser("~")

    def load_from_yaml(self, path: str) -> Dict[str, Any]:
        """
        Load configuration from a YAML file.

        Args:
            path: Path to the YAML file

        Returns:
            Configuration dictionary

        Raises:
            FileNotFoundError: If file doesn't exist
            yaml.YAMLError: If YAML parsing fails
        """
        config = yaml.safe_load(read_legacy_text(Path(path)))
        self._last_dir = os.path.dirname(path)
        return config or {}

    def save_to_yaml(self, config: Dict[str, Any], path: str):
        """
        Save configuration to a YAML file.

        Args:
            config: Configuration dictionary
            path: Output file path
        """
        dir_name = os.path.dirname(path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)

        # Atomic write: dump to a sibling temp file then os.replace onto the
        # target so a Ctrl+C / power loss / disk-full mid-write cannot leave
        # a truncated YAML clobbering a previously-working config.
        tmp_path = path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False, indent=2)
            os.replace(tmp_path, path)
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

    @staticmethod
    def is_unified_config(config: Dict[str, Any]) -> bool:
        """Return True when *config* looks like a v3 unified openbench.yaml."""
        return any(key in config for key in ("project", "evaluation", "reference", "simulation"))

    @staticmethod
    def _utc_timestamp_year(raw: Any) -> int:
        import pandas as pd

        ts = pd.Timestamp(raw)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
        return int(ts.year)

    def unified_to_gui_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Convert a v3 unified openbench.yaml dict to the GUI's internal shape.

        The GUI pages still read the legacy-shaped in-memory sections
        (``general``, ``ref_data``, ``sim_data``).  Loading a v3
        ``openbench.yaml`` must therefore reverse the export mapping enough
        for pages to show the user's existing values instead of defaults.
        """
        config = migrate_gui_variable_config(config)
        project = config.get("project", {}) or {}
        evaluation = config.get("evaluation", {}) or {}
        reference = config.get("reference", {}) or {}
        simulation = config.get("simulation", {}) or {}

        years = project.get("years")
        if not years and isinstance(project.get("date_range"), list) and len(project["date_range"]) == 2:
            try:
                years = [
                    self._utc_timestamp_year(project["date_range"][0]),
                    self._utc_timestamp_year(project["date_range"][1]),
                ]
            except Exception:
                years = [2000, 2020]
        elif not years:
            years = [2000, 2020]
        lat_range = project.get("lat_range") or [-90.0, 90.0]
        lon_range = project.get("lon_range") or [-180.0, 180.0]

        general: Dict[str, Any] = {
            "basename": project.get("name", ""),
            "basedir": project.get("output_dir", "./output"),
            "compare_tim_res": project.get("tim_res", "month"),
            "compare_tzone": project.get("timezone", 0.0),
            "compare_grid_res": project.get("grid_res") or 0.0,
            "syear": years[0] if len(years) > 0 else 2000,
            "eyear": years[1] if len(years) > 1 else 2020,
            **({"date_range": list(project["date_range"])} if project.get("date_range") is not None else {}),
            **(
                {"forecast_threshold": project["forecast_threshold"]}
                if project.get("forecast_threshold") is not None
                else {}
            ),
            **({"fss_window": project["fss_window"]} if project.get("fss_window") is not None else {}),
            "min_year": project.get("min_year_threshold", 0.0),
            "streamflow_max_hii": project.get("streamflow_max_hii"),
            "cama_allocation_mode": validated_cama_allocation_mode(project.get("cama_allocation_mode")),
            "min_lat": lat_range[0] if len(lat_range) > 0 else -90.0,
            "max_lat": lat_range[1] if len(lat_range) > 1 else 90.0,
            "min_lon": lon_range[0] if len(lon_range) > 0 else -180.0,
            "max_lon": lon_range[1] if len(lon_range) > 1 else 180.0,
            "time_alignment": project.get("time_alignment", "intersection"),
            "num_cores": project.get("num_cores") or 0,
            "strict_reference": bool(project.get("strict_reference", False)),
            "evaluation": True,
            "comparison": bool((config.get("comparison") or {}).get("enabled", False)),
            "statistics": bool((config.get("statistics") or {}).get("enabled", False)),
            "debug_mode": project.get("debug_mode", False),
            "only_drawing": project.get("only_drawing", False),
            "unified_mask": project.get("unified_mask", True),
            "generate_report": project.get("generate_report", True),
            "standalone_report": project.get("standalone_report", False),
            "station_plots": project.get("station_plots", True),
            "dask": project.get("dask", {}) or {},
            "io": project.get("io", {}) or {},
            "IGBP_groupby": project.get("IGBP_groupby", False),
            "PFT_groupby": project.get("PFT_groupby", False),
            "Climate_zone_groupby": project.get(
                "Climate_zone_groupby",
                project.get("climate_zone_groupby", False),
            ),
            "weight": "none" if project.get("weight") is None else project.get("weight"),
            "execution_mode": "local",
        }

        variables = list(evaluation.get("variables") or [])
        evaluation_items = {var: True for var in variables}
        metric_names = config["metrics"] if "metrics" in config else ["bias", "RMSE", "correlation"]
        score_names = config["scores"] if "scores" in config else ["Overall_Score"]
        metrics = {name: True for name in (metric_names or [])}
        scores = {name: True for name in (score_names or [])}
        comparisons = {name: True for name in ((config.get("comparison") or {}).get("items") or [])}
        statistics = {name: True for name in ((config.get("statistics") or {}).get("items") or [])}

        ref_general: Dict[str, Any] = {}
        ref_metadata: Dict[str, Any] = {}
        if reference.get("data_root"):
            ref_general["data_root"] = reference["data_root"]
            ref_metadata["_data_root_explicit"] = True
        ref_sources = reference.get("sources") if isinstance(reference.get("sources"), dict) else reference
        for var in variables:
            if var in ref_sources:
                ref_general[f"{var}_ref_source"] = ref_sources[var]

        ref_source_configs: Dict[str, Dict[str, Any]] = {}
        ref_overrides = reference.get("overrides") if isinstance(reference.get("overrides"), dict) else {}
        for var in variables:
            raw_sources = ref_general.get(f"{var}_ref_source", [])
            source_names = raw_sources if isinstance(raw_sources, list) else [raw_sources]
            for source_name in [name for name in source_names if name]:
                override = get_mapping_value_case_insensitive(ref_overrides, source_name)
                if not isinstance(override, dict):
                    continue
                general_override: Dict[str, Any] = {}
                for key in (
                    "root_dir",
                    "data_type",
                    "tim_res",
                    "time_position",
                    "data_groupby",
                    "timezone",
                    "grid_res",
                    "fulllist",
                ):
                    if override.get(key) is not None:
                        general_override[key] = override[key]
                years_override = override.get("years")
                if isinstance(years_override, list):
                    if len(years_override) > 0:
                        general_override["syear"] = years_override[0]
                    if len(years_override) > 1:
                        general_override["eyear"] = years_override[1]
                variables_override = override.get("variables") if isinstance(override.get("variables"), dict) else {}
                var_override = variables_override.get(var) if isinstance(variables_override.get(var), dict) else {}
                ref_source_configs[f"{var}::{source_name}"] = {
                    "general": general_override,
                    **dict(var_override),
                    "_explicit_override": True,
                }

        from openbench.config.loader import _merge_variable_defaults

        sim_defaults = simulation.get("_defaults", {}) if isinstance(simulation, dict) else {}
        sim_entries = {k: v for k, v in simulation.items() if k != "_defaults"} if isinstance(simulation, dict) else {}
        sim_general = {f"{var}_sim_source": list(sim_entries.keys()) for var in variables}
        sim_source_configs: Dict[str, Dict[str, Any]] = {}
        for label, raw_entry in sim_entries.items():
            if not isinstance(raw_entry, dict):
                continue
            entry = {**sim_defaults, **raw_entry}
            default_vars = sim_defaults.get("variables") if isinstance(sim_defaults.get("variables"), dict) else {}
            entry_vars = raw_entry.get("variables") if isinstance(raw_entry.get("variables"), dict) else {}
            variables_override = _merge_variable_defaults(default_vars, entry_vars)
            if "streams" in raw_entry and (raw_entry["streams"] is None or raw_entry["streams"] == {}):
                entry["streams"] = {}
            elif "streams" in entry:
                entry["streams"] = _merge_variable_defaults(sim_defaults.get("streams"), raw_entry.get("streams"))
            model_name = simulation_model_name(entry.get("model") or "")
            source_general: Dict[str, Any] = {
                "model": model_name,
                "model_namelist": model_name,
                "root_dir": entry.get("root_dir", ""),
            }
            for key in (
                "data_type",
                "grid_res",
                "tim_res",
                "time_position",
                "data_groupby",
                "prefix",
                "suffix",
                "fulllist",
            ):
                if entry.get(key) is not None:
                    source_general[key] = entry[key]
            sim_source_configs[label] = {
                "general": source_general,
                "variables": variables_override,
                **{key: entry[key] for key in ("mpas", "forecast", "streams", "mesh_file") if key in entry},
            }

        # CLI configs have no scan-root concept (only per-case root_dir), but
        # the GUI's Simulation Data page needs one to restore its scan field.
        from openbench.gui.path_utils import infer_common_scan_root

        sim_scan_root = infer_common_scan_root(
            [cfg.get("general", {}).get("root_dir", "") for cfg in sim_source_configs.values()]
        )

        return {
            "general": general,
            "evaluation_items": evaluation_items,
            "metrics": metrics,
            "scores": scores,
            "comparisons": comparisons,
            "statistics": statistics,
            "ref_data": {
                "general": ref_general,
                "def_nml": {},
                "source_configs": ref_source_configs,
                **ref_metadata,
            },
            "sim_data": {
                "general": sim_general,
                "def_nml": {},
                "source_configs": sim_source_configs,
                **({"_scan_root": sim_scan_root} if sim_scan_root else {}),
            },
            **({_LEGACY_WSE_SOURCES: config[_LEGACY_WSE_SOURCES]} if _LEGACY_WSE_SOURCES in config else {}),
            **({"_reference_zenodo": reference["zenodo"]} if "zenodo" in reference else {}),
            **(
                {"evaluation_climatology": dict(evaluation["climatology"])}
                if isinstance(evaluation.get("climatology"), dict) and evaluation["climatology"]
                else {}
            ),
            **({"uncertainty": config["uncertainty"]} if isinstance(config.get("uncertainty"), dict) else {}),
        }

    def generate_main_nml(
        self,
        config: Dict[str, Any],
        openbench_root: Optional[str] = None,
        output_dir: Optional[str] = None,
        remote_openbench_path: Optional[str] = None,
    ) -> str:
        """
        Generate main NML YAML content.

        Args:
            config: Full configuration dictionary
            openbench_root: OpenBench root directory for generating absolute paths
            output_dir: Output directory path (for nml paths)
            remote_openbench_path: Deprecated. Kept for API compatibility;
                v3 support namelists are generated into the case output
                ``nml/`` directory instead of being read from an OpenBench
                installation tree.

        Returns:
            YAML string
        """
        main_config = {}

        # General section
        general = config.get("general", {})
        basename = general.get("basename", "config")

        # Check if in remote mode
        is_remote = general.get("execution_mode") == "remote"

        if output_dir is None:
            basedir = general.get("basedir", "")
            if basedir and (os.path.isabs(basedir) or basedir.startswith("/")):
                # Normalize path to handle trailing slashes and multiple separators
                if is_remote:
                    # Use forward slashes for remote paths
                    normalized_basedir = basedir.rstrip("/").replace("\\", "/")
                    basedir_basename = normalized_basedir.split("/")[-1]
                    if basedir_basename == basename:
                        output_dir = normalized_basedir
                    else:
                        output_dir = f"{normalized_basedir}/{basename}"
                else:
                    normalized_basedir = os.path.normpath(basedir)
                    # Check if basedir already ends with basename to avoid duplication
                    if os.path.basename(normalized_basedir) == basename:
                        output_dir = normalized_basedir
                    else:
                        output_dir = os.path.normpath(os.path.join(normalized_basedir, basename))
            elif openbench_root:
                output_dir = os.path.normpath(os.path.join(openbench_root, "output", basename))
            else:
                output_dir = os.path.normpath(general.get("basedir", "./output"))

        # Generate absolute paths - ref and sim are in nml folder
        if is_remote:
            # Use forward slashes for remote paths
            output_dir = output_dir.replace("\\", "/")
            nml_dir = f"{output_dir.rstrip('/')}/nml"
            ref_nml_path = f"{nml_dir}/ref-{basename}.yaml"
            sim_nml_path = f"{nml_dir}/sim-{basename}.yaml"
        else:
            nml_dir = os.path.normpath(os.path.join(output_dir, "nml"))
            ref_nml_path = os.path.normpath(os.path.join(nml_dir, f"ref-{basename}.yaml"))
            sim_nml_path = os.path.normpath(os.path.join(nml_dir, f"sim-{basename}.yaml"))

        # Legacy split configs are emitted next to the generated main/ref/sim
        # files in the case output tree. Earlier v3 GUI code tried to resolve
        # these from an OpenBench install root (`nml/nml-yaml/stats.yaml` and
        # `figlib.yaml`), but those v2 files do not exist in wheel installs or
        # v3 source checkouts. Keeping them case-local makes the legacy split
        # layout self-contained for `openbench migrate` and old tooling.
        if is_remote:
            stats_nml_path = f"{nml_dir}/stats-{basename}.yaml"
            figure_nml_path = f"{nml_dir}/fig-{basename}.yaml"
        else:
            stats_nml_path = os.path.normpath(os.path.join(nml_dir, f"stats-{basename}.yaml"))
            figure_nml_path = os.path.normpath(os.path.join(nml_dir, f"fig-{basename}.yaml"))

        # For OpenBench, basedir should be the PARENT directory, not including basename
        # Because OpenBench computes output path as: basedir/basename
        if is_remote:
            parent_dir = "/".join(output_dir.rstrip("/").split("/")[:-1])
        else:
            parent_dir = os.path.dirname(output_dir.rstrip(os.sep))

        legacy_grid_res = general.get("compare_grid_res")
        main_config["general"] = {
            "basename": basename,
            "basedir": parent_dir,
            "compare_tim_res": general.get("compare_tim_res", "month"),
            "compare_tzone": general.get("compare_tzone", 0.0),
            **(
                {"compare_grid_res": legacy_grid_res}
                if isinstance(legacy_grid_res, (int, float))
                and not isinstance(legacy_grid_res, bool)
                and legacy_grid_res > 0
                else {}
            ),
            "syear": general.get("syear", 2000),
            "eyear": general.get("eyear", 2020),
            "min_year": general.get("min_year", 0.0),
            "streamflow_max_hii": general.get("streamflow_max_hii"),
            "cama_allocation_mode": validated_cama_allocation_mode(general.get("cama_allocation_mode")),
            "max_lat": general.get("max_lat", 90.0),
            "min_lat": general.get("min_lat", -90.0),
            "max_lon": general.get("max_lon", 180.0),
            "min_lon": general.get("min_lon", -180.0),
            "reference_nml": ref_nml_path,
            "simulation_nml": sim_nml_path,
            "statistics_nml": stats_nml_path,
            "figure_nml": figure_nml_path,
            "num_cores": general.get("num_cores", DEFAULT_NUM_CORES),
            "evaluation": general.get("evaluation", True),
            "comparison": general.get("comparison", False),
            "statistics": general.get("statistics", False),
            "debug_mode": general.get("debug_mode", False),
            "only_drawing": general.get("only_drawing", False),
            "weight": "None" if str(general.get("weight", "none")).lower() == "none" else general.get("weight"),
            "IGBP_groupby": general.get("IGBP_groupby", True),
            "PFT_groupby": general.get("PFT_groupby", True),
            "Climate_zone_groupby": general.get("Climate_zone_groupby", True),
            "unified_mask": general.get("unified_mask", True),
            "generate_report": general.get("generate_report", True),
            "standalone_report": general.get("standalone_report", False),
            "station_plots": general.get("station_plots", True),
        }

        main_config["evaluation_items"] = config.get("evaluation_items", {})

        main_config["metrics"] = config.get("metrics", {})

        main_config["scores"] = config.get("scores", {})

        main_config["comparisons"] = config.get("comparisons", {})

        main_config["statistics"] = config.get("statistics", {})

        return yaml.dump(main_config, default_flow_style=False, allow_unicode=True, sort_keys=False, indent=2)

    def generate_stats_nml(self, config: Dict[str, Any]) -> str:
        """Generate the legacy statistics support YAML.

        The v3 runner builds its real statistics namelist from the unified
        ``openbench.yaml``. This file is only for the legacy split
        main/ref/sim layout that the GUI still exports for migration and
        third-party tooling. `openbench migrate` only needs the top-level
        method sections to preserve the selected statistics.
        """
        selected = [name for name, enabled in (config.get("statistics", {}) or {}).items() if bool(enabled)]
        stats_config: Dict[str, Any] = {"general": {}}
        for name in selected:
            stats_config["general"][f"{name}_data_source"] = ""
            stats_config[name] = {}
        return yaml.dump(stats_config, default_flow_style=False, allow_unicode=True, sort_keys=False, indent=2)

    def generate_figure_nml(self) -> str:
        """Generate the legacy figure support YAML from bundled v3 resources."""
        from openbench.config.adapter import build_fig_nml

        return yaml.dump(build_fig_nml(), default_flow_style=False, allow_unicode=True, sort_keys=False, indent=2)

    def write_legacy_support_namelists(self, config: Dict[str, Any], nml_dir: str) -> Dict[str, str]:
        """Write legacy stats/figure support files into a case ``nml/`` dir.

        Returns:
            Mapping with ``statistics`` and ``figure`` file paths.
        """
        basename = config.get("general", {}).get("basename", "config")
        os.makedirs(nml_dir, exist_ok=True)

        stats_path = os.path.normpath(os.path.join(nml_dir, f"stats-{basename}.yaml"))
        figure_path = os.path.normpath(os.path.join(nml_dir, f"fig-{basename}.yaml"))

        with open(stats_path, "w", encoding="utf-8") as f:
            f.write(self.generate_stats_nml(config))
        with open(figure_path, "w", encoding="utf-8") as f:
            f.write(self.generate_figure_nml())

        return {"statistics": stats_path, "figure": figure_path}

    def generate_ref_nml(
        self, config: Dict[str, Any], openbench_root: Optional[str] = None, output_dir: Optional[str] = None
    ) -> str:
        """
        Generate reference NML YAML content.

        Args:
            config: Full configuration dictionary
            openbench_root: OpenBench root directory for generating absolute paths
            output_dir: Output directory for local nml paths

        Returns:
            YAML string
        """
        import copy
        from openbench.gui.path_utils import remote_join

        ref_data = copy.deepcopy(config.get("ref_data", {}))

        # Check if in remote mode
        general = config.get("general", {})
        is_remote = general.get("execution_mode") == "remote"

        # Convert all paths to absolute (only in local mode)
        # In remote mode, paths are already remote paths and should not be converted
        if openbench_root is None:
            openbench_root = get_openbench_root()
        if not is_remote:
            ref_data = convert_paths_in_dict(ref_data, openbench_root)

        # Update def_nml paths to point to local copies
        if output_dir:
            if is_remote:
                # Use forward slashes for remote paths
                nml_dir = remote_join(output_dir, "nml", "ref")
                def_nml = ref_data.get("def_nml", {})
                for source_name in def_nml:
                    def_nml[source_name] = remote_join(nml_dir, f"{source_name}.yaml")
            else:
                nml_dir = os.path.join(output_dir, "nml", "ref")
                def_nml = ref_data.get("def_nml", {})
                for source_name in def_nml:
                    def_nml[source_name] = os.path.join(nml_dir, f"{source_name}.yaml")

        return yaml.dump(ref_data, default_flow_style=False, allow_unicode=True, sort_keys=False, indent=2)

    def generate_sim_nml(
        self, config: Dict[str, Any], openbench_root: Optional[str] = None, output_dir: Optional[str] = None
    ) -> str:
        """
        Generate simulation NML YAML content.

        Args:
            config: Full configuration dictionary
            openbench_root: OpenBench root directory for generating absolute paths
            output_dir: Output directory for local nml paths

        Returns:
            YAML string
        """
        import copy
        from openbench.gui.path_utils import remote_join

        sim_data = copy.deepcopy(config.get("sim_data", {}))

        # Check if in remote mode
        general = config.get("general", {})
        is_remote = general.get("execution_mode") == "remote"

        # Convert all paths to absolute (only in local mode)
        # In remote mode, paths are already remote paths and should not be converted
        if openbench_root is None:
            openbench_root = get_openbench_root()
        if not is_remote:
            sim_data = convert_paths_in_dict(sim_data, openbench_root)

        # Update def_nml paths to point to local copies
        if output_dir:
            if is_remote:
                # Use forward slashes for remote paths
                nml_dir = remote_join(output_dir, "nml", "sim")
                def_nml = sim_data.get("def_nml", {})
                for source_name in def_nml:
                    def_nml[source_name] = remote_join(nml_dir, f"{source_name}.yaml")
            else:
                nml_dir = os.path.join(output_dir, "nml", "sim")
                def_nml = sim_data.get("def_nml", {})
                for source_name in def_nml:
                    def_nml[source_name] = os.path.join(nml_dir, f"{source_name}.yaml")

        return yaml.dump(sim_data, default_flow_style=False, allow_unicode=True, sort_keys=False, indent=2)

    def validate(self, config: Dict[str, Any], *, openbench_root: Optional[str] = None) -> List[str]:
        """
        Validate configuration completeness.

        Args:
            config: Configuration dictionary

        Returns:
            List of error messages (empty if valid)
        """
        errors = []

        general = config.get("general", {})

        if not general.get("basename"):
            errors.append("Project name is required")
        elif not is_simple_project_name(general["basename"]):
            errors.append(
                "Invalid project name. Use a portable directory name without path separators or reserved names."
            )

        if not general.get("basedir"):
            errors.append("Output directory is required")

        syear = general.get("syear", 0)
        eyear = general.get("eyear", 0)
        if syear > eyear:
            errors.append("Start year must be less than or equal to end year")

        eval_items = config.get("evaluation_items", {})
        selected_items = [k for k, v in eval_items.items() if v]
        if not selected_items:
            errors.append("At least one evaluation item must be selected")

        # Evaluation supports metrics, scores, or both.
        metrics = config.get("metrics", {})
        selected_metrics = [k for k, v in metrics.items() if v]
        scores = config.get("scores", {})
        selected_scores = [k for k, v in scores.items() if v]
        if not selected_metrics and not selected_scores:
            errors.append("At least one metric or score must be selected")

        if selected_items:
            ref_data = config.get("ref_data", {}).get("general", {})
            for item in selected_items:
                key = f"{item}_ref_source"
                if not ref_data.get(key):
                    errors.append(f"Reference data source required for {item}")

        # Check sim data if any items selected. The v3 CLI requires at
        # least one simulation entry with a non-empty root_dir/model. Catch
        # that at GUI validation time instead of exporting YAML that
        # `openbench run/check` will reject.
        sim_data = config.get("sim_data", {})
        sim_general = sim_data.get("general", {})
        seen_sim_sources = set()
        for item in selected_items:
            key = f"{item}_sim_source"
            sources = sim_general.get(key, [])
            if isinstance(sources, str):
                sources = [sources]
            sources = [s for s in sources if s]
            if not sources:
                errors.append(f"Simulation data source required for {item}")
                continue
            for source_name in sources:
                if source_name in seen_sim_sources:
                    continue
                seen_sim_sources.add(source_name)
                try:
                    source_general = _simulation_general(sim_data, source_name, openbench_root)
                except ValueError as exc:
                    errors.append(str(exc))
                    continue
                if not source_general:
                    errors.append(f"Simulation source '{source_name}' is missing configuration")
                    continue
                if not (source_general.get("root_dir") or source_general.get("dir")):
                    errors.append(f"Simulation source '{source_name}' root directory is required")
                if not (source_general.get("model_namelist") or source_general.get("model")):
                    errors.append(f"Simulation source '{source_name}' model is required")

        if general.get("comparison"):
            selected_comparisons = [k for k, v in config.get("comparisons", {}).items() if v]
            groupby_enabled = any(general.get(key) for key in ("IGBP_groupby", "PFT_groupby", "Climate_zone_groupby"))
            if not selected_comparisons and not groupby_enabled:
                errors.append("At least one comparison item must be selected when comparison is enabled")

        if general.get("statistics"):
            selected_statistics = [k for k, v in config.get("statistics", {}).items() if v]
            if not selected_statistics:
                errors.append("At least one statistics item must be selected when statistics is enabled")

        return errors

    def generate_config_yaml(
        self,
        config: Dict[str, Any],
        *,
        case_output_dir: Optional[str] = None,
        openbench_root: Optional[str] = None,
        path_transform: Optional[Callable[[str], str]] = None,
    ) -> str:
        """Generate unified openbench.yaml content from internal GUI dict.

        Maps the legacy internal dict format to the new schema:
          general.*        → project.*
          evaluation_items → evaluation.variables
          ref_data         → reference (explicit data_root override + source names)
          sim_data         → simulation (_defaults + entries)
          metrics/scores   → metrics/scores (lists)
          comparisons      → comparison.items
          statistics       → statistics.items

        Args:
            config: Internal GUI configuration dictionary.
            case_output_dir: Optional full case output directory. When
                provided, ``project.output_dir`` is set to its parent so
                v3's ``project.output_dir / project.name`` convention lands
                on the requested case directory.
            path_transform: Optional callback used by remote export to
                rewrite user-entered paths into remote-server paths.

        Returns:
            YAML string in the new unified format.
        """
        config = migrate_gui_variable_config(config)
        general = config.get("general", {})

        def _case_parent(path: str) -> str:
            cleaned = str(path).rstrip("/\\")
            if "/" in cleaned and "\\" not in cleaned:
                parent = cleaned.rsplit("/", 1)[0]
                return parent or "/"
            return os.path.dirname(os.path.normpath(cleaned))

        def _maybe_transform_path(path: str) -> str:
            if not path or path_transform is None:
                return path
            return path_transform(path)

        output_dir = _case_parent(case_output_dir) if case_output_dir else general.get("basedir", "./output")
        project_output_dir = _maybe_transform_path(output_dir)

        years_out = [int(general.get("syear", 2000)), int(general.get("eyear", 2020))]
        dr = general.get("date_range")
        if isinstance(dr, list) and len(dr) == 2:
            try:
                dr_s, dr_e = self._utc_timestamp_year(dr[0]), self._utc_timestamp_year(dr[1])
                if "syear" not in general or "eyear" not in general:
                    years_out = [dr_s, dr_e]
                else:
                    years_out = [min(years_out[0], dr_s), max(years_out[1], dr_e)]
            except Exception:
                pass
        project: Dict[str, Any] = {
            "name": general.get("basename", "config"),
            "output_dir": project_output_dir,
            "years": years_out,
        }

        # Target resolution
        tim_res = general.get("compare_tim_res", "month")
        if tim_res:
            project["tim_res"] = tim_res
        grid_res = general.get("compare_grid_res", 2.0)
        if grid_res:
            project["grid_res"] = grid_res
        timezone = general.get("compare_tzone", 0.0)
        if timezone is not None:
            project["timezone"] = timezone
        weight = general.get("weight", "none")
        if weight is not None and str(weight).lower() != "":
            project["weight"] = "none" if str(weight).lower() == "none" else weight

        # Older GUI dictionaries omitted the field and used six workers.
        # New local projects record Auto as zero, including after a YAML import.
        streamflow = (config.get("evaluation_items") or {}).get("Streamflow")
        num_cores = int(general.get("num_cores", 0 if streamflow else DEFAULT_NUM_CORES) or 0)
        if num_cores > 0:
            project["num_cores"] = num_cores
        if not general.get("unified_mask", True):
            project["unified_mask"] = False
        if not general.get("generate_report", True):
            project["generate_report"] = False
        if general.get("standalone_report", False):
            project["standalone_report"] = True
        if not general.get("station_plots", True):
            project["station_plots"] = False
        if general.get("only_drawing"):
            project["only_drawing"] = True
        if general.get("strict_reference"):
            project["strict_reference"] = True
        if general.get("date_range") is not None:
            project["date_range"] = list(general["date_range"])
        if general.get("forecast_threshold") is not None:
            raw_thr = general["forecast_threshold"]
            project["forecast_threshold"] = list(raw_thr) if isinstance(raw_thr, list) else raw_thr
        if general.get("fss_window") is not None:
            raw_win = general["fss_window"]
            project["fss_window"] = [int(v) for v in raw_win] if isinstance(raw_win, list) else int(raw_win)
        dask_config = general.get("dask")
        if isinstance(dask_config, dict) and dask_config.get("enabled"):
            project["dask"] = {k: v for k, v in dask_config.items() if v is not None}
        io_config = general.get("io")
        if isinstance(io_config, dict) and io_config:
            project["io"] = {k: v for k, v in io_config.items() if v is not None}

        # Spatial-temporal bounds
        min_year = general.get("min_year", 0.0)
        if min_year is not None and float(min_year) > 0:
            project["min_year_threshold"] = float(min_year)
        if "cama_allocation_mode" in general:
            project["cama_allocation_mode"] = validated_cama_allocation_mode(general["cama_allocation_mode"])
        if general.get("streamflow_max_hii") is not None:
            project["streamflow_max_hii"] = general["streamflow_max_hii"]
        lat_range = [general.get("min_lat", -90.0), general.get("max_lat", 90.0)]
        lon_range = [general.get("min_lon", -180.0), general.get("max_lon", 180.0)]
        if lat_range != [-90.0, 90.0]:
            project["lat_range"] = lat_range
        if lon_range != [-180.0, 180.0]:
            project["lon_range"] = lon_range

        # Groupby
        if general.get("IGBP_groupby", True):
            project["IGBP_groupby"] = True
        if general.get("PFT_groupby", True):
            project["PFT_groupby"] = True
        if general.get("Climate_zone_groupby", True):
            project["climate_zone_groupby"] = True

        # Time alignment strategy: forward the General Settings combo so the
        # exported YAML actually reflects per_pair / strict choices instead
        # of silently defaulting to intersection downstream.
        time_alignment = general.get("time_alignment")
        if time_alignment and time_alignment != "intersection":
            project["time_alignment"] = time_alignment

        eval_items = config.get("evaluation_items", {})
        variables = [k for k, v in eval_items.items() if v]

        reference = self.build_reference_section(config, variables, _maybe_transform_path)

        sim_data = config.get("sim_data", {})
        sim_general = sim_data.get("general", {})
        sim_source_configs = sim_data.get("source_configs", {})

        # Collect all sim source names
        all_sources: List[str] = []
        for var in variables:
            source_key = f"{var}_sim_source"
            sources = sim_general.get(source_key, [])
            if isinstance(sources, str):
                sources = [sources]
            for s in sources:
                if s and s not in all_sources:
                    all_sources.append(s)

        sim_entries: Dict[str, Dict[str, Any]] = {}
        for source_name in all_sources:
            src_cfg = sim_source_configs.get(source_name, {})
            src_general = _simulation_general(sim_data, source_name, openbench_root)

            model_nml = src_general.get("model_namelist", "") or src_general.get("model", "")
            model = self._detect_model_from_path(model_nml) if model_nml else "unknown"

            entry: Dict[str, Any] = {
                "model": model,
                "root_dir": _maybe_transform_path(src_general.get("root_dir", src_general.get("dir", ""))),
            }
            if src_general.get("data_type"):
                entry["data_type"] = src_general["data_type"]
            if src_general.get("grid_res"):
                entry["grid_res"] = src_general["grid_res"]
            if src_general.get("tim_res"):
                entry["tim_res"] = src_general["tim_res"]
            if src_general.get("time_position"):
                entry["time_position"] = src_general["time_position"]
            if src_general.get("data_groupby"):
                entry["data_groupby"] = src_general["data_groupby"]
            if src_general.get("prefix"):
                entry["prefix"] = src_general["prefix"]
            if src_general.get("suffix"):
                entry["suffix"] = src_general["suffix"]
            if src_general.get("fulllist"):
                entry["fulllist"] = _maybe_transform_path(src_general["fulllist"])
            if "mpas" in src_cfg:
                mpas_cfg = dict(src_cfg["mpas"]) if isinstance(src_cfg["mpas"], dict) else src_cfg["mpas"]
                if isinstance(mpas_cfg, dict) and (mpas_mesh := mpas_cfg.get("mesh_file")):
                    absolute = os.path.isabs(mpas_mesh) or is_windows_absolute_path(mpas_mesh)
                    if absolute:
                        mpas_cfg["mesh_file"] = _maybe_transform_path(mpas_mesh)
                entry["mpas"] = mpas_cfg
            if "forecast" in src_cfg and src_cfg["forecast"] is not None:
                entry["forecast"] = (
                    dict(src_cfg["forecast"]) if isinstance(src_cfg["forecast"], dict) else src_cfg["forecast"]
                )
            if "streams" in src_cfg:
                entry["streams"] = src_cfg["streams"]
            if mesh := src_cfg.get("mesh_file"):
                # Relative mesh paths follow the case root, which is already mapped.
                absolute = os.path.isabs(mesh) or is_windows_absolute_path(mesh)
                entry["mesh_file"] = _maybe_transform_path(mesh) if absolute else mesh
            if isinstance(src_cfg.get("variables"), dict) and src_cfg["variables"]:
                entry["variables"] = {
                    name: {
                        key: _transform_vertical_datum(
                            value, _maybe_transform_path, src_general.get("root_dir") or src_general.get("dir")
                        )
                        if key == "vertical_datum"
                        else value
                        for key, value in mapping.items()
                    }
                    for name, mapping in src_cfg["variables"].items()
                }

                for fields in entry["variables"].values():
                    spec = fields.get("station_mapping")
                    if isinstance(spec, dict) and (path := spec.get("file")):
                        if os.path.isabs(path) or is_windows_absolute_path(path):
                            fields["station_mapping"] = {**spec, "file": _maybe_transform_path(path)}

            # Preserve explicit GUI source labels; deriving from paths can collapse
            # distinct cases (Case01/foo and Case01/bar) into one YAML entry.
            label = source_name or self._derive_label(source_name, entry.get("root_dir", ""))
            if label in sim_entries:
                raise ValueError(f"Duplicate simulation label after export: {label}")
            sim_entries[label] = entry

        simulation = self._extract_sim_defaults(sim_entries)

        metrics_dict = config.get("metrics", {})
        metrics_list = [k for k, v in metrics_dict.items() if v]

        scores_dict = config.get("scores", {})
        scores_list = [k for k, v in scores_dict.items() if v]

        comparison: Optional[Dict[str, Any]] = None
        if general.get("comparison"):
            comp_items = [k for k, v in config.get("comparisons", {}).items() if v]
            if comp_items:
                comparison = {"enabled": True, "items": comp_items}

        stats_section: Optional[Dict[str, Any]] = None
        if general.get("statistics"):
            stat_items = [k for k, v in config.get("statistics", {}).items() if v]
            if stat_items:
                stats_section = {"enabled": True, "items": stat_items}

        eval_section: Dict[str, Any] = {"variables": variables}
        eval_clim = config.get("evaluation_climatology")
        if isinstance(eval_clim, dict) and eval_clim:
            eval_section["climatology"] = {str(k): _maybe_transform_path(str(v)) for k, v in eval_clim.items() if v}
        output: Dict[str, Any] = {
            "project": project,
            "evaluation": eval_section,
            "reference": reference,
            "simulation": simulation,
        }
        output["metrics"] = metrics_list
        output["scores"] = scores_list
        if comparison:
            output["comparison"] = comparison
        if stats_section:
            output["statistics"] = stats_section
        uncertainty = config.get("uncertainty")
        if isinstance(uncertainty, dict) and uncertainty:
            output["uncertainty"] = {k: v for k, v in uncertainty.items() if v is not None}
        output_only = project.get("only_drawing") or (general.get("evaluation") is False and general.get("comparison"))
        if output_only and config.get(_LEGACY_WSE_SOURCES):
            _restore_legacy_wse_execution(output, config[_LEGACY_WSE_SOURCES])

        return yaml.dump(output, default_flow_style=False, allow_unicode=True, sort_keys=False, indent=2)

    @staticmethod
    def build_reference_section(
        config: Dict[str, Any], variables: List[str], transform_path: Callable[[str], str] = str
    ) -> Dict[str, Any]:
        """Share runtime root and override precedence between export and filename preview."""
        reference: Dict[str, Any] = {}
        ref_data = config.get("ref_data", {})
        ref_general = ref_data.get("general", {})

        # ``_scan_root`` is GUI-only. Export data_root only when it came from
        # an explicit unified-config override, never from the scan text box.
        data_root = ref_general.get("data_root", "")
        if data_root and ref_data.get("_data_root_explicit"):
            reference["data_root"] = transform_path(data_root)
        if "_reference_zenodo" in config:
            reference["zenodo"] = config["_reference_zenodo"]

        for var in variables:
            source_key = f"{var}_ref_source"
            source = ref_general.get(source_key, "")
            if isinstance(source, list):
                cleaned = [s for s in source if s]
                if not cleaned:
                    continue
                # Single-element list → write a scalar so simple configs
                # stay simple; otherwise emit the list verbatim.
                reference[var] = cleaned[0] if len(cleaned) == 1 else cleaned
            elif source:
                reference[var] = source

        selected_refs_by_var: Dict[str, set[str]] = {}
        for var in variables:
            raw_source = ref_general.get(f"{var}_ref_source", "")
            selected_sources = raw_source if isinstance(raw_source, list) else [raw_source]
            selected_refs_by_var[var] = {name for name in selected_sources if name}

        def _reference_overrides() -> Dict[str, Any]:
            overrides: Dict[str, Any] = {}
            source_configs = ref_data.get("source_configs", {})
            for compound_key, source_cfg in source_configs.items():
                if not isinstance(source_cfg, dict) or "::" not in compound_key:
                    continue
                var_name, source_name = compound_key.split("::", 1)
                if var_name not in variables or source_name not in selected_refs_by_var.get(var_name, set()):
                    continue
                if not source_cfg.get("_explicit_override"):
                    continue
                override = overrides.setdefault(source_name, {})
                general_cfg = _reference_general_overrides(source_cfg)
                general = source_cfg.get("general", {}) if isinstance(source_cfg.get("general"), dict) else {}
                datum_root = general.get("root_dir") or general.get("dir")
                var_override = {}
                if general_cfg:
                    for key in (
                        "root_dir",
                        "dir",
                        "data_type",
                        "tim_res",
                        "time_position",
                        "data_groupby",
                        "timezone",
                        "grid_res",
                        "fulllist",
                    ):
                        value = general_cfg.get(key)
                        if value not in (None, ""):
                            out_key = "root_dir" if key == "dir" else key
                            override[out_key] = transform_path(value) if out_key in {"root_dir", "fulllist"} else value
                    syear = general_cfg.get("syear")
                    eyear = general_cfg.get("eyear")
                    if syear not in (None, "") or eyear not in (None, ""):
                        years = []
                        if syear not in (None, ""):
                            years.append(int(syear))
                        if eyear not in (None, ""):
                            years.append(int(eyear))
                        if years:
                            years_target = var_override if source_cfg.get("_years_scope") == "variable" else override
                            years_target["years"] = years
                for key, value in source_cfg.items():
                    if key in {
                        "general",
                        "_var_name",
                        "def_nml_path",
                        "var_config",
                        "_explicit_override",
                        "_years_scope",
                        "_dataset_years",
                        "_registry_general",
                    }:
                        continue
                    if key in {"years", "vertical_datum"} or value not in (None, ""):
                        var_override[key] = (
                            _transform_vertical_datum(value, transform_path, datum_root)
                            if key == "vertical_datum"
                            else value
                        )
                nested_var_cfg = source_cfg.get("var_config")
                if isinstance(nested_var_cfg, dict):
                    for key, value in nested_var_cfg.items():
                        if key == "_explicit_override":
                            continue
                        if key == "vertical_datum" or value not in (None, ""):
                            var_override.setdefault(
                                key,
                                _transform_vertical_datum(value, transform_path, datum_root)
                                if key == "vertical_datum"
                                else value,
                            )
                if var_override:
                    variables_override = override.setdefault("variables", {})
                    variables_override[var_name] = var_override
            return {source: override for source, override in overrides.items() if override}

        ref_overrides = _reference_overrides()
        if ref_overrides:
            reference["overrides"] = ref_overrides

        return reference

    def _detect_model_from_path(self, model_nml_path: str) -> str:
        """Detect model name from model_namelist path.

        Accepts both legacy paths (e.g. './nml/Mod_variables_definition/
        CoLM.nml') and bare canonical model names (e.g. 'CoLM')
        produced by the new scan-based PageSimData. The previous code
        always lowercased the stem and looked up an aliasing map; bare
        names not in the map were returned in lowercase form, which then
        failed to match the case-sensitive registry. Preserve the original
        stem case so v3 configs carry the canonical name unchanged.
        """
        if not model_nml_path:
            return "unknown"
        stem = simulation_model_name(Path(model_nml_path).stem)
        model_map = {
            "clm": "CLM5",
            "clm5": "CLM5",
            "noah": "NOAH",
            "noahmp5": "NoahMP5",
            "gldas": "GLDAS",
            "gldas2": "GLDAS",
            "era5land": "ERA5-Land",
            "era5-land": "ERA5-Land",
            "jules7": "JULES7",
            "vic5": "VIC5",
        }
        return model_map.get(stem.lower(), stem)

    def _derive_label(self, source_name: str, root_dir: str) -> str:
        """Derive a clean case label from source name or path."""
        import re

        match = re.search(r"(Case\d+)", root_dir)
        if match:
            return match.group(1)
        match = re.search(r"(\d+)_case", source_name)
        if match:
            return f"Case{match.group(1).zfill(2)}"
        return source_name

    def _extract_sim_defaults(self, entries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Extract _defaults from simulation entries if fields are shared."""
        if len(entries) < 2:
            return entries

        common_keys = ["model", "data_type", "grid_res", "tim_res", "data_groupby"]
        defaults: Dict[str, Any] = {}
        first = next(iter(entries.values()))
        for key in common_keys:
            val = first.get(key)
            if val is not None and all(e.get(key) == val for e in entries.values()):
                defaults[key] = val

        if not defaults:
            return entries

        result: Dict[str, Any] = {"_defaults": defaults}
        for label, entry in entries.items():
            cleaned = {k: v for k, v in entry.items() if k not in defaults or defaults[k] != v}
            result[label] = cleaned
        return result

    def export_all(
        self,
        config: Dict[str, Any],
        output_dir: str,
        basename: Optional[str] = None,
        openbench_root: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        Export all NML files to directory.

        Args:
            config: Configuration dictionary
            output_dir: Output directory path
            basename: Base name for files (defaults to config basename)
            openbench_root: OpenBench root directory for path conversion

        Returns:
            Dictionary of {file_type: file_path}
        """
        if basename is None:
            basename = config.get("general", {}).get("basename", "config")
        if not is_simple_project_name(basename):
            raise ValueError("Invalid project name.")

        if openbench_root is None:
            openbench_root = get_openbench_root()

        os.makedirs(output_dir, exist_ok=True)

        files = {}

        config_path = os.path.join(output_dir, "openbench.yaml")
        config_content = self.generate_config_yaml(config, case_output_dir=output_dir, openbench_root=openbench_root)
        with open(config_path, "w", encoding="utf-8") as f:
            f.write(config_content)
        files["config"] = config_path

        return files

    def sync_namelists(
        self, config: Dict[str, Any], output_dir: str, openbench_root: Optional[str] = None
    ) -> Dict[str, str]:
        """
        Sync namelists to output directory's nml/ subdirectory.

        Args:
            config: Configuration dictionary
            output_dir: Output directory path
            openbench_root: OpenBench root directory

        Returns:
            Dictionary of {source_name: copied_path}
        """
        if openbench_root is None:
            openbench_root = get_openbench_root()

        if not is_simple_project_name((config.get("general") or {}).get("basename")):
            raise ValueError("Invalid project name.")
        nml_dir = os.path.join(output_dir, "nml")
        sim_nml_dir = os.path.join(nml_dir, "sim")
        ref_nml_dir = os.path.join(nml_dir, "ref")
        os.makedirs(sim_nml_dir, exist_ok=True)
        os.makedirs(ref_nml_dir, exist_ok=True)

        eval_items = config.get("evaluation_items", {})
        selected_items = [k for k, v in eval_items.items() if v]

        copied_files = {}

        sim_data = config.get("sim_data", {})
        sim_def_nml = sim_data.get("def_nml", {})
        sim_source_configs = sim_data.get("source_configs", {})  # Get edited configs
        sim_copied, sim_model_files = self._copy_data_namelists(
            sim_def_nml, sim_nml_dir, selected_items, openbench_root, "sim", sim_source_configs
        )
        copied_files.update(sim_copied)

        # Copy model definition files for sim (into models/ subdirectory)
        sim_models_dir = os.path.join(sim_nml_dir, "models")

        for model_path in sim_model_files:
            if model_path:
                # Try to find the actual file (handle .nml -> .yaml conversion)
                actual_path = self._resolve_model_path(model_path)
                if actual_path and os.path.exists(actual_path):
                    # Always use .yaml extension for output
                    model_name = os.path.splitext(os.path.basename(actual_path))[0] + ".yaml"
                    dest_path = os.path.join(sim_models_dir, model_name)
                    self._copy_model_definition(actual_path, dest_path, selected_items)
                    copied_files[f"model_{model_name}"] = dest_path
                    continue
                # Bare registry model names (scan-based assignment) have no
                # definition file on disk — generate one from the registry.
                registry_content = model_definition_from_registry(model_path, selected_items)
                if registry_content is not None:
                    model_name = f"{model_path}.yaml"
                    dest_path = os.path.join(sim_models_dir, model_name)
                    os.makedirs(sim_models_dir, exist_ok=True)
                    with open(dest_path, "w", encoding="utf-8") as f:
                        yaml.dump(
                            registry_content, f, default_flow_style=False, allow_unicode=True, sort_keys=False, indent=2
                        )
                    copied_files[f"model_{model_name}"] = dest_path

        ref_data = config.get("ref_data", {})
        ref_def_nml = ref_data.get("def_nml", {})
        ref_source_configs = ref_data.get("source_configs", {})  # Get edited configs
        ref_copied, _ = self._copy_data_namelists(
            ref_def_nml, ref_nml_dir, selected_items, openbench_root, "ref", ref_source_configs
        )
        copied_files.update(ref_copied)

        # Note: Don't update config paths here - keep original paths in config
        # The exported YAML files handle path conversion separately

        return copied_files

    def _copy_data_namelists(
        self,
        def_nml: Dict[str, str],
        dest_dir: str,
        selected_items: List[str],
        openbench_root: str,
        data_type: str,
        source_configs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, str], Set[str]]:
        """
        Copy data source namelists with filtering.

        Args:
            def_nml: Dictionary of {source_name: nml_path}
            dest_dir: Destination directory
            selected_items: List of selected evaluation items
            openbench_root: OpenBench root directory
            data_type: "sim" or "ref"
            source_configs: Optional dictionary of edited source configurations
                           For ref data, keys are compound: "var_name::source_name"

        Returns:
            Tuple of (copied_files dict, model_definition_paths set)
        """
        copied_files = {}
        model_files = set()

        if source_configs is None:
            source_configs = {}

        # For ref data, reorganize source_configs by source_name with per-variable configs
        # source_configs uses compound key "var_name::source_name"
        organized_configs = {}  # {source_name: {"_general": {...}, var_name: {...}}}

        per_variable_sources = {
            key.split("::", 1)[1]
            for key, config in source_configs.items()
            if "::" in key
            and (
                config.get("_years_scope") == "variable"
                or "years" in config
                or config.get("general", {}).get("per_var_time_range")
            )
        }
        for key, config in source_configs.items():
            if "::" in key:
                # Compound key format: "var_name::source_name"
                var_name, source_name = key.split("::", 1)
                if source_name not in organized_configs:
                    organized_configs[source_name] = {}
                # Store general section (shared) - but use the first one, don't overwrite
                if "general" in config and "_general" not in organized_configs[source_name]:
                    organized_configs[source_name]["_general"] = config["general"].copy()
                # Store var-specific config - copy all fields except internal ones
                var_config = {}
                skip_fields = {
                    "general",
                    "_var_name",
                    "def_nml_path",
                    "_explicit_override",
                    "_years_scope",
                    "_dataset_years",
                    "_registry_general",
                    "years",
                }
                for field, value in config.items():
                    if field not in skip_fields:
                        var_config[field] = value

                # Store per-variable time range settings for this specific variable
                if source_name in per_variable_sources:
                    var_config.update(
                        _source_binding_time_range(
                            config,
                            [cfg for key, cfg in source_configs.items() if key.endswith(f"::{source_name}")],
                        )
                    )

                if var_config:
                    organized_configs[source_name][var_name] = var_config
            else:
                # Legacy format - source_name directly
                organized_configs[key] = {"_legacy": config}

        for source_name, nml_path in def_nml.items():
            dest_path = os.path.join(dest_dir, f"{source_name}.yaml")

            # Check if we have edited source config - use it instead of copying from file
            if source_name in organized_configs:
                model_path = self._write_source_config_organized(
                    organized_configs[source_name], dest_path, selected_items, openbench_root, data_type
                )
                copied_files[source_name] = dest_path
                if model_path:
                    model_files.add(model_path)
                continue

            # No edited config - copy from original file
            if not nml_path:
                continue

            src_path = _definition_path(nml_path, openbench_root)
            if not os.path.exists(src_path):
                continue

            model_path = self._copy_namelist_filtered(src_path, dest_path, selected_items, openbench_root)
            copied_files[source_name] = dest_path

            if model_path:
                model_files.add(model_path)

        return copied_files, model_files

    def _write_source_config(
        self, source_data: Dict[str, Any], dest_path: str, selected_items: List[str], openbench_root: str
    ) -> Optional[str]:
        """
        Write edited source configuration to a namelist file.
        (Legacy method - kept for backward compatibility)

        Args:
            source_data: The edited source configuration data
            dest_path: Destination file path
            selected_items: List of selected evaluation items
            openbench_root: OpenBench root directory

        Returns:
            Model definition path if found, None otherwise
        """
        filtered = {}
        model_path = None

        if "general" in source_data:
            general = source_data["general"].copy()

            if "root_dir" in general and general["root_dir"]:
                general["root_dir"] = to_absolute_path(general["root_dir"], openbench_root)
            if "dir" in general and general["dir"]:
                general["dir"] = to_absolute_path(general["dir"], openbench_root)
            if "fulllist" in general and general["fulllist"]:
                general["fulllist"] = to_absolute_path(general["fulllist"], openbench_root)
            if "model_namelist" in general and general["model_namelist"]:
                model_path = to_absolute_path(general["model_namelist"], openbench_root)
                # Update to point to models subdirectory to avoid conflicts with case files
                model_basename = os.path.splitext(os.path.basename(model_path))[0]
                dest_dir = os.path.dirname(dest_path)
                models_dir = os.path.join(dest_dir, "models")
                general["model_namelist"] = os.path.join(models_dir, model_basename + ".yaml")

            filtered["general"] = general

        # Extract legacy top-level variable mapping fields.
        var_mapping_keys = ["sub_dir", "varname", "varunit", "prefix", "suffix", "vertical_datum"]
        top_level_var_mapping = {}
        for key in var_mapping_keys:
            if key in source_data:
                top_level_var_mapping[key] = source_data[key]

        # Include selected evaluation items that exist in source_data (with type validation)
        # Don't create entries for variables that don't exist in the source
        for item in selected_items:
            if item in source_data:
                # Item exists in source data
                item_data = source_data[item]
                if isinstance(item_data, dict):
                    item_copy = item_data.copy()
                    # Add top-level var mapping fields if not already present
                    for key, value in top_level_var_mapping.items():
                        if key not in item_copy:
                            item_copy[key] = value
                    if "vertical_datum" in item_copy:
                        item_copy["vertical_datum"] = _transform_vertical_datum(
                            item_copy["vertical_datum"],
                            lambda path: to_absolute_path(path, openbench_root),
                            filtered.get("general", {}).get("root_dir") or filtered.get("general", {}).get("dir"),
                        )
                    filtered[item] = item_copy
                elif item_data is not None:
                    filtered[item] = item_data

        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        with open(dest_path, "w", encoding="utf-8") as f:
            yaml.dump(filtered, f, default_flow_style=False, allow_unicode=True, sort_keys=False, indent=2)

        return model_path

    def _write_source_config_organized(
        self,
        organized_data: Dict[str, Any],
        dest_path: str,
        selected_items: List[str],
        openbench_root: str,
        data_type: str,
    ) -> Optional[str]:
        """
        Write organized source configuration to a namelist file.
        Handles per-variable configurations properly.

        Args:
            organized_data: Dictionary with structure:
                           {"_general": {...}, "var_name1": {...}, "var_name2": {...}}
                           or {"_legacy": {...}} for old format
            dest_path: Destination file path
            selected_items: List of selected evaluation items
            openbench_root: OpenBench root directory
            data_type: "sim" or "ref"

        Returns:
            Model definition path if found, None otherwise
        """
        # Handle legacy format
        if "_legacy" in organized_data:
            return self._write_source_config(organized_data["_legacy"], dest_path, selected_items, openbench_root)

        filtered = {}
        model_path = None

        if "_general" in organized_data:
            general = organized_data["_general"].copy()

            if "root_dir" in general and general["root_dir"]:
                general["root_dir"] = to_absolute_path(general["root_dir"], openbench_root)
            if "dir" in general and general["dir"]:
                general["dir"] = to_absolute_path(general["dir"], openbench_root)
            if "fulllist" in general and general["fulllist"]:
                general["fulllist"] = to_absolute_path(general["fulllist"], openbench_root)
            if "model_namelist" in general and general["model_namelist"]:
                model_path = to_absolute_path(general["model_namelist"], openbench_root)
                # Update to point to models subdirectory to avoid conflicts with case files
                model_basename = os.path.splitext(os.path.basename(model_path))[0]
                dest_dir = os.path.dirname(dest_path)
                models_dir = os.path.join(dest_dir, "models")
                general["model_namelist"] = os.path.join(models_dir, model_basename + ".yaml")

            # Remove UI-only field from output
            general.pop("per_var_time_range", None)

            any_per_var = any(organized_data.get(item, {}).get("per_var_time_range", False) for item in selected_items)

            # If any variable uses per-variable time range, remove from general
            if any_per_var:
                general.pop("syear", None)
                general.pop("eyear", None)

            filtered["general"] = general

        for item in selected_items:
            if item in organized_data:
                item_data = organized_data[item]
                if isinstance(item_data, dict):
                    var_config = item_data.copy()

                    # Remove per_var_time_range from output (it's only for UI control)
                    var_config.pop("per_var_time_range", None)

                    if "vertical_datum" in var_config:
                        var_config["vertical_datum"] = _transform_vertical_datum(
                            var_config["vertical_datum"],
                            lambda path: to_absolute_path(path, openbench_root),
                            filtered.get("general", {}).get("root_dir") or filtered.get("general", {}).get("dir"),
                        )
                    if var_config:  # Only add if there's data
                        filtered[item] = var_config
                elif item_data is not None:
                    filtered[item] = item_data

        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        with open(dest_path, "w", encoding="utf-8") as f:
            yaml.dump(filtered, f, default_flow_style=False, allow_unicode=True, sort_keys=False, indent=2)

        return model_path

    def _copy_namelist_filtered(
        self, src_path: str, dest_path: str, selected_items: List[str], openbench_root: str
    ) -> Optional[str]:
        """
        Copy a namelist file with smart filtering.

        Only keeps general section and selected evaluation items.
        Converts all paths to absolute.

        Args:
            src_path: Source file path
            dest_path: Destination file path
            selected_items: List of selected evaluation items
            openbench_root: OpenBench root directory

        Returns:
            Model definition path if found, None otherwise
        """
        content = _read_definition(src_path)

        filtered = {}
        model_path = None

        # Always keep general section
        if "general" in content:
            general = content["general"].copy()

            if "root_dir" in general and general["root_dir"]:
                general["root_dir"] = to_absolute_path(general["root_dir"], openbench_root)
            if "dir" in general and general["dir"]:
                general["dir"] = to_absolute_path(general["dir"], openbench_root)
            if "fulllist" in general and general["fulllist"]:
                general["fulllist"] = to_absolute_path(general["fulllist"], openbench_root)
            if "model_namelist" in general and general["model_namelist"]:
                model_path = to_absolute_path(general["model_namelist"], openbench_root)
                # Update to point to models subdirectory to avoid conflicts with case files
                model_basename = os.path.splitext(os.path.basename(model_path))[0]
                dest_dir = os.path.dirname(dest_path)
                models_dir = os.path.join(dest_dir, "models")
                general["model_namelist"] = os.path.join(models_dir, model_basename + ".yaml")

            filtered["general"] = general

        # Keep only selected evaluation items (with type validation)
        for item in selected_items:
            if item in content:
                item_data = content[item]
                if isinstance(item_data, dict):
                    # sub_dir doesn't need path conversion (it's relative to root_dir)
                    filtered[item] = item_data.copy()
                    if "vertical_datum" in filtered[item]:
                        filtered[item]["vertical_datum"] = _transform_vertical_datum(
                            filtered[item]["vertical_datum"],
                            lambda path: to_absolute_path(path, openbench_root),
                            filtered.get("general", {}).get("root_dir") or filtered.get("general", {}).get("dir"),
                        )
                elif item_data is not None:
                    filtered[item] = item_data

        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        with open(dest_path, "w", encoding="utf-8") as f:
            yaml.dump(filtered, f, default_flow_style=False, allow_unicode=True, sort_keys=False, indent=2)

        return model_path

    def _copy_model_definition(self, src_path: str, dest_path: str, selected_items: List[str]):
        """
        Copy a model definition file with filtering.

        Only keeps general section and selected evaluation items.

        Args:
            src_path: Source file path
            dest_path: Destination file path
            selected_items: List of selected evaluation items
        """
        content = _read_definition(src_path)

        filtered = {}

        # Always keep general section (with type validation)
        if "general" in content and isinstance(content["general"], dict):
            filtered["general"] = content["general"].copy()

        # Keep only selected evaluation items (with type validation)
        for item in selected_items:
            if item in content:
                item_data = content[item]
                if isinstance(item_data, dict):
                    filtered[item] = item_data.copy()
                elif item_data is not None:
                    filtered[item] = item_data

        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        with open(dest_path, "w", encoding="utf-8") as f:
            yaml.dump(filtered, f, default_flow_style=False, allow_unicode=True, sort_keys=False, indent=2)

    def _resolve_model_path(self, model_path: str) -> Optional[str]:
        """
        Resolve a model path, handling only explicit paths and adjacent
        .nml -> .yaml compatibility.

        Args:
            model_path: Path to model definition file (may be .nml or .yaml)

        Returns:
            Actual path to the file if found, None otherwise
        """
        if os.path.exists(model_path):
            return model_path

        # Keep the one compatibility case that is independent of install
        # layout: a legacy .nml reference may point at a side-by-side .yaml.
        if model_path.endswith(".nml"):
            yaml_path = model_path[:-4] + ".yaml"
            if os.path.exists(yaml_path):
                return yaml_path

        return None

    def _update_config_nml_paths(self, config: Dict[str, Any], output_dir: str):
        """
        Update config def_nml paths to point to local nml/ directory.

        Args:
            config: Configuration dictionary (modified in place)
            output_dir: Output directory path
        """
        nml_dir = os.path.join(output_dir, "nml")

        sim_data = config.get("sim_data", {})
        sim_def_nml = sim_data.get("def_nml", {})
        for source_name in sim_def_nml:
            sim_def_nml[source_name] = os.path.join(nml_dir, "sim", f"{source_name}.yaml")

        ref_data = config.get("ref_data", {})
        ref_def_nml = ref_data.get("def_nml", {})
        for source_name in ref_def_nml:
            ref_def_nml[source_name] = os.path.join(nml_dir, "ref", f"{source_name}.yaml")

    def _find_openbench_install_root(self, openbench_root: Optional[str] = None) -> Optional[str]:
        """
        Find the actual OpenBench installation directory.

        This is distinct from the project output directory. In v3 the
        installation directory contains pyproject.toml plus
        src/openbench/cli/main.py (editable layout). The pre-v3 markers
        (openbench/openbench.py, nml/nml-yaml/stats.yaml) no longer
        exist and are not checked.

        Args:
            openbench_root: A potential OpenBench root (may be output dir)

        Returns:
            Path to OpenBench installation directory, or None if not found
        """
        # Check if provided openbench_root is actually the installation
        if openbench_root and self._is_openbench_installation(openbench_root):
            return openbench_root

        env_root = os.environ.get("OPENBENCH_ROOT")
        if env_root and self._is_openbench_installation(env_root):
            return env_root

        detected_root = get_openbench_root()
        if detected_root and self._is_openbench_installation(detected_root):
            return detected_root

        # Search common locations
        search_paths = [
            os.path.expanduser("~/Desktop/OpenBench"),
            os.path.expanduser("~/Documents/OpenBench"),
            os.path.expanduser("~/OpenBench"),
            "/opt/OpenBench",
            "/usr/local/OpenBench",
        ]

        for path in search_paths:
            if self._is_openbench_installation(path):
                return path

        return None

    def _is_openbench_installation(self, path: str) -> bool:
        """
        Check if a path is a valid OpenBench v3 installation directory.

        Delegates to :func:`openbench.gui.path_utils.looks_like_openbench_root`
        so the GUI's three places that have to validate this (this
        method, page_runtime browse dialog, page_run_monitor manual
        select) all use one definition of "valid".
        """
        from openbench.gui.path_utils import looks_like_openbench_root

        return looks_like_openbench_root(path)

    def cleanup_unused_namelists(self, config: Dict[str, Any], output_dir: str):
        """
        Remove namelist files that are no longer used.

        Args:
            config: Configuration dictionary
            output_dir: Output directory path
        """
        if not is_simple_project_name((config.get("general") or {}).get("basename")):
            raise ValueError("Invalid project name.")
        nml_dir = os.path.join(output_dir, "nml")
        if not os.path.exists(nml_dir):
            return

        sim_sources = set(config.get("sim_data", {}).get("def_nml", {}).keys())
        ref_sources = set(config.get("ref_data", {}).get("def_nml", {}).keys())

        sim_nml_dir = os.path.join(nml_dir, "sim")
        if os.path.exists(sim_nml_dir):
            for filename in os.listdir(sim_nml_dir):
                if filename.endswith(".yaml"):
                    source_name = filename[:-5]  # Remove .yaml
                    if source_name not in sim_sources and not source_name.startswith("model_"):
                        os.remove(os.path.join(sim_nml_dir, filename))

        ref_nml_dir = os.path.join(nml_dir, "ref")
        if os.path.exists(ref_nml_dir):
            for filename in os.listdir(ref_nml_dir):
                if filename.endswith(".yaml"):
                    source_name = filename[:-5]  # Remove .yaml
                    if source_name not in ref_sources:
                        os.remove(os.path.join(ref_nml_dir, filename))

    def _has_per_var_time_range(self, config: Dict[str, Any]) -> bool:
        """
        Check if any source has per_var_time_range enabled.

        Args:
            config: Configuration dictionary

        Returns:
            True if any source has per_var_time_range enabled
        """
        ref_source_configs = config.get("ref_data", {}).get("source_configs", {})
        for source_config in ref_source_configs.values():
            general = source_config.get("general", {})
            if general.get("per_var_time_range", False):
                return True

        sim_source_configs = config.get("sim_data", {}).get("source_configs", {})
        for source_config in sim_source_configs.values():
            general = source_config.get("general", {})
            if general.get("per_var_time_range", False):
                return True

        return False
