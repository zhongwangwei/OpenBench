"""RegistryManager: loads and queries reference datasets and model profiles.

Built-in catalogs live in the package registry directory
(src/openbench/data/registry/). User registrations are written to overlay
catalogs under ~/.openbench/ so package files stay immutable in both editable
and wheel installs.

Loading order (later entries override earlier):
1. Built-in catalog:  <package>/data/registry/reference_catalog.yaml
2. Fallback user dir: ~/.openbench/references/reference_catalog.yaml  (only if exists)
3. Fallback individuals: ~/.openbench/references/*.yaml    (only if exists)
Same for model_catalog.yaml / models/*.yaml.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from importlib.resources import files
import logging
from pathlib import Path
import re
import sys
from typing import Any, Optional

if sys.version_info >= (3, 11):
    from importlib.resources.abc import Traversable
else:
    from importlib.abc import Traversable

import yaml

from openbench.config.user_settings import get_user_config_dir, resolve_reference_root
from openbench.data.registry.schema import (
    FallbackVar,
    ModelProfile,
    ReferenceDataset,
    StationMatchingConfig,
    VariableMapping,
    reference_grid_res,
)
from openbench.data.registry.station_names import (
    URBAN_PRODUCTS,
    canonical_station_name,
    canonical_station_overlays,
    station_products,
)
from openbench.util.names import (
    LEGACY_CORRECTED_WSE,
    TODAYS_EARTH,
    TODAYS_EARTH_ALIASES,
    WATER_SURFACE_ELEVATION,
    canonical_variable_name,
    corrected_wse_source_name,
    get_mapping_key_case_insensitive,
    normalize_name,
)

logger = logging.getLogger(__name__)

# Parsing the two large bundled catalogs dominates short CLI commands.
_CATALOG_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

# The single authoritative registry directory (inside the package). Keep this
# as an importlib.resources Traversable; converting it to Path breaks when
# OpenBench is imported directly from a zipped wheel.
REGISTRY_DIR = files("openbench.data.registry")

_RESERVED_REFERENCE_FILES = {"reference_catalog.yaml", "reference_profiles.yaml"}
_RESERVED_MODEL_FILES = {"model_catalog.yaml", "aliases.yaml"}
_RESOLUTION_SUFFIXES = ("_LowRes", "_MidRes", "_HigRes")
# These old labels point to the same files. Preserve frequency and resolution.
GRID_REFERENCE_ALIASES = {
    "ET_Xu_etal_2025_MidRes": "ET_Xu_etal_2025_0p25_MidRes",
    "Rn-Xu2022_MidRes": "Rn-Xu2022_0p25_MidRes",
    "MSWX_0p25_LowRes": "MSWX_LowRes",
    "MSWX_MidRes": "MSWX_0p25_MidRes",
}
_GRID_ALIAS_NAMES = {normalize_name(name): name for name in GRID_REFERENCE_ALIASES}
_RETIRED_REFERENCE_ALIASES = {
    **{normalize_name(name): normalize_name(target) for name, target in GRID_REFERENCE_ALIASES.items()},
    "giems_mc": "giems-mc_v1.1_lowres",
    "giems_mc_lowres": "giems-mc_v1.1_lowres",
    "giems-mc": "giems-mc_v1.1_lowres",
    "giems-mc_lowres": "giems-mc_v1.1_lowres",
}
# Legacy built-in entries retained strictly for migrating sparse user overlays.
_RETIRED_REFERENCE_BASES: dict[str, dict[str, Any]] = {
    "giems_mc_lowres": {
        "name": "GIEMS_MC_LowRes",
        "description": (
            "Legacy sum of GIEMS-MC wetlands, permanent water and rice paddies (can exceed 100%; diagnostic only)"
        ),
        "category": "Water",
        "data_type": "grid",
        "tim_res": "Month",
        "data_groupby": "single",
        "timezone": 0,
        "root_dir": "${OPENBENCH_REF_ROOT}/Grid/LowRes",
        "years": [1992, 2020],
        "grid_res": 0.25,
        "variables": {
            "Inundation_Area": {
                "varname": "water_surface_area",
                "varunit": "m2",
                "sub_dir": "Water/Inundation_Area/GIEMS_MC",
                "prefix": "GIEMS-MC_water_area_map_setrange",
            },
            "Inundation_Fraction": {
                "varname": "total_water_fraction",
                "varunit": "fraction",
                "sub_dir": "Water/Inundation_Fraction/GIEMS_MC",
                "prefix": "GIEMS-MC_water_fraction_map_setrange",
            },
        },
        "_provenance": {
            "data_groupby": "profile",
            "tim_res": "nc",
            "grid_res": "scan",
        },
    }
}


def reference_choices(variable_key: str, refs: list[ReferenceDataset]) -> list[ReferenceDataset]:
    """Filter new selections only. Explicit lookups retain the original files and DOI."""
    # Only retire standard files covered by the composite. Keep custom paths and station selections.
    if any(r.name in URBAN_PRODUCTS for r in refs):
        by_name = {r.name: r for r in refs}
        hidden = set()
        for name, products in URBAN_PRODUCTS.items():
            merged = by_name.get(name)
            if merged is None or merged.fulllist:
                continue
            for old, stem in products.items():
                ref = by_name.get(old)
                if ref is None or ref.root_dir != merged.root_dir or ref.fulllist:
                    continue
                if ref.variables.keys() <= merged.variables.keys() and all(
                    v.prefix == stem and not (v.fulllist or v.sub_dir or v.suffix) for v in ref.variables.values()
                ):
                    hidden.add(old)
        refs = [ref for ref in refs if ref.name not in hidden]
    # Keep the dedicated daily snow series as the default for new projects.
    if variable_key == "snow_depth" and any(ref.name == "SMAP_L4_MidRes" for ref in refs):
        return [ref for ref in refs if ref.name != "SMAP_L4_0p25_MidRes"]
    return refs


def _retired_descriptor(key: str) -> dict | None:
    name = _GRID_ALIAS_NAMES.get(key)
    if name is None:
        return _RETIRED_REFERENCE_BASES.get(key)
    # Sparse overlays inherit the shipped descriptor, never another user's edits.
    with _open_yaml_resource(REGISTRY_DIR / "reference_catalog.yaml") as stream:
        raw = yaml.load(stream, Loader=_CATALOG_LOADER).get(GRID_REFERENCE_ALIASES[name])
    if raw is not None:
        raw["name"] = name
        if name == "MSWX_0p25_LowRes":
            raw["variables"].pop("Precipitation", None)
    return raw


def _retired_reference_base(key: str, overlay: dict) -> ReferenceDataset | None:
    """Recover a retired base only for an overlay, never a standalone registration."""
    raw = _retired_descriptor(key)
    if raw is None or not isinstance(overlay, dict) or overlay.get("_deleted") or overlay.get("_standalone"):
        return None
    variables = overlay.get("variables")
    has_location = bool(overlay.get("root_dir") or overlay.get("fulllist"))
    if overlay.get("data_type") and overlay.get("tim_res") and has_location and isinstance(variables, dict):
        # Compaction could leave type, frequency, and root_dir alongside edited
        # varname/varunit fields without standalone metadata.
        matched_raw = False
        for name, mapping in variables.items():
            if not isinstance(mapping, dict):
                break
            if get_mapping_key_case_insensitive(raw["variables"], name) is not None:
                matched_raw = True
                if ("varname" not in mapping and "compute" not in mapping) or "varunit" not in mapping:
                    break
        else:
            if not matched_raw or any(
                str(overlay[field]).casefold() != raw[field].casefold() for field in ("data_type", "tim_res")
            ):
                return None
            # Old saves removed unchanged fields individually. Metadata and
            # paths can all be edits, but a repeated default rules out a delta.
            from openbench.data.registry.overlay_audit import _raw_delta, _strip_name

            entry = _strip_name(overlay, raw["name"])
            if _raw_delta(raw, entry) != entry:
                return None
    with quiet_unresolved_env():
        return _build_reference(copy.deepcopy(raw))


def reference_lookup_key(
    name: str,
    references: dict[str, ReferenceDataset],
    variable: str | None = None,
    *,
    deleted: set[str] | frozenset[str] | None = None,
    resolve_retired_alias: bool = True,
) -> str:
    """Prefer explicit user registrations and deletion tombstones over retired aliases."""
    key = normalize_name(canonical_station_name(name, variable))
    if key in references or not resolve_retired_alias:
        return key
    if deleted and key in deleted:
        return key
    if any(f"{key}{normalize_name(suffix)}" in references for suffix in _RESOLUTION_SUFFIXES):
        return key
    if deleted and any(f"{key}{normalize_name(suffix)}" in deleted for suffix in _RESOLUTION_SUFFIXES):
        return key
    target = _RETIRED_REFERENCE_ALIASES.get(key)
    if target is None:
        return key
    siblings = [alias for alias, alias_target in _RETIRED_REFERENCE_ALIASES.items() if alias_target == target]
    if (deleted and any(alias in deleted for alias in siblings)) or any(alias in references for alias in siblings):
        return key
    return target


def canonical_model_key(name: str) -> str:
    """Return the canonical registry key for model names that are behavioral aliases."""
    key = normalize_name(name)
    if key in TODAYS_EARTH_ALIASES:
        return TODAYS_EARTH.casefold()
    return "colm" if key == "colm2024" else key


def retired_colm_copy(entry) -> bool:
    """Recognize only the exact inactive CoLM descriptor shipped alongside CoLM2024."""
    if not isinstance(entry, dict) or entry.get("description") != "Common Land Model legacy model profile":
        return False
    import hashlib
    import json

    # An edited profile is user data, even when most of its fields match old defaults.
    digest = hashlib.sha256(json.dumps(entry, sort_keys=True, default=str).encode()).hexdigest()
    return digest == "d8615a0637fca7a6505b04ee356753e09e16d07e9f51378f5824b0d945daee14"


def canonical_model_overlays(catalog: dict) -> dict:
    """Read historical model overrides under their current names without rewriting user files."""
    if not isinstance(catalog, dict):
        return catalog
    for alias in [name for name in catalog if normalize_name(name) in TODAYS_EARTH_ALIASES]:
        catalog = dict(catalog)
        entry = catalog.pop(alias)
        key = get_mapping_key_case_insensitive(catalog, TODAYS_EARTH)
        if key is not None:
            entry = _merge_model_spellings(entry, catalog.pop(key), TODAYS_EARTH)
        if isinstance(entry, dict) and "name" in entry:
            entry = {**entry, "name": TODAYS_EARTH}
        catalog[TODAYS_EARTH] = entry
    key = get_mapping_key_case_insensitive(catalog, "CoLM")
    if key is not None and retired_colm_copy(catalog[key]):
        catalog = dict(catalog)
        del catalog[key]
        key = None
    legacy = get_mapping_key_case_insensitive(catalog, "CoLM2024")
    if legacy is None:
        return catalog
    result = dict(catalog)
    entry = result.pop(legacy)
    if isinstance(entry, dict) and "name" in entry:
        entry = {**entry, "name": "CoLM"}
    if key is not None:
        # CoLM2024 was the active profile in catalogs containing both spellings.
        entry = _merge_model_spellings(result.pop(key), entry, "CoLM")
    result["CoLM"] = entry
    return result


def _merge_model_spellings(previous, entry, name):
    from openbench.data.registry.scanner import _deep_merge_profile_dicts

    if not isinstance(previous, dict) or not isinstance(entry, dict):
        raise ValueError(f"Invalid duplicate {name} model entries")
    if previous.get("_deleted") or entry.get("_deleted"):
        return entry
    removed = [*previous.get("_delete_variables", []), *entry.get("_delete_variables", [])]
    merged = _deep_merge_profile_dicts(previous, entry)
    if removed:
        merged["_delete_variables"] = list(dict.fromkeys(removed))
    return merged


def _get_user_dir() -> Path:
    """Return the user config directory (~/.openbench)."""
    return get_user_config_dir()


def user_reference_catalog_path(user_dir: str | Path | None = None) -> Path:
    """Return the user-overlay reference catalog path for ``user_dir``.

    This is the single source for the catalog layout: writers that prepare a
    catalog for another process (e.g. the smoke-test fixture) must use it so
    they stay in sync with the registry's reader below.
    """
    if user_dir is None:
        user_dir = get_user_config_dir()
    return Path(user_dir) / "references" / "reference_catalog.yaml"


def get_writable_model_catalog_path() -> Path:
    """Return the user overlay path for writing model catalog entries.

    The package registry remains the bundled default catalog. User-created
    or edited model profiles are always written to ~/.openbench/models/.
    """
    fallback = _get_user_dir() / "models"
    return fallback / "model_catalog.yaml"


def get_writable_reference_catalog_path() -> Path:
    """Return the user overlay path for writing reference catalog entries.

    The package registry remains the bundled default catalog. User-created
    or scanned reference entries are always written to ~/.openbench/references/.
    """
    fallback = _get_user_dir() / "references"
    return fallback / "reference_catalog.yaml"


def get_writable_reference_profiles_path() -> Path:
    """Return the user overlay path for writing reference profile entries.

    The package registry remains the bundled default profile set. User-created
    scanner profiles are always written to ~/.openbench/references/.
    """
    fallback = _get_user_dir() / "references"
    return fallback / "reference_profiles.yaml"


def get_legacy_reference_profiles_path() -> Path:
    """Return the old user profile path kept for read compatibility."""
    return _get_user_dir() / "reference_profiles.yaml"


_REGISTRY_CACHE: Optional["RegistryManager"] = None

_UNRESOLVED_ENV_VARS_WARNED: set = set()
_QUIET_UNRESOLVED_ENV = 0


class quiet_unresolved_env:
    """Skip the unset-variable warning while building objects only to compare them."""

    def __enter__(self):
        global _QUIET_UNRESOLVED_ENV
        _QUIET_UNRESOLVED_ENV += 1
        return self

    def __exit__(self, *exc):
        global _QUIET_UNRESOLVED_ENV
        _QUIET_UNRESOLVED_ENV -= 1
        return False


def _is_file_resource(path: Any) -> bool:
    """Return True for either a filesystem Path or a Traversable file."""
    if hasattr(path, "is_file"):
        return path.is_file()
    return Path(path).is_file()


def _is_dir_resource(path: Any) -> bool:
    """Return True for either a filesystem Path or a Traversable directory."""
    if hasattr(path, "is_dir"):
        return path.is_dir()
    return Path(path).is_dir()


def _iter_yaml_resources(directory: Any) -> list[Any]:
    """List YAML children from a filesystem Path or Traversable directory."""
    if not _is_dir_resource(directory):
        return []
    if hasattr(directory, "glob"):
        return sorted(directory.glob("*.yaml"))
    return sorted(
        (
            child
            for child in directory.iterdir()
            if getattr(child, "name", "").endswith(".yaml") and _is_file_resource(child)
        ),
        key=lambda child: child.name,
    )


def _open_yaml_resource(path: Any):
    """Open a filesystem Path or Traversable YAML resource as text."""
    return path.open("r", encoding="utf-8")


def _same_concrete_path(left: Any, right: Any) -> bool:
    """Best-effort concrete path comparison, false for virtual resources."""
    try:
        return Path(left).resolve() == Path(right).resolve()
    except (TypeError, ValueError, OSError):
        return False


def _expand_env_path(value, context: str = "", *, ref_root: str | None = None) -> Optional[str]:
    """Expand catalog templates, retaining unresolved variables for validation."""
    if not isinstance(value, str):
        return value
    from openbench.config.user_settings import expand_path_with_ref_root

    expanded = expand_path_with_ref_root(value, ref_root=ref_root, resolve_root_fn=resolve_reference_root)
    warn_unresolved_path(expanded, context, catalog_template=True)
    return expanded


def _clear_omitted_reference_fields(snapshot: dict, base: dict) -> None:
    """Encode removals in a complete reference so a deep merge cannot undo them."""
    for key in ("time_position", "grid_res", "root_dir", "fulllist", "station_matching", "_provenance"):
        if key in base:
            snapshot.setdefault(key, None)
    if "years" in base:
        snapshot.setdefault("years", [])
    variables = _canonical_variable_overlays(snapshot.get("variables"))
    snapshot["variables"] = variables
    names = {normalize_name(variable): variable for variable in variables}
    for name, fields in base["variables"].items():
        variable = names.get(normalize_name(name))
        if variable is None:
            variables[name] = None
        elif variables[variable] is not None:
            for field in fields:
                variables[variable].setdefault(field, "" if field in {"prefix", "suffix"} else None)


def _preserve_reference_paths(
    snapshot: dict, overlay: dict, base: dict | None = None, *, root_dir=None, fulllist=None
) -> None:
    """Keep unchanged path expressions and explicit pins when writing an expanded reference."""
    key = normalize_name(snapshot["name"])
    if base is None and _retired_reference_base(key, overlay) is not None:
        base = _retired_descriptor(key)
    for field, explicit in (("root_dir", root_dir), ("fulllist", fulllist)):
        original = overlay.get(field, (base or {}).get(field))
        if explicit is None and original is not None and snapshot.get(field) == _expand_env_path(original):
            snapshot[field] = original


def warn_unresolved_path(value: str | None, context: str, *, catalog_template: bool = False) -> None:
    """Report each missing variable once, after any project-specific root overrides."""
    if not value or "$" not in value or _QUIET_UNRESOLVED_ENV:
        return
    for name in re.findall(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", value):
        # Loading a catalog (including in workers) does not imply a dataset is used.
        if catalog_template and name == "OPENBENCH_REF_ROOT":
            continue
        if name not in _UNRESOLVED_ENV_VARS_WARNED:
            _UNRESOLVED_ENV_VARS_WARNED.add(name)
            logger.warning(
                "Reference path %s uses $%s which is unset. Set %s or override the path in the project.",
                context or value,
                name,
                name,
            )


def get_registry() -> "RegistryManager":
    """Get a cached RegistryManager instance (avoids re-reading YAML on every call)."""
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is None:
        _sync_legacy_user_overlays()
        _REGISTRY_CACHE = RegistryManager()
    return _REGISTRY_CACHE


def _sync_legacy_user_overlays() -> None:
    """Compact legacy overlays without replacing intentional user overrides."""
    try:
        from openbench.data.registry.overlay_audit import format_sync_notice, sync_legacy_overlays

        notice = format_sync_notice(sync_legacy_overlays())
        if notice:
            logger.warning("%s", notice)
    except Exception as e:  # registry hygiene must never block loading the registry
        logger.debug("Skipped user overlay sync: %s", e)


def clear_registry_cache() -> None:
    """Clear the cached instance (e.g., after registering new datasets)."""
    global _REGISTRY_CACHE
    _REGISTRY_CACHE = None


class RegistryManager:
    """Manages reference dataset and model profile descriptors."""

    supports_variable_grid_resolution = True

    def __init__(self, user_dir: Optional[Path] = None):
        self._references: dict[str, ReferenceDataset] = {}
        self._deleted_references: set[str] = set()
        self._corrected_references: dict[str, ReferenceDataset] = {}
        self._corrected_reference_conflicts: dict[str, str] = {}
        self._models: dict[str, ModelProfile] = {}
        self._model_aliases: dict[str, str] = dict(self.MODEL_ALIASES)
        self._var_index: dict[str, list[str]] = {}  # variable → [ref_keys]
        self.last_resolve_reason = ""

        # Primary: package registry directory
        self._load_reference_catalog(REGISTRY_DIR / "reference_catalog.yaml")
        self._load_reference_dir(REGISTRY_DIR / "references")
        self._load_model_catalog(REGISTRY_DIR / "model_catalog.yaml")
        self._load_model_dir(REGISTRY_DIR / "models")
        # Deletion must distinguish bundled entries from later user additions.
        self._bundled_references = frozenset(self._references)
        self._bundled_models = frozenset(self._models)

        # User overlay: deep-merge user directory on top of built-in
        # (only if different from package dir and exists)
        if user_dir is None:
            user_dir = get_user_config_dir()

        if user_dir.exists() and not _same_concrete_path(user_dir, REGISTRY_DIR):
            # ~/.openbench/references/reference_catalog.yaml + individual YAML files
            self._merge_reference_catalog(user_reference_catalog_path(user_dir))
            self._merge_reference_dir(user_dir / "references")
            # ~/.openbench/models/model_catalog.yaml + individual YAML files
            self._merge_model_catalog(user_dir / "models" / "model_catalog.yaml")
            self._merge_model_dir(user_dir / "models")
            self._load_user_model_aliases(user_dir / "models" / "aliases.yaml")

        # Build variable → references index (O(1) lookup instead of O(n) scan)
        self._build_var_index()

    def _build_var_index(self) -> None:
        """Pre-build variable → reference keys index for fast lookup."""
        self._corrected_references.clear()
        self._corrected_reference_conflicts.clear()
        for ref in self._references.values():
            corrected_key = get_mapping_key_case_insensitive(ref.variables, LEGACY_CORRECTED_WSE)
            if corrected_key is None:
                continue
            name = corrected_wse_source_name(ref.name)
            key = normalize_name(name)
            if key in self._references:
                self._corrected_reference_conflicts[key] = ref.name
                continue
            self._corrected_references[key] = replace(
                ref,
                name=name,
                variables={WATER_SURFACE_ELEVATION: ref.variables[corrected_key]},
                _corrected_wse_from=ref.name,
            )
        self._var_index.clear()
        for key, ref in (self._references | self._corrected_references).items():
            if key in self._corrected_reference_conflicts:
                continue
            for var_name in ref.variables:
                self._var_index.setdefault(normalize_name(canonical_variable_name(var_name)), []).append(key)

    @staticmethod
    def _reference_entry_with_name(name: str, data: dict) -> dict:
        """Use mapping keys as names for reference YAML mapping entries."""
        if not isinstance(data, dict):
            return data
        if data.get("name"):
            return data
        entry = dict(data)
        entry["name"] = name
        return entry

    # --- Loading ---

    def _load_reference_catalog(self, path: Any) -> None:
        """Load all references from a single catalog YAML file."""
        if not _is_file_resource(path):
            return
        try:
            with _open_yaml_resource(path) as f:
                catalog = yaml.load(f, Loader=_CATALOG_LOADER) or {}
            # Resolve once per catalog, including when no default is saved.
            ref_root = resolve_reference_root() or ""
            for name, data in catalog.items():
                try:
                    ref = _build_reference(self._reference_entry_with_name(name, data), ref_root=ref_root)
                    self._references[normalize_name(name)] = ref
                except Exception as e:
                    logger.warning("Failed to load reference '%s' from %s: %s", name, path.name, e)
        except Exception as e:
            logger.warning("Failed to read reference catalog %s: %s", path, e)

    def _load_reference_dir(self, directory: Any) -> None:
        """Load references from individual YAML files in a directory."""
        for path in _iter_yaml_resources(directory):
            try:
                with _open_yaml_resource(path) as f:
                    data = yaml.safe_load(f)
                if not data:
                    continue
                # Accept both {name: ..., variables: ...} and {Name: {...}, ...}
                # mapping formats (consistent with _merge_reference_dir).
                entries = {data["name"]: data} if "name" in data else data
                for name, entry in entries.items():
                    if not isinstance(entry, dict) or entry.get("_deleted"):
                        continue
                    ref = _build_reference(self._reference_entry_with_name(name, entry))
                    self._references[normalize_name(name)] = ref
            except Exception as e:
                logger.warning("Failed to load reference from %s: %s", path.name, e)

    def _load_model_catalog(self, path: Any) -> None:
        """Load all models from a single catalog YAML file."""
        if not _is_file_resource(path):
            return
        try:
            with _open_yaml_resource(path) as f:
                catalog = yaml.load(f, Loader=_CATALOG_LOADER) or {}
            for name, data in catalog.items():
                try:
                    m = _build_model(data)
                    self._models[normalize_name(name)] = m
                except Exception as e:
                    logger.warning("Failed to load model '%s' from %s: %s", name, path.name, e)
        except Exception as e:
            logger.warning("Failed to read model catalog %s: %s", path, e)

    def _load_model_dir(self, directory: Any) -> None:
        """Load models from individual YAML files in a directory."""
        for path in _iter_yaml_resources(directory):
            try:
                with _open_yaml_resource(path) as f:
                    data = yaml.safe_load(f)
                if data and "name" in data:
                    m = _build_model(data)
                    self._models[normalize_name(data["name"])] = m
            except Exception as e:
                logger.warning("Failed to load model from %s: %s", path.name, e)

    # --- User overlay (deep merge) ---

    def _merge_reference_entry(self, name: str, data: dict, path: Path) -> None:
        data = _migrate_legacy_entry_aliases(data, context=f"{path}:{name}")
        key = normalize_name(name)
        if isinstance(data, dict) and data.get("_deleted"):
            self._references.pop(key, None)
            self._deleted_references.add(key)
            logger.debug("Deleted reference '%s' via overlay tombstone (%s)", name, path.name)
            return
        self._deleted_references.discard(key)
        base = self._references.get(key) or _retired_reference_base(key, data)
        if base is not None:
            self._references[key] = _deep_merge_reference(base, data)
            logger.debug("Merged user overlay for reference '%s' from %s", name, path.name)
        else:
            self._references[key] = _build_reference(self._reference_entry_with_name(name, data))
            logger.debug("Added new user reference '%s' from %s", name, path.name)

    def _merge_reference_catalog(self, path: Path) -> None:
        """Deep-merge user reference catalog on top of built-in entries."""
        if not path.exists():
            return
        try:
            with open(path, encoding="utf-8-sig") as f:
                catalog = yaml.safe_load(f) or {}
            canonical_entries = canonical_station_overlays(catalog, strict=False)
            for name, data in canonical_entries.items():
                try:
                    self._merge_reference_entry(name, data, path)
                except Exception as e:
                    raise RuntimeError(f"Failed to merge user reference {name!r} from {path}: {e}") from e
        except Exception as e:
            raise RuntimeError(f"Failed to read user reference catalog {path}: {e}") from e

    def _merge_reference_dir(self, directory: Path) -> None:
        """Deep-merge individual user reference YAML files."""
        if not directory.exists():
            return
        for path in sorted(directory.glob("*.yaml")):
            if path.name in _RESERVED_REFERENCE_FILES:
                continue
            try:
                with open(path, encoding="utf-8-sig") as f:
                    data = yaml.safe_load(f)
                if not data:
                    continue
                # Support both {Name: {...}} and {name: ..., variables: ...} formats
                if "name" in data:
                    entries = {data["name"]: data}
                else:
                    entries = data
                for name, entry in canonical_station_overlays(entries, strict=False).items():
                    self._merge_reference_entry(name, entry, path)
            except Exception as e:
                raise RuntimeError(f"Failed to read user reference file {path}: {e}") from e

    def _merge_model_catalog(self, path: Path) -> None:
        """Deep-merge user model catalog on top of built-in entries."""
        if not path.exists():
            return
        try:
            with open(path, encoding="utf-8-sig") as f:
                catalog = yaml.safe_load(f) or {}
            for name, data in canonical_model_overlays(catalog).items():
                try:
                    data = _migrate_legacy_entry_aliases(data, context=f"{path}:{name}")
                    key = normalize_name(name)
                    if isinstance(data, dict) and data.get("_deleted"):
                        self._models.pop(key, None)
                        logger.debug("Deleted model '%s' via user overlay tombstone", name)
                        continue
                    if key in self._models:
                        self._models[key] = _deep_merge_model(self._models[key], data)
                        logger.debug("Merged user overlay for model '%s'", name)
                    else:
                        m = _build_model(data)
                        self._models[key] = m
                        logger.debug("Added new user model '%s'", name)
                except Exception as e:
                    logger.warning("Failed to merge user model '%s': %s", name, e)
        except Exception as e:
            logger.warning("Failed to read user model catalog %s: %s", path, e)

    def _load_user_model_aliases(self, path: Path) -> None:
        """Load user-defined model aliases from ~/.openbench/models/aliases.yaml."""
        if not path.exists():
            return
        try:
            with open(path, encoding="utf-8-sig") as f:
                aliases = yaml.safe_load(f) or {}
            if not isinstance(aliases, dict):
                logger.warning("Model aliases file must be a mapping: %s", path)
                return
            for alias, canonical in aliases.items():
                alias_key = normalize_name(alias)
                canonical_key = canonical_model_key(canonical)
                if alias_key and canonical_key:
                    self._model_aliases[alias_key] = canonical_key
        except Exception as e:
            logger.warning("Failed to read model aliases %s: %s", path, e)

    def _merge_model_dir(self, directory: Path) -> None:
        """Deep-merge individual user model YAML files."""
        if not directory.exists():
            return
        for path in sorted(directory.glob("*.yaml")):
            if path.name in _RESERVED_MODEL_FILES:
                continue
            try:
                with open(path, encoding="utf-8-sig") as f:
                    data = yaml.safe_load(f)
                if not data:
                    continue
                if "name" in data:
                    entries = {data["name"]: data}
                else:
                    entries = data
                for name, entry in canonical_model_overlays(entries).items():
                    entry = _migrate_legacy_entry_aliases(entry, context=f"{path}:{name}")
                    key = normalize_name(name)
                    if key in self._models:
                        self._models[key] = _deep_merge_model(self._models[key], entry)
                        logger.debug("Merged user overlay for model '%s' from %s", name, path.name)
                    else:
                        m = _build_model(entry)
                        self._models[key] = m
                        logger.debug("Added new user model '%s' from %s", name, path.name)
            except Exception as e:
                logger.warning("Failed to merge user model from %s: %s", path.name, e)

    # --- Resolution suffixes ---
    RESOLUTION_SUFFIXES = _RESOLUTION_SUFFIXES

    # --- Queries ---

    def list_references(self) -> list[ReferenceDataset]:
        return reference_choices("", self.all_references())

    def all_references(self) -> list[ReferenceDataset]:
        """Include legacy descriptors for remote snapshots and explicit lookups."""
        entries = self._references | self._corrected_references
        return sorted(
            (ref for key, ref in entries.items() if key not in self._corrected_reference_conflicts),
            key=lambda ref: ref.name,
        )

    def get_reference(
        self,
        name: str,
        sim_tim_res: Optional[str] = None,
        sim_grid_res: Optional[float] = None,
        *,
        var_name: str | None = None,
        resolve_retired_alias: bool = True,
    ) -> Optional[ReferenceDataset]:
        """Get a reference dataset by name, with optional auto-resolve.

        Exact name (e.g., 'GLEAM_v4.3a_LowRes') always returns directly.

        Base name (e.g., 'GLEAM_v4.3a') with resolution variants:
          - If sim_tim_res/sim_grid_res provided: picks the best match
          - Otherwise: returns None (use get_resolution_variants to see options)

        Auto-resolve rules:
          1. Time: ref frequency must be >= simulation frequency
          2. Space: prefer closest grid_res to simulation
          3. Tie-break: prefer lowest sufficient frequency (avoid waste)

        After a call, ``last_resolve_reason`` contains the decision trace
        (empty string for exact matches, human-readable for auto-resolve).
        """
        key = reference_lookup_key(
            name,
            self._references,
            var_name,
            deleted=self._deleted_references,
            resolve_retired_alias=resolve_retired_alias,
        )

        # Exact match — always wins
        if key in self._corrected_reference_conflicts:
            original = self._corrected_reference_conflicts[key]
            raise ValueError(
                f"Reference '{name}' conflicts with the corrected water-surface elevation source for '{original}'. "
                "Rename the separately registered reference to resolve the conflict."
            )
        reference = self._references.get(key) or self._corrected_references.get(key)
        if reference is not None:
            self.last_resolve_reason = ""
            return reference

        # Base name — try auto-resolve if sim resolution is provided
        variants = self.get_resolution_variants(key, resolve_retired_alias=resolve_retired_alias)
        if not variants:
            self.last_resolve_reason = ""
            return None

        if sim_tim_res is None and sim_grid_res is None:
            # No simulation context — can't auto-resolve
            self.last_resolve_reason = ""
            return None

        ref, reason = _auto_resolve_variant(
            variants, sim_tim_res=sim_tim_res, sim_grid_res=sim_grid_res, var_name=var_name
        )
        self.last_resolve_reason = reason
        return ref

    def get_resolution_variants(
        self,
        base_name: str,
        *,
        resolve_retired_alias: bool = True,
    ) -> dict[str, ReferenceDataset]:
        """Find all resolution variants of a dataset.

        Args:
            base_name: Base dataset name without resolution suffix (e.g., 'GLEAM_v4.3a')

        Returns:
            Dict mapping resolution label to ReferenceDataset.
            E.g., {'LowRes': ..., 'MidRes': ..., 'HigRes': ...}
        """
        variants: dict[str, ReferenceDataset] = {}
        base_key = reference_lookup_key(
            base_name,
            self._references,
            deleted=self._deleted_references,
            resolve_retired_alias=resolve_retired_alias,
        )
        if base_key in self._corrected_reference_conflicts:
            return variants

        for suffix in self.RESOLUTION_SUFFIXES:
            full_key = reference_lookup_key(
                f"{base_key}{suffix}",
                self._references,
                deleted=self._deleted_references,
                resolve_retired_alias=resolve_retired_alias,
            )
            if full_key in self._references and full_key not in self._corrected_reference_conflicts:
                label = suffix[1:]  # Strip leading underscore
                variants[label] = self._references[full_key]

        reference = self._references.get(base_key) or self._corrected_references.get(base_key)
        if reference is not None and not variants:
            variants["default"] = reference

        return variants

    def list_models(self) -> list[ModelProfile]:
        return sorted(self._models.values(), key=lambda m: m.name)

    # Alias map: alternative names → canonical name (all lowercase)
    MODEL_ALIASES: dict[str, str] = {
        "colm2024": "colm",
        "cama-flood": "cama",
        "camaflood": "cama",
        "cama_flood": "cama",
        "e3sm-land": "e3sm",
        "e3sm_land": "e3sm",
        "e3sm land": "e3sm",
        "e3sm-lnd": "e3sm",
        "e3sm_lnd": "e3sm",
        "ec-land": "ecland",
        "ec_land": "ecland",
        "ec land": "ecland",
        "ecmwf-ecland": "ecland",
        "ecmwf_ecland": "ecland",
        "ecmwf ecland": "ecland",
        "gfdl-lm4": "lm4",
        "gfdl_lm4": "lm4",
        "lm4-nuopc": "lm4",
        "lm4_nuopc": "lm4",
        "lm4 nuopc": "lm4",
        "lm4-nuopc-driver": "lm4",
        "lm4_nuopc_driver": "lm4",
        "orchidee_2_0": "orchidee",
        "orchidee-2-0": "orchidee",
        "orchidee_2_2": "orchidee",
        "orchidee-2-2": "orchidee",
        "orchidee_3": "orchidee",
        "orchidee-3": "orchidee",
        "orchidee_4": "orchidee",
        "orchidee-4": "orchidee",
        "orchidee_4_3": "orchidee",
        "orchidee-4-3": "orchidee",
        "orchidee_ol": "orchidee",
        "orchidee-ol": "orchidee",
    }

    def model_write_target(self, name: str) -> Optional[str]:
        """Name of the profile that an edit of ``name`` is saved onto, or None if unknown.

        Real profiles take precedence over spelling aliases, e.g. CaMaFlood.
        """
        key = canonical_model_key(name)
        if key in self._models:
            return self._models[key].name
        canonical = self._model_aliases.get(key)
        if canonical and canonical in self._models:
            return self._models[canonical].name
        return None

    def get_model(self, name: str) -> Optional[ModelProfile]:
        key = canonical_model_key(name)
        # Try direct lookup first
        result = self._models.get(key)
        if result:
            return result
        # Try alias
        canonical = self._model_aliases.get(key)
        if canonical:
            return self._models.get(canonical)
        return None

    def references_for_variable(self, variable: str) -> list[ReferenceDataset]:
        """Get reference choices for a new evaluation."""
        variable_key = normalize_name(canonical_variable_name(variable))
        refs = [
            self._references.get(key) or self._corrected_references[key]
            for key in self._var_index.get(variable_key, [])
        ]
        return reference_choices(variable_key, refs)

    # --- Write methods ---

    def save_model(self, name: str, profile: ModelProfile) -> None:
        """Save or update a model profile to the catalog."""
        from openbench.data.registry.overlay_audit import check_saved_entry_against_separate_files
        from openbench.data.registry.scanner import _catalog_write_lock

        catalog_path = get_writable_model_catalog_path()
        target = self.model_write_target(name)
        if target is not None and (normalize_name(target) != normalize_name(name) or target == "CoLM"):
            name = target
            profile = replace(profile, name=name)
        # Hold the cross-process lock across read->modify->write so concurrent
        # writers (GUI + CLI, HPC shared registry) cannot lose each other's edits.
        with _catalog_write_lock(catalog_path):
            catalog = canonical_model_overlays(self._read_catalog(catalog_path))
            existing_key = next(
                (candidate for candidate in catalog if normalize_name(candidate) == normalize_name(name)),
                None,
            )
            if existing_key is not None and existing_key != name:
                raise ValueError(
                    f"Model name '{name}' conflicts with existing catalog entry '{existing_key}' case-insensitively"
                )
            profile = replace(profile, variables=_canonicalize_variable_mappings(profile.variables))
            bundled_data = self._read_catalog(REGISTRY_DIR / "model_catalog.yaml")
            bundled_key = get_mapping_key_case_insensitive(bundled_data, name)
            bundled = _build_model({**bundled_data[bundled_key], "name": bundled_key}) if bundled_key else None
            catalog[name] = model_snapshot_overlay(profile, bundled)
            check_saved_entry_against_separate_files("models", catalog_path, name, profile)
            self._write_catalog(catalog_path, catalog)
        self._models[normalize_name(name)] = profile
        logger.info("Saved model '%s' to %s", name, catalog_path)

    def delete_model(self, name: str) -> None:
        """Delete a model profile from the catalog."""
        from openbench.data.registry.scanner import _catalog_write_lock

        catalog_path = get_writable_model_catalog_path()
        key = normalize_name(name)
        target = self.model_write_target(name)
        canonical = normalize_name(target) if target is not None else canonical_model_key(name)
        with _catalog_write_lock(catalog_path):
            catalog = canonical_model_overlays(self._read_catalog(catalog_path))
            catalog_key = None
            for candidate in list(catalog):
                if normalize_name(candidate) in {key, canonical}:
                    catalog_key = candidate
                    break
            bundled = canonical in self._bundled_models
            if catalog_key is not None and not bundled:
                catalog.pop(catalog_key, None)
                self._write_catalog(catalog_path, catalog)
            elif canonical in self._models or bundled:
                # Dropping only the overlay of a bundled profile would bring it back on load.
                profile_name = self._models[canonical].name if canonical in self._models else name
                if catalog_key is not None:
                    catalog.pop(catalog_key, None)
                catalog[profile_name] = {"name": profile_name, "_deleted": True}
                self._write_catalog(catalog_path, catalog)
        self._models.pop(canonical, None)
        self._models.pop(key, None)
        logger.info("Deleted model '%s'", name)

    def save_reference(self, name: str, dataset: ReferenceDataset) -> None:
        """Save or update a reference dataset to the catalog."""
        from openbench.data.registry.overlay_audit import check_saved_entry_against_separate_files
        from openbench.data.registry.scanner import _catalog_write_lock

        name = canonical_station_name(name)
        if station_products(name):
            raise ValueError("Select an individual station product before saving.")
        if normalize_name(name) in self._corrected_references:
            raise ValueError(
                f"'{name}' is derived from another reference. Edit the original reference or use a new name."
            )
        catalog_path = get_writable_reference_catalog_path()
        with _catalog_write_lock(catalog_path):
            catalog = canonical_station_overlays(self._read_catalog(catalog_path), strict=False)
            existing_key = next(
                (candidate for candidate in catalog if normalize_name(candidate) == normalize_name(name)),
                None,
            )
            existing_name = existing_key
            if existing_name is None:
                existing = self._references.get(normalize_name(name))
                existing_name = existing.name if existing is not None else None
            if existing_name is not None and existing_name != name:
                raise ValueError(
                    f"Reference name '{name}' conflicts with existing catalog entry '{existing_name}' case-insensitively"
                )
            dataset = replace(dataset, name=name, variables=_canonicalize_variable_mappings(dataset.variables))
            snapshot = dataset.to_dict()
            snapshot["root_dir"] = dataset.root_dir
            snapshot["fulllist"] = dataset.fulllist
            bundled_data = self._read_catalog(REGISTRY_DIR / "reference_catalog.yaml")
            bundled_key = get_mapping_key_case_insensitive(bundled_data, name)
            raw_base = bundled_data[bundled_key] if bundled_key else None
            if raw_base:
                current = _build_reference({**raw_base, "name": bundled_key}, expand_paths=False)
                _clear_omitted_reference_fields(snapshot, current.to_dict())
            raw_overlay = _migrate_legacy_entry_aliases(
                catalog.get(existing_key, {}) if existing_key else {}, context=f"{catalog_path}:{name}"
            )
            if (raw_base or existing_name is not None) and not raw_overlay.get("_deleted"):
                _preserve_reference_paths(snapshot, raw_overlay, raw_base)
            if normalize_name(name) in _RETIRED_REFERENCE_ALIASES:
                snapshot["_standalone"] = True
            catalog[name] = snapshot
            check_saved_entry_against_separate_files("references", catalog_path, name, dataset)
            self._write_catalog(catalog_path, catalog)
        self._deleted_references.discard(normalize_name(name))
        self._references[normalize_name(name)] = dataset
        self._build_var_index()
        logger.info("Saved reference '%s' to %s", name, catalog_path)

    def delete_reference(self, name: str) -> None:
        """Delete a reference dataset from the catalog."""
        from openbench.data.registry.scanner import _catalog_write_lock

        catalog_path = get_writable_reference_catalog_path()
        name = canonical_station_name(name)
        if station_products(name):
            raise ValueError("Select an individual station product before deleting.")
        key = normalize_name(name)
        if key in self._corrected_references:
            raise ValueError(f"'{name}' is derived from another reference. Edit the original reference to remove it.")
        with _catalog_write_lock(catalog_path):
            catalog = canonical_station_overlays(self._read_catalog(catalog_path), strict=False)
            catalog_key = get_mapping_key_case_insensitive(catalog, name)
            bundled = key in self._bundled_references
            bundled_or_retired = bundled or key in _RETIRED_REFERENCE_ALIASES
            if catalog_key is not None and not bundled_or_retired:
                catalog.pop(catalog_key, None)
                self._write_catalog(catalog_path, catalog)
            elif key in self._references or bundled_or_retired:
                # A bundled/retired reference needs a tombstone so the deletion survives a
                # restart (mirrors delete_model): dropping only its overlay, or
                # writing nothing, would let the bundled catalog or alias resurrect it.
                ref_name = self._references[key].name if key in self._references else name
                if catalog_key is not None:
                    catalog.pop(catalog_key, None)
                catalog[ref_name] = {"name": ref_name, "_deleted": True}
                self._write_catalog(catalog_path, catalog)
                self._deleted_references.add(key)
        self._references.pop(key, None)
        self._build_var_index()
        logger.info("Deleted reference '%s'", name)

    @staticmethod
    def _read_catalog(path: Traversable) -> dict:
        try:
            with path.open("r", encoding="utf-8-sig") as f:
                return yaml.safe_load(f) or {}
        except FileNotFoundError:
            return {}

    @staticmethod
    def _write_catalog(path: Path, catalog: dict) -> None:
        from openbench.data.registry.overlay_audit import (
            check_separate_file_overrides,
            overlay_kind_for_path,
            sparsify_overlay_catalog,
        )
        from openbench.data.registry.scanner import _atomic_yaml_write

        # An explicit save can canonicalize a legacy entry. Keep its competing
        # definitions recoverable using the scanner's existing backup protocol.
        previous = RegistryManager._read_catalog(path)
        if (path.name == "model_catalog.yaml" and previous != canonical_model_overlays(previous)) or (
            path.name == "reference_catalog.yaml" and previous != canonical_station_overlays(previous, strict=False)
        ):
            from openbench.data.registry.scanner import _backup_then_write

            _backup_then_write(path, catalog)
            return
        for entry in previous.values():
            variables = entry.get("variables") if isinstance(entry, dict) else None
            if isinstance(variables, dict) and len(variables) != len({canonical_variable_name(v) for v in variables}):
                from openbench.data.registry.scanner import _backup_then_write

                _backup_then_write(path, catalog)
                return

        overlay_kind = overlay_kind_for_path(path)
        if overlay_kind is not None:
            # An edit a separate overlay file undoes on load would appear saved until a restart.
            check_separate_file_overrides(overlay_kind, path, catalog)
            catalog = sparsify_overlay_catalog(overlay_kind, catalog)
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_yaml_write(path, catalog)


def _is_empty_value(value: Any) -> bool:
    if value in (None, ""):
        return True
    if isinstance(value, (list, tuple, set)):
        return all(_is_empty_value(item) for item in value)
    if isinstance(value, dict):
        return all(_is_empty_value(item) for item in value.values())
    return False


def _variable_mapping_has_content(mapping: VariableMapping) -> bool:
    return any(not _is_empty_value(value) for value in mapping.to_dict().values())


def _add_canonical_variable(variables: dict[str, VariableMapping], raw_name: str, mapping: VariableMapping) -> None:
    name = canonical_variable_name(raw_name)
    if name not in variables:
        variables[name] = mapping
        return

    existing = variables[name]
    if existing.to_dict() == mapping.to_dict():
        return

    existing_has_content = _variable_mapping_has_content(existing)
    mapping_has_content = _variable_mapping_has_content(mapping)
    if not existing_has_content and mapping_has_content:
        variables[name] = mapping
        return
    if existing_has_content and not mapping_has_content:
        return
    raise ValueError(f"Conflicting variable alias definitions for '{name}'")


def _canonicalize_variable_mappings(raw_variables: dict[str, VariableMapping]) -> dict[str, VariableMapping]:
    variables: dict[str, VariableMapping] = {}
    for name, mapping in raw_variables.items():
        _add_canonical_variable(variables, name, mapping)
    return variables


def model_snapshot_overlay(profile: ModelProfile, bundled: ModelProfile | None = None) -> dict:
    """Encode a complete editable profile, including fields the user cleared."""
    snapshot = profile.to_dict()
    snapshot["grid_res"] = profile.grid_res
    snapshot["time_offset"] = profile.time_offset or None
    if bundled and bundled.time_position:
        snapshot["time_position"] = profile.time_position
    snapshot["variables"] = {}
    variables = _canonicalize_variable_mappings(profile.variables)
    for name, mapping in variables.items():
        data = mapping.to_dict()
        for key in (
            "prefix",
            "suffix",
            "sub_dir",
            "fallbacks",
            "compute",
            "accumulated",
            "prefix_fallback",
            "vertical_datum",
        ):
            data.setdefault(key, getattr(mapping, key))
        if bundled:
            for key in ("time_position", "stream", "tim_res", "data_groupby"):
                if getattr(bundled.variables.get(name), key, None) is not None:
                    data[key] = getattr(mapping, key)
        snapshot["variables"][name] = data
    if bundled is not None:
        if bundled.streams:
            streams = snapshot.setdefault("streams", {})
            for key, fields in bundled.streams.items():
                current = get_mapping_key_case_insensitive(streams, key)
                if current is None:
                    streams[key] = None
                else:
                    streams[current] = {**dict.fromkeys(fields), **streams[current]}
        if profile.time_offset:
            offsets = dict(profile.time_offset)
            for key, original in (bundled.time_offset or {}).items():
                if key not in offsets:
                    offsets[key] = None
                elif isinstance(original, dict) and isinstance(offsets[key], dict):
                    offsets[key] = {**dict.fromkeys(original), **offsets[key]}
            snapshot["time_offset"] = offsets
        removed = [name for name in bundled.variables if get_mapping_key_case_insensitive(variables, name) is None]
        if removed:
            snapshot["_delete_variables"] = removed
    return snapshot


def _auto_resolve_variant(
    variants: dict[str, ReferenceDataset],
    sim_tim_res: Optional[str] = None,
    sim_grid_res: Optional[float] = None,
    *,
    var_name: str | None = None,
) -> tuple[Optional[ReferenceDataset], str]:
    """Pick the best reference variant matching simulation resolution.

    Rules:
      1. Time frequency must be >= simulation (ref can be same or higher, not lower)
      2. Among valid time matches, prefer closest spatial resolution to simulation
      3. Tie-break on spatial: prefer lowest sufficient time frequency (avoid waste)

    Returns:
        (best_ref, reason) — reason is a human-readable decision trace.
    """
    from openbench.data.registry._tim_res import _tim_res_rank

    sim_rank = _tim_res_rank(sim_tim_res) if sim_tim_res else -1
    reasons = []

    candidates = []
    for label, ref in variants.items():
        ref_rank = _tim_res_rank(ref.tim_res)
        if sim_rank >= 0 and ref_rank < sim_rank:
            continue  # Too low frequency — skip
        candidates.append((label, ref, ref_rank))

    if not candidates:
        logger.warning(
            "Auto-resolve: no variant has sufficient time frequency for sim_tim_res=%s. "
            "Falling back to all %d variants.",
            sim_tim_res,
            len(variants),
        )
        candidates = [(l, r, _tim_res_rank(r.tim_res)) for l, r in variants.items()]
        reasons.append(f"no variant >= {sim_tim_res}, fell back to all {len(variants)}")

    if not candidates:
        return None, "no candidates available"

    if len(candidates) < len(variants):
        dropped = len(variants) - len(candidates)
        reasons.append(f"filtered {dropped}/{len(variants)} variants (tim_res < {sim_tim_res})")

    variable = canonical_variable_name(var_name) if var_name is not None else None

    def _grid_res(ref):
        return reference_grid_res(ref, ref.variables.get(variable) if variable is not None else None)

    # Step 2: score by spatial closeness + time waste penalty
    def _score(item):
        _, ref, ref_rank = item
        grid_res = _grid_res(ref)
        if not sim_grid_res:
            spatial_diff = 0.0
        elif grid_res:
            spatial_diff = abs(grid_res - sim_grid_res)
        else:
            spatial_diff = 999.0

        time_excess = max(0, ref_rank - sim_rank) if sim_rank >= 0 else 0
        # CARE uses the same spacing for both grids. Keep its native grid on a tie.
        return (spatial_diff, time_excess, normalize_name(ref.name) != "care_midres")

    candidates.sort(key=_score)

    _best_label, best, _best_rank = candidates[0]
    reasons.append(f"best match: {best.name} (tim_res={best.tim_res}, grid_res={_grid_res(best)})")
    return best, "; ".join(reasons)


def _parse_fallbacks(raw_list: list | None) -> list[FallbackVar] | None:
    """Parse fallback variable definitions from YAML."""
    if not raw_list:
        return None
    return [
        FallbackVar(
            varname=fb["varname"],
            varunit=fb.get("varunit", ""),
            convert=fb.get("convert", ""),
        )
        for fb in raw_list
        if isinstance(fb, dict) and "varname" in fb
    ]


def _normalize_legacy_varname_list(var_data: dict) -> tuple[str, list[FallbackVar] | None]:
    """Normalize legacy list-valued varname entries into primary + fallbacks."""
    raw_varname = var_data.get("varname", "")
    parsed_fallbacks = _parse_fallbacks(var_data.get("fallbacks")) or []

    if not isinstance(raw_varname, list):
        return raw_varname, parsed_fallbacks or None

    if not raw_varname:
        return "", parsed_fallbacks or None

    primary = raw_varname[0]
    legacy_fallbacks = [FallbackVar(varname=name, varunit=var_data.get("varunit", "")) for name in raw_varname[1:]]
    # A list-form varname merged onto its own normalized form (whose fallbacks
    # already hold the list's tail) must not repeat those fallbacks.
    combined = []
    seen = set()
    for fallback in legacy_fallbacks + parsed_fallbacks:
        key = (str(fallback.varname).casefold(), fallback.varunit or "", fallback.convert or "")
        if key not in seen:
            seen.add(key)
            combined.append(fallback)
    return primary, combined or None


def _build_reference(data: dict, *, ref_root: str | None = None, expand_paths: bool = True) -> ReferenceDataset:
    """Build a ReferenceDataset from a raw dict."""
    name = data.get("name")
    if not name:
        raise ValueError("Reference dataset missing 'name' field")

    def path(value, field):
        if not expand_paths:
            return value
        return _expand_env_path(value, context=f"{name}.{field}", ref_root=ref_root)

    variables: dict[str, VariableMapping] = {}
    for var_name, var_data in (data.get("variables") or {}).items():
        years = var_data.get("years")
        if years and len(years) >= 2 and years[0] > years[1]:
            logger.warning(
                "Reference '%s' variable '%s' has start year > end year: %s", data.get("name"), var_name, years
            )
        primary_varname, fallbacks = _normalize_legacy_varname_list(var_data)
        _add_canonical_variable(
            variables,
            var_name,
            VariableMapping(
                varname=primary_varname,
                varunit=var_data.get("varunit", ""),
                prefix=var_data.get("prefix", data.get("prefix", "")),
                suffix=var_data.get("suffix", ""),
                sub_dir=var_data.get("sub_dir"),
                fulllist=path(var_data.get("fulllist"), f"{var_name}.fulllist"),
                max_uparea=var_data.get("max_uparea"),
                min_uparea=var_data.get("min_uparea"),
                fallbacks=fallbacks,
                compute=var_data.get("compute"),
                accumulated=var_data.get("accumulated"),
                time_position=var_data.get("time_position"),
                prefix_fallback=var_data.get("prefix_fallback"),
                vertical_datum=var_data.get("vertical_datum"),
                pressure_level=var_data.get("pressure_level"),
                filter_by_keys=var_data.get("filter_by_keys"),
                years=var_data.get("years"),
                grid_res=var_data.get("grid_res"),
            ),
        )

    data_type = data.get("data_type")
    if not data_type:
        raise ValueError(f"Reference '{name}' missing 'data_type' field")
    tim_res = data.get("tim_res")
    if not tim_res:
        raise ValueError(f"Reference '{name}' missing 'tim_res' field")

    grid_res = data.get("grid_res")
    if grid_res is not None:
        grid_res = float(grid_res)
        if grid_res <= 0:
            logger.warning("Reference '%s' has invalid grid_res=%s, ignoring", name, grid_res)
            grid_res = None

    years = data.get("years", [])
    if years and len(years) >= 2 and years[0] > years[1]:
        logger.warning("Reference '%s' has start year > end year: %s", name, years)

    sm_data = data.get("station_matching")
    station_matching = None
    if sm_data and isinstance(sm_data, dict):
        station_matching = _parse_station_matching(sm_data, name)

    return ReferenceDataset(
        name=name,
        description=data.get("description", ""),
        category=data.get("category", ""),
        data_type=data_type,
        tim_res=tim_res,
        data_groupby=data.get("data_groupby", "Year"),
        timezone=data.get("timezone", 0),
        time_position=data.get("time_position"),
        years=years,
        variables=variables,
        grid_res=grid_res,
        fulllist=path(data.get("fulllist"), "fulllist"),
        root_dir=path(data.get("root_dir"), "root_dir"),
        station_matching=station_matching,
        _provenance=data.get("_provenance"),
    )


def _build_model(data: dict) -> ModelProfile:
    """Build a ModelProfile from a raw dict."""
    variables: dict[str, VariableMapping] = {}
    for var_name, var_data in (data.get("variables") or {}).items():
        _add_canonical_variable(
            variables, var_name, _merge_variable_mapping(None, var_data, include_reference_fields=False)
        )

    return ModelProfile(
        name=data["name"],
        streams=data.get("streams") or {},
        description=data.get("description", ""),
        data_type=data.get("data_type", "grid"),
        grid_res=data.get("grid_res"),
        tim_res=data.get("tim_res", "Month"),
        variables=variables,
        time_offset=data.get("time_offset"),
        time_position=data.get("time_position"),
    )


def _migrate_legacy_variable_aliases(raw_variables: dict, *, context: str) -> dict:
    """Read old duplicate aliases without rewriting the user's source catalog.

    A canonical mapping wins as a whole: mixing fields from two populated
    mappings could pair one native variable with another variable's units.
    New registrations still use the strict canonicalization helpers below.
    """
    grouped: dict[str, list[tuple[str, Any]]] = {}
    for raw_name, value in raw_variables.items():
        grouped.setdefault(canonical_variable_name(raw_name), []).append((raw_name, value))
    migrated = {}
    for name, candidates in grouped.items():
        candidates.sort(key=lambda pair: (normalize_name(pair[0]) != normalize_name(name), pair[0] != name, pair[0]))
        selected_name, selected = candidates[0]
        # Empty placeholders do not override populated legacy definitions;
        # explicit null is a deletion and must not be treated as a placeholder.
        if isinstance(selected, dict) and _is_empty_value(selected):
            selected_name, selected = next(
                ((key, value) for key, value in candidates if not _is_empty_value(value)),
                (selected_name, selected),
            )
        if any(value != selected for _, value in candidates):
            logger.warning(
                "%s: migrated legacy variable aliases %s in memory; using %r as %r. "
                "Conflicting mappings are not combined; source catalog/data unchanged. "
                "Review the aliases before saving or rescanning.",
                context,
                [key for key, _ in candidates],
                selected_name,
                name,
            )
        migrated[name] = selected
    return migrated


def _migrate_legacy_entry_aliases(data: dict, *, context: str) -> dict:
    if not isinstance(data, dict) or not isinstance(data.get("variables"), dict):
        return data
    return {**data, "variables": _migrate_legacy_variable_aliases(data["variables"], context=context)}


def _canonical_variable_overlays(raw_variables: dict | None) -> dict[str, Any]:
    overlays: dict[str, Any] = {}
    for raw_name, var_data in (raw_variables or {}).items():
        name = canonical_variable_name(raw_name)
        if name in overlays and overlays[name] != var_data:
            # Older catalogs contain an empty canonical placeholder beside a
            # populated alias. Use the same rule as bundled descriptor loading.
            if isinstance(overlays[name], dict) and _is_empty_value(overlays[name]):
                overlays[name] = var_data
                continue
            if isinstance(var_data, dict) and _is_empty_value(var_data):
                continue
            raise ValueError(f"Conflicting variable alias definitions for '{name}'")
        overlays[name] = var_data
    return overlays


def _merge_variable_mapping(
    existing: VariableMapping | None, overlay: dict, *, include_reference_fields: bool
) -> VariableMapping:
    """Merge a partial YAML variable overlay into an existing mapping."""
    merged = existing.to_dict() if existing is not None else {}
    merged.update(overlay)

    primary_varname, fallbacks = _normalize_legacy_varname_list(merged)
    kwargs = {
        "varname": primary_varname,
        "varunit": merged.get("varunit", ""),
        "prefix": merged.get("prefix", ""),
        "suffix": merged.get("suffix", ""),
        "sub_dir": merged.get("sub_dir"),
        "fallbacks": fallbacks,
        "compute": merged.get("compute"),
        "accumulated": merged.get("accumulated"),
        "time_position": merged.get("time_position"),
        "prefix_fallback": merged.get("prefix_fallback"),
        "vertical_datum": merged.get("vertical_datum"),
        "pressure_level": merged.get("pressure_level"),
        "filter_by_keys": merged.get("filter_by_keys"),
    }
    if include_reference_fields:
        kwargs.update(
            {
                "fulllist": _expand_env_path(merged.get("fulllist"), context="variable.fulllist"),
                "max_uparea": merged.get("max_uparea"),
                "min_uparea": merged.get("min_uparea"),
                "years": merged.get("years"),
                "grid_res": merged.get("grid_res"),
            }
        )
    else:
        kwargs.update({key: merged.get(key) for key in ("stream", "tim_res", "data_groupby")})
    return VariableMapping(**kwargs)


def _deep_merge_model(existing: ModelProfile, overlay: dict) -> ModelProfile:
    """Deep-merge a user overlay dict into an existing ModelProfile.

    - Scalar fields (description, data_type, etc.): overlay wins if present
    - variables: per-variable merge — new vars added, existing vars overwritten
    - time_offset: deep-merge dict keys
    """
    # Start from existing values
    name = overlay.get("name", existing.name)
    description = overlay.get("description", existing.description)
    data_type = overlay.get("data_type", existing.data_type)
    grid_res = overlay.get("grid_res", existing.grid_res)
    tim_res = overlay.get("tim_res", existing.tim_res)

    # Deep-merge variables: keep all existing, overlay updates/adds.
    # ``_delete_variables`` is a user-overlay tombstone list used by the CLI to
    # remove variables from bundled profiles, where omission alone cannot mean
    # deletion because overlays are merged.
    variables = dict(existing.variables)
    for deleted in overlay.get("_delete_variables", []) or []:
        delete_key = get_mapping_key_case_insensitive(variables, canonical_variable_name(deleted))
        if delete_key is not None:
            variables.pop(delete_key, None)
    for var_name, var_data in _canonical_variable_overlays(overlay.get("variables")).items():
        variable_key = get_mapping_key_case_insensitive(variables, var_name) or var_name
        if var_data is None:
            variables.pop(variable_key, None)
            continue
        variables[variable_key] = _merge_variable_mapping(
            variables.get(variable_key),
            var_data,
            include_reference_fields=False,
        )

    # Deep-merge time_offset
    time_offset = dict(existing.time_offset) if existing.time_offset else {}
    if "time_offset" in overlay:
        user_to = overlay["time_offset"]
        if user_to is None:
            time_offset = {}
        elif isinstance(user_to, dict):
            for k, v in user_to.items():
                if v is None:
                    time_offset.pop(k, None)
                elif isinstance(v, dict) and isinstance(time_offset.get(k), dict):
                    merged = {**time_offset[k], **v}
                    time_offset[k] = {field: value for field, value in merged.items() if value is not None}
                else:
                    time_offset[k] = v

    streams = existing.streams
    if "streams" in overlay:
        from openbench.config.loader import _merge_variable_defaults

        if not isinstance(overlay["streams"], dict):
            raise ValueError(f"{name}.streams must be a mapping")
        keys = overlay["streams"]
        if len({normalize_name(key) for key in keys}) != len(keys):
            raise ValueError(f"{name}.streams contains duplicate stream names ignoring case")
        streams = _merge_variable_defaults(streams, keys)
        streams = {key: fields for key, fields in streams.items() if fields is not None}

    return ModelProfile(
        name=name,
        streams=streams,
        description=description,
        data_type=data_type,
        grid_res=grid_res,
        tim_res=tim_res,
        variables=variables,
        time_offset=time_offset or None,
        time_position=overlay.get("time_position", existing.time_position),
    )


# station_matching fields whose limits are now fixed in openbench.data.station_matcher.
_FIXED_STATION_MATCHING_FIELDS = {
    "min_uparea": "MIN_UPAREA_BY_RESOLUTION",
    "area_error_threshold": "MAX_CAMA_ALLOC_ERR",
}
_IGNORED_STATION_MATCHING_WARNED: set[tuple[str, str]] = set()


def _parse_station_matching(sm_data: dict, name: str) -> StationMatchingConfig:
    """Build a StationMatchingConfig from a catalog ``station_matching`` block."""
    for field, fixed_by in _FIXED_STATION_MATCHING_FIELDS.items():
        if field in sm_data and (name, field) not in _IGNORED_STATION_MATCHING_WARNED:
            _IGNORED_STATION_MATCHING_WARNED.add((name, field))
            logger.warning(
                "Reference '%s': station_matching.%s=%s is ignored. The limit is fixed "
                "(openbench.data.station_matcher.%s); remove the field from the catalog.",
                name,
                field,
                sm_data[field],
                fixed_by,
            )
    return StationMatchingConfig(
        method=sm_data.get("method", "cama_allocation"),
        dataset_file=sm_data.get("dataset_file", ""),
        station_id_var=sm_data.get("station_id_var", "station"),
        lon_var=sm_data.get("lon_var", "lon"),
        lat_var=sm_data.get("lat_var", "lat"),
        area_var=sm_data.get("area_var", "area"),
        discharge_var=sm_data.get("discharge_var", "discharge"),
        time_var=sm_data.get("time_var", "time"),
        max_uparea=float(sm_data.get("max_uparea", float("inf"))),
        time_format=sm_data.get("time_format"),
    )


def _deep_merge_reference(existing: ReferenceDataset, overlay: dict) -> ReferenceDataset:
    """Deep-merge a user overlay dict into an existing ReferenceDataset.

    - Scalar fields: overlay wins if present
    - variables: per-variable merge — new vars added, existing vars overwritten
    - _provenance / station_matching: rebuild from overlay if present, else
      keep the existing object so a second-pass dir-glob load doesn't strip
      these fields when re-merging the catalog file.
    """
    name = overlay.get("name", existing.name)
    description = overlay.get("description", existing.description)
    category = overlay.get("category", existing.category)
    data_type = overlay.get("data_type", existing.data_type)
    tim_res = overlay.get("tim_res", existing.tim_res)
    data_groupby = overlay.get("data_groupby", existing.data_groupby)
    timezone = overlay.get("timezone", existing.timezone)
    years = overlay.get("years", existing.years)
    grid_res = overlay.get("grid_res", existing.grid_res)
    fulllist = _expand_env_path(overlay.get("fulllist", existing.fulllist), context=f"{name}.fulllist")
    root_dir = _expand_env_path(overlay.get("root_dir", existing.root_dir), context=f"{name}.root_dir")
    provenance = overlay.get("_provenance", existing._provenance)

    # Rebuild station_matching only if overlay supplies one; otherwise keep
    # the already-parsed object on `existing` (overlay station_matching is a
    # raw dict at this point and would need re-parsing).
    sm_overlay = overlay.get("station_matching")
    if isinstance(sm_overlay, dict):
        station_matching = _parse_station_matching(sm_overlay, name)
    elif "station_matching" in overlay and sm_overlay is None:
        station_matching = None
    else:
        station_matching = existing.station_matching

    # Deep-merge variables
    variables = dict(existing.variables)
    for var_name, var_data in _canonical_variable_overlays(overlay.get("variables")).items():
        variable_key = get_mapping_key_case_insensitive(variables, var_name) or var_name
        if var_data is None:
            variables.pop(variable_key, None)
        else:
            variables[variable_key] = _merge_variable_mapping(
                variables.get(variable_key),
                var_data,
                include_reference_fields=True,
            )

    return ReferenceDataset(
        name=name,
        description=description,
        category=category,
        data_type=data_type,
        tim_res=tim_res,
        data_groupby=data_groupby,
        timezone=timezone,
        time_position=overlay.get("time_position", existing.time_position),
        years=years,
        variables=variables,
        grid_res=grid_res,
        fulllist=fulllist,
        root_dir=root_dir,
        station_matching=station_matching,
        _provenance=provenance,
    )
