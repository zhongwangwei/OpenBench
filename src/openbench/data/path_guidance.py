"""Offline, filename-only hints for choosing a reference data root and sources."""

from __future__ import annotations

import os
from pathlib import Path

from openbench.config.adapter import UNRESOLVED_ENV_RE
from openbench.config.reference_coverage import probe_years
from openbench.config.zenodo import missing_catalog_inputs, supports_catalog_download
from openbench.data.coordinates import NC_SUFFIXES
from openbench.data.file_lookup import prefix_candidates, single_file_paths, year_matches
from openbench.data.registry.schema import reference_grid_res, reference_years
from openbench.util.exceptions import DataProcessingError
from openbench.util.names import canonical_variable_name, get_mapping_value_case_insensitive

_SCOPES = ("Grid/LowRes", "Grid/MidRes", "Grid/HigRes", "Station")
_PREVIEW_LIMIT = 1024


def suggest_reference_root(path: Path) -> Path | None:
    """Suggest a conventional root without changing a custom path."""
    path = path.absolute()
    for candidate in (path, path / "Reference"):
        if any((candidate / kind).is_dir() for kind in ("Grid", "Station")):
            return None if candidate == path else candidate
    for parent in (path, *path.parents):
        if parent.name in ("Grid", "Station"):
            return parent.parent
    return None


def _folders(path: Path):
    try:
        with os.scandir(path) as entries:
            for entry in entries:
                if not entry.name.startswith(".") and entry.is_dir():
                    yield Path(entry.path)
    except OSError:
        return


def reference_overview(path: Path) -> dict[str, int]:
    """Count candidate folders at the standard depths, never entering datasets."""
    counts = dict.fromkeys(_SCOPES, 0)
    for scope in _SCOPES:
        for category in _folders(path / scope):
            if scope == "Station" and category.name in {"metadata", "station_lists"}:
                continue
            for item in _folders(category):
                # Stations and multi-variable products sit directly under the category.
                if scope == "Station" or category.name == "Composite":
                    counts[scope] += 1
                else:
                    counts[scope] += sum(1 for _ in _folders(item))
    return counts


def _preview_files(directory: str) -> list[str] | None:
    """None means the flat listing cannot establish coverage. Never recurse."""
    files = []
    try:
        with os.scandir(directory) as entries:
            for i, entry in enumerate(entries):
                if i >= _PREVIEW_LIMIT:
                    return None
                if entry.name.startswith("."):
                    continue
                if entry.is_dir():
                    return None
                if entry.name.endswith(NC_SUFFIXES) and entry.is_file():
                    files.append(entry.path)
    except FileNotFoundError:
        return []
    except OSError:
        return None
    return files


def reference_availability(ref_ds, var_map, years: tuple[int, int], options, cache: dict) -> str:
    """Estimate local coverage. Zenodo denotes catalog support, not a live lookup."""
    root = str(getattr(ref_ds, "root_dir", "") or "")
    if not root or var_map is None or UNRESOLVED_ENV_RE.search(root):
        return "Unknown"
    sub_dir = getattr(var_map, "sub_dir", None)
    directory = os.path.join(root, sub_dir) if sub_dir else root
    if UNRESOLVED_ENV_RE.search(directory):
        return "Unknown"
    supported = supports_catalog_download(ref_ds, var_map, options)
    requested = probe_years(list(years), None if supported else reference_years(ref_ds, var_map))
    if not requested:
        return "Unavailable"
    if getattr(ref_ds, "data_type", None) == "stn":
        dataset_file = getattr(getattr(ref_ds, "station_matching", None), "dataset_file", None)
        if dataset_file:
            from openbench.data.station_matcher import resolve_station_dataset

            return "Local" if resolve_station_dataset(root, dataset_file) else "Unavailable"
        return "Unknown" if Path(directory).is_dir() else "Unavailable"
    if getattr(var_map, "compute", None):
        return "Unknown" if Path(directory).is_dir() else "Unavailable"
    grouping = str(getattr(ref_ds, "data_groupby", "")).lower()
    if grouping == "single":
        for prefix in prefix_candidates(var_map.prefix or "", var_map.prefix_fallback):
            if any(Path(p).is_file() for p in single_file_paths(directory, prefix, var_map.suffix or "")):
                return "Local"
    if directory not in cache:
        cache[directory] = _preview_files(directory)
    inventory = cache[directory]
    if inventory is None:
        return "Unknown"
    if supported:
        try:
            gaps = missing_catalog_inputs(ref_ds, var_map, root, directory, options, requested, inventory=inventory)
        except DataProcessingError:
            return "Unknown"
        if grouping == "single":
            return "Zenodo" if gaps else "Unknown"
        if not gaps and not inventory:
            return "Unknown"
        missing = len(gaps)
    elif grouping == "single" or not inventory:
        return "Unavailable"
    else:
        matches = year_matches(
            directory, var_map.prefix, var_map.suffix, requested, var_map.prefix_fallback, inventory=inventory
        )
        missing = sum(not files for files in matches.values())
    if not missing:
        return "Local"
    if missing == len(requested):
        return "Zenodo" if supported else "Unavailable"
    return "Partial + Zenodo" if supported else "Partial"


def reference_binding(ref, variable, catalog):
    """Look up the same logical variable in the registry and the download catalog."""
    logical = canonical_variable_name(variable)
    mappings = getattr(ref, "variables", None) or {}
    mapping = get_mapping_value_case_insensitive(mappings, logical)
    if mapping is None and logical != variable:
        mapping = get_mapping_value_case_insensitive(mappings, variable)
    entry = catalog.get(ref.name) if catalog else None
    options = get_mapping_value_case_insensitive(entry.variables, logical) if entry else None
    return mapping, options


def reference_statuses(registry, variables, years, *, data_root="", overrides=None) -> dict[str, dict[str, str]]:
    """Preview only the requested bindings, sharing one listing per directory."""
    from openbench.config.adapter import _apply_reference_override
    from openbench.config.loader import load_zenodo_catalog

    catalog = load_zenodo_catalog()
    cache: dict[str, list[str] | None] = {}
    result = {}
    for variable in variables:
        statuses = {}
        logical = canonical_variable_name(variable)
        for ref in registry.references_for_variable(logical):
            mapping, options = reference_binding(ref, variable, catalog)
            override = get_mapping_value_case_insensitive(overrides or {}, ref.name) or {}
            # As in reference_data_dir, a source-specific root takes priority.
            # A shared grid root must not displace a station dataset's own root.
            if data_root and not override.get("root_dir"):
                if override.get("data_type", ref.data_type) != "stn" or not ref.root_dir:
                    override = {**override, "root_dir": data_root}
            # As in _needs_catalog_download, an explicit dataset grid takes
            # precedence over the registry's variable-specific spacing.
            if options and "grid_res" in override:
                if override["grid_res"] != options.get("grid_res", reference_grid_res(ref, mapping)):
                    options = None
            source, mapping = _apply_reference_override(ref, mapping, logical, override)
            statuses[ref.name] = reference_availability(source, mapping, years, options, cache)
        result[variable] = statuses
    return result
