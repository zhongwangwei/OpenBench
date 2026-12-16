"""Offline, filename-only hints for choosing a reference data root and sources."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from openbench.config.adapter import UNRESOLVED_ENV_RE
from openbench.config.reference_coverage import probe_years
from openbench.config.schema import ZenodoFile
from openbench.config.zenodo import _catalog_grid_matches, missing_catalog_inputs, supports_catalog_download
from openbench.data.coordinates import NC_SUFFIXES
from openbench.data.file_lookup import prefix_candidates, single_file_paths, year_file_paths, year_matches
from openbench.data.registry.schema import reference_years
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


def _station_candidates(path: Path) -> int:
    """A station variable can contain datasets or be a direct collection of NC files."""
    count = 0
    try:
        with os.scandir(path) as entries:
            for entry in entries:
                if entry.name.startswith("."):
                    continue
                if entry.name.endswith(NC_SUFFIXES) and entry.is_file():
                    return 1
                if entry.is_dir():
                    count += 1
    except OSError:
        return 0
    return count


def reference_overview(path: Path) -> dict[str, int]:
    """Estimate dataset counts without opening files or walking station collections."""
    counts = dict.fromkeys(_SCOPES, 0)
    for scope in _SCOPES:
        for category in _folders(path / scope):
            if scope == "Station" and category.name in {"metadata", "station_lists"}:
                continue
            for item in _folders(category):
                if scope == "Station":
                    counts[scope] += _station_candidates(item)
                elif category.name == "Composite":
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


def reference_availability(ref_ds, var_map, years: tuple[int, int], options, cache: dict, *, pinned=None) -> str:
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
        prefixes = prefix_candidates(var_map.prefix or "", var_map.prefix_fallback)
        suffix = var_map.suffix or ""
        for prefix in prefixes:
            if any(Path(p).is_file() for p in single_file_paths(directory, prefix, suffix)):
                return "Local"
        if isinstance(pinned, ZenodoFile) and ref_ds.data_type == "grid":
            supported = any(pinned.filename == f"{prefix}{suffix}{ext}" for prefix in prefixes for ext in NC_SUFFIXES)
    if directory not in cache:
        cache[directory] = _preview_files(directory)
    inventory = cache[directory]
    if inventory is None:
        return "Unknown"
    annual = isinstance(pinned, dict) and grouping == "year" and ref_ds.data_type == "grid"
    if supported or annual:
        try:
            gaps = missing_catalog_inputs(
                ref_ds, var_map, root, directory, options or {}, requested, inventory=inventory
            )
        except DataProcessingError:
            return "Unknown"
        if grouping == "single":
            return "Zenodo" if gaps else "Unknown"
        if not gaps and not inventory:
            return "Unknown"
        if annual:
            prefixes = prefix_candidates(var_map.prefix or "", var_map.prefix_fallback)
            supported = all(
                year is not None
                and year in pinned
                and any(
                    year_file_paths(
                        directory,
                        prefix,
                        year,
                        var_map.suffix or "",
                        inventory=[os.path.join(directory, pinned[year].filename)],
                    )
                    for prefix in prefixes
                )
                for year in gaps
            )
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
    options = get_mapping_value_case_insensitive(getattr(entry, "variables", {}), logical)
    return mapping, options


def reference_statuses(
    registry, variables, years, *, data_root="", overrides=None, zenodo=None
) -> dict[str, dict[str, str]]:
    """Preview only the requested bindings, sharing one listing per directory."""
    from openbench.config.adapter import _apply_reference_override
    from openbench.config.loader import _validate_zenodo_files, load_zenodo_catalog

    custom = isinstance(zenodo, dict)
    catalog = _validate_zenodo_files(zenodo, {}) if custom else load_zenodo_catalog()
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
            # Resolve the variable grid before overrides, just like resolve_reference.
            if options and not custom and getattr(mapping, "grid_res", None) is not None:
                ref = replace(ref, grid_res=mapping.grid_res)
            source, mapping = _apply_reference_override(ref, mapping, logical, override)
            if options and not custom and not _catalog_grid_matches(ref, source, mapping, options):
                options = None
            pinned = catalog.get(ref.name) if custom else None
            statuses[ref.name] = reference_availability(source, mapping, years, options, cache, pinned=pinned)
        result[variable] = statuses
    return result
