"""Offline hints for choosing a reference data root and sources."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from openbench.config.adapter import UNRESOLVED_ENV_RE, _resolve_root_relative_path
from openbench.config.reference_coverage import probe_years
from openbench.config.schema import ZenodoFile
from openbench.config.zenodo import _catalog_grid_matches, missing_catalog_inputs, supports_catalog_download
from openbench.data.coordinates import NC_SUFFIXES, is_metadata_name
from openbench.data.file_lookup import prefix_candidates, single_file_paths, year_file_paths, year_matches
from openbench.data.registry.schema import reference_years
from openbench.data.registry.station_names import (
    STATION_FIRST_VALID_YEAR,
    group_products,
    is_station_product,
    station_distribution_filename,
    station_download_names,
    station_product_path,
)
from openbench.util.exceptions import DataProcessingError
from openbench.util.names import canonical_variable_name, get_mapping_value_case_insensitive

_SCOPES = ("Grid/LowRes", "Grid/MidRes", "Grid/HigRes", "Station")
_PREVIEW_LIMIT = 1024

_STATION_REPLACEMENTS = {
    "LAI_Yuan2011_8Day": group_products("Yuan2011_8day"),
    "LAI_Yuan2011_Monthly": group_products("Yuan2011_monthly"),
    "ReaLSAT_LakeArea": group_products("ReaLSAT_monthly"),
    "G_REALM_LakeLevel": group_products("G_REALM_daily"),
    "Transpiration_SAPFLUXNET_Daily": group_products("SAPFLUXNET_daily"),
    "OpenBench_FLUX_30min": group_products("FLUX_30min"),
    "OpenBench_FLUX_Hourly": group_products("FLUX_hourly"),
}


def preferred_station_sources(refs, is_local):
    """Prefer installed products for one variable in new configurations only."""
    by_name = {ref.name: ref for ref in refs}
    for old, products in _STATION_REPLACEMENTS.items():
        if old not in by_name:
            continue
        matches = [name for name in products if name in by_name]
        if matches and all(is_local(by_name[name]) for name in matches):
            # Preserve the old slot and show each installed file only once.
            refs = [ref for ref in refs if ref.name not in matches]
            index = refs.index(by_name[old])
            refs[index : index + 1] = [by_name[name] for name in matches]
    return refs


def station_product_notice(ref, mapping):
    if (
        getattr(ref, "name", None) == "Transpiration_GLEAM_hybird"
        and getattr(mapping, "prefix", None) == "gleam_history_T_daily"
        and mapping.varname == "et"
    ):
        return (
            "Transpiration_GLEAM_hybird uses SAPFLUXNET observations normalized by projected crown area. "
            "Check area compatibility with the model. Units (assumed mm day-1) and day boundary are unverified."
        )
    return None


def station_product_files(ref, mapping, root, directory):
    """Return the merged observation file plus an optional user-supplied selection."""
    if getattr(ref, "station_matching", None):
        from openbench.data.station_matcher import resolve_station_dataset

        if filename := station_distribution_filename(ref, mapping):
            return (resolve_station_dataset(root, filename) or Path(root) / filename,)
        return ()
    if (
        not mapping
        or not getattr(mapping, "prefix", "")
        or not is_station_product(getattr(ref, "name", ""), mapping.prefix)
    ):
        return ()
    nc = station_product_path(directory, mapping.prefix, mapping.suffix)
    fulllist = getattr(mapping, "fulllist", None) or getattr(ref, "fulllist", None)
    return (Path(_resolve_root_relative_path(fulllist, root)), nc) if fulllist else (nc,)


def station_product_status(path, ref, mapping, years, *, deep=False):
    """Preview a merged file using its field names and outer time intervals only."""
    from openbench.config.resolver import resolve_time_position
    from openbench.data.file_lookup import file_candidate_names
    from openbench.data.station_header_cache import station_header
    from openbench.data.time_position import position_labels, variable_position

    try:
        header = station_header(path, deep=deep)
    except (OSError, ValueError, RuntimeError):
        return "Invalid file"
    if getattr(mapping, "compute", None):
        return "Unknown"
    names = file_candidate_names(mapping.varname, getattr(mapping, "fallbacks", None))
    field = next((name.lower() for name in names if name.lower() in header.fields), None)
    if not field:
        return "Missing variable"
    if field not in header.timed:
        return "Invalid file"
    if station_distribution_filename(ref, mapping):
        match = getattr(ref, "station_matching", None)
        required = (match.station_id_var, match.lon_var, match.lat_var) if match else ("station_id", "lon", "lat")
        if any(name.lower() not in header.fields for name in required):
            return "Invalid file"
    if not years or not header.years:
        return "Unknown"
    position = variable_position(
        resolve_time_position({}, None, mapping, ref), cell_methods=header.cell_methods.get(field)
    )
    if position == "auto" and header.bounds:
        dates = [start for start, _ in header.bounds]
    else:
        try:
            dates = position_labels(
                header.endpoints, getattr(ref, "tim_res", None), position=position, source_files=[path], years=years
            )
        except (ValueError, OverflowError):
            return "Unknown"
    first, last = sorted(date.year for date in dates)
    first = max(first, STATION_FIRST_VALID_YEAR.get(Path(path).name, first))
    if span := reference_years(ref, mapping):
        first, last = max(first, span[0]), min(last, span[-1])
    if max(first, years[0]) > min(last, years[1]):
        return "No overlapping years"
    if first > years[0] or last < years[1]:
        return "Partial"
    return "Local"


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
                if not entry.name.startswith(".") and not is_metadata_name(entry.name) and entry.is_dir():
                    yield Path(entry.path)
    except OSError:
        return


def _station_candidates(path: Path) -> int:
    """A station variable can contain datasets or be a direct collection of NC files."""
    count = 0
    try:
        with os.scandir(path) as entries:
            for entry in entries:
                if entry.name.startswith(".") or is_metadata_name(entry.name):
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
                if entry.name.startswith(".") or is_metadata_name(entry.name):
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
        return "No overlapping years" if getattr(ref_ds, "data_type", None) == "stn" else "Unavailable"
    if getattr(ref_ds, "data_type", None) == "stn":
        dataset_file = getattr(getattr(ref_ds, "station_matching", None), "dataset_file", None)
        distribution = station_distribution_filename(ref_ds, var_map)
        if dataset_file:
            from openbench.data.station_matcher import resolve_station_dataset

            if path := resolve_station_dataset(root, dataset_file):
                return station_product_status(path, ref_ds, var_map, years) if distribution else "Local"
        else:
            files = station_product_files(ref_ds, var_map, root, directory)
            if not files:
                return "Unknown" if Path(directory).is_dir() else "Unavailable"
            if UNRESOLVED_ENV_RE.search(str(files[0])):
                return "Unknown"
            if all(p.is_file() for p in files):
                return station_product_status(files[-1], ref_ds, var_map, years)
        if isinstance(pinned, ZenodoFile):
            supported = (
                pinned.filename in station_download_names(distribution) and str(ref_ds.data_groupby).lower() == "single"
            )
        if supported and missing_catalog_inputs(ref_ds, var_map, root, directory, options or {}, requested):
            if distribution in STATION_FIRST_VALID_YEAR and years[1] < STATION_FIRST_VALID_YEAR[distribution]:
                return "No overlapping years"
            return "Zenodo"
        return "Unavailable"
    if getattr(var_map, "compute", None):
        from openbench.data.compute import compute_dependency_names, compute_inputs_known

        # A composite may also contain layers used only by a registered formula.
        # Preview filenames only. The field check belongs to openbench check.
        inputs = compute_dependency_names(var_map.compute)
        fields = (getattr(ref_ds, "variables", None) or {}).values()
        layout = (var_map.sub_dir, var_map.prefix, var_map.suffix)
        same_file = [f for f in fields if (f.sub_dir, f.prefix, f.suffix) == layout]
        native = {f.varname for f in same_file if not f.compute and isinstance(f.varname, str)}
        composite = var_map.prefix and len(same_file) == len(fields) and var_map in same_file
        if not (
            inputs
            and compute_inputs_known(var_map.compute)
            and (native.issuperset(inputs) or (composite and not native.isdisjoint(inputs)))
        ):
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
