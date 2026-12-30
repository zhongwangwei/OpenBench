"""Resolve Zenodo files to OpenBench reference paths."""

from __future__ import annotations

import errno
import logging
import os
import socket
from dataclasses import dataclass, replace
from functools import partial
from http.client import HTTPException, IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError

from openbench.config._zenodo_provenance import read_receipt, record_install, save_pending, saved_references
from openbench.config.adapter import (
    UNRESOLVED_ENV_RE,
    _source_override,
    effective_reference_layout,
    has_reference_year_override,
)
from openbench.config.reference_coverage import required_reference_years
from openbench.config.schema import (
    OpenBenchConfig,
    ZenodoAnnualSeries,
    ZenodoConceptOptions,
    ZenodoConcepts,
    ZenodoFile,
    ZenodoVersion,
    evaluation_years,
)
from openbench.data.coordinates import NC_SUFFIXES
from openbench.data.file_lookup import (
    annual_cache_prefix,
    complete_native_year,
    netcdf_inventory,
    prefix_candidates,
    single_file_paths,
    year_file_paths,
    year_matches,
)
from openbench.data.registry.schema import reference_grid_res, reference_years
from openbench.data.registry.station_names import (
    station_distribution_filename,
    station_download_names,
    station_product_path,
)
from openbench.util._nc_paths import open_nc_header
from openbench.util.exceptions import DataProcessingError
from openbench.util.names import get_mapping_value_case_insensitive

logger = logging.getLogger(__name__)


def zenodo_version(cfg: OpenBenchConfig, dataset: str, variable: str) -> ZenodoVersion | ZenodoAnnualSeries | None:
    versions = getattr(cfg.reference, "_zenodo_versions", None) or {}
    return versions.get(dataset, {}).get(variable)


def _grid_binding_key(entries, ref):
    """Honor explicit pins and pre-rename run manifests for the selected grid only."""
    from openbench.data.registry.manager import GRID_REFERENCE_ALIASES

    key = ref.resolved_name
    if key not in entries:
        source = getattr(ref, "source_name", "")
        if source in entries and GRID_REFERENCE_ALIASES.get(source) == key:
            return source
    return key


def configured_zenodo_files(cfg: OpenBenchConfig, resolved_ref) -> ZenodoFile | dict[int, ZenodoFile] | None:
    version = zenodo_version(cfg, resolved_ref.resolved_name, resolved_ref.var_name)
    if version is not None:
        return version.file if version.file is not None else version.years
    entries = getattr(cfg.reference, "zenodo", None) or {}
    configured = entries.get(_grid_binding_key(entries, resolved_ref))
    return None if isinstance(configured, ZenodoConcepts) else configured


def _annual_cache_prefix(var_map, options) -> str | None:
    if not options.get("annual_cache"):
        return None
    return annual_cache_prefix(prefix_candidates(var_map.prefix or "", var_map.prefix_fallback))


def _local_annual_inputs(directory, var_map, years, cache_prefix, grouping, inventory=None, *, last_month=None):
    prefix, suffix = var_map.prefix or "", var_map.suffix or ""
    variants = prefix_candidates(prefix, var_map.prefix_fallback)
    archive = cache_prefix or annual_cache_prefix(variants)
    if inventory is None:
        inventory = netcdf_inventory(directory)
    native = year_matches(directory, prefix, suffix, years, inventory=inventory)
    if archive is None:
        # Ordinary model fallbacks are header-dependent. Require a unique input
        # when verifying a pinned file, instead of validating a different prefix.
        for alternate in dict.fromkeys(variants[1:]):
            alternatives = year_matches(directory, alternate, suffix, native, inventory=inventory)
            for year, paths in alternatives.items():
                native[year].extend(path for path in paths if path not in native[year])
        return native
    cached = year_matches(directory, archive, suffix, native, inventory=inventory)
    for year, paths in native.items():
        if complete_native_year(paths, prefix, suffix, year, grouping):
            continue
        if cache_files := cached[year]:
            archive_names = {f"{archive}{year}{suffix}{ext}" for ext in NC_SUFFIXES}
            if len(cache_files) != 1 or Path(cache_files[0]).name not in archive_names:
                raise DataProcessingError(f"Expected one annual Zenodo cache file for {year} in {directory}")
            native[year] = cache_files
        elif cache_prefix is not None:
            # A published final month can end a series before December. An
            # installed annual archive may already extend beyond that boundary.
            if last_month and last_month.startswith(f"{year}-") and grouping.lower() == "month":
                if complete_native_year(paths, prefix, suffix, year, grouping, last_month=int(last_month[-2:])):
                    continue
            native[year] = []
    return native


def _whole_files(ref_ds, mapping, directory):
    if ref_ds.data_type == "stn":
        filename = station_distribution_filename(ref_ds, mapping)
        if not filename:
            return
        if getattr(ref_ds, "station_matching", None):
            from openbench.data.station_matcher import resolve_station_dataset

            if path := resolve_station_dataset(directory, filename):
                yield path
        elif (path := station_product_path(directory, mapping.prefix, mapping.suffix)).is_file():
            yield path
        return
    for prefix in prefix_candidates(mapping.prefix or "", mapping.prefix_fallback):
        for path in single_file_paths(directory, prefix, mapping.suffix or ""):
            if Path(path).is_file():
                yield Path(path)


def supports_catalog_download(ref_ds, var_map, options: ZenodoConceptOptions | None) -> bool:
    """Whether this reference layout can use a bundled Zenodo entry, independent of local files."""
    if (
        not options
        or var_map is None
        or ("grid_res" in options and reference_grid_res(ref_ds, var_map) != options["grid_res"])
        or getattr(var_map, "compute", None)
    ):
        return False
    grouping = str(getattr(ref_ds, "data_groupby", "")).strip().lower()
    if ref_ds.data_type != "grid":
        return (
            grouping == "single"
            and not options.get("annual_cache")
            and bool(station_distribution_filename(ref_ds, var_map))
        )
    if options.get("annual_cache"):
        return grouping in {"year", "month", "day"} and _annual_cache_prefix(var_map, options) is not None
    return grouping in {"single", "year"}


def missing_catalog_inputs(ref_ds, var_map, root, directory, options, years, *, inventory=None) -> list[int | None]:
    """Find gaps in a supported layout without network I/O. None denotes a whole-period file."""
    if not root or not directory or UNRESOLVED_ENV_RE.search(root) or UNRESOLVED_ENV_RE.search(directory):
        return []
    parent = Path(directory)
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    if not parent.is_dir():
        return []
    grouping = str(ref_ds.data_groupby).strip().lower()
    if grouping == "single":
        return [] if any(_whole_files(ref_ds, var_map, directory)) else [None]
    cache_prefix = _annual_cache_prefix(var_map, options)
    matches = _local_annual_inputs(
        directory, var_map, years, cache_prefix, grouping, inventory, last_month=options.get("last_month")
    )
    return [year for year, paths in matches.items() if not paths]


def _catalog_probe_years(cfg, ref, registry, ref_ds, var_map) -> list[int]:
    if str(ref_ds.data_groupby).strip().lower() == "single":
        return []
    override = _source_override(cfg, ref.source_name) or _source_override(cfg, ref.resolved_name)
    if not has_reference_year_override(override, ref.var_name):
        # A publication can extend catalog defaults, but never explicit project limits.
        start, end = evaluation_years(cfg.project)
        known = reference_years(ref_ds, var_map)
        if known and len(known) >= 2:
            if end >= known[0]:
                # Keep valid timezone neighbours and ignore earlier spin-up years.
                start, end = known[0], max(end, known[1])
            var_map = replace(var_map, years=[start, end])
    return required_reference_years(cfg, registry, ref.var_name, ref_ds, var_map)


def _catalog_grid_matches(original, ref_ds, var_map, options) -> bool:
    expected = options.get("grid_res", original.grid_res)
    return ref_ds.grid_res == expected and reference_grid_res(ref_ds, var_map) == expected


def _needs_catalog_download(cfg, ref, registry, options) -> bool:
    ref_ds, var_map, root, directory = effective_reference_layout(cfg, ref)
    # A project override takes precedence over the registry's per-variable spacing.
    if not _catalog_grid_matches(ref.ref_ds, ref_ds, var_map, options):
        return False
    if not supports_catalog_download(ref_ds, var_map, options):
        return False
    years = _catalog_probe_years(cfg, ref, registry, ref_ds, var_map)
    return bool(missing_catalog_inputs(ref_ds, var_map, root, directory, options, years))


def _local_catalog_version(cfg, ref, registry, options, *, installed_years=None) -> dict | None:
    """Use a receipt only when its installed file is part of this evaluation."""
    ref_ds, mapping, root, directory = effective_reference_layout(cfg, ref)
    if (
        not root
        or not directory
        or UNRESOLVED_ENV_RE.search(directory)
        or not _catalog_grid_matches(ref.ref_ds, ref_ds, mapping, options)
        or not supports_catalog_download(ref_ds, mapping, options)
    ):
        return None
    receipts = read_receipt(Path(directory), options.get("manifest_dataset", ref.resolved_name), ref.var_name)
    if not receipts:
        return None
    grouping = str(ref_ds.data_groupby).strip().lower()
    if grouping == "single":
        for path in _whole_files(ref_ds, mapping, directory):
            if path.name in receipts:
                entry = receipts[path.name]
                if not entry:
                    raise DataProcessingError(f"Managed file {path} has no binding for {ref.var_name}")
                if entry.get("_legacy_file"):
                    # Old receipts only remember the last binding. Restore its
                    # sibling from a completed run only for the exact same object.
                    prior = saved_references(cfg, resume=False).get(ref.resolved_name, {})
                    candidate = get_mapping_value_case_insensitive(prior, ref.var_name)
                    if isinstance(candidate, dict) and _same_whole_file(candidate, entry):
                        return candidate
                    logger.warning("Legacy Zenodo receipt for %s has no per-variable coverage.", path)
                return entry
        return None

    years = _catalog_probe_years(cfg, ref, registry, ref_ds, mapping)
    local = _local_annual_inputs(
        directory,
        mapping,
        years,
        _annual_cache_prefix(mapping, options),
        grouping,
        last_month=options.get("last_month"),
    )
    selected = {
        year: receipts[file.name]
        for year, paths in local.items()
        for path in paths
        if (file := Path(path)).parent == Path(directory) and file.name in receipts
    }
    if not selected:
        return None
    if installed_years is not None:
        installed_years.update(selected)
    return _covering_annual_version(selected, f"{ref.resolved_name}/{ref.var_name}")


def _same_whole_file(candidate: dict, installed: dict) -> bool:
    if not all(candidate.get(k) == installed.get(k) for k in ("concept_doi", "record_id")):
        return False
    source = candidate.get("file")
    local = installed["file"]
    return (
        isinstance(source, dict)
        and isinstance(local, dict)
        and all(source.get(k) == local.get(k) for k in ("filename", "size", "sha256", "parts", "archive"))
    )


def _covering_annual_version(selected: dict[int, dict], label: str) -> dict:
    """A larger release can cover earlier files only if their exact fingerprints agree."""
    # read_receipt shares the same manifest object for all files from one release.
    versions = {id(version): version for version in selected.values()}
    if len(versions) == 1:
        return next(iter(versions.values()))

    def fingerprint(version, year):
        parts = version.get("parts", [version])
        if isinstance(parts, list):
            for part in parts:
                years = part.get("years") if isinstance(part, dict) else None
                if isinstance(years, dict) and str(year) in years:
                    entry = years[str(year)]
                    if isinstance(entry, dict) and {"filename", "size", "sha256"} <= entry.keys():
                        return entry["filename"], entry["size"], entry["sha256"]
        return None

    required = {year: fingerprint(version, year) for year, version in selected.items()}
    for version in versions.values():
        if all(value is not None and fingerprint(version, year) == value for year, value in required.items()):
            return version
    raise DataProcessingError(
        f"Selected files for {label} come from different Zenodo versions. "
        "Use separate reference directories or select one version."
    )


def prepare_zenodo(
    cfg: OpenBenchConfig, *, resolved=None, resume=False, output_only=False, update_checks=None
) -> OpenBenchConfig:
    """Resolve Concept DOIs once. Optional update checks never change the selected versions."""
    reference = getattr(cfg, "reference", None)
    entries = getattr(reference, "zenodo", None) or {}
    if (
        reference is None
        or getattr(reference, "_zenodo_versions", None) is not None
        or not any(isinstance(entry, ZenodoConcepts) for entry in entries.values())
    ):
        return cfg

    from openbench.config.resolver import resolve_all_references
    from openbench.data.registry.manager import get_registry

    saved = saved_references(cfg, resume=resume and not output_only) if resume or output_only else {}
    registry = None
    if resolved is None:
        registry = get_registry()
        resolved = resolve_all_references(cfg, registry, strict=cfg.project.strict_reference)
    versions: dict[str, dict[str, ZenodoVersion | ZenodoAnnualSeries]] = {}
    fetched: dict[str, tuple[int, dict]] = {}
    bindings = {(ref.resolved_name, ref.var_name): ref for ref in resolved if ref.status == "ok"}
    if resume:
        # A filtered resume still replaces the project manifest. Validate and retain
        # the other configured pins without resolving or downloading those inputs.
        excluded = {v.casefold() for v in reference.sources} - {v.casefold() for v in cfg.evaluation.variables}
        for dataset, group in saved.items():
            for variable in group:
                if variable.casefold() in excluded:
                    bindings.setdefault((dataset, variable), None)
    for (dataset, variable), ref in bindings.items():
        key = _grid_binding_key(entries, ref) if ref is not None else dataset
        entry = entries.get(key)
        if not isinstance(entry, ZenodoConcepts):
            continue
        options = get_mapping_value_case_insensitive(entry.variables, variable)
        if options is None:
            continue
        manifest_dataset = options.get("manifest_dataset", key)
        saved_key = _grid_binding_key(saved, ref) if ref is not None else dataset
        previous = get_mapping_value_case_insensitive(saved.get(saved_key, {}), variable)
        if previous is None and (output_only or ref is None):
            continue
        installed_years: set[int] | None = (
            set() if update_checks is not None and entry.fallback and not resume and not output_only else None
        )
        if previous is None and entry.fallback:
            registry = registry or get_registry()
            if not _needs_catalog_download(cfg, ref, registry, options):
                previous = _local_catalog_version(cfg, ref, registry, options, installed_years=installed_years)
                if previous is None:
                    if not resume and "concept_doi" in options:
                        _check_native_extension(cfg, ref, options, manifest_dataset, fetched)
                    continue
        if previous is not None and (
            not isinstance(previous, dict) or previous.get("manifest_dataset", saved_key) != manifest_dataset
        ):
            raise DataProcessingError(f"Saved Zenodo manifest dataset differs for {dataset}/{variable}")

        if previous is not None and entry.fallback and ref is not None and not output_only:
            layout, mapping, _, _ = effective_reference_layout(cfg, ref)
            if not _catalog_grid_matches(ref.ref_ds, layout, mapping, options):
                raise DataProcessingError(
                    f"Saved Zenodo grid resolution differs from the active layout for {dataset}/{variable}"
                )

        try:
            version = _binding_version(dataset, variable, manifest_dataset, options, previous, fetched, entry.fallback)
        except (DataProcessingError, OSError, HTTPException) as exc:
            # A transport outage is tolerable only for an optional annual extension.
            if not (
                entry.fallback
                and ref is not None
                and previous is None
                and not resume
                and _offline(exc)
                and _complete_local_intersection(cfg, ref, registry, options)
            ):
                raise
            logger.warning("Zenodo is offline. Using local coverage for %s/%s.", dataset, variable)
            local = _local_catalog_version(cfg, ref, registry, options)
            if local is None:
                continue
            if installed_years is not None:
                update_checks[dataset, variable] = "Zenodo update check unavailable while offline."
                installed_years = None
            version = _binding_version(dataset, variable, manifest_dataset, options, local, fetched, True)
        if previous and entry.fallback and not resume and not output_only and version.file is not None:
            if version.coverage:
                # A sibling with a later end can explain a shorter variable span.
                published_end = max([version.coverage[1], *(span[1] for span in version.shared_coverage.values())])
                if not version.coverage[0] <= evaluation_years(cfg.project)[1] <= published_end:
                    _check_whole_extension(cfg, ref, version.coverage, version.concept_doi, manifest_dataset, fetched)
        versions.setdefault(dataset, {})[variable] = version
        if installed_years is not None:
            # Missing files select the latest publication for planning. Existing
            # files can still have receipts from an older one.
            try:
                if previous is None:
                    local = _local_catalog_version(cfg, ref, registry, options, installed_years=installed_years)
                    if local is None:
                        continue
                    installed = _binding_version(dataset, variable, manifest_dataset, options, local, fetched, True)
                    latest = version
                else:
                    installed = version
                    latest = _binding_version(dataset, variable, manifest_dataset, options, None, fetched, True)
                update_checks[dataset, variable] = (installed, latest, installed_years)
            except (DataProcessingError, OSError, HTTPException) as exc:
                update_checks[dataset, variable] = f"Zenodo update check unavailable: {exc}"
    return replace(cfg, reference=replace(cfg.reference, _zenodo_versions=versions))


def _offline(error: Exception) -> bool:
    cause: object = error.original_error if isinstance(error, DataProcessingError) else error
    if isinstance(cause, HTTPError):
        return cause.code in (408, 500, 502, 503, 504)
    if isinstance(cause, URLError):
        cause = cause.reason
    return isinstance(cause, (TimeoutError, ConnectionError, socket.gaierror, IncompleteRead)) or (
        isinstance(cause, OSError) and cause.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN)
    )


def _complete_local_intersection(cfg, ref, registry, options) -> bool:
    """A failed expansion must never hide a hole in the local evaluation period."""
    if cfg.project.time_alignment == "strict":
        return False
    ref_ds, mapping, root, directory = effective_reference_layout(cfg, ref)
    if str(ref_ds.data_groupby).lower() == "single":
        return False
    years = required_reference_years(cfg, registry, ref.var_name, ref_ds, mapping)
    return bool(years) and not missing_catalog_inputs(ref_ds, mapping, root, directory, options, years)


def _check_native_extension(cfg, ref, options, publication, fetched) -> None:
    """Check only a whole file whose requested window exceeds the known catalog range."""
    ref_ds, mapping, root, directory = effective_reference_layout(cfg, ref)
    known = reference_years(ref_ds, mapping)
    end = evaluation_years(cfg.project)[1]
    if (
        str(ref_ds.data_groupby).lower() != "single"
        or not root
        or not directory
        or not known
        or known[0] <= end <= known[-1]
        or not _catalog_grid_matches(ref.ref_ds, ref_ds, mapping, options)
        or not supports_catalog_download(ref_ds, mapping, options)
    ):
        return
    from netCDF4 import Dataset

    from openbench.data.time_coverage import time_years

    for path in _whole_files(ref_ds, mapping, directory):
        try:
            with open_nc_header(Dataset, path) as nc:
                bounds = time_years(nc, deep=False)
        except (OSError, RuntimeError):
            return  # Preflight reports unreadable headers.
        if bounds and not bounds[0] <= end <= bounds[1]:
            _check_whole_extension(cfg, ref, bounds, options["concept_doi"], publication, fetched)
        return


def _check_whole_extension(cfg, ref, coverage, concept_doi, publication, fetched) -> None:
    """Advertise extended whole files without substituting or overwriting a local version."""
    override = _source_override(cfg, ref.source_name) or _source_override(cfg, ref.resolved_name)
    if has_reference_year_override(override, ref.var_name):
        return
    first, last = coverage
    start, end = evaluation_years(cfg.project)
    label = f"{ref.resolved_name}/{ref.var_name}"
    usable = cfg.project.time_alignment != "strict" and start <= last and end >= first
    try:
        latest = _select_zenodo_record(ref.resolved_name, ref.var_name, publication, concept_doi, None, fetched)
    except (DataProcessingError, OSError, HTTPException) as exc:
        if not usable or not _offline(exc):
            raise
        logger.warning("Zenodo is offline. Using local coverage %s–%s for %s.", first, last, label)
        return
    if latest.coverage is None:
        raise DataProcessingError(f"Zenodo layout changed for {label}. Expected a whole-period file.")
    new_start, new_end = latest.coverage
    if new_end <= last and new_start >= first:
        logger.warning("No extended Zenodo coverage for %s. Local coverage is %s–%s.", label, first, last)
        return
    message = (
        f"Zenodo {latest.doi} covers {new_start}–{new_end} for {label}. "
        f"The local file covers only {first}–{last}. Use a separate reference directory to download the new version."
    )
    if not usable:
        raise DataProcessingError(message)
    logger.warning("%s Keeping the local version for this run.", message)


def _binding_version(dataset, variable, manifest_dataset, options, previous, fetched, fallback):
    if previous is not None and fallback and "concept_dois" in options:
        options = _pinned_catalog_concepts(previous, options["concept_dois"], f"{dataset}/{variable}")

    version: ZenodoVersion | ZenodoAnnualSeries
    if "concept_dois" in options:
        dois = options["concept_dois"]
        saved_parts = previous.get("parts") if previous is not None else [None] * len(dois)
        if (
            not isinstance(saved_parts, list)
            or len(saved_parts) != len(dois)
            or (previous is not None and any(not isinstance(part, dict) for part in saved_parts))
        ):
            raise DataProcessingError(f"Saved Zenodo record parts differ for {dataset}/{variable}")
        parts = tuple(
            _select_zenodo_record(dataset, variable, manifest_dataset, doi, saved_part, fetched)
            for doi, saved_part in zip(dois, saved_parts, strict=True)
        )
        version = _combine_annual_records(parts, f"{dataset}/{variable}", allow_gaps=fallback)
    else:
        version = _select_zenodo_record(dataset, variable, manifest_dataset, options["concept_doi"], previous, fetched)
    if manifest_dataset != dataset:
        version = replace(version, manifest_dataset=manifest_dataset)
    if previous and fallback and "_pending_files" in previous:
        pending = previous["_pending_files"]
        if not isinstance(pending, list) or not all(isinstance(item, str) for item in pending):
            raise DataProcessingError(f"Invalid pending Zenodo files for {dataset}/{variable}")
        version = replace(version, _pending_files=tuple(pending))
    return version


def _pinned_catalog_concepts(previous: dict, available: list[str], label: str) -> ZenodoConceptOptions:
    """Keep the run's original annual volumes when the bundled catalog gains more."""
    parts = previous.get("parts", [previous])
    if (
        not isinstance(parts, list)
        or ("parts" in previous and len(parts) < 2)
        or any(not isinstance(part, dict) or "years" not in part for part in parts)
    ):
        raise DataProcessingError(f"Saved Zenodo record parts differ for {label}")
    dois = [part.get("concept_doi") for part in parts]
    if any(doi not in available for doi in dois) or len(set(dois)) != len(dois):
        raise DataProcessingError(f"Saved Zenodo Concept DOI differs for {label}")
    return {"concept_dois": dois} if "parts" in previous else {"concept_doi": dois[0]}


def _select_zenodo_record(dataset, variable, manifest_dataset, concept_doi, previous, fetched) -> ZenodoVersion:
    from openbench.config.loader import ConfigError, _validate_zenodo_years
    from openbench.data.zenodo import progress
    from openbench.data.zenodo_latest import (
        _manifest_dataset_entries,
        _validate_whole_period_entry,
        resolve_zenodo_manifest,
    )
    from openbench.util.names import AmbiguousNameError, get_mapping_key_case_insensitive

    if previous is not None:
        if previous.get("concept_doi") != concept_doi:
            raise DataProcessingError(f"Saved Zenodo Concept DOI differs for {dataset}/{variable}")
        record_id = previous.get("record_id")
        if type(record_id) is not int or record_id <= 0:
            raise DataProcessingError(f"Invalid saved Zenodo record ID for {dataset}/{variable}")
        whole_file = "file" in previous
        if whole_file and "years" in previous:
            raise DataProcessingError(f"Saved Zenodo manifest mixes whole and annual files for {dataset}/{variable}")
        raw_entries = previous.get("file" if whole_file else "years")
    else:
        if concept_doi not in fetched:
            progress.info("Checking the latest version for %s/%s", dataset, variable)
            record_id, manifest = resolve_zenodo_manifest(concept_doi)
            fetched[concept_doi] = (record_id, _manifest_dataset_entries(manifest, f"Zenodo record {record_id}"))
        record_id, datasets = fetched[concept_doi]
        whole_file, groups = datasets.get(manifest_dataset, (False, {}))
        try:
            published = get_mapping_key_case_insensitive(groups, variable)
        except AmbiguousNameError as exc:
            raise DataProcessingError(f"Ambiguous variable in Zenodo record {record_id}: {variable}") from exc
        if published is None:
            raise DataProcessingError(
                f"Zenodo record {record_id} has the wrong dataset or variable for {dataset}/{variable}"
            )
        raw_entries = groups[published]

    doi = f"10.5281/zenodo.{record_id}"
    label = f"Zenodo record {record_id} for {dataset}/{variable}"
    if whole_file:
        file, coverage = _validate_whole_period_entry(raw_entries, record_id, label)
        # A downloaded NetCDF can later be opened for a different variable.
        # Save all ranges for that exact object, including unselected variables.
        shared = {}
        if previous is None:
            for key, value in groups.items():
                if isinstance(value, dict) and value.get("filename") == file.filename:
                    sibling, span = _validate_whole_period_entry(value, record_id, label)
                    if sibling != file:
                        raise DataProcessingError(f"Conflicting Zenodo files configured for {file.filename}")
                    shared[key.casefold()] = span
        else:
            saved_ranges = previous.get("shared_coverage", {})
            if not isinstance(saved_ranges, dict):
                raise DataProcessingError(f"Invalid shared variable ranges in {label}")
            for key, dates in saved_ranges.items():
                _, span = _validate_whole_period_entry({**raw_entries, "coverage": dates}, record_id, label)
                shared[key.casefold()] = span
            if shared and shared.get(variable.casefold()) != coverage:
                raise DataProcessingError(f"Saved coverage differs for {dataset}/{variable}")
        return ZenodoVersion(
            concept_doi, record_id, doi, file=file, coverage=coverage, shared_coverage=shared if len(shared) > 1 else {}
        )
    try:
        years = _validate_zenodo_years(raw_entries, record_id, label)
        return ZenodoVersion(concept_doi, record_id, doi, years)
    except ConfigError as exc:
        raise DataProcessingError(str(exc)) from exc


def _combine_annual_records(
    parts: tuple[ZenodoVersion, ...], label: str, *, allow_gaps: bool = False
) -> ZenodoAnnualSeries:
    years: dict[int, ZenodoFile] = {}
    filenames: set[str] = set()
    for part in parts:
        if part.file is not None:
            raise DataProcessingError(f"Zenodo record {part.record_id} for {label} must contain annual files")
        if len(part.years) != max(part.years) - min(part.years) + 1:
            raise DataProcessingError(f"Zenodo record {part.record_id} for {label} contains missing years")
        for year, file in part.years.items():
            if year in years:
                raise DataProcessingError(f"Zenodo records for {label} contain duplicate year {year}")
            filename = file.filename.casefold()
            if filename in filenames:
                raise DataProcessingError(f"Zenodo records for {label} contain duplicate filename {file.filename}")
            years[year] = file
            filenames.add(filename)
    # Catalog volumes can be published out of order. The plan checks each requested year.
    if not allow_gaps and len(years) != max(years) - min(years) + 1:
        raise DataProcessingError(f"Zenodo records for {label} contain missing years")
    return ZenodoAnnualSeries(parts, years)


def _file_metadata(file: ZenodoFile) -> dict:
    entry = {"filename": file.filename, "size": file.size, "sha256": file.sha256}
    if file.parts:
        entry["parts"] = [{"size": part.size, "sha256": part.sha256} for part in file.parts]
    if file.archive:
        entry["archive"] = _file_metadata(file.archive)
    return entry


def _version_metadata(version: ZenodoVersion) -> dict:
    entry = {"concept_doi": version.concept_doi, "record_id": version.record_id, "doi": version.doi}
    if version.file is not None:
        if version.coverage is None:
            raise DataProcessingError(f"Zenodo record {version.record_id} has no coverage")
        entry["file"] = {**_file_metadata(version.file), "coverage": list(version.coverage)}
        if version.shared_coverage:
            entry["shared_coverage"] = {k: list(v) for k, v in version.shared_coverage.items()}
    else:
        entry["years"] = {year: _file_metadata(file) for year, file in sorted(version.years.items())}
    return entry


def zenodo_run_metadata(cfg: OpenBenchConfig) -> dict:
    """Serialize the selected published versions and file checksums."""
    result: dict[str, dict[str, dict]] = {}
    for dataset, variables in (getattr(cfg.reference, "_zenodo_versions", None) or {}).items():
        result[dataset] = {}
        for variable, version in variables.items():
            if isinstance(version, ZenodoAnnualSeries):
                entry = {"parts": [_version_metadata(part) for part in version.parts]}
            else:
                entry = _version_metadata(version)
            if version.manifest_dataset is not None:
                entry["manifest_dataset"] = version.manifest_dataset
            # A filtered resume never validated the excluded variable. Keep its
            # installation paths across both pending and completed manifest writes.
            if version._pending_files and variable.casefold() not in {v.casefold() for v in cfg.evaluation.variables}:
                entry["_pending_files"] = list(version._pending_files)
            result[dataset][variable] = entry
    return result


@dataclass(frozen=True)
class _Coverage:
    first: int | None
    last: int | None
    requested: tuple[int, ...]


def _check_published_years(path: Path, claims: list[_Coverage], *, destination: Path | None = None) -> None:
    """Verify all bindings of one file, allowing sparse multi-year observations."""
    import netCDF4

    from openbench.data.time_coverage import time_years

    label = destination or path
    observed: set[int] = set()
    try:
        with open_nc_header(netCDF4.Dataset, path) as nc:
            axis = nc.variables.get("time")
            if axis is None or "since" not in str(getattr(axis, "units", "")).lower().split():
                # Static fields and non-CF time coordinates do not provide year evidence.
                logger.warning("Cannot check Zenodo years without a CF time coordinate in %s", label)
                return
            bounds = time_years(nc, deep=True, observed=observed)
    except (OSError, RuntimeError) as exc:
        raise DataProcessingError(f"Cannot open Zenodo NetCDF input {label}", original_error=exc) from exc
    if bounds is None:
        raise DataProcessingError(f"Invalid or empty Zenodo time coordinate in {label}")
    for claim in claims:
        missing = {year for year in (claim.first, claim.last) if year is not None} - observed
        if observed.isdisjoint(claim.requested):
            missing.update(claim.requested)
        if missing:
            years = ", ".join(map(str, sorted(missing)))
            raise DataProcessingError(f"Zenodo input {label} lacks published or requested years: {years}")


def reference_download_plan(
    cfg: OpenBenchConfig,
    resolved_ref,
    layout,
    registry,
    *,
    inventory: list[str] | None = None,
    verify_existing: bool = False,
    recovered: set[Path] | None = None,
    coverage: dict[Path, list[_Coverage]] | None = None,
) -> tuple[list[tuple[ZenodoFile, Path]], list[str]]:
    """Plan missing inputs using the same binding, coverage and names as preprocessing."""
    name = resolved_ref.resolved_name
    manifest = configured_zenodo_files(cfg, resolved_ref)
    version = zenodo_version(cfg, name, resolved_ref.var_name)
    online = version is not None
    if manifest is None or resolved_ref.status != "ok":
        return [], []
    entry = cfg.reference.zenodo.get(name)
    fallback = isinstance(entry, ZenodoConcepts) and entry.fallback

    ref_ds, var_map, root, directory = layout
    annual = isinstance(manifest, dict)
    expected_grouping = "year" if annual else "single"
    grouping = str(ref_ds.data_groupby).strip().lower()
    options = (
        (get_mapping_value_case_insensitive(entry.variables, resolved_ref.var_name) or {})
        if isinstance(entry, ZenodoConcepts) and entry.fallback
        else {}
    )
    cache_prefix = _annual_cache_prefix(var_map, options) if annual and var_map is not None else None
    grouped_archive = grouping in {"month", "day"} and cache_prefix is not None
    if (
        (ref_ds.data_type != "grid" and (annual or not station_distribution_filename(ref_ds, var_map)))
        or (grouping != expected_grouping and not grouped_archive)
        or var_map is None
        or var_map.compute
    ):
        if annual or online:
            kind = "annual files" if annual else "whole-period files"
            return [], [
                f"Zenodo {kind} for {name} require a supported reference with data_groupby {expected_grouping.title()}"
            ]
        return [], []
    if (
        not root
        or not directory
        or UNRESOLVED_ENV_RE.search(root)
        or UNRESOLVED_ENV_RE.search(directory)
        or (os.path.exists(directory) and not os.path.isdir(directory))
    ):
        if annual or online:
            kind = "annual files" if annual else "whole-period files"
            return [], [f"Zenodo {kind} for {name} require a valid reference data directory"]
        return [], []

    installed = (
        read_receipt(Path(directory), options.get("manifest_dataset", name), resolved_ref.var_name)
        if online and fallback
        else {}
    )

    pending = set(version._pending_files) if version is not None and fallback else set()

    def managed(paths):
        return any(
            (Path(path).parent == Path(directory) and Path(path).name in installed)
            or str(Path(path).absolute()) in pending
            for path in paths
        )

    def verify(source, path, expected_years):
        from openbench.data.zenodo import verify_local_file

        if not verify_existing:
            try:
                if path.stat().st_size != source.size:
                    raise DataProcessingError(
                        f"Local input {path} differs from Zenodo record {source.record_id} in size"
                    )
            except OSError as exc:
                raise DataProcessingError(f"Cannot inspect local Zenodo input {path}", original_error=exc) from exc
            return
        verify_local_file(source, path)
        if expected_years:
            _check_published_years(path, [expected_years])
        if recovered is not None and str(path.absolute()) in pending and path.name not in installed:
            recovered.add(path)

    prefix = var_map.prefix or ""
    prefixes = prefix_candidates(prefix, var_map.prefix_fallback)
    suffix = var_map.suffix or ""
    if isinstance(manifest, ZenodoFile):
        station_file = station_distribution_filename(ref_ds, var_map)
        expected = (
            station_download_names(station_file)
            if station_file
            else {f"{prefix}{suffix}{ext}" for prefix in prefixes for ext in NC_SUFFIXES}
        )
        if manifest.filename not in expected:
            if online:
                return [], [f"Zenodo filename {manifest.filename!r} for {name} does not match its reference layout"]
            return [], []
        years = required_reference_years(cfg, registry, resolved_ref.var_name, ref_ds, var_map)
        if version is not None:
            if version.coverage is None:
                return [], [f"Zenodo file for {name}/{resolved_ref.var_name} has no coverage"]
            start, end = version.coverage
            project_start, project_end = evaluation_years(cfg.project)
            if project_end < start or project_start > end or (years and (years[0] < start or years[-1] > end)):
                return [], [f"Zenodo file for {name}/{resolved_ref.var_name} covers only {start}–{end}"]
        if not years:
            return [], []
        period = version.coverage if version is not None else None
        expected_years = _Coverage(period[0] if period else None, period[1] if period else None, tuple(years))
        files = list(_whole_files(ref_ds, var_map, directory))
        if files:
            first, *others = files
            if not fallback or managed(files):
                if fallback and first.name in installed and not installed[first.name]:
                    raise DataProcessingError(f"Managed file {first} has no binding for {resolved_ref.var_name}")
                if fallback and first.name != manifest.filename:
                    return [], [f"Managed file {first.name} does not match Zenodo filename {manifest.filename}"]
                if any(not first.samefile(path) for path in others):
                    return [], [
                        f"Zenodo record {manifest.record_id} requires one file for {name}/{resolved_ref.var_name}"
                    ]
                verify(manifest, first, expected_years)
            return [], []
        destination = Path(directory) / manifest.filename
        if os.path.lexists(destination):
            return [], [f"Zenodo download destination is not available: {destination}"] if online else []
        if coverage is not None:
            coverage.setdefault(_download_identity(destination), []).append(expected_years)
        return [(manifest, destination)], []

    years = required_reference_years(cfg, registry, resolved_ref.var_name, ref_ds, var_map)
    if not years:
        return [], []
    if options.get("annual_cache") and cache_prefix is None:
        return [], [f"Zenodo annual cache for {name} requires one _zenodo_ prefix fallback"]
    local = _local_annual_inputs(
        directory, var_map, years, cache_prefix, grouping, inventory=inventory, last_month=options.get("last_month")
    )
    targets, errors = [], []
    for year, files in local.items():
        cached = cache_prefix is not None and files and Path(files[0]).name.startswith(cache_prefix)
        if files and ((not online and year not in manifest) or (fallback and not cached and not managed(files))):
            continue
        source = manifest.get(year)
        if source is None:
            description = f"year {year}" if online else f"missing year {year}"
            errors.append(f"Zenodo manifest for {name} has no file for {description}")
            continue
        destination = Path(directory) / source.filename
        if cache_prefix is not None:
            ext = destination.suffix
            annual_prefix = options.get("annual_prefix", prefix)
            if ext in NC_SUFFIXES and source.filename == f"{annual_prefix}{year}{suffix}{ext}":
                destination = destination.with_name(f"{cache_prefix}{year}{suffix}{ext}")
            else:
                errors.append(f"Zenodo filename {source.filename!r} for {name} is not the annual file for {year}")
                continue
        if not any(
            year_file_paths(directory, prefix, year, suffix, inventory=[str(destination)]) for prefix in prefixes
        ):
            errors.append(
                f"Zenodo filename {source.filename!r} for {name} does not match year {year}'s reference layout"
            )
            continue
        if files:
            if len(files) > 1:
                errors.append(f"Zenodo record {source.record_id} requires one annual file for {name}/{year}")
                continue
            if fallback and managed(files) and Path(files[0]).name != destination.name:
                errors.append(f"Managed file {Path(files[0]).name} does not match Zenodo filename for {name}/{year}")
                continue
            verify(source, Path(files[0]), _Coverage(year, year, (year,)))
            continue
        if os.path.lexists(destination):
            errors.append(f"Zenodo download destination is not available: {destination}")
            continue
        if coverage is not None:
            coverage.setdefault(_download_identity(destination), []).append(_Coverage(year, year, (year,)))
        targets.append((source, destination))
    return targets, errors


def _download_identity(destination: Path) -> Path:
    # Resolve directory aliases only. Never follow a link at the file being installed.
    identity = destination.parent.resolve() / destination.name
    parent = identity.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    try:
        # Probe an existing name on the same filesystem, even for numeric folders.
        device = parent.stat().st_dev
        while parent != parent.parent and parent.stat().st_dev == device:
            alternate = parent.name.swapcase()
            if alternate != parent.name:
                if parent.samefile(parent.with_name(alternate)):
                    identity = Path(str(identity).casefold())
                break
            parent = parent.parent
    except OSError:
        pass
    return identity


def register_download(downloads: dict[Path, ZenodoFile], source: ZenodoFile, destination: Path) -> bool:
    """Return whether this destination is new, rejecting conflicting sources before any transfer."""
    identity = _download_identity(destination)
    if identity in downloads:
        if downloads[identity] != source:
            raise DataProcessingError(f"Conflicting Zenodo files configured for {destination}")
        return False
    downloads[identity] = source
    return True


def download_configured_references(cfg: OpenBenchConfig) -> None:
    """Fetch missing configured references before starting preprocessing."""
    from openbench.config.resolver import resolve_all_references
    from openbench.data.registry.manager import get_registry
    from openbench.data.zenodo import download_missing_file, progress, verify_local_file

    registry = get_registry()
    resolved = resolve_all_references(cfg, registry, strict=cfg.project.strict_reference)
    downloads: dict[Path, ZenodoFile] = {}
    transfers: dict[Path, tuple[ZenodoFile, list[_Coverage]]] = {}
    coverage: dict[Path, list[_Coverage]] = {}
    automatic: dict[Path, list[tuple[str, str]]] = {}
    recovered: list[tuple[Path, str, str]] = []
    for ref in resolved:
        if ref.status != "ok" or configured_zenodo_files(cfg, ref) is None:
            continue
        version = zenodo_version(cfg, ref.resolved_name, ref.var_name)
        if version is not None:
            logger.info("Using Zenodo %s for %s/%s", ", ".join(version.dois), ref.resolved_name, ref.var_name)
        verified: set[Path] = set()
        targets, errors = reference_download_plan(
            cfg,
            ref,
            effective_reference_layout(cfg, ref),
            registry,
            verify_existing=True,
            coverage=coverage,
            recovered=verified,
        )
        recovered.extend((path, ref.resolved_name, ref.var_name) for path in verified)
        if errors:
            raise DataProcessingError("\n".join(errors))
        for source, destination in targets:
            if version is not None and getattr(cfg.reference.zenodo.get(ref.resolved_name), "fallback", False):
                automatic.setdefault(destination, []).append((ref.resolved_name, ref.var_name))
            if register_download(downloads, source, destination):
                # Keep the list shared with any later alias of this destination.
                transfers[destination] = (source, coverage[_download_identity(destination)])
    versions = zenodo_run_metadata(cfg)
    for path, dataset, variable in recovered:
        record_install(path, dataset, variable, versions[dataset][variable])
    if versions and transfers:
        save_pending(cfg, versions, automatic)
    if len(downloads) > 1:
        total = sum((source.archive or source).size for source in downloads.values())
        progress.info("Preparing to download %d files (%s bytes)", len(downloads), f"{total:,}")
    for index, (destination, (source, claims)) in enumerate(transfers.items(), 1):
        payload = source.archive or source
        progress.info("[%d/%d] Downloading %s (%s bytes)", index, len(transfers), payload.filename, f"{payload.size:,}")
        validate = partial(_check_published_years, claims=claims, destination=destination)
        created = download_missing_file(source, destination, validate_staged=validate)
        if not created:
            # A concurrent writer won the hard-link race. Validate those bytes too.
            verify_local_file(source, destination)
            _check_published_years(destination, claims)
        for dataset, variable in automatic.pop(destination, []):
            record_install(destination, dataset, variable, versions[dataset][variable])
        progress.info("Verified and saved %s" if created else "Verified existing file %s", destination)
    # Alias bindings share the transfer but keep their own provenance.
    for destination, bindings in automatic.items():
        for dataset, variable in bindings:
            record_install(destination, dataset, variable, versions[dataset][variable])
