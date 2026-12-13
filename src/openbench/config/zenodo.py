"""Resolve Zenodo files to OpenBench reference paths."""

from __future__ import annotations

import json
import logging
import os
import re
from calendar import monthrange
from dataclasses import replace
from pathlib import Path

from openbench.config.adapter import UNRESOLVED_ENV_RE, effective_reference_layout
from openbench.config.reference_coverage import required_reference_years
from openbench.config.schema import (
    OpenBenchConfig,
    ZenodoAnnualSeries,
    ZenodoConceptOptions,
    ZenodoConcepts,
    ZenodoFile,
    ZenodoVersion,
    is_simple_project_name,
)
from openbench.data.coordinates import NC_SUFFIXES
from openbench.data.file_lookup import (
    netcdf_inventory,
    prefix_candidates,
    single_file_paths,
    year_file_paths,
    year_matches,
)
from openbench.util.exceptions import DataProcessingError

logger = logging.getLogger(__name__)


def zenodo_version(cfg: OpenBenchConfig, dataset: str, variable: str) -> ZenodoVersion | ZenodoAnnualSeries | None:
    versions = getattr(cfg.reference, "_zenodo_versions", None) or {}
    return versions.get(dataset, {}).get(variable)


def configured_zenodo_files(cfg: OpenBenchConfig, resolved_ref) -> ZenodoFile | dict[int, ZenodoFile] | None:
    version = zenodo_version(cfg, resolved_ref.resolved_name, resolved_ref.var_name)
    if version is not None:
        return version.file if version.file is not None else version.years
    configured = (getattr(cfg.reference, "zenodo", None) or {}).get(resolved_ref.resolved_name)
    return None if isinstance(configured, ZenodoConcepts) else configured


def _annual_cache_prefix(var_map, options) -> str | None:
    if not options.get("annual_cache"):
        return None
    prefix = var_map.prefix or ""
    prefixes = prefix_candidates(prefix, var_map.prefix_fallback)
    if len(prefixes) != 2:
        return None
    cached = prefixes[1]
    marker = cached[len(prefix.removesuffix("_")) :]
    return cached if re.fullmatch(r"_zenodo_(?:[a-z][a-z0-9]*_)*", marker) else None


def _local_annual_inputs(directory, var_map, years, cache_prefix, grouping, inventory=None):
    # The separate cache prefix prevents merging an annual download with native files.
    prefix, suffix = var_map.prefix or "", var_map.suffix or ""
    if cache_prefix is None:
        return year_matches(directory, prefix, suffix, years, var_map.prefix_fallback, inventory=inventory)
    if inventory is None:
        inventory = netcdf_inventory(directory)
    native = year_matches(directory, prefix, suffix, years, inventory=inventory)
    cached = year_matches(directory, cache_prefix, suffix, years, inventory=inventory)
    for year, paths in native.items():
        archive_names = {f"{cache_prefix}{year}{suffix}{ext}" for ext in NC_SUFFIXES}
        if cache_files := cached[year]:
            if len(cache_files) != 1 or Path(cache_files[0]).name not in archive_names:
                raise DataProcessingError(f"Expected one annual Zenodo cache file for {year} in {directory}")
            native[year] = cache_files
            continue
        names = {Path(path).name for path in paths}
        if len(paths) == 1 and names & {f"{prefix}{year}{suffix}{ext}" for ext in NC_SUFFIXES}:
            continue
        if grouping == "day":
            date_part = r"(\d{2})[-_]?(\d{2})"
            expected = {
                (f"{month:02d}", f"{day:02d}")
                for month in range(1, 13)
                for day in range(1, monthrange(year, month)[1] + 1)
            }
        else:
            date_part = r"(\d{2})"
            expected = {(f"{month:02d}",) for month in range(1, 13)}
        pattern = re.compile(rf"{re.escape(prefix)}{year}[-_]?{date_part}{re.escape(suffix)}\.nc4?$", re.IGNORECASE)
        if len(paths) != len(expected) or {m.groups() for name in names if (m := pattern.fullmatch(name))} != expected:
            native[year] = []
    return native


def _needs_catalog_download(cfg, ref, registry, options) -> bool:
    ref_ds, var_map, root, directory = effective_reference_layout(cfg, ref)
    if (
        ref_ds.data_type != "grid"
        or ref_ds.grid_res != options.get("grid_res", ref.ref_ds.grid_res)
        or var_map is None
        or var_map.compute
        or not root
        or not directory
        or UNRESOLVED_ENV_RE.search(root)
        or UNRESOLVED_ENV_RE.search(directory)
        or (os.path.exists(directory) and not os.path.isdir(directory))
    ):
        return False
    prefix, suffix = var_map.prefix or "", var_map.suffix or ""
    grouping = str(ref_ds.data_groupby).strip().lower()
    cache_prefix = _annual_cache_prefix(var_map, options)
    if options.get("annual_cache") and (cache_prefix is None or grouping not in {"year", "month", "day"}):
        return False
    if grouping == "single":
        return not any(
            Path(path).is_file()
            for candidate in prefix_candidates(prefix, var_map.prefix_fallback)
            for path in single_file_paths(directory, candidate, suffix)
        )
    if grouping == "year" or cache_prefix is not None:
        # The remote record may already cover years beyond the bundled reference metadata.
        years = required_reference_years(cfg, registry, ref.var_name, ref_ds, replace(var_map, years=cfg.project.years))
        matches = _local_annual_inputs(directory, var_map, years, cache_prefix, grouping)
        return any(not paths for paths in matches.values())
    return False


def prepare_zenodo(cfg: OpenBenchConfig, *, resolved=None, resume=False, output_only=False) -> OpenBenchConfig:
    """Resolve selected Concept DOIs once and keep the caller's configuration reusable."""
    reference = getattr(cfg, "reference", None)
    entries = getattr(reference, "zenodo", None) or {}
    if getattr(reference, "_zenodo_versions", None) is not None or not any(
        isinstance(entry, ZenodoConcepts) for entry in entries.values()
    ):
        return cfg

    from openbench.config.resolver import resolve_all_references
    from openbench.data.registry.manager import get_registry

    saved = {}
    if resume or output_only:
        if not is_simple_project_name(cfg.project.name):
            raise DataProcessingError("Project name must be a simple directory name")
        manifest_path = Path(cfg.project.output_dir) / cfg.project.name / "run_manifest.json"
        try:
            saved = json.loads(manifest_path.read_text(encoding="utf-8")).get("zenodo_references", {})
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError) as exc:
            raise DataProcessingError(f"Cannot restore Zenodo versions from {manifest_path}: {exc}") from exc
        if not isinstance(saved, dict) or any(not isinstance(group, dict) for group in saved.values()):
            raise DataProcessingError(f"Invalid Zenodo versions in {manifest_path}")

    registry = None
    if resolved is None:
        registry = get_registry()
        resolved = resolve_all_references(cfg, registry, strict=cfg.project.strict_reference)
    versions = {}
    fetched = {}
    for ref in resolved:
        entry = entries.get(ref.resolved_name)
        if ref.status != "ok" or not isinstance(entry, ZenodoConcepts):
            continue
        options = entry.variables.get(ref.var_name)
        if options is None:
            continue
        dataset, variable = ref.resolved_name, ref.var_name
        manifest_dataset = options.get("manifest_dataset", dataset)
        previous = saved.get(dataset, {}).get(variable)
        if previous is None and output_only:
            continue
        if previous is None and entry.fallback:
            registry = registry or get_registry()
            if not _needs_catalog_download(cfg, ref, registry, options):
                continue
        if previous is not None and (
            not isinstance(previous, dict) or previous.get("manifest_dataset", dataset) != manifest_dataset
        ):
            raise DataProcessingError(f"Saved Zenodo manifest dataset differs for {dataset}/{variable}")

        if previous is not None and entry.fallback and "concept_dois" in options:
            options = _pinned_catalog_concepts(previous, options["concept_dois"], f"{dataset}/{variable}")

        if "concept_dois" in options:
            dois = options["concept_dois"]
            saved_parts = previous.get("parts") if previous is not None else [None] * len(dois)
            if previous is not None and (
                not isinstance(saved_parts, list)
                or len(saved_parts) != len(dois)
                or any(not isinstance(part, dict) for part in saved_parts)
            ):
                raise DataProcessingError(f"Saved Zenodo record parts differ for {dataset}/{variable}")
            parts = tuple(
                _select_zenodo_record(dataset, variable, manifest_dataset, doi, saved_part, fetched)
                for doi, saved_part in zip(dois, saved_parts, strict=True)
            )
            version = _combine_annual_records(parts, f"{dataset}/{variable}", allow_gaps=entry.fallback)
        else:
            version = _select_zenodo_record(
                dataset, variable, manifest_dataset, options["concept_doi"], previous, fetched
            )
        if manifest_dataset != dataset:
            version = replace(version, manifest_dataset=manifest_dataset)
        versions.setdefault(dataset, {})[variable] = version
    return replace(cfg, reference=replace(cfg.reference, _zenodo_versions=versions))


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
    from openbench.data.zenodo_latest import (
        _manifest_dataset_entries,
        _validate_whole_period_entry,
        resolve_zenodo_manifest,
    )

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
            record_id, manifest = resolve_zenodo_manifest(concept_doi)
            fetched[concept_doi] = (record_id, _manifest_dataset_entries(manifest, f"Zenodo record {record_id}"))
        record_id, datasets = fetched[concept_doi]
        whole_file, groups = datasets.get(manifest_dataset, (False, {}))
        if variable not in groups:
            raise DataProcessingError(
                f"Zenodo record {record_id} has the wrong dataset or variable for {dataset}/{variable}"
            )
        raw_entries = groups[variable]

    doi = f"10.5281/zenodo.{record_id}"
    label = f"Zenodo record {record_id} for {dataset}/{variable}"
    if whole_file:
        file, coverage = _validate_whole_period_entry(raw_entries, record_id, label)
        return ZenodoVersion(concept_doi, record_id, doi, file=file, coverage=coverage)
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
    return entry


def _version_metadata(version: ZenodoVersion) -> dict:
    entry = {"concept_doi": version.concept_doi, "record_id": version.record_id, "doi": version.doi}
    if version.file is not None:
        entry["file"] = {**_file_metadata(version.file), "coverage": list(version.coverage)}
    else:
        entry["years"] = {year: _file_metadata(file) for year, file in sorted(version.years.items())}
    return entry


def zenodo_run_metadata(cfg: OpenBenchConfig) -> dict:
    """Serialize the selected published versions and file checksums."""
    result = {}
    for dataset, variables in (getattr(cfg.reference, "_zenodo_versions", None) or {}).items():
        result[dataset] = {}
        for variable, version in variables.items():
            if isinstance(version, ZenodoAnnualSeries):
                entry = {"parts": [_version_metadata(part) for part in version.parts]}
            else:
                entry = _version_metadata(version)
            if version.manifest_dataset is not None:
                entry["manifest_dataset"] = version.manifest_dataset
            result[dataset][variable] = entry
    return result


def reference_download_plan(
    cfg: OpenBenchConfig,
    resolved_ref,
    layout,
    registry,
    *,
    inventory: list[str] | None = None,
    verify_existing: bool = False,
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
    options = entry.variables.get(resolved_ref.var_name, {}) if fallback else {}
    cache_prefix = _annual_cache_prefix(var_map, options) if annual and var_map is not None else None
    grouped_archive = grouping in {"month", "day"} and cache_prefix is not None
    if (
        ref_ds.data_type != "grid"
        or (grouping != expected_grouping and not grouped_archive)
        or var_map is None
        or var_map.compute
    ):
        if annual or online:
            kind = "annual files" if annual else "whole-period files"
            return [], [
                f"Zenodo {kind} for {name} require a gridded reference with data_groupby {expected_grouping.title()}"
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

    prefix = var_map.prefix or ""
    prefixes = prefix_candidates(prefix, var_map.prefix_fallback)
    suffix = var_map.suffix or ""
    if isinstance(manifest, ZenodoFile):
        expected = {f"{prefix}{suffix}{ext}" for prefix in prefixes for ext in NC_SUFFIXES}
        if manifest.filename not in expected:
            if online:
                return [], [f"Zenodo filename {manifest.filename!r} for {name} does not match its reference layout"]
            return [], []
        if version is not None:
            start, end = version.coverage
            project_start, project_end = cfg.project.years
            years = required_reference_years(cfg, registry, resolved_ref.var_name, ref_ds, var_map)
            if project_end < start or project_start > end or (years and (years[0] < start or years[-1] > end)):
                return [], [f"Zenodo file for {name}/{resolved_ref.var_name} covers only {start}–{end}"]
            if not years:
                return [], []
        files = [
            Path(path)
            for prefix in prefixes
            for path in single_file_paths(directory, prefix, suffix)
            if Path(path).is_file()
        ]
        if files:
            first, *others = files
            if online and not fallback:
                if any(not first.samefile(path) for path in others):
                    return [], [
                        f"Zenodo record {manifest.record_id} requires one file for {name}/{resolved_ref.var_name}"
                    ]
                if verify_existing:
                    from openbench.data.zenodo import verify_local_file

                    verify_local_file(manifest, first)
            return [], []
        destination = Path(directory) / manifest.filename
        if os.path.lexists(destination):
            return [], [f"Zenodo download destination is not available: {destination}"] if online else []
        return [(manifest, destination)], []

    years = required_reference_years(cfg, registry, resolved_ref.var_name, ref_ds, var_map)
    if not years:
        return [], []
    if options.get("annual_cache") and cache_prefix is None:
        return [], [f"Zenodo annual cache for {name} requires one _zenodo_ prefix fallback"]
    local = _local_annual_inputs(directory, var_map, years, cache_prefix, grouping, inventory=inventory)
    targets, errors = [], []
    for year, files in local.items():
        cached = cache_prefix is not None and files and Path(files[0]).name.startswith(cache_prefix)
        if files and (not online or (fallback and not cached)):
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
            if verify_existing:
                from openbench.data.zenodo import verify_local_file

                verify_local_file(source, Path(files[0]))
            continue
        if os.path.lexists(destination):
            errors.append(f"Zenodo download destination is not available: {destination}")
            continue
        targets.append((source, destination))
    return targets, errors


def download_configured_references(cfg: OpenBenchConfig) -> None:
    """Fetch missing configured references before starting preprocessing."""
    from openbench.config.resolver import resolve_all_references
    from openbench.data.registry.manager import get_registry
    from openbench.data.zenodo import download_missing_file, verify_local_file

    registry = get_registry()
    resolved = resolve_all_references(cfg, registry, strict=cfg.project.strict_reference)
    downloads = {}
    online_destinations = set()
    for ref in resolved:
        if ref.status != "ok" or configured_zenodo_files(cfg, ref) is None:
            continue
        version = zenodo_version(cfg, ref.resolved_name, ref.var_name)
        if version is not None:
            logger.info("Using Zenodo %s for %s/%s", ", ".join(version.dois), ref.resolved_name, ref.var_name)
        targets, errors = reference_download_plan(
            cfg, ref, effective_reference_layout(cfg, ref), registry, verify_existing=version is not None
        )
        if errors:
            raise DataProcessingError("\n".join(errors))
        for source, destination in targets:
            if version is not None:
                online_destinations.add(destination)
            if downloads.setdefault(destination, source) != source:
                raise DataProcessingError(f"Conflicting Zenodo files configured for {destination}")
    for destination, source in downloads.items():
        logger.info("Downloading %s from Zenodo record %s to %s", source.filename, source.record_id, destination)
        created = download_missing_file(source, destination)
        if not created and destination in online_destinations:
            verify_local_file(source, destination)
