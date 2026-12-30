"""Read OpenBench's file manifest from the current public Zenodo version."""

from __future__ import annotations

import json
import re
from http.client import HTTPException, IncompleteRead
from typing import TYPE_CHECKING
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, OpenerDirector, Request, build_opener

from openbench.data.zenodo import (
    _USER_AGENT,
    _open_rate_limited,
    _rate_limit_delay,
    _retry_deadline,
    _retry_delay,
    _wait_to_retry,
    progress,
)
from openbench.util.exceptions import DataProcessingError

if TYPE_CHECKING:
    from openbench.config.schema import ZenodoFile

_DOI_ORIGINS = {"doi.org", "doi.org:443"}
_ZENODO_ORIGINS = {"zenodo.org", "zenodo.org:443"}
_DOI_PATTERN = re.compile(r"10\.5281/zenodo\.([1-9][0-9]{0,18})")
_RECORD_PATH = re.compile(r"/records?/([1-9][0-9]{0,18})/?")
_MANIFEST_FILENAME = "openbench-manifest.json"
_MAX_METADATA_BYTES = 2 * 1024 * 1024
_MAX_MANIFEST_BYTES = 1024 * 1024
# Slow first responses commonly exceed 15s. Avoid restarting the DOI chain in that case.
_LOOKUP_TIMEOUTS = (35, 45, 60)


class _ZenodoVersionRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        source = urlsplit(req.full_url)
        target = urlsplit(newurl)
        allowed = _ZENODO_ORIGINS
        if source.netloc.lower() in _DOI_ORIGINS:
            allowed = _ZENODO_ORIGINS | _DOI_ORIGINS
        if target.scheme != "https" or target.netloc.lower() not in allowed:
            raise URLError("Zenodo version lookup redirected outside trusted HTTPS origins")
        if source.path.startswith("/api/"):
            raise URLError("The pinned Zenodo API request was redirected")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _lookup(opener: OpenerDirector, url: str, read, *, deadline: float, accept_json: bool = False):
    """Retry only the failed GET, keeping a resolved version pinned throughout lookup."""
    headers = {"User-Agent": _USER_AGENT}
    if accept_json:
        headers["Accept"] = "application/json"
    progress.info("Connecting to %s", url)
    for attempt, timeout in enumerate(_LOOKUP_TIMEOUTS):
        delay: float = attempt + 1
        try:
            request = Request(url, headers=headers)
            with _open_rate_limited(opener, request, timeout=timeout, deadline=deadline) as response:
                return read(response)
        except HTTPError as exc:
            exc.close()
            # Rate limits already have their own retry budget in _open_rate_limited.
            if attempt == len(_LOOKUP_TIMEOUTS) - 1 or exc.code not in (408, 500, 502, 503, 504):
                raise
            retry_reason = f"HTTP {exc.code}"
            if exc.headers and (exc.headers.get("Retry-After") or exc.headers.get("X-RateLimit-Reset")):
                delay = _rate_limit_delay(exc)
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            reason = exc.reason if isinstance(exc, URLError) else exc
            if attempt == len(_LOOKUP_TIMEOUTS) - 1 or not isinstance(
                reason, (TimeoutError, ConnectionError, IncompleteRead)
            ):
                raise
            retry_reason = type(reason).__name__
        _wait_to_retry(_retry_delay(delay, deadline), retry_reason)


def _resolve_record_id(opener: OpenerDirector, concept_doi: str, deadline: float) -> int:
    try:
        destination = urlsplit(
            _lookup(opener, f"https://doi.org/{concept_doi}", lambda response: response.geturl(), deadline=deadline)
        )
    except (OSError, HTTPException, ValueError) as exc:
        raise DataProcessingError(f"Could not resolve Zenodo Concept DOI {concept_doi}", original_error=exc) from exc

    match = _RECORD_PATH.fullmatch(destination.path)
    if destination.scheme != "https" or destination.netloc.lower() not in _ZENODO_ORIGINS or match is None:
        raise DataProcessingError(f"Zenodo Concept DOI {concept_doi} did not resolve to a Zenodo version record")
    return int(match[1])


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read_json(
    opener: OpenerDirector, url: str, limit: int, label: str, *, deadline: float, expected_size: int | None = None
) -> dict:
    try:
        content = _lookup(opener, url, lambda response: response.read(limit + 1), deadline=deadline, accept_json=True)
        if len(content) > limit:
            raise DataProcessingError(f"{label} exceeds the limit of {limit} bytes")
        if expected_size is not None and len(content) != expected_size:
            raise DataProcessingError(f"{label} size mismatch: expected {expected_size} bytes, received {len(content)}")
        result = json.loads(content, object_pairs_hook=_unique_object)
    except (OSError, HTTPException, ValueError, RecursionError) as exc:
        raise DataProcessingError(f"Could not read {label}", original_error=exc) from exc
    if not isinstance(result, dict):
        raise DataProcessingError(f"{label} must be a JSON object")
    return result


def _public_file_sizes(record: dict, record_id: int, concept_doi: str) -> dict[str, int]:
    if (
        type(record.get("id")) is not int
        or record["id"] != record_id
        or record.get("doi") != f"10.5281/zenodo.{record_id}"
    ):
        raise DataProcessingError(f"Zenodo metadata did not identify version record {record_id}")
    if record.get("conceptdoi") != concept_doi or record["doi"] == concept_doi:
        raise DataProcessingError(f"Zenodo record {record_id} does not belong to Concept DOI {concept_doi}")
    metadata = record.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("access_right") != "open":
        raise DataProcessingError(f"Zenodo record {record_id} must have open access")

    files = record.get("files")
    if not isinstance(files, list):
        raise DataProcessingError(f"Zenodo record {record_id} has no public file list")
    sizes: dict[str, int] = {}
    for entry in files:
        if not isinstance(entry, dict):
            raise DataProcessingError(f"Zenodo record {record_id} has invalid file metadata")
        filename = entry.get("key")
        size = entry.get("size")
        if not isinstance(filename, str) or not filename or filename in sizes or type(size) is not int or size < 0:
            raise DataProcessingError(f"Zenodo record {record_id} has invalid file metadata")
        sizes[filename] = size
    return sizes


def _manifest_variable_entries(manifest: dict, label: str) -> tuple[bool, dict[str, dict]]:
    whole_files = "files" in manifest
    if whole_files:
        if {"variables", "years", "variable"} & manifest.keys():
            raise DataProcessingError(f"{label} cannot combine files with an annual manifest")
        groups = manifest["files"]
    elif "variables" in manifest:
        if "years" in manifest or "variable" in manifest:
            raise DataProcessingError(f"{label} cannot combine variables with variable and years")
        groups = manifest["variables"]
    else:
        variable = manifest.get("variable")
        if not isinstance(variable, str) or not variable.strip():
            raise DataProcessingError(f"{label} must name an evaluation variable")
        groups = {variable: manifest.get("years")}
    if not isinstance(groups, dict) or not groups:
        raise DataProcessingError(f"{label} must contain file entries for at least one variable")
    for variable, entries in groups.items():
        if not isinstance(variable, str) or not variable.strip() or not isinstance(entries, dict) or not entries:
            raise DataProcessingError(f"{label} requires a non-empty file entry or years object for each variable")
    return whole_files, groups


def _manifest_dataset_entries(manifest: dict, label: str) -> dict[str, tuple[bool, dict[str, dict]]]:
    from openbench.config.loader import ConfigError, _validate_path_safe_source_name

    shared = "datasets" in manifest
    if shared:
        if set(manifest) != {"datasets"}:
            raise DataProcessingError(f"{label} cannot combine datasets with another manifest layout")
        datasets = manifest["datasets"]
        if not isinstance(datasets, dict) or not datasets:
            raise DataProcessingError(f"{label}.datasets must be a non-empty mapping")
    else:
        dataset = manifest.get("dataset")
        if not isinstance(dataset, str):
            raise DataProcessingError(f"{label} must name a dataset")
        datasets = {dataset: manifest}

    result: dict[str, tuple[bool, dict[str, dict]]] = {}
    for dataset, group in datasets.items():
        if not isinstance(dataset, str):
            raise DataProcessingError(f"{label}.datasets keys must be dataset names")
        try:
            _validate_path_safe_source_name(dataset, f"{label}.dataset")
        except ConfigError as exc:
            raise DataProcessingError(str(exc)) from exc
        dataset_label = f"{label}.datasets.{dataset}" if shared else label
        if shared and (not isinstance(group, dict) or set(group) != {"files"}):
            raise DataProcessingError(f"{dataset_label} must contain a files mapping")
        result[dataset] = _manifest_variable_entries(group, dataset_label)
    return result


def _validate_whole_period_entry(entry, record_id: int, label: str) -> tuple[ZenodoFile, tuple[int, int]]:
    from openbench.config.loader import ConfigError, _validate_years, _validate_zenodo_file

    try:
        fields = {"filename", "size", "sha256", "coverage"}
        if not isinstance(entry, dict) or not fields <= entry.keys() <= fields | {"parts", "archive"}:
            raise ConfigError(f"{label} requires filename, size, sha256 and coverage")
        file = _validate_zenodo_file(entry, record_id, label)
        coverage = entry["coverage"]
        _validate_years(coverage, f"{label}.coverage")
        start, end = coverage
        if not 1000 <= start <= end <= 9999:
            raise ConfigError(f"{label}.coverage must use four-digit years")
    except ConfigError as exc:
        raise DataProcessingError(str(exc)) from exc
    return file, (start, end)


def resolve_zenodo_manifest(concept_doi: str) -> tuple[int, dict]:
    """Return the latest version's ID and manifest after checking its public file list."""
    from openbench.config.loader import ConfigError, _validate_zenodo_years

    if not isinstance(concept_doi, str) or _DOI_PATTERN.fullmatch(concept_doi) is None:
        raise DataProcessingError("Expected a canonical Zenodo Concept DOI such as 10.5281/zenodo.123456")

    opener = build_opener(_ZenodoVersionRedirect())
    deadline = _retry_deadline()
    record_id = _resolve_record_id(opener, concept_doi, deadline)
    record_url = f"https://zenodo.org/api/records/{record_id}"
    record = _read_json(
        opener, record_url, _MAX_METADATA_BYTES, f"metadata for Zenodo record {record_id}", deadline=deadline
    )
    sizes = _public_file_sizes(record, record_id, concept_doi)
    manifest_size = sizes.get(_MANIFEST_FILENAME)
    if manifest_size is None:
        raise DataProcessingError(f"Zenodo record {record_id} does not contain {_MANIFEST_FILENAME}")
    label = f"{_MANIFEST_FILENAME} in Zenodo record {record_id}"
    if manifest_size == 0 or manifest_size > _MAX_MANIFEST_BYTES:
        raise DataProcessingError(f"{label} must be between 1 and {_MAX_MANIFEST_BYTES} bytes")
    manifest_url = f"{record_url}/files/{_MANIFEST_FILENAME}/content"
    manifest = _read_json(opener, manifest_url, manifest_size, label, deadline=deadline, expected_size=manifest_size)

    multi_dataset = "datasets" in manifest
    for dataset, (whole_files, groups) in _manifest_dataset_entries(manifest, label).items():
        dataset_label = f"{label}.datasets.{dataset}" if multi_dataset else label
        for variable, group in groups.items():
            if whole_files:
                file, _ = _validate_whole_period_entry(group, record_id, f"{dataset_label}.files.{variable}")
                entries = {variable: file}
            else:
                try:
                    years = _validate_zenodo_years(group, record_id, f"{dataset_label}.{variable}")
                except ConfigError as exc:
                    raise DataProcessingError(str(exc)) from exc
                entries = {f"{str(year)!r} ({variable})": file for year, file in years.items()}
            for name, file in entries.items():
                if file.parts:
                    for part in file.parts:
                        if sizes.get(part.filename) != part.size:
                            raise DataProcessingError(
                                f"{dataset_label} references a missing part or mismatched file size for {part.filename}"
                            )
                elif sizes.get((file.archive or file).filename) != (file.archive or file).size:
                    raise DataProcessingError(
                        f"{dataset_label} references a missing file or mismatched file size for {name}"
                    )
    return record_id, manifest
