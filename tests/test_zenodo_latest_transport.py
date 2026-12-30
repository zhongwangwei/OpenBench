import io
import json
from unittest.mock import Mock
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest

from openbench.data import zenodo, zenodo_latest
from openbench.util.exceptions import DataProcessingError

CONCEPT_DOI = "10.5281/zenodo.24829172"
RECORD_ID = 24829173
DOI_URL = f"https://doi.org/{CONCEPT_DOI}"
RECORD_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
MANIFEST_URL = f"{RECORD_URL}/files/openbench-manifest.json/content"


class Response(io.BytesIO):
    def __init__(self, content, url):
        super().__init__(content)
        self.url = url

    def geturl(self):
        return self.url


@pytest.fixture
def zenodo_service(monkeypatch):
    manifest = {
        "dataset": "ERA5LAND",
        "variable": "Net_SW_Radiation",
        "years": {"2026": {"filename": "ssr_2026.nc", "size": 1234, "sha256": "a" * 64}},
    }
    record = {
        "id": RECORD_ID,
        "doi": f"10.5281/zenodo.{RECORD_ID}",
        "conceptdoi": CONCEPT_DOI,
        "metadata": {"access_right": "open"},
        "files": [
            {"key": "openbench-manifest.json", "size": len(json.dumps(manifest).encode())},
            {"key": "ssr_2026.nc", "size": 1234},
        ],
    }

    def open_url(request, *, timeout):
        if request.full_url == DOI_URL:
            return Response(b"", f"https://zenodo.org/records/{RECORD_ID}")
        contents = {RECORD_URL: record, MANIFEST_URL: manifest}
        return Response(json.dumps(contents[request.full_url]).encode(), request.full_url)

    opener = Mock()
    opener.open.side_effect = open_url
    monkeypatch.setattr(zenodo_latest, "build_opener", lambda _: opener)
    return record, manifest, opener


def test_resolves_public_concept_to_pinned_file_manifest(zenodo_service, caplog):
    _, manifest, opener = zenodo_service
    caplog.set_level("INFO", logger="openbench.zenodo")

    assert zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI) == (RECORD_ID, manifest)

    requests = [call.args[0] for call in opener.open.call_args_list]
    assert [request.full_url for request in requests] == [DOI_URL, RECORD_URL, MANIFEST_URL]
    assert all(not request.has_header("Authorization") for request in requests)
    for url in (DOI_URL, RECORD_URL, MANIFEST_URL):
        assert f"Connecting to {url}" in caplog.text


@pytest.mark.parametrize("invalid", [None, "missing", "size", "total", "unexpected-key"])
@pytest.mark.parametrize("layout", ["annual", "whole", "shared"])
def test_matches_split_file_against_all_public_objects(zenodo_service, invalid, layout):
    record, manifest, _ = zenodo_service
    year = manifest["years"]["2026"]
    year["parts"] = [{"size": 600, "sha256": "b" * 64}, {"size": 634, "sha256": "c" * 64}]
    if invalid == "total":
        year["size"] += 1
    if invalid == "unexpected-key":
        year["parts"][0]["filename"] = "stray.bin"
    if layout != "annual":
        dataset = manifest.pop("dataset")
        variable = manifest.pop("variable")
        manifest.pop("years")
        group = {"files": {variable: {**year, "coverage": [2000, 2026]}}}
        if layout == "shared":
            manifest["datasets"] = {dataset: group}
        else:
            manifest.update(dataset=dataset, **group)
    record["files"][0]["size"] = len(json.dumps(manifest).encode())
    record["files"][1:] = [
        {"key": "ssr_2026.nc.part01", "size": 600},
        {"key": "ssr_2026.nc.part02", "size": 635 if invalid == "size" else 634},
    ]
    if invalid == "missing":
        record["files"].pop()
    if invalid:
        with pytest.raises(DataProcessingError, match="part"):
            zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)
    else:
        assert zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI) == (RECORD_ID, manifest)


@pytest.mark.parametrize("limited_url", [DOI_URL, MANIFEST_URL])
def test_waits_when_zenodo_limits_manifest_lookup(zenodo_service, monkeypatch, limited_url):
    _, manifest, opener = zenodo_service
    open_url = opener.open.side_effect
    waits = []
    monkeypatch.setattr(zenodo.time, "sleep", waits.append)

    def open_then_retry(request, *, timeout):
        if request.full_url == limited_url and not waits:
            raise HTTPError(limited_url, 429, "Too many requests", {"Retry-After": "11"}, None)
        return open_url(request, timeout=timeout)

    opener.open.side_effect = open_then_retry

    assert zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI) == (RECORD_ID, manifest)
    assert waits == [11]
    assert opener.open.call_count == 4


@pytest.mark.parametrize("url", [DOI_URL, RECORD_URL, MANIFEST_URL])
def test_retries_slow_lookups_without_reselecting_the_version(zenodo_service, monkeypatch, url):
    _, manifest, opener = zenodo_service
    open_url = opener.open.side_effect
    waits, timeouts = [], []
    monkeypatch.setattr(zenodo.time, "sleep", waits.append)

    def slow(request, *, timeout):
        if request.full_url == url:
            timeouts.append(timeout)
            if len(timeouts) == 1:
                raise URLError(TimeoutError("timed out"))
            if len(timeouts) == 2:
                raise HTTPError(url, 504, "gateway timeout", {}, None)
        return open_url(request, timeout=timeout)

    opener.open.side_effect = slow
    assert zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI) == (RECORD_ID, manifest)
    assert waits == [1, 2]
    assert timeouts == [35, 45, 60]
    urls = [call.args[0].full_url for call in opener.open.call_args_list]
    assert urls == [step for step in (DOI_URL, RECORD_URL, MANIFEST_URL) for _ in range(3 if step == url else 1)]


def test_manifest_read_timeout_discards_partial_payload(zenodo_service, monkeypatch):
    _, manifest, opener = zenodo_service
    open_url = opener.open.side_effect
    failed = Response(b"{", MANIFEST_URL)
    failed.read = Mock(side_effect=TimeoutError("slow response"))
    monkeypatch.setattr(zenodo.time, "sleep", lambda _: None)

    def slow_body(request, *, timeout):
        if request.full_url == MANIFEST_URL and not failed.closed:
            return failed
        return open_url(request, timeout=timeout)

    opener.open.side_effect = slow_body
    assert zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI) == (RECORD_ID, manifest)
    assert failed.closed and opener.open.call_count == 4


@pytest.mark.parametrize(("status", "attempts"), [(403, 1), (404, 1), (429, 3), (503, 3)])
def test_lookup_stops_after_bounded_transient_failures(zenodo_service, monkeypatch, status, attempts):
    _, _, opener = zenodo_service
    waits = []
    monkeypatch.setattr(zenodo.time, "sleep", waits.append)
    opener.open.side_effect = HTTPError(DOI_URL, status, "unavailable", {"Retry-After": "11"}, None)
    with pytest.raises(DataProcessingError, match="Could not resolve Zenodo Concept DOI"):
        zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)
    assert opener.open.call_count == attempts
    assert waits == [11] * (attempts - 1)


@pytest.mark.parametrize("bad_size", [False, True])
def test_checks_all_variables_of_a_shared_annual_manifest(zenodo_service, bad_size):
    record, manifest, _ = zenodo_service
    manifest["variables"] = {
        manifest.pop("variable"): manifest.pop("years"),
        "Precipitation": {"2026": {"filename": "rain_2026.nc", "size": 7, "sha256": "b" * 64}},
    }
    record["files"][0]["size"] = len(json.dumps(manifest).encode())
    record["files"].append({"key": "rain_2026.nc", "size": 8 if bad_size else 7})

    if bad_size:
        with pytest.raises(DataProcessingError, match="mismatched file size.*Precipitation"):
            zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)
    else:
        assert zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI) == (RECORD_ID, manifest)


@pytest.mark.parametrize("invalid", ["missing", "mixed", None])
def test_verifies_whole_period_manifest_files(zenodo_service, invalid):
    record, manifest, _ = zenodo_service
    entry = next(iter(manifest["years"].values()))
    manifest["files"] = {"Net_SW_Radiation": {**entry, "coverage": [2000, 2026]}}
    if invalid != "mixed":
        manifest.pop("variable")
        manifest.pop("years")
    if invalid == "missing":
        manifest["files"]["Precipitation"] = {**entry, "filename": "precipitation.nc", "coverage": [2000, 2026]}
    record["files"][0]["size"] = len(json.dumps(manifest).encode())

    if invalid == "missing":
        with pytest.raises(DataProcessingError, match="missing file.*Precipitation"):
            zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)
    elif invalid == "mixed":
        with pytest.raises(DataProcessingError, match="cannot combine files with an annual manifest"):
            zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)
    else:
        assert zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI) == (RECORD_ID, manifest)


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        (None, None),
        ("mixed", "cannot combine datasets"),
        ("empty", "datasets must be a non-empty mapping"),
        ("bad-dataset", "must be a path-safe source name"),
        ("annual", "must contain a files mapping"),
        ("wrong-size", "Model_B.*mismatched file size"),
        ("wrong-digest", "Model_B.*sha256"),
        ("wrong-coverage", "Model_B.*four-digit years"),
    ],
)
def test_validates_every_dataset_in_a_whole_period_manifest(zenodo_service, invalid, message):
    record, manifest, opener = zenodo_service
    entry = {**manifest["years"]["2026"], "coverage": [2000, 2026]}
    datasets = {
        "Model_A": {"files": {"Net_SW_Radiation": entry}},
        "Model_B": {"files": {"Net_SW_Radiation": {**entry, "filename": "model_b.nc"}}},
    }
    manifest.clear()
    manifest["datasets"] = datasets
    record["files"].append({"key": "model_b.nc", "size": entry["size"]})
    if invalid == "mixed":
        manifest["dataset"] = "Model_A"
    elif invalid == "empty":
        datasets.clear()
    elif invalid == "bad-dataset":
        datasets["../Model_B"] = datasets.pop("Model_B")
    elif invalid == "annual":
        datasets["Model_B"] = {"variable": "Net_SW_Radiation", "years": {"2026": entry}}
    elif invalid == "wrong-size":
        datasets["Model_B"]["files"]["Net_SW_Radiation"]["size"] += 1
    elif invalid == "wrong-digest":
        datasets["Model_B"]["files"]["Net_SW_Radiation"]["sha256"] = "wrong"
    elif invalid == "wrong-coverage":
        datasets["Model_B"]["files"]["Net_SW_Radiation"]["coverage"] = [200, 2026]
    record["files"][0]["size"] = len(json.dumps(manifest).encode())

    if message:
        with pytest.raises(DataProcessingError, match=message):
            zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)
    else:
        assert zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI) == (RECORD_ID, manifest)
    assert [call.args[0].full_url for call in opener.open.call_args_list] == [DOI_URL, RECORD_URL, MANIFEST_URL]


def test_allows_the_official_doi_redirect_chain():
    redirect = zenodo_latest._ZenodoVersionRedirect()
    zenodo_doi = f"https://zenodo.org/doi/{CONCEPT_DOI}"
    record_url = f"https://zenodo.org/records/{RECORD_ID}"

    first = redirect.redirect_request(Request(DOI_URL), None, 302, "Found", {}, zenodo_doi)
    final = redirect.redirect_request(first, None, 302, "Found", {}, record_url)

    assert final.full_url == record_url


@pytest.mark.parametrize(
    ("source", "destination"),
    [
        (DOI_URL, "http://zenodo.org/records/1"),
        (DOI_URL, "https://zenodo.org.example/records/1"),
        (DOI_URL, "https://user@zenodo.org/records/1"),
        (DOI_URL, "https://zenodo.org:8443/records/1"),
        ("https://zenodo.org/doi/example", DOI_URL),
        (RECORD_URL, "https://zenodo.org/api/records/999"),
    ],
)
def test_rejects_redirects_outside_the_allowed_request_flow(source, destination):
    redirect = zenodo_latest._ZenodoVersionRedirect()

    with pytest.raises(URLError, match="redirect"):
        redirect.redirect_request(Request(source), None, 302, "Found", {}, destination)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"id": 1}, "did not identify version record"),
        ({"conceptdoi": "10.5281/zenodo.1"}, "does not belong to Concept DOI"),
        ({"metadata": {"access_right": "restricted"}}, "must have open access"),
        ({"files": []}, "does not contain openbench-manifest.json"),
    ],
)
def test_rejects_invalid_public_record(zenodo_service, changes, message):
    record, _, opener = zenodo_service
    record.update(changes)

    with pytest.raises(DataProcessingError, match=message):
        zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)
    assert opener.open.call_count == 2


@pytest.mark.parametrize(("field", "value"), [("filename", "absent.nc"), ("size", 4321), ("size", True)])
def test_requires_year_entries_to_match_the_public_files(zenodo_service, field, value):
    record, manifest, _ = zenodo_service
    manifest["years"]["2026"][field] = value
    record["files"][0]["size"] = len(json.dumps(manifest).encode())

    message = "size must be a positive integer" if value is True else "missing file or mismatched file size for '2026'"
    with pytest.raises(DataProcessingError, match=message):
        zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)


def test_caps_public_metadata_response(zenodo_service, monkeypatch):
    _, _, opener = zenodo_service
    monkeypatch.setattr(zenodo_latest, "_MAX_METADATA_BYTES", 32)

    with pytest.raises(DataProcessingError, match="metadata.*exceeds the limit of 32 bytes"):
        zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)
    assert opener.open.call_count == 2


def test_rejects_oversize_manifest_before_fetching_it(zenodo_service, monkeypatch):
    _, _, opener = zenodo_service
    monkeypatch.setattr(zenodo_latest, "_MAX_MANIFEST_BYTES", 32)

    with pytest.raises(DataProcessingError, match="openbench-manifest.json.*between 1 and 32 bytes"):
        zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)
    assert opener.open.call_count == 2


@pytest.mark.parametrize(("delta", "message"), [(-1, "exceeds the limit"), (1, "size mismatch")])
def test_requires_manifest_response_size_to_match_record(zenodo_service, delta, message):
    record, _, _ = zenodo_service
    record["files"][0]["size"] += delta

    with pytest.raises(DataProcessingError, match=message):
        zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)


def test_wraps_network_errors_with_doi_context(zenodo_service):
    _, _, opener = zenodo_service
    opener.open.side_effect = URLError("network unavailable")

    with pytest.raises(DataProcessingError, match="Could not resolve Zenodo Concept DOI .*24829172"):
        zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)


@pytest.mark.parametrize("layout", ["annual", "variables", "files"])
@pytest.mark.parametrize(
    "field,bad_value,message",
    [
        ("filename", "../unsafe.nc", "filename"),
        ("filename", "CON.nc", "path-safe"),
        ("sha256", "bad", "sha256"),
        ("url", "https://example.org", "requires filename"),
    ],
)
def test_validates_unsplit_manifest_entries_before_returning(zenodo_service, layout, field, bad_value, message):
    record, manifest, _ = zenodo_service
    entry = manifest["years"]["2026"]
    entry[field] = bad_value
    record["files"][1]["key"] = entry["filename"]
    if layout == "variables":
        manifest["variables"] = {manifest.pop("variable"): manifest.pop("years")}
    elif layout == "files":
        manifest.pop("years")
        manifest["files"] = {manifest.pop("variable"): {**entry, "coverage": [2000, 2026]}}
    record["files"][0]["size"] = len(json.dumps(manifest).encode())
    with pytest.raises(DataProcessingError, match=message):
        zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)


@pytest.mark.parametrize(
    "kind,message",
    [
        ("coverage", "coverage"),
        ("year", "four-digit years"),
        ("duplicate", "duplicate filename"),
        ("dataset", "path-safe"),
        ("missing", "dataset"),
    ],
)
def test_validates_manifest_mapping_before_returning(zenodo_service, kind, message):
    record, manifest, _ = zenodo_service
    if kind == "coverage":
        entry = manifest.pop("years")["2026"]
        manifest["files"] = {manifest.pop("variable"): {**entry, "coverage": [2026, 2000]}}
    elif kind == "year":
        manifest["years"]["26"] = manifest["years"].pop("2026")
    elif kind == "duplicate":
        manifest["years"]["2025"] = manifest["years"]["2026"]
    elif kind == "missing":
        manifest.pop("dataset")
    else:
        manifest["dataset"] = "../unsafe"
    record["files"][0]["size"] = len(json.dumps(manifest).encode())
    with pytest.raises(DataProcessingError, match=message):
        zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)


def test_combined_retry_budget_spans_record_lookup_and_manifest(zenodo_service, monkeypatch):
    _, _, opener = zenodo_service
    open_url = opener.open.side_effect
    waits = []
    monkeypatch.setattr(zenodo.time, "monotonic", lambda: sum(waits))
    monkeypatch.setattr(zenodo.time, "sleep", waits.append)

    def busy(request, *, timeout):
        if request.full_url == RECORD_URL and not waits:
            raise HTTPError(RECORD_URL, 429, "busy", {"Retry-After": "180"}, None)
        if request.full_url == MANIFEST_URL:
            raise HTTPError(MANIFEST_URL, 503, "busy", {"Retry-After": "150"}, None)
        return open_url(request, timeout=timeout)

    opener.open.side_effect = busy
    with pytest.raises(DataProcessingError, match="retry budget.*[Rr]etry"):
        zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)
    assert waits == [180]
    assert [call.args[0].full_url for call in opener.open.call_args_list] == [
        DOI_URL,
        RECORD_URL,
        RECORD_URL,
        MANIFEST_URL,
    ]


def test_doi_lookup_cannot_start_another_request_after_deadline(zenodo_service, monkeypatch):
    _, _, opener = zenodo_service
    elapsed = [0]
    monkeypatch.setattr(zenodo.time, "monotonic", lambda: elapsed[0])
    open_url = opener.open.side_effect

    def slow(request, *, timeout):
        elapsed[0] += 301
        return open_url(request, timeout=timeout)

    opener.open.side_effect = slow
    with pytest.raises(DataProcessingError, match="retry budget"):
        zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)
    assert opener.open.call_count == 1


def test_ambiguous_json_year_keys_cannot_overwrite_an_earlier_file(zenodo_service):
    record, manifest, opener = zenodo_service
    raw = json.dumps(manifest).replace('"2026":', '"2026": {}, "2026":').encode()
    record["files"][0]["size"] = len(raw)
    open_url = opener.open.side_effect

    def duplicate(request, *, timeout):
        if request.full_url == MANIFEST_URL:
            return Response(raw, MANIFEST_URL)
        return open_url(request, timeout=timeout)

    opener.open.side_effect = duplicate
    with pytest.raises(DataProcessingError, match="duplicate JSON key.*2026"):
        zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)


@pytest.mark.parametrize("fault", [None, "path", "size", "parts", "checksum"])
def test_matches_whole_period_zip_object(zenodo_service, fault):
    record, manifest, _ = zenodo_service
    file = manifest.pop("years")["2026"]
    manifest["files"] = {manifest.pop("variable"): file}
    archive = {"filename": "bundle.zip", "size": 842, "sha256": "c" * 64}
    file.update(coverage=[2026, 2026], archive=archive)
    record["files"][1] = {"key": "bundle.zip", "size": 842}
    if fault == "path":
        archive["filename"] = "../bundle.zip"
    elif fault == "size":
        archive["size"] = 843
    elif fault == "parts":
        file["parts"] = []
    elif fault == "checksum":
        archive["sha256"] = "x" * 64
    record["files"][0]["size"] = len(json.dumps(manifest).encode())
    if fault:
        with pytest.raises(DataProcessingError, match="archive|mismatched file size"):
            zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI)
    else:
        assert zenodo_latest.resolve_zenodo_manifest(CONCEPT_DOI) == (RECORD_ID, manifest)
