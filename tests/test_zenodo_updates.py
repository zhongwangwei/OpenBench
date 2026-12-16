"""Auto mode must preserve existing files and distinguish variables in shared archives."""

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from openbench.config.adapter import effective_reference_layout
from openbench.config.resolver import resolve_all_references
from openbench.config.zenodo import (
    download_configured_references,
    prepare_zenodo,
    zenodo_run_metadata,
)
from openbench.data import zenodo, zenodo_latest
from openbench.data.registry.manager import get_registry
from openbench.util.exceptions import DataProcessingError
from tests.test_zenodo_provenance import CLARA, MOISTURE, NET, _no_network, _project, _write_manifest
from tests.test_zenodo_shared_receipts import TEMP, TEMP_MAX, TEMP_MIN
from tests.zenodo_samples import netcdf_bytes

TEMP_FILE = "Urban_TEMP_Zhang_2003-2020.nc"


def _entry(filename, body):
    return {"filename": filename, "sha256": sha256(body).hexdigest(), "size": len(body)}


def _published(monkeypatch, end=2020):
    body = netcdf_bytes(2003, 2017, 2019, 2020, end) if end > 2020 else netcdf_bytes(2003, 2017, 2019, 2020)
    file = _entry(TEMP_FILE, body)
    manifest = {
        "dataset": TEMP,
        "files": {
            TEMP_MAX: {**file, "coverage": [2003, end]},
            TEMP_MIN: {**file, "coverage": [2003, 2019]},
        },
    }
    calls = []
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: calls.append(doi) or (end, manifest))
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(body)))
    return calls


def _offline(monkeypatch):
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    monkeypatch.setattr(zenodo, "build_opener", _no_network)


@pytest.mark.parametrize("variables", [[TEMP_MAX, TEMP_MIN], [TEMP_MIN, TEMP_MAX], [TEMP_MIN]])
def test_shared_archive_keeps_variable_coverage_even_when_reopened_offline(tmp_path, monkeypatch, variables):
    calls = _published(monkeypatch)
    original = prepare_zenodo(_project(tmp_path, TEMP, variables, [2017, 2017]))
    download_configured_references(original)
    _write_manifest(original)
    assert len(calls) == 1
    _offline(monkeypatch)
    for variable, end in ((TEMP_MAX, 2020), (TEMP_MIN, 2019)):
        for resume in (False, True):
            cfg = _project(tmp_path, TEMP, [variable], [2020, 2020])
            selected = prepare_zenodo(cfg, resume=resume)
            assert zenodo_run_metadata(selected)[TEMP][variable]["file"]["coverage"] == [2003, end]
            if end == 2020:
                download_configured_references(selected)
            else:
                with pytest.raises(DataProcessingError, match="covers only 2003"):
                    download_configured_references(selected)


def test_old_filename_only_receipt_keeps_hash_checks(tmp_path, monkeypatch):
    _published(monkeypatch)
    cfg = _project(tmp_path, TEMP, [TEMP_MAX], [2017, 2017])
    selected = prepare_zenodo(cfg)
    download_configured_references(selected)
    path = next((tmp_path / "ref").rglob(".openbench-zenodo-*.json"))
    entry = zenodo_run_metadata(selected)[TEMP][TEMP_MAX]
    entry.pop("shared_coverage", None)
    entry["manifest_dataset"] = TEMP
    key = sha256(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    path.write_text(json.dumps({"dataset": TEMP, "installed": {TEMP_FILE: key}, "versions": {key: entry}}))
    _offline(monkeypatch)
    download_configured_references(prepare_zenodo(cfg))
    path.with_name(TEMP_FILE).write_bytes(b"tampered")
    with pytest.raises(DataProcessingError, match="differs from Zenodo"):
        download_configured_references(prepare_zenodo(cfg))


def test_fresh_run_notifies_of_longer_whole_record_without_overwriting(tmp_path, monkeypatch, caplog):
    _published(monkeypatch)
    selected = prepare_zenodo(_project(tmp_path, TEMP, [TEMP_MAX], [2017, 2017]))
    download_configured_references(selected)
    original = _write_manifest(selected)
    path = next((tmp_path / "ref").rglob(TEMP_FILE))
    body = path.read_bytes()
    newer = _published(monkeypatch, 2021)
    monkeypatch.setattr(zenodo, "build_opener", _no_network)
    cfg = _project(tmp_path, TEMP, [TEMP_MAX], [2017, 2021])
    assert zenodo_run_metadata(prepare_zenodo(cfg, resume=True)) == original
    assert not newer
    updated = prepare_zenodo(cfg)
    assert len(newer) == 1
    assert "2021" in caplog.text and "separate reference directory" in caplog.text
    assert zenodo_run_metadata(updated) == original
    download_configured_references(updated)
    assert path.read_bytes() == body
    cfg.project.time_alignment = "strict"
    with pytest.raises(DataProcessingError, match="separate reference directory"):
        download_configured_references(prepare_zenodo(cfg))


def test_early_start_with_local_intersection_does_not_need_zenodo(tmp_path, monkeypatch):
    cfg = _project(tmp_path, "SMAP_L4_Soil_LowRes", [MOISTURE], [2015, 2020])
    directory = tmp_path / "ref/Water/Surface_Soil_Moisture/SMAP_L4_Soil"
    directory.mkdir(parents=True)
    for year in range(2016, 2021):
        (directory / f"SMAP_L4_sm_surface_{year}.nc").write_bytes(netcdf_bytes(year))
    _offline(monkeypatch)
    assert not zenodo_run_metadata(prepare_zenodo(cfg))


@pytest.mark.parametrize("whole", [True, False])
def test_optional_extension_offline_only_when_local_intersection_is_complete(tmp_path, monkeypatch, whole, caplog):
    if whole:
        _published(monkeypatch)
        selected = prepare_zenodo(_project(tmp_path, TEMP, [TEMP_MAX], [2017, 2017]))
        download_configured_references(selected)
        cfg = _project(tmp_path, TEMP, [TEMP_MAX], [2017, 2021])
    else:
        cfg = _project(tmp_path, CLARA, [NET], [2024, 2025])
        (ref,) = resolve_all_references(cfg, get_registry(), strict=True)
        folder = Path(effective_reference_layout(cfg, ref)[3])
        folder.mkdir(parents=True)
        (folder / "Rnmm2024.nc").write_bytes(netcdf_bytes(2024))

    def unavailable(doi):
        raise DataProcessingError("offline", original_error=TimeoutError("no connection"))

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", unavailable)
    download_configured_references(prepare_zenodo(cfg))
    assert "offline" in caplog.text
    cfg.project.time_alignment = "strict"
    with pytest.raises(DataProcessingError):
        download_configured_references(prepare_zenodo(cfg))
    if not whole:
        cfg.project.time_alignment = "intersection"
        (folder / "Rnmm2024.nc").unlink()
        with pytest.raises(DataProcessingError, match="offline"):
            prepare_zenodo(cfg)


def test_invalid_year_never_published_to_the_reference_directory(tmp_path, monkeypatch):
    cfg = _project(tmp_path, CLARA, [NET], [2020, 2020])
    body = netcdf_bytes(2019)
    manifest = {"dataset": CLARA, "variable": NET, "years": {"2020": _entry("Rnmm2020.nc", body)}}
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: (123, manifest))
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(body)))
    with pytest.raises(DataProcessingError, match="2020"):
        download_configured_references(prepare_zenodo(cfg))
    assert not list((tmp_path / "ref").rglob("*.nc"))
    assert not list((tmp_path / "ref").rglob(".openbench-zenodo-*"))


def test_unpublished_sibling_cannot_inherit_or_bypass_managed_file(tmp_path, monkeypatch):
    payload = netcdf_bytes(2003, 2017, 2020)
    file = {**_entry(TEMP_FILE, payload), "coverage": [2003, 2020]}
    manifest = {"dataset": TEMP, "files": {TEMP_MAX: file}}
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: (123, manifest))
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(payload)))
    download_configured_references(prepare_zenodo(_project(tmp_path, TEMP, [TEMP_MAX], [2017, 2017])))
    _offline(monkeypatch)
    path = next((tmp_path / "ref").rglob(TEMP_FILE))
    path.write_bytes(b"x" * len(payload))
    with pytest.raises(DataProcessingError, match="no binding|not published"):
        download_configured_references(prepare_zenodo(_project(tmp_path, TEMP, [TEMP_MIN], [2017, 2017])))


@pytest.mark.parametrize("failure", ["forbidden", "redirect", "certificate"])
def test_optional_lookup_only_falls_back_on_network_unavailability(tmp_path, monkeypatch, failure):
    from ssl import SSLCertVerificationError
    from urllib.error import HTTPError, URLError

    cfg = _project(tmp_path, CLARA, [NET], [2024, 2025])
    (ref,) = resolve_all_references(cfg, get_registry(), strict=True)
    folder = Path(effective_reference_layout(cfg, ref)[3])
    folder.mkdir(parents=True)
    (folder / "Rnmm2024.nc").write_bytes(netcdf_bytes(2024))
    error = {
        "forbidden": HTTPError("https://zenodo.org", 403, "Forbidden", {}, None),
        "redirect": URLError("redirected outside trusted HTTPS origins"),
        "certificate": URLError(SSLCertVerificationError("certificate invalid")),
    }[failure]

    def unavailable(doi):
        raise DataProcessingError("cannot resolve", original_error=error)

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", unavailable)
    with pytest.raises(DataProcessingError, match="cannot resolve"):
        prepare_zenodo(cfg)


@pytest.mark.parametrize("payload", [b"not a NetCDF file", netcdf_bytes(2001)], ids=["unreadable", "wrong-year"])
def test_explicit_whole_download_requires_readable_input_in_selected_window(tmp_path, monkeypatch, payload):
    from tests.test_zenodo_provenance import SMAP

    cfg = _project(tmp_path, SMAP, [MOISTURE], [2017, 2017])
    (ref,) = resolve_all_references(cfg, get_registry(), strict=True)
    _, mapping, _, directory = effective_reference_layout(cfg, ref)
    filename = f"{mapping.prefix}{mapping.suffix or ''}.nc"
    pinned = {SMAP: {"record_id": 123, **_entry(filename, payload)}}
    cfg = _project(tmp_path, SMAP, [MOISTURE], [2017, 2017], mode=pinned)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(payload)))
    with pytest.raises(DataProcessingError, match="NetCDF|years.*2017"):
        download_configured_references(cfg)
    assert not (Path(directory) / filename).exists()


def test_newer_completed_manifest_supersedes_stale_transfer_pins(tmp_path):
    import os

    from openbench.config._zenodo_provenance import save_pending, saved_references

    cfg = _project(tmp_path, CLARA, [NET], [2020, 2020])
    folder = Path(cfg.project.output_dir) / cfg.project.name
    folder.mkdir(parents=True)
    complete = {CLARA: {NET: {"record_id": 1}}}
    interrupted = {CLARA: {NET: {"record_id": 2}}}
    manifest = folder / "run_manifest.json"
    manifest.write_text(json.dumps({"zenodo_references": complete}))
    os.utime(manifest, (100, 100))
    save_pending(cfg, interrupted, {})
    assert saved_references(cfg, resume=True) == interrupted
    assert saved_references(cfg, resume=False) == complete
    pending = folder / ".openbench-zenodo-pending.json"
    os.utime(pending, (99, 99))
    assert saved_references(cfg, resume=True) == complete


@pytest.mark.parametrize("previous", [False, True], ids=["first-run", "existing-run"])
def test_tied_timestamps_distinguish_interruption_from_completed_run(tmp_path, previous):
    import os

    from openbench.config._zenodo_provenance import save_pending, saved_references

    cfg = _project(tmp_path, CLARA, [NET], [2020, 2020])
    folder = Path(cfg.project.output_dir) / cfg.project.name
    folder.mkdir(parents=True)
    manifest = folder / "run_manifest.json"
    pending = folder / ".openbench-zenodo-pending.json"
    old = {CLARA: {NET: {"record_id": 1}}}
    interrupted = {CLARA: {NET: {"record_id": 2}}}
    complete = {CLARA: {NET: {"record_id": 3}}}
    if previous:
        manifest.write_text(json.dumps({"zenodo_references": old}))
        os.utime(manifest, (100, 100))
    save_pending(cfg, interrupted, {})
    os.utime(pending, (100, 100))
    assert saved_references(cfg, resume=True) == interrupted
    assert saved_references(cfg, resume=False) == (old if previous else {})

    # A crash just after a same-size manifest replacement leaves the original pins behind.
    manifest.write_text(json.dumps({"zenodo_references": complete}))
    os.utime(manifest, (100, 100))
    assert saved_references(cfg, resume=True) == complete
    assert saved_references(cfg, resume=False) == complete


def test_legacy_pending_still_resumes_unless_tied_with_completed_manifest(tmp_path, caplog):
    import os

    from openbench.config._zenodo_provenance import saved_references

    cfg = _project(tmp_path, CLARA, [NET], [2020, 2020])
    folder = Path(cfg.project.output_dir) / cfg.project.name
    folder.mkdir(parents=True)
    manifest = folder / "run_manifest.json"
    pending = folder / ".openbench-zenodo-pending.json"
    complete = {CLARA: {NET: {"record_id": 1}}}
    interrupted = {CLARA: {NET: {"record_id": 2}}}
    pending.write_text(json.dumps({"project": str(folder.resolve()), "zenodo_references": interrupted}))
    os.utime(pending, (100, 100))
    assert saved_references(cfg, resume=True) == interrupted
    manifest.write_text(json.dumps({"zenodo_references": complete}))
    os.utime(manifest, (99, 99))
    assert saved_references(cfg, resume=True) == interrupted
    os.utime(manifest, (100, 100))
    assert saved_references(cfg, resume=True) == complete
    assert "same timestamp" in caplog.text
    assert pending.is_file()


def test_native_whole_extension_checks_availability_without_claiming_ownership(tmp_path, monkeypatch, caplog):
    cfg = _project(tmp_path, TEMP, [TEMP_MAX], [2017, 2021])
    (ref,) = resolve_all_references(cfg, get_registry(), strict=True)
    folder = Path(effective_reference_layout(cfg, ref)[3])
    folder.mkdir(parents=True)
    path = folder / TEMP_FILE
    body = netcdf_bytes(2003, 2017, 2020)
    path.write_bytes(body)
    calls = _published(monkeypatch, 2021)
    monkeypatch.setattr(zenodo, "build_opener", _no_network)
    selected = prepare_zenodo(cfg)
    download_configured_references(selected)
    assert len(calls) == 1
    assert "separate reference directory" in caplog.text
    assert path.read_bytes() == body
    assert not zenodo_run_metadata(selected)
    assert not list(folder.glob(".openbench-zenodo-*"))
    calls.clear()
    path.write_bytes(netcdf_bytes(2003, 2017, 2020, 2021))
    assert not zenodo_run_metadata(prepare_zenodo(cfg))
    assert not calls


def test_filename_only_shared_receipt_recovers_binding_from_matching_completed_run(tmp_path, monkeypatch):
    _published(monkeypatch)
    cfg = _project(tmp_path, TEMP, [TEMP_MAX, TEMP_MIN], [2017, 2017])
    selected = prepare_zenodo(cfg)
    download_configured_references(selected)
    saved = _write_manifest(selected)
    receipt = next((tmp_path / "ref").rglob(".openbench-zenodo-*.json"))
    entry = dict(saved[TEMP][TEMP_MIN], manifest_dataset=TEMP)
    entry.pop("shared_coverage", None)
    key = sha256(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    receipt.write_text(json.dumps({"dataset": TEMP, "installed": {TEMP_FILE: key}, "versions": {key: entry}}))
    _offline(monkeypatch)
    selected = prepare_zenodo(_project(tmp_path, TEMP, [TEMP_MAX], [2020, 2020]))
    assert zenodo_run_metadata(selected)[TEMP][TEMP_MAX]["file"]["coverage"] == [2003, 2020]
    download_configured_references(selected)
