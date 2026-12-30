"""An archive has its own fingerprint and cannot supply arbitrary paths."""

import hashlib
import io
from dataclasses import replace
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from openbench.config.zenodo import download_configured_references, prepare_zenodo, zenodo_run_metadata
from openbench.data import zenodo, zenodo_latest
from openbench.util.exceptions import DataProcessingError
from tests.test_snowwe_runtime import FIELD, NAME, _write
from tests.test_zenodo_provenance import _no_network, _project


def _entry(filename, payload):
    return {"filename": filename, "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def _archive(member, data, duplicate=False):
    buf = io.BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as archive:
        archive.writestr(member, data)
        archive.writestr("../escape.csv", b"unrelated")
        if duplicate:
            with pytest.warns(UserWarning, match="Duplicate"):
                archive.writestr(member, data)
    return buf.getvalue()


def test_snowwe_archive_download_and_offline_reuse(tmp_path, monkeypatch):
    root = tmp_path / "ref"
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(root))
    target = root / "Station/Water/Snow_Water_Equivalent/Daily" / f"{NAME}_dist.nc"
    sample = tmp_path / "input.nc"
    _write(sample, "published")
    payload = sample.read_bytes()
    bundle = _archive(target.name, payload)
    archive = _entry("SnowWE-0.2.0-dist.zip", bundle)
    entry = dict(_entry(target.name, payload), coverage=[2010, 2010], archive=archive)

    def resolve(doi):
        assert doi == "10.5281/zenodo.25783283"
        return 25783284, {"dataset": NAME, "files": {FIELD: entry}}

    def fetch(request, **kwargs):
        assert request.full_url.endswith("/25783284/files/SnowWE-0.2.0-dist.zip/content")
        assert not request.has_header("Authorization")
        return io.BytesIO(bundle)

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=fetch))
    for _ in range(2):
        cfg = prepare_zenodo(_project(tmp_path, NAME, [FIELD], [2010, 2010]))
        download_configured_references(cfg)
        assert target.read_bytes() == payload
        assert zenodo_run_metadata(cfg)[NAME][FIELD]["file"] == entry
        monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
        monkeypatch.setattr(zenodo, "build_opener", _no_network)
    assert not list(tmp_path.rglob("*.zip")) and not list(tmp_path.rglob("escape.csv"))


@pytest.mark.parametrize("fault", ["archive", "member", "size", "duplicate", "missing", "corrupt"])
def test_bad_zip_never_installs(tmp_path, monkeypatch, fault):
    data = b"abc"
    bundle = _archive("other.nc" if fault == "missing" else "input.nc", data, fault == "duplicate")
    if fault == "corrupt":
        bundle = b"invalid"
    entry = dict(_entry("input.nc", data), coverage=[2001, 2002], archive=_entry("bundle.zip", bundle))
    source, _ = zenodo_latest._validate_whole_period_entry(entry, 42, "test")
    if fault == "size":
        source = replace(source, size=2)
    elif fault == "archive":
        source = replace(source, archive=replace(source.archive, sha256="0" * 64))
    elif fault == "member":
        source = replace(source, sha256="0" * 64)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: io.BytesIO(bundle)))
    destination = tmp_path / "ref" / "input.nc"
    with pytest.raises(DataProcessingError, match="SHA-256|ZIP member"):
        zenodo.download_missing_file(source, destination)
    assert not list(destination.parent.iterdir())
