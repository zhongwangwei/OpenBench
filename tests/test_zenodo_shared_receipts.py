"""Physical auto-download ownership survives aliases and disjoint release updates."""

import json
from io import BytesIO
from types import SimpleNamespace

import pytest

from openbench.config.zenodo import download_configured_references, prepare_zenodo, zenodo_run_metadata
from openbench.data import zenodo, zenodo_latest
from openbench.util.exceptions import DataProcessingError
from tests.test_zenodo_provenance import CLARA, NET, PAYLOAD, _file, _no_network, _project

TEMP = "TEMP_Zhang_etal_2022_LowRes"
TEMP_MAX = "Urban_Air_Temperature_Max"
TEMP_MIN = "Urban_Air_Temperature_Min"
MSWX = "MSWX_0p25_LowRes"
ALIAS = "MSWX_LowRes"
AIR = "Surface_Air_Temperature"


@pytest.mark.parametrize(
    "original,other,var,other_var",
    [(TEMP, TEMP, TEMP_MAX, TEMP_MIN), (MSWX, ALIAS, AIR, AIR), (ALIAS, MSWX, AIR, AIR)],
)
def test_shared_file_checked_after_binding_changes(tmp_path, monkeypatch, original, other, var, other_var):
    cfg = _project(tmp_path, original, [var], [2018, 2018])
    if original == TEMP:
        filename = "Urban_TEMP_Zhang_2003-2020.nc"
        entry = {**_file(filename), "coverage": [2003, 2020]}
        manifest = {"dataset": TEMP, "files": {TEMP_MAX: entry, TEMP_MIN: entry}}
    else:
        filename = "Temp_2018.nc"
        manifest = {"dataset": MSWX, "variable": AIR, "years": {"2018": _file(filename)}}
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: (123, manifest))
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(PAYLOAD)))
    download_configured_references(prepare_zenodo(cfg))
    target = next((tmp_path / "ref").rglob(filename))
    target.write_bytes(b"x" * len(PAYLOAD))
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    monkeypatch.setattr(zenodo, "build_opener", _no_network)
    cfg = _project(tmp_path, other, [other_var], [2018, 2018])
    with pytest.raises(DataProcessingError, match="differs from Zenodo record 123"):
        download_configured_references(prepare_zenodo(cfg))


def test_independent_years_keep_their_own_release(tmp_path, monkeypatch):
    versions = iter((101, 102))

    def resolve(doi):
        record = next(versions)
        years = {"2020": _file("Rnmm2020.nc")}
        if record == 102:
            years["2020"]["sha256"] = "a" * 64
            years["2021"] = _file("Rnmm2021.nc")
        return record, {"dataset": CLARA, "variable": NET, "years": years}

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(PAYLOAD)))
    for year in (2020, 2021):
        download_configured_references(prepare_zenodo(_project(tmp_path, CLARA, [NET], [year, year])))
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    for year, expected in ((2020, 101), (2021, 102)):
        selected = prepare_zenodo(_project(tmp_path, CLARA, [NET], [year, year]))
        assert zenodo_run_metadata(selected)[CLARA][NET]["record_id"] == expected
        download_configured_references(selected)
    with pytest.raises(DataProcessingError, match="different Zenodo versions"):
        prepare_zenodo(_project(tmp_path, CLARA, [NET], [2020, 2021]))


def test_managed_annual_file_must_match_its_source_filename(tmp_path, monkeypatch):
    cfg = _project(tmp_path, CLARA, [NET], [2020, 2020])
    manifest = {"dataset": CLARA, "variable": NET, "years": {"2020": _file("Rnmm2020.nc")}}
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: (101, manifest))
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(PAYLOAD)))
    download_configured_references(prepare_zenodo(cfg))
    receipt = next((tmp_path / "ref").rglob(".openbench-zenodo-*.json"))
    raw = json.loads(receipt.read_text())
    version = raw["versions"][raw["installed"]["Rnmm2020.nc"]]
    version["years"]["2020"]["filename"] = "Rnmm2020.nc4"
    receipt.write_text(json.dumps(raw))
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    with pytest.raises(DataProcessingError, match="does not match Zenodo filename"):
        download_configured_references(prepare_zenodo(cfg))


@pytest.mark.parametrize("new_volume", [False, True], ids=["extended-record", "added-volume"])
def test_compatible_years_reuse_covering_version_offline(tmp_path, monkeypatch, new_volume):
    from dataclasses import replace

    first = _project(tmp_path, CLARA, [NET], [2020, 2020])
    expanded = _project(tmp_path, CLARA, [NET], [2020, 2021])
    original_doi = first.reference.zenodo[CLARA].variables[NET]["concept_doi"]
    if new_volume:
        expanded.reference.zenodo[CLARA] = replace(
            expanded.reference.zenodo[CLARA],
            variables={NET: {"concept_dois": [original_doi, "10.5281/zenodo.202"]}},
        )

    def lookup(doi):
        years = {"2020": _file("Rnmm2020.nc")}
        if doi != original_doi:
            years = {"2021": _file("Rnmm2021.nc")}
        elif not new_volume and (tmp_path / "ref").exists():
            years["2021"] = _file("Rnmm2021.nc")
        return (102 if "2021" in years else 101), {"dataset": CLARA, "variable": NET, "years": years}

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lookup)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(PAYLOAD)))
    download_configured_references(prepare_zenodo(first))
    online = prepare_zenodo(expanded)
    download_configured_references(online)
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    monkeypatch.setattr(zenodo, "build_opener", _no_network)
    offline = prepare_zenodo(expanded)
    assert zenodo_run_metadata(offline) == zenodo_run_metadata(online)
    download_configured_references(offline)
    next((tmp_path / "ref").rglob("Rnmm2020.nc")).write_bytes(b"x" * len(PAYLOAD))
    with pytest.raises(DataProcessingError, match="differs from Zenodo record"):
        download_configured_references(offline)
