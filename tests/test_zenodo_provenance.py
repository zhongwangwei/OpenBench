"""Downloaded files keep their provenance offline and through interrupted runs."""

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from openbench.config import load_config
from openbench.config.adapter import effective_reference_layout
from openbench.config.resolver import resolve_all_references
from openbench.config.zenodo import download_configured_references, prepare_zenodo, zenodo_run_metadata
from openbench.data import zenodo, zenodo_latest
from openbench.data.registry.manager import get_registry
from openbench.data.registry.schema import reference_years
from openbench.runner.orchestration import _write_run_manifest
from openbench.util.exceptions import DataProcessingError
from tests.zenodo_samples import netcdf_bytes

CLARA = "CLARA_3_LowRes"
SMAP = "SMAPL3_LowRes"
NET = "Net_Radiation"
ALBEDO = "Surface_Albedo"
MOISTURE = "Surface_Soil_Moisture"
PAYLOAD = netcdf_bytes(*range(2003, 2027))


def _project(tmp_path, name, variables, years, *, mode="auto"):
    project = tmp_path / "test.yaml"
    data = {
        "project": {"name": "demo", "output_dir": str(tmp_path / "out"), "years": years, "tim_res": "Month"},
        "evaluation": {"variables": variables},
        "reference": {"data_root": str(tmp_path / "ref"), "zenodo": mode, **dict.fromkeys(variables, name)},
        "simulation": {"CoLM2024": {"model": "CoLM2024", "root_dir": str(tmp_path / "sim")}},
    }
    project.write_text(yaml.safe_dump(data))
    return load_config(project)


def _output(cfg):
    return Path(cfg.project.output_dir) / cfg.project.name


def _write_manifest(cfg):
    path = _write_run_manifest(cfg, SimpleNamespace(runner_cfg={}), _output(cfg), [])
    return json.loads(path.read_text())["zenodo_references"]


def _file(name):
    return {"filename": name, "size": len(PAYLOAD), "sha256": sha256(PAYLOAD).hexdigest()}


def _no_network(*args, **kwargs):
    pytest.fail("Unexpected request for a locally available, pinned file")


@pytest.mark.parametrize("whole", [False, True], ids=["annual-mixed-with-native", "whole-period"])
def test_managed_auto_download_survives_offline_rerun_and_rejects_same_size_changes(tmp_path, monkeypatch, whole):
    name, variable = (SMAP, MOISTURE) if whole else (CLARA, NET)
    cfg = _project(tmp_path, name, [variable], [2017, 2017] if whole else [2024, 2025])
    registry = get_registry()
    (ref,) = resolve_all_references(cfg, registry, strict=True)
    _, mapping, _, directory = effective_reference_layout(cfg, ref)
    root = Path(directory)
    root.mkdir(parents=True)
    filename = f"{mapping.prefix}{'' if whole else 2025}{mapping.suffix or ''}.nc"
    target = root / filename
    if whole:
        manifest = {"dataset": name, "files": {variable: {**_file(filename), "coverage": [2016, 2021]}}}
    else:
        native = root / f"{mapping.prefix}2024.nc"
        native.write_bytes(b"independent native data")
        manifest = {
            "dataset": name,
            "variable": variable,
            "years": {"2024": _file(native.name), "2025": _file(filename)},
        }
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: (123, manifest))
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(PAYLOAD)))
    selected = prepare_zenodo(cfg)
    download_configured_references(selected)
    before = _write_manifest(selected)
    assert target.read_bytes() == PAYLOAD
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    monkeypatch.setattr(zenodo, "build_opener", _no_network)
    offline = prepare_zenodo(cfg)
    download_configured_references(offline)
    assert _write_manifest(offline) == before
    assert reference_years(*effective_reference_layout(offline, ref)[:2])[-1] == (2021 if whole else 2025)
    if not whole:
        assert native.read_bytes() == b"independent native data"
    target.write_bytes(b"x" * len(PAYLOAD))
    with pytest.raises(DataProcessingError, match="differs from Zenodo record 123"):
        download_configured_references(prepare_zenodo(cfg, resume=True))
    assert target.read_bytes() == b"x" * len(PAYLOAD)


def test_interrupted_transfer_pins_before_request_without_overwriting_complete_manifest(tmp_path, monkeypatch):
    cfg = _project(tmp_path, CLARA, [NET], [2020, 2020])
    manifest = {"dataset": CLARA, "variable": NET, "years": {"2020": _file("Rnmm2020.nc")}}
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: (123, manifest))
    selected = prepare_zenodo(cfg)
    assert not _output(cfg).exists()
    _output(cfg).mkdir(parents=True)
    old = _output(cfg) / "run_manifest.json"
    old.write_text('{"tasks": []}')

    def interrupt(*args, **kwargs):
        raise DataProcessingError("interrupted")

    with monkeypatch.context() as m:
        m.setattr(zenodo, "download_missing_file", interrupt)
        with pytest.raises(DataProcessingError, match="interrupted"):
            download_configured_references(selected)
    assert old.read_text() == '{"tasks": []}'
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    pinned = prepare_zenodo(cfg, resume=True)
    assert zenodo_run_metadata(pinned) == zenodo_run_metadata(selected)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(PAYLOAD)))
    download_configured_references(pinned)
    _write_manifest(pinned)
    assert not list(_output(cfg).glob("*pending*"))


def test_filtered_resume_preserves_excluded_variable_record(tmp_path, monkeypatch):
    variables = [NET, ALBEDO]
    concepts = {NET: {"concept_doi": "10.5281/zenodo.101"}, ALBEDO: {"concept_doi": "10.5281/zenodo.201"}}
    cfg = _project(tmp_path, CLARA, variables, [2004, 2004], mode={CLARA: {"variables": concepts}})

    def lookup(doi):
        key = NET if doi == concepts[NET]["concept_doi"] else ALBEDO
        prefix = "Rnmm" if key == NET else "SALmm"
        return (102 if key == NET else 202), {
            "dataset": CLARA,
            "variable": key,
            "years": {"2004": _file(f"{prefix}2004.nc")},
        }

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lookup)
    before = _write_manifest(prepare_zenodo(cfg))
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    cfg.evaluation.variables = [NET]
    assert _write_manifest(prepare_zenodo(cfg, resume=True)) == before
    cfg.evaluation.variables = variables
    assert _write_manifest(prepare_zenodo(cfg, resume=True)) == before


def test_interruption_between_install_and_receipt_recovers_only_planned_files(tmp_path, monkeypatch):
    from openbench.config import zenodo as planner

    cfg = _project(tmp_path, CLARA, [NET], [2019, 2020])
    (ref,) = resolve_all_references(cfg, get_registry(), strict=True)
    directory = Path(effective_reference_layout(cfg, ref)[3])
    directory.mkdir(parents=True)
    native, managed = directory / "Rnmm2019.nc", directory / "Rnmm2020.nc"
    native.write_bytes(b"local input")
    manifest = {"dataset": CLARA, "variable": NET, "years": {"2019": _file(native.name), "2020": _file(managed.name)}}
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: (123, manifest))
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(PAYLOAD)))

    def interrupted(*args):
        raise OSError("receipt interrupted")

    with monkeypatch.context() as m:
        m.setattr(planner, "record_install", interrupted)
        with pytest.raises(OSError, match="receipt interrupted"):
            download_configured_references(prepare_zenodo(cfg))
    assert managed.read_bytes() == PAYLOAD
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    monkeypatch.setattr(zenodo, "build_opener", _no_network)
    managed.write_bytes(b"x" * len(PAYLOAD))
    with pytest.raises(DataProcessingError, match="differs from Zenodo record 123"):
        download_configured_references(prepare_zenodo(cfg, resume=True))
    managed.write_bytes(PAYLOAD)
    resumed = prepare_zenodo(cfg, resume=True)
    download_configured_references(resumed)
    assert native.read_bytes() == b"local input"
    _write_manifest(resumed)
    assert zenodo_run_metadata(prepare_zenodo(cfg)) == zenodo_run_metadata(resumed)


def test_filtered_resume_keeps_unverified_install_after_another_transfer(tmp_path, monkeypatch):
    """A filtered run must not turn an interrupted managed file into a native input."""
    from openbench.config import zenodo as planner

    cfg = _project(tmp_path, CLARA, [NET, ALBEDO], [2020, 2020])
    paths = {NET: "Rnmm2020.nc", ALBEDO: "SALmm2020.nc"}
    by_doi = {opts["concept_doi"]: key for key, opts in cfg.reference.zenodo[CLARA].variables.items()}

    def lookup(doi):
        variable = by_doi[doi]
        return (123 if variable == NET else 456), {
            "dataset": CLARA,
            "variable": variable,
            "years": {"2020": _file(paths[variable])},
        }

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lookup)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(PAYLOAD)))
    with monkeypatch.context() as m:

        def interrupt(*args):
            raise OSError("receipt interrupted")

        m.setattr(planner, "record_install", interrupt)
        with pytest.raises(OSError, match="receipt interrupted"):
            download_configured_references(prepare_zenodo(cfg))

    net = next((tmp_path / "ref").rglob(paths[NET]))
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    cfg.evaluation.variables = [ALBEDO]
    filtered = prepare_zenodo(cfg, resume=True)
    download_configured_references(filtered)
    _write_manifest(filtered)
    cfg.evaluation.variables = [NET, ALBEDO]
    net.write_bytes(b"x" * len(PAYLOAD))
    with pytest.raises(DataProcessingError, match="differs from Zenodo record 123"):
        download_configured_references(prepare_zenodo(cfg, resume=True))
