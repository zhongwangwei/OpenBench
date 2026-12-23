"""An external cell mesh belongs to a simulation root and its input signature."""

from pathlib import Path

import pytest

from openbench.config.adapter import build_legacy_namelists
from openbench.config.loader import ConfigError, load_config
from openbench.runner.hashing import InputSnapshot, input_file_signature, stable_hash_data
from tests.test_cli_check_preflight import _base_config, _install_registry, _model, _ref, _Registry, _var, _write_config


@pytest.mark.parametrize("absolute", [False, True])
def test_mesh_follows_case_root_and_invalidates_only_its_grid_inputs(tmp_path, monkeypatch, absolute):
    monkeypatch.chdir(tmp_path)
    model = _model(variables={"Runoff": _var(sub_dir="history")})
    ref = _ref("DemoRef", str(tmp_path / "ref"))
    _install_registry(monkeypatch, _Registry({"DemoRef": ref}, {model.name: model}))
    root = tmp_path / "case"
    (root / "history").mkdir(parents=True)
    source = root / "history" / "2001.nc"
    source.touch()
    mesh = root / "mesh.nc"
    mesh.write_bytes(b"before")
    base = dict(model=model.name, root_dir="case")
    case = dict(base, mesh_file=str(mesh) if absolute else "mesh.nc")
    raw = _base_config(tmp_path, simulation={"Plain": base, "Grid": case, "Point": dict(case, data_type="stn")})
    cfg = load_config(_write_config(tmp_path, raw))
    _, _, sim = build_legacy_namelists(cfg)
    section = sim[cfg.evaluation.variables[0]]
    assert Path(section["Grid_mesh_file"]) == mesh
    assert "Point_mesh_file" not in section and "Plain_mesh_file" not in section
    assert "mesh_file" not in stable_hash_data(cfg.simulation["Plain"])
    snapshot = InputSnapshot()
    plain = input_file_signature(section, "Plain", snapshot=snapshot)
    grid = input_file_signature(section, "Grid", snapshot=snapshot)
    assert {Path(f["path"]) for f in plain["files"]} == {source.resolve()}
    assert {Path(f["path"]) for f in grid["files"]} == {source.resolve(), mesh.resolve()}
    mesh.write_bytes(b"after!")
    assert input_file_signature(section, "Grid") != grid
    assert input_file_signature(section, "Plain") == plain


@pytest.mark.parametrize("value", ["  ", 1, {"path": "grid.nc"}, None])
def test_mesh_file_requires_a_nonempty_path(tmp_path, value):
    raw = _base_config(tmp_path)
    raw["simulation"]["CaseA"]["mesh_file"] = value
    with pytest.raises(ConfigError, match="mesh_file"):
        load_config(_write_config(tmp_path, raw))


def test_native_mpas_mesh_is_separate(tmp_path):
    raw = _base_config(tmp_path)
    entry = raw["simulation"]["CaseA"]
    entry.update(model="MPAS", mpas={"mesh_file": "native.nc"})
    cfg = load_config(_write_config(tmp_path, raw))
    assert cfg.simulation["CaseA"].mesh_file is None
    entry["mesh_file"] = "external.nc"
    with pytest.raises(ConfigError, match="mpas.mesh_file"):
        load_config(_write_config(tmp_path, raw))


def test_mesh_algorithm_fingerprint_scope():
    from openbench.runner.hashing import algorithm_source_modules_for_task

    assert "openbench.data.cell_mesh" in algorithm_source_modules_for_task("grid", "grid")
    assert "openbench.data.cell_mesh" not in algorithm_source_modules_for_task("stn", "stn")
