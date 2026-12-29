"""Legacy grid spellings must not become additional evaluation choices."""

import pytest
import yaml

from openbench.data.registry.manager import RegistryManager
from openbench.data.registry.scanner import ScannedDataset
from openbench.gui.remote_registry import RemoteRegistrySnapshot

PAIRS = [
    ("ET_Xu_etal_2025_MidRes", "ET_Xu_etal_2025_0p25_MidRes", "Evapotranspiration"),
    ("Rn-Xu2022_MidRes", "Rn-Xu2022_0p25_MidRes", "Net_Radiation"),
    ("MSWX_0p25_LowRes", "MSWX_LowRes", "Surface_Air_Temperature"),
]


@pytest.mark.parametrize("old,new,variable", PAIRS)
def test_legacy_grid_sources_resolve_once(tmp_path, monkeypatch, old, new, variable):
    local = RegistryManager(user_dir=tmp_path)
    remote = RemoteRegistrySnapshot(None, (), {"references": [r.to_dict() for r in local.list_references()]})
    monkeypatch.setattr(remote, "_ensure_current_target", lambda: None)
    base, label = old.rsplit("_", 1)
    for registry in (local, remote):
        assert registry.get_reference(old.upper()).name == new
        assert registry.get_reference(old, resolve_retired_alias=False) is None
        assert registry.get_resolution_variants(base)[label].name == new
        assert [r.name for r in registry.references_for_variable(variable) if r.name in (old, new)] == [new]
        assert "Precipitation" in registry.get_reference("MSWX_LowRes").variables
        assert registry.get_reference("MSWX_0p25_MidRes").tim_res == "Day"
        assert registry.get_reference("Rn-Xu2022_HigRes").grid_res == 0.05
        assert registry.get_reference("ET_Xu_etal_2025_LowRes").tim_res == "Month"
    assert ScannedDataset(base, label, "Water", "grid", "dir").registry_name == new


@pytest.mark.parametrize("old,new,variable", PAIRS)
def test_sparse_grid_overrides_remain_private(tmp_path, old, new, variable):
    overlay = tmp_path / "references" / "reference_catalog.yaml"
    overlay.parent.mkdir()
    overlay.write_text(yaml.safe_dump({old: {"root_dir": "/my/custom/grid"}}))
    registry = RegistryManager(user_dir=tmp_path)
    ref = registry.get_reference(old)
    assert ref.name == old and ref.root_dir == "/my/custom/grid"
    assert variable in ref.variables
    assert registry.get_reference(new).root_dir != ref.root_dir
    overlay.write_text(yaml.safe_dump({old: {"_deleted": True}}))
    registry = RegistryManager(user_dir=tmp_path)
    assert registry.get_reference(old) is None
    assert registry.get_reference(new) is not None


def test_mswx_scans_keep_distinct_frequencies():
    assert ScannedDataset("MSWX", "MidRes", "Water", "grid", "dir").registry_name == "MSWX_0p25_MidRes"
    assert ScannedDataset("MSWX", "LowRes", "Water", "grid", "dir").registry_name == "MSWX_LowRes"


def test_duplicate_names_for_same_grid_are_rejected(tmp_path):
    from openbench.config import ConfigError
    from openbench.config.resolver import resolve_all_references
    from tests.test_zenodo_provenance import _project

    old, new, var = PAIRS[0]
    cfg = _project(tmp_path, old, [var], [2018, 2018])
    cfg.reference.sources[var] = [old, new]
    with pytest.raises(ConfigError, match="duplicate reference source"):
        resolve_all_references(cfg, RegistryManager(user_dir=tmp_path))


def test_old_grid_yaml_keeps_explicit_file_pin(tmp_path):
    from openbench.config.resolver import resolve_all_references
    from openbench.config.zenodo import configured_zenodo_files
    from tests.test_zenodo_provenance import _file, _project

    old, new, var = PAIRS[0]
    cfg = _project(
        tmp_path,
        old,
        [var],
        [2018, 2018],
        mode={old: {"record_id": 123, "years": {"2018": _file("AutoML_predict_2018_1D_0p25.nc")}}},
    )
    (ref,) = resolve_all_references(cfg, RegistryManager(user_dir=tmp_path))
    assert ref.resolved_name == new
    assert configured_zenodo_files(cfg, ref)[2018].record_id == 123


def test_old_grid_yaml_keeps_explicit_concept_and_resume(tmp_path, monkeypatch):
    from openbench.config.zenodo import prepare_zenodo, zenodo_run_metadata
    from openbench.data import zenodo_latest
    from tests.test_zenodo_provenance import _file, _no_network, _project

    old, new, var = PAIRS[2]
    mode = {old: {"variables": {var: {"concept_doi": "10.5281/zenodo.123"}}}}
    cfg = _project(tmp_path, old, [var], [2018, 2018], mode=mode)
    manifest = {"dataset": old, "variable": var, "years": {"2018": _file("Temp_2018.nc")}}
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: (124, manifest))
    selected = zenodo_run_metadata(prepare_zenodo(cfg))
    assert selected[new][var]["record_id"] == 124
    previous = dict(selected[new][var])
    previous.pop("manifest_dataset", None)
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    monkeypatch.setattr("openbench.config.zenodo.saved_references", lambda *a, **k: {old: {var: previous}})
    assert zenodo_run_metadata(prepare_zenodo(cfg, resume=True)) == selected


@pytest.mark.parametrize("old,new,variable", PAIRS)
def test_init_accepts_old_name_but_lists_one_grid(tmp_path, old, new, variable):
    from openbench.cli.init_cmd import _parse_reference_selection

    registry = RegistryManager(user_dir=tmp_path)
    choices = registry.references_for_variable(variable)
    chosen = _parse_reference_selection(f"{old},{new}", choices, variable, registry=registry)
    assert [r.name for r in chosen] == [new]


def test_grid_discovery_emits_canonical_names(tmp_path):
    from openbench.data.registry.scanner import scan_reference_directory

    for relative in (
        "MidRes/Heat/Net_Radiation/Rn-Xu2022/AVHRR_Rn_200001.nc",
        "LowRes/Meteo/Surface_Air_Temperature/MSWX/Temp_2000.nc",
        "MidRes/Meteo/Surface_Air_Temperature/MSWX/Temp_2000.nc",
        "MidRes/Water/Evapotranspiration/ET_Xu_etal_2025_0p25/AutoML_predict_2000_1D_0p25.nc",
    ):
        path = tmp_path / "Grid" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    groups = scan_reference_directory(tmp_path, max_workers=1)
    assert sorted(v.registry_name for g in groups for v in g.variants.values()) == sorted(
        [new for _, new, _ in PAIRS] + ["MSWX_0p25_MidRes"]
    )
