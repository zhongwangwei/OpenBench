"""Reference-root warnings belong to the selected layout, after overrides."""

import pytest

from openbench.config.adapter import build_legacy_namelists
from openbench.config.schema import EvaluationConfig, OpenBenchConfig, ProjectConfig, ReferenceConfig, SimulationEntry
from openbench.data.registry import manager


@pytest.fixture
def cfg(monkeypatch, tmp_path):
    monkeypatch.setattr(manager, "_UNRESOLVED_ENV_VARS_WARNED", set())
    return OpenBenchConfig(
        project=ProjectConfig(name="test", output_dir=str(tmp_path), years=[2000, 2001]),
        evaluation=EvaluationConfig(variables=["Latent_Heat", "Sensible_Heat"]),
        reference=ReferenceConfig(sources=dict.fromkeys(["Latent_Heat", "Sensible_Heat"], "ERA5LAND_MidRes")),
        simulation={"CoLM2024": SimulationEntry(model="CoLM2024", root_dir=str(tmp_path))},
    )


def test_grid_root_overrides_bundled_placeholder_even_in_fresh_workers(cfg, tmp_path, caplog):
    cfg.reference.data_root = str(tmp_path)
    for _ in range(2):
        manager.clear_registry_cache()
        manager._UNRESOLVED_ENV_VARS_WARNED.clear()
        _, ref, _ = build_legacy_namelists(cfg)
        assert ref["Latent_Heat"]["ERA5LAND_MidRes_dir"].startswith(tmp_path.as_posix())
    assert "OPENBENCH_REF_ROOT" not in caplog.text


def test_station_root_and_list_override_silence_unused_catalog_templates(cfg, tmp_path, caplog):
    cfg.reference.sources = dict.fromkeys(cfg.evaluation.variables, "FLUXNET_PLUMBER2")
    cfg.reference.overrides = {"FLUXNET_PLUMBER2": {"root_dir": str(tmp_path), "fulllist": "local.csv"}}
    build_legacy_namelists(cfg)
    assert "OPENBENCH_REF_ROOT" not in caplog.text


def test_unresolved_selected_root_warns_once_with_selected_dataset(cfg, caplog):
    manager.get_registry()
    assert "OPENBENCH_REF_ROOT" not in caplog.text
    _, ref, _ = build_legacy_namelists(cfg)
    assert "${OPENBENCH_REF_ROOT}" in ref["Latent_Heat"]["ERA5LAND_MidRes_dir"]
    messages = [m for m in caplog.messages if "OPENBENCH_REF_ROOT" in m]
    assert len(messages) == 1
    assert "ERA5LAND_MidRes" in messages[0]


def test_selected_station_list_still_needs_root_after_only_directory_override(cfg, tmp_path, caplog):
    cfg.evaluation.variables = ["Evapotranspiration"]
    cfg.reference.sources = {"Evapotranspiration": "Xu_et_al2025_stn"}
    cfg.reference.overrides = {"Xu_et_al2025_stn": {"root_dir": str(tmp_path)}}
    build_legacy_namelists(cfg)
    assert "Xu_et_al2025_stn.fulllist" in caplog.text
    assert "OPENBENCH_REF_ROOT" in caplog.text


def test_only_drawing_does_not_need_raw_reference_paths(cfg, caplog):
    cfg.project.only_drawing = True
    build_legacy_namelists(cfg)
    assert "OPENBENCH_REF_ROOT" not in caplog.text


def test_unrelated_unset_catalog_variable_retains_warning(cfg, caplog, monkeypatch):
    monkeypatch.delenv("OPENBENCH_REF_ROOT_EXTRA", raising=False)
    manager._expand_env_path("${OPENBENCH_REF_ROOT}/$OPENBENCH_REF_ROOT_EXTRA", context="custom.root_dir")
    assert "OPENBENCH_REF_ROOT_EXTRA" in caplog.text
