"""CoLM2024 is an input spelling, never a second editable model."""

import yaml

from openbench.data.registry.manager import RegistryManager


def test_colm_has_one_profile_and_verified_native_fields(tmp_path):
    registry = RegistryManager(user_dir=tmp_path)
    profile = registry.get_model("CoLM")
    assert [m.name for m in registry.list_models() if m.name.casefold().startswith("colm")] == ["CoLM"]
    for alias in ("colm2024", "CoLM2024", "COLM"):
        assert registry.get_model(alias) is profile
        assert registry.model_write_target(alias) == "CoLM"
    for variable, native in {
        "Subsurface_Runoff": "f_rsub",
        "Soil_Carbon": "f_totsomc",
        "Leaf_Sensible_Heat": "f_fsenl",
        "Ground_Sensible_Heat": "f_fseng",
        "Streamflow": "outflw",
    }.items():
        assert profile.variables[variable].varname == native
    assert profile.variables["Total_Irrigation_Amount"].accumulated == "year"


def test_legacy_overlay_single_files_and_aliases_survive(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    path = models / "model_catalog.yaml"
    catalog = {
        "CoLM2024": {"name": "CoLM2024", "variables": {"Sensible_Heat": {"varname": "mysens"}}},
        "CoLM": {"variables": {"Latent_Heat": {"varname": "mylat"}}},
    }
    path.write_text(yaml.safe_dump(catalog))
    (models / "mine.yaml").write_text("name: CoLM2024\ndescription: user settings\n")
    (models / "aliases.yaml").write_text("local: CoLM2024\n")
    registry = RegistryManager(user_dir=tmp_path)
    profile = registry.get_model("local")
    assert profile is registry.get_model("CoLM2024")
    assert profile.name == "CoLM" and profile.description == "user settings"
    assert profile.variables["Sensible_Heat"].varname == "mysens"
    assert profile.variables["Latent_Heat"].varname == "mylat"
    assert yaml.safe_load(path.read_text()) == catalog


def test_custom_colm_filter_uses_explicit_name_then_alias(tmp_path, monkeypatch):
    from openbench.data.custom import variable_filter

    monkeypatch.setenv("OPENBENCH_CUSTOM_DIR", str(tmp_path))
    (tmp_path / "CoLM2024_filter.py").write_text("def filter_CoLM2024(): return 'old'\n")
    assert variable_filter("CoLM")[1]() == "old"
    (tmp_path / "CoLM_filter.py").write_text("def filter_CoLM(): return 'new'\n")
    assert variable_filter("CoLM")[1]() == "new"
    assert variable_filter("CoLM2024")[1]() == "old"
