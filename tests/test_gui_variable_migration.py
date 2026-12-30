import copy
from types import SimpleNamespace

import pytest
import yaml

from tests.conftest import require_qt_widgets

require_qt_widgets()

from openbench.gui.config_manager import ConfigManager, migrate_gui_variable_config  # noqa: E402
from openbench.gui.controller import WizardController  # noqa: E402


def _legacy_config():
    return {
        "general": {"basename": "demo", "basedir": "/tmp/out", "comparison": False, "statistics": False},
        "evaluation_items": {
            "Water_Evaporation": True,
            "Open_Water_Evaporation": False,
            "Bare_Soil_Evaporation": True,
        },
        "ref_data": {
            "general": {
                "Water_Evaporation_ref_source": "GLEAM",
                "Open_Water_Evaporation_ref_source": ["ALT"],
                "Bare_Soil_Evaporation_ref_source": "GLEAM",
            },
            "source_configs": {
                "Water_Evaporation::GLEAM": {"general": {"root_dir": "/ref"}, "varname": "Ew"},
                "Bare_Soil_Evaporation::GLEAM": {"general": {"root_dir": "/ref"}, "varname": "Eb"},
                "LegacyRef": {"general": {"root_dir": "/legacy-ref"}, "Bare_Soil_Evaporation": {"varname": "Eb"}},
            },
            "Bare_Soil_Evaporation": {"legacy": "ref-section"},
        },
        "sim_data": {
            "general": {
                "Water_Evaporation_sim_source": ["CaseA"],
                "Bare_Soil_Evaporation_sim_source": ["CaseA"],
            },
            "source_configs": {
                "CaseA": {
                    "general": {"model": "GLDAS", "root_dir": "/sim"},
                    "variables": {
                        "Water_Evaporation": {"varname": "Ew"},
                        "Bare_Soil_Evaporation": {"varname": "Eb"},
                    },
                }
            },
            "_scanned_cases": [
                {
                    "variables": ["Water_Evaporation", "Bare_Soil_Evaporation", "Runoff"],
                    "variable_overrides": {"Bare_Soil_Evaporation": {"prefix": "b_"}},
                    "metadata": {
                        "variables": ["Bare_Soil_Evaporation"],
                        "variable_overrides": {"Water_Evaporation": {"prefix": "w_"}},
                    },
                }
            ],
            "Water_Evaporation": {"legacy": "sim-section"},
        },
        "metrics": {"bias": True},
        "scores": {},
        "comparisons": {},
        "statistics": {},
    }


def test_migrate_gui_variable_config_updates_all_logical_variable_slots_without_mutating_input():
    original = _legacy_config()
    before = copy.deepcopy(original)

    migrated = migrate_gui_variable_config(original)

    assert original == before
    assert migrated["evaluation_items"] == {"Open_Water_Evaporation": True, "Soil_Evaporation": True}
    assert migrated["ref_data"]["general"] == {
        "Open_Water_Evaporation_ref_source": ["GLEAM", "ALT"],
        "Soil_Evaporation_ref_source": "GLEAM",
    }
    assert set(migrated["ref_data"]["source_configs"]) == {
        "Open_Water_Evaporation::GLEAM",
        "Soil_Evaporation::GLEAM",
        "LegacyRef",
    }
    assert migrated["ref_data"]["source_configs"]["LegacyRef"]["Soil_Evaporation"] == {"varname": "Eb"}
    assert migrated["ref_data"]["Soil_Evaporation"] == {"legacy": "ref-section"}
    case_cfg = migrated["sim_data"]["source_configs"]["CaseA"]
    assert set(case_cfg["variables"]) == {"Open_Water_Evaporation", "Soil_Evaporation"}
    scanned = migrated["sim_data"]["_scanned_cases"][0]
    assert scanned["variables"] == ["Open_Water_Evaporation", "Soil_Evaporation", "Total_Runoff"]
    assert set(scanned["variable_overrides"]) == {"Soil_Evaporation"}
    assert scanned["metadata"]["variables"] == ["Soil_Evaporation"]
    assert set(scanned["metadata"]["variable_overrides"]) == {"Open_Water_Evaporation"}
    assert migrate_gui_variable_config(migrated) == migrated


def test_migrate_gui_variable_config_merges_distinct_scalar_sources_but_keeps_equal_scalar_shape():
    config = {
        "evaluation_items": {"Water_Evaporation": True},
        "ref_data": {
            "general": {
                "Water_Evaporation_ref_source": "GLEAM",
                "Open_Water_Evaporation_ref_source": "ALT",
                "Bare_Soil_Evaporation_ref_source": "Same",
                "Soil_Evaporation_ref_source": "Same",
            }
        },
    }

    migrated = migrate_gui_variable_config(config)

    assert migrated["ref_data"]["general"]["Open_Water_Evaporation_ref_source"] == ["GLEAM", "ALT"]
    assert migrated["ref_data"]["general"]["Soil_Evaporation_ref_source"] == "Same"


def test_migrate_gui_variable_config_normalizes_var_name_when_alias_and_canonical_collide():
    config = {
        "evaluation_items": {"Bare_Soil_Evaporation": True, "Soil_Evaporation": False},
        "ref_data": {
            "general": {},
            "source_configs": {
                "Bare_Soil_Evaporation::GLEAM": {"_var_name": "Bare_Soil_Evaporation", "varname": "Eb"},
                "Soil_Evaporation::GLEAM": {"_var_name": "Bare_Soil_Evaporation", "varname": "Eb"},
            },
        },
    }

    migrated = migrate_gui_variable_config(config)

    assert migrated["evaluation_items"] == {"Soil_Evaporation": True}
    assert migrated["ref_data"]["source_configs"] == {
        "Soil_Evaporation::GLEAM": {"_var_name": "Soil_Evaporation", "varname": "Eb"}
    }


def test_controller_setter_migrates_loaded_legacy_config_at_boundary(qapp):
    controller = WizardController()

    controller.config = _legacy_config()

    assert "Water_Evaporation" not in controller.config["evaluation_items"]
    assert controller.config["evaluation_items"]["Open_Water_Evaporation"] is True
    assert controller.config["evaluation_items"]["Soil_Evaporation"] is True
    assert "Bare_Soil_Evaporation_ref_source" not in controller.config["ref_data"]["general"]


def test_generate_config_yaml_exports_legacy_loaded_variable_names_as_canonical():
    data = yaml.safe_load(ConfigManager().generate_config_yaml(_legacy_config()))

    assert data["evaluation"]["variables"] == ["Open_Water_Evaporation", "Soil_Evaporation"]
    assert data["reference"]["Open_Water_Evaporation"] == ["GLEAM", "ALT"]
    assert data["reference"]["Soil_Evaporation"] == "GLEAM"
    assert data["simulation"]["CaseA"]["variables"] == {
        "Open_Water_Evaporation": {"varname": "Ew"},
        "Soil_Evaporation": {"varname": "Eb"},
    }


@pytest.mark.parametrize(
    ("sources", "expected_sources", "geba_name"),
    [
        ({"Sensible_Heat": ["ALT", "GEBA"], "Sensible_Heat_Flux": "geba"}, ["ALT", "GEBA"], "GEBA"),
        ({"Sensible_Heat_Flux": "geba", "Sensible_Heat": ["ALT", "GEBA"]}, ["geba", "ALT"], "geba"),
        ({"Sensible_Heat_Flux": "GEBA, ALT", "Sensible_Heat": "geba"}, ["GEBA", "ALT"], "GEBA"),
    ],
)
def test_unified_gui_import_preserves_alias_sources_and_case_override_precedence(sources, expected_sources, geba_name):
    config = {
        "project": {"name": "aliases", "output_dir": "/out"},
        "evaluation": {"variables": ["Sensible_Heat"]},
        "reference": {
            "sources": sources,
            "overrides": {
                "GEBA": {"variables": {"Sensible_Heat": {"varname": "H"}}},
                "ALT": {"variables": {"Sensible_Heat_Flux": {"varname": "hfss"}}},
            },
        },
        "simulation": {
            "_defaults": {"variables": {"Sensible_Heat_Flux": {"varname": "default_heat", "varunit": "W m-2"}}},
            "Case": {"model": "CoLM2024", "root_dir": "/sim", "variables": {"Sensible_Heat": {"varname": "H"}}},
        },
    }
    before = copy.deepcopy(config)
    manager = ConfigManager()

    exported = yaml.safe_load(manager.generate_config_yaml(manager.unified_to_gui_config(config)))

    assert exported["evaluation"]["variables"] == ["Sensible_Heat"]
    assert exported["reference"] == {
        "Sensible_Heat": expected_sources,
        "overrides": {
            geba_name: {"variables": {"Sensible_Heat": {"varname": "H"}}},
            "ALT": {"variables": {"Sensible_Heat": {"varname": "hfss"}}},
        },
    }
    assert exported["simulation"]["Case"]["variables"] == {"Sensible_Heat": {"varname": "H", "varunit": "W m-2"}}
    assert config == before


def test_migrate_gui_variable_config_rejects_conflicting_explicit_variable_configs():
    config = _legacy_config()
    config["sim_data"]["source_configs"]["CaseA"]["variables"]["Soil_Evaporation"] = {"varname": "different"}
    before = copy.deepcopy(config)

    with pytest.raises(ValueError, match="Conflicting values"):
        migrate_gui_variable_config(config)

    assert config == before


def test_unified_gui_import_keeps_raw_and_corrected_water_elevation_sources():
    variable = "Water_Surface_Elevation"
    legacy = "Water_Surface_Elevation_Corrected"
    source = "OpenBench_WSE_Daily"
    corrected = f"{source}_Corrected"
    config = {
        "project": {"name": "wse", "output_dir": "/out"},
        "evaluation": {"variables": [variable, legacy]},
        "reference": {
            variable: source,
            legacy: source,
            "overrides": {
                source: {
                    "root_dir": "/shared",
                    "years": [2000, 2020],
                    "variables": {
                        variable: {"varname": "wse_raw"},
                        legacy: {"varname": "wse_corrected", "sub_dir": "corrected"},
                    },
                },
            },
        },
        "simulation": {
            "Case": {"model": "CaMa", "root_dir": "/sim", "variables": {legacy: {"varname": "sfcelv"}}},
        },
    }
    before = copy.deepcopy(config)
    manager = ConfigManager()

    exported = yaml.safe_load(manager.generate_config_yaml(manager.unified_to_gui_config(config)))

    assert exported["evaluation"]["variables"] == [variable]
    assert exported["reference"] == {
        variable: [source, corrected],
        "overrides": {
            source: {
                "root_dir": "/shared",
                "years": [2000, 2020],
                "variables": {variable: {"varname": "wse_raw"}},
            },
            corrected: {
                "root_dir": "/shared",
                "years": [2000, 2020],
                "variables": {variable: {"varname": "wse_corrected", "sub_dir": "corrected"}},
            },
        },
    }
    assert exported["simulation"]["Case"]["variables"] == {variable: {"varname": "sfcelv"}}
    assert config == before


def test_legacy_gui_migration_rekeys_the_corrected_water_elevation_binding():
    variable = "Water_Surface_Elevation"
    legacy = "Water_Surface_Elevation_Corrected"
    source = "OpenBench_WSE_Daily"
    config = {
        "evaluation_items": {variable: False, legacy: True},
        "ref_data": {
            "general": {f"{legacy}_ref_source": source},
            "source_configs": {
                f"{legacy}::{source}": {"_var_name": legacy, "varname": "wse_corrected", "_explicit_override": True},
            },
        },
    }

    migrated = migrate_gui_variable_config(config)

    assert migrated["evaluation_items"] == {variable: True}
    assert migrated["ref_data"] == {
        "general": {f"{variable}_ref_source": f"{source}_Corrected"},
        "source_configs": {
            f"{variable}::{source}_Corrected": {
                "_var_name": variable,
                "varname": "wse_corrected",
                "_explicit_override": True,
            },
        },
    }
    assert migrate_gui_variable_config(migrated) == migrated


def test_unified_gui_import_merges_corrected_source_years_with_old_fields():
    config = {
        "evaluation": {"variables": ["Water_Surface_Elevation_Corrected"]},
        "reference": {
            "Water_Surface_Elevation_Corrected": "WSE",
            "overrides": {
                "WSE": {
                    "root_dir": "/legacy/ref",
                    "variables": {"Water_Surface_Elevation_Corrected": {"varname": "wse_corrected", "prefix": "obs_"}},
                },
                "WSE_Corrected": {"years": [2005, 2010]},
            },
        },
    }
    manager = ConfigManager()
    converted = manager.unified_to_gui_config(config)

    exported = yaml.safe_load(manager.generate_config_yaml(converted))

    assert exported["reference"]["overrides"] == {
        "WSE_Corrected": {
            "root_dir": "/legacy/ref",
            "years": [2005, 2010],
            "variables": {"Water_Surface_Elevation": {"varname": "wse_corrected", "prefix": "obs_"}},
        },
    }
    config["reference"]["overrides"]["WSE_Corrected"]["root_dir"] = "/different/ref"
    with pytest.raises(ValueError, match=r"Conflicting corrected water surface elevation overrides at .*root_dir"):
        manager.unified_to_gui_config(config)


def test_gui_raw_water_elevation_does_not_take_an_unselected_corrected_override():
    variable = "Water_Surface_Elevation"
    legacy = "Water_Surface_Elevation_Corrected"
    config = {
        "evaluation": {"variables": [variable]},
        "reference": {
            variable: "WSE",
            "overrides": {"WSE": {"variables": {legacy: {"varname": "wse_corrected"}}}},
        },
    }
    manager = ConfigManager()

    exported = yaml.safe_load(manager.generate_config_yaml(manager.unified_to_gui_config(config)))

    assert exported["reference"] == {variable: "WSE"}


@pytest.mark.parametrize("original_source", ["WSE", ["WSE", "ALT"]])
def test_gui_only_drawing_export_keeps_known_legacy_execution_identity(original_source):
    variable = "Water_Surface_Elevation"
    legacy = "Water_Surface_Elevation_Corrected"
    config = {
        "project": {"name": "wse", "only_drawing": True},
        "evaluation": {"variables": [legacy, variable]},
        "reference": {
            legacy: original_source,
            variable: ["WSE", "Native_Corrected"],
            "overrides": {"WSE": {"variables": {legacy: {"varname": "wse_corrected"}}}},
        },
        "simulation": {"Case": {"model": "CaMa", "root_dir": "/sim", "variables": {legacy: {"varname": "sfcelv"}}}},
    }
    manager = ConfigManager()
    converted = manager.unified_to_gui_config(config)

    exported = yaml.safe_load(manager.generate_config_yaml(converted))

    assert converted["evaluation_items"] == {variable: True}
    assert exported["project"]["only_drawing"] is True
    assert set(exported["evaluation"]["variables"]) == {variable, legacy}
    assert exported["reference"] == config["reference"]
    assert exported["simulation"]["Case"]["variables"][legacy] == {"varname": "sfcelv"}
    assert converted == manager.unified_to_gui_config(exported)


def test_legacy_gui_comparison_only_export_keeps_original_corrected_source():
    variable = "Water_Surface_Elevation"
    legacy = "Water_Surface_Elevation_Corrected"
    config = {
        "general": {"evaluation": False, "comparison": True},
        "comparisons": {"HeatMap": True},
        "evaluation_items": {legacy: True},
        "ref_data": {"general": {f"{legacy}_ref_source": "WSE"}},
    }
    migrated = migrate_gui_variable_config(config)

    exported = yaml.safe_load(ConfigManager().generate_config_yaml(migrated))

    assert migrated["evaluation_items"] == {variable: True}
    assert exported["evaluation"]["variables"] == [legacy]
    assert exported["reference"] == {legacy: "WSE"}
    assert exported["comparison"] == {"enabled": True, "items": ["HeatMap"]}
    assert "only_drawing" not in exported["project"]


@pytest.mark.parametrize("already_linked", [False, True])
def test_split_gui_load_reads_corrected_override_from_original_definition(tmp_path, already_linked):
    from openbench.gui.pages.page_ref_data import PageRefData
    from tests.gui_fakes import FakeLineEdit

    variable = "Water_Surface_Elevation"
    legacy = "Water_Surface_Elevation_Corrected"
    source = "WSE"
    definition = tmp_path / "wse.yaml"
    definition.write_text(
        yaml.safe_dump(
            {
                "general": {"root_dir": "/legacy/ref"},
                variable: {"varname": "wse_raw"},
                legacy: {"varname": "wse_corrected", "prefix": "legacy_"},
            }
        )
    )
    definitions = {source: str(definition)}
    if already_linked:
        definitions[f"{source}_Corrected"] = str(definition)
    config = migrate_gui_variable_config(
        {
            "evaluation_items": {legacy: True},
            "ref_data": {"general": {f"{legacy}_ref_source": source}, "def_nml": definitions},
        }
    )
    page = PageRefData.__new__(PageRefData)
    page.controller = SimpleNamespace(
        config=config,
        storage=None,
        update_section=lambda name, section: config.update({name: section}),
        sync_namelists=lambda: None,
    )
    page._registry = lambda: None
    page._rebuild_variable_groups = lambda: None
    page._resolve_def_nml_path = lambda path: path
    page._fill_advanced_fields = lambda *args: None
    page.data_root_input = FakeLineEdit("")
    page._source_configs = {}
    page._var_combos = {}

    page.load_from_config()

    exported = yaml.safe_load(ConfigManager().generate_config_yaml(config))
    assert exported["reference"] == {
        variable: "WSE_Corrected",
        "overrides": {
            "WSE_Corrected": {
                "root_dir": "/legacy/ref",
                "variables": {variable: {"varname": "wse_corrected", "prefix": "legacy_"}},
            },
        },
    }


def test_split_gui_rejects_conflicting_corrected_definition_paths():
    config = {
        "evaluation_items": {"Water_Surface_Elevation_Corrected": True},
        "ref_data": {
            "general": {"Water_Surface_Elevation_Corrected_ref_source": "WSE"},
            "def_nml": {"WSE": "/legacy.yaml", "WSE_Corrected": "/different.yaml"},
        },
    }
    before = copy.deepcopy(config)

    with pytest.raises(ValueError, match=r"Conflicting reference definition paths for 'WSE' and 'WSE_Corrected'"):
        migrate_gui_variable_config(config)

    assert config == before


def test_gui_reference_binding_collision_reports_error_without_saving(monkeypatch):
    from openbench.gui.pages import page_ref_data
    from tests.gui_fakes import FakeLineEdit

    variable = "Water_Surface_Elevation"
    config = {
        "evaluation_items": {variable: True},
        "ref_data": {"general": {f"{variable}_ref_source": "WSE_Corrected"}, "_scan_root": "/ref"},
    }
    message = "Rename the conflicting corrected source and reload the config."
    labels = []
    page = page_ref_data.PageRefData.__new__(page_ref_data.PageRefData)
    page.controller = SimpleNamespace(config=config, storage=None)
    page._registry = object
    page._rebuild_variable_groups = lambda: None
    page._source_configs = {}
    page.data_root_input = FakeLineEdit("")
    page.registry_label = SimpleNamespace(setText=labels.append)
    page.save_to_config = lambda: pytest.fail("The ambiguous selection cannot be saved")

    def conflicting_source(*args):
        raise ValueError(message)

    monkeypatch.setattr(page_ref_data, "_registry_source_data", conflicting_source)

    with pytest.raises(ValueError, match="conflicting corrected source"):
        page.load_from_config()

    assert labels == [f"Registry: {message}"]
    assert config["ref_data"]["general"] == {f"{variable}_ref_source": "WSE_Corrected"}


def test_migrated_config_stays_idempotent_after_yaml_save_load(tmp_path):
    manager = ConfigManager()
    migrated = migrate_gui_variable_config(_legacy_config())
    path = tmp_path / "config.yaml"

    manager.save_to_yaml(migrated, str(path))
    loaded = manager.load_from_yaml(str(path))

    assert migrate_gui_variable_config(loaded) == migrated


@pytest.mark.parametrize(
    "old,canonical",
    [
        ("Runoff", "Total_Runoff"),
        ("runoff", "Total_Runoff"),
        ("Transpiration", "Canopy_Transpiration"),
        ("TRANSPIRATION", "Canopy_Transpiration"),
        ("Canopy_Interception", "Canopy_Evaporation"),
        ("canopy_interception", "Canopy_Evaporation"),
    ],
)
@pytest.mark.parametrize("section", ["ref_data", "sim_data"])
def test_legacy_top_level_water_sections_migrate_and_merge_without_changing_native_names(old, canonical, section):
    original = {
        section: {
            "general": {"custom": "keep"},
            old: {"varname": "native_field", "prefix": "original_"},
            canonical: {"varunit": "original_unit"},
        }
    }
    before = copy.deepcopy(original)
    migrated = migrate_gui_variable_config(original)
    assert original == before
    assert old not in migrated[section]
    assert migrated[section][canonical] == {
        "varname": "native_field",
        "prefix": "original_",
        "varunit": "original_unit",
    }
    assert migrated[section]["general"] == original[section]["general"]
    assert migrate_gui_variable_config(migrated) == migrated


@pytest.mark.parametrize("section", ["ref_data", "sim_data"])
def test_legacy_top_level_water_sections_reject_conflicts_without_mutating_input(section):
    original = {section: {"Runoff": {"varname": "a"}, "Total_Runoff": {"varname": "b"}}}
    before = copy.deepcopy(original)
    with pytest.raises(ValueError, match="Conflicting values"):
        migrate_gui_variable_config(original)
    assert original == before
