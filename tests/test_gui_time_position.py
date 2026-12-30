"""Case and reference timestamp conventions survive GUI editing and YAML export."""

import pytest
import yaml

from tests.conftest import require_qt_widgets

require_qt_widgets()

from openbench.gui.config_manager import ConfigManager  # noqa: E402
from openbench.gui.controller import WizardController  # noqa: E402
from openbench.gui.pages.page_ref_data import PageRefData  # noqa: E402
from openbench.gui.pages.page_sim_data import PageSimData, _scan_coverage  # noqa: E402


@pytest.mark.parametrize("position", ["end", "auto"])
def test_case_position_preserves_stream_and_variable_positions(qapp, position):
    manager = ConfigManager()
    controller = WizardController()
    streams = {"riverlake": {"time_position": "start", "prefix": "run_hist_unitcat_"}}
    variables = {"Sensible_Heat": {"time_position": "instant"}}
    controller._config = manager.unified_to_gui_config(
        {
            "project": {"name": "case"},
            "evaluation": {"variables": ["Sensible_Heat"]},
            "simulation": {"land": {"model": "CoLM", "root_dir": "/sim", "streams": streams, "variables": variables}},
        }
    )
    page = PageSimData(controller)
    page.load_from_config()
    combo = page._cases[0]["time_position_combo"]
    assert combo.currentData() == ""
    page.save_to_config()
    assert "time_position" not in yaml.safe_load(manager.generate_config_yaml(controller.config))["simulation"]["land"]
    combo.setCurrentIndex(combo.findData(position))
    for _ in range(2):
        page.save_to_config()
        config = yaml.safe_load(manager.generate_config_yaml(controller.config))
        entry = config["simulation"]["land"]
        assert entry["time_position"] == position
        assert entry["streams"] == streams and entry["variables"] == variables
        controller._config = manager.unified_to_gui_config(config)
        page.load_from_config()
        combo = page._cases[0]["time_position_combo"]
        assert combo.currentData() == position
    combo.setCurrentIndex(combo.findData(""))
    page.save_to_config()
    assert "time_position" not in yaml.safe_load(manager.generate_config_yaml(controller.config))["simulation"]["land"]


def test_reference_position_can_inherit_or_override(qapp, monkeypatch):
    manager = ConfigManager()
    controller = WizardController()
    source = "FLUXNET_PLUMBER2"
    var = "Sensible_Heat"
    controller._config = manager.unified_to_gui_config(
        {
            "project": {"name": "test"},
            "evaluation": {"variables": [var]},
            "reference": {
                "sources": {var: [source]},
                "overrides": {
                    source: {
                        "time_position": "center",
                        "variables": {var: {"time_position": "end", "varname": ["H", "QH"]}},
                    }
                },
            },
        }
    )
    monkeypatch.setattr(PageRefData, "_preview_reference_statuses", lambda *_: {})
    page = PageRefData(controller)
    page.load_from_config()
    combo = page._var_advanced_fields[var]["time_position"]
    assert combo.currentData() == "end"
    for value in ("auto", "instant", ""):
        combo.setCurrentIndex(combo.findData(value))
        exported = yaml.safe_load(manager.generate_config_yaml(controller.config))["reference"]["overrides"][source]
        assert exported["time_position"] == "center"
        assert exported["variables"][var]["varname"] == ["H", "QH"]
        assert exported.get("variables", {}).get(var, {}).get("time_position", "") == value


def test_scan_preserves_explicit_time_position():
    assert _scan_coverage({"time_position": "center"})["time_position"] == "center"
    assert "time_position" not in _scan_coverage({})


def test_registry_edit_updates_time_position():
    from dataclasses import replace

    from openbench.data.registry.schema import ReferenceDataset
    from openbench.gui.pages.page_registry import _merge_reference_editor_dataset

    original = ReferenceDataset("Demo", "", "Water", "grid", "Day", "Year", 0, [2000, 2001], {}, time_position="end")
    edited = replace(original, description="Revised", time_position="start")
    assert _merge_reference_editor_dataset(original, edited).time_position == "start"


@pytest.mark.parametrize(
    "model, metadata", [("MPAS", {"mpas": {"mesh_file": "mesh.nc"}}), ("CaMa-Flood", {"cama_format": "bin"})]
)
def test_native_time_position_is_fixed(qapp, model, metadata):
    page = PageSimData(WizardController())
    page._add_case_row("case", "/sim", "", checked=True, model_name=model, scan_metadata=metadata)
    combo = page._cases[0]["time_position_combo"]
    assert not combo.isEnabled() and combo.currentData() == "auto"


def test_model_registration_position(qapp, monkeypatch):
    from types import SimpleNamespace

    from openbench.data.registry.schema import ModelProfile, VariableMapping
    from openbench.gui.pages import page_registry

    saved = []
    original = ModelProfile(
        "MyLand",
        "Test",
        variables={"Sensible_Heat": VariableMapping("H", "W m-2", time_position="instant")},
        time_position="start",
    )
    registry = SimpleNamespace(get_model=lambda name: original, save_model=lambda name, profile: saved.append(profile))
    page = page_registry.PageRegistry(WizardController())
    monkeypatch.setattr(page, "_registry", lambda: registry)
    monkeypatch.setattr(page, "_clear_registry_cache", lambda **kwargs: None)
    monkeypatch.setattr(page, "_refresh_model_list", lambda: None)
    monkeypatch.setattr(page_registry, "_confirm_replace", lambda *_: True)
    monkeypatch.setattr(page_registry.QMessageBox, "information", lambda *_: None)
    monkeypatch.setattr(page_registry.QMessageBox, "critical", lambda _, title, msg: pytest.fail(msg))
    page._populate_model_editor(original)
    combo = page.model_time_position
    assert combo.currentData() == "start"
    combo.setCurrentIndex(combo.findData("end"))
    page._model_save()
    assert saved[0].time_position == "end"
    assert saved[0].variables["Sensible_Heat"].time_position == "instant"
    page._new_model()
    assert combo.currentData() == "auto"


def test_gui_keeps_stream_defaults_when_variable_case_differs():
    manager = ConfigManager()
    config = manager.unified_to_gui_config(
        {
            "project": {"name": "case"},
            "evaluation": {"variables": ["Sensible_Heat"]},
            "simulation": {
                "_defaults": {
                    "streams": {"land": {"prefix": "land_"}},
                    "variables": {"Sensible_Heat": {"stream": "land"}},
                },
                "case": {
                    "model": "CoLM",
                    "root_dir": "/sim",
                    "variables": {"sensible_heat": {"time_position": "start"}},
                },
            },
        }
    )
    entry = yaml.safe_load(manager.generate_config_yaml(config))["simulation"]["case"]
    assert entry["variables"] == {"Sensible_Heat": {"stream": "land", "time_position": "start"}}


@pytest.mark.parametrize(
    "tim_res",
    ["Day", "Hour", "Year", "3Hour", "6Hour", "8Day", "Climatology-month", "Climatology-year"],
)
def test_page_general_preserves_time_resolutions_on_roundtrip(qapp, tim_res):
    from openbench.gui.pages.page_general import PageGeneral

    manager = ConfigManager()
    controller = WizardController()
    controller._config = manager.unified_to_gui_config(
        {"project": {"name": "case", "tim_res": tim_res, "years": [2001, 2001]}}
    )
    page = PageGeneral(controller)
    page.load_from_config()
    page.save_to_config()
    exported = yaml.safe_load(manager.generate_config_yaml(controller.config))
    assert exported["project"]["tim_res"].casefold() == tim_res.casefold()


def test_page_sim_data_time_position_persists_immediately(qapp):
    controller = WizardController()
    page = PageSimData(controller)
    page._add_case_row("case", "/sim", "", checked=True, model_name="CoLM", scan_metadata={})
    combo = page._cases[0]["time_position_combo"]
    combo.setCurrentIndex(combo.findData("end"))
    assert controller.config["sim_data"]["source_configs"]["case"]["general"]["time_position"] == "end"


def test_remote_export_transforms_absolute_mpas_mesh_file():
    manager = ConfigManager()
    gui_cfg = manager.unified_to_gui_config(
        {
            "project": {"name": "mpas_remote"},
            "evaluation": {"variables": ["Surface_Air_Temperature"]},
            "simulation": {
                "run": {
                    "model": "MPAS",
                    "root_dir": "/local/sim",
                    "mpas": {"mesh_file": "/local/meshes/mesh.init.nc", "land_only": True, "signed_udrunoff": False},
                }
            },
        }
    )
    exported = yaml.safe_load(
        manager.generate_config_yaml(gui_cfg, path_transform=lambda p: p.replace("/local/", "/remote/"))
    )
    assert exported["simulation"]["run"]["mpas"]["mesh_file"] == "/remote/meshes/mesh.init.nc"
