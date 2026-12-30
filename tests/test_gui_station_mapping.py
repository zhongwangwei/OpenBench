"""Station mappings survive simulation edits, import and remote export."""

import pytest
import yaml

from tests.conftest import require_qt_widgets

require_qt_widgets()
from PySide6.QtWidgets import QDialogButtonBox  # noqa: E402

from openbench.config.loader import _build_simulation  # noqa: E402
from openbench.gui.config_manager import ConfigManager  # noqa: E402
from openbench.gui.controller import WizardController  # noqa: E402
from openbench.gui.pages import page_sim_data  # noqa: E402
from openbench.gui.widgets.variable_editor import VariableEditorDialog  # noqa: E402


@pytest.mark.parametrize("path", ["../测站.csv", "/data/ids.csv", r"C:\Data\ids.csv"])
def test_mapping_editor_roundtrip_and_clear(qapp, monkeypatch, path):
    manager = ConfigManager()
    controller = WizardController()
    spec = {"file": path, "id_var": "feature_id"}
    controller._config = manager.unified_to_gui_config(
        {
            "project": {"name": "test"},
            "evaluation": {"variables": ["Streamflow"]},
            "simulation": {
                "river": {
                    "model": "WRF-Hydro",
                    "root_dir": "/sim",
                    "variables": {"Streamflow": {"varname": "streamflow", "station_mapping": spec}},
                }
            },
        }
    )
    page = page_sim_data.PageSimData(controller)
    page.load_from_config()
    monkeypatch.setattr(page_sim_data.QInputDialog, "getItem", lambda *a: ("Streamflow", True))

    def edit(dialog):
        assert dialog.get_data()["station_mapping"] == spec
        dialog.mapping_mode.setCurrentIndex(2)
        ok = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)
        assert not ok.isEnabled()
        dialog.reference_id.setText("reach")
        assert ok.isEnabled()
        dialog.native_id.clear()
        assert not ok.isEnabled()
        dialog.native_id.setText("link")
        assert ok.isEnabled()
        return True

    def exported(transform=None):
        page.save_to_config()
        config = yaml.safe_load(manager.generate_config_yaml(controller.config, path_transform=transform))
        return _build_simulation(config["simulation"])["river"].variables["Streamflow"]

    assert exported(lambda p: "/remote/" + p)["station_mapping"]["file"] == (
        path if path.startswith("..") else "/remote/" + path
    )
    assert exported()["station_mapping"] == spec
    monkeypatch.setattr(VariableEditorDialog, "exec", edit)
    page._edit_variable_pattern(page._cases[0])
    assert exported()["station_mapping"] == {"reference_id_var": "reach", "id_var": "link"}

    def clear(dialog):
        assert dialog.mapping_mode.currentIndex() == 2
        dialog.mapping_mode.setCurrentIndex(0)
        return True

    monkeypatch.setattr(VariableEditorDialog, "exec", clear)
    page._edit_variable_pattern(page._cases[0])
    assert exported() == {"varname": "streamflow"}


def test_outlet_csv_needs_no_id_field(qapp):
    dialog = VariableEditorDialog(mode="simulation", known_variables=["Streamflow"])
    dialog.mapping_mode.setCurrentIndex(1)
    ok = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)
    assert not ok.isEnabled()
    dialog.mapping_file.setText(" outlets.csv ")
    assert ok.isEnabled()
    assert dialog.get_data()["station_mapping"] == {"file": "outlets.csv"}
    for mode in ("reference", "model"):
        assert "station_mapping" not in VariableEditorDialog(mode=mode, known_variables=[]).get_data()


def test_routelink_requires_explicit_selection(qapp):
    dialog = VariableEditorDialog(mode="simulation", known_variables=["Streamflow"])
    dialog.mapping_file.setText("RouteLink_PRVI.nc")
    assert dialog.get_data()["station_mapping"] is None
    dialog.mapping_mode.setCurrentIndex(1)
    assert dialog.get_data()["station_mapping"] == {"file": "RouteLink_PRVI.nc", "id_var": "feature_id"}
    dialog.mapping_file.setText("outlets.csv")
    assert dialog.get_data()["station_mapping"] == {"file": "outlets.csv"}


def test_channel_preview_skips_static_route_link(tmp_path):
    from tests.test_native_ids import _reach_snapshot

    for hour in (0, 1):
        _reach_snapshot(hour).assign_attrs(TITLE="OUTPUT FROM WRF-Hydro").to_netcdf(
            tmp_path / f"20120229{hour:02d}00.CHRTOUT_DOMAIN1"
        )
    (tmp_path / "RouteLink.nc").touch()
    ((label, _, _),), metadata = page_sim_data._scan_local_cases(str(tmp_path))
    assert metadata[label]["routelink"] == "RouteLink.nc"
    assert metadata[label]["suffix"] == ".CHRTOUT_DOMAIN1"
    assert "RouteLink.nc" not in metadata[label]["files"]
