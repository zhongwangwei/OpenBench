import pytest

from tests.conftest import require_qt_widgets

require_qt_widgets()

from openbench.gui.controller import WizardController  # noqa: E402
from openbench.gui.pages.page_general import PageGeneral  # noqa: E402


def test_cama_mode_edit_and_reload(qapp, tmp_path):
    controller = WizardController()
    controller.config["general"].update(basename="gauge", basedir=str(tmp_path), cama_allocation_mode="single")
    page = PageGeneral(controller)
    page.load_from_config()
    assert page.cama_allocation_combo.currentText() == "single"
    page._save_to_config_no_sync()
    assert controller.config["general"]["cama_allocation_mode"] == "single"
    page.cama_allocation_combo.setCurrentText("multi")
    page._save_to_config_no_sync()
    assert controller.config["general"]["cama_allocation_mode"] == "multi"
    page.cama_allocation_combo.setCurrentText("single")
    controller.config["general"].pop("cama_allocation_mode")
    page.load_from_config()
    assert page.cama_allocation_combo.currentText() == "multi"


@pytest.mark.parametrize("threshold", [None, 0.0, 2.35, 10.0])
def test_general_hii_threshold_load_save_and_disable(qapp, tmp_path, threshold):
    controller = WizardController()
    controller.config["general"].update(basename="hii", basedir=str(tmp_path), streamflow_max_hii=threshold)
    page = PageGeneral(controller)
    page.load_from_config()

    assert page.cb_streamflow_hii.isChecked() == (threshold is not None)
    assert page.streamflow_max_hii_spin.isEnabled() == (threshold is not None)
    if threshold is not None:
        assert page.streamflow_max_hii_spin.value() == threshold
    page._save_to_config_no_sync()
    assert controller.config["general"]["streamflow_max_hii"] == threshold

    page.cb_streamflow_hii.setChecked(True)
    page.streamflow_max_hii_spin.setValue(0.0)
    page._save_to_config_no_sync()
    assert controller.config["general"]["streamflow_max_hii"] == 0.0
    page.cb_streamflow_hii.setChecked(False)
    page._save_to_config_no_sync()
    assert not page.streamflow_max_hii_spin.isEnabled()
    assert controller.config["general"]["streamflow_max_hii"] is None


def test_general_requires_confirm_after_project_name_changes(qapp, monkeypatch, tmp_path):
    controller = WizardController()
    page = PageGeneral(controller)
    page.basedir_input.set_path(str(tmp_path))
    page.basename_input.setText("demo")
    warnings = []
    monkeypatch.setattr(
        "openbench.gui.validation.QMessageBox.warning",
        lambda _parent, title, message: warnings.append((title, message)),
    )

    assert page.validate() is False
    assert "click Confirm" in warnings[0][1]

    controller.sync_namelists = lambda: None
    monkeypatch.setattr("openbench.gui.pages.page_general.QMessageBox.information", lambda *_args: None)
    page._on_confirm_project()
    assert page.validate() is True

    page.basename_input.setText("renamed")
    assert page.validate() is False


def test_standalone_report_follows_report_switch_and_survives_export(qapp, tmp_path):
    import yaml

    from openbench.gui.config_manager import ConfigManager

    controller = WizardController()
    controller.config["general"].update(basename="reports", basedir=str(tmp_path))
    page = PageGeneral(controller)
    page.load_from_config()
    assert page.cb_standalone_report.isEnabled()
    assert not page.cb_standalone_report.isChecked()
    page.cb_standalone_report.setChecked(True)
    page.cb_report.setChecked(False)
    assert not page.cb_standalone_report.isEnabled()
    page.cb_report.setChecked(True)
    page._save_to_config_no_sync()
    manager = ConfigManager()
    config = yaml.safe_load(manager.generate_config_yaml(controller.config))
    assert config["project"]["standalone_report"] is True
    assert manager.unified_to_gui_config(config)["general"]["standalone_report"] is True

    controller.config["general"].update(generate_report=False, standalone_report=False)
    page.load_from_config()
    assert not page.cb_standalone_report.isChecked()
    assert not page.cb_standalone_report.isEnabled()


@pytest.mark.parametrize("storage", [None, object()])
def test_sync_rejects_unsafe_or_unconfirmed_output(qapp, tmp_path, monkeypatch, storage):
    controller = WizardController()
    controller.storage = storage
    calls = []
    monkeypatch.setattr(controller, "_sync_namelists_with_storage", lambda: calls.append("storage"))
    monkeypatch.setattr(controller.config_manager, "sync_namelists", lambda *a: calls.append("sync"))
    monkeypatch.setattr(controller.config_manager, "cleanup_unused_namelists", lambda *a: calls.append("cleanup"))
    monkeypatch.setattr(controller, "_save_main_config", lambda *a: calls.append("main"))
    page = PageGeneral(controller)
    page.basedir_input.set_path(str(tmp_path))
    for name in ("../escape", "..", "CON", "not_confirmed"):
        page.basename_input.setText(name)
        page.syear_spin.setValue(page.syear_spin.value() + 1)
        controller.sync_namelists()
    assert not calls
    assert not (tmp_path / "not_confirmed").exists()
    monkeypatch.setattr("openbench.gui.pages.page_general.QMessageBox.information", lambda *args: None)
    page._on_confirm_project()
    assert calls == (["storage"] if storage else ["sync", "cleanup", "main"])
    calls.clear()
    page.basename_input.setText("other")
    page.basename_input.setText("not_confirmed")
    controller.sync_namelists()
    assert not calls


def test_remote_confirmation_syncs_only_after_directory_creation(qapp, monkeypatch):
    from openbench.remote.storage import RemoteStorage

    controller = WizardController()
    controller.storage = RemoteStorage("/remote/project", sync_engine=object())
    calls = []
    monkeypatch.setattr(
        controller, "_sync_namelists_with_storage", lambda: calls.append(controller.confirmed_output_dir)
    )
    page = PageGeneral(controller)
    page.basedir_input.set_path("/remote/project/output")
    page.basename_input.setText("demo")
    monkeypatch.setattr(page, "_create_remote_project_folder", lambda path: False)
    page._on_confirm_project()
    assert not calls
    monkeypatch.setattr(page, "_create_remote_project_folder", lambda path: True)
    page._on_confirm_project()
    assert calls == ["/remote/project/output/demo"]
