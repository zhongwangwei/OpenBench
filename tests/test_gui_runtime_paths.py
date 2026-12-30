import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest

from tests.conftest import require_qt_widgets

require_qt_widgets()

from openbench.gui.controller import WizardController  # noqa: E402
from openbench.gui.pages.page_general import PageGeneral  # noqa: E402
from openbench.gui.pages.page_runtime import PageRuntime, _LocalInstallWorker  # noqa: E402
from openbench.gui.widgets.checkbox_group import CheckboxGroup  # noqa: E402


def _runtime_page(qapp, monkeypatch):
    monkeypatch.setattr(PageRuntime, "_detect_python", lambda self: None)
    monkeypatch.setattr(PageRuntime, "_auto_load_settings", lambda self: None)
    page = PageRuntime(WizardController())
    page._auto_save_settings = lambda: None
    return page


@pytest.mark.parametrize("cores", [13, None])
def test_runtime_startup_loads_saved_profile_before_autosaving(qapp, monkeypatch, tmp_path, cores):
    import yaml

    from openbench.config.schema import DEFAULT_NUM_CORES

    path = tmp_path / "runtime_settings.yaml"
    monkeypatch.setattr("openbench.gui.pages.page_runtime.get_default_runtime_settings_path", lambda: str(path))
    monkeypatch.setattr(PageRuntime, "_detect_python", lambda self: None)
    remote = {"host": "alice@example.test", "openbench_path": "/work/saved", "num_cores": cores}
    saved = yaml.safe_dump({"execution_mode": "remote", "remote": remote})
    path.write_text(saved, encoding="utf-8")
    page = PageRuntime(WizardController())

    assert path.read_text(encoding="utf-8") == saved
    assert page.radio_remote.isChecked()
    assert page.remote_config_widget.openbench_input.text() == "/work/saved"
    assert page.controller.config["general"]["num_cores"] == (cores or DEFAULT_NUM_CORES)
    page.remote_config_widget.openbench_input.setText("/work/edited")
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["remote"]["openbench_path"] == "/work/edited"


def test_remote_settings_survive_startup_before_discovery(qapp, monkeypatch, tmp_path):
    import yaml

    from openbench.gui.remote_runner import build_remote_run_command
    from openbench.gui.widgets.remote_config import RemoteConfigWidget

    path = tmp_path / "runtime_settings.yaml"
    monkeypatch.setattr("openbench.gui.pages.page_runtime.get_default_runtime_settings_path", lambda: str(path))
    monkeypatch.setattr(PageRuntime, "_detect_python", lambda self: None)
    monkeypatch.setattr(RemoteConfigWidget, "_get_saved_credential", lambda self, host: None)
    remote = {
        "host": "alice@example.test",
        "num_cores": 192,
        "python_path": "/opt/conda/envs/clim/bin/python",
        "conda_env": "clim",
    }
    path.write_text(yaml.safe_dump({"execution_mode": "remote", "num_cores": 192, "remote": remote}), encoding="utf-8")
    page = PageRuntime(WizardController())
    widget = page.remote_config_widget
    assert page.num_cores_spin.value() == widget.num_cores_spin.value() == 192
    assert page.controller.config["general"]["num_cores"] == 192
    # The login host can have fewer cores than the selected compute node.
    manager = SimpleNamespace(is_connected=True)
    monkeypatch.setattr(widget, "_ssh_manager", manager)
    monkeypatch.setattr(widget, "_query_remote_cpu_count", lambda manager: 32)
    assert widget._finish_handshake(manager, widget._current_server_config(), (), widget.openbench_input.text())
    assert widget.num_cores_spin.value() == widget.num_cores_spin.maximum() == 32
    widget.openbench_input.setText("/work/edited")
    assert page.controller.config["general"]["num_cores"] == 32
    page.load_from_config()
    assert widget.num_cores_spin.value() == widget.num_cores_spin.maximum() == 32
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert saved["num_cores"] == 192
    profile = saved["remote"]
    assert remote.items() <= profile.items()
    cmd = build_remote_run_command(profile["python_path"], "/work/edited", "run.yaml", profile["conda_env"])
    assert "conda activate clim" in cmd


def test_remote_core_limit_tracks_login_node_and_user_edits(qapp, monkeypatch):
    from openbench.gui.pages.page_run_monitor import PageRunMonitor

    page = _runtime_page(qapp, monkeypatch)
    widget = page.remote_config_widget
    monkeypatch.setattr(widget, "_get_saved_credential", lambda host: None)
    page._apply_runtime_settings(
        {"execution_mode": "remote", "remote": {"host": "login", "num_cores": 192, "python_path": "/opt/python"}}
    )
    manager = SimpleNamespace(
        is_connected=True,
        is_jump_connected=True,
        select_main_target=lambda: None,
        disconnect_jump=lambda: None,
        disconnect=lambda: None,
    )
    widget._ssh_manager = manager
    counts = iter([64, 256])
    monkeypatch.setattr(widget, "_query_remote_cpu_count", lambda manager: next(counts))
    widget._confirmed_server_config = widget._current_server_config()

    def connect():
        node = widget._current_node_config()
        assert widget._finish_handshake(manager, widget._current_server_config(), node, widget.openbench_input.text())
        widget._confirmed_node_config = node
        widget.connection_status_changed.emit(True)

    connect()
    assert widget.num_cores_spin.maximum() == widget.num_cores_spin.value() == 64
    assert page._collect_runtime_settings()["remote"]["num_cores"] == 192
    monitor = PageRunMonitor.__new__(PageRunMonitor)
    monitor._get_ssh_manager = lambda: manager
    monkeypatch.setattr("openbench.gui.pages.page_run_monitor.RemoteRunner", lambda path, ssh, config, *a, **kw: config)
    assert monitor._create_remote_runner("run.yaml", page.controller.config["general"])["num_cores"] == 64
    widget.node_group.setChecked(True)
    widget.node_input.setText("compute")
    connect()
    assert widget.num_cores_spin.maximum() == 256
    assert widget.num_cores_spin.value() == 192
    widget.node_group.setChecked(False)
    assert widget.num_cores_spin.maximum() == widget.num_cores_spin.value() == 64
    widget.num_cores_spin.setValue(17)
    assert page._collect_runtime_settings()["remote"]["num_cores"] == 17
    widget.disconnect()
    assert widget.num_cores_spin.value() == 17
    assert widget.num_cores_spin.maximum() == 128


def test_remote_profile_switch_replaces_interpreter_and_conda_selection(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    widget = page.remote_config_widget
    monkeypatch.setattr(widget, "_get_saved_credential", lambda host: None)
    widget.set_config({"host": "a", "python_path": "/old/bin/python", "conda_env": "old"})
    widget.python_combo.addItem("/old/bin/python")
    widget.set_config({"host": "b", "python_path": "", "conda_env": ""})
    assert widget.get_config()["python_path"] == ""
    assert widget.get_config()["conda_env"] == ""
    assert widget.python_combo.findText("/old/bin/python") == -1
    assert widget.conda_combo.findText("old") == -1
    widget.set_config({"host": "b", "python_path": "/custom/bin/python", "conda_env": "custom"})
    assert widget.get_config()["conda_env"] == "custom"
    assert widget.get_config()["python_path"] == "/custom/bin/python"
    widget.set_config({"host": "b", "python_path": ""})
    assert widget.get_config()["python_path"] == ""
    assert widget.get_config()["conda_env"] == ""


@pytest.mark.parametrize("event", ["main_path", "node_path", "uncheck", "success", "no_edits"])
def test_runtime_persists_edits_during_connection_check(qapp, monkeypatch, tmp_path, event):
    from unittest.mock import Mock

    import yaml

    from openbench.gui.widgets import remote_config

    path = tmp_path / "runtime_settings.yaml"
    monkeypatch.setattr("openbench.gui.pages.page_runtime.get_default_runtime_settings_path", lambda: str(path))
    monkeypatch.setattr(PageRuntime, "_detect_python", lambda self: None)
    page = PageRuntime(WizardController())
    page.radio_remote.setChecked(True)
    widget = page.remote_config_widget
    widget._credential_manager = Mock()
    widget.host_input.setText("alice@example.test")
    widget.password_input.setText("test-secret")
    widget.openbench_input.setText("/work/before")
    manager = Mock(is_connected=True, is_jump_connected=True)
    monkeypatch.setattr(remote_config, "SSHManager", lambda **kwargs: manager)
    monkeypatch.setattr(remote_config, "call_responsive", lambda fn: fn())
    for name in ("critical", "warning", "information"):
        monkeypatch.setattr(remote_config.QMessageBox, name, lambda *args: None)
    node = event in ("node_path", "uncheck")
    if node:
        widget._ssh_manager = manager
        widget._confirmed_server_config = widget._current_server_config()
        widget._confirmed_project_path = widget.openbench_input.text()
        widget._confirmed_node_config = ()
        widget.node_group.setChecked(True)
        widget.node_input.setText("node-a")

    def probe(*args, **kwargs):
        if event == "no_edits":
            manager.is_connected = False
            return "", "", 1
        widget.num_cores_spin.setValue(17)
        if event == "uncheck":
            widget.node_group.setChecked(False)
        elif event != "success":
            widget.openbench_input.setText("/work/after")
        return "32", "", 0

    monkeypatch.setattr(remote_config, "execute_responsive", probe)
    page._switch_to_remote_storage = Mock(return_value=True)
    page._auto_save_settings = Mock(wraps=page._auto_save_settings)
    if node:
        widget._confirm_node_connection()
    else:
        widget._test_connection()

    assert page._switch_to_remote_storage.call_count == int(event == "success")
    manager.select_main_target.assert_not_called()
    if event == "no_edits":
        page._auto_save_settings.assert_not_called()
        return
    page._auto_save_settings.assert_called_once_with()
    text = path.read_text(encoding="utf-8")
    assert "test-secret" not in text
    remote = yaml.safe_load(text)["remote"]
    assert remote == page.controller.config["general"]["remote"]
    assert remote["openbench_path"] == ("/work/after" if event.endswith("_path") else "/work/before")
    assert remote["use_jump"] == (event == "node_path")
    assert remote["num_cores"] == 17


def test_runtime_python_combo_uses_item_data_for_paths_with_spaces(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    python_path = r"C:\Users\Jane Doe\miniconda3\python.exe"

    page.python_combo.clear()
    page.python_combo.addItem(f"{python_path} (miniconda3)", python_path)
    page.python_combo.setCurrentIndex(0)
    page.conda_combo.setCurrentIndex(0)

    page.save_to_config()

    assert page.controller.config["general"]["python_path"] == python_path
    assert page._collect_runtime_settings()["python_path"] == python_path


def test_typing_python_path_does_not_run_conda_subprocess(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    refreshes = []
    page._refresh_conda = lambda: refreshes.append(True)

    page._on_python_changed(r"C:\Python\python.exe")

    assert refreshes == []


def test_runtime_typed_legacy_python_display_suffix_preserves_spaced_path(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    python_path = "/tmp/Open Bench Env/bin/python"

    page.python_combo.clear()
    page.python_combo.setCurrentText(f"{python_path} (PATH)")
    page.conda_combo.setCurrentIndex(0)

    page.save_to_config()

    assert page.controller.config["general"]["python_path"] == python_path


def test_runtime_conda_selection_controls_saved_python_path(qapp, monkeypatch, tmp_path):
    page = _runtime_page(qapp, monkeypatch)
    env_path = tmp_path / "conda envs" / "openbench"

    page.conda_combo.addItem("openbench", str(env_path))
    page.conda_combo.setCurrentIndex(1)

    expected = str(env_path / ("python.exe" if sys.platform == "win32" else "bin/python"))
    assert page.controller.config["general"]["python_path"] == expected
    assert page.python_combo.currentData() == expected


def test_runtime_remote_mode_saves_remote_cpu_count(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)

    page.radio_remote.blockSignals(True)
    page.radio_remote.setChecked(True)
    page.radio_local.setChecked(False)
    page.radio_remote.blockSignals(False)
    page.remote_config_widget.num_cores_spin.setValue(12)
    page.num_cores_spin.setValue(3)

    page.save_to_config()

    assert page.controller.config["general"]["num_cores"] == 12
    assert page._collect_runtime_settings()["num_cores"] == 12


def test_runtime_remote_mode_cannot_continue_without_execution_target(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    page.radio_remote.setChecked(True)
    page.remote_config_widget.is_connected = lambda: False
    warnings = []
    monkeypatch.setattr(
        "openbench.gui.pages.page_runtime.QMessageBox.warning",
        lambda *args: warnings.append(args),
    )

    assert page.validate() is False
    assert warnings and warnings[-1][1] == "Remote Connection Required"


def test_runtime_load_remote_config_does_not_save_widget_defaults(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    loaded = {
        "execution_mode": "remote",
        "python_path": "/local/Python Env/bin/python",
        "conda_env": "",
        "local_openbench_path": "/local/OpenBench",
        "num_cores": 31,
        "remote": {
            "host": "alice@example.test",
            "auth_type": "key",
            "key_file": "/home/alice/.ssh/id_ed25519",
            "use_jump": True,
            "jump_node": "node110",
            "jump_auth": "key",
            "node_key_file": "/home/alice/.ssh/node_key",
            "num_cores": 48,
            "python_path": "/opt/conda/envs/openbench/bin/python",
            "conda_env": "",
            "openbench_path": "/work/alice/OpenBench",
        },
    }
    page.controller.config["general"].update(deepcopy(loaded))

    page.load_from_config()

    for key, value in loaded.items():
        assert page.controller.config["general"][key] == value
    remote = page.remote_config_widget.get_config()
    assert remote["host"] == loaded["remote"]["host"]
    assert remote["python_path"] == loaded["remote"]["python_path"]
    assert remote["openbench_path"] == loaded["remote"]["openbench_path"]
    assert remote["num_cores"] == loaded["remote"]["num_cores"]


def test_runtime_apply_settings_does_not_autosave_partial_remote_defaults(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    autosaves = []
    page._auto_save_settings = lambda: autosaves.append(deepcopy(page._collect_runtime_settings()))
    settings = {
        "execution_mode": "remote",
        "python_path": "/local/Python Env/bin/python",
        "local_openbench_path": "/local/OpenBench",
        "num_cores": 8,
        "remote": {
            "host": "alice@example.test",
            "num_cores": 40,
            "python_path": "/opt/conda/envs/openbench/bin/python",
            "openbench_path": "/work/alice/OpenBench",
        },
    }

    page._apply_runtime_settings(settings)

    assert autosaves == []
    assert page.controller.config["general"]["remote"]["host"] == "alice@example.test"
    assert page.controller.config["general"]["remote"]["python_path"] == "/opt/conda/envs/openbench/bin/python"
    assert page.controller.config["general"]["num_cores"] == 40


def test_switching_local_aborts_when_storage_switch_fails(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    events = []
    page.radio_remote.setChecked(True)
    page.remote_config_widget.host_input.setText("alice@example.test")
    page.remote_config_widget.openbench_input.setText("/work/alice/OpenBench")
    page.remote_config_widget.get_ssh_manager = lambda: object()
    page.remote_config_widget.disconnect = lambda: events.append("disconnect")
    page.remote_config_widget.reset_to_defaults = lambda: events.append("reset")
    page._switch_to_local_storage = lambda: False
    page._auto_save_settings = lambda: events.append("save")

    page.radio_local.setChecked(True)

    assert page.radio_remote.isChecked()
    assert page.remote_config_widget.host_input.text() == "alice@example.test"
    assert "disconnect" not in events
    assert "reset" not in events


@pytest.mark.parametrize("active_attr", ["_install_flow_active", "_handshake_active"])
def test_switching_local_is_blocked_while_remote_setup_is_active(qapp, monkeypatch, active_attr):
    page = _runtime_page(qapp, monkeypatch)
    events = []
    page.radio_remote.setChecked(True)
    setattr(page.remote_config_widget, active_attr, True)
    page.remote_config_widget.prepare_target_change = lambda: events.append("flush") or True
    page.remote_config_widget.disconnect = lambda: events.append("disconnect")
    page.remote_config_widget.reset_to_defaults = lambda: events.append("reset")
    page._switch_to_local_storage = lambda: events.append("switch") or True

    page.radio_local.setChecked(True)

    assert page.radio_remote.isChecked()
    assert not page.radio_local.isChecked()
    assert events == []


def test_switching_local_does_not_run_remote_target_change_callback(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    events = []
    page.radio_remote.setChecked(True)
    page.remote_config_widget.prepare_target_change = lambda: events.append("flush") or True
    page.remote_config_widget.get_ssh_manager = lambda: None
    page.remote_config_widget.reset_to_defaults = lambda: events.append("reset")
    page._switch_to_local_storage = lambda: events.append("switch") or True

    page.radio_local.setChecked(True)

    assert page.radio_local.isChecked()
    assert "flush" not in events
    assert events == ["switch"]


def test_connection_success_switches_to_remote_and_saves(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    page.remote_config_widget.host_input.setText("alice@example.test")
    page.remote_config_widget.openbench_input.setText("/work/alice/OpenBench")
    page.remote_config_widget.get_ssh_manager = lambda: SimpleNamespace(is_connected=True)
    page._switch_to_remote_storage = lambda: True

    page._on_connection_status_changed(True)

    assert page.radio_remote.isChecked()
    assert page.controller.config["general"]["execution_mode"] == "remote"
    assert page.controller.config["general"]["remote"]["host"] == "alice@example.test"
    assert page.controller.config["general"]["remote"]["openbench_path"] == "/work/alice/OpenBench"


def test_remote_storage_setup_failure_disconnects_candidate_without_claiming_local(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    events = []
    page.radio_remote.setChecked(True)
    page.remote_config_widget.get_ssh_manager = lambda: object()

    def disconnect():
        events.append("disconnect")
        page._on_connection_status_changed(False)

    page.remote_config_widget.disconnect = disconnect
    page._switch_to_remote_storage = lambda: False

    page._on_connection_status_changed(True)

    assert page.radio_remote.isChecked()
    assert not page.radio_local.isChecked()
    assert page.controller.ssh_manager is None
    assert events == ["disconnect"]


def test_remote_target_change_is_blocked_while_evaluation_is_running(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    warnings = []
    runner = SimpleNamespace(isRunning=lambda: True)
    main_window = SimpleNamespace(
        pages={
            "preview": SimpleNamespace(_export_in_progress=False),
            "run_monitor": SimpleNamespace(_runner=runner, _last_run_is_remote=True),
        }
    )
    page._get_main_window = lambda: main_window
    monkeypatch.setattr(
        "openbench.gui.pages.page_runtime.QMessageBox.warning",
        lambda *args: warnings.append(args),
    )

    assert page._remote_activity_blocks_target_change() is True
    assert warnings[-1][1] == "Remote Run Active"


def test_switching_local_flushes_storage_before_widget_disconnect():
    events = []
    page = PageRuntime.__new__(PageRuntime)
    page.radio_local = SimpleNamespace(isChecked=lambda: True)
    page.parallel_group = SimpleNamespace(show=lambda: None)
    page.local_env_group = SimpleNamespace(show=lambda: None)
    page.cpu_available_label = SimpleNamespace(setText=lambda text: None)
    page.remote_config_widget = SimpleNamespace(
        hide=lambda: None,
        get_ssh_manager=lambda: object(),
        disconnect=lambda: events.append("disconnect"),
        reset_to_defaults=lambda: events.append("reset"),
    )
    page._remote_activity_blocks_target_change = lambda: False
    page._switch_to_local_storage = lambda: events.append("flush-and-switch") or True
    page._on_config_changed = lambda: events.append("save")

    page._on_execution_mode_changed(True)

    assert events == ["flush-and-switch", "disconnect", "save"]


def test_local_install_commands_include_editable_install_with_selected_python(qapp, monkeypatch, tmp_path):
    page = _runtime_page(qapp, monkeypatch)
    install_path = tmp_path / "Open Bench"
    python_path = tmp_path / "Python Env" / "bin" / "python"

    page.python_combo.clear()
    page.python_combo.addItem(f"{python_path} (selected)", str(python_path))
    page.python_combo.setCurrentIndex(0)

    commands, starting = page._build_local_install_commands(str(install_path), "https://example.test/repo.git", False)

    assert starting == "Cloning from https://example.test/repo.git..."
    assert commands == [
        ["git", "clone", "--progress", "https://example.test/repo.git", str(install_path)],
        [str(python_path), "-m", "pip", "install", "-e", str(install_path)],
    ]


def test_local_install_worker_returns_failure_when_editable_install_fails(qapp, monkeypatch):
    import subprocess

    calls = []

    class FakeProcess:
        def __init__(self, cmd, returncode):
            self.cmd = cmd
            self.stdout = [f"ran {cmd[0]}\n"]
            self.returncode = returncode
            self.terminated = False

        def wait(self):
            return self.returncode

        def terminate(self):
            self.terminated = True

    returncodes = iter([0, 23])

    def fake_popen(cmd, **_kwargs):
        calls.append(cmd)
        return FakeProcess(cmd, next(returncodes))

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    worker = _LocalInstallWorker([["git", "pull"], ["python", "-m", "pip", "install", "-e", "."]])
    results = []
    worker.finished_with_result.connect(results.append)

    worker.run()

    assert calls == [["git", "pull"], ["python", "-m", "pip", "install", "-e", "."]]
    assert results == [23]


def test_general_load_from_config_does_not_write_stale_defaults(qapp, tmp_path):
    controller = WizardController()
    page = PageGeneral(controller)
    controller.config = {
        "general": {
            "basename": "loaded",
            "basedir": str(tmp_path),
            "syear": 1999,
            "eyear": 2001,
            "min_year": 2.5,
            "min_lat": -10.0,
            "max_lat": 50.0,
            "min_lon": 20.0,
            "max_lon": 130.0,
            "compare_tim_res": "day",
            "compare_grid_res": 0.25,
            "compare_tzone": 8.0,
            "time_alignment": "strict",
            "evaluation": True,
            "comparison": False,
            "statistics": True,
            "debug_mode": True,
            "generate_report": False,
            "only_drawing": True,
            "IGBP_groupby": False,
            "PFT_groupby": False,
            "Climate_zone_groupby": False,
            "unified_mask": False,
            "station_plots": False,
            "num_cores": 7,
            "weight": "area",
            "io": {"netcdf_compression": True, "mfdataset_batch_size": 0},
            "dask": {
                "enabled": True,
                "n_workers": 2,
                "threads_per_worker": 3,
                "processes": False,
                "memory_limit": "1GB",
            },
        },
        "evaluation_items": {},
        "ref_data": {"general": {}, "def_nml": {}},
        "sim_data": {"general": {}, "def_nml": {}},
        "metrics": {},
        "scores": {},
        "comparisons": {},
        "statistics": {},
    }
    before = deepcopy(controller.config["general"])
    sync_calls = []
    controller.sync_namelists = lambda *args, **kwargs: sync_calls.append((args, kwargs))

    page.load_from_config()

    assert controller.config["general"] == before
    assert sync_calls == []
    assert page.weight_combo.currentText() == "area"
    assert page.num_cores_spin.value() == 7


def test_general_project_fields_expand_cross_platform(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QFormLayout, QGroupBox, QSizePolicy

    controller = WizardController()
    page = PageGeneral(controller)
    project_group = next(group for group in page.findChildren(QGroupBox) if group.title() == "Project Information")
    layout = project_group.layout()

    assert layout.fieldGrowthPolicy() == QFormLayout.AllNonFixedFieldsGrow
    assert layout.labelAlignment() & Qt.AlignLeft
    assert page.basedir_input.sizePolicy().horizontalPolicy() == QSizePolicy.Expanding


def test_checkbox_group_set_selection_clears_items_not_in_selection(qapp):
    group = CheckboxGroup({"Group": ["a", "b", "c"]})
    group.set_selection({"a": True, "b": True, "c": True})

    group.set_selection({"b": True})

    assert group.get_selection() == {"a": False, "b": True, "c": False}


def test_general_load_from_config_expands_remote_tilde_basedir(qapp, monkeypatch):
    from openbench.gui.pages import page_general as page_general_module
    from openbench.remote.storage import RemoteStorage

    class SSH:
        is_connected = True

        def _get_home_dir(self):
            return "/home/alice"

        def get_active_client(self):
            return object()

    controller = WizardController()
    controller.config["general"].update(
        {"basename": "demo", "basedir": "~/runs", "remote": {"openbench_path": "~/OpenBench"}}
    )
    controller.storage = RemoteStorage("/home/alice/OpenBench", sync_engine=object())
    controller.ssh_manager = SSH()
    page = PageGeneral(controller)
    monkeypatch.setattr(page_general_module, "get_remote_ssh_manager", lambda _controller: controller.ssh_manager)
    page.load_from_config()

    assert page.basedir_input.path() == "/home/alice/runs"


@pytest.mark.parametrize(
    "basedir",
    ["G:/OpenBench/output", r"C:\OpenBench\output", r"\\server\share\output", "//server/share/output"],
)
def test_general_load_from_config_drops_windows_basedir_in_remote_mode(qapp, monkeypatch, basedir):
    from openbench.gui.pages import page_general as page_general_module
    from openbench.remote.storage import RemoteStorage

    controller = WizardController()
    controller.config["general"].update(
        {"basename": "demo", "basedir": basedir, "remote": {"openbench_path": "/home/alice/OpenBench"}}
    )
    controller.storage = RemoteStorage("/home/alice/OpenBench", sync_engine=object())
    page = PageGeneral(controller)
    monkeypatch.setattr(page_general_module, "get_remote_ssh_manager", lambda _controller: None)
    page.load_from_config()

    assert page.basedir_input.path() == "/home/alice/OpenBench/output"


def test_general_load_keeps_remote_unix_basedir_on_windows_client(qapp, monkeypatch):
    from openbench.gui import path_utils
    from openbench.gui.pages import page_general as page_general_module
    from openbench.remote.storage import RemoteStorage

    monkeypatch.setattr(path_utils.sys, "platform", "win32")
    controller = WizardController()
    controller.config["general"].update(
        {
            "basename": "demo",
            "basedir": "/scratch/openbench/output",
            "remote": {"openbench_path": "/home/alice/OpenBench"},
        }
    )
    controller.storage = RemoteStorage("/home/alice/OpenBench", sync_engine=object())
    page = PageGeneral(controller)
    monkeypatch.setattr(page_general_module, "get_remote_ssh_manager", lambda _controller: None)

    page.load_from_config()

    assert page.basedir_input.path() == "/scratch/openbench/output"


def test_runtime_prepare_remote_target_change_blocks_pending_sync(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    warnings = []
    monkeypatch.setattr(
        "openbench.gui.pages.page_runtime.QMessageBox.warning",
        lambda parent, title, message: warnings.append((title, message)),
    )
    sync = SimpleNamespace(get_pending_count=lambda: 2)
    main = SimpleNamespace(_current_sync_engine=lambda: sync)
    page._get_main_window = lambda: main

    assert page._prepare_remote_target_change() is False
    assert warnings and warnings[-1][0] == "Remote Sync Pending"


def test_runtime_prepare_remote_target_change_cleans_storage_when_synced(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    events = []
    sync = SimpleNamespace(get_pending_count=lambda: 0)
    main = SimpleNamespace(
        _current_sync_engine=lambda: sync,
        _cleanup_remote_storage=lambda **kwargs: events.append(kwargs) or True,
    )
    page._get_main_window = lambda: main

    assert page._prepare_remote_target_change() is True
    assert events == [{"sync_pending": False, "disconnect_ssh": False}]


def test_runtime_prepare_remote_target_change_freezes_before_cleanup(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    events = []
    sync = SimpleNamespace(freeze_if_synced=lambda: events.append("freeze") or True)
    main = SimpleNamespace(
        _current_sync_engine=lambda: sync,
        _cleanup_remote_storage=lambda **kwargs: events.append(("cleanup", kwargs)) or True,
    )
    page._get_main_window = lambda: main

    assert page._prepare_remote_target_change() is True
    assert events == ["freeze", ("cleanup", {"sync_pending": False, "disconnect_ssh": False})]


def test_runtime_prepare_remote_target_change_thaws_after_cleanup_failure(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    events = []
    sync = SimpleNamespace(
        freeze_if_synced=lambda: events.append("freeze") or True,
        thaw=lambda: events.append("thaw"),
    )
    main = SimpleNamespace(
        _current_sync_engine=lambda: sync,
        _cleanup_remote_storage=lambda **kwargs: events.append("cleanup") or False,
    )
    page._get_main_window = lambda: main

    assert page._prepare_remote_target_change() is False
    assert events == ["freeze", "cleanup", "thaw"]


def test_runtime_prepare_remote_target_change_preserves_offline_pending_sync(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    events = []
    sync = SimpleNamespace(
        freeze_if_synced=lambda: False,
        is_bound_target_active=lambda: False,
        freeze=lambda: events.append("freeze-pending"),
    )
    main = SimpleNamespace(
        _current_sync_engine=lambda: sync,
        _cleanup_remote_storage=lambda **kwargs: events.append(("cleanup", kwargs)) or True,
    )
    page._get_main_window = lambda: main

    assert page._prepare_remote_target_change() is True
    assert events == ["freeze-pending"]


def test_switch_to_remote_storage_rejects_blank_openbench_path(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    warnings = []
    page.remote_config_widget.get_ssh_manager = lambda: object()
    page.remote_config_widget.get_config = lambda: {"openbench_path": ""}
    page._get_main_window = lambda: SimpleNamespace(
        setup_remote_storage=lambda *_args: (_ for _ in ()).throw(AssertionError("must not set up blank path"))
    )
    monkeypatch.setattr(
        "openbench.gui.pages.page_runtime.QMessageBox.warning",
        lambda parent, title, message: warnings.append((title, message)),
    )

    assert page._switch_to_remote_storage() is False
    assert warnings == [("Remote OpenBench Not Configured", "Set the remote OpenBench path first.")]


def test_switching_modes_preserves_local_and_remote_settings(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    page.local_openbench_input.setText("/local/OpenBench")
    page.remote_config_widget.host_input.setText("alice@example.test")
    page.remote_config_widget.openbench_input.setText("/remote/OpenBench")
    page.remote_config_widget.get_ssh_manager = lambda: None
    page._switch_to_local_storage = lambda: True

    page.radio_remote.setChecked(True)
    assert page.local_openbench_input.text() == "/local/OpenBench"

    page.radio_local.setChecked(True)
    assert page.remote_config_widget.host_input.text() == "alice@example.test"
    assert page.remote_config_widget.openbench_input.text() == "/remote/OpenBench"
    assert page._collect_runtime_settings()["remote"]["host"] == "alice@example.test"


def test_runtime_prepare_remote_target_change_blocks_preview_export(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    warnings = []
    page._get_main_window = lambda: SimpleNamespace(pages={"preview": SimpleNamespace(_export_in_progress=True)})
    monkeypatch.setattr(
        "openbench.gui.pages.page_runtime.QMessageBox.warning",
        lambda parent, title, message: warnings.append((title, message)),
    )

    assert page._prepare_remote_target_change() is False
    assert warnings == [
        (
            "Remote Export Active",
            "Remote export is still in progress. Wait for it to finish before changing the remote target.",
        )
    ]


def test_switching_local_is_blocked_during_remote_preview_export(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    page.radio_remote.setChecked(True)
    page._get_main_window = lambda: SimpleNamespace(pages={"preview": SimpleNamespace(_export_in_progress=True)})
    switches = []
    page._switch_to_local_storage = lambda: switches.append(True) or True
    monkeypatch.setattr("openbench.gui.pages.page_runtime.QMessageBox.warning", lambda *_args: None)

    page.radio_local.setChecked(True)

    assert page.radio_remote.isChecked()
    assert switches == []


def test_runtime_prepare_remote_target_change_blocks_active_remote_run(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    warnings = []
    runner = SimpleNamespace(isRunning=lambda: True)
    page._get_main_window = lambda: SimpleNamespace(
        pages={"run_monitor": SimpleNamespace(_runner=runner, _last_run_is_remote=True)}
    )
    monkeypatch.setattr(
        "openbench.gui.pages.page_runtime.QMessageBox.warning",
        lambda parent, title, message: warnings.append((title, message)),
    )

    assert page._prepare_remote_target_change() is False
    assert warnings == [
        ("Remote Run Active", "Remote evaluation is still running. Stop it before changing the remote target.")
    ]


def test_switching_local_is_blocked_during_active_remote_run(qapp, monkeypatch):
    page = _runtime_page(qapp, monkeypatch)
    page.radio_remote.setChecked(True)
    runner = SimpleNamespace(isRunning=lambda: True)
    page._get_main_window = lambda: SimpleNamespace(
        pages={"run_monitor": SimpleNamespace(_runner=runner, _last_run_is_remote=True)}
    )
    switches = []
    page._switch_to_local_storage = lambda: switches.append(True) or True
    monkeypatch.setattr("openbench.gui.pages.page_runtime.QMessageBox.warning", lambda *_args: None)

    page.radio_local.setChecked(True)

    assert page.radio_remote.isChecked()
    assert switches == []


@pytest.mark.parametrize("configured", [None, 0, 6, 192])
def test_runtime_preserves_local_auto_or_explicit_worker_setting(qapp, monkeypatch, tmp_path, configured):
    import yaml

    from openbench.gui.config_manager import ConfigManager

    runtime = _runtime_page(qapp, monkeypatch)
    assert runtime.num_cores_spin.value() == 0
    assert runtime.num_cores_spin.text() == "Auto"
    manager = ConfigManager()
    project = {"name": "case", "output_dir": str(tmp_path), "num_cores": configured}
    cfg = manager.unified_to_gui_config({"project": project, "evaluation": {"variables": ["Streamflow"]}})
    runtime.controller.config = cfg
    runtime.load_from_config()
    assert runtime.num_cores_spin.value() == (configured or 0)
    runtime.save_to_config()
    general = PageGeneral(runtime.controller)
    general.load_from_config()
    general._save_to_config_no_sync()
    result = yaml.safe_load(manager.generate_config_yaml(runtime.controller.config))
    assert result["project"].get("num_cores") == (configured or None)
    runtime.num_cores_spin.setValue(3)
    general._save_to_config_no_sync()
    assert runtime.controller.config["general"]["num_cores"] == 3
