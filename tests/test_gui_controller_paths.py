import os
from types import SimpleNamespace

import pytest

from tests.conftest import require_qt_widgets

require_qt_widgets()

from openbench.gui.controller import WizardController  # noqa: E402
from openbench.remote.storage import LocalStorage, RemoteStorage  # noqa: E402
from tests.gui_fakes import FakeLineEdit  # noqa: E402


def _controller(config, storage=None, project_root=""):
    controller = WizardController.__new__(WizardController)
    controller._config = config
    controller._storage = storage
    controller._project_root = project_root
    return controller


def test_new_local_projects_defer_worker_sizing_to_runner():
    controller = WizardController.__new__(WizardController)

    assert controller._default_config()["general"]["num_cores"] == 0


def test_remote_default_output_dir_uses_remote_openbench_path_not_local_root():
    controller = _controller(
        {
            "general": {
                "basename": "demo",
                "basedir": "./output",
                "remote": {"openbench_path": "/remote/openbench"},
            }
        },
        storage=RemoteStorage("/remote/openbench", sync_engine=object()),
        project_root="/local/source/tree",
    )

    assert controller.get_output_dir() == "/remote/openbench/output/demo"


def test_remote_relative_output_dir_uses_remote_storage_root_when_openbench_path_missing():
    controller = _controller(
        {"general": {"basename": "demo", "basedir": "runs"}},
        storage=RemoteStorage("/remote/project", sync_engine=object()),
        project_root="/local/source/tree",
    )

    assert controller.get_output_dir() == "/remote/project/runs/demo"


def test_local_relative_output_dir_uses_selected_relative_basedir():
    controller = _controller(
        {"general": {"basename": "demo", "basedir": "runs"}},
        storage=LocalStorage("/local/source/tree"),
        project_root="/local/source/tree",
    )

    assert controller.get_output_dir() == os.path.join("/local/source/tree", "runs", "demo")


class FakeBrowseSSH:
    is_connected = True

    def __init__(self, existing_dirs=(), home="/home/me"):
        self._existing = set(existing_dirs)
        self._home = home
        self.commands = []

    def execute(self, command, timeout=30):
        import shlex

        self.commands.append(command)
        if command.startswith("for p in "):
            # Emulate the compound probe: first listed candidate that exists
            # wins; "$HOME" expands to the remote home.
            listed = command[len("for p in ") :].split(";", 1)[0]
            for candidate in shlex.split(listed):
                candidate = candidate.replace("$HOME", self._home)
                if candidate in self._existing:
                    return candidate, "", 0
            return "/", "", 0
        if command.startswith("test -d "):
            path = command[len("test -d ") :].strip().strip("'\"")
            return "", "", (0 if path in self._existing else 1)
        return "", "", 1

    def _get_home_dir(self):
        return self._home


def _remote_controller(config=None):
    return _controller(
        config or {"general": {"remote": {"openbench_path": "/remote/openbench"}}},
        storage=RemoteStorage("/remote/openbench", sync_engine=object()),
    )


def _fail_local_dialog(*args, **kwargs):
    raise AssertionError("used local file dialog")


def test_pick_remote_path_returns_emitted_path(qapp, monkeypatch):
    from PySide6.QtCore import QTimer, Signal
    from PySide6.QtWidgets import QWidget

    from openbench.gui import path_utils
    from openbench.gui.widgets import remote_config

    created = []

    class StubBrowser(QWidget):
        file_selected = Signal(str)

        def __init__(self, ssh_manager, start_path, parent=None, select_dirs=False):
            super().__init__(parent)
            created.append({"start": start_path, "select_dirs": select_dirs})
            QTimer.singleShot(0, lambda: self.file_selected.emit("/remote/chosen"))

    monkeypatch.setattr(remote_config, "RemoteFileBrowser", StubBrowser)

    result = path_utils.pick_remote_path(object(), None, "Pick", "/start", select_dirs=False)

    assert result == "/remote/chosen"
    assert created == [{"start": "/start", "select_dirs": False}]


def test_pick_remote_path_returns_empty_when_dialog_cancelled(qapp, monkeypatch):
    from PySide6.QtCore import QTimer, Signal
    from PySide6.QtWidgets import QWidget

    from openbench.gui import path_utils
    from openbench.gui.widgets import remote_config

    class StubBrowser(QWidget):
        file_selected = Signal(str)

        def __init__(self, ssh_manager, start_path, parent=None, select_dirs=False):
            super().__init__(parent)
            QTimer.singleShot(0, lambda: self.parent().reject())

    monkeypatch.setattr(remote_config, "RemoteFileBrowser", StubBrowser)

    assert path_utils.pick_remote_path(object(), None, "Pick", "/start") == ""


def test_remote_start_path_keeps_existing_remote_current_path():
    from openbench.gui import path_utils

    ssh = FakeBrowseSSH(existing_dirs=["/remote/data"])

    start = path_utils._resolve_remote_start_path(_remote_controller(), ssh, "/remote/data")

    assert start == "/remote/data"
    # All candidates are probed in ONE compound round trip.
    assert len(ssh.commands) == 1
    assert ssh.commands[0].startswith("for p in ")


def test_remote_start_path_falls_back_when_current_path_is_stale():
    from openbench.gui import path_utils

    ssh = FakeBrowseSSH(existing_dirs=["/remote/openbench"])

    start = path_utils._resolve_remote_start_path(_remote_controller(), ssh, "C:\\old\\local\\path")

    assert start == "/remote/openbench"
    assert len(ssh.commands) == 1


def test_remote_start_path_skips_stale_openbench_path():
    from openbench.gui import path_utils

    ssh = FakeBrowseSSH(existing_dirs=["/home/me"])

    start = path_utils._resolve_remote_start_path(_remote_controller(), ssh, "")

    assert start == "/home/me"
    assert len(ssh.commands) == 1


def test_remote_start_path_falls_back_to_root_when_everything_is_stale():
    from openbench.gui import path_utils

    ssh = FakeBrowseSSH()

    start = path_utils._resolve_remote_start_path(_remote_controller(), ssh, "")

    assert start == "/"
    assert len(ssh.commands) == 1


def test_remote_directory_exists_propagates_connection_loss():
    from openbench.gui import path_utils
    from openbench.remote.ssh import SSHConnectionError

    class DeadSSH:
        def execute(self, command, timeout=30):
            raise SSHConnectionError("session dropped")

    # 'Connection lost' must not be folded into 'directory does not exist' —
    # callers turn that into a misleading 'not found' message.
    with pytest.raises(SSHConnectionError):
        path_utils._remote_directory_exists(DeadSSH(), "/remote/data")


def test_remote_start_path_survives_null_remote_config_section():
    from openbench.gui import path_utils

    controller = _remote_controller({"general": {"remote": None}})

    start = path_utils._resolve_remote_start_path(controller, FakeBrowseSSH(existing_dirs=["/home/me"]), "")

    assert start == "/home/me"


def test_controller_remote_settings_tolerates_null_yaml_sections():
    assert _controller({"general": {"remote": None}}).remote_settings() == {}
    assert _controller({"general": None}).remote_settings() == {}
    assert _controller({}).remote_settings() == {}
    assert _controller({"general": {"remote": {"openbench_path": "/r"}}}).remote_settings() == {"openbench_path": "/r"}


def test_remote_output_dir_survives_null_remote_section():
    controller = _controller(
        {"general": {"basename": "demo", "basedir": "runs", "remote": None}},
        storage=RemoteStorage("/remote/project", sync_engine=object()),
        project_root="/local/source/tree",
    )

    assert controller.get_output_dir() == "/remote/project/runs/demo"


def test_browse_remote_directory_warns_with_reconnect_guidance_when_disconnected(monkeypatch):
    from openbench.gui import path_utils

    warnings = []
    monkeypatch.setattr(
        "PySide6.QtWidgets.QMessageBox.warning",
        lambda parent, title, message: warnings.append((title, message)),
    )
    controller = _remote_controller()
    controller._ssh_manager = None

    assert path_utils.browse_remote_directory(controller, None, "Pick") == ""
    assert warnings and "Runtime Environment" in warnings[0][1]


def test_remote_manager_does_not_fall_back_to_login_host_when_target_is_unconfirmed():
    from openbench.gui.path_utils import get_remote_ssh_manager

    login_manager = FakeBrowseSSH()
    remote_widget = SimpleNamespace(is_connected=lambda: False, get_ssh_manager=lambda: login_manager)
    parent = SimpleNamespace(pages={"runtime": SimpleNamespace(remote_config_widget=remote_widget)})
    controller = SimpleNamespace(
        storage=RemoteStorage("/remote/project", sync_engine=object()),
        ssh_manager=login_manager,
        parent=lambda: parent,
    )

    assert get_remote_ssh_manager(controller) is None


def test_browse_directory_routes_remote_mode_to_remote_browser(monkeypatch):
    from openbench.gui import path_utils

    monkeypatch.setattr("PySide6.QtWidgets.QFileDialog.getExistingDirectory", _fail_local_dialog)
    monkeypatch.setattr(path_utils, "browse_remote_directory", lambda *args, **kwargs: "/remote/picked")

    assert path_utils.browse_directory(_remote_controller(), None, "Pick", "") == "/remote/picked"


def test_browse_directory_routes_local_mode_to_local_dialog(monkeypatch):
    from openbench.gui import path_utils

    controller = _controller({"general": {}}, storage=LocalStorage("/local/tree"))
    captured = {}

    def fake_dialog(parent, title, directory="", *args, **kwargs):
        captured["args"] = (title, directory)
        return "/local/picked"

    monkeypatch.setattr("PySide6.QtWidgets.QFileDialog.getExistingDirectory", fake_dialog)

    assert path_utils.browse_directory(controller, None, "Pick", "/local/current") == "/local/picked"
    assert captured["args"] == ("Pick", "/local/current")


def _page_browse_routes_through_shared_helper(monkeypatch, page_module_name, page_class_name, input_attr, method_name):
    import importlib

    page_module = importlib.import_module(f"openbench.gui.pages.{page_module_name}")
    page_class = getattr(page_module, page_class_name)

    controller = _remote_controller()
    controller._ssh_manager = None
    page = page_class.__new__(page_class)
    page.controller = controller
    setattr(page, input_attr, FakeLineEdit())
    getattr(page, input_attr).setText("/old/value")

    monkeypatch.setattr("PySide6.QtWidgets.QFileDialog.getExistingDirectory", _fail_local_dialog)
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.warning", lambda *args: None)
    captured = {}

    def fake_browse(controller, parent, title, current_path=""):
        captured["args"] = (controller, title, current_path)
        return "/remote/picked"

    monkeypatch.setattr(page_module, "browse_directory", fake_browse)

    getattr(page, method_name)()

    return controller, captured, getattr(page, input_attr).text()


def test_remote_sim_browse_routes_through_shared_browse_directory(monkeypatch):
    controller, captured, text = _page_browse_routes_through_shared_helper(
        monkeypatch, "page_sim_data", "PageSimData", "_root_input", "_browse_root"
    )

    assert captured.get("args") == (controller, "Select Simulation Root Directory", "/old/value")
    assert text == "/remote/picked"


def test_remote_ref_browse_routes_through_shared_browse_directory(monkeypatch):
    controller, captured, text = _page_browse_routes_through_shared_helper(
        monkeypatch, "page_ref_data", "PageRefData", "data_root_input", "_browse_data_root"
    )

    assert captured.get("args") == (controller, "Select Reference Scan Root", "/old/value")
    assert text == "/remote/picked"


def test_registry_root_browse_routes_through_shared_browse_directory(monkeypatch):
    controller, captured, text = _page_browse_routes_through_shared_helper(
        monkeypatch, "page_registry", "PageRegistry", "ds_root_dir", "_browse_ds_root"
    )

    assert captured.get("args") == (controller, "Select root_dir", "/old/value")
    assert text == "/remote/picked"


def test_general_output_browse_routes_through_shared_browse_directory(monkeypatch):
    from openbench.gui.pages import page_general
    from openbench.gui.pages.page_general import PageGeneral

    controller = _remote_controller()
    controller._ssh_manager = None
    page = PageGeneral.__new__(PageGeneral)
    page.controller = controller

    class FakePathSelector:
        def __init__(self):
            self.value = "/old/output"

        def path(self):
            return self.value

        def set_path(self, value):
            self.value = value

    page.basedir_input = FakePathSelector()

    monkeypatch.setattr("PySide6.QtWidgets.QFileDialog.getExistingDirectory", _fail_local_dialog)
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.warning", lambda *args: None)
    captured = {}

    def fake_browse(controller, parent, title, current_path=""):
        captured["args"] = (controller, title, current_path)
        return "/remote/output"

    monkeypatch.setattr(page_general, "browse_directory", fake_browse)

    page._browse_output_directory()

    assert captured.get("args") == (controller, "Select Output Directory", "/old/output")
    assert page.basedir_input.path() == "/remote/output"


def test_remote_storage_setup_expands_tilde_project_dir(monkeypatch):
    from openbench.gui.main_window import MainWindow

    class SSH:
        def _get_home_dir(self):
            return "/home/alice"

    class Sync:
        def __init__(self, ssh, project_dir):
            self.project_dir = project_dir
            self.started = False

        def start_background_sync(self):
            self.started = True

    window = MainWindow.__new__(MainWindow)
    window.controller = _controller({"general": {}}, storage=None)
    window._sync_status = None
    window._current_sync_engine = lambda: None
    window._cleanup_remote_storage = lambda sync_pending=True, disconnect_ssh=False: True
    window._setup_sync_status = lambda sync: None
    reloads = []
    window.pages = {"general": SimpleNamespace(load_from_config=lambda: reloads.append(True))}
    monkeypatch.setattr("openbench.remote.sync.SyncEngine", Sync)

    assert window.setup_remote_storage(SSH(), "~/OpenBench") is True
    assert window.controller.storage.project_dir == "/home/alice/OpenBench"
    assert window.controller.config["general"]["basedir"] == "/home/alice/OpenBench/output"
    assert reloads == [True]


def test_local_storage_restores_local_output_directory():
    from openbench.gui.main_window import MainWindow

    window = MainWindow.__new__(MainWindow)
    window.controller = _controller(
        {"general": {"basedir": "/remote/OpenBench/output"}},
        storage=RemoteStorage("/remote/OpenBench", sync_engine=object()),
    )
    window._cleanup_remote_storage = lambda **_kwargs: True
    window._sync_status = None
    reloads = []
    window.pages = {"general": SimpleNamespace(load_from_config=lambda: reloads.append(True))}

    assert window.setup_local_storage("/local/OpenBench") is True
    assert window.controller.config["general"]["basedir"] == os.path.join("/local/OpenBench", "output")
    assert reloads == [True]


def test_remote_output_dir_expands_tilde_basedir_with_connected_ssh():
    class SSH:
        def _get_home_dir(self):
            return "/home/alice"

    controller = _controller(
        {"general": {"basename": "demo", "basedir": "~/runs", "remote": {"openbench_path": "/remote/openbench"}}},
        storage=RemoteStorage("/remote/project", sync_engine=object()),
        project_root="/local/source/tree",
    )
    controller._ssh_manager = SSH()

    assert controller.get_output_dir() == "/home/alice/runs/demo"


def test_remote_output_dir_keeps_dot_relative_basedir_under_openbench_root():
    controller = _controller(
        {"general": {"basename": "demo", "basedir": "./runs", "remote": {"openbench_path": "/remote/openbench"}}},
        storage=RemoteStorage("/remote/project", sync_engine=object()),
        project_root="/local/source/tree",
    )

    assert controller.get_output_dir() == "/remote/openbench/runs/demo"


@pytest.mark.parametrize(
    "basedir",
    ["G:/OpenBench/output", r"C:\OpenBench\output", r"\\server\share\output", "//server/share/output"],
)
def test_remote_output_dir_drops_windows_basedir_instead_of_joining_it(basedir):
    controller = _controller(
        {"general": {"basename": "demo", "basedir": basedir, "remote": {"openbench_path": "/remote/openbench"}}},
        storage=RemoteStorage("/remote/project", sync_engine=object()),
        project_root="/local/source/tree",
    )

    assert controller.get_output_dir() == "/remote/openbench/output/demo"


def test_remote_output_dir_keeps_unix_basedir_on_windows_client(monkeypatch):
    from openbench.gui import path_utils

    monkeypatch.setattr(path_utils.sys, "platform", "win32")
    controller = _controller(
        {
            "general": {
                "basename": "demo",
                "basedir": "/scratch/openbench/output",
                "remote": {"openbench_path": "/remote/openbench"},
            }
        },
        storage=RemoteStorage("/remote/project", sync_engine=object()),
        project_root="C:/local/source/tree",
    )

    assert controller.get_output_dir() == "/scratch/openbench/output/demo"


def test_local_output_dir_keeps_windows_like_basedir_behavior_unchanged():
    controller = _controller(
        {"general": {"basename": "demo", "basedir": "G:/OpenBench/output"}},
        storage=LocalStorage("/local/source/tree"),
        project_root="/local/source/tree",
    )

    assert controller.get_output_dir() == os.path.join("/local/source/tree", "G:/OpenBench/output", "demo")


def test_remote_namelist_autosync_does_not_mirror_external_absolute_output_under_storage_root():
    class Sync:
        def __init__(self):
            self.calls = []

        def mkdir(self, path):
            self.calls.append(("mkdir", path))

        def write(self, path, content):
            self.calls.append(("write", path, content))

    class ConfigManager:
        def generate_main_nml(self, *args):
            return "main"

        def generate_ref_nml(self, *args):
            return "ref"

        def generate_sim_nml(self, *args):
            return "sim"

        def generate_stats_nml(self, *args):
            return "stats"

        def generate_figure_nml(self, *args):
            return "figure"

    sync = Sync()
    controller = _controller(
        {
            "general": {
                "basename": "demo",
                "basedir": "/scratch/runs",
                "remote": {"openbench_path": "/home/alice/OpenBench"},
            }
        },
        storage=RemoteStorage("/home/alice/OpenBench", sync),
        project_root="/local/source/tree",
    )
    controller._config_manager = ConfigManager()

    controller._sync_namelists_with_storage()

    assert controller.get_output_dir() == "/scratch/runs/demo"
    assert sync.calls == []
