import pytest

from tests.conftest import require_qt_widgets

require_qt_widgets()
from PySide6.QtWidgets import QDialog, QMessageBox  # noqa: E402

from openbench.gui.widgets._ssh_worker import SshExecuteWorker  # noqa: E402
from openbench.gui.widgets.remote_config import RemoteConfigWidget  # noqa: E402


class FakeSSHStream:
    def __init__(self):
        self.stream_calls = []
        self.execute_calls = []

    def execute_stream(self, command, callback=None, total_timeout=None):
        self.stream_calls.append((command, total_timeout))
        for line in ["line 1\n", "line 2\n"]:
            if callback:
                callback(line)
            yield line
        return 7

    def execute(self, command, timeout=None):
        self.execute_calls.append((command, timeout))
        return "fallback\n", "", 0


def test_ssh_execute_worker_streams_when_execute_stream_is_available(qapp):
    ssh = FakeSSHStream()
    worker = SshExecuteWorker(ssh, "long command", timeout=900)
    lines = []
    finished = []

    worker.line.connect(lines.append)
    worker.finished_with_result.connect(lambda exit_code, stdout, stderr: finished.append((exit_code, stdout, stderr)))

    worker.run()

    assert ssh.stream_calls == [("long command", 900)]
    assert ssh.execute_calls == []
    # Line emissions may be batched, but the concatenated text is intact.
    assert "".join(lines) == "line 1\nline 2\n"
    assert finished == [(7, "line 1\nline 2\n", "")]


def test_ssh_execute_worker_batches_line_emissions(qapp):
    class ManyLinesSSH:
        def execute_stream(self, command, total_timeout=None):
            for index in range(1000):
                yield f"line {index}\n"
            return 0

    worker = SshExecuteWorker(ManyLinesSSH(), "cmd", timeout=10)
    emissions = []
    finished = []
    worker.line.connect(emissions.append)
    worker.finished_with_result.connect(lambda *args: finished.append(args))

    worker.run()

    assert finished and finished[0][0] == 0
    assert "".join(emissions) == "".join(f"line {index}\n" for index in range(1000))
    # One queued cross-thread signal per output line floods the GUI event
    # loop on a 10k-line install log; emissions must be batched.
    assert len(emissions) <= 25


def test_ssh_execute_worker_streaming_honors_interruption(qapp):
    import time

    class EndlessSSH:
        def __init__(self):
            self.closed = False

        def execute_stream(self, command, total_timeout=None):
            try:
                for _ in range(300):  # bounded so a failing run self-terminates
                    time.sleep(0.01)
                    yield "tick\n"
            finally:
                self.closed = True
            return 0

    ssh = EndlessSSH()
    worker = SshExecuteWorker(ssh, "endless", timeout=None)
    worker.start()
    time.sleep(0.05)

    worker.requestInterruption()

    assert worker.wait(2000), "worker did not stop promptly after requestInterruption()"
    assert ssh.closed


def test_streaming_worker_flushes_buffered_lines_on_failure(qapp):
    class FailingSSH:
        def execute_stream(self, command, total_timeout=None, should_abort=None):
            yield "important error context\n"
            raise RuntimeError("link down")

    worker = SshExecuteWorker(FailingSSH(), "cmd", timeout=5)
    lines = []
    failures = []
    worker.line.connect(lines.append)
    worker.failed.connect(failures.append)

    worker.run()

    assert failures and "link down" in failures[0]
    # The buffered tail of the log is exactly what explains the failure.
    assert "important error context" in "".join(lines)


def test_safe_disconnect_tolerates_unconnected_signals_under_warning_errors(qapp):
    """PySide6 warns (SystemError under -W error) when disconnecting a signal
    with no receivers; cleanup must shrug that off while still detaching
    connected slots."""
    import warnings

    from PySide6.QtCore import QObject, Signal

    from openbench.gui.widgets._task_worker import safe_disconnect

    class Worker(QObject):
        connected = Signal(str)
        unconnected = Signal(str)

    received = []
    worker = Worker()
    worker.connected.connect(received.append)

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the strictest caller environment
        safe_disconnect(worker.connected, worker.unconnected)

    worker.connected.emit("late")
    worker.unconnected.emit("late")
    assert received == []


def test_conda_create_task_aborts_between_steps_when_interrupted():
    from openbench.gui.widgets.remote_config import _build_conda_create_task

    commands = []

    class SSH:
        def execute(self, command, timeout=None, should_abort=None):
            commands.append(command)
            assert callable(should_abort)
            return "ok", "", 0

        def detect_conda_envs(self):
            raise AssertionError("env detection must not run after interruption")

    flags = iter([False, True])  # survive the removal check, interrupt before create
    task = _build_conda_create_task(SSH(), "conda", "openbench", env_exists=True, interrupted=lambda: next(flags))

    result = task()

    assert result["exit_code"] != 0
    assert result["envs"] == []
    assert len(commands) == 1  # removal ran, creation was skipped
    assert "env remove" in commands[0]


def test_remote_config_main_thread_ssh_inventory():
    from pathlib import Path

    text = Path("src/openbench/gui/widgets/remote_config.py").read_text(encoding="utf-8")
    # The SSH handshake now runs via call_responsive (host-key prompt is
    # marshalled back to the GUI thread), so no repaint band-aids remain.
    assert text.count("QApplication.processEvents()") == 0
    # No widget method calls execute directly anymore; the only raw executes
    # live in _build_conda_create_task, which runs on a CallableWorker thread.
    assert text.count("self._ssh_manager.execute(") == 0
    assert text.count("self._ssh_manager.detect_conda_envs()") == 0
    assert text.count("self._ssh_manager.detect_python_interpreters()") == 0


@pytest.mark.parametrize(
    ("active_attr", "active_value"),
    [
        ("_install_flow_active", True),
        ("_conda_create_flow_active", True),
        ("_install_worker", object()),
        ("_conda_create_worker", object()),
    ],
)
def test_active_remote_task_blocks_target_change(qapp, active_attr, active_value):
    from PySide6.QtCore import QSignalBlocker

    class SSH:
        is_connected = True

        def __init__(self):
            self.disconnect_calls = 0

        def disconnect(self):
            self.disconnect_calls += 1

    widget = RemoteConfigWidget()
    blocker = QSignalBlocker(widget.host_input)
    widget.host_input.setText("login-a")
    del blocker
    widget._confirmed_server_config = widget._current_server_config()
    widget._ssh_manager = SSH()
    callback_calls = []
    widget.prepare_target_change = lambda: callback_calls.append(True) or True
    setattr(widget, active_attr, active_value)

    widget.host_input.setText("login-b")

    assert widget.host_input.text() == "login-a"
    assert widget._ssh_manager.disconnect_calls == 0
    assert callback_calls == []
    setattr(widget, active_attr, None if active_attr.endswith("worker") else False)


def test_gui_modules_have_no_main_thread_ssh_band_aids():
    """processEvents pumps and raw SSH executes are banned outside known worker contexts."""
    from pathlib import Path

    gui_root = Path("src/openbench/gui")
    # _ssh_worker only MENTIONS the pattern in its docstring (it is the
    # replacement for it).
    process_events_allowlist = {"_ssh_worker.py"}
    # Raw executes allowed only where the call already runs off the GUI
    # thread or is the responsive layer itself.
    raw_execute_allowlist = {
        "_ssh_worker.py",
        "remote_config.py",
        "remote_runner.py",
        "remote_python.py",
        # RemoteFolderDownloadWorker owns its execute() call on a QThread; the
        # GUI slot only starts the worker and receives signals.
        "page_run_monitor.py",
    }

    offenders = []
    for path in sorted(gui_root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if path.name not in process_events_allowlist and "QApplication.processEvents()" in text:
            offenders.append(f"{path.name}: QApplication.processEvents()")
        if path.name not in raw_execute_allowlist:
            for line in text.splitlines():
                if ("ssh_manager.execute(" in line or "._ssh.execute(" in line) and "execute_responsive" not in line:
                    offenders.append(f"{path.name}: {line.strip()[:80]}")

    assert offenders == []


def test_env_actions_are_blocked_while_handshake_runs(qapp):
    """is_connected turns true mid-auth; env/install entry points must not
    open channels on a transport that is still authenticating."""
    widget = RemoteConfigWidget.__new__(RemoteConfigWidget)
    widget._handshake_active = True

    # Without a guard-first implementation these would blow up on the
    # missing widget attributes (none are set on this bare instance).
    widget._detect_python()
    widget._refresh_conda()
    widget._create_conda_env()
    widget._install_openbench()


def test_node_connect_is_blocked_while_main_handshake_runs(qapp):
    from types import SimpleNamespace

    calls = []
    widget = RemoteConfigWidget.__new__(RemoteConfigWidget)
    widget._ssh_manager = SimpleNamespace(is_connected=True, connect_with_jump=lambda **kwargs: calls.append(kwargs))
    widget._handshake_active = True  # main-server handshake in flight

    widget._confirm_node_connection()

    assert calls == []


@pytest.mark.parametrize("node_auth", ["password", "key"])
def test_main_connect_rejects_missing_selected_compute_credentials(qapp, monkeypatch, node_auth):
    from openbench.gui.widgets import remote_config

    widget = RemoteConfigWidget()
    widget.host_input.setText("alice@login.example")
    widget.radio_password.setChecked(True)
    widget.password_input.setText("main-secret")
    widget.node_group.setChecked(True)
    widget.node_input.setText("node001")
    if node_auth == "password":
        widget.radio_node_password.setChecked(True)
        widget.node_password_input.clear()
    else:
        widget.radio_node_key.setChecked(True)
        widget.node_key_input.clear()

    warnings = []
    monkeypatch.setattr(remote_config.QMessageBox, "warning", lambda *args: warnings.append(args))
    monkeypatch.setattr(remote_config, "SSHManager", lambda *args, **kwargs: pytest.fail("SSH fallback attempted"))

    widget._test_connection()

    assert warnings and warnings[-1][1] == "Authentication Required"


def test_main_connect_discards_handshake_if_ui_target_changes(qapp, monkeypatch):
    from openbench.gui.widgets import remote_config

    class SSH:
        def __init__(self, *args, **kwargs):
            self.is_connected = False
            self.disconnected = False

        def connect(self, host, password=None, key_file=None):
            assert host == "alice@login-a"
            widget.host_input.setText("alice@login-b")
            self.is_connected = True

        def disconnect(self):
            self.disconnected = True
            self.is_connected = False

    widget = RemoteConfigWidget()
    widget.host_input.setText("alice@login-a")
    widget.radio_password.setChecked(True)
    widget.password_input.setText("secret")
    monkeypatch.setattr(remote_config, "SSHManager", SSH)
    monkeypatch.setattr(remote_config, "call_responsive", lambda fn: fn())
    monkeypatch.setattr(remote_config.QMessageBox, "critical", staticmethod(lambda *a, **k: None))

    widget._test_connection()

    assert widget._ssh_manager is None
    assert widget.status_label.text() == "Connection failed"


@pytest.fixture
def direct_jump(qapp, monkeypatch):
    from unittest.mock import Mock

    from openbench.gui.widgets import remote_config

    manager = Mock(is_connected=True, is_jump_connected=False)
    manager.connect_with_jump.side_effect = lambda **kwargs: setattr(manager, "is_jump_connected", True)
    manager.select_main_target.side_effect = lambda: setattr(manager, "is_jump_connected", False)
    manager.disconnect.side_effect = lambda: setattr(manager, "is_connected", False)
    manager.execute.side_effect = lambda *a, **kw: ("64" if manager.is_jump_connected else "4", "", 0)
    monkeypatch.setattr(remote_config, "SSHManager", lambda **kwargs: manager)
    monkeypatch.setattr(remote_config, "call_responsive", lambda fn: fn())
    monkeypatch.setattr(remote_config, "execute_responsive", lambda ssh, *a, **kw: ssh.execute(*a, **kw))
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(str(args)))
    widget = RemoteConfigWidget()
    widget.host_input.setText("alice@login")
    widget.node_group.setChecked(True)
    widget.node_input.setText("compute")
    widget.num_cores_spin.setValue(64)
    return widget, manager


@pytest.mark.parametrize("manual", [False, True])
def test_direct_jump_restores_login_cpu_limit(direct_jump, manual):
    widget, manager = direct_jump
    widget._test_connection()
    assert widget.num_cores_spin.value() == widget.num_cores_spin.maximum() == 64
    if manual:
        widget._disconnect_node()
    else:
        widget.node_group.setChecked(False)
    assert manager.is_connected and not manager.is_jump_connected
    assert widget.num_cores_spin.value() == widget.num_cores_spin.maximum() == 4
    assert widget.cpu_available_label.text() == "(Available on remote: 4)"
    assert widget.get_config()["num_cores"] == 64


@pytest.mark.parametrize("saved_auth", ["password", "key", None])
def test_successful_key_change_reloads_without_persisting_new_node_password(direct_jump, saved_auth, tmp_path):
    from openbench.remote.credentials import CredentialManager

    widget, manager = direct_jump
    store = CredentialManager(config_dir=str(tmp_path / "creds"))
    if saved_auth:
        store.save_credential(
            host="alice@login",
            auth_type=saved_auth,
            password="old" if saved_auth == "password" else None,
            key_file="/keys/old" if saved_auth == "key" else None,
            jump_node="previous",
            jump_auth="password",
            node_password="saved-node",
        )
    widget._credential_manager = store
    widget.set_config(dict(widget.get_config(), auth_type="key", key_file="/keys/new"))
    if saved_auth == "password":
        assert widget.radio_password.isChecked()
        widget.radio_key.setChecked(True)
    assert widget.key_input.text() == "/keys/new"
    widget.radio_node_password.setChecked(True)
    widget.node_password_input.setText("temporary")
    widget._test_connection()
    manager.connect.assert_called_once_with("alice@login", key_file="/keys/new")
    saved = store.get_credential("alice@login")
    if saved_auth:
        assert not saved["password"] and saved["key_file"] == "/keys/new"
        assert (saved["jump_node"], saved["node_password"]) == ("previous", "saved-node")
    else:
        assert saved is None
    restored = RemoteConfigWidget()
    restored._credential_manager = store
    restored.set_config(widget.get_config())
    assert restored._current_server_config() == ("alice@login", "key", "", "/keys/new")
    assert not restored.node_password_input.text()


@pytest.mark.parametrize("stage", ["connect", "home", "cpu", "jump", "node_only", "error", "node_error"])
@pytest.mark.parametrize("destroy", [False, True])
def test_abandoned_handshake_stops_before_next_request(direct_jump, stage, destroy, monkeypatch):
    from unittest.mock import Mock

    import shiboken6

    widget, manager = direct_jump
    replacement = Mock()
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(str(args)))

    def abandon(*args, **kwargs):
        if destroy:
            if shiboken6.isValid(widget):
                shiboken6.delete(widget)
        else:
            widget._ssh_manager = replacement
        if stage in {"error", "node_error"}:
            raise OSError("connection abandoned")

    if stage in {"connect", "error"}:
        manager.connect.side_effect = abandon
    elif stage == "home":
        manager._get_home_dir.side_effect = abandon
    elif stage == "cpu":
        manager.execute.side_effect = abandon
    else:
        manager.connect_with_jump.side_effect = abandon
    if stage in {"node_only", "node_error"}:
        widget._ssh_manager = manager
        widget._confirm_node_connection()
    else:
        widget._test_connection()
    assert manager._get_home_dir.call_count == int(stage in {"home", "cpu", "jump"})
    assert manager.execute.call_count == int(stage in {"cpu", "jump"})
    assert manager.connect_with_jump.call_count == int(stage in {"jump", "node_only", "node_error"})
    manager.disconnect.assert_called_once_with()
    assert not manager.is_connected
    replacement.disconnect.assert_not_called()


@pytest.mark.parametrize("event", ["edit", "disconnect", "destroy", "callback", "jump_lost"])
def test_main_connection_does_not_publish_or_save_stale_settings(qapp, monkeypatch, event):
    from unittest.mock import Mock

    import shiboken6

    from openbench.gui.widgets import remote_config

    widget = RemoteConfigWidget()
    widget.host_input.setText("alice@login")
    widget.cb_save_password.setChecked(True)
    if event == "edit":
        widget.radio_agent.setChecked(True)
    else:
        widget.password_input.setText("original")
    manager = Mock(is_connected=True, is_jump_connected=False)
    manager.get_active_target_identity.return_value = ("direct", "alice", "login", 22)
    if event == "jump_lost":
        widget.node_group.setChecked(True)
        widget.node_input.setText("node-a")
        manager.is_jump_connected = True
    widget._credential_manager = Mock()
    messages = []
    statuses = []
    widget.connection_status_changed.connect(statuses.append)
    if event == "callback":
        widget.connection_status_changed.connect(lambda connected: widget.disconnect() if connected else None)

    def probe(*args, **kwargs):
        if event == "edit":
            widget.host_input.setText("bob@other")
            widget.radio_password.setChecked(True)
            widget.password_input.setText("unverified")
        elif event == "disconnect":
            widget.disconnect()
        elif event == "destroy":
            shiboken6.delete(widget)
        elif event == "jump_lost":
            manager.is_jump_connected = False
        return "300", "", 0

    monkeypatch.setattr(remote_config, "SSHManager", lambda **kwargs: manager)
    monkeypatch.setattr(remote_config, "call_responsive", lambda fn: fn())
    monkeypatch.setattr(remote_config, "execute_responsive", probe)
    monkeypatch.setattr(QMessageBox, "information", lambda *args: messages.append(args))
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: None)
    widget._test_connection()

    assert not messages
    widget._credential_manager.save_credential.assert_not_called()
    if event != "callback":
        assert True not in statuses
    if shiboken6.isValid(widget):
        assert not widget.is_connected()
        assert widget.btn_test.isEnabled()
        assert widget.cpu_available_label.text() == "(Available: Connect to detect)"
        assert widget.num_cores_spin.maximum() == 128


@pytest.mark.parametrize("event", ["uncheck", "drop", "replace"])
def test_compute_handshake_never_publishes_an_unconfirmed_target(qapp, monkeypatch, event):
    from unittest.mock import Mock

    from openbench.gui.widgets import remote_config

    widget = RemoteConfigWidget()
    manager = Mock(is_connected=True, is_jump_connected=True)
    manager.disconnect.side_effect = lambda: setattr(manager, "is_connected", False)
    replacement = Mock(is_connected=True)
    widget.host_input.setText("alice@login")
    widget._ssh_manager = manager
    widget._confirmed_server_config = widget._current_server_config()
    widget._confirmed_project_path = widget.openbench_input.text()
    widget._confirmed_node_config = ()
    widget.cpu_available_label.setText("(Available on remote: 256)")
    widget.num_cores_spin.setMaximum(256)
    statuses = []
    widget.connection_status_changed.connect(statuses.append)
    widget.node_group.setChecked(True)
    widget.node_input.setText("node-a")
    widget.prepare_target_change = Mock(return_value=True)

    def connect(**kwargs):
        if event == "drop":
            manager.disconnect()
            raise remote_config.SSHConnectionError("lost main connection")

    def probe(*args, **kwargs):
        if event == "uncheck":
            widget.node_group.setChecked(False)
        elif event == "replace":
            widget._ssh_manager = replacement
        return "300", "", 0

    manager.connect_with_jump.side_effect = connect
    monkeypatch.setattr(remote_config, "call_responsive", lambda fn: fn())
    monkeypatch.setattr(remote_config, "execute_responsive", probe)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: None)
    widget._confirm_node_connection()

    assert True not in statuses
    manager.select_main_target.assert_not_called()
    assert manager.is_connected is False
    if event == "replace":
        assert widget._ssh_manager is replacement
        replacement.disconnect.assert_not_called()
    else:
        assert widget._ssh_manager is None
        assert (
            widget._confirmed_server_config is widget._confirmed_project_path is widget._confirmed_node_config is None
        )
        assert widget.cpu_available_label.text() == "(Available: Connect to detect)"
        assert widget.num_cores_spin.maximum() == 128
        widget.host_input.setText("alice@elsewhere")
        widget.prepare_target_change.assert_not_called()


@pytest.mark.parametrize("allow", [True, False])
def test_compute_reconnect_checks_saved_target_once_before_connecting(qapp, monkeypatch, allow):
    from unittest.mock import Mock

    from openbench.gui.widgets import remote_config

    widget = RemoteConfigWidget()
    widget.node_group.setChecked(True)
    widget.node_input.setText("node-a")
    widget._confirmed_node_config = widget._current_node_config()
    with remote_config.QSignalBlocker(widget.node_input):
        widget.node_input.setText("node-b")
    manager = Mock(is_connected=True, is_jump_connected=True)
    widget._ssh_manager = manager

    def prepare():
        widget._confirm_node_connection()  # A modal guard can re-enter the event loop.
        return allow

    widget.prepare_target_change = Mock(side_effect=prepare)
    monkeypatch.setattr(remote_config, "call_responsive", lambda fn: fn())
    monkeypatch.setattr(remote_config, "execute_responsive", lambda *a, **kw: ("192", "", 0))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: None)

    widget._confirm_node_connection()

    widget.prepare_target_change.assert_called_once_with()
    assert manager.connect_with_jump.call_count == int(allow)
    assert widget.node_input.text() == ("node-b" if allow else "node-a")
    assert widget._confirmed_node_config == widget._current_node_config()
    if allow:
        assert widget.cpu_available_label.text() == "(Available on remote: 192)"
        assert widget.num_cores_spin.maximum() == 192


def test_compute_disconnect_during_cpu_probe_does_not_announce_success(qapp, monkeypatch):
    from unittest.mock import Mock

    from openbench.gui.widgets import remote_config

    widget = RemoteConfigWidget()
    widget.node_group.setChecked(True)
    widget.node_input.setText("node-a")
    widget._ssh_manager = Mock(is_connected=True, is_jump_connected=True)
    statuses = []
    widget.connection_status_changed.connect(statuses.append)
    monkeypatch.setattr(remote_config, "call_responsive", lambda fn: fn())
    monkeypatch.setattr(widget, "_query_remote_cpu_count", lambda manager: widget.disconnect())
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    widget._confirm_node_connection()
    assert statuses == [False]
    assert not widget.is_connected()


def test_compute_connect_discards_handshake_if_ui_target_changes(qapp, monkeypatch):
    from openbench.gui.widgets import remote_config

    class SSH:
        is_connected = True
        is_jump_connected = False

        def connect_with_jump(self, **_kwargs):
            self.is_jump_connected = True
            widget.node_input.setText("node-b")

        def disconnect(self):
            self.is_connected = False
            self.is_jump_connected = False

    widget = RemoteConfigWidget()
    widget._ssh_manager = SSH()
    widget.node_group.setChecked(True)
    widget.node_input.setText("node-a")
    monkeypatch.setattr(remote_config, "call_responsive", lambda fn: fn())
    monkeypatch.setattr(remote_config.QMessageBox, "warning", staticmethod(lambda *a, **k: None))

    manager = widget._ssh_manager
    widget._confirm_node_connection()

    assert widget._ssh_manager is None
    assert manager.is_connected is False
    assert manager.is_jump_connected is False
    assert widget.node_status_label.text().startswith("✗ Connection settings changed")


def test_conda_env_change_discards_stale_query_result(qapp, monkeypatch):
    from types import SimpleNamespace

    from openbench.gui.widgets import remote_config

    class FakeCombo:
        def __init__(self, text, data):
            self._text = text
            self._data = data

        def currentText(self):
            return self._text

        def itemData(self, index):
            return self._data

    class FakePythonCombo:
        def __init__(self):
            self.current = ""
            self.items = []

        def findText(self, text):
            return -1

        def addItem(self, text):
            self.items.append(text)

        def setCurrentText(self, text):
            self.current = text

    widget = RemoteConfigWidget.__new__(RemoteConfigWidget)
    widget._ssh_manager = SimpleNamespace(is_connected=True)
    widget.conda_combo = FakeCombo("envA", "/envs/A")
    widget.python_combo = FakePythonCombo()

    def fake_exec(ssh_manager, command, timeout=None, should_abort=None):
        # Simulate the user selecting "not using conda" while this query is
        # in flight. That selection must invalidate the pending result too.
        widget._on_conda_env_changed(0)
        return "/envs/A/bin/python\n", "", 0

    monkeypatch.setattr(remote_config, "execute_responsive", fake_exec)

    widget._on_conda_env_changed(1)

    # The superseded query must not apply its (now stale) result.
    assert widget.python_combo.current == ""


@pytest.mark.parametrize(
    ("package_path", "source_root_line", "workspace", "expected_workspace", "expected_source"),
    [
        pytest.param(
            "/work/alice/OpenBench/src/openbench",
            "__OPENBENCH_SOURCE_ROOT__=/work/alice/OpenBench\n",
            "~/OpenBench",
            "/work/alice/OpenBench",
            "/work/alice/OpenBench",
            id="editable-source",
        ),
        pytest.param(
            "/envs/openbench/lib/python3.12/site-packages/openbench",
            "",
            "/work/alice/openbench-runs",
            "/work/alice/openbench-runs",
            "",
            id="plain-pip",
        ),
    ],
)
def test_conda_env_change_detects_only_remote_source_root(
    qapp, monkeypatch, package_path, source_root_line, workspace, expected_workspace, expected_source
):
    import shlex
    from types import SimpleNamespace

    from PySide6.QtCore import QSignalBlocker

    from openbench.gui.widgets import remote_config

    widget = RemoteConfigWidget()
    widget._ssh_manager = SimpleNamespace(is_connected=True)
    blocker = QSignalBlocker(widget.conda_combo)
    widget.conda_combo.addItem("openbench", "/envs/openbench")
    widget.conda_combo.setCurrentIndex(1)
    del blocker
    widget.openbench_input.setText(workspace)
    widget._openbench_source_path = "/stale/OpenBench"
    widget.openbench_package_input.setText("/stale/OpenBench/src/openbench")

    calls = []

    def fake_exec(ssh_manager, command, timeout=None, should_abort=None):
        calls.append(command)
        return (
            "login-shell noise\n"
            "__OPENBENCH_PYTHON__=/envs/openbench/bin/python\n"
            f"__OPENBENCH_PACKAGE_PATH__={package_path}\n" + source_root_line,
            "",
            0,
        )

    monkeypatch.setattr(remote_config, "execute_responsive", fake_exec)

    widget._on_conda_env_changed(1)

    assert widget.python_combo.currentText() == "/envs/openbench/bin/python"
    assert widget.openbench_input.text() == expected_workspace
    assert widget.openbench_package_input.text() == package_path
    assert widget.get_config()["openbench_source_path"] == expected_source
    assert len(calls) == 1
    assert "find_spec" in calls[0]
    inner_command = shlex.split(calls[0])[-1]
    inner_parts = shlex.split(inner_command)
    assert "conda" not in inner_parts
    assert inner_parts[2] == "/envs/openbench/bin/python"
    probe = inner_parts[inner_parts.index("-c") + 1]
    assert "package_dir in source_dirs" in probe
    compile(probe, "<remote-openbench-probe>", "exec")


def test_conda_env_change_preserves_combo_items_when_python_path_is_applied(qapp, monkeypatch):
    from types import SimpleNamespace

    from PySide6.QtCore import QSignalBlocker

    widget = RemoteConfigWidget()
    widget._ssh_manager = SimpleNamespace(is_connected=False)
    blocker = QSignalBlocker(widget.conda_combo)
    widget.conda_combo.addItem("base", "/shared/apps/conda")
    widget.conda_combo.addItem("openbench", "/shared/apps/conda/envs/openbench")
    widget.conda_combo.setCurrentIndex(2)
    del blocker

    widget._on_conda_env_changed(2)

    assert [widget.conda_combo.itemText(i) for i in range(widget.conda_combo.count())] == [
        "(Not using conda environment)",
        "base",
        "openbench",
    ]
    assert [widget.conda_combo.itemData(i) for i in range(widget.conda_combo.count())] == [
        None,
        "/shared/apps/conda",
        "/shared/apps/conda/envs/openbench",
    ]
    assert widget.conda_combo.currentText() == "openbench"
    assert widget.python_combo.currentText() == "/shared/apps/conda/envs/openbench/bin/python"


@pytest.mark.parametrize(
    "python_path",
    [
        "/usr/bin/python",
        "/opt/venv/bin/python",
        "/work/project/envs/openbench/bin/python",
        "/work/conda-venv/bin/python",
    ],
)
def test_plain_remote_python_is_not_inferred_as_conda(qapp, python_path):
    from PySide6.QtCore import QSignalBlocker

    widget = RemoteConfigWidget()
    blocker = QSignalBlocker(widget.conda_combo)
    widget.conda_combo.addItem("openbench", "/shared/apps/conda/envs/openbench")
    widget.conda_combo.setCurrentIndex(1)
    del blocker

    widget.python_combo.setCurrentText(python_path)

    assert widget.conda_combo.currentIndex() == 0
    assert widget.conda_combo.count() == 2


def test_conda_env_change_discards_result_after_remote_target_changes(qapp, monkeypatch):
    from types import SimpleNamespace

    from PySide6.QtCore import QSignalBlocker

    from openbench.gui.widgets import remote_config

    ssh = SimpleNamespace(is_connected=True, identity=("direct", "login-a"))
    ssh.get_active_target_identity = lambda: ssh.identity
    widget = RemoteConfigWidget()
    widget._ssh_manager = ssh
    blocker = QSignalBlocker(widget.conda_combo)
    widget.conda_combo.addItem("openbench", "/envs/openbench")
    widget.conda_combo.setCurrentIndex(1)
    del blocker

    def fake_exec(*args, **kwargs):
        ssh.identity = ("jump", "compute-b")
        return (
            "__OPENBENCH_PYTHON__=/envs/openbench/bin/python\n__OPENBENCH_SOURCE_ROOT__=/work/alice/OpenBench\n",
            "",
            0,
        )

    monkeypatch.setattr(remote_config, "execute_responsive", fake_exec)

    widget._on_conda_env_changed(1)

    assert widget.python_combo.currentText() == ""
    assert widget.openbench_input.text() == "~/OpenBench"


def test_conda_env_change_discards_fallback_after_remote_target_disconnect(qapp, monkeypatch):
    from PySide6.QtCore import QSignalBlocker

    from openbench.gui.widgets import remote_config

    class SSH:
        is_connected = True
        identity = ("direct", "login-a")

        def get_active_target_identity(self):
            return self.identity

    ssh = SSH()
    widget = RemoteConfigWidget()
    widget._ssh_manager = ssh
    blocker = QSignalBlocker(widget.conda_combo)
    widget.conda_combo.addItem("openbench", "/envs/openbench")
    widget.conda_combo.setCurrentIndex(1)
    del blocker

    def fake_exec(*_args, **_kwargs):
        ssh.identity = None
        raise RuntimeError("connection dropped")

    monkeypatch.setattr(remote_config, "execute_responsive", fake_exec)

    widget._on_conda_env_changed(1)

    assert widget.python_combo.currentText() == ""


def test_conda_env_probe_expands_tilde_python_path(qapp, monkeypatch):
    import shlex
    from types import SimpleNamespace

    from PySide6.QtCore import QSignalBlocker

    from openbench.gui.widgets import remote_config

    widget = RemoteConfigWidget()
    widget._ssh_manager = SimpleNamespace(is_connected=True)
    blocker = QSignalBlocker(widget.conda_combo)
    widget.conda_combo.addItem("openbench", "~/miniconda3/envs/openbench")
    widget.conda_combo.setCurrentIndex(1)
    del blocker
    commands = []

    def fake_exec(_ssh, command, **_kwargs):
        commands.append(command)
        return "__OPENBENCH_PYTHON__=/home/alice/miniconda3/envs/openbench/bin/python\n", "", 0

    monkeypatch.setattr(remote_config, "execute_responsive", fake_exec)

    widget._on_conda_env_changed(1)

    inner_command = shlex.split(commands[0])[-1]
    assert '"$HOME"/miniconda3/envs/openbench/bin/python' in inner_command


def test_create_conda_env_uses_guarded_dialog_and_blocks_reentry(qapp, monkeypatch):
    from types import SimpleNamespace

    from PySide6.QtCore import QObject, Signal

    from openbench.gui.widgets import remote_config

    created = []

    class FakeCallable:
        def __init__(self, func, parent=None):
            class Signals(QObject):
                finished_with_result = Signal(object)
                failed = Signal(str)
                finished = Signal()

            self._signals = Signals()
            self.finished_with_result = self._signals.finished_with_result
            self.failed = self._signals.failed
            self.finished = self._signals.finished
            created.append(self)

        def start(self):
            pass

        def isRunning(self):
            return True

        def deleteLater(self):
            pass

        def requestInterruption(self):
            pass

    monkeypatch.setattr(remote_config, "CallableWorker", FakeCallable)
    monkeypatch.setattr(remote_config.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(remote_config.QMessageBox, "information", staticmethod(lambda *a, **k: None))

    widget = RemoteConfigWidget()
    widget._ssh_manager = SimpleNamespace(is_connected=True, detect_conda_envs=lambda: [])
    widget.python_combo.setCurrentText("/opt/miniconda3/bin/python")

    widget._create_conda_env()

    assert len(created) == 1
    dialog = widget.findChild(remote_config._InstallProgressDialog)
    assert dialog is not None and dialog.isVisible()

    dialog.reject()  # Esc while conda create runs
    assert dialog.isVisible(), "Esc must not close the conda-create dialog mid-run"

    widget._create_conda_env()  # re-entry while a worker is active
    assert len(created) == 1

    created[0].finished_with_result.emit({"exit_code": 1, "output": "boom", "envs": []})
    dialog.reject()
    assert not dialog.isVisible()


def test_call_on_gui_thread_marshals_from_worker(qapp):
    from PySide6.QtCore import QThread

    from openbench.gui.widgets._ssh_worker import call_on_gui_thread, call_responsive

    records = []

    def gui_work():
        records.append(QThread.currentThread())
        return "verdict"

    result = call_responsive(lambda: call_on_gui_thread(gui_work))

    assert result == "verdict"
    assert records == [qapp.thread()]


def test_call_on_gui_thread_reraises_exceptions(qapp):
    from openbench.gui.widgets._ssh_worker import call_on_gui_thread, call_responsive

    def boom():
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"):
        call_responsive(lambda: call_on_gui_thread(boom))


def test_test_connection_runs_handshake_off_gui_thread_with_marshalled_prompt(qapp, monkeypatch):
    from PySide6.QtCore import QThread

    from openbench.gui.widgets import remote_config

    connect_threads = []
    prompt_threads = []

    class FakeManager:
        def __init__(self, host_key_callback=None):
            self._host_key_callback = host_key_callback
            self.is_connected = True

        def connect(self, host, password=None, key_file=None):
            connect_threads.append(QThread.currentThread())
            # The handshake consults the host-key prompt mid-connect.
            assert self._host_key_callback("example.com", "ssh-ed25519", "ab:cd") is True

        def execute(self, command, timeout=None):
            return "8\n", "", 0  # cpu-count probe after connect

    def fake_question(parent, title, message, *args, **kwargs):
        prompt_threads.append(QThread.currentThread())
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(remote_config, "SSHManager", FakeManager)
    monkeypatch.setattr(remote_config.QMessageBox, "question", staticmethod(fake_question))
    monkeypatch.setattr(remote_config.QMessageBox, "information", staticmethod(lambda *args, **kwargs: None))

    widget = RemoteConfigWidget()
    widget.host_input.setText("example.com")
    widget.password_input.setText("pw")

    widget._test_connection()

    assert connect_threads
    assert all(thread != qapp.thread() for thread in connect_threads)
    # The QMessageBox prompt must have run on the GUI thread.
    assert prompt_threads == [qapp.thread()]


def test_detect_python_runs_probes_off_the_gui_thread(qapp, monkeypatch):
    from PySide6.QtCore import QThread

    from tests.gui_fakes import FakeButton

    threads = []

    class ProbeSSH:
        is_connected = True
        last_detection_errors = ()

        def execute(self, command, timeout=None):
            threads.append(QThread.currentThread())
            return "/usr/bin/python3\n", "", 0

        def detect_python_interpreters(self):
            threads.append(QThread.currentThread())
            return ["/usr/bin/python3"]

    class FakeCombo:
        def __init__(self):
            self.items = []

        def clear(self):
            self.items.clear()

        def addItem(self, text):
            self.items.append(text)

    monkeypatch.setattr("openbench.gui.widgets.remote_config.QMessageBox.information", lambda *args, **kwargs: None)
    monkeypatch.setattr("openbench.gui.widgets.remote_config.QMessageBox.warning", lambda *args, **kwargs: None)

    widget = RemoteConfigWidget.__new__(RemoteConfigWidget)
    widget._ssh_manager = ProbeSSH()
    widget.python_combo = FakeCombo()
    widget.btn_detect_python = FakeButton()

    widget._detect_python()

    assert threads
    assert all(thread != qapp.thread() for thread in threads)
    assert widget.python_combo.items == ["/usr/bin/python3"]


def test_enabled_compute_node_actions_require_confirmed_target(qapp, monkeypatch):
    from openbench.gui.widgets import remote_config

    class SSH:
        is_connected = True
        is_jump_connected = True

        def __init__(self):
            self.detect_calls = 0
            self.disconnect_jump_calls = 0

        def detect_python_interpreters(self):
            self.detect_calls += 1
            return ["/usr/bin/python3"]

        def disconnect_jump(self):
            self.is_jump_connected = False
            self.disconnect_jump_calls += 1

    warnings = []
    monkeypatch.setattr(remote_config.QMessageBox, "warning", lambda *args: warnings.append(args))

    widget = RemoteConfigWidget()
    ssh = SSH()
    widget._ssh_manager = ssh
    widget.node_group.setChecked(True)
    widget.node_input.setText("node001")
    widget._confirmed_node_config = widget._current_node_config()

    widget.node_input.setText("node002")
    widget._detect_python()

    assert widget.is_connected() is False
    assert ssh.disconnect_jump_calls == 1
    assert ssh.detect_calls == 0
    assert warnings


def test_install_path_probe_requires_exit_zero_and_exact_sentinel(qapp, monkeypatch):
    from openbench.gui.widgets import remote_config

    class SSH:
        is_connected = True

        def __init__(self):
            self.execute_calls = []

        def execute(self, command, timeout=None):
            self.execute_calls.append((command, timeout))
            if command == "which git":
                return "/usr/bin/git\n", "", 0
            if command.startswith("test -d /remote/OpenBench"):
                return "not exists\n", "", 1
            raise AssertionError(command)

    FakeWorker.created.clear()
    widget = RemoteConfigWidget()
    widget._ssh_manager = SSH()
    widget.openbench_input.setText("/remote/OpenBench")

    monkeypatch.setattr(remote_config, "SshExecuteWorker", FakeWorker, raising=False)
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.Accepted)

    widget._install_openbench()

    assert len(FakeWorker.created) == 1
    assert (
        FakeWorker.created[0].command
        == "mkdir -p /remote && git clone --progress git@github.com:CoLM-SYSU/OpenBench.git "
        "/remote/OpenBench 2>&1"
    )
    assert all(".git" not in command for command, _timeout in widget._ssh_manager.execute_calls)


def test_existing_non_git_directory_is_never_deleted(qapp, monkeypatch):
    from openbench.gui.widgets import remote_config

    class SSH:
        is_connected = True

        def __init__(self):
            self.execute_calls = []

        def execute(self, command, timeout=None):
            self.execute_calls.append((command, timeout))
            if command == "which git":
                return "/usr/bin/git\n", "", 0
            if command.startswith("test -e /remote/OpenBench/.git"):
                return "not is_openbench\n", "", 1
            if command.startswith("first_entry=$(find /remote/OpenBench"):
                return "", "", 1
            if command.startswith("test -d /remote/OpenBench"):
                return "exists\n", "", 0
            raise AssertionError(command)

    warnings = []

    FakeWorker.created.clear()
    widget = RemoteConfigWidget()
    widget._ssh_manager = SSH()
    widget.openbench_input.setText("/remote/OpenBench")

    monkeypatch.setattr(remote_config, "SshExecuteWorker", FakeWorker, raising=False)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: warnings.append(args[2]))

    widget._install_openbench()

    assert warnings and "move/remove that directory manually" in warnings[-1]
    assert all("rm -rf" not in command for command, _timeout in widget._ssh_manager.execute_calls)
    assert FakeWorker.created == []


def test_existing_empty_directory_can_be_install_target(qapp, monkeypatch):
    from openbench.gui.widgets import remote_config

    class SSH:
        is_connected = True

        def __init__(self):
            self.execute_calls = []

        def execute(self, command, timeout=None):
            self.execute_calls.append((command, timeout))
            if command == "which git":
                return "/usr/bin/git\n", "", 0
            if command.startswith("test -e /remote/OpenBench/.git"):
                return "", "", 1
            if command.startswith("first_entry=$(find /remote/OpenBench"):
                return "is_empty\n", "", 0
            if command.startswith("test -d /remote/OpenBench"):
                return "exists\n", "", 0
            raise AssertionError(command)

    FakeWorker.created.clear()
    widget = RemoteConfigWidget()
    widget._ssh_manager = SSH()
    widget.openbench_input.setText("/remote/OpenBench")

    monkeypatch.setattr(remote_config, "SshExecuteWorker", FakeWorker, raising=False)
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.Accepted)

    widget._install_openbench()

    assert len(FakeWorker.created) == 1
    assert FakeWorker.created[0].command.endswith(
        "git clone --progress git@github.com:CoLM-SYSU/OpenBench.git /remote/OpenBench 2>&1"
    )


class GuardedInstallSSH:
    is_connected = True

    def __init__(self):
        self.execute_calls = []

    def get_active_target_identity(self):
        return ("direct", "alice", "remote.example", 22)

    def execute(self, command, timeout=None):
        self.execute_calls.append((command, timeout))
        if command == "which git":
            return "/usr/bin/git\n", "", 0
        if command.startswith("test -e /remote/OpenBench/.git") or command.startswith(
            "test -e '/remote/OpenBench/.git'"
        ):
            return "is_openbench\n", "", 0
        if command.startswith("test -d /remote/OpenBench") or command.startswith("test -d '/remote/OpenBench'"):
            return "exists\n", "", 0
        if command.startswith("test -f /remote/OpenBench/requirements.yml") or command.startswith(
            "test -f '/remote/OpenBench/requirements.yml'"
        ):
            return "exists\n", "", 0
        raise AssertionError(f"long install command executed synchronously: {command}")


class FakeWorker:
    created = []

    def __init__(self, ssh_manager, command, timeout=None, parent=None):
        from PySide6.QtCore import QObject, Signal

        class Signals(QObject):
            line = Signal(str)
            finished_with_result = Signal(int, str, str)
            failed = Signal(str)
            finished = Signal()

        self.signals = Signals()
        self.line = self.signals.line
        self.finished_with_result = self.signals.finished_with_result
        self.failed = self.signals.failed
        self.finished = self.signals.finished
        self.ssh_manager = ssh_manager
        self.command = command
        self.timeout = timeout
        self.parent = parent
        self.started = False
        self.interrupted = False
        FakeWorker.created.append(self)

    def start(self):
        self.started = True

    def deleteLater(self):
        pass

    def isRunning(self):
        return self.started

    def requestInterruption(self):
        self.interrupted = True

    def isInterruptionRequested(self):
        return self.interrupted


def test_install_openbench_update_uses_ssh_execute_worker_not_blocking_execute(qapp, monkeypatch):
    from openbench.gui.widgets import remote_config

    FakeWorker.created.clear()
    widget = RemoteConfigWidget()
    widget._ssh_manager = GuardedInstallSSH()
    widget.openbench_input.setText("/remote/OpenBench")
    widget.python_combo.setCurrentText("/opt/miniconda/bin/python")
    widget.conda_combo.setCurrentText("base")

    monkeypatch.setattr(remote_config, "SshExecuteWorker", FakeWorker, raising=False)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.Yes)
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.Accepted)

    widget._install_openbench()

    assert len(FakeWorker.created) == 1
    worker = FakeWorker.created[0]
    assert worker.ssh_manager is widget._ssh_manager
    assert worker.command == "cd /remote/OpenBench && git pull --ff-only 2>&1"
    assert worker.timeout == 900
    assert worker.started is True
    git_probe = next(command for command, _timeout in widget._ssh_manager.execute_calls if ".git" in command)
    assert "test -e" in git_probe
    assert "git -C /remote/OpenBench rev-parse --is-inside-work-tree" in git_probe
    assert "test -f /remote/OpenBench/pyproject.toml" in git_probe
    assert "test -d /remote/OpenBench/src/openbench" in git_probe
    assert all("git pull" not in command for command, _timeout in widget._ssh_manager.execute_calls)
    # A parented QThread is destroyed with the widget even while running
    # (Qt fatals with "QThread: Destroyed while thread is still running"),
    # which defeats the detach-on-close machinery. The worker must be
    # unparented like the conda-create worker.
    assert worker.parent is None


def test_install_progress_dialog_ignores_escape_while_worker_runs(qapp, monkeypatch):
    from openbench.gui.widgets import remote_config

    FakeWorker.created.clear()
    widget = RemoteConfigWidget()
    widget._ssh_manager = GuardedInstallSSH()
    widget.openbench_input.setText("/remote/OpenBench")
    widget.python_combo.setCurrentText("/opt/miniconda/bin/python")
    widget.conda_combo.setCurrentText("base")

    monkeypatch.setattr(remote_config, "SshExecuteWorker", FakeWorker, raising=False)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.Yes)
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.Accepted)

    widget._install_openbench()
    dialog = widget.findChild(remote_config._InstallProgressDialog)
    assert dialog is not None
    assert dialog.isVisible()

    dialog.reject()  # Esc while the 300-900s worker is still running

    assert dialog.isVisible(), "Esc must not close the progress dialog mid-install"

    FakeWorker.created[0].finished_with_result.emit(1, "", "")  # install finished (failed)
    dialog.reject()

    assert not dialog.isVisible()


@pytest.fixture
def english_ui(qapp, monkeypatch):
    """Text-based button lookup must not inherit another test's UI language."""
    from openbench.gui.localization import ENGLISH, get_language_manager

    monkeypatch.setattr(get_language_manager(), "language", ENGLISH)


def test_install_progress_dialog_can_cancel_running_worker(qapp, monkeypatch, english_ui):
    from PySide6.QtWidgets import QPushButton

    from openbench.gui.widgets import remote_config

    FakeWorker.created.clear()
    widget = RemoteConfigWidget()
    widget._ssh_manager = GuardedInstallSSH()
    widget.openbench_input.setText("/remote/OpenBench")

    monkeypatch.setattr(remote_config, "SshExecuteWorker", FakeWorker, raising=False)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.Yes)
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.Accepted)

    widget._install_openbench()
    dialog = widget.findChild(remote_config._InstallProgressDialog)
    cancel = next(button for button in dialog.findChildren(QPushButton) if button.text() == "Cancel")

    cancel.click()

    assert FakeWorker.created[0].interrupted is True
    assert cancel.isEnabled() is False

    FakeWorker.created[0].failed.emit("Interrupted")
    assert cancel.text() == "Close"
    cancel.click()
    assert not dialog.isVisible()


def test_install_cancel_during_finished_signal_race_does_not_start_pip(qapp, monkeypatch, english_ui):
    from PySide6.QtWidgets import QPushButton

    from openbench.gui.widgets import remote_config

    FakeWorker.created.clear()
    widget = RemoteConfigWidget()
    widget._ssh_manager = GuardedInstallSSH()
    widget.openbench_input.setText("/remote/OpenBench")
    widget.python_combo.setCurrentText("/opt/miniconda/bin/python")

    monkeypatch.setattr(remote_config, "SshExecuteWorker", FakeWorker, raising=False)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.Yes)
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.Accepted)

    widget._install_openbench()
    dialog = widget.findChild(remote_config._InstallProgressDialog)
    cancel = next(button for button in dialog.findChildren(QPushButton) if button.text() == "Cancel")
    git_worker = FakeWorker.created[0]
    git_worker.started = False  # command ended, result signal has not reached the GUI yet

    cancel.click()
    git_worker.finished_with_result.emit(0, "git ok", "")

    assert len(FakeWorker.created) == 1
    assert cancel.text() == "Close"
    assert dialog.isVisible()


def test_install_openbench_installs_package_with_pip_as_second_worker(qapp, monkeypatch):
    """The repo has no requirements.yml; deps come from pyproject via pip install -e."""
    from openbench.gui.widgets import remote_config

    FakeWorker.created.clear()
    widget = RemoteConfigWidget()
    widget._ssh_manager = GuardedInstallSSH()
    widget.openbench_input.setText("/remote/OpenBench")
    widget.python_combo.setCurrentText("/opt/miniconda/bin/python")
    widget.conda_combo.setCurrentText("base")

    monkeypatch.setattr(remote_config, "SshExecuteWorker", FakeWorker, raising=False)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.Yes)
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.Accepted)

    widget._install_openbench()
    FakeWorker.created[0].finished_with_result.emit(0, "git ok", "")

    assert len(FakeWorker.created) == 2
    pip_worker = FakeWorker.created[1]
    assert pip_worker.command == "/opt/miniconda/bin/python -m pip install -e /remote/OpenBench 2>&1"
    assert pip_worker.timeout == 900
    assert pip_worker.started is True
    assert all("pip install" not in command for command, _timeout in widget._ssh_manager.execute_calls)
    # The requirements.yml probe round-trip is gone too.
    assert all("requirements.yml" not in command for command, _timeout in widget._ssh_manager.execute_calls)

    pip_worker.finished_with_result.emit(0, "pip ok", "")
    assert widget.get_config()["openbench_source_path"] == "/remote/OpenBench"
    assert widget.openbench_package_input.text() == "/remote/OpenBench/src/openbench"


def test_install_pip_uses_environment_selected_when_operation_started(qapp, monkeypatch):
    from openbench.gui.widgets import remote_config

    FakeWorker.created.clear()
    widget = RemoteConfigWidget()
    widget._ssh_manager = GuardedInstallSSH()
    widget.openbench_input.setText("/remote/OpenBench")
    widget.python_combo.setCurrentText("/envs/selected/bin/python")

    monkeypatch.setattr(remote_config, "SshExecuteWorker", FakeWorker, raising=False)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.Yes)
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.Accepted)

    widget._install_openbench()
    widget.python_combo.setCurrentText("/envs/changed/bin/python")
    FakeWorker.created[0].finished_with_result.emit(0, "git ok", "")

    assert FakeWorker.created[1].command.startswith("/envs/selected/bin/python -m pip install")


def test_successful_git_step_invalidates_remote_registry_cache(qapp, monkeypatch):
    from openbench.gui import remote_registry
    from openbench.gui.widgets import remote_config

    FakeWorker.created.clear()
    widget = RemoteConfigWidget()
    widget._ssh_manager = GuardedInstallSSH()
    widget.openbench_input.setText("/remote/OpenBench")
    cleared = []

    monkeypatch.setattr(remote_config, "SshExecuteWorker", FakeWorker, raising=False)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.Yes)
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.Accepted)
    monkeypatch.setattr(remote_registry, "clear_remote_cache_for_target", cleared.append)

    widget._install_openbench()
    FakeWorker.created[0].finished_with_result.emit(0, "git ok", "")

    assert cleared == [widget._ssh_manager]


def test_install_pip_step_expands_tilde_python_path(qapp, monkeypatch):
    """'~/miniconda3/...' is the common interpreter form; a shlex-quoted
    literal tilde makes the remote shell look for a '~' directory."""
    from openbench.gui.widgets import remote_config

    FakeWorker.created.clear()
    widget = RemoteConfigWidget()
    widget._ssh_manager = GuardedInstallSSH()
    widget.openbench_input.setText("/remote/OpenBench")
    widget.python_combo.setCurrentText("~/miniconda3/envs/ob/bin/python")
    widget.conda_combo.setCurrentText("base")

    monkeypatch.setattr(remote_config, "SshExecuteWorker", FakeWorker, raising=False)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.Yes)
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.Accepted)

    widget._install_openbench()
    FakeWorker.created[0].finished_with_result.emit(0, "git ok", "")

    pip_worker = FakeWorker.created[1]
    assert pip_worker.command == '"$HOME"/miniconda3/envs/ob/bin/python -m pip install -e /remote/OpenBench 2>&1'
    assert "'~/" not in pip_worker.command


def test_conda_create_commands_expand_tilde_conda_exe(qapp, monkeypatch):
    """A '~/miniconda3/...' interpreter derives a '~/miniconda3/bin/conda'
    exe; quoting it literally would break both conda commands remotely."""
    from PySide6.QtCore import QObject, Signal

    from openbench.gui.widgets import remote_config

    created = []

    class FakeCallable:
        def __init__(self, func, parent=None):
            class Signals(QObject):
                finished_with_result = Signal(object)
                failed = Signal(str)
                finished = Signal()

            self._signals = Signals()
            self.finished_with_result = self._signals.finished_with_result
            self.failed = self._signals.failed
            self.finished = self._signals.finished
            self.func = func
            created.append(self)

        def start(self):
            pass

        def isRunning(self):
            return True

        def deleteLater(self):
            pass

        def requestInterruption(self):
            pass

        def isInterruptionRequested(self):
            return False

    class RecordingSSH:
        is_connected = True

        def __init__(self):
            self.commands = []

        def detect_conda_envs(self):
            return []

        def execute(self, command, timeout=None, should_abort=None):
            self.commands.append(command)
            assert callable(should_abort)
            return "ok", "", 0

    monkeypatch.setattr(remote_config, "CallableWorker", FakeCallable)
    monkeypatch.setattr(remote_config.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(remote_config.QMessageBox, "information", staticmethod(lambda *a, **k: None))

    widget = RemoteConfigWidget()
    ssh = RecordingSSH()
    widget._ssh_manager = ssh
    widget.python_combo.setCurrentText("~/miniconda3/bin/python")

    widget._create_conda_env()

    assert created
    created[0].func()  # run the captured task against the recording manager

    assert ssh.commands
    assert ssh.commands[0].startswith('"$HOME"/miniconda3/bin/conda create')
    assert "-c conda-forge" in ssh.commands[0]
    assert "'~/" not in ssh.commands[0]


def test_create_conda_env_derives_base_from_selected_env_python(qapp, monkeypatch):
    from PySide6.QtCore import QObject, Signal

    from openbench.gui.widgets import remote_config

    created = []

    class FakeCallable:
        def __init__(self, func, parent=None):
            class Signals(QObject):
                finished_with_result = Signal(object)
                failed = Signal(str)
                finished = Signal()

            self._signals = Signals()
            self.finished_with_result = self._signals.finished_with_result
            self.failed = self._signals.failed
            self.finished = self._signals.finished
            self.func = func
            created.append(self)

        def start(self):
            pass

        def isRunning(self):
            return True

        def deleteLater(self):
            pass

        def requestInterruption(self):
            pass

        def isInterruptionRequested(self):
            return False

    class RecordingSSH:
        is_connected = True

        def __init__(self):
            self.commands = []

        def detect_conda_envs(self):
            return []

        def execute(self, command, timeout=None, should_abort=None):
            self.commands.append(command)
            return "ok", "", 0

    monkeypatch.setattr(remote_config, "CallableWorker", FakeCallable)
    monkeypatch.setattr(remote_config.QMessageBox, "warning", staticmethod(lambda *a, **k: None))

    widget = RemoteConfigWidget()
    widget._ssh_manager = RecordingSSH()
    widget.python_combo.setCurrentText("/shared/apps/conda/envs/existing/bin/python")

    widget._create_conda_env()
    created[0].func()

    assert widget._ssh_manager.commands[0].startswith("/shared/apps/conda/bin/conda create")


def test_install_openbench_skips_dependency_step_without_python_env(qapp, monkeypatch):
    from openbench.gui.widgets import remote_config

    FakeWorker.created.clear()
    widget = RemoteConfigWidget()
    widget._ssh_manager = GuardedInstallSSH()
    widget.openbench_input.setText("/remote/OpenBench")
    widget.python_combo.setCurrentText("")

    monkeypatch.setattr(remote_config, "SshExecuteWorker", FakeWorker, raising=False)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.Yes)
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.Accepted)

    widget._install_openbench()
    FakeWorker.created[0].finished_with_result.emit(0, "git ok", "")

    assert len(FakeWorker.created) == 1  # no pip worker without a configured interpreter
    # And no leftover requirements.yml probe either.
    assert all("requirements.yml" not in command for command, _timeout in widget._ssh_manager.execute_calls)


def test_local_install_worker_stop_terminates_silent_process(qapp):
    """A hung git process (no output) must die on stop(), not on the next line."""
    import sys
    import time

    from openbench.gui.pages.page_runtime import _LocalInstallWorker

    worker = _LocalInstallWorker([sys.executable, "-c", "import time; time.sleep(60)"])
    worker.start()
    time.sleep(0.3)  # let Popen start and block on readline

    worker.stop()

    assert worker.wait(5000), "worker did not exit promptly after stop()"


def test_runtime_local_install_cleanup_disconnects_and_detaches(qapp):
    from PySide6.QtCore import QObject, Signal

    from openbench.gui.pages import page_runtime
    from openbench.gui.pages.page_runtime import PageRuntime

    class FakeWorker(QObject):
        line = Signal(str)
        finished_with_result = Signal(int)
        failed = Signal(str)
        finished = Signal()

        def __init__(self):
            super().__init__()
            self.stopped = False

        def isRunning(self):
            return True

        def stop(self):
            self.stopped = True

    received = []
    worker = FakeWorker()
    worker.line.connect(received.append)

    page = PageRuntime.__new__(PageRuntime)
    page._local_install_worker = worker

    page._cleanup_local_install_worker(detach=True)

    worker.line.emit("late output")
    assert received == []  # UI closures were disconnected
    assert worker.stopped
    assert worker in page_runtime._DETACHED_INSTALL_WORKERS
    assert page._local_install_worker is None
    page_runtime._DETACHED_INSTALL_WORKERS.remove(worker)


def test_remote_config_roundtrips_compute_node_key_without_saved_credentials(qapp):
    widget = RemoteConfigWidget()

    widget.set_config(
        {
            "host": "alice@login.example.org",
            "auth_type": "key",
            "key_file": "/keys/login",
            "use_jump": True,
            "jump_node": "node001",
            "jump_auth": "key",
            "node_key_file": "/keys/node",
            "num_cores": 12,
            "python_path": "/opt/python/bin/python",
            "openbench_path": "/remote/OpenBench",
            "openbench_source_path": "/remote/OpenBench",
            "openbench_package_path": "/remote/OpenBench/src/openbench",
        }
    )

    config = widget.get_config()
    assert widget.key_input.text() == "/keys/login"
    assert widget.node_group.isChecked() is True
    assert widget.node_input.text() == "node001"
    assert widget.radio_node_key.isChecked() is True
    assert widget.node_key_input.text() == "/keys/node"
    assert config["jump_auth"] == "key"
    assert config["node_key_file"] == "/keys/node"
    assert config["openbench_source_path"] == "/remote/OpenBench"
    assert config["openbench_package_path"] == "/remote/OpenBench/src/openbench"


def test_remote_config_host_switch_without_saved_credentials_clears_node_password(qapp):
    widget = RemoteConfigWidget()
    widget.node_group.setChecked(True)
    widget.radio_node_password.setChecked(True)
    widget.node_password_input.setText("old-node-secret")

    widget.set_config(
        {
            "host": "bob@login.example.org",
            "auth_type": "key",
            "key_file": "/keys/login",
            "use_jump": True,
            "jump_node": "node002",
            "jump_auth": "password",
            "node_key_file": "",
            "openbench_path": "/remote/OpenBench",
        }
    )

    assert widget.node_password_input.text() == ""
    assert widget._node_credentials() == ("", None)
    assert widget.key_input.text() == "/keys/login"
    assert widget.node_input.text() == "node002"


def test_remote_config_rejected_batch_target_change_leaves_form_unchanged(qapp):
    widget = RemoteConfigWidget()
    widget.host_input.setText("alice@login-old")
    widget.key_input.setText("/keys/old-login")
    widget.radio_key.setChecked(True)
    widget.node_group.setChecked(True)
    widget.node_input.setText("node-old")
    widget.radio_node_key.setChecked(True)
    widget.node_key_input.setText("/keys/old-node")
    widget.openbench_input.setText("/remote/old")
    widget._confirmed_server_config = widget._current_server_config()
    widget._confirmed_node_config = widget._current_node_config()
    widget._confirmed_project_path = "/remote/old"
    widget._ssh_manager = type(
        "SSH",
        (),
        {
            "is_connected": True,
            "is_jump_connected": True,
            "disconnect": lambda self: setattr(self, "disconnects", getattr(self, "disconnects", 0) + 1),
            "disconnect_jump": lambda self: setattr(self, "jump_disconnects", getattr(self, "jump_disconnects", 0) + 1),
        },
    )()
    guard_calls = []
    widget.prepare_target_change = lambda: guard_calls.append(True) or False

    widget.set_config(
        {
            "host": "bob@login-new",
            "auth_type": "key",
            "key_file": "/keys/new-login",
            "use_jump": True,
            "jump_node": "node-new",
            "jump_auth": "key",
            "node_key_file": "/keys/new-node",
            "openbench_path": "/remote/new",
        }
    )

    assert guard_calls == [True]
    assert widget.host_input.text() == "alice@login-old"
    assert widget.key_input.text() == "/keys/old-login"
    assert widget.node_input.text() == "node-old"
    assert widget.node_key_input.text() == "/keys/old-node"
    assert widget.openbench_input.text() == "/remote/old"
    assert getattr(widget._ssh_manager, "disconnects", 0) == 0
    assert getattr(widget._ssh_manager, "jump_disconnects", 0) == 0


def test_remote_config_batch_refreshes_main_auth_visibility(qapp):
    widget = RemoteConfigWidget()
    widget.radio_password.setChecked(True)

    widget.set_config({"host": "alice@login", "auth_type": "key", "key_file": "/keys/login"})

    assert widget.radio_key.isChecked()
    assert widget.key_row_widget.isHidden() is False
    assert widget.password_row_widget.isHidden() is True


def test_remote_config_loads_non_secret_fields_when_credential_storage_fails(qapp, monkeypatch):
    from openbench.remote.credentials import CredentialStorageError

    class BrokenCredentials:
        def get_credential(self, host):
            raise CredentialStorageError("unreadable saved credentials")

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    widget = RemoteConfigWidget()
    widget._credential_manager = BrokenCredentials()
    widget.password_input.setText("old-login-secret")
    widget.node_password_input.setText("old-node-secret")

    widget.set_config(
        {"host": "alice@login", "auth_type": "key", "key_file": "/keys/login", "openbench_path": "/work/OpenBench"}
    )

    assert warnings == ["unreadable saved credentials"]
    assert widget.host_input.text() == "alice@login"
    assert widget.radio_key.isChecked()
    assert widget.key_input.text() == "/keys/login"
    assert widget.openbench_input.text() == "/work/OpenBench"
    assert widget.password_input.text() == ""
    assert widget.node_password_input.text() == ""


def test_remote_config_empty_host_clears_secret_fields(qapp):
    widget = RemoteConfigWidget()
    widget.password_input.setText("old-login-secret")
    widget.node_group.setChecked(True)
    widget.radio_node_password.setChecked(True)
    widget.node_password_input.setText("old-node-secret")

    widget.set_config({"host": "", "auth_type": "password", "use_jump": False})

    assert widget.password_input.text() == ""
    assert widget.node_password_input.text() == ""


def test_load_saved_credentials_without_saved_secret_preserves_non_secret_fields(qapp):
    class Creds:
        def get_credential(self, host):
            assert host == "alice@login"
            return None

    widget = RemoteConfigWidget()
    widget._credential_manager = Creds()
    widget.host_input.setText("alice@login")
    widget.radio_key.setChecked(True)
    widget.key_input.setText("/keys/login")
    widget.password_input.setText("old-login-secret")
    widget.cb_save_password.setChecked(True)
    widget.node_group.setChecked(True)
    widget.node_input.setText("node001")
    widget.radio_node_key.setChecked(True)
    widget.node_key_input.setText("/keys/node")
    widget.node_password_input.setText("old-node-secret")
    widget.openbench_input.setText("/work/OpenBench")

    widget._load_saved_credentials("alice@login")

    assert widget.host_input.text() == "alice@login"
    assert widget.radio_key.isChecked()
    assert widget.key_input.text() == "/keys/login"
    assert widget.node_group.isChecked() is True
    assert widget.node_input.text() == "node001"
    assert widget.radio_node_key.isChecked()
    assert widget.node_key_input.text() == "/keys/node"
    assert widget.openbench_input.text() == "/work/OpenBench"
    assert widget.password_input.text() == ""
    assert widget.node_password_input.text() == ""
    assert widget.cb_save_password.isChecked() is False


def test_load_saved_credentials_login_password_only_preserves_node_and_key(qapp):
    class Creds:
        def get_credential(self, host):
            assert host == "alice@login"
            return {"auth_type": "password", "password": "saved-login"}

    widget = RemoteConfigWidget()
    widget._credential_manager = Creds()
    widget.radio_key.setChecked(True)
    widget.key_input.setText("/keys/login")
    widget.node_group.setChecked(True)
    widget.node_input.setText("node001")
    widget.radio_node_key.setChecked(True)
    widget.node_key_input.setText("/keys/node")

    widget._load_saved_credentials("alice@login")

    assert widget.radio_password.isChecked()
    assert widget.password_input.text() == "saved-login"
    assert widget.key_input.text() == "/keys/login"
    assert widget.node_group.isChecked() is True
    assert widget.node_input.text() == "node001"
    assert widget.radio_node_key.isChecked()
    assert widget.node_key_input.text() == "/keys/node"


def test_load_saved_credentials_storage_failure_warns_without_mutation(qapp, monkeypatch):
    from openbench.remote.credentials import CredentialStorageError

    class BrokenCredentials:
        def get_credential(self, host):
            raise CredentialStorageError("keyring unavailable")

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    widget = RemoteConfigWidget()
    widget._credential_manager = BrokenCredentials()
    widget.host_input.setText("alice@login")
    widget.radio_key.setChecked(True)
    widget.key_input.setText("/keys/login")
    widget.password_input.setText("old-login-secret")
    widget.node_group.setChecked(True)
    widget.node_input.setText("node001")
    widget.radio_node_password.setChecked(True)
    widget.node_password_input.setText("old-node-secret")

    widget._load_saved_credentials("alice@login")

    assert warnings == ["keyring unavailable"]
    assert widget.host_input.text() == "alice@login"
    assert widget.radio_key.isChecked()
    assert widget.key_input.text() == "/keys/login"
    assert widget.node_group.isChecked() is True
    assert widget.node_input.text() == "node001"
    assert widget.radio_node_password.isChecked()
    assert widget.password_input.text() == "old-login-secret"
    assert widget.node_password_input.text() == "old-node-secret"


def test_remote_config_saved_credentials_are_loaded_inside_single_batch_guard(qapp):
    class Creds:
        def get_credential(self, host):
            assert host == "bob@login-new"
            return {"auth_type": "password", "password": "saved-login", "jump_node": "node-new"}

    widget = RemoteConfigWidget()
    widget._credential_manager = Creds()
    widget.host_input.setText("alice@login-old")
    widget.key_input.setText("/keys/old-login")
    widget.radio_key.setChecked(True)
    widget.node_group.setChecked(True)
    widget.node_input.setText("node-old")
    widget.radio_node_key.setChecked(True)
    widget.node_key_input.setText("/keys/old-node")
    widget._confirmed_server_config = widget._current_server_config()
    widget._confirmed_node_config = widget._current_node_config()
    widget._ssh_manager = type(
        "SSH",
        (),
        {
            "is_connected": True,
            "is_jump_connected": True,
            "disconnect": lambda self: setattr(self, "disconnects", getattr(self, "disconnects", 0) + 1),
            "disconnect_jump": lambda self: setattr(self, "jump_disconnects", getattr(self, "jump_disconnects", 0) + 1),
        },
    )()
    guard_calls = []
    widget.prepare_target_change = lambda: guard_calls.append(True) or True

    widget.set_config(
        {
            "host": "bob@login-new",
            "auth_type": "key",
            "key_file": "/keys/new-login",
            "use_jump": True,
            "jump_node": "node-new",
            "jump_auth": "none",
        }
    )

    assert guard_calls == [True]
    assert widget.host_input.text() == "bob@login-new"
    assert widget.radio_password.isChecked()
    assert widget.password_input.text() == "saved-login"
    assert widget.node_input.text() == "node-new"


@pytest.mark.parametrize("allow_change", [False, True])
def test_remote_config_saved_credentials_auth_change_uses_one_atomic_guard(qapp, allow_change):
    class Creds:
        def get_credential(self, host):
            assert host == "alice@login"
            return {"auth_type": "password", "password": "saved-login"}

    widget = RemoteConfigWidget()
    widget._credential_manager = Creds()
    widget.host_input.setText("alice@login")
    widget.key_input.setText("/keys/login")
    widget.radio_key.setChecked(True)
    widget.node_group.setChecked(False)
    widget._confirmed_server_config = widget._current_server_config()
    widget._confirmed_node_config = widget._current_node_config()
    ssh = type(
        "SSH",
        (),
        {
            "is_connected": True,
            "is_jump_connected": False,
            "disconnect": lambda self: setattr(self, "disconnects", getattr(self, "disconnects", 0) + 1),
        },
    )()
    widget._ssh_manager = ssh
    guard_calls = []
    widget.prepare_target_change = lambda: guard_calls.append(True) or allow_change

    widget.set_config({"host": "alice@login", "auth_type": "key", "key_file": "/keys/login", "use_jump": False})

    assert guard_calls == [True]
    if allow_change:
        assert widget.radio_password.isChecked()
        assert widget.password_input.text() == "saved-login"
        assert getattr(ssh, "disconnects", 0) == 1
    else:
        assert widget.radio_key.isChecked()
        assert widget.key_input.text() == "/keys/login"
        assert widget.password_input.text() == ""
        assert getattr(widget._ssh_manager, "disconnects", 0) == 0


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({"use_jump": False}, ()),
        ({"use_jump": True, "jump_node": "new", "jump_auth": "password"}, ("new", "password", "", "")),
        ({"use_jump": True, "jump_node": "old", "jump_auth": "none"}, ("old", "none", "", "")),
        (
            {"use_jump": True, "jump_node": "old", "jump_auth": "key", "node_key_file": "/explicit"},
            ("old", "key", "", "/explicit"),
        ),
        ({"use_jump": True, "jump_node": "old", "jump_auth": "password"}, ("old", "password", "stored", "")),
        ({}, ("old", "password", "stored", "")),
    ],
)
def test_saved_node_credentials_only_fill_matching_profile(qapp, settings, expected):
    from unittest.mock import Mock

    widget = RemoteConfigWidget()
    widget._credential_manager = Mock()
    widget._credential_manager.get_credential.return_value = {
        "auth_type": "password",
        "jump_node": "old",
        "jump_auth": "password",
        "node_password": "stored",
    }
    widget.set_config({"host": "alice@login", "auth_type": "agent", **settings})
    assert widget.radio_agent.isChecked()
    assert widget._current_node_config() == expected
    assert widget.node_password_input.text() == (expected[2] if expected else "")


def test_agent_login_round_trip_ignores_stale_credentials(qapp, monkeypatch):
    from unittest.mock import Mock

    from openbench.gui.widgets import remote_config

    widget = RemoteConfigWidget()
    widget.host_input.setText("alice@login")
    widget.password_input.setText("unused")
    widget.cb_save_password.setChecked(True)
    widget.radio_key.setChecked(True)
    widget.key_input.setText("/keys/unused")
    widget.radio_agent.setChecked(True)
    assert widget.password_row_widget.isHidden() and widget.key_row_widget.isHidden()
    config = widget.get_config()
    assert config["auth_type"] == "agent" and not config["key_file"]

    manager = Mock()
    widget._credential_manager = Mock()
    widget._credential_manager.get_credential.return_value = {"auth_type": "password", "password": "saved"}
    monkeypatch.setattr(remote_config, "SSHManager", lambda **kwargs: manager)
    monkeypatch.setattr(remote_config, "call_responsive", lambda fn: fn())
    monkeypatch.setattr(widget, "_query_remote_cpu_count", lambda manager: None)
    monkeypatch.setattr(remote_config.QMessageBox, "information", lambda *args: None)
    monkeypatch.setattr(remote_config.QMessageBox, "critical", lambda *args: pytest.fail(str(args)))
    widget._test_connection()
    manager.connect.assert_called_once_with("alice@login")
    widget._credential_manager.save_credential.assert_not_called()

    widget.radio_key.setChecked(True)
    manager.disconnect.assert_called_once()
    widget.set_config(config)
    assert widget.radio_agent.isChecked()
    assert widget._current_server_config() == ("alice@login", "agent", "", "")


def test_test_connection_passes_compute_node_key_to_jump_connect(qapp, monkeypatch):
    from openbench.gui.widgets import remote_config

    calls = []

    class FakeManager:
        def __init__(self, host_key_callback=None):
            self.is_connected = True

        def connect(self, host, password=None, key_file=None):
            calls.append(("connect", host, password, key_file))

        def connect_with_jump(self, **kwargs):
            calls.append(("jump", kwargs))

        def execute(self, command, timeout=None):
            return "banner\n64\n", "", 0

    monkeypatch.setattr(remote_config, "SSHManager", FakeManager)
    monkeypatch.setattr(remote_config.QMessageBox, "information", staticmethod(lambda *args, **kwargs: None))
    monkeypatch.setattr(remote_config.QMessageBox, "critical", staticmethod(lambda *args, **kwargs: None))

    widget = RemoteConfigWidget()
    widget.host_input.setText("alice@login")
    widget.password_input.setText("login-pw")
    widget.node_group.setChecked(True)
    widget.node_input.setText("node001")
    widget.radio_node_key.setChecked(True)
    widget.node_key_input.setText("/keys/node")

    widget._test_connection()

    assert ("jump", {"main_host": "node001", "main_password": None, "main_key_file": "/keys/node"}) in calls


def test_save_current_credentials_includes_compute_node_secret(qapp):
    saved = []

    class Creds:
        def save_credential(self, **kwargs):
            saved.append(kwargs)

    widget = RemoteConfigWidget()
    widget._credential_manager = Creds()
    widget.host_input.setText("alice@login")
    widget.radio_key.setChecked(True)
    widget.key_input.setText("/keys/login")
    widget.node_group.setChecked(True)
    widget.node_input.setText("node001")
    widget.radio_node_key.setChecked(True)
    widget.node_key_input.setText("/keys/node")

    widget._save_current_credentials()

    assert saved == [
        {
            "host": "alice@login",
            "auth_type": "key",
            "password": None,
            "key_file": "/keys/login",
            "jump_node": "node001",
            "jump_auth": "key",
            "node_key_file": "/keys/node",
        }
    ]


def test_load_saved_credentials_restores_compute_node_key(qapp):
    class Creds:
        def get_credential(self, host):
            return {
                "auth_type": "password",
                "password": "login-pw",
                "jump_node": "node001",
                "jump_auth": "key",
                "node_key_file": "/keys/node",
            }

    widget = RemoteConfigWidget()
    widget._credential_manager = Creds()

    widget._load_saved_credentials("alice@login")

    assert widget.password_input.text() == "login-pw"
    assert widget.node_group.isChecked() is True
    assert widget.node_input.text() == "node001"
    assert widget.radio_node_key.isChecked() is True
    assert widget.node_key_input.text() == "/keys/node"


def test_reset_to_defaults_keeps_compute_node_auth_none(qapp):
    widget = RemoteConfigWidget()
    widget.radio_node_password.setChecked(True)

    widget.reset_to_defaults()

    assert widget.radio_node_none.isChecked() is True
    assert widget.openbench_input.text() == "~/OpenBench"
    assert widget.get_config()["openbench_source_path"] == ""
    assert widget.openbench_package_input.text() == ""


def test_update_remote_cpu_count_ignores_banner_lines(qapp, monkeypatch):
    from openbench.gui.widgets import remote_config

    class SSH:
        is_connected = True

    def fake_execute(_ssh, command, timeout=None):
        return "Welcome to cluster\n64\n", "", 0

    monkeypatch.setattr(remote_config, "execute_responsive", fake_execute)
    widget = RemoteConfigWidget()
    widget._ssh_manager = SSH()

    assert widget._finish_handshake(
        widget._ssh_manager, widget._current_server_config(), (), widget.openbench_input.text()
    )

    assert widget.cpu_available_label.text() == "(Available on remote: 64)"
    assert widget.num_cores_spin.maximum() == 64


def test_parse_ssh_config_splits_multiple_host_aliases(tmp_path, monkeypatch):
    from openbench.gui.widgets import remote_config

    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    (ssh_dir / "config").write_text(
        "Host login login-short *.internal\n"
        "  HostName login.example.org\n"
        "  User alice\n"
        "  Port 2222\n"
        "  IdentityFile ~/.ssh/id_login\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(remote_config.platform, "system", lambda: "Darwin")

    hosts = remote_config.parse_ssh_config()

    assert [host["name"] for host in hosts] == ["login", "login-short"]
    assert {host["hostname"] for host in hosts} == {"login.example.org"}
    assert {host["user"] for host in hosts} == {"alice"}
    assert {host["port"] for host in hosts} == {"2222"}


def test_remote_config_recovers_source_root_from_detected_src_package(qapp):
    widget = RemoteConfigWidget()
    widget._openbench_source_path = ""
    widget.openbench_package_input.setText("/tera/OpenBench/src/openbench")

    assert widget.get_config()["openbench_source_path"] == "/tera/OpenBench"


def test_host_input_click_emits_with_existing_text(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from openbench.gui.widgets.remote_config import ClickableLineEdit

    line_edit = ClickableLineEdit()
    clicks = []
    line_edit.clicked.connect(lambda: clicks.append(True))
    line_edit.setText("alice@login.example.org")

    QTest.mouseClick(line_edit, Qt.LeftButton)

    assert clicks == [True]


def test_primary_server_edit_invalidates_existing_connection(qapp):
    from unittest.mock import Mock

    widget = RemoteConfigWidget()
    widget.host_input.setText("alice@login")
    widget.password_input.setText("old-secret")
    ssh = Mock(is_connected=True)
    widget._ssh_manager = ssh
    widget._confirmed_server_config = widget._current_server_config()
    statuses = []
    widget.connection_status_changed.connect(statuses.append)

    widget.password_input.setText("new-secret")

    ssh.disconnect.assert_called_once_with()
    assert widget._ssh_manager is None
    assert statuses == [False]


def test_compute_node_edit_pending_guard_restores_confirmed_target(qapp):
    widget = RemoteConfigWidget()
    widget._ssh_manager = type(
        "SSH",
        (),
        {
            "is_connected": True,
            "is_jump_connected": True,
            "disconnect_jump": lambda self: setattr(self, "disconnects", getattr(self, "disconnects", 0) + 1),
        },
    )()
    widget.node_group.setChecked(True)
    widget.node_input.setText("node-a")
    widget._confirmed_node_config = widget._current_node_config()
    widget.prepare_target_change = lambda: False
    config_changed = []
    status_changed = []
    widget.config_changed.connect(lambda: config_changed.append(True))
    widget.connection_status_changed.connect(status_changed.append)
    config_changed.clear()

    widget.node_input.setText("node-b")

    assert widget.node_input.text() == "node-a"
    assert getattr(widget._ssh_manager, "disconnects", 0) == 0
    assert config_changed == []
    assert status_changed == []


def test_compute_node_edit_without_pending_disconnects_old_target(qapp):
    widget = RemoteConfigWidget()
    widget._ssh_manager = type(
        "SSH",
        (),
        {
            "is_connected": True,
            "is_jump_connected": True,
            "disconnect_jump": lambda self: setattr(self, "disconnects", getattr(self, "disconnects", 0) + 1),
        },
    )()
    widget.node_group.setChecked(True)
    widget.node_input.setText("node-a")
    widget._confirmed_node_config = widget._current_node_config()
    widget.prepare_target_change = lambda: True
    status_changed = []
    widget.connection_status_changed.connect(status_changed.append)

    widget.node_input.setText("node-b")

    assert getattr(widget._ssh_manager, "disconnects", 0) == 1
    assert widget._confirmed_node_config is None
    assert status_changed == [False]


def test_manual_compute_disconnect_pending_guard_keeps_target(qapp):
    widget = RemoteConfigWidget()
    widget._ssh_manager = type(
        "SSH",
        (),
        {
            "is_connected": True,
            "_jump_client": object(),
            "disconnect_jump": lambda self: setattr(self, "disconnects", getattr(self, "disconnects", 0) + 1),
        },
    )()
    widget.node_group.setChecked(True)
    widget.node_input.setText("node-a")
    widget._confirmed_node_config = widget._current_node_config()
    widget.prepare_target_change = lambda: False

    widget._disconnect_node(silent=False)

    assert widget.node_input.text() == "node-a"
    assert getattr(widget._ssh_manager, "disconnects", 0) == 0
    assert widget._confirmed_node_config is not None


def test_manual_compute_disconnect_falls_back_to_login_target(qapp):
    class SSH:
        is_connected = True
        is_jump_connected = True
        _jump_client = object()

        def select_main_target(self):
            self.select_calls = getattr(self, "select_calls", 0) + 1
            self.is_jump_connected = False
            self._jump_client = None

    widget = RemoteConfigWidget()
    widget._ssh_manager = SSH()
    widget.node_group.setChecked(True)
    widget.node_input.setText("node-a")
    widget._confirmed_node_config = widget._current_node_config()
    widget.prepare_target_change = lambda: True
    status_changed = []
    widget.connection_status_changed.connect(status_changed.append)

    widget._disconnect_node(silent=False)

    assert widget._ssh_manager.select_calls == 1
    assert widget.node_group.isChecked() is False
    assert widget._confirmed_node_config == ()
    assert status_changed == [True]


def test_main_server_edit_pending_guard_restores_confirmed_connection(qapp):
    widget = RemoteConfigWidget()
    ssh = type(
        "SSH",
        (),
        {
            "is_connected": True,
            "disconnect": lambda self: setattr(self, "disconnects", getattr(self, "disconnects", 0) + 1),
        },
    )()
    widget._ssh_manager = ssh
    widget.host_input.setText("alice@login")
    widget.password_input.setText("old")
    widget._confirmed_server_config = widget._current_server_config()
    widget.prepare_target_change = lambda: False
    config_changed = []
    widget.config_changed.connect(lambda: config_changed.append(True))
    config_changed.clear()

    widget.password_input.setText("new")

    assert widget.password_input.text() == "old"
    assert widget._ssh_manager is ssh
    assert getattr(ssh, "disconnects", 0) == 0
    assert config_changed == []


def test_compute_reconnect_success_emits_connected(qapp, monkeypatch):
    from openbench.gui.widgets import remote_config

    class SSH:
        is_connected = True
        is_jump_connected = False

        def connect_with_jump(self, **kwargs):
            self.kwargs = kwargs
            self.is_jump_connected = True

    widget = RemoteConfigWidget()
    widget._ssh_manager = SSH()
    widget.node_group.setChecked(True)
    widget.node_input.setText("node-b")
    widget._query_remote_cpu_count = lambda manager: None
    monkeypatch.setattr(remote_config, "call_responsive", lambda fn: fn())
    status_changed = []
    widget.connection_status_changed.connect(status_changed.append)

    widget._confirm_node_connection()

    assert status_changed[-1] is True
    assert widget._confirmed_node_config == widget._current_node_config()


def test_cancelled_compute_password_prompt_does_not_prepare_target_change(qapp, monkeypatch):
    from openbench.gui.widgets import remote_config

    widget = RemoteConfigWidget()
    widget._ssh_manager = type("SSH", (), {"is_connected": True, "is_jump_connected": True})()
    widget.node_group.setChecked(True)
    widget.node_input.setText("node-a")
    widget.radio_node_password.setChecked(True)
    widget.node_password_input.setText("old-secret")
    widget._confirmed_node_config = widget._current_node_config()
    widget.node_input.blockSignals(True)
    widget.node_password_input.blockSignals(True)
    widget.node_input.setText("node-b")
    widget.node_password_input.clear()
    widget.node_password_input.blockSignals(False)
    widget.node_input.blockSignals(False)
    prepare_calls = []
    widget.prepare_target_change = lambda: prepare_calls.append(True) or True
    monkeypatch.setattr(remote_config.QInputDialog, "getText", lambda *args: ("", False))

    widget._confirm_node_connection()

    assert prepare_calls == []
    assert widget._ssh_manager.is_jump_connected is True


def test_manual_server_disconnect_pending_guard_keeps_connection(qapp):
    widget = RemoteConfigWidget()
    ssh = type(
        "SSH",
        (),
        {
            "is_connected": True,
            "disconnect": lambda self: setattr(self, "disconnects", getattr(self, "disconnects", 0) + 1),
        },
    )()
    widget._ssh_manager = ssh
    widget.host_input.setText("alice@login")
    widget._confirmed_server_config = widget._current_server_config()
    widget.prepare_target_change = lambda: False
    status_changed = []
    widget.connection_status_changed.connect(status_changed.append)

    widget._disconnect_server()

    assert widget._ssh_manager is ssh
    assert getattr(ssh, "disconnects", 0) == 0
    assert status_changed == []


def test_pending_guard_restores_node_auth_without_recursive_config_change(qapp):
    widget = RemoteConfigWidget()
    widget._ssh_manager = type("SSH", (), {"is_connected": True, "is_jump_connected": True})()
    widget.node_group.setChecked(True)
    widget.node_input.setText("node-a")
    widget.radio_node_password.setChecked(True)
    widget.node_password_input.setText("secret")
    widget._confirmed_node_config = widget._current_node_config()
    guard_calls = []
    widget.prepare_target_change = lambda: guard_calls.append(True) or False
    config_changed = []
    widget.config_changed.connect(lambda: config_changed.append(True))
    config_changed.clear()

    widget.radio_node_key.setChecked(True)

    assert widget.radio_node_password.isChecked()
    assert not widget.radio_node_key.isChecked()
    assert widget.node_password_input.text() == "secret"
    assert guard_calls == [True]
    assert config_changed == []


def test_enabled_compute_without_node_is_not_connected(qapp):
    widget = RemoteConfigWidget()
    widget._ssh_manager = type("SSH", (), {"is_connected": True, "is_jump_connected": False})()
    widget.node_group.setChecked(True)
    widget.node_input.clear()

    assert widget.is_connected() is False


def test_unchecked_compute_requires_an_active_direct_target(qapp):
    widget = RemoteConfigWidget()
    widget._ssh_manager = type(
        "SSH",
        (),
        {
            "is_connected": True,
            "is_jump_connected": False,
            "get_active_target_identity": lambda self: None,
        },
    )()

    assert widget.is_connected() is False


@pytest.mark.parametrize("auth", ["password", "key", "none"])
def test_standalone_credentials_only_restore_selected_node_auth_fields(qapp, auth):
    class Credentials:
        def get_credential(self, host):
            return {
                "jump_node": "node-a",
                "jump_auth": auth,
                "node_password": "stored-secret",
                "node_key_file": "/keys/stored",
            }

    widget = RemoteConfigWidget()
    widget._credential_manager = Credentials()
    widget.node_key_input.setText("/keys/current")
    widget._load_saved_credentials("alice@login")

    assert widget.node_password_input.text() == ("stored-secret" if auth == "password" else "")
    assert widget.node_key_input.text() == ("/keys/stored" if auth == "key" else "/keys/current")


def test_disabling_compute_selects_main_target_and_rebuilds_storage(qapp):
    class SSH:
        is_connected = True
        is_jump_connected = True

        def select_main_target(self):
            self.select_calls = getattr(self, "select_calls", 0) + 1
            self.is_jump_connected = False

    widget = RemoteConfigWidget()
    widget.node_group.setChecked(True)
    widget.node_input.setText("node-a")
    widget._ssh_manager = SSH()
    widget._confirmed_node_config = widget._current_node_config()
    widget.prepare_target_change = lambda: True
    status_changed = []
    widget.connection_status_changed.connect(status_changed.append)

    widget.node_group.setChecked(False)

    assert widget._ssh_manager.select_calls == 1
    assert widget._confirmed_node_config == ()
    assert status_changed == [True]


def test_enabling_compute_pending_guard_restores_direct_target(qapp):
    widget = RemoteConfigWidget()
    widget._ssh_manager = type("SSH", (), {"is_connected": True, "is_jump_connected": False})()
    widget.node_input.setText("node-a")
    widget._confirmed_node_config = ()
    widget.prepare_target_change = lambda: False
    status_changed = []
    widget.connection_status_changed.connect(status_changed.append)

    widget.node_group.setChecked(True)

    assert widget.node_group.isChecked() is False
    assert widget._confirmed_node_config == ()
    assert status_changed == []


def test_openbench_path_change_rebuilds_storage_on_same_connection(qapp):
    widget = RemoteConfigWidget()
    widget._ssh_manager = type("SSH", (), {"is_connected": True, "is_jump_connected": False})()
    widget.openbench_input.setText("/remote/old")
    widget._confirmed_project_path = "/remote/old"
    widget.prepare_target_change = lambda: True
    status_changed = []
    widget.connection_status_changed.connect(status_changed.append)

    widget.openbench_input.setText("/remote/new")

    assert widget._confirmed_project_path == "/remote/new"
    assert status_changed == [True]


def test_openbench_path_change_with_pending_sync_restores_old_path(qapp):
    widget = RemoteConfigWidget()
    widget._ssh_manager = type("SSH", (), {"is_connected": True, "is_jump_connected": False})()
    widget.openbench_input.setText("/remote/old")
    widget._confirmed_project_path = "/remote/old"
    widget.prepare_target_change = lambda: False
    config_changed = []
    widget.config_changed.connect(lambda: config_changed.append(True))
    config_changed.clear()

    widget.openbench_input.setText("/remote/new")

    assert widget.openbench_input.text() == "/remote/old"
    assert widget._confirmed_project_path == "/remote/old"
    assert config_changed == []


def test_openbench_path_change_does_not_rebuild_without_active_target(qapp):
    widget = RemoteConfigWidget()
    widget._ssh_manager = type(
        "SSH",
        (),
        {
            "is_connected": True,
            "is_jump_connected": False,
            "get_active_target_identity": lambda self: None,
        },
    )()
    widget.openbench_input.setText("/remote/old")
    widget._confirmed_project_path = "/remote/old"
    widget.prepare_target_change = lambda: True
    status_changed = []
    widget.connection_status_changed.connect(status_changed.append)

    widget.openbench_input.setText("/remote/new")

    assert widget._confirmed_project_path == "/remote/new"
    assert status_changed == []
