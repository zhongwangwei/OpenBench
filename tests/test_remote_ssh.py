import select as select_module
from unittest.mock import Mock

import pytest

from openbench.remote import ssh as ssh_module
from openbench.remote.ssh import SSHConnectionError, SSHManager

pytest.importorskip("paramiko")


class FakeSSHClient:
    instances = []

    def __init__(self, *, raise_on_connect=False):
        self.raise_on_connect = raise_on_connect
        self.connect_kwargs = None
        self.closed = False
        self.policy = None
        FakeSSHClient.instances.append(self)

    def set_missing_host_key_policy(self, policy):
        self.policy = policy

    def connect(self, **kwargs):
        self.connect_kwargs = kwargs
        if self.raise_on_connect:
            raise RuntimeError("connect failed")

    def close(self):
        self.closed = True

    def get_transport(self):
        return FakeTransport()


class FakeTransport:
    def __init__(self):
        self.channel = FakeChannel()

    def is_active(self):
        return True

    def open_channel(self, *args, **kwargs):
        return self.channel


class FakeChannel:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class StreamChannel:
    def __init__(self):
        self.closed = False
        self.stdout = [b"first\n", b"second\n"]

    def exec_command(self, command):
        self.command = command

    def setblocking(self, value):
        self.blocking = value

    def exit_status_ready(self):
        return not self.stdout

    def recv_ready(self):
        return bool(self.stdout)

    def recv_stderr_ready(self):
        return False

    def recv(self, size):
        return self.stdout.pop(0)

    def recv_stderr(self, size):
        return b""

    def recv_exit_status(self):
        return 0

    def close(self):
        self.closed = True

    def fileno(self):
        return 0


class StreamTransport(FakeTransport):
    def __init__(self):
        self.channel = StreamChannel()

    def open_session(self):
        return self.channel


@pytest.mark.parametrize("auth", [{}, {"password": "secret"}, {"password": ""}, {"key_file": "/keys/id_rsa"}])
def test_connect_only_discovers_keys_without_explicit_credentials(monkeypatch, auth):
    client = FakeSSHClient()
    monkeypatch.setattr(ssh_module.paramiko, "SSHClient", lambda: client)

    SSHManager().connect("alice@example.org", **auth)

    assert client.connect_kwargs["allow_agent"] is (not auth)
    assert client.connect_kwargs["look_for_keys"] is (not auth)


def test_connect_forwards_private_key_passphrase(monkeypatch):
    FakeSSHClient.instances = []
    monkeypatch.setattr(ssh_module.paramiko, "SSHClient", FakeSSHClient)

    manager = SSHManager(auto_add_host_keys=True)
    manager.connect("alice@example.org", key_file="/keys/id_rsa", passphrase="key-passphrase")

    kwargs = FakeSSHClient.instances[0].connect_kwargs
    assert kwargs["key_filename"] == "/keys/id_rsa"
    assert kwargs["passphrase"] == "key-passphrase"


def test_jump_connection_failure_closes_partial_channel(monkeypatch):
    main_client = FakeSSHClient()
    manager = SSHManager(auto_add_host_keys=True)
    manager._client = main_client
    manager._user = "alice"
    channel = main_client.get_transport().channel

    class RaisingSSHClient(FakeSSHClient):
        def __init__(self):
            super().__init__(raise_on_connect=True)

    transport = FakeTransport()
    channel = transport.channel
    main_client.get_transport = lambda: transport
    monkeypatch.setattr(ssh_module.paramiko, "SSHClient", RaisingSSHClient)

    with pytest.raises(SSHConnectionError, match="Jump connection failed"):
        manager.connect_with_jump("node001", main_password="secret")

    assert channel.closed is True
    assert manager._jump_client is None
    assert manager._jump_channel is None


def test_reconnect_closes_existing_jump_connection(monkeypatch):
    FakeSSHClient.instances = []
    monkeypatch.setattr(ssh_module.paramiko, "SSHClient", FakeSSHClient)
    manager = SSHManager(auto_add_host_keys=True)
    jump_client = FakeSSHClient()
    jump_channel = FakeChannel()
    manager._jump_client = jump_client
    manager._jump_channel = jump_channel

    manager.connect("alice@example.org", password="secret")

    assert jump_client.closed is True
    assert jump_channel.closed is True
    assert manager._jump_client is None
    assert manager._jump_channel is None


def test_detect_python_interpreters_records_suppressed_method_errors():
    manager = SSHManager(auto_add_host_keys=True)
    manager._user = "alice"
    calls = []

    def fake_execute(command, timeout=None):
        calls.append(command)
        if command == "echo $HOME":
            return "/home/alice\n", "", 0
        if "miniconda" in command:
            raise RuntimeError("ls failed")
        if "which python3" in command:
            return "/home/alice/miniconda3/bin/python\n", "", 0
        return "", "", 1

    manager.execute = fake_execute

    assert manager.detect_python_interpreters() == ["/home/alice/miniconda3/bin/python"]
    assert "Python discovery command failed" in manager.last_detection_errors[0]
    assert "ls failed" in manager.last_detection_errors[0]


class FakeSFTPDirs:
    def __init__(self):
        self.dirs = set()
        self.mkdir_calls = []

    def stat(self, path):
        if path not in self.dirs:
            raise FileNotFoundError(path)

    def mkdir(self, path):
        self.mkdir_calls.append(path)
        self.dirs.add(path)


def test_ensure_remote_dir_preserves_relative_paths():
    manager = SSHManager(auto_add_host_keys=True)
    sftp = FakeSFTPDirs()
    manager._get_sftp = lambda: sftp

    manager._ensure_remote_dir("relative/path")

    assert sftp.mkdir_calls == ["relative", "relative/path"]


def test_ensure_remote_dir_preserves_absolute_paths():
    manager = SSHManager(auto_add_host_keys=True)
    sftp = FakeSFTPDirs()
    manager._get_sftp = lambda: sftp

    manager._ensure_remote_dir("/remote/path")

    assert sftp.mkdir_calls == ["/remote", "/remote/path"]


def test_execute_stream_closes_channel_when_generator_is_closed(monkeypatch):
    manager = SSHManager(auto_add_host_keys=True)
    transport = StreamTransport()

    class Client:
        def get_transport(self):
            return transport

    manager._client = Client()
    monkeypatch.setattr(select_module, "select", lambda *args, **kwargs: ([], [], []))

    stream = manager.execute_stream("long command")
    assert next(stream) == "first\n"
    stream.close()

    assert transport.channel.closed is True


def test_jump_connection_failure_disconnects_main_to_avoid_login_node_fallback(monkeypatch):
    main_client = FakeSSHClient()
    manager = SSHManager(auto_add_host_keys=True)
    manager._client = main_client
    manager._user = "alice"

    class RaisingSSHClient(FakeSSHClient):
        def __init__(self):
            super().__init__(raise_on_connect=True)

    monkeypatch.setattr(ssh_module.paramiko, "SSHClient", RaisingSSHClient)

    with pytest.raises(SSHConnectionError, match="Jump connection failed"):
        manager.connect_with_jump("node001", main_password="secret")

    assert main_client.closed is True
    assert manager.get_active_client() is None


def test_disconnected_requested_compute_node_never_falls_back_to_login_node():
    manager = SSHManager(auto_add_host_keys=True)
    manager._client = FakeSSHClient()
    manager._jump_required = True

    assert manager.get_active_client() is None


@pytest.mark.parametrize("host", ["missing-user", "@login", "alice@"])
def test_invalid_reconnect_keeps_disconnected_jump_target_unavailable(monkeypatch, host):
    monkeypatch.setattr(ssh_module.paramiko, "SSHClient", FakeSSHClient)
    manager = SSHManager()
    manager.connect("alice@login")
    manager.connect_with_jump("node001")
    manager.disconnect_jump()

    with pytest.raises(SSHConnectionError):
        manager.connect(host)

    assert manager.get_active_target_identity() is None
    assert manager.get_active_client() is None
    manager.connect("alice@new-login")
    assert manager.get_active_target_identity() == ("direct", "alice", "new-login", 22)


@pytest.mark.parametrize("auth", [{}, {"main_password": ""}, {"main_key_file": ""}])
def test_jump_only_discovers_keys_for_omitted_credentials(monkeypatch, auth):
    monkeypatch.setattr(ssh_module.paramiko, "SSHClient", FakeSSHClient)
    manager = SSHManager()
    manager.connect("alice@login")
    manager.connect_with_jump("node001", **auth)

    kwargs = manager.get_active_client().connect_kwargs
    assert kwargs["allow_agent"] is (not auth)
    assert kwargs["look_for_keys"] is (not auth)
    assert kwargs.get("password") == auth.get("main_password")
    assert kwargs.get("key_filename") == auth.get("main_key_file")


@pytest.mark.parametrize("jump", [False, True])
@pytest.mark.parametrize("operation", ["stream", "sftp"])
def test_channel_open_disconnect_preserves_ssh_error_cause(monkeypatch, jump, operation):
    monkeypatch.setattr(ssh_module.paramiko, "SSHClient", FakeSSHClient)
    manager = SSHManager()
    manager.connect("alice@login")
    if jump:
        manager.connect_with_jump("node001")
    client = manager.get_active_client()
    error = ssh_module.SSHException("disconnected")
    transport = Mock()
    transport.open_session.side_effect = error
    client.get_transport = lambda: transport
    client.open_sftp = Mock(side_effect=error)

    with pytest.raises(SSHConnectionError, match="disconnected") as exc:
        if operation == "stream":
            next(manager.execute_stream("echo ok"))
        else:
            manager.open_sftp().stat(".")
    assert exc.value.__cause__ is error
    assert manager._sftp is None and manager._jump_sftp is None


@pytest.fixture
def command_session(monkeypatch):
    manager = SSHManager()
    client = Mock()
    manager.get_active_client = lambda: client
    channel = client.get_transport.return_value.open_session.return_value
    client.exec_command.return_value = (Mock(), Mock(channel=channel), Mock())
    channel.exit_status_ready.return_value = True
    channel.recv_ready.return_value = channel.recv_stderr_ready.return_value = False
    monkeypatch.setattr(select_module, "select", lambda *args: ([], [], []))
    return manager, client, channel


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("operation", ["exec_command", "exit_status_ready", "recv", "recv_stderr", "recv_exit_status"])
@pytest.mark.parametrize("error_type", [ssh_module.SSHException, EOFError, OSError])
def test_command_disconnect_preserves_cause_and_closes_resources(command_session, stream, operation, error_type):
    manager, client, channel = command_session
    channel.recv_ready.return_value = operation == "recv"
    channel.recv_stderr_ready.return_value = operation == "recv_stderr"
    error = error_type("disconnected")
    endpoint = client if not stream and operation == "exec_command" else channel
    getattr(endpoint, operation).side_effect = error

    with pytest.raises(SSHConnectionError, match="disconnected") as exc:
        if stream:
            list(manager.execute_stream("echo ok"))
        else:
            manager.execute("echo ok")
    assert exc.value.__cause__ is error
    if stream:
        channel.close.assert_called_once()
    elif operation != "exec_command":
        for pipe in client.exec_command.return_value:
            pipe.close.assert_called_once()


@pytest.mark.parametrize("kind", ["execute_abort", "stream_abort", "callback", "on_idle"])
def test_command_hook_errors_are_not_transport_errors(command_session, kind):
    manager, _, channel = command_session
    channel.exit_status_ready.return_value = False
    channel.recv_ready.return_value = kind == "callback"
    channel.recv.return_value = b"line\n"
    error = ssh_module.SSHException("hook failed") if kind.endswith("_abort") else OSError("hook failed")
    hook = Mock(side_effect=error)
    with pytest.raises(type(error)) as exc:
        if kind == "execute_abort":
            manager.execute("echo ok", should_abort=hook)
        else:
            name = "should_abort" if kind == "stream_abort" else kind
            list(manager.execute_stream("echo ok", **{name: hook}))
    assert exc.value is error


def test_closed_transport_rejects_commands_and_sftp_without_paramiko_attribute_errors():
    manager = SSHManager()
    manager._client = ssh_module.paramiko.SSHClient()

    assert not manager.test_connection()
    with pytest.raises(SSHConnectionError, match="Must connect"):
        manager.connect_with_jump("node001")
    with pytest.raises(SSHConnectionError, match="Not connected"):
        manager.execute("echo ok")
    with pytest.raises(SSHConnectionError, match="Not connected"):
        next(manager.execute_stream("echo ok"))
    with pytest.raises(SSHConnectionError, match="Not connected"):
        manager.open_sftp().stat(".")


def test_disconnect_before_command_opens_channel_is_a_connection_error():
    manager = SSHManager()

    class DisconnectingClient(ssh_module.paramiko.SSHClient):
        def get_transport(self):
            return FakeTransport()

        def exec_command(self, command, timeout):
            manager.disconnect()
            return super().exec_command(command, timeout=timeout)

    manager._client = DisconnectingClient()
    with pytest.raises(SSHConnectionError, match="Not connected"):
        manager.execute("echo ok")


def test_detect_conda_envs_uses_last_absolute_path_from_noisy_login_shell():
    manager = SSHManager(auto_add_host_keys=True)
    calls = []

    def fake_execute(command, timeout=None):
        calls.append(command)
        if command == "echo $HOME":
            return "/home/alice\n", "", 0
        if "ls -d" in command:
            return "", "", 1
        if "which conda" in command:
            return "Welcome\n/home/alice/miniconda3/bin/conda\n", "", 0
        if command == "/home/alice/miniconda3/bin/conda env list":
            return (
                "# conda environments:\n"
                "base * /home/alice/miniconda3\n"
                "openbench /home/alice/miniconda3/envs/openbench\n",
                "",
                0,
            )
        return "", "", 1

    manager.execute = fake_execute

    assert manager.detect_conda_envs() == [
        ("base", "/home/alice/miniconda3"),
        ("openbench", "/home/alice/miniconda3/envs/openbench"),
    ]


def test_open_sftp_proxy_serializes_cached_client_operations():
    import threading
    import time

    class UnsafeSFTP:
        def __init__(self):
            self.active = 0
            self.max_active = 0

        def put(self, local, remote):
            current = self.active + 1
            self.active = current
            self.max_active = max(self.max_active, current)
            time.sleep(0.01)
            self.active -= 1

    sftp = UnsafeSFTP()
    manager = SSHManager(auto_add_host_keys=True)
    manager._get_sftp = lambda: sftp
    proxy = manager.open_sftp()

    threads = [threading.Thread(target=proxy.put, args=(str(i), str(i))) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sftp.max_active == 1


def test_parse_host_string_supports_ipv6_forms():
    manager = SSHManager(auto_add_host_keys=True)

    assert manager._parse_host_string("alice@[2001:db8::1]:2222") == ("alice", "2001:db8::1", 2222)
    assert manager._parse_host_string("alice@2001:db8::1") == ("alice", "2001:db8::1", 22)
    assert manager._parse_host_string("alice@example.org:2200") == ("alice", "example.org", 2200)


def test_sftp_operations_expand_tilde_remote_paths(tmp_path):
    class SFTP(FakeSFTPDirs):
        def __init__(self):
            super().__init__()
            self.put_calls = []

        def put(self, local, remote):
            self.put_calls.append((local, remote))

    manager = SSHManager(auto_add_host_keys=True)
    sftp = SFTP()
    manager._get_sftp = lambda: sftp
    manager._get_home_dir = lambda: "/home/alice"
    local_file = tmp_path / "openbench.yaml"
    local_file.write_text("project: {}\n", encoding="utf-8")

    manager.upload_file(str(local_file), "~/OpenBench/output/openbench.yaml")

    assert sftp.mkdir_calls == ["/home", "/home/alice", "/home/alice/OpenBench", "/home/alice/OpenBench/output"]
    assert sftp.put_calls == [(str(local_file), "/home/alice/OpenBench/output/openbench.yaml")]


def test_download_file_expands_tilde_remote_path(tmp_path):
    class SFTP:
        def __init__(self):
            self.get_calls = []

        def get(self, remote, local):
            self.get_calls.append((remote, local))

    manager = SSHManager(auto_add_host_keys=True)
    sftp = SFTP()
    manager._get_sftp = lambda: sftp
    manager._get_home_dir = lambda: "/home/alice"
    local_file = tmp_path / "out" / "openbench.yaml"

    manager.download_file("~/OpenBench/output/openbench.yaml", str(local_file))

    assert sftp.get_calls == [("/home/alice/OpenBench/output/openbench.yaml", str(local_file))]
    assert local_file.parent.is_dir()


def test_active_target_identity_for_direct_connection(monkeypatch):
    FakeSSHClient.instances = []
    monkeypatch.setattr(ssh_module.paramiko, "SSHClient", FakeSSHClient)
    manager = SSHManager(auto_add_host_keys=True)

    manager.connect("alice@login.example:2200", password="secret")

    assert manager.get_active_target_identity() == ("direct", "alice", "login.example", 2200)


def test_active_target_identity_for_jump_and_same_reconnect(monkeypatch):
    FakeSSHClient.instances = []
    monkeypatch.setattr(ssh_module.paramiko, "SSHClient", FakeSSHClient)
    manager = SSHManager(auto_add_host_keys=True)
    manager.connect("alice@login.example", password="secret")

    manager.connect_with_jump("node001", main_password="secret")
    first = manager.get_active_target_identity()
    manager.disconnect_jump()

    assert manager.get_active_target_identity() is None
    manager.connect_with_jump("node001", main_password="secret")

    assert first == ("jump", "alice", "login.example", 22, "node001", 22)
    assert manager.get_active_target_identity() == first


def test_select_main_target_explicitly_restores_login_execution(monkeypatch):
    FakeSSHClient.instances = []
    monkeypatch.setattr(ssh_module.paramiko, "SSHClient", FakeSSHClient)
    manager = SSHManager(auto_add_host_keys=True)
    manager.connect("alice@login.example", password="secret")
    manager.connect_with_jump("node001", main_password="secret")

    manager.select_main_target()

    assert manager.get_active_target_identity() == ("direct", "alice", "login.example", 22)
    assert manager.get_active_client() is manager._client


def test_remote_home_query_ignores_banner_and_is_cached_per_target():
    manager = SSHManager(auto_add_host_keys=True)
    identity = ("direct", "alice", "login.example", 22)
    calls = []
    manager._user = "alice"
    manager.get_active_target_identity = lambda: identity

    def execute(command, timeout=None):
        calls.append((command, timeout))
        return "Welcome to the cluster\n/home/alice\n", "", 0

    manager.execute = execute

    assert manager._get_home_dir() == "/home/alice"
    assert manager._get_home_dir() == "/home/alice"
    assert calls == [("echo $HOME", 5)]


def test_remote_home_with_spaces_is_used_for_sftp_and_quoted_glob_discovery(tmp_path):
    manager = SSHManager(auto_add_host_keys=True)
    manager._user = "alice"
    calls = []

    def fake_execute(command, timeout=None):
        calls.append(command)
        if command == "echo $HOME":
            return "/shared/Alice Doe\n", "", 0
        return "", "", 1

    manager.execute = fake_execute

    assert manager._get_home_dir() == "/shared/Alice Doe"
    manager.detect_python_interpreters()
    manager.detect_conda_envs()

    assert any("ls -d '/shared/Alice Doe'/miniconda*/bin/python" in call for call in calls)
    assert any("ls -d '/shared/Alice Doe'/miniconda*/bin/conda" in call for call in calls)


def test_jump_host_key_alias_includes_login_host_to_avoid_compute_name_collisions(monkeypatch):
    FakeSSHClient.instances = []
    monkeypatch.setattr(ssh_module.paramiko, "SSHClient", FakeSSHClient)
    manager = SSHManager(auto_add_host_keys=True)

    manager.connect("alice@login-a.example:2222", password="secret")
    manager.connect_with_jump("node001", main_password="node-secret")
    first_alias = FakeSSHClient.instances[-1].connect_kwargs["hostname"]
    manager.disconnect()

    manager.connect("alice@login-b.example:2222", password="secret")
    manager.connect_with_jump("node001", main_password="node-secret")
    second_alias = FakeSSHClient.instances[-1].connect_kwargs["hostname"]

    assert first_alias == "[login-a.example]:2222->node001:22"
    assert second_alias == "[login-b.example]:2222->node001:22"
    assert first_alias != second_alias
    assert manager.get_active_target_identity() == ("jump", "alice", "login-b.example", 2222, "node001", 22)
