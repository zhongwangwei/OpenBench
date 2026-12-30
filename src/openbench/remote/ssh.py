# -*- coding: utf-8 -*-
"""
SSH Manager for remote server connections.

Handles SSH connections, file transfers, and remote command execution.
"""

from __future__ import annotations

import os
import posixpath
import re
import shlex
import logging
import threading
import time
from pathlib import Path
from typing import Optional, Tuple, List, Callable, Generator

# Local GUI pages also use the pure path helpers in this module.
try:
    import paramiko
    from paramiko import MissingHostKeyPolicy, SSHClient, SSHException
    from paramiko.hostkeys import HostKeys
except ModuleNotFoundError as exc:
    if exc.name not in {"paramiko", "cryptography"}:
        raise
    paramiko = None
    MissingHostKeyPolicy = object

logger = logging.getLogger(__name__)


def quote_remote_path(path: str) -> str:
    """shlex-quote a remote path, expanding a leading tilde to $HOME.

    Plain ``shlex.quote('~/x')`` produces ``'~/x'`` — the shell then looks
    for a literal ``~`` directory. ``~/...`` is the documented remote
    default for openbench_path, so every quoted user path must go through
    this helper.
    """
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return '"$HOME"' + shlex.quote(path[1:])
    return shlex.quote(path)


def expand_remote_home(ssh_manager, path: str) -> str:
    """Expand leading ``~`` for non-shell remote APIs such as SFTP."""
    if path == "~" or path.startswith("~/"):
        get_home = getattr(ssh_manager, "_get_home_dir", None)
        if callable(get_home):
            home = str(get_home()).rstrip("/")
            if home:
                return home + ("" if path == "~" else path[1:])
    return path


class _LockedSFTPFile:
    def __init__(self, wrapped, lock: threading.RLock):
        self._wrapped = wrapped
        self._lock = lock

    def __enter__(self):
        with self._lock:
            entered = self._wrapped.__enter__()
        if entered is self._wrapped:
            return self
        return _LockedSFTPFile(entered, self._lock)

    def __exit__(self, exc_type, exc, tb):
        with self._lock:
            return self._wrapped.__exit__(exc_type, exc, tb)

    def __iter__(self):
        with self._lock:
            return iter(list(self._wrapped))

    def __getattr__(self, name):
        attr = getattr(self._wrapped, name)
        if not callable(attr):
            return attr

        def locked(*args, **kwargs):
            with self._lock:
                return attr(*args, **kwargs)

        return locked


class _LockedSFTPClient:
    def __init__(self, get_client: Callable[[], paramiko.SFTPClient], lock: threading.RLock):
        self._get_client = get_client
        self._lock = lock

    def __getattr__(self, name):
        with self._lock:
            attr = getattr(self._get_client(), name)
        if not callable(attr):
            return attr

        def locked(*args, **kwargs):
            with self._lock:
                result = attr(*args, **kwargs)
            if name == "open":
                return _LockedSFTPFile(result, self._lock)
            return result

        return locked


class SSHConnectionError(Exception):
    """SSH connection error."""

    pass


def _command_io(operation, *args, **kwargs):
    """Translate transport failures without catching errors from caller hooks."""
    try:
        return operation(*args, **kwargs)
    except (SSHException, EOFError, OSError) as exc:
        raise SSHConnectionError(f"Command execution failed: {exc}") from exc


class HostKeyVerificationError(Exception):
    """Host key verification failed."""

    pass


def _require_ssh():
    if paramiko is None:
        raise SSHConnectionError(
            "Remote connections require paramiko and cryptography. Install with: pip install 'colm-openbench[remote]'"
        )


class InteractiveHostKeyPolicy(MissingHostKeyPolicy):
    """Host key policy that prompts user for unknown hosts.

    This policy:
    1. Accepts hosts that are in the known_hosts file
    2. Calls a callback function for unknown hosts to get user confirmation
    3. Optionally saves confirmed hosts to the known_hosts file
    """

    def __init__(
        self,
        known_hosts_path: Optional[str] = None,
        confirm_callback: Optional[Callable[[str, str, str], bool]] = None,
        auto_add: bool = False,
    ):
        """Initialize the host key policy.

        Args:
            known_hosts_path: Path to known_hosts file. Defaults to ~/.openbench_wizard/known_hosts
            confirm_callback: Callback function that receives (hostname, key_type, fingerprint)
                            and returns True to accept the key, False to reject.
                            If None and host is unknown, raises HostKeyVerificationError.
            auto_add: If True, automatically add unknown hosts (less secure, for testing)
        """
        _require_ssh()
        self._known_hosts_path = known_hosts_path or self._get_default_known_hosts_path()
        self._confirm_callback = confirm_callback
        self._auto_add = auto_add
        self._host_keys = HostKeys()
        self._load_known_hosts()

    @staticmethod
    def _get_default_known_hosts_path() -> str:
        """Get the default known_hosts file path."""
        config_dir = Path.home() / ".openbench_wizard"
        config_dir.mkdir(parents=True, exist_ok=True)
        return str(config_dir / "known_hosts")

    def _load_known_hosts(self) -> None:
        """Load known hosts from file."""
        if os.path.exists(self._known_hosts_path):
            try:
                self._host_keys.load(self._known_hosts_path)
                logger.debug(f"Loaded known hosts from {self._known_hosts_path}")
            except Exception as e:
                logger.warning(f"Failed to load known hosts: {e}")

    def _save_host_key(self, hostname: str, key: paramiko.PKey) -> None:
        """Save a host key to the known_hosts file.

        Args:
            hostname: The hostname
            key: The host key to save
        """
        try:
            os.makedirs(os.path.dirname(self._known_hosts_path), exist_ok=True)

            self._host_keys.add(hostname, key.get_name(), key)

            self._host_keys.save(self._known_hosts_path)

            # Set restrictive permissions (Unix only)
            try:
                os.chmod(self._known_hosts_path, 0o600)
            except (OSError, AttributeError):
                pass  # Windows doesn't support chmod

            logger.info(f"Saved host key for {hostname}")
        except Exception as e:
            logger.warning(f"Failed to save host key: {e}")

    @staticmethod
    def get_fingerprint(key: paramiko.PKey) -> str:
        """Get the fingerprint of a host key.

        Args:
            key: The host key

        Returns:
            SHA256 fingerprint string
        """
        import hashlib
        import base64

        key_bytes = key.asbytes()
        digest = hashlib.sha256(key_bytes).digest()
        fingerprint = base64.b64encode(digest).decode("ascii").rstrip("=")
        return f"SHA256:{fingerprint}"

    def missing_host_key(self, client: SSHClient, hostname: str, key: paramiko.PKey) -> None:
        """Handle a missing host key.

        Args:
            client: The SSH client
            hostname: The hostname
            key: The host's public key

        Raises:
            HostKeyVerificationError: If the key is rejected
        """
        key_type = key.get_name()
        fingerprint = self.get_fingerprint(key)

        existing_key = self._host_keys.lookup(hostname)
        if existing_key is not None:
            # Host exists but key is different - potential MITM attack!
            if key_type in existing_key:
                stored_key = existing_key[key_type]
                if stored_key.asbytes() == key.asbytes():
                    # Same key, all good
                    return
                else:
                    # Different key - this is suspicious!
                    raise HostKeyVerificationError(
                        f"WARNING: Remote host identification has changed!\n"
                        f"Host: {hostname}\n"
                        f"Expected fingerprint: {self.get_fingerprint(stored_key)}\n"
                        f"Received fingerprint: {fingerprint}\n"
                        f"This could indicate a man-in-the-middle attack."
                    )

        # Auto-add mode (for testing/development)
        if self._auto_add:
            logger.warning(f"Auto-adding host key for {hostname} (auto_add=True)")
            self._save_host_key(hostname, key)
            return

        # Ask user via callback
        if self._confirm_callback is not None:
            if self._confirm_callback(hostname, key_type, fingerprint):
                self._save_host_key(hostname, key)
                return
            else:
                raise HostKeyVerificationError(f"Host key verification rejected by user for {hostname}")

        # No callback and not auto-add - reject
        raise HostKeyVerificationError(
            f"Unknown host: {hostname}\n"
            f"Key type: {key_type}\n"
            f"Fingerprint: {fingerprint}\n"
            f"No confirmation callback provided."
        )


class SSHManager:
    """Manage SSH connections, file transfer, and remote command execution."""

    def __init__(
        self,
        timeout: int = 30,
        host_key_callback: Optional[Callable[[str, str, str], bool]] = None,
        auto_add_host_keys: bool = False,
    ):
        """Initialize SSH manager.

        Args:
            timeout: Connection timeout in seconds
            host_key_callback: Callback function for unknown host keys.
                             Receives (hostname, key_type, fingerprint) and returns
                             True to accept, False to reject. If None and auto_add_host_keys
                             is False, unknown hosts will be rejected.
            auto_add_host_keys: If True, automatically accept unknown host keys.
                              WARNING: This is less secure and should only be used
                              for testing or in trusted networks.
        """
        self._client: Optional[SSHClient] = None
        self._sftp: Optional[paramiko.SFTPClient] = None
        self._jump_sftp: Optional[paramiko.SFTPClient] = None
        self._timeout = timeout
        self._host = ""
        self._user = ""
        self._port = 22
        self._host_key_callback = host_key_callback
        self._auto_add_host_keys = auto_add_host_keys
        # Multi-hop connection attributes
        self._jump_client: Optional[SSHClient] = None
        self._jump_channel = None
        self._jump_required = False
        self._compute_host = ""
        self._last_detection_errors: list[str] = []
        self._home_dir_cache: dict[tuple, str] = {}
        # Reentrant lock guarding mutations of self._client / self._sftp /
        # self._jump_* and short reads of the active client. Held only across
        # state changes and channel acquisition, NOT across long-running
        # channel I/O — that would block stop()/kill paths that need to open
        # a second channel on the same SSHManager from another thread.
        self._state_lock = threading.RLock()
        self._sftp_io_lock = threading.RLock()
        self._sftp_proxy: Optional[_LockedSFTPClient] = None

    @property
    def last_detection_errors(self) -> tuple[str, ...]:
        """Errors suppressed during the last interpreter/conda discovery call."""
        return tuple(self._last_detection_errors)

    def _record_detection_error(self, message: str, exc: Exception) -> None:
        detail = f"{message}: {exc}"
        self._last_detection_errors.append(detail)
        logger.debug(detail)

    @staticmethod
    def _last_absolute_path(stdout: str, *, basename: Optional[str] = None) -> str:
        """Return the last absolute path line from noisy shell output."""
        path = ""
        for line in stdout.splitlines():
            candidate = line.strip()
            if not candidate.startswith("/"):
                continue
            if basename and posixpath.basename(candidate) != basename:
                continue
            path = candidate
        return path

    @property
    def is_connected(self) -> bool:
        """Check if connected to server."""
        if self._client is None:
            return False
        try:
            transport = self._client.get_transport()
            return transport is not None and transport.is_active()
        except Exception:
            return False

    def _parse_host_string(self, host_string: str) -> Tuple[Optional[str], str, int]:
        """Parse host string in format [user@]host[:port]."""
        user = None
        port = 22

        if "@" in host_string:
            user, host_string = host_string.split("@", 1)

        host = host_string
        if host_string.startswith("["):
            match = re.match(r"^\[([^\]]+)\](?::(\d+))?$", host_string)
            if match:
                host = match.group(1)
                if match.group(2):
                    port = int(match.group(2))
        elif host_string.count(":") == 1:
            candidate_host, port_str = host_string.rsplit(":", 1)
            try:
                port = int(port_str)
                host = candidate_host
            except ValueError:
                host = host_string

        return user, host, port

    def connect(
        self,
        host_string: str,
        password: Optional[str] = None,
        key_file: Optional[str] = None,
        passphrase: Optional[str] = None,
    ) -> None:
        """Connect to SSH server.

        With no explicit credentials, try the SSH agent and default keys.

        Args:
            host_string: Host in format [user@]host[:port]
            password: Password for authentication
            key_file: Path to SSH private key file
            passphrase: Passphrase for encrypted key file

        Raises:
            SSHConnectionError: If connection fails
        """
        _require_ssh()
        user, host, port = self._parse_host_string(host_string)
        if not user or not user.strip():
            raise SSHConnectionError("Username is required (format: user@host)")
        if not host.strip():
            raise SSHConnectionError("Hostname is required (format: user@host)")

        self._home_dir_cache.clear()
        if self._jump_client is not None or self._jump_channel is not None or self._jump_sftp is not None:
            self.disconnect_jump()

        # Close any prior client+sftp before reassigning, otherwise the old
        # socket/thread leaks and a stale self._sftp keeps a dead client alive.
        if self._client is not None or self._sftp is not None:
            self._safe_close_client()

        self._client = paramiko.SSHClient()

        # Use secure host key policy
        policy = InteractiveHostKeyPolicy(confirm_callback=self._host_key_callback, auto_add=self._auto_add_host_keys)
        self._client.set_missing_host_key_policy(policy)

        discover_keys = password is None and key_file is None and passphrase is None
        try:
            self._client.connect(
                hostname=host,
                port=port,
                username=user,
                password=password,
                key_filename=key_file,
                passphrase=passphrase,
                timeout=self._timeout,
                allow_agent=discover_keys,
                look_for_keys=discover_keys,
            )
            self._host = host
            self._user = user
            self._port = port
            self._compute_host = ""
            # Only a successful reconnect can replace a required compute target.
            self._jump_required = False
        except SSHException as e:
            self._safe_close_client()
            raise SSHConnectionError(f"SSH connection failed: {e}") from e
        except Exception as e:
            self._safe_close_client()
            raise SSHConnectionError(f"Connection failed: {e}") from e

    def _safe_close_client(self) -> None:
        """Best-effort close of self._client (and self._sftp) and reset to None.

        Used by `connect()` failure paths and re-connect to avoid leaking the
        underlying socket when paramiko has instantiated SSHClient but
        `connect()` raised before it was fully wired up, or when callers
        reuse the manager without `disconnect()` first.

        The SFTP channel is owned by the client transport, so close it here
        too — leaving a stale self._sftp pointing at a dead client made
        subsequent operations raise SSHException from inside paramiko.
        """
        with self._state_lock:
            if self._sftp is not None:
                try:
                    self._sftp.close()
                except Exception:
                    pass
                self._sftp = None
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None

    def disconnect(self) -> None:
        """Disconnect from server.

        Cleans up both main and jump connections if present.
        """
        with self._state_lock:
            # First disconnect jump connection if present
            self.disconnect_jump()
            self._jump_required = False

            if self._sftp:
                try:
                    self._sftp.close()
                except Exception:
                    pass
                self._sftp = None

            if self._client:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None

    def test_connection(self) -> bool:
        """Test if connection is alive.

        Returns:
            True if connected and responsive
        """
        with self._state_lock:
            client = self._client
            if client is None or not self.is_connected:
                return False
        try:
            stdin, stdout, stderr = client.exec_command("echo ok", timeout=5)
            stdout.read()
            stderr.read()
            return stdout.channel.recv_exit_status() == 0
        except Exception:
            return False
        finally:
            for stream_name in ("stdin", "stdout", "stderr"):
                stream = locals().get(stream_name)
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    @property
    def is_jump_connected(self) -> bool:
        """Check if connected to jump/compute node."""
        if self._jump_client is None:
            return False
        try:
            transport = self._jump_client.get_transport()
            return transport is not None and transport.is_active()
        except Exception:
            return False

    def connect_with_jump(
        self,
        main_host: str,
        jump_host: Optional[str] = None,
        jump_password: Optional[str] = None,
        jump_key_file: Optional[str] = None,
        main_password: Optional[str] = None,
        main_key_file: Optional[str] = None,
    ) -> None:
        """Connect to main/compute node through jump server.

        This method supports multi-hop SSH connections where:
        - The jump server is already connected (self._client)
        - The main_host is the target compute node to connect to

        Args:
            main_host: Target node name or address (e.g., "node110")
            jump_host: Not used when called after connect() - for API compatibility
            jump_password: Not used - for API compatibility
            jump_key_file: Not used - for API compatibility
            main_password: Password for main/compute node (None for internal trust)
            main_key_file: SSH key file for main/compute node

        Raises:
            SSHConnectionError: If connection fails
        """
        with self._state_lock:
            client = self._client
            if client is None or not self.is_connected:
                raise SSHConnectionError("Must connect to main server first")
            self._jump_required = True
            self.disconnect_jump()

        try:
            # Open channel to node through main server
            transport = client.get_transport()
            if transport is None:
                raise SSHConnectionError("Main server disconnected")
            dest_addr = (main_host, 22)
            local_addr = ("127.0.0.1", 0)
            self._jump_channel = transport.open_channel("direct-tcpip", dest_addr, local_addr)

            self._jump_client = paramiko.SSHClient()

            # Use secure host key policy for jump connection
            policy = InteractiveHostKeyPolicy(
                confirm_callback=self._host_key_callback, auto_add=self._auto_add_host_keys
            )
            self._jump_client.set_missing_host_key_policy(policy)

            if main_password is not None:
                # Password authentication for compute node
                self._jump_client.connect(
                    hostname=self._jump_known_host_name(main_host),
                    username=self._user,
                    password=main_password,
                    sock=self._jump_channel,
                    timeout=self._timeout,
                    allow_agent=False,
                    look_for_keys=False,
                )
            elif main_key_file is not None:
                # SSH key authentication for compute node
                self._jump_client.connect(
                    hostname=self._jump_known_host_name(main_host),
                    username=self._user,
                    key_filename=main_key_file,
                    sock=self._jump_channel,
                    timeout=self._timeout,
                    allow_agent=False,
                    look_for_keys=False,
                )
            else:
                # Internal trust - try without explicit auth
                # (relies on SSH agent or authorized_keys on compute node)
                self._jump_client.connect(
                    hostname=self._jump_known_host_name(main_host),
                    username=self._user,
                    sock=self._jump_channel,
                    timeout=self._timeout,
                    allow_agent=True,
                    look_for_keys=True,
                )
            self._compute_host = main_host
        except Exception as e:
            try:
                if self._jump_client:
                    self._jump_client.close()
            except Exception:
                pass
            try:
                if self._jump_channel:
                    self._jump_channel.close()
            except Exception:
                pass
            self._jump_client = None
            self._jump_channel = None
            # A requested compute-node connection is the execution target. If
            # it fails, keeping the login-node client alive lets later
            # execute()/SFTP calls silently run on the wrong machine. Tear down
            # the main connection as well so callers must reconnect deliberately.
            try:
                self.disconnect()
            except Exception:
                pass
            raise SSHConnectionError(f"Jump connection failed: {e}") from e

    def _jump_known_host_name(self, main_host: str) -> str:
        return f"[{self._host}]:{self._port}->{main_host}:22"

    def disconnect_jump(self) -> None:
        """Disconnect from compute node (jump connection)."""
        if self._jump_sftp:
            try:
                self._jump_sftp.close()
            except Exception:
                pass
            self._jump_sftp = None

        if self._jump_client:
            try:
                self._jump_client.close()
            except Exception:
                pass
            self._jump_client = None

        if self._jump_channel:
            try:
                self._jump_channel.close()
            except Exception:
                pass
            self._jump_channel = None

    def select_main_target(self) -> None:
        """Use the connected login server as the execution target."""
        with self._state_lock:
            self.disconnect_jump()
            self._jump_required = False

    def get_active_target_identity(self) -> tuple | None:
        """Return the online execution target identity, or None if offline."""
        if self.is_jump_connected:
            return ("jump", self._user, self._host, self._port, self._compute_host, 22)
        if self._jump_required:
            return None
        if self.is_connected:
            return ("direct", self._user, self._host, self._port)
        return None

    def get_active_client(self) -> Optional[SSHClient]:
        """Get the active SSH client (jump or main).

        Returns:
            Active SSH client for command execution
        """
        if self.is_jump_connected:
            return self._jump_client
        if self._jump_required or not self.is_connected:
            return None
        return self._client

    @staticmethod
    def _shell_agnostic(command: str) -> str:
        """Run ``command`` under sh regardless of the user's login shell.

        Every command OpenBench builds uses POSIX sh syntax (&&, ||,
        2>/dev/null, $(...)); a csh/tcsh login shell — common on HPC
        clusters — would reject them. ``sh -c <quoted>`` is itself a plain
        word-list command that every login shell can run, and the inner
        command inherits the login shell's exported environment (PATH etc.).
        """
        return f"sh -c {shlex.quote(command)}"

    def execute(
        self,
        command: str,
        timeout: Optional[int] = None,
        should_abort: Optional[Callable[[], bool]] = None,
    ) -> Tuple[str, str, int]:
        """Execute command on remote server.

        Uses the active client (jump client if connected, otherwise main client).

        Args:
            command: Command to execute
            timeout: Command timeout in seconds
            should_abort: Optional probe checked every poll iteration; return
                True to abort (lets worker-thread callers honor
                requestInterruption instead of blocking out the full timeout)

        Returns:
            Tuple of (stdout, stderr, exit_code)

        Raises:
            SSHConnectionError: If not connected
        """
        command = self._shell_agnostic(command)
        with self._state_lock:
            client = self.get_active_client()
            if client is None:
                raise SSHConnectionError("Not connected to server")

        # Treat the user-visible `timeout` as a wall-clock deadline for the
        # whole command. paramiko's `timeout=` on exec_command is only a
        # per-recv idle timeout, so a remote process that keeps dribbling
        # output (or stays stuck inside the read loop) would never abort.
        total_timeout = timeout or self._timeout
        start = time.monotonic()
        try:
            try:
                stdin, stdout, stderr = _command_io(client.exec_command, command, timeout=total_timeout)
            except AttributeError as exc:
                # Paramiko can dereference a cleared transport after a concurrent disconnect.
                if self.get_active_client() is client:
                    raise
                raise SSHConnectionError("Not connected to server") from exc
            channel = stdout.channel
            out_chunks: list[bytes] = []
            err_chunks: list[bytes] = []
            while (
                not _command_io(channel.exit_status_ready)
                or _command_io(channel.recv_ready)
                or _command_io(channel.recv_stderr_ready)
            ):
                if should_abort is not None and should_abort():
                    try:
                        channel.close()
                    except Exception:
                        pass
                    raise SSHConnectionError("execute aborted by caller")
                if (time.monotonic() - start) > total_timeout:
                    try:
                        channel.close()
                    except Exception:
                        pass
                    raise SSHConnectionError(f"execute exceeded total_timeout={total_timeout}s; aborting")
                if _command_io(channel.recv_ready):
                    out_chunks.append(_command_io(channel.recv, 65536))
                if _command_io(channel.recv_stderr_ready):
                    err_chunks.append(_command_io(channel.recv_stderr, 65536))
                if not _command_io(channel.recv_ready) and not _command_io(channel.recv_stderr_ready):
                    time.sleep(0.01)
            while _command_io(channel.recv_ready):
                out_chunks.append(_command_io(channel.recv, 65536))
            while _command_io(channel.recv_stderr_ready):
                err_chunks.append(_command_io(channel.recv_stderr, 65536))
            exit_code = _command_io(channel.recv_exit_status)
            return (
                b"".join(out_chunks).decode("utf-8", errors="replace"),
                b"".join(err_chunks).decode("utf-8", errors="replace"),
                exit_code,
            )
        finally:
            for stream_name in ("stdin", "stdout", "stderr"):
                stream = locals().get(stream_name)
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def execute_stream(
        self,
        command: str,
        callback: Optional[Callable[[str], None]] = None,
        total_timeout: Optional[float] = None,
        should_abort: Optional[Callable[[], bool]] = None,
        on_idle: Optional[Callable[[], None]] = None,
    ) -> Generator[str, None, int]:
        """Execute command and stream output (both stdout and stderr).

        Uses the active client (jump client if connected, otherwise main client).

        Args:
            command: Command to execute
            callback: Optional callback for each line of output
            total_timeout: Wall-clock deadline (seconds) for the entire
                streaming session. Default None preserves prior unbounded
                behavior; pass a number to abort if the remote process hangs.
            should_abort: Optional probe checked every poll iteration; return
                True to abort the stream (works even when the remote command
                produces no output, unlike consumer-side per-line checks).

        Yields:
            Lines of output (from both stdout and stderr)

        Returns:
            Exit code
        """
        import codecs
        import select

        command = self._shell_agnostic(command)

        with self._state_lock:
            client = self.get_active_client()
            if client is None:
                raise SSHConnectionError("Not connected to server")
            transport = _command_io(client.get_transport)
            if transport is None:
                raise SSHConnectionError("Not connected to server")
            try:
                channel = transport.open_session()
            except (SSHException, EOFError, OSError) as exc:
                raise SSHConnectionError(f"Failed to open SSH session: {exc}") from exc
        # Channel I/O runs outside the state lock so concurrent operations
        # on the same SSHManager (e.g. a stop-button kill from another
        # thread) can still open their own session.

        # Each stream needs its own incremental decoder and line buffer: a
        # 4096-byte recv can cut a multi-byte UTF-8 character (independent
        # per-chunk decoding turns it into U+FFFD) and can cut a line in two
        # (each fragment would be yielded as a separate "line").
        stdout_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        stderr_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        buffers = {"stdout": "", "stderr": ""}

        def _complete_lines(stream_name: str, text: str) -> list[str]:
            buffer = buffers[stream_name] + text
            if not buffer:
                return []
            lines = buffer.splitlines(keepends=True)
            if lines[-1].endswith("\n"):
                buffers[stream_name] = ""
                return lines
            buffers[stream_name] = lines[-1]
            return lines[:-1]

        start = time.monotonic()
        try:
            _command_io(channel.exec_command, command)

            # Make channel non-blocking for reading
            _command_io(channel.setblocking, 0)

            # Read output in real-time from both stdout and stderr
            while (
                not _command_io(channel.exit_status_ready)
                or _command_io(channel.recv_ready)
                or _command_io(channel.recv_stderr_ready)
            ):
                if should_abort is not None and should_abort():
                    try:
                        channel.close()
                    except Exception:
                        pass
                    raise SSHConnectionError("execute_stream aborted by caller")
                if total_timeout is not None and (time.monotonic() - start) > total_timeout:
                    try:
                        channel.close()
                    except Exception:
                        pass
                    raise SSHConnectionError(f"execute_stream exceeded total_timeout={total_timeout}s; aborting")
                # Wait up to 0.1s for either stdout or stderr to become
                # readable. We don't use the return value — the subsequent
                # recv_ready() / recv_stderr_ready() checks are the source
                # of truth — but the select call still serves as an
                # event-driven sleep that yields the thread until data
                # arrives or the timeout elapses, instead of busy-looping.
                #
                # On Windows, select.select() only accepts sockets. Paramiko
                # channels (and our fake test channels) can raise WinError
                # 10038 there, so fall back to a short polling sleep while
                # keeping recv_ready()/exit_status_ready() as the real state.
                try:
                    select.select([channel], [], [], 0.1)
                except OSError:
                    time.sleep(0.1)

                got_data = False
                if _command_io(channel.recv_ready):
                    got_data = True
                    for line in _complete_lines("stdout", stdout_decoder.decode(_command_io(channel.recv, 65536))):
                        if callback:
                            callback(line)
                        yield line

                if _command_io(channel.recv_stderr_ready):
                    got_data = True
                    for line in _complete_lines(
                        "stderr", stderr_decoder.decode(_command_io(channel.recv_stderr, 65536))
                    ):
                        if callback:
                            callback(line)
                        yield line

                # During output lulls, let the consumer flush its line batch
                # so a burst followed by silence does not sit invisibly.
                if not got_data and on_idle is not None:
                    on_idle()

            # Read any remaining data after exit
            while _command_io(channel.recv_ready):
                for line in _complete_lines("stdout", stdout_decoder.decode(_command_io(channel.recv, 65536))):
                    if callback:
                        callback(line)
                    yield line

            while _command_io(channel.recv_stderr_ready):
                for line in _complete_lines("stderr", stderr_decoder.decode(_command_io(channel.recv_stderr, 65536))):
                    if callback:
                        callback(line)
                    yield line

            # Flush trailing partial lines (output without a final newline).
            for tail in (
                buffers["stdout"] + stdout_decoder.decode(b"", final=True),
                buffers["stderr"] + stderr_decoder.decode(b"", final=True),
            ):
                if tail:
                    if callback:
                        callback(tail)
                    yield tail

            return _command_io(channel.recv_exit_status)
        finally:
            try:
                channel.close()
            except Exception:
                pass

    def _get_sftp(self) -> paramiko.SFTPClient:
        """Get or create SFTP client.

        Returns:
            SFTP client

        Raises:
            SSHConnectionError: If not connected
        """
        with self._state_lock:
            active_client = self.get_active_client()
            if active_client is None:
                raise SSHConnectionError("Not connected to server")

            jump = active_client is self._jump_client
            sftp = self._jump_sftp if jump else self._sftp
            if sftp is None:
                try:
                    sftp = active_client.open_sftp()
                except (SSHException, EOFError, OSError) as exc:
                    raise SSHConnectionError(f"Failed to open SFTP session: {exc}") from exc
                if jump:
                    self._jump_sftp = sftp
                else:
                    self._sftp = sftp
            return sftp

    def open_sftp(self) -> paramiko.SFTPClient:
        """Return a thread-safe proxy for the cached SFTP client.

        Paramiko SFTPClient is not safe to use concurrently. Keep the public
        API the same while serializing all SFTP operations in one place. The
        returned client is owned by SSHManager; callers must NOT close it.
        """
        with self._state_lock:
            if self._sftp_proxy is None:
                self._sftp_proxy = _LockedSFTPClient(self._get_sftp, self._sftp_io_lock)
            return self._sftp_proxy

    def resolve_remote_path(self, path: str) -> str:
        """Expand leading ``~`` for SFTP/direct remote APIs."""
        return expand_remote_home(self, path)

    def upload_file(self, local_path: str, remote_path: str) -> None:
        """Upload a file to remote server.

        Args:
            local_path: Local file path
            remote_path: Remote destination path (POSIX)
        """
        remote_path = self.resolve_remote_path(remote_path)
        sftp = self.open_sftp()
        # Use posixpath for remote paths so a Windows client doesn't truncate
        # at a backslash that's actually part of a remote (POSIX) filename.
        remote_dir = posixpath.dirname(remote_path)
        if remote_dir:
            self._ensure_remote_dir(remote_dir)
        sftp.put(local_path, remote_path)

    def download_file(self, remote_path: str, local_path: str) -> None:
        """Download a file from remote server.

        Args:
            remote_path: Remote file path
            local_path: Local destination path
        """
        remote_path = self.resolve_remote_path(remote_path)
        sftp = self.open_sftp()
        local_dir = os.path.dirname(local_path)
        if local_dir:
            os.makedirs(local_dir, exist_ok=True)
        sftp.get(remote_path, local_path)

    def upload_directory(self, local_dir: str, remote_dir: str) -> None:
        """Upload a directory recursively.

        Args:
            local_dir: Local directory path
            remote_dir: Remote destination path (POSIX)
        """
        remote_dir = self.resolve_remote_path(remote_dir)
        sftp = self.open_sftp()
        self._ensure_remote_dir(remote_dir)

        for root, dirs, files in os.walk(local_dir):
            rel_path = os.path.relpath(root, local_dir)
            if rel_path == ".":
                remote_root = remote_dir
            else:
                # On Windows, os.path.relpath returns backslash-separated
                # paths; convert to POSIX before joining onto a POSIX remote
                # path, otherwise the leading-component replace() leaves
                # mid-path backslashes in place.
                rel_path_posix = rel_path.replace(os.sep, "/")
                remote_root = posixpath.join(remote_dir, rel_path_posix)
                self._ensure_remote_dir(remote_root)

            for file in files:
                local_file = os.path.join(root, file)
                remote_file = posixpath.join(remote_root, file)
                sftp.put(local_file, remote_file)

    def _ensure_remote_dir(self, remote_dir: str) -> None:
        """Ensure remote directory exists.

        Args:
            remote_dir: Remote directory path
        """
        remote_dir = self.resolve_remote_path(remote_dir)
        sftp = self.open_sftp()
        normalized = remote_dir.replace("\\", "/").rstrip("/")
        dirs = [part for part in normalized.split("/") if part]
        is_absolute = normalized.startswith("/")
        path = ""
        for d in dirs:
            if is_absolute:
                path = f"{path.rstrip('/')}/{d}" if path else f"/{d}"
            else:
                path = f"{path}/{d}" if path else d
            try:
                sftp.stat(path)
            except FileNotFoundError:
                sftp.mkdir(path)

    def _get_home_dir(self) -> str:
        """Get remote home directory.

        Returns:
            Home directory path. Falls back to ``/home/<user>`` only if the
            remote query fails or returns no absolute path.
        """
        identity = self.get_active_target_identity()
        if identity in self._home_dir_cache:
            return self._home_dir_cache[identity]

        query_succeeded = False
        try:
            stdout, _, exit_code = self.execute("echo $HOME", timeout=5)
            query_succeeded = exit_code == 0
            candidate = self._last_absolute_path(stdout)
        except Exception as exc:
            logger.warning("Could not query remote $HOME: %s", exc)
            candidate = ""
        fallback = f"/home/{self._user}"
        home = candidate or fallback
        if identity is not None and query_succeeded:
            self._home_dir_cache[identity] = home
        return home

    def detect_python_interpreters(self) -> List[str]:
        """Detect available Python interpreters on remote server.

        Searches for conda/miniconda installations in user's home directory.
        Excludes system Python paths.

        Returns:
            List of Python interpreter paths
        """
        self._last_detection_errors = []
        pythons = []
        home = self._get_home_dir()
        home_glob = shlex.quote(home.rstrip("/") or "/")

        # System paths to exclude (don't want system or /opt installs)
        system_prefixes = ["/usr/bin", "/bin", "/opt/", "/usr/local/bin"]

        def is_system_path(path: str) -> bool:
            return any(path.startswith(prefix) for prefix in system_prefixes)

        # Method 1: Find conda/miniconda directories in home (handles miniconda3-3.12 etc.)
        try:
            cmd = f"ls -d {home_glob}/miniconda*/bin/python {home_glob}/miniforge*/bin/python {home_glob}/anaconda*/bin/python {home_glob}/mambaforge*/bin/python 2>/dev/null"
            stdout, _, exit_code = self.execute(cmd, timeout=10)
            if exit_code == 0 and stdout.strip():
                for path in stdout.strip().split("\n"):
                    path = path.strip()
                    if path and path not in pythons:
                        pythons.append(path)
        except Exception as exc:
            self._record_detection_error("Python discovery command failed", exc)

        # Method 2: Use interactive login shell (bash -i -l) to get same env as user
        login_cmds = [
            "bash -i -l -c 'which python3' 2>/dev/null",
            "bash -i -l -c 'which python' 2>/dev/null",
        ]

        for cmd in login_cmds:
            try:
                stdout, _, exit_code = self.execute(cmd, timeout=15)
                if exit_code == 0 and stdout.strip():
                    # `bash -i -l` runs the user's .bashrc/.profile, which
                    # commonly print welcome banners, prompt fragments, or
                    # `cd` notices before our `which python` output. Pick
                    # the last line that actually looks like an absolute
                    # path instead of blindly taking `[0]`.
                    path = self._last_absolute_path(stdout)
                    if path and path not in pythons and not is_system_path(path):
                        pythons.append(path)
            except Exception as exc:
                self._record_detection_error("Python discovery command failed", exc)
                continue

        # Method 3: Check .local/bin (pip user install)
        try:
            local_python = posixpath.join(home.rstrip("/") or "/", ".local/bin/python3")
            quoted_python = shlex.quote(local_python)
            stdout, _, exit_code = self.execute(f"test -x {quoted_python} && echo {quoted_python}", timeout=5)
            if exit_code == 0 and stdout.strip():
                result = stdout.strip()
                if result and result not in pythons:
                    pythons.append(result)
        except Exception as exc:
            self._record_detection_error("Python discovery command failed", exc)

        return pythons

    def detect_conda_envs(self) -> List[Tuple[str, str]]:
        """Detect conda environments on remote server.

        Returns:
            List of (env_name, env_path) tuples
        """
        self._last_detection_errors = []
        envs: list[tuple[str, str]] = []
        home = self._get_home_dir()
        home_glob = shlex.quote(home.rstrip("/") or "/")

        conda_exe = None

        # Method 1: Use wildcard to find conda in versioned directories (e.g., miniconda3-3.12)
        try:
            cmd = f"ls -d {home_glob}/miniconda*/bin/conda {home_glob}/miniforge*/bin/conda {home_glob}/anaconda*/bin/conda {home_glob}/mambaforge*/bin/conda 2>/dev/null | head -1"
            stdout, _, exit_code = self.execute(cmd, timeout=10)
            if exit_code == 0 and stdout.strip():
                conda_exe = self._last_absolute_path(stdout, basename="conda")
        except Exception as exc:
            self._record_detection_error("Conda discovery command failed", exc)

        # Method 2: Try interactive login shell to get conda from user's environment
        if not conda_exe:
            try:
                stdout, _, exit_code = self.execute("bash -i -l -c 'which conda' 2>/dev/null", timeout=15)
                if exit_code == 0 and stdout.strip():
                    conda_exe = self._last_absolute_path(stdout, basename="conda")
            except Exception as exc:
                self._record_detection_error("Conda discovery command failed", exc)

        if not conda_exe:
            return envs

        try:
            quoted_conda = shlex.quote(conda_exe)
            stdout, _, exit_code = self.execute(f"{quoted_conda} env list", timeout=10)
            if exit_code == 0:
                for line in stdout.strip().split("\n"):
                    line = line.strip()
                    if line and not line.startswith("#"):
                        parts = line.split()
                        if len(parts) >= 1:
                            name = parts[0].replace("*", "").strip()
                            path = parts[-1] if len(parts) > 1 else ""
                            if name and name != "base":
                                envs.append((name, path))
                            elif name == "base":
                                envs.insert(0, (name, path))
        except Exception as exc:
            self._record_detection_error("Conda discovery command failed", exc)

        return envs

    def check_openbench_installed(self, path: str, python_path: str = "python3") -> bool:
        """Check if OpenBench v3 is installed at the given path.

        v3 is a `pip install colm-openbench` package — the legacy v2 marker
        ``openbench/openbench.py`` no longer exists. We accept either:
          * an editable / source checkout: ``src/openbench/cli/main.py``
            present under ``path``, OR
          * an importable installed module: ``python -m openbench --help``
            exits 0 from the given ``path``.

        Args:
            path: Remote directory to check.
            python_path: Remote Python interpreter to use for the
                module-import probe (defaults to "python3").
        """
        # Editable / repo-checkout marker first (cheap, no Python startup).
        quoted_path = quote_remote_path(path)
        cli_marker = quote_remote_path(f"{path}/src/openbench/cli/main.py")
        stdout, _, exit_code = self.execute(f"test -f {cli_marker} && echo exists", timeout=5)
        if exit_code == 0 and "exists" in stdout:
            return True
        # Fall back to actually importing the module from that cwd.
        quoted_python = quote_remote_path(python_path)
        _, _, exit_code = self.execute(
            f"cd {quoted_path} && {quoted_python} -m openbench --help >/dev/null 2>&1",
            timeout=15,
        )
        return exit_code == 0
