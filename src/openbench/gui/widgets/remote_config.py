# -*- coding: utf-8 -*-
"""
Remote server configuration widget.

Provides UI for configuring SSH connection to remote servers,
including authentication, compute node (multi-hop), and Python environment.

RemoteConfigWidget's long install/update flows (`git clone`, `git pull`,
and `conda env update` over slow links — up to 900s timeout) run through
`_ssh_worker.SshExecuteWorker` so the Qt main thread remains responsive.
RemoteFileBrowser's directory/listing calls have been migrated to
`_ssh_worker.execute_responsive`, which runs them on a worker thread
while keeping the event loop alive.

The SSH auth handshake (`_test_connection` / `_confirm_node_connection`)
also runs via `call_responsive`; the host-key confirmation dialog that
paramiko fires mid-handshake marshals itself back to the GUI thread via
`_ssh_worker.call_on_gui_thread`, so no remote operation blocks the Qt
main thread anymore.
"""

import logging
import os
import platform
import posixpath
import re
import shlex
from typing import Optional, Dict, Any, List, TypedDict


def _has_exact_stdout_line(stdout: str, sentinel: str) -> bool:
    return any(line.strip() == sentinel for line in stdout.splitlines())


def _safe_remote_path(path: str) -> str:
    """Validate then shell-quote a user-supplied remote path.

    Rejects empty input and characters that have no business in a path
    (NUL, newline, carriage return) before quoting — defense in depth so
    the user gets a clear error rather than a half-escaped command.
    """
    if not path:
        raise ValueError("Remote path is empty.")
    if any(c in path for c in ("\x00", "\n", "\r")):
        raise ValueError("Remote path contains illegal characters.")
    # Expand a leading tilde to the remote $HOME: shlex.quote would otherwise
    # single-quote it and the shell would look for a literal '~' directory.
    # The codebase's remote convention defaults to ~/OpenBench, so this is a
    # mainstream input, not an edge case.
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return '"$HOME"' + shlex.quote(path[1:])
    return shlex.quote(path)


from PySide6.QtWidgets import (
    QDialog,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QGroupBox,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QButtonGroup,
    QCheckBox,
    QLabel,
    QMessageBox,
    QFileDialog,
    QInputDialog,
)
from openbench.gui.widgets.no_scroll_widgets import NoScrollSpinBox, NoScrollComboBox
from PySide6.QtCore import QSignalBlocker, Signal, Qt
from PySide6.QtWidgets import QListWidgetItem

from openbench.gui.widgets._ssh_worker import (
    SshExecuteWorker,
    call_on_gui_thread,
    call_responsive,
    execute_responsive,
)
from openbench.config.schema import DEFAULT_NUM_CORES
from openbench.gui.remote_python import conda_env_from_python_path
from openbench.gui.widgets._task_worker import CallableWorker
from openbench.remote.ssh import SSHManager, SSHConnectionError

try:
    from openbench.remote.credentials import CredentialManager as _CredentialManager, CredentialStorageError

    CredentialManager: Optional[type[_CredentialManager]] = _CredentialManager
except ModuleNotFoundError as exc:
    if exc.name not in {"cryptography", "cryptography.fernet"}:
        raise
    CredentialManager = None

logger = logging.getLogger(__name__)

_DETACHED_TASK_WORKERS: list[CallableWorker | SshExecuteWorker] = []
_CREDENTIAL_LOAD_FAILED = object()


def parse_ssh_config() -> List[Dict[str, str]]:
    """Parse SSH config file and return list of hosts.

    Supports both Unix (~/.ssh/config) and Windows (%USERPROFILE%\\.ssh\\config).

    Returns:
        List of dicts with 'name', 'hostname', 'user', 'port', 'identity_file' keys
    """
    hosts = []

    # Determine SSH config path based on platform
    if platform.system() == "Windows":
        # Windows: %USERPROFILE%\.ssh\config
        user_profile = os.environ.get("USERPROFILE", "")
        config_paths = [
            os.path.join(user_profile, ".ssh", "config"),
        ]
    else:
        # Unix/macOS: ~/.ssh/config
        home = os.environ.get("HOME") or os.path.expanduser("~")
        config_paths = [
            os.path.join(home, ".ssh", "config"),
        ]

    for config_path in config_paths:
        if not os.path.exists(config_path):
            continue

        try:
            with open(config_path, "r", encoding="utf-8") as f:
                current_hosts: list[dict[str, str]] = []

                for line in f:
                    line = line.strip()

                    # Skip comments and empty lines
                    if not line or line.startswith("#"):
                        continue

                    match = re.match(r"^(\S+)\s+(.+)$", line, re.IGNORECASE)
                    if not match:
                        continue

                    key = match.group(1).lower()
                    value = match.group(2).strip()

                    if key == "host":
                        current_hosts = []
                        try:
                            aliases = shlex.split(value)
                        except ValueError:
                            aliases = value.split()
                        for alias in aliases:
                            # OpenSSH lets one Host line define multiple aliases.
                            # Wildcards are templates, not directly-connectable menu entries.
                            if "*" in alias or "?" in alias:
                                continue
                            current_host = {
                                "name": alias,
                                "hostname": "",
                                "user": "",
                                "port": "22",
                                "identity_file": "",
                            }
                            hosts.append(current_host)
                            current_hosts.append(current_host)
                    elif current_hosts:
                        for current_host in current_hosts:
                            if key == "hostname":
                                current_host["hostname"] = value
                            elif key == "user":
                                current_host["user"] = value
                            elif key == "port":
                                current_host["port"] = value
                            elif key == "identityfile":
                                # Expand ~ in path
                                current_host["identity_file"] = os.path.expanduser(value)
        except Exception:
            continue

    return hosts


class ClickableLineEdit(QLineEdit):
    """QLineEdit that emits a signal when clicked."""

    clicked = Signal()

    def mousePressEvent(self, event):
        """Handle mouse press event."""
        super().mousePressEvent(event)
        self.clicked.emit()


# Delimits the resolve/ls/find sections of the combined listing command.
_SECTION_MARKER = "__OPENBENCH_SECTION__"
_CONDA_PYTHON_MARKER = "__OPENBENCH_PYTHON__="
_CONDA_PACKAGE_PATH_MARKER = "__OPENBENCH_PACKAGE_PATH__="
_CONDA_SOURCE_ROOT_MARKER = "__OPENBENCH_SOURCE_ROOT__="


def _build_conda_create_task(ssh_manager, quoted_conda_exe, quoted_env_name, env_exists, interrupted):
    """Build the conda-create worker task with cooperative interruption.

    ``interrupted`` is probed before each blocking step so a detached worker
    stops at the next step boundary instead of running the full sequence.
    """

    def create_env_task():
        output_chunks = []
        if env_exists:
            if interrupted():
                return {"exit_code": 130, "output": "Interrupted before environment removal.\n", "envs": []}
            cmd = f"{quoted_conda_exe} env remove -n {quoted_env_name} -y 2>&1"
            stdout, stderr, exit_code = ssh_manager.execute(cmd, timeout=120, should_abort=interrupted)
            output_chunks.append(f"$ {cmd}\n{stdout}{stderr}\n")
            if exit_code != 0:
                return {"exit_code": exit_code, "output": "".join(output_chunks), "envs": []}
        if interrupted():
            output_chunks.append("\nInterrupted before environment creation.\n")
            return {"exit_code": 130, "output": "".join(output_chunks), "envs": []}
        cmd = f"{quoted_conda_exe} create -n {quoted_env_name} -c conda-forge python=3.12 -y 2>&1"
        stdout, stderr, exit_code = ssh_manager.execute(cmd, timeout=300, should_abort=interrupted)
        output_chunks.append(f"$ {cmd}\n{stdout}{stderr}\n")
        envs = ssh_manager.detect_conda_envs() if exit_code == 0 and not interrupted() else []
        return {"exit_code": exit_code, "output": "".join(output_chunks), "envs": envs}

    return create_env_task


class _InstallProgressDialog(QDialog):
    """Progress dialog that ignores Esc/close while the install worker runs.

    A plain QDialog closes on Esc, leaving a 300-900s install running headless
    with no way to see its log or completion state again.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.allow_close = False

    def reject(self):
        if self.allow_close:
            super().reject()

    def closeEvent(self, event):
        if self.allow_close:
            super().closeEvent(event)
        else:
            event.ignore()


class _RemoteEntry(TypedDict):
    name: str
    is_dir: bool
    is_exec: bool
    is_link: bool


class RemoteFileBrowser(QWidget):
    """Dialog for browsing files on remote server."""

    file_selected = Signal(str)

    def __init__(self, ssh_manager, start_path: str = "/", parent=None, select_dirs: bool = False):
        """Initialize remote file browser.

        Args:
            ssh_manager: SSH manager for remote operations
            start_path: Initial directory path
            parent: Parent widget
            select_dirs: If True, allow selecting directories instead of files
        """
        super().__init__(parent)
        self._ssh_manager = ssh_manager
        self._current_path = start_path
        self._select_dirs = select_dirs
        self._loading = False
        self._setup_ui()
        self._load_directory(start_path)

    def _setup_ui(self):
        """Setup the browser UI."""
        from PySide6.QtWidgets import (
            QVBoxLayout,
            QHBoxLayout,
            QListWidget,
            QPushButton,
            QLineEdit,
            QLabel,
        )

        layout = QVBoxLayout(self)

        path_layout = QHBoxLayout()
        path_layout.addWidget(QLabel("Path:"))
        self.path_input = QLineEdit()
        self.path_input.returnPressed.connect(self._on_path_entered)
        path_layout.addWidget(self.path_input)
        self.btn_go = QPushButton("Go")
        self.btn_go.clicked.connect(self._on_path_entered)
        path_layout.addWidget(self.btn_go)
        layout.addLayout(path_layout)

        self.file_list = QListWidget()
        self.file_list.itemDoubleClicked.connect(self._on_item_double_clicked)
        layout.addWidget(self.file_list)

        btn_layout = QHBoxLayout()
        self.btn_new_folder = QPushButton("New Folder")
        self.btn_new_folder.clicked.connect(self._on_new_folder)
        btn_layout.addWidget(self.btn_new_folder)
        btn_layout.addStretch()
        self.btn_select = QPushButton("Select")
        self.btn_select.clicked.connect(self._on_select)
        btn_layout.addWidget(self.btn_select)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self._on_cancel)
        btn_layout.addWidget(self.btn_cancel)
        layout.addLayout(btn_layout)

    def _load_directory(self, path: str):
        """Load directory contents from remote server (UI stays responsive)."""
        if self._loading:
            return
        self._loading = True
        self.setEnabled(False)
        try:
            self._load_directory_now(path)
        finally:
            self._loading = False
            self.setEnabled(True)

    def _load_directory_now(self, path: str):
        """Fetch and render a directory listing; only called via _load_directory."""
        previous_path = getattr(self, "_current_path", "/")
        previous_input = self.path_input.text() if hasattr(self, "path_input") else previous_path

        try:
            # _safe_remote_path validates and shell-quotes user input —
            # single-quote wrapping alone was insecure (a quote in the path
            # could break out and execute arbitrary commands).
            try:
                quoted_path = _safe_remote_path(path)
            except ValueError as exc:
                QMessageBox.warning(self, "Remote Browser", str(exc))
                return

            # One round-trip for resolve + listing + bulk symlink probing.
            # The previous three sequential calls cost 3x RTT per navigation
            # on a high-latency link. Sections are delimited by a marker
            # line; ls/find run after cd so the resolved path applies, and a
            # find failure is tolerated (exit 0 forced) like before.
            list_cmd = (
                f"cd {quoted_path} 2>/dev/null || exit 21; pwd -P; echo {_SECTION_MARKER}; "
                f"ls -la 2>/dev/null || exit 22; echo {_SECTION_MARKER}; "
                f'find -L "$(pwd -P)" -maxdepth 1 -type d -print 2>/dev/null; exit 0'
            )
            stdout, _, exit_code = execute_responsive(self._ssh_manager, list_cmd, timeout=20)

            if exit_code != 0:
                self._current_path = previous_path
                self.path_input.setText(previous_input)
                QMessageBox.warning(self, "Remote Browser", f"Failed to list remote directory:\n{path}")
                return

            import posixpath as _pp

            sections: list[list[str]] = [[]]
            for line in stdout.splitlines():
                if line.strip() == _SECTION_MARKER:
                    sections.append([])
                else:
                    sections[-1].append(line)

            # `pwd -P` output is necessarily the LAST line before the first
            # marker; anything earlier is rc-file/motd noise from the remote
            # shell (bash under sshd sources ~/.bashrc non-interactively).
            resolved = next((line.strip() for line in reversed(sections[0]) if line.strip()), "")
            if resolved:
                path = resolved
            ls_text = "\n".join(sections[1]).strip() if len(sections) > 1 else ""
            find_lines = sections[2] if len(sections) > 2 else []
            symlink_dir_paths: set[str] = {_pp.normpath(line.strip()) for line in find_lines if line.strip()}

            self.file_list.clear()
            self._current_path = path
            self.path_input.setText(path)

            if path != "/":
                item = QListWidgetItem("📁 ..")
                item.setData(Qt.UserRole, {"name": "..", "is_dir": True, "is_link": False})
                self.file_list.addItem(item)

            # Parse ls output. `line.split()` collapses runs of whitespace,
            # so a filename with multiple consecutive spaces or leading
            # spaces gets normalized to a single-space form here — display
            # will diverge from the real filename and downstream test/cd
            # commands won't find it. The 9th column is where the name
            # begins in `ls -la`, so re-split with maxsplit=8 to preserve
            # the original spacing in the filename portion.
            entries: list[_RemoteEntry] = []
            for line in ls_text.split("\n")[1:]:  # Skip total line
                if not line.strip():
                    continue
                parts = line.split(maxsplit=8)
                if len(parts) < 9:
                    continue

                perms = parts[0]
                name = parts[8]  # whole remaining string, spacing preserved

                is_link = perms.startswith("l")
                display_name = name
                if is_link and " -> " in name:
                    display_name = name.split(" -> ")[0]

                if display_name in [".", ".."]:
                    continue

                is_dir = perms.startswith("d")
                is_exec = "x" in perms and not is_dir and not is_link
                entries.append({"name": display_name, "is_dir": is_dir, "is_exec": is_exec, "is_link": is_link})

            # Symlink targets: prefer the bulk find result; if that lookup
            # failed (empty set), probe ALL symlinks in one compound round
            # trip instead of one test -d per entry.
            link_paths = [f"{path.rstrip('/')}/{e['name']}" for e in entries if e["is_link"]]
            if link_paths and not symlink_dir_paths:
                quoted_links = []
                for link_path in link_paths:
                    try:
                        quoted_links.append(_safe_remote_path(link_path))
                    except ValueError:
                        continue
                if quoted_links:
                    probe = (
                        "for p in " + " ".join(quoted_links) + '; do [ -d "$p" ] && printf \'%s\\n\' "$p"; done; exit 0'
                    )
                    try:
                        probe_stdout, _, _ = execute_responsive(self._ssh_manager, probe, timeout=10)
                        symlink_dir_paths = {
                            _pp.normpath(line.strip()) for line in probe_stdout.splitlines() if line.strip()
                        }
                    except Exception:
                        symlink_dir_paths = set()

            for entry in entries:
                is_dir = entry["is_dir"]
                if entry["is_link"]:
                    full_path = f"{path.rstrip('/')}/{entry['name']}"
                    if _pp.normpath(full_path) in symlink_dir_paths:
                        is_dir = True

                if is_dir:
                    icon = "🔗" if entry["is_link"] else "📁"
                elif entry["is_link"]:
                    icon = "🔗"
                elif entry["is_exec"]:
                    icon = "🐍" if "python" in entry["name"].lower() else "⚡"
                else:
                    icon = "📄"

                item = QListWidgetItem(f"{icon} {entry['name']}")
                item.setData(
                    Qt.UserRole,
                    {"name": entry["name"], "is_dir": is_dir, "is_exec": entry["is_exec"], "is_link": entry["is_link"]},
                )
                self.file_list.addItem(item)

        except Exception as e:
            self._current_path = previous_path
            self.path_input.setText(previous_input)
            QMessageBox.warning(self, "Remote Browser", f"Failed to load remote directory:\n{path}\n\n{e}")

    def _on_item_double_clicked(self, item):
        """Handle double-click on item."""
        if self._loading:
            return
        data = item.data(Qt.UserRole)
        if not data:
            return

        name = data["name"]
        is_link = data.get("is_link", False)

        if data["is_dir"]:
            # Navigate to directory (use forward slashes for remote Linux paths)
            if name == "..":
                current = self._current_path.rstrip("/")
                new_path = "/".join(current.split("/")[:-1])
                if not new_path:
                    new_path = "/"
            else:
                # Join paths with forward slash
                new_path = f"{self._current_path.rstrip('/')}/{name}"
            self._load_directory(new_path)
        elif is_link and not self._select_dirs:
            # For symlinked files, resolve the target and select it
            full_path = f"{self._current_path.rstrip('/')}/{name}"
            try:
                # Resolve the symlink to get the actual file path
                try:
                    quoted_full = _safe_remote_path(full_path)
                except ValueError:
                    return
                resolve_cmd = f"readlink -f {quoted_full} 2>/dev/null"
                stdout, _, exit_code = execute_responsive(self._ssh_manager, resolve_cmd, timeout=5)
                resolved_path = SSHManager._last_absolute_path(stdout)
                if exit_code == 0 and resolved_path:
                    # Emit the resolved path
                    self.file_selected.emit(resolved_path)
                    self.parent().accept() if hasattr(self.parent(), "accept") else None
                else:
                    QMessageBox.warning(self, "Broken Link", f"Failed to resolve remote symlink:\n{full_path}")
            except Exception as exc:
                QMessageBox.warning(self, "Broken Link", f"Failed to resolve remote symlink:\n{full_path}\n\n{exc}")
        else:
            # Regular file - ensure item is selected before calling _on_select
            self.file_list.setCurrentItem(item)
            self._on_select()

    def _on_path_entered(self):
        """Handle path entered in text box."""
        path = self.path_input.text().strip()
        if path:
            self._load_directory(path)

    def _on_select(self):
        """Handle select button click."""
        item = self.file_list.currentItem()
        if item:
            data = item.data(Qt.UserRole)
            if data:
                is_dir = data["is_dir"]
                # Allow selection based on mode
                if self._select_dirs:
                    # In directory mode, select directory or current path
                    if is_dir:
                        import posixpath

                        # The synthetic ".." row must resolve to the parent,
                        # not be emitted verbatim as "<current>/..".
                        full_path = posixpath.normpath(f"{self._current_path.rstrip('/')}/{data['name']}")
                    else:
                        # If file selected in dir mode, use current directory
                        full_path = self._current_path
                    self.file_selected.emit(full_path)
                    self.parent().accept() if hasattr(self.parent(), "accept") else None
                elif not is_dir:
                    # In file mode, only allow file selection
                    full_path = f"{self._current_path.rstrip('/')}/{data['name']}"
                    self.file_selected.emit(full_path)
                    self.parent().accept() if hasattr(self.parent(), "accept") else None
        elif self._select_dirs:
            # No item selected but in dir mode - select current directory
            self.file_selected.emit(self._current_path)
            self.parent().accept() if hasattr(self.parent(), "accept") else None

    def _on_cancel(self):
        """Handle cancel button click."""
        self.parent().reject() if hasattr(self.parent(), "reject") else None

    def _on_new_folder(self):
        """Create a new folder in current directory."""
        from PySide6.QtWidgets import QInputDialog, QMessageBox

        folder_name, ok = QInputDialog.getText(self, "New Folder", "Enter folder name:")

        if ok and folder_name:
            folder_name = folder_name.strip()
            if not folder_name:
                return

            new_path = f"{self._current_path.rstrip('/')}/{folder_name}"
            try:
                try:
                    quoted_new_path = _safe_remote_path(new_path)
                except ValueError as exc:
                    QMessageBox.warning(self, "Invalid Folder Name", str(exc))
                    return
                cmd = f"mkdir -p {quoted_new_path}"
                stdout, stderr, exit_code = execute_responsive(self._ssh_manager, cmd, timeout=10)

                if exit_code == 0:
                    self._load_directory(self._current_path)
                else:
                    QMessageBox.warning(self, "Error", f"Failed to create folder:\n{stderr}")
            except Exception as e:
                QMessageBox.warning(self, "Error", f"Failed to create folder: {e}")

    def get_selected_path(self) -> str:
        """Get the currently selected file path."""
        item = self.file_list.currentItem()
        if item:
            data = item.data(Qt.UserRole)
            if data:
                return f"{self._current_path.rstrip('/')}/{data['name']}"
        return ""


class RemoteConfigWidget(QWidget):
    """Widget for configuring remote server connection.

    Provides comprehensive UI for:
    - SSH host configuration with authentication options
    - Optional compute node (multi-hop) connection
    - Remote Python environment detection and selection

    Signals:
        connection_status_changed(bool): Emitted when connection state changes
        credentials_saved(str): Emitted when credentials are saved (host string)
        config_changed(): Emitted when any configuration value changes
    """

    connection_status_changed = Signal(bool)  # Connection state changed
    credentials_saved = Signal(str)  # Credentials saved for host
    config_changed = Signal()  # Configuration changed

    def __init__(self, parent=None):
        """Initialize RemoteConfigWidget.

        Args:
            parent: Parent widget
        """
        super().__init__(parent)
        self._ssh_manager: Optional[SSHManager] = None
        self._credential_manager = CredentialManager() if CredentialManager is not None else None
        self._conda_create_worker = None
        self._conda_create_dialog = None
        self._install_worker = None
        self._confirmed_node_config = None
        self._confirmed_server_config = None
        self._confirmed_project_path = None
        self._pending_config_change = False
        self._requested_cores = DEFAULT_NUM_CORES
        self._remote_cpu_count = None
        self._login_cpu_count = None
        self._openbench_source_path = ""
        self.prepare_target_change = None
        self._setup_ui()
        self.destroyed.connect(lambda *_: self._cleanup_conda_create_worker(detach=True))
        self.destroyed.connect(lambda *_: self._cleanup_install_worker(detach=True))

    def _setup_ui(self):
        """Setup the widget UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(15)

        # === Remote Server Group ===
        server_group = QGroupBox("Remote Server")
        server_layout = QFormLayout(server_group)
        server_layout.setSpacing(8)

        # Host input with Confirm button
        host_layout = QHBoxLayout()
        host_layout.setSpacing(8)

        # Load SSH config hosts
        self._ssh_config_hosts = parse_ssh_config()

        # Custom line edit that shows menu on click
        self.host_input = ClickableLineEdit()
        self.host_input.setPlaceholderText("Click to select or type user@host")
        self.host_input.textChanged.connect(self._on_config_changed)
        if self._ssh_config_hosts:
            self.host_input.clicked.connect(self._show_ssh_config_menu)
        host_layout.addWidget(self.host_input, 1)

        self.btn_test = QPushButton("Connect")
        self.btn_test.setFixedWidth(70)
        self.btn_test.setToolTip("Connect to SSH server")
        self.btn_test.clicked.connect(self._test_connection)
        host_layout.addWidget(self.btn_test)

        self.btn_disconnect = QPushButton("Disconnect")
        self.btn_disconnect.setFixedWidth(80)
        self.btn_disconnect.setToolTip("Disconnect from SSH server")
        self.btn_disconnect.clicked.connect(self._disconnect_server)
        self.btn_disconnect.setEnabled(False)
        host_layout.addWidget(self.btn_disconnect)

        server_layout.addRow("Host:", host_layout)

        auth_layout = QHBoxLayout()
        auth_layout.setSpacing(15)
        self.auth_group = QButtonGroup(self)
        self.radio_password = QRadioButton("Password")
        self.radio_password.setChecked(True)
        self.radio_key = QRadioButton("SSH Key")
        self.radio_agent = QRadioButton("SSH Agent / Default Keys")
        for button in (self.radio_password, self.radio_key, self.radio_agent):
            self.auth_group.addButton(button)
            button.toggled.connect(self._on_auth_type_changed)
            auth_layout.addWidget(button)
        auth_layout.addStretch()
        server_layout.addRow("Auth:", auth_layout)

        # Password input with Save checkbox
        pwd_layout = QHBoxLayout()
        pwd_layout.setSpacing(8)
        self.password_input = QLineEdit()
        self.password_input.setEchoMode(QLineEdit.Password)
        self.password_input.setPlaceholderText("Password")
        self.password_input.textChanged.connect(self._on_config_changed)
        pwd_layout.addWidget(self.password_input, 1)

        self.cb_save_password = QCheckBox("Save")
        self.cb_save_password.setToolTip("Save password (encrypted)")
        pwd_layout.addWidget(self.cb_save_password)

        self.password_row_widget = QWidget()
        self.password_row_widget.setLayout(pwd_layout)
        server_layout.addRow("", self.password_row_widget)

        # SSH Key input with Browse button
        key_layout = QHBoxLayout()
        key_layout.setSpacing(8)
        self.key_input = QLineEdit()
        self.key_input.setPlaceholderText("~/.ssh/id_rsa")
        self.key_input.textChanged.connect(self._on_config_changed)
        key_layout.addWidget(self.key_input, 1)

        self.btn_browse_key = QPushButton("Browse")
        self.btn_browse_key.setFixedWidth(60)
        self.btn_browse_key.clicked.connect(self._browse_key)
        key_layout.addWidget(self.btn_browse_key)

        self.key_row_widget = QWidget()
        self.key_row_widget.setLayout(key_layout)
        self.key_row_widget.hide()  # Hidden by default (password mode)
        server_layout.addRow("", self.key_row_widget)

        # Connection status indicator
        self.status_label = QLabel("Not connected")
        self.status_label.setStyleSheet("color: #999;")
        server_layout.addRow("Status:", self.status_label)

        layout.addWidget(server_group)

        node_group = QGroupBox("Compute Node (Optional)")
        node_group.setCheckable(True)
        node_group.setChecked(False)
        node_group.toggled.connect(self._on_config_changed)
        self.node_group = node_group
        node_layout = QFormLayout(node_group)
        node_layout.setSpacing(8)

        # Node name input with Confirm button
        node_input_layout = QHBoxLayout()
        node_input_layout.setSpacing(8)
        self.node_input = QLineEdit()
        self.node_input.setPlaceholderText("node110")
        self.node_input.textChanged.connect(self._on_config_changed)
        node_input_layout.addWidget(self.node_input, 1)

        self.btn_confirm_node = QPushButton("Connect")
        self.btn_confirm_node.setFixedWidth(70)
        self.btn_confirm_node.setToolTip("Connect to compute node via SSH")
        self.btn_confirm_node.clicked.connect(self._confirm_node_connection)
        node_input_layout.addWidget(self.btn_confirm_node)

        self.btn_disconnect_node = QPushButton("Disconnect")
        self.btn_disconnect_node.setFixedWidth(80)
        self.btn_disconnect_node.setToolTip("Disconnect from compute node")
        self.btn_disconnect_node.clicked.connect(self._disconnect_node)
        self.btn_disconnect_node.setEnabled(False)
        node_input_layout.addWidget(self.btn_disconnect_node)
        node_layout.addRow("Node:", node_input_layout)

        # Node authentication type
        node_auth_layout = QHBoxLayout()
        node_auth_layout.setSpacing(15)
        self.node_auth_group = QButtonGroup(self)
        self.radio_node_none = QRadioButton("None (internal trust)")
        self.radio_node_none.setChecked(True)
        self.radio_node_password = QRadioButton("Password")
        self.radio_node_key = QRadioButton("SSH Key")
        self.node_auth_group.addButton(self.radio_node_none)
        self.node_auth_group.addButton(self.radio_node_password)
        self.node_auth_group.addButton(self.radio_node_key)
        self.radio_node_none.toggled.connect(self._on_node_auth_changed)
        self.radio_node_password.toggled.connect(self._on_node_auth_changed)
        self.radio_node_key.toggled.connect(self._on_node_auth_changed)
        node_auth_layout.addWidget(self.radio_node_none)
        node_auth_layout.addWidget(self.radio_node_password)
        node_auth_layout.addWidget(self.radio_node_key)
        node_auth_layout.addStretch()
        node_layout.addRow("Auth:", node_auth_layout)

        # Node password input
        self.node_password_input = QLineEdit()
        self.node_password_input.setEchoMode(QLineEdit.Password)
        self.node_password_input.setPlaceholderText("Node password")
        self.node_password_input.textChanged.connect(self._on_config_changed)
        self.node_password_input.hide()
        node_layout.addRow("", self.node_password_input)

        # Node SSH key input
        node_key_layout = QHBoxLayout()
        node_key_layout.setSpacing(8)
        self.node_key_input = QLineEdit()
        self.node_key_input.setPlaceholderText("Path to SSH key for compute node")
        self.node_key_input.textChanged.connect(self._on_config_changed)
        node_key_layout.addWidget(self.node_key_input, 1)
        self.btn_browse_node_key = QPushButton("Browse")
        self.btn_browse_node_key.setFixedWidth(60)
        self.btn_browse_node_key.clicked.connect(self._browse_node_key)
        node_key_layout.addWidget(self.btn_browse_node_key)
        self.node_key_widget = QWidget()
        self.node_key_widget.setLayout(node_key_layout)
        self.node_key_widget.hide()
        node_layout.addRow("", self.node_key_widget)

        # Node connection status
        self.node_status_label = QLabel("Not connected")
        self.node_status_label.setStyleSheet("color: #999;")
        node_layout.addRow("Status:", self.node_status_label)

        layout.addWidget(node_group)

        parallel_group = QGroupBox("Parallel Processing")
        parallel_layout = QFormLayout(parallel_group)
        parallel_layout.setSpacing(8)

        # Number of CPU cores
        cores_layout = QHBoxLayout()
        cores_layout.setSpacing(8)
        self.num_cores_spin = NoScrollSpinBox()
        self.num_cores_spin.setRange(1, 128)
        self.num_cores_spin.setValue(DEFAULT_NUM_CORES)
        self.num_cores_spin.setMinimumWidth(80)
        self.num_cores_spin.setToolTip("Number of CPU cores to use for parallel processing")
        self.num_cores_spin.valueChanged.connect(self._on_core_count_changed)
        cores_layout.addWidget(self.num_cores_spin)
        self.cpu_available_label = QLabel("(Available: Connect to detect)")
        cores_layout.addWidget(self.cpu_available_label)
        cores_layout.addStretch()
        parallel_layout.addRow("CPU Cores:", cores_layout)

        layout.addWidget(parallel_group)

        # === Remote Python Environment Group ===
        env_group = QGroupBox("Remote Python Environment")
        env_layout = QFormLayout(env_group)
        env_layout.setSpacing(8)

        conda_layout = QHBoxLayout()
        conda_layout.setSpacing(8)
        self.conda_combo = NoScrollComboBox()
        self.conda_combo.addItem("(Not using conda environment)")
        self.conda_combo.currentIndexChanged.connect(self._on_conda_env_changed)
        self.conda_combo.currentTextChanged.connect(self._on_config_changed)
        conda_layout.addWidget(self.conda_combo, 1)

        self.btn_refresh_conda = QPushButton("Refresh")
        self.btn_refresh_conda.setFixedWidth(60)
        self.btn_refresh_conda.setToolTip("Refresh conda environments from remote server")
        self.btn_refresh_conda.clicked.connect(self._refresh_conda)
        conda_layout.addWidget(self.btn_refresh_conda)

        self.btn_new_conda = QPushButton("New")
        self.btn_new_conda.setFixedWidth(50)
        self.btn_new_conda.setToolTip("Create new OpenBench conda environment")
        self.btn_new_conda.clicked.connect(self._create_conda_env)
        conda_layout.addWidget(self.btn_new_conda)

        env_layout.addRow("Conda:", conda_layout)

        python_layout = QHBoxLayout()
        python_layout.setSpacing(8)
        self.python_combo = NoScrollComboBox()
        self.python_combo.setEditable(True)
        self.python_combo.setMinimumWidth(250)
        self.python_combo.currentTextChanged.connect(self._on_python_path_changed)
        python_layout.addWidget(self.python_combo, 1)

        self.btn_detect_python = QPushButton("Detect")
        self.btn_detect_python.setFixedWidth(60)
        self.btn_detect_python.setToolTip("Detect Python interpreters on remote server")
        self.btn_detect_python.clicked.connect(self._detect_python)
        python_layout.addWidget(self.btn_detect_python)

        self.btn_browse_python = QPushButton("Browse")
        self.btn_browse_python.setFixedWidth(60)
        self.btn_browse_python.setToolTip("Enter Python path on remote server manually")
        self.btn_browse_python.clicked.connect(self._browse_python)
        python_layout.addWidget(self.btn_browse_python)

        env_layout.addRow("Python:", python_layout)

        self.openbench_package_input = QLineEdit()
        self.openbench_package_input.setReadOnly(True)
        self.openbench_package_input.setPlaceholderText("Detected from the selected Python environment")
        self.openbench_package_input.setToolTip(
            "OpenBench package imported by the selected remote Python. This is informational and is not used as a workspace."
        )
        env_layout.addRow("Package:", self.openbench_package_input)

        # Remote workspace with Browse and Install buttons
        ob_layout = QHBoxLayout()
        ob_layout.setSpacing(8)
        self.openbench_input = QLineEdit()
        self.openbench_input.setPlaceholderText("/home/user/OpenBench")
        self.openbench_input.setText("~/OpenBench")
        self.openbench_input.setToolTip("Writable remote workspace used for configs, outputs, and source installs")
        self.openbench_input.textChanged.connect(self._on_config_changed)
        ob_layout.addWidget(self.openbench_input, 1)

        self.btn_browse_ob = QPushButton("Browse")
        self.btn_browse_ob.setFixedWidth(60)
        self.btn_browse_ob.setToolTip("Browse remote server for OpenBench installation path")
        self.btn_browse_ob.clicked.connect(self._browse_openbench)
        ob_layout.addWidget(self.btn_browse_ob)

        self.btn_install_ob = QPushButton("Install")
        self.btn_install_ob.setFixedWidth(60)
        self.btn_install_ob.setToolTip("Install OpenBench on remote server")
        self.btn_install_ob.clicked.connect(self._install_openbench)
        ob_layout.addWidget(self.btn_install_ob)

        env_layout.addRow("Workspace:", ob_layout)

        layout.addWidget(env_group)
        layout.addStretch()

    def _show_ssh_config_menu(self):
        """Show popup menu with SSH config hosts."""
        from PySide6.QtWidgets import QMenu
        from PySide6.QtCore import QPoint

        menu = QMenu(self)

        for host in self._ssh_config_hosts:
            name = host["name"]
            user = host.get("user", "")
            hostname = host.get("hostname", name)
            host.get("port", "22")

            if user and hostname:
                display = f"{name}  ({user}@{hostname})"
            elif hostname:
                display = f"{name}  ({hostname})"
            else:
                display = name

            action = menu.addAction(display)
            action.setData(host)

        action = menu.exec(self.host_input.mapToGlobal(QPoint(0, self.host_input.height())))

        if action:
            host_data = action.data()
            self._apply_ssh_config_host(host_data)

    def _apply_ssh_config_host(self, host_data: Dict[str, str]):
        """Apply selected SSH config host to the form.

        Args:
            host_data: Host configuration dictionary
        """
        user = host_data.get("user", "")
        hostname = host_data.get("hostname", host_data["name"])
        port = host_data.get("port", "22")

        if user:
            if port and port != "22":
                host_str = f"{user}@{hostname}:{port}"
            else:
                host_str = f"{user}@{hostname}"
        else:
            if port and port != "22":
                host_str = f"{hostname}:{port}"
            else:
                host_str = hostname

        self.host_input.setText(host_str)

        # Fill in identity file if specified
        identity_file = host_data.get("identity_file", "")
        if identity_file:
            self.radio_key.setChecked(True)
            self.key_input.setText(identity_file)

        self._on_config_changed()

    def _server_auth_type(self) -> str:
        if self.radio_password.isChecked():
            return "password"
        return "key" if self.radio_key.isChecked() else "agent"

    def _set_server_auth(self, auth_type: str):
        self.radio_password.setChecked(auth_type not in {"key", "agent"})
        self.radio_key.setChecked(auth_type == "key")
        self.radio_agent.setChecked(auth_type == "agent")
        self.password_row_widget.setVisible(self.radio_password.isChecked())
        self.key_row_widget.setVisible(self.radio_key.isChecked())

    def _on_auth_type_changed(self, checked: bool):
        if not checked:
            return
        self.password_row_widget.setVisible(self.radio_password.isChecked())
        self.key_row_widget.setVisible(self.radio_key.isChecked())
        self._on_config_changed()

    def _on_node_auth_changed(self, checked: bool):
        """Handle node auth type change."""
        if not checked:
            return
        self.node_password_input.setVisible(self.radio_node_password.isChecked())
        self.node_key_widget.setVisible(self.radio_node_key.isChecked())
        self._on_config_changed()

    def _node_auth_type(self) -> str:
        """Return the selected compute-node authentication mode."""
        if self.radio_node_password.isChecked():
            return "password"
        if self.radio_node_key.isChecked():
            return "key"
        return "none"

    def _node_credentials(self) -> tuple[Optional[str], Optional[str]]:
        """Return password/key-file values for the selected compute-node auth."""
        if self.radio_node_password.isChecked():
            return self.node_password_input.text(), None
        if self.radio_node_key.isChecked():
            return None, os.path.expanduser(self.node_key_input.text().strip())
        return None, None

    def _current_server_config(self):
        return (
            self.host_input.text().strip(),
            self._server_auth_type(),
            self.password_input.text() if self.radio_password.isChecked() else "",
            self.key_input.text().strip() if self.radio_key.isChecked() else "",
        )

    def _invalidate_server_connection(self):
        if self._ssh_manager is not None:
            try:
                self._ssh_manager.disconnect()
            except Exception as exc:
                logger.warning("Error disconnecting stale SSH target: %s", exc)
            self._ssh_manager = None
        self._confirmed_server_config = None
        self._confirmed_node_config = None
        self._confirmed_project_path = None
        self._login_cpu_count = None
        self._set_remote_cpu_count(None)
        self.status_label.setText("Not connected")
        self.status_label.setStyleSheet("color: #999;")
        self.btn_test.setEnabled(True)
        self.btn_disconnect.setEnabled(False)
        if hasattr(self, "node_status_label"):
            self.node_status_label.setText("Not connected")
            self.node_status_label.setStyleSheet("color: #999;")
            self.btn_confirm_node.setEnabled(True)
            self.btn_disconnect_node.setEnabled(False)
        self.connection_status_changed.emit(False)

    def has_active_setup_flow(self, *, include_handshake: bool = True) -> bool:
        if include_handshake and getattr(self, "_handshake_active", False):
            return True
        return any(
            getattr(self, name, None) is not None for name in ("_conda_create_worker", "_install_worker")
        ) or any(getattr(self, name, False) for name in ("_conda_create_flow_active", "_install_flow_active"))

    def _prepare_target_change(self, *, for_handshake: bool = False) -> bool:
        if getattr(self, "_target_change_preapproved", False):
            return True
        if self.has_active_setup_flow(include_handshake=not for_handshake):
            return False
        callback = getattr(self, "prepare_target_change", None)
        return bool(callback()) if callable(callback) else True

    def _restore_confirmed_server_config(self):
        config = getattr(self, "_confirmed_server_config", None)
        if not config:
            return
        host, auth_type, password, key_file = config
        self._restoring_confirmed_config = True
        blockers = [
            QSignalBlocker(widget)
            for widget in (self.host_input, *self.auth_group.buttons(), self.password_input, self.key_input)
        ]
        try:
            self.host_input.setText(host)
            self._set_server_auth(auth_type)
            self.password_input.setText(password)
            self.key_input.setText(key_file)
        finally:
            blockers.clear()
            self._restoring_confirmed_config = False

    def _restore_confirmed_project_path(self):
        path = getattr(self, "_confirmed_project_path", None)
        if path is None:
            return
        blocker = QSignalBlocker(self.openbench_input)
        self.openbench_input.setText(path)
        del blocker

    def _restore_confirmed_node_config(self):
        config = getattr(self, "_confirmed_node_config", None)
        if config is None:
            return
        if config == ():
            blocker = QSignalBlocker(self.node_group)
            self.node_group.setChecked(False)
            del blocker
            self.node_status_label.setText("Not connected")
            self.node_status_label.setStyleSheet("color: #999;")
            self.btn_confirm_node.setEnabled(True)
            self.btn_disconnect_node.setEnabled(False)
            return
        node, auth_type, password, key_file = config
        self._restoring_confirmed_config = True
        blockers = [
            QSignalBlocker(widget)
            for widget in (
                self.node_group,
                self.node_input,
                self.radio_node_password,
                self.radio_node_key,
                self.radio_node_none,
                self.node_password_input,
                self.node_key_input,
            )
        ]
        try:
            self.node_group.setChecked(True)
            self.node_input.setText(node)
            self.radio_node_password.setChecked(auth_type == "password")
            self.radio_node_key.setChecked(auth_type == "key")
            self.radio_node_none.setChecked(auth_type == "none")
            self.node_password_input.setText(password)
            self.node_key_input.setText(key_file)
            self.node_password_input.setVisible(auth_type == "password")
            self.node_key_widget.setVisible(auth_type == "key")
        finally:
            blockers.clear()
            self._restoring_confirmed_config = False
        self.node_status_label.setText(f"✓ Connected to {node}")
        self.node_status_label.setStyleSheet("color: green; font-weight: bold;")
        self.btn_confirm_node.setEnabled(False)
        self.btn_disconnect_node.setEnabled(True)

    def _current_node_config(self):
        if not self.node_group.isChecked():
            return ()
        if not self.node_input.text().strip():
            return None
        return (
            self.node_input.text().strip(),
            self._node_auth_type(),
            self.node_password_input.text() if self.radio_node_password.isChecked() else "",
            self.node_key_input.text().strip() if self.radio_node_key.isChecked() else "",
        )

    def _node_target_confirmed(self) -> bool:
        return self._current_node_config() == getattr(self, "_confirmed_node_config", None)

    def _has_connected_target(self) -> bool:
        if self._ssh_manager is None or not self._ssh_manager.is_connected:
            return False
        if not hasattr(self, "node_group"):
            return True
        return self.is_connected()

    def _warn_not_connected(self):
        QMessageBox.warning(self, "Error", "Please connect to server first using the Confirm button")

    def _browse_node_key(self):
        """Open file dialog to browse for node SSH key file."""
        start_path = os.path.expanduser("~/.ssh")
        path, _ = QFileDialog.getOpenFileName(self, "Select SSH Key for Compute Node", start_path, "All Files (*)")
        if path:
            self.node_key_input.setText(path)

    def _confirm_node_connection(self):
        """Connect to compute node via SSH."""
        import shiboken6

        if getattr(self, "_handshake_active", False):
            return  # the main-server handshake is mid-auth; don't race it
        manager = self._ssh_manager
        if not manager or not manager.is_connected:
            QMessageBox.warning(self, "Error", "Please connect to the main server first using the Confirm button above")
            return

        node_name = self.node_input.text().strip()
        if not node_name:
            QMessageBox.warning(self, "Error", "Please enter the compute node name")
            return
        server_config = self._current_server_config()
        project_path = self.openbench_input.text().strip()
        node_config = self._current_node_config()
        self._handshake_active = True
        try:
            self.btn_confirm_node.setEnabled(False)
            self.node_status_label.setText("Connecting...")
            self.node_status_label.setStyleSheet("color: orange;")

            node_password = None
            node_key_file = None
            if self.radio_node_password.isChecked():
                node_password = self.node_password_input.text()
                if not node_password:
                    password, ok = QInputDialog.getText(
                        self, "Node Password", f"Enter password for {node_name}:", QLineEdit.Password
                    )
                    if ok and password:
                        node_password = password
                    else:
                        self.node_status_label.setText("Cancelled")
                        self.node_status_label.setStyleSheet("color: gray;")
                        return
            elif self.radio_node_key.isChecked():
                node_key_file = self.node_key_input.text().strip()
                if not node_key_file:
                    QMessageBox.warning(self, "Error", "Please specify SSH key file for compute node")
                    self.node_status_label.setText("No key file")
                    self.node_status_label.setStyleSheet("color: red;")
                    return

            if (
                getattr(self, "_confirmed_node_config", None) is not None
                and self._current_node_config() != self._confirmed_node_config
                and not self._prepare_target_change(for_handshake=True)
            ):
                self._restore_confirmed_node_config()
                return

            # Connect to compute node through jump (handshake off the GUI
            # thread; host-key prompt marshals back to it)
            if not self._check_handshake_owner(manager):
                return
            call_responsive(
                lambda: manager.connect_with_jump(
                    main_host=node_name, main_password=node_password, main_key_file=node_key_file
                )
            )
            if not self._finish_handshake(manager, server_config, node_config, project_path):
                return

            self.node_status_label.setText(f"✓ Connected to {node_name}")
            self.node_status_label.setStyleSheet("color: green; font-weight: bold;")
            self._confirmed_node_config = node_config
            self.btn_confirm_node.setEnabled(False)
            self.btn_disconnect_node.setEnabled(True)
            self.connection_status_changed.emit(True)

        except Exception as e:
            if not self._check_handshake_owner(manager):
                return
            if not manager.is_connected or isinstance(e, SSHConnectionError):
                self._invalidate_server_connection()
            self.node_status_label.setText(f"✗ {str(e)[:50]}")
            self.node_status_label.setStyleSheet("color: red;")
            self.btn_confirm_node.setEnabled(True)
            QMessageBox.warning(self, "Connection Failed", str(e))
        finally:
            if shiboken6.isValid(self) and self._ssh_manager is manager and not manager.is_jump_connected:
                self.btn_confirm_node.setEnabled(True)
            self._end_handshake()

    def _end_handshake(self):
        import shiboken6

        self._handshake_active = False
        if self._pending_config_change:
            self._pending_config_change = False
            if shiboken6.isValid(self):
                self.config_changed.emit()

    def _on_config_changed(self):
        """Handle any configuration change."""
        if getattr(self, "_restoring_confirmed_config", False):
            return
        if getattr(self, "_handshake_active", False) and (
            self._confirmed_server_config is None or self._confirmed_node_config is None
        ):
            # Save edits together without switching the active SSH target mid-handshake.
            self._pending_config_change = True
            return
        if (
            getattr(self, "_confirmed_server_config", None) is not None
            and self._current_server_config() != self._confirmed_server_config
        ):
            if not self._prepare_target_change():
                self._restore_confirmed_server_config()
                return
            self._invalidate_server_connection()
        if (
            getattr(self, "_confirmed_project_path", None) is not None
            and self.openbench_input.text().strip() != self._confirmed_project_path
        ):
            if not self._prepare_target_change():
                self._restore_confirmed_project_path()
                return
            self._confirmed_project_path = self.openbench_input.text().strip()
            if self.is_connected():
                self.connection_status_changed.emit(True)
        if (
            getattr(self, "_confirmed_node_config", None) is not None
            and self._current_node_config() != self._confirmed_node_config
        ):
            if not self._prepare_target_change():
                self._restore_confirmed_node_config()
                return
            requested_config = self._current_node_config()
            using_main_target = False
            if self._ssh_manager is not None:
                try:
                    select_main_target = getattr(self._ssh_manager, "select_main_target", None)
                    if requested_config == () and callable(select_main_target):
                        select_main_target()
                        using_main_target = self._ssh_manager.is_connected
                    else:
                        self._ssh_manager.disconnect_jump()
                except Exception as exc:
                    logger.warning("Error disconnecting stale compute node target: %s", exc)
            self._confirmed_node_config = () if using_main_target else None
            self._set_remote_cpu_count(self._login_cpu_count if using_main_target else None)
            self.node_status_label.setText("Not connected")
            self.node_status_label.setStyleSheet("color: #999;")
            self.btn_confirm_node.setEnabled(True)
            self.btn_disconnect_node.setEnabled(False)
            self.connection_status_changed.emit(using_main_target)
        elif (
            getattr(self, "_confirmed_node_config", None) is None
            and self._current_node_config() == ()
            and self._ssh_manager is not None
            and self._ssh_manager.is_connected
        ):
            select_main_target = getattr(self._ssh_manager, "select_main_target", None)
            if callable(select_main_target):
                select_main_target()
                self._confirmed_node_config = ()
                self._set_remote_cpu_count(self._login_cpu_count)
                self.connection_status_changed.emit(True)
        self.config_changed.emit()

    def _on_conda_env_changed(self, index: int):
        """Handle conda environment selection change.

        Update Python and detect an editable/source OpenBench checkout.
        """
        # Every selection, including "not using conda", invalidates an older
        # probe that may still be inside execute_responsive's nested event loop.
        seq = getattr(self, "_conda_env_sync_seq", 0) + 1
        self._conda_env_sync_seq = seq
        self._set_openbench_probe_paths()
        if hasattr(self, "node_group"):
            self._on_config_changed()
        if index <= 0:
            # "(Not using conda environment)" selected, don't change Python path
            return

        env_name = self.conda_combo.currentText()
        env_path = self.conda_combo.itemData(index)
        if not env_name or not env_path:
            return

        python_path = ""
        package_path = ""
        openbench_root = ""

        if self._has_connected_target():
            # A combo change during the in-flight round trip supersedes this
            # query; the stale result must not be applied afterwards.
            ssh_manager = self._ssh_manager
            get_identity = getattr(ssh_manager, "get_active_target_identity", None)
            identity = get_identity() if callable(get_identity) else None
            identity = tuple(identity) if identity is not None else None
            try:
                probe = f"""from importlib.util import find_spec
from pathlib import Path
import sys

print({_CONDA_PYTHON_MARKER!r} + sys.executable)
spec = find_spec("openbench")
if spec is not None:
    locations = list(spec.submodule_search_locations or ())
    if not locations and spec.origin:
        locations = [Path(spec.origin).parent]
    for location in locations:
        package_dir = Path(location).resolve()
        print({_CONDA_PACKAGE_PATH_MARKER!r} + str(package_dir))
        for root in package_dir.parents:
            source_dirs = ((root / "src" / "openbench").resolve(), (root / "openbench").resolve())
            if (root / "pyproject.toml").is_file() and package_dir in source_dirs:
                print({_CONDA_SOURCE_ROOT_MARKER!r} + str(root))
                raise SystemExit
"""
                # One remote round trip resolves both values. PYTHONPATH and
                # the user site are excluded so the selected environment, not
                # a login-shell override, determines the result.
                env_python = posixpath.join(str(env_path).rstrip("/"), "bin/python")
                inner = (
                    "PYTHONPATH= PYTHONNOUSERSITE=1 "
                    f"{_safe_remote_path(env_python)} -c {shlex.quote(probe)} 2>/dev/null"
                )
                cmd = f"bash -i -l -c {shlex.quote(inner)}"
                stdout, _, exit_code = execute_responsive(ssh_manager, cmd, timeout=10)
            except Exception:
                stdout, exit_code = "", 1
            if seq != self._conda_env_sync_seq:
                return  # a newer selection owns the fallback too
            if self._ssh_manager is not ssh_manager:
                return
            if callable(get_identity):
                current_identity = get_identity()
                if current_identity is None or tuple(current_identity) != identity:
                    return
            if exit_code == 0 and stdout.strip():
                for line in stdout.splitlines():
                    line = line.strip()
                    if line.startswith(_CONDA_PYTHON_MARKER):
                        python_path = line[len(_CONDA_PYTHON_MARKER) :].strip()
                    elif line.startswith(_CONDA_PACKAGE_PATH_MARKER):
                        package_path = line[len(_CONDA_PACKAGE_PATH_MARKER) :].strip()
                    elif line.startswith(_CONDA_SOURCE_ROOT_MARKER):
                        openbench_root = line[len(_CONDA_SOURCE_ROOT_MARKER) :].strip()

        # Fallback: construct path from env_path
        if not python_path.startswith("/"):
            python_path = f"{env_path}/bin/python"
        idx = self.python_combo.findText(python_path)
        if idx < 0:
            self.python_combo.addItem(python_path)
        self.python_combo.setCurrentText(python_path)
        self._set_openbench_probe_paths(
            package_path if package_path.startswith("/") else "",
            openbench_root if openbench_root.startswith("/") else "",
        )
        # A wheel-only install resolves inside site-packages, which is not a
        # writable Remote workspace. Only a verified source root is applied.
        if openbench_root.startswith("/"):
            self.openbench_input.setText(openbench_root)
        self._on_config_changed()

    def _set_openbench_probe_paths(self, package_path: str = "", source_path: str = "") -> None:
        self._openbench_source_path = (source_path or "").strip()
        if hasattr(self, "openbench_package_input"):
            self.openbench_package_input.setText((package_path or "").strip())

    def _on_python_path_changed(self, text: str) -> None:
        # A manually selected interpreter must never inherit another
        # environment's source checkout override.
        self._set_openbench_probe_paths()
        self._infer_conda_from_python(text)
        self._on_config_changed()

    def _check_handshake_owner(self, manager):
        """A nested event loop may have retired the connection or its widget."""
        import shiboken6

        if shiboken6.isValid(self) and self._ssh_manager is manager:
            return True
        if manager is not None:
            try:
                manager.disconnect()
            except Exception as exc:
                logger.warning("Error disconnecting abandoned SSH target: %s", exc)
        return False

    def _finish_handshake(self, manager, server_config, node_config, project_path, *, before_jump=False):
        """Probe the connected host, publishing only the final target."""
        if not self._check_handshake_owner(manager):
            return False
        get_home = getattr(manager, "_get_home_dir", None)
        if callable(get_home):
            call_responsive(get_home)
            if not self._check_handshake_owner(manager):
                return False
        cpu_count = self._query_remote_cpu_count(manager)
        if not self._check_handshake_owner(manager):
            return False
        if (
            self._current_server_config() != server_config
            or self._current_node_config() != node_config
            or self.openbench_input.text().strip() != project_path
        ):
            raise SSHConnectionError("Connection settings changed while SSH was connecting; please connect again.")
        if not manager.is_connected or (
            node_config and not before_jump and not getattr(manager, "is_jump_connected", True)
        ):
            raise SSHConnectionError("SSH connection lost while connecting.")
        if before_jump or not node_config:
            self._login_cpu_count = cpu_count
        if before_jump:
            return True
        self._set_remote_cpu_count(cpu_count)
        if not cpu_count:
            self.cpu_available_label.setText("(Available: Could not detect)")
        # The runtime page already saves the current profile on connection success.
        self._pending_config_change = False
        return True

    def _on_core_count_changed(self, count):
        self._requested_cores = count
        self._on_config_changed()

    def _set_remote_cpu_count(self, count):
        self._remote_cpu_count = count
        self.cpu_available_label.setText(
            f"(Available on remote: {count})" if count else "(Available: Connect to detect)"
        )
        self._apply_core_limit()

    def _apply_core_limit(self):
        # A smaller login host must not rewrite the preferred compute-node count.
        with QSignalBlocker(self.num_cores_spin):
            self.num_cores_spin.setMaximum(self._remote_cpu_count or max(128, self._requested_cores))
            self.num_cores_spin.setValue(self._requested_cores)

    @staticmethod
    def _query_remote_cpu_count(manager):
        try:
            stdout, _, exit_code = execute_responsive(
                manager, "nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null", timeout=10
            )
            if exit_code == 0:
                for line in reversed(stdout.splitlines()):
                    if line.strip().isdigit():
                        return int(line.strip())
        except Exception as exc:
            logger.debug("Remote CPU detection failed: %s", exc)
        return None

    def _browse_key(self):
        """Open file dialog to browse for SSH key file."""
        start_path = os.path.expanduser("~/.ssh")
        path, _ = QFileDialog.getOpenFileName(self, "Select SSH Key", start_path, "All Files (*)")
        if path:
            self.key_input.setText(path)

    def _confirm_host_key(self, hostname: str, key_type: str, fingerprint: str) -> bool:
        """Show dialog to confirm unknown SSH host key.

        Args:
            hostname: The remote host
            key_type: Type of the key (e.g., ssh-ed25519)
            fingerprint: SHA256 fingerprint of the key

        Returns:
            True if user accepts the key, False otherwise
        """
        from PySide6.QtCore import QThread
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None and QThread.currentThread() != app.thread():
            # paramiko calls this mid-handshake on the call_responsive worker
            # thread; the QMessageBox below must run on the GUI thread.
            return bool(call_on_gui_thread(lambda: self._confirm_host_key(hostname, key_type, fingerprint)))

        msg = (
            f"The authenticity of host '{hostname}' can't be established.\n\n"
            f"Key type: {key_type}\n"
            f"Fingerprint: {fingerprint}\n\n"
            f"Are you sure you want to continue connecting?\n"
            f"The host key will be saved for future connections."
        )
        reply = QMessageBox.question(
            self,
            "Unknown Host Key",
            msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _test_connection(self):
        """Test SSH connection with current settings."""
        host = self.host_input.text().strip()
        if not host:
            QMessageBox.warning(self, "Error", "Please enter host address")
            return
        if getattr(self, "_handshake_active", False):
            return  # another handshake is mid-auth; don't race it

        server_config = self._current_server_config()
        project_path = self.openbench_input.text().strip()
        node = ""
        node_password = None
        node_key_file = None
        if self.node_group.isChecked():
            node = self.node_input.text().strip()
            if not node:
                QMessageBox.warning(self, "Compute Node Required", "Enter the compute node name.")
                return
            node_password, node_key_file = self._node_credentials()
            if self.radio_node_password.isChecked() and not node_password:
                QMessageBox.warning(self, "Authentication Required", "Enter the compute node password.")
                return
            if self.radio_node_key.isChecked() and not node_key_file:
                QMessageBox.warning(self, "Authentication Required", "Select the compute node SSH key.")
                return
        node_config = self._current_node_config()

        self.status_label.setText("Connecting...")
        self.status_label.setStyleSheet("color: #f39c12;")  # Orange
        self.btn_test.setEnabled(False)

        self._handshake_active = True
        manager = None
        try:
            manager = SSHManager(host_key_callback=self._confirm_host_key)
            self._ssh_manager = manager

            # Connect based on auth type. The handshake runs on a worker
            # thread (UI stays responsive); the host-key prompt marshals
            # itself back to the GUI thread.
            if self.radio_password.isChecked():
                password = self.password_input.text()
                call_responsive(lambda: manager.connect(host, password=password))
            elif self.radio_key.isChecked():
                key_file = os.path.expanduser(self.key_input.text().strip())
                call_responsive(lambda: manager.connect(host, key_file=key_file))
            else:
                call_responsive(lambda: manager.connect(host))

            if node:
                if not self._finish_handshake(manager, server_config, node_config, project_path, before_jump=True):
                    return
                call_responsive(
                    lambda: manager.connect_with_jump(
                        main_host=node,
                        main_password=node_password,
                        main_key_file=node_key_file,
                    )
                )

            if not self._finish_handshake(manager, server_config, node_config, project_path):
                return

            self._confirmed_server_config = server_config
            self._confirmed_node_config = node_config
            self._confirmed_project_path = project_path

            self.status_label.setText("Connected")
            self.status_label.setStyleSheet("color: #27ae60;")  # Green
            self.btn_test.setEnabled(False)
            self.btn_disconnect.setEnabled(True)

            self.connection_status_changed.emit(True)
            if not self._check_handshake_owner(manager):
                return  # A storage-switch callback can reject the connection.

            # Save credentials if requested
            if self.radio_password.isChecked() and self.cb_save_password.isChecked():
                self._save_current_credentials()
            elif self.radio_key.isChecked():
                self._update_saved_login_key(host, server_config[3])

            if self._check_handshake_owner(manager):
                QMessageBox.information(self, "Success", "Connection successful!")

        except Exception as e:
            if not self._check_handshake_owner(manager):
                return
            self._invalidate_server_connection()
            if isinstance(e, SSHConnectionError):
                self.status_label.setText("Connection failed")
                title, message = "Connection Failed", str(e)
            else:
                self.status_label.setText("Error")
                title, message = "Error", f"Unexpected error: {e}"
            self.status_label.setStyleSheet("color: #e74c3c;")  # Red
            QMessageBox.critical(self, title, message)
        finally:
            self._end_handshake()

    def _disconnect_server(self):
        """Disconnect from SSH server."""
        if getattr(self, "_confirmed_server_config", None) is not None and not self._prepare_target_change():
            return

        self.disconnect()

    def _disconnect_node(self, silent: bool = False):
        """Disconnect from compute node.

        Args:
            silent: If True, don't show message box
        """
        if not self._ssh_manager:
            return
        if (
            not silent
            and getattr(self, "_confirmed_node_config", None) is not None
            and not self._prepare_target_change()
        ):
            self._restore_confirmed_node_config()
            return

        using_main_target = False
        try:
            if not silent and callable(getattr(self._ssh_manager, "select_main_target", None)):
                self._ssh_manager.select_main_target()
                using_main_target = self._ssh_manager.is_connected
            elif hasattr(self._ssh_manager, "_jump_client") and self._ssh_manager._jump_client:
                self._ssh_manager.disconnect_jump()
        except Exception as e:
            logger.warning(f"Error during node disconnect: {e}")

        if using_main_target:
            blocker = QSignalBlocker(self.node_group)
            self.node_group.setChecked(False)
            del blocker
        self._confirmed_node_config = () if using_main_target else None
        if not silent:
            self._set_remote_cpu_count(self._login_cpu_count if using_main_target else None)

        self.node_status_label.setText("Not connected")
        self.node_status_label.setStyleSheet("color: #999;")
        self.btn_confirm_node.setEnabled(True)
        self.btn_disconnect_node.setEnabled(False)
        if not silent:
            self.connection_status_changed.emit(using_main_target)

        if not silent:
            logger.info("Disconnected from compute node")

    def _update_saved_login_key(self, host, key_file):
        # Replace only an existing login record. The hidden Save checkbox
        # must never authorize persistence of a newly typed node password.
        saved = self._get_saved_credential(host)
        if not saved or saved is _CREDENTIAL_LOAD_FAILED:
            return
        if saved.get("auth_type") == "key" and saved.get("key_file") == key_file:
            return
        self._store_credentials(
            host,
            auth_type="key",
            key_file=key_file,
            jump_node=saved.get("jump_node"),
            jump_auth=saved.get("jump_auth") or "none",
            node_password=saved.get("node_password"),
            node_key_file=saved.get("node_key_file"),
        )

    def _save_current_credentials(self):
        """Save current credentials using CredentialManager."""
        if self._credential_manager is None:
            QMessageBox.warning(self, "Credential Save Failed", "Install colm-openbench[remote] to save credentials.")
            return
        host = self.host_input.text().strip()
        if not host:
            return

        auth_type = self._server_auth_type()
        password = self.password_input.text() if self.radio_password.isChecked() else None
        key_file = self.key_input.text().strip() if self.radio_key.isChecked() else None
        jump_node = self.node_input.text().strip() if self.node_group.isChecked() else None
        jump_auth = self._node_auth_type() if jump_node else "none"
        node_password = self.node_password_input.text() if jump_auth == "password" else None
        node_key_file = self.node_key_input.text().strip() if jump_auth == "key" else None

        kwargs = {
            "auth_type": auth_type,
            "password": password,
            "key_file": key_file,
            "jump_node": jump_node,
            "jump_auth": jump_auth,
        }
        if node_key_file:
            kwargs["node_key_file"] = node_key_file
        if node_password:
            kwargs["node_password"] = node_password
        self._store_credentials(host, **kwargs)

    def _store_credentials(self, host, **kwargs):
        try:
            self._credential_manager.save_credential(host=host, **kwargs)
        except CredentialStorageError as exc:
            QMessageBox.warning(self, "Credential Save Failed", str(exc))
            return
        self.credentials_saved.emit(host)

    def _browse_python(self):
        """Open remote file browser to select Python path."""
        from openbench.gui import path_utils

        if not self._has_connected_target():
            self._warn_not_connected()
            return

        home = path_utils.remote_home_dir(self._ssh_manager)
        path = path_utils.pick_remote_path(
            self._ssh_manager, self, "Select Python on Remote Server", home, select_dirs=False
        )
        if not path:
            return
        if self.python_combo.findText(path) < 0:
            self.python_combo.addItem(path)
        self.python_combo.setCurrentText(path)

    def _detect_python(self):
        """Detect Python interpreters on remote server."""
        if getattr(self, "_handshake_active", False):
            return  # SSH auth in flight; don't open channels mid-handshake
        if not self._has_connected_target():
            self._warn_not_connected()
            return

        try:
            self.btn_detect_python.setEnabled(False)

            pythons = call_responsive(self._ssh_manager.detect_python_interpreters)
            detection_errors = list(getattr(self._ssh_manager, "last_detection_errors", ()))
            self.python_combo.clear()
            if pythons:
                for p in pythons:
                    self.python_combo.addItem(p)
                msg = f"Found {len(pythons)} Python interpreter(s):\n"
                msg += "\n".join(pythons)
                if detection_errors:
                    msg += "\n\nSome discovery probes failed:\n" + "\n".join(detection_errors)
                QMessageBox.information(self, "Detection Complete", msg)
            else:
                msg = "No Python interpreters found."
                if detection_errors:
                    msg += "\n\nDiscovery errors:\n" + "\n".join(detection_errors)
                    QMessageBox.warning(self, "Detection Failed", msg)
                else:
                    QMessageBox.information(self, "Detection Complete", msg)
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to detect Python: {e}")
        finally:
            self.btn_detect_python.setEnabled(True)

    def _refresh_conda(self):
        """Refresh conda environments from remote server."""
        if getattr(self, "_handshake_active", False):
            return  # SSH auth in flight; don't open channels mid-handshake
        if not self._has_connected_target():
            self._warn_not_connected()
            return

        try:
            self.btn_refresh_conda.setEnabled(False)

            envs = call_responsive(self._ssh_manager.detect_conda_envs)
            detection_errors = list(getattr(self._ssh_manager, "last_detection_errors", ()))
            self.conda_combo.clear()
            self.conda_combo.addItem("(Not using conda environment)")
            if envs:
                for name, path in envs:
                    self.conda_combo.addItem(name, path)
                msg = f"Found {len(envs)} conda environment(s)"
                if detection_errors:
                    msg += "\n\nSome discovery probes failed:\n" + "\n".join(detection_errors)
                QMessageBox.information(self, "Refresh Complete", msg)
            else:
                msg = "No conda environments found on remote server."
                if detection_errors:
                    msg += "\n\nDiscovery errors:\n" + "\n".join(detection_errors)
                    QMessageBox.warning(self, "Refresh Failed", msg)
                else:
                    QMessageBox.information(self, "Refresh Complete", msg)
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to refresh conda environments: {e}")
        finally:
            self.btn_refresh_conda.setEnabled(True)

    def _create_conda_env(self):
        """Create OpenBench conda environment (re-entrancy-guarded entry point)."""
        if getattr(self, "_handshake_active", False):
            return  # SSH auth in flight; don't open channels mid-handshake
        if getattr(self, "_conda_create_worker", None) is not None:
            return
        if getattr(self, "_conda_create_flow_active", False):
            return
        self._conda_create_flow_active = True
        self.btn_new_conda.setEnabled(False)
        try:
            self._create_conda_env_flow()
        finally:
            self._conda_create_flow_active = False
            import shiboken6

            if shiboken6.isValid(self) and getattr(self, "_conda_create_worker", None) is None:
                self.btn_new_conda.setEnabled(True)

    def _create_conda_env_flow(self):
        """Create OpenBench conda environment."""
        from PySide6.QtWidgets import QVBoxLayout, QTextEdit

        if not self._has_connected_target():
            self._warn_not_connected()
            return

        env_name = "openbench"

        try:
            envs = call_responsive(self._ssh_manager.detect_conda_envs)
            env_exists = any(name.lower() == env_name for name, _ in envs)

            if env_exists:
                msg_box = QMessageBox(self)
                msg_box.setWindowTitle("Environment Exists")
                msg_box.setText(f"Conda environment '{env_name}' already exists.")
                msg_box.setInformativeText("Please choose an action:")

                msg_box.addButton("Delete and Recreate", QMessageBox.DestructiveRole)
                btn_use = msg_box.addButton("Use Existing", QMessageBox.AcceptRole)
                btn_cancel = msg_box.addButton("Cancel", QMessageBox.RejectRole)

                msg_box.exec()
                clicked = msg_box.clickedButton()

                if clicked == btn_cancel:
                    return
                elif clicked == btn_use:
                    self.conda_combo.clear()
                    self.conda_combo.addItem("(Not using conda environment)")
                    for name, path in envs:
                        self.conda_combo.addItem(name, path)
                    idx = self.conda_combo.findText(env_name)
                    if idx >= 0:
                        self.conda_combo.setCurrentIndex(idx)
                    QMessageBox.information(self, "Using Existing", f"Using existing '{env_name}' environment.")
                    return
                # else: Delete and recreate - continue below

        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to check environments: {e}")
            return

        python_path = self.python_combo.currentText().strip()
        if not python_path:
            QMessageBox.warning(self, "Error", "Please detect or select a Python interpreter first")
            return

        # Determine conda path from python path
        conda_info = conda_env_from_python_path(python_path)
        if not conda_info:
            QMessageBox.warning(
                self,
                "Error",
                "Cannot determine conda installation from Python path.\nPlease select a conda-based Python.",
            )
            return

        _, conda_base = conda_info
        conda_exe = f"{conda_base}/bin/conda"

        # Progress dialog (Esc/close stays blocked until the worker finishes)
        progress_dialog = _InstallProgressDialog(self)
        progress_dialog.setWindowTitle("Creating Conda Environment")
        progress_dialog.resize(600, 400)
        progress_layout = QVBoxLayout(progress_dialog)

        status_label = QLabel("Creating environment...")
        progress_layout.addWidget(status_label)

        output_text = QTextEdit()
        output_text.setReadOnly(True)
        output_text.setStyleSheet("font-family: monospace;")
        progress_layout.addWidget(output_text)

        close_btn = QPushButton("Close")
        close_btn.setEnabled(False)
        close_btn.clicked.connect(progress_dialog.accept)
        progress_layout.addWidget(close_btn)

        self._conda_create_dialog = progress_dialog
        create_state = {"active": True}

        def mark_dialog_closed(*_):
            create_state["active"] = False

        progress_dialog.destroyed.connect(mark_dialog_closed)
        progress_dialog.show()

        quoted_conda_exe = _safe_remote_path(conda_exe)
        quoted_env_name = shlex.quote(env_name)

        worker_box = {}

        def _interrupted():
            worker = worker_box.get("worker")
            return worker is not None and worker.isInterruptionRequested()

        create_env_task = _build_conda_create_task(
            self._ssh_manager, quoted_conda_exe, quoted_env_name, env_exists, _interrupted
        )

        def finish_create_env(result):
            progress_dialog.allow_close = True
            if not create_state["active"]:
                self._conda_create_worker = None
                self._conda_create_dialog = None
                return
            output_text.append(result["output"])
            if result["exit_code"] == 0:
                status_label.setText("✓ Environment created successfully!")
                status_label.setStyleSheet("color: green; font-weight: bold;")
                self.conda_combo.clear()
                self.conda_combo.addItem("(Not using conda environment)")
                for name, path in result["envs"]:
                    self.conda_combo.addItem(name, path)
                idx = self.conda_combo.findText(env_name)
                if idx >= 0:
                    self.conda_combo.setCurrentIndex(idx)
            else:
                status_label.setText("✗ Failed to create environment")
                status_label.setStyleSheet("color: red; font-weight: bold;")
            self.btn_new_conda.setEnabled(True)
            close_btn.setEnabled(True)
            self._conda_create_worker = None
            self._conda_create_dialog = None

        def fail_create_env(message: str):
            progress_dialog.allow_close = True
            if not create_state["active"]:
                self._conda_create_worker = None
                self._conda_create_dialog = None
                return
            output_text.append(f"\nError: {message}")
            status_label.setText("✗ Error occurred!")
            status_label.setStyleSheet("color: red; font-weight: bold;")
            self.btn_new_conda.setEnabled(True)
            close_btn.setEnabled(True)
            self._conda_create_worker = None
            self._conda_create_dialog = None

        status_label.setText(f"Creating '{env_name}' environment with Python 3.12...")
        if env_exists:
            output_text.append(f"Will delete existing '{env_name}' before creating it.\n")

        worker = CallableWorker(create_env_task)
        worker_box["worker"] = worker
        self._conda_create_worker = worker
        worker.finished_with_result.connect(finish_create_env)
        worker.failed.connect(fail_create_env)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _cleanup_conda_create_worker(self, detach: bool = False):
        """Disconnect a long-running conda-create worker from this widget."""
        from openbench.gui.widgets._task_worker import safe_disconnect

        worker = getattr(self, "_conda_create_worker", None)
        if worker is not None:
            safe_disconnect(worker.finished_with_result, worker.failed)
            if worker.isRunning():
                worker.requestInterruption()
                if detach:
                    from openbench.gui.widgets._task_worker import detach_worker

                    detach_worker(worker, _DETACHED_TASK_WORKERS)
        self._conda_create_worker = None
        dialog = getattr(self, "_conda_create_dialog", None)
        self._conda_create_dialog = None
        if dialog is not None:
            try:
                dialog.close()
                dialog.deleteLater()
            except RuntimeError:
                pass

    def _cleanup_install_worker(self, detach: bool = False):
        """Disconnect a long-running OpenBench install/update worker from this widget."""
        from openbench.gui.widgets._task_worker import safe_disconnect

        worker = getattr(self, "_install_worker", None)
        if worker is not None:
            safe_disconnect(worker.line, worker.finished_with_result, worker.failed)
            if worker.isRunning():
                worker.requestInterruption()
                if detach:
                    from openbench.gui.widgets._task_worker import detach_worker

                    detach_worker(worker, _DETACHED_TASK_WORKERS)
        self._install_worker = None

    def closeEvent(self, event):
        self._cleanup_conda_create_worker(detach=True)
        self._cleanup_install_worker(detach=True)
        super().closeEvent(event)

    def _infer_conda_from_python(self, python_path: str):
        """Infer and display conda environment from Python path.

        Args:
            python_path: Path to Python interpreter
        """
        if not python_path:
            return

        conda_info = conda_env_from_python_path(python_path)
        blocker = QSignalBlocker(self.conda_combo)
        try:
            if not conda_info:
                if self.conda_combo.count():
                    self.conda_combo.setCurrentIndex(0)
                return

            env_name, conda_base = conda_info
            env_path = conda_base if env_name == "base" else f"{conda_base}/envs/{env_name}"
            for idx in range(self.conda_combo.count()):
                item_path = self.conda_combo.itemData(idx)
                if item_path == env_path or (not item_path and self.conda_combo.itemText(idx).split()[0] == env_name):
                    self.conda_combo.setCurrentIndex(idx)
                    return
            self.conda_combo.addItem(env_name, env_path)
            self.conda_combo.setCurrentIndex(self.conda_combo.count() - 1)
        finally:
            del blocker

    def _browse_openbench(self):
        """Open remote file browser to select OpenBench installation path."""
        from openbench.gui import path_utils

        if not self._has_connected_target():
            self._warn_not_connected()
            return

        home = path_utils.remote_home_dir(self._ssh_manager)
        path = path_utils.pick_remote_path(
            self._ssh_manager, self, "Select OpenBench Directory on Remote Server", home, select_dirs=True
        )
        if path:
            self.openbench_input.setText(path)

    def _install_openbench(self):
        """Install OpenBench on remote server (re-entrancy-guarded entry point)."""
        if getattr(self, "_handshake_active", False):
            return  # SSH auth in flight; don't open channels mid-handshake
        if getattr(self, "_install_flow_active", False):
            return
        self._install_flow_active = True
        self.btn_install_ob.setEnabled(False)
        try:
            self._install_openbench_flow()
        finally:
            self._install_flow_active = False
            import shiboken6

            # The nested event loops can outlive the widget (app quit mid-install).
            if shiboken6.isValid(self) and getattr(self, "_install_worker", None) is None:
                self.btn_install_ob.setEnabled(True)

    def _install_openbench_flow(self):
        """Install OpenBench on remote server."""
        from PySide6.QtWidgets import (
            QDialog,
            QVBoxLayout,
            QHBoxLayout,
            QTextEdit,
            QPushButton,
            QLabel,
            QRadioButton,
            QButtonGroup,
        )

        if not self._has_connected_target():
            self._warn_not_connected()
            return
        ssh_manager = self._ssh_manager

        install_path = self.openbench_input.text().strip()
        if not install_path:
            try:
                home = call_responsive(ssh_manager._get_home_dir)
                install_path = f"{home}/OpenBench"
                self.openbench_input.setText(install_path)
            except Exception as e:
                logger.warning("Failed to get remote home directory for install path: %s", e)
                QMessageBox.warning(self, "Error", "Please specify an installation path for OpenBench")
                return

        stdout, stderr, exit_code = execute_responsive(ssh_manager, "which git", timeout=10)
        if exit_code != 0:
            QMessageBox.warning(self, "Error", "Git is not installed on the remote server. Please install git first.")
            return

        is_update = False
        try:
            quoted_install_path = _safe_remote_path(install_path)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Path", str(exc))
            return
        stdout, stderr, exit_code = execute_responsive(
            ssh_manager, f"test -d {quoted_install_path} && echo exists", timeout=10
        )
        if exit_code == 0 and _has_exact_stdout_line(stdout, "exists"):
            quoted_git_dir = _safe_remote_path(f"{install_path}/.git")
            stdout2, stderr2, exit_code2 = execute_responsive(
                ssh_manager,
                (
                    f"test -e {quoted_git_dir} && "
                    f"git -C {quoted_install_path} rev-parse --is-inside-work-tree 2>/dev/null "
                    f"| grep -qx true && "
                    f"test -f {_safe_remote_path(f'{install_path}/pyproject.toml')} && "
                    f"test -d {_safe_remote_path(f'{install_path}/src/openbench')} && "
                    f"echo is_openbench"
                ),
                timeout=10,
            )
            if exit_code2 == 0 and _has_exact_stdout_line(stdout2, "is_openbench"):
                # It's a git repo, offer update
                reply = QMessageBox.question(
                    self,
                    "Directory Exists",
                    f"Directory {install_path} already exists and is a git repository.\n\nDo you want to update it with git pull?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                )
                if reply == QMessageBox.Yes:
                    is_update = True
                else:
                    return
            else:
                stdout3, stderr3, exit_code3 = execute_responsive(
                    ssh_manager,
                    (
                        f"first_entry=$(find {quoted_install_path} -mindepth 1 -maxdepth 1 -print -quit "
                        f'2>/dev/null) && test -z "$first_entry" && test -w {quoted_install_path} && echo is_empty'
                    ),
                    timeout=10,
                )
                if exit_code3 != 0 or not _has_exact_stdout_line(stdout3, "is_empty"):
                    # Never delete an arbitrary remote directory on the user's behalf.
                    QMessageBox.warning(
                        self,
                        "Directory Exists",
                        f"Directory {install_path} already exists but is not an OpenBench git repository.\n\n"
                        "Choose an empty path or move/remove that directory manually.",
                    )
                    return

        # Protocol selection dialog
        if not is_update:
            source_dialog = QDialog(self)
            source_dialog.setWindowTitle("Select Protocol")
            source_layout = QVBoxLayout(source_dialog)

            source_layout.addWidget(QLabel("Source: GitHub (github.com/CoLM-SYSU/OpenBench)"))
            source_layout.addWidget(QLabel("\nChoose protocol:"))

            protocol_group = QButtonGroup(source_dialog)
            radio_ssh = QRadioButton("SSH (git@github.com - Recommended if SSH key configured)")
            radio_https = QRadioButton("HTTPS (https://github.com)")
            radio_ssh.setChecked(True)
            protocol_group.addButton(radio_ssh)
            protocol_group.addButton(radio_https)
            source_layout.addWidget(radio_ssh)
            source_layout.addWidget(radio_https)

            btn_layout = QHBoxLayout()
            btn_layout.addStretch()
            btn_ok = QPushButton("OK")
            btn_ok.clicked.connect(source_dialog.accept)
            btn_cancel = QPushButton("Cancel")
            btn_cancel.clicked.connect(source_dialog.reject)
            btn_layout.addWidget(btn_ok)
            btn_layout.addWidget(btn_cancel)
            source_layout.addLayout(btn_layout)

            if source_dialog.exec() != QDialog.Accepted:
                return

            if radio_ssh.isChecked():
                repo_url = "git@github.com:CoLM-SYSU/OpenBench.git"
            else:
                repo_url = "https://github.com/CoLM-SYSU/OpenBench.git"
        else:
            repo_url = None  # Not needed for update

        # Bind pip to the environment selected when the operation starts;
        # the combo remains editable while git is running.
        python_path = self.python_combo.currentText().strip()

        # Progress dialog
        progress_dialog = _InstallProgressDialog(self)
        progress_dialog.setWindowTitle("Installing OpenBench" if not is_update else "Updating OpenBench")
        progress_dialog.resize(600, 400)
        progress_layout = QVBoxLayout(progress_dialog)

        status_label = QLabel("Starting..." if not is_update else "Updating...")
        progress_layout.addWidget(status_label)

        output_text = QTextEdit()
        output_text.setReadOnly(True)
        output_text.setStyleSheet("font-family: monospace;")
        progress_layout.addWidget(output_text)

        close_btn = QPushButton("Cancel")
        progress_layout.addWidget(close_btn)
        cancel_requested = {"value": False}

        progress_dialog.show()

        self.btn_install_ob.setEnabled(False)

        if is_update:
            cmd = f"cd {quoted_install_path} && git pull --ff-only 2>&1"
            status_label.setText("Running git pull...")
        else:
            # repo_url comes from a fixed string (radio button choice),
            # but quote it anyway in case the source ever becomes
            # user-editable.
            quoted_repo_url = shlex.quote(repo_url)
            clone_cmd = f"git clone --progress {quoted_repo_url} {quoted_install_path} 2>&1"
            parent_path = posixpath.dirname(install_path.rstrip("/"))
            cmd = f"mkdir -p {_safe_remote_path(parent_path)} && {clone_cmd}" if parent_path else clone_cmd
            status_label.setText(f"Cloning from {repo_url}...")

        def finish_install():
            self.btn_install_ob.setEnabled(True)
            close_btn.setText("Close")
            close_btn.setEnabled(True)
            progress_dialog.allow_close = True
            self._install_worker = None

        def cancel_or_close():
            if progress_dialog.allow_close:
                progress_dialog.accept()
                return
            cancel_requested["value"] = True
            worker = self._install_worker
            status_label.setText("Cancelling...")
            close_btn.setEnabled(False)
            if worker is not None:
                worker.requestInterruption()

        def start_install_worker(command: str, timeout: int, on_done):
            output_text.append(f"$ {command}\n")
            # Deliberately unparented (like the conda-create worker): a child
            # QThread would be destroyed with the widget mid-run, aborting the
            # app. Lifetime is held by self._install_worker and, on detach,
            # by _DETACHED_TASK_WORKERS.
            worker = SshExecuteWorker(ssh_manager, command, timeout=timeout)
            self._install_worker = worker
            worker.line.connect(lambda line: output_text.append(str(line).rstrip("\n")))
            worker.finished_with_result.connect(on_done)
            worker.failed.connect(on_install_failed)
            worker.finished.connect(worker.deleteLater)
            worker.start()

        def on_install_failed(message: str):
            output_text.append(f"\nError: {message}")
            worker = self._install_worker
            if cancel_requested["value"] or (worker is not None and worker.isInterruptionRequested()):
                status_label.setText("Installation cancelled")
                status_label.setStyleSheet("color: gray; font-weight: bold;")
            else:
                status_label.setText("✗ Error occurred!")
                status_label.setStyleSheet("color: red; font-weight: bold;")
            finish_install()

        def on_deps_done(exit_code: int, _stdout: str, _stderr: str):
            if cancel_requested["value"]:
                status_label.setText("Installation cancelled")
                status_label.setStyleSheet("color: gray; font-weight: bold;")
            elif exit_code == 0:
                self._set_openbench_probe_paths(posixpath.join(install_path.rstrip("/"), "src/openbench"), install_path)
                self._on_config_changed()
                status_label.setText("✓ Installation complete with all dependencies!")
                status_label.setStyleSheet("color: green; font-weight: bold;")
            else:
                status_label.setText("⚠ Repository ready but 'pip install -e' failed — see log above")
                status_label.setStyleSheet("color: orange; font-weight: bold;")
            finish_install()

        def on_git_done(exit_code: int, _stdout: str, _stderr: str):
            if cancel_requested["value"]:
                status_label.setText("Installation cancelled")
                status_label.setStyleSheet("color: gray; font-weight: bold;")
                finish_install()
                return
            if exit_code != 0:
                status_label.setText("✗ Installation failed!" if not is_update else "✗ Update failed!")
                status_label.setStyleSheet("color: red; font-weight: bold;")
                finish_install()
                return

            try:
                from openbench.gui.remote_registry import clear_remote_cache_for_target

                clear_remote_cache_for_target(ssh_manager)
            except Exception as exc:
                logger.warning("Failed to clear remote registry cache after install/update: %s", exc)

            status_label.setText("✓ Repository ready! Checking dependencies...")
            status_label.setStyleSheet("color: green;")

            try:
                # Install the package and its dependencies into the selected
                # interpreter's environment. The repo declares dependencies in
                # pyproject.toml (there is no requirements.yml), so
                # `pip install -e` is the one step that makes openbench
                # importable AND pulls xarray/netCDF4 for remote scans/runs.
                if python_path:
                    output_text.append("\n\n=== Installing package and dependencies (pip install -e) ===\n")
                    status_label.setText("Installing dependencies with pip...")
                    pip_cmd = (
                        f"{_safe_remote_path(python_path)} -m pip install -e {_safe_remote_path(install_path)} 2>&1"
                    )
                    start_install_worker(pip_cmd, 900, on_deps_done)
                else:
                    output_text.append(
                        "\n\nNo Python environment selected — skipped dependency installation.\n"
                        "Configure Python/conda above, then run Install/Update again."
                    )
                    status_label.setText("✓ Clone successful! Select a Python environment to install dependencies.")
                    status_label.setStyleSheet("color: green; font-weight: bold;")
                    finish_install()
            except Exception as e:
                output_text.append(f"\nError: {e}")
                status_label.setText("✗ Error occurred!")
                status_label.setStyleSheet("color: red; font-weight: bold;")
                finish_install()

        # Reclaim the dialog once the user closes it (allow_close gates Esc
        # until the worker finishes); a plain deleteLater after exec() would
        # be swept early by nested event loops when exec is non-blocking.
        progress_dialog.finished.connect(progress_dialog.deleteLater)
        close_btn.clicked.connect(cancel_or_close)
        start_install_worker(cmd, 900, on_git_done)
        progress_dialog.exec()

    def get_ssh_manager(self) -> Optional[SSHManager]:
        """Get the current SSH manager instance.

        Returns:
            SSHManager instance if connected, None otherwise
        """
        return self._ssh_manager

    def is_connected(self) -> bool:
        """Check if currently connected to remote server.

        Returns:
            True if connected
        """
        if self._ssh_manager is None or not self._ssh_manager.is_connected:
            return False
        if hasattr(self, "node_group") and self.node_group.isChecked():
            return (
                bool(self.node_input.text().strip())
                and self._node_target_confirmed()
                and self._ssh_manager.is_jump_connected
            )
        get_identity = getattr(self._ssh_manager, "get_active_target_identity", None)
        if callable(get_identity):
            identity = get_identity()
            return bool(identity and identity[0] == "direct")
        return True

    def get_config(self) -> Dict[str, Any]:
        """Get current configuration as dictionary.

        Returns:
            Configuration dictionary with all settings
        """
        conda_env = ""
        conda_env_text = self.conda_combo.currentText()
        if conda_env_text and not conda_env_text.startswith("(Not"):
            conda_env = conda_env_text.split()[0]

        package_path = self.openbench_package_input.text().strip()
        source_path = self._openbench_source_path
        normalized_package_path = package_path.replace("\\", "/").rstrip("/")
        if not source_path and normalized_package_path.endswith("/src/openbench"):
            source_path = normalized_package_path[: -len("/src/openbench")]

        return {
            "host": self.host_input.text().strip(),
            "auth_type": self._server_auth_type(),
            "key_file": self.key_input.text().strip() if self.radio_key.isChecked() else "",
            "use_jump": self.node_group.isChecked(),
            "jump_node": self.node_input.text().strip(),
            "jump_auth": self._node_auth_type() if self.node_group.isChecked() else "none",
            "node_key_file": self.node_key_input.text().strip() if self.node_group.isChecked() else "",
            "num_cores": self._requested_cores,
            "python_path": self.python_combo.currentText().strip(),
            "conda_env": conda_env,
            "openbench_path": self.openbench_input.text().strip(),
            "openbench_source_path": source_path,
            "openbench_package_path": package_path,
        }

    def _get_saved_credential(self, host: str):
        if not host or self._credential_manager is None:
            return None
        try:
            return self._credential_manager.get_credential(host)
        except CredentialStorageError as exc:
            QMessageBox.warning(self, "Credential Load Failed", str(exc))
            return _CREDENTIAL_LOAD_FAILED

    def set_config(self, config: Dict[str, Any]):
        """Set configuration from dictionary.

        Args:
            config: Configuration dictionary
        """
        host = config.get("host", "")
        auth_type = config.get("auth_type", "password")
        key_file = config.get("key_file", "")
        password = ""
        save_password = False
        use_jump = config.get("use_jump", False)
        jump_node = config.get("jump_node", "")
        jump_auth = config.get("jump_auth") or "none"
        node_key_file = config.get("node_key_file", "")
        node_password = ""

        cred = self._get_saved_credential(host)
        if cred is not _CREDENTIAL_LOAD_FAILED and cred:
            if auth_type != "agent":
                auth_type = cred.get("auth_type", "password")
                password = cred.get("password") or ""
                save_password = bool(password)
                key_file = key_file or cred.get("key_file") or ""
            if cred.get("jump_node") and not any(
                key in config for key in ("use_jump", "jump_node", "jump_auth", "node_key_file")
            ):
                use_jump = True
                jump_node = cred["jump_node"]
                jump_auth = cred.get("jump_auth") or "none"
            if use_jump and jump_node and jump_node == cred.get("jump_node") and jump_auth == cred.get("jump_auth"):
                if jump_auth == "password":
                    node_password = cred.get("node_password") or ""
                elif jump_auth == "key" and not node_key_file:
                    node_key_file = cred.get("node_key_file") or ""

        if auth_type not in ("key", "agent"):
            auth_type = "password"

        def final_server_config():
            return (
                host,
                auth_type,
                password if auth_type == "password" else "",
                key_file if auth_type == "key" else "",
            )

        def final_node_config():
            if not use_jump:
                return ()
            if not jump_node:
                return None
            return (
                jump_node,
                jump_auth,
                node_password if jump_auth == "password" else "",
                node_key_file if jump_auth == "key" else "",
            )

        target_changed = (
            (
                getattr(self, "_confirmed_server_config", None) is not None
                and final_server_config() != self._confirmed_server_config
            )
            or (
                getattr(self, "_confirmed_node_config", None) is not None
                and final_node_config() != self._confirmed_node_config
            )
            or (
                getattr(self, "_confirmed_project_path", None) is not None
                and (config.get("openbench_path") or "~/OpenBench") != self._confirmed_project_path
            )
        )
        if target_changed:
            if not self._prepare_target_change():
                return
            self._target_change_preapproved = True

        blockers = [
            QSignalBlocker(widget)
            for widget in (
                self,
                self.host_input,
                *self.auth_group.buttons(),
                self.password_input,
                self.cb_save_password,
                self.key_input,
                self.node_group,
                self.node_input,
                self.radio_node_password,
                self.radio_node_key,
                self.radio_node_none,
                self.node_password_input,
                self.node_key_input,
                self.num_cores_spin,
                self.python_combo,
                self.conda_combo,
                self.openbench_input,
                self.openbench_package_input,
            )
        ]
        self._restoring_confirmed_config = True

        try:
            # Interpreter and environment choices belong to the previous host or node.
            if host != self.host_input.text().strip() or final_node_config() != self._current_node_config():
                self.python_combo.clear()
                self.conda_combo.clear()
                self.conda_combo.addItem("(Not using conda environment)")
            self.host_input.setText(host)
            self._set_server_auth(auth_type)
            self.password_input.setText(password)
            self.cb_save_password.setChecked(save_password)
            self.key_input.setText(key_file)

            self.node_group.setChecked(use_jump)
            self.node_input.setText(jump_node)
            self.radio_node_password.setChecked(jump_auth == "password")
            self.radio_node_key.setChecked(jump_auth == "key")
            self.radio_node_none.setChecked(jump_auth not in {"password", "key"})
            self.node_password_input.setText(node_password)
            self.node_key_input.setText(node_key_file)
            self.node_password_input.setVisible(self.radio_node_password.isChecked())
            self.node_key_widget.setVisible(self.radio_node_key.isChecked())

            cores = config.get("num_cores")
            self._requested_cores = cores if type(cores) is int and 0 < cores <= 2**31 - 1 else DEFAULT_NUM_CORES
            self._apply_core_limit()

            python_path = config.get("python_path") or ""
            idx = self.python_combo.findText(python_path)
            self.python_combo.setCurrentIndex(idx)
            if idx < 0:
                self.python_combo.setEditText(python_path)

            conda_env = config.get("conda_env", "")
            idx = self.conda_combo.findText(conda_env) if conda_env else 0
            if idx < 0:
                # Saved profiles load before remote environment discovery.
                info = conda_env_from_python_path(python_path)
                env_path = python_path.removesuffix("/bin/python") if info and info[0] == conda_env else None
                self.conda_combo.addItem(conda_env, env_path)
                idx = self.conda_combo.count() - 1
            self.conda_combo.setCurrentIndex(idx)

            self.openbench_input.setText(config.get("openbench_path") or "~/OpenBench")
            self._set_openbench_probe_paths(
                config.get("openbench_package_path", ""), config.get("openbench_source_path", "")
            )
        except Exception:
            if target_changed:
                self._target_change_preapproved = False
            raise
        finally:
            self._restoring_confirmed_config = False
            blockers.clear()

        try:
            self._on_config_changed()
        finally:
            if target_changed:
                self._target_change_preapproved = False

    def _load_saved_credentials(self, host: str):
        """Load saved credentials for a host.

        Args:
            host: Host string to load credentials for
        """
        cred = self._get_saved_credential(host)
        if cred is _CREDENTIAL_LOAD_FAILED:
            return
        if not cred:
            self.password_input.clear()
            self.node_password_input.clear()
            self.cb_save_password.setChecked(False)
            return

        self.password_input.clear()
        self.cb_save_password.setChecked(False)
        self.node_password_input.clear()

        self._set_server_auth(cred.get("auth_type", "password"))

        if cred.get("password"):
            self.password_input.setText(cred["password"])
            self.cb_save_password.setChecked(True)
        if cred.get("key_file"):
            self.key_input.setText(cred["key_file"])
        if cred.get("jump_node"):
            self.node_group.setChecked(True)
            self.node_input.setText(cred["jump_node"])
            jump_auth = cred.get("jump_auth")
            self.radio_node_password.setChecked(jump_auth == "password")
            self.radio_node_key.setChecked(jump_auth == "key")
            self.radio_node_none.setChecked(jump_auth not in {"password", "key"})
            if jump_auth == "password" and cred.get("node_password"):
                self.node_password_input.setText(cred["node_password"])
            if jump_auth == "key" and cred.get("node_key_file"):
                self.node_key_input.setText(cred["node_key_file"])
        self.node_password_input.setVisible(self.radio_node_password.isChecked())
        self.node_key_widget.setVisible(self.radio_node_key.isChecked())

    def disconnect(self):
        """Disconnect from remote server."""
        self._disconnect_node(silent=True)
        self._invalidate_server_connection()

    def clear_credentials(self):
        """Clear all saved credentials."""
        if self._credential_manager is not None:
            self._credential_manager.clear_all()
        self.password_input.clear()
        self.cb_save_password.setChecked(False)

    def reset_to_defaults(self):
        """Reset all remote config fields to defaults."""
        self.host_input.clear()
        self.password_input.clear()
        self.key_input.clear()
        self.radio_password.setChecked(True)
        self.cb_save_password.setChecked(False)

        self.node_group.setChecked(False)
        self.node_input.clear()
        self.node_password_input.clear()
        self.node_key_input.clear()
        self.radio_node_none.setChecked(True)

        self._requested_cores = DEFAULT_NUM_CORES
        self._apply_core_limit()
        self.conda_combo.clear()
        self.conda_combo.addItem("(Not using conda environment)")
        self.conda_combo.setCurrentIndex(0)
        self.python_combo.clear()
        self.openbench_input.setText("~/OpenBench")
        self._set_openbench_probe_paths()
