"""Exercise fixture teardown in a separate process, not the suite's QApplication."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

from tests.conftest import require_qt_widgets


def test_qapp_cleans_widgets_and_language_filter_between_tests(tmp_path):
    require_qt_widgets()
    test_file = tmp_path / "test_qapp_isolation.py"
    test_file.write_text(
        textwrap.dedent("""\
        from PySide6.QtWidgets import QWidget
        from shiboken6 import isValid
        from openbench.gui.localization import LanguageManager
        from tests.conftest import qapp

        retained = {}

        def test_create_widgets(qapp):
            retained["app"] = qapp
            retained["window"] = QWidget()
            retained["child"] = QWidget(retained["window"])
            retained["pending"] = QWidget()
            retained["pending"].deleteLater()
            manager = LanguageManager(qapp, persist=False)
            retained["manager"] = manager
            qapp._openbench_language_manager = manager
            qapp.installEventFilter(manager)

        def test_previous_widgets_are_destroyed(qapp):
            assert qapp is retained["app"]
            for name in ("window", "child", "pending", "manager"):
                assert not isValid(retained[name]), name
            assert not qapp.topLevelWidgets()
            assert getattr(qapp, "_openbench_language_manager", None) is None
        """),
        encoding="utf-8",
    )
    repo = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(repo / "src"), str(repo), env.get("PYTHONPATH"))))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--noconftest", str(test_file)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_local_gui_starts_without_ssh_dependencies(tmp_path):
    require_qt_widgets()
    script = textwrap.dedent("""\
        import sys
        sys.modules["paramiko"] = sys.modules["cryptography"] = None
        from openbench.gui import _check_gui_deps
        _check_gui_deps()
        from PySide6.QtWidgets import QApplication
        from openbench.gui.main_window import MainWindow
        from openbench.remote.ssh import SSHConnectionError, SSHManager
        app = QApplication([])
        window = MainWindow()
        assert window.pages["runtime"].radio_local.isChecked()
        try:
            SSHManager().connect("user@example.invalid")
        except SSHConnectionError as exc:
            assert "colm-openbench[remote]" in str(exc)
        else:
            raise AssertionError("SSH started without paramiko")
        window.deleteLater()
    """)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr
