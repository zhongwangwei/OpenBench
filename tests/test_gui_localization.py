from tests.conftest import require_qt_widgets

require_qt_widgets()

from openbench.config.user_settings import load_user_settings, save_user_settings  # noqa: E402
from openbench.gui.localization import CHINESE, ENGLISH, LanguageManager, translate_text  # noqa: E402


def test_language_switch_is_reversible_and_persistent(qapp, tmp_path):
    from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

    save_user_settings({"reference_root": "/data/reference"}, tmp_path)
    manager = LanguageManager(user_dir=tmp_path)
    root = QWidget()
    layout = QVBoxLayout(root)
    title = QLabel("General Settings")
    next_button = QPushButton("Next")
    count = QLabel("Selected: 2 / 5")
    layout.addWidget(title)
    layout.addWidget(next_button)
    layout.addWidget(count)

    manager.set_language(CHINESE)
    manager.apply(root)
    assert (title.text(), next_button.text(), count.text()) == ("常规设置", "下一步", "已选择：2 / 5")
    assert load_user_settings(tmp_path) == {"gui_language": CHINESE, "reference_root": "/data/reference"}

    count.setText("Selected: 3 / 5")
    manager.apply(root)
    assert count.text() == "已选择：3 / 5"

    manager.set_language(ENGLISH)
    manager.apply(root)
    assert (title.text(), next_button.text(), count.text()) == ("General Settings", "Next", "Selected: 3 / 5")
    assert LanguageManager(user_dir=tmp_path).language == ENGLISH
    assert translate_text("Step 3 of 12", CHINESE) == "第 3 步，共 12 步"
    assert translate_text("Model: CLM5", CHINESE) == "模型：CLM5"
    assert translate_text("Select Model", CHINESE) == "选择模型"


def test_show_event_respects_i18n_skip(qapp):
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QPushButton

    manager = LanguageManager(persist=False)
    manager.language = CHINESE
    button = QPushButton("New")
    button.setProperty("i18n_skip", True)

    manager.eventFilter(button, QEvent(QEvent.Show))

    assert button.text() == "New"


def test_main_window_language_button_updates_existing_pages(qapp, monkeypatch):
    from PySide6.QtWidgets import QDialog, QLabel

    old_manager = getattr(qapp, "_openbench_language_manager", None)
    if old_manager is not None:
        qapp.removeEventFilter(old_manager)
    manager = LanguageManager(persist=False)
    qapp._openbench_language_manager = manager
    qapp.installEventFilter(manager)

    from openbench.gui.main_window import MainWindow

    window = None
    try:
        window = MainWindow()
        from PySide6.QtCore import Qt

        assert window.btn_language.text() == "中文"
        assert window.btn_language.parent() is window.title_label.parent()
        assert window.title_label.alignment() & Qt.AlignHCenter
        assert not window.logo_label.pixmap().isNull()
        assert not window.windowIcon().isNull()
        assert window.copyright_label.text() == (
            "Copyright: CoLM LSM Development Team, School of Atmospheric Sciences, SYSU"
        )
        window.btn_language.click()
        assert window.windowTitle() == "OpenBench NML 配置向导"
        assert window.btn_language.text() == "English"
        assert window.btn_about.text() == "关于"
        assert window.copyright_label.text() == "版权所有：CoLM陆面模式开发团队，中山大学大气科学学院"
        assert window.pages["registry"].tabs.tabBar().expanding() is False
        assert "alignment: left" in window.pages["registry"].tabs.styleSheet()
        assert window.btn_next.text() == "下一步"
        assert window.nav_list.item(0).text() == "运行环境"
        evaluation_item = next(
            window.nav_list.item(i)
            for i in range(window.nav_list.count())
            if window.nav_list.item(i).data(Qt.UserRole) == "evaluation_items"
        )
        assert evaluation_item.text() == "评估变量"

        monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.Accepted)
        window.btn_about.click()
        about = next(dialog for dialog in window.findChildren(QDialog) if dialog.windowTitle() == "关于 OpenBench")
        assert about.testAttribute(Qt.WA_DeleteOnClose)
        about_text = "\n".join(label.text() for label in about.findChildren(QLabel))
        assert "版权所有：CoLM陆面模式开发团队，中山大学大气科学学院" in about_text
        assert "开发与维护\nCoLM陆面模式开发团队" in about_text
        assert "联系人\n魏忠旺" in about_text

        window.btn_language.click()
        assert window.windowTitle() == "OpenBench NML Wizard"
        assert window.btn_next.text() == "Next"
    finally:
        qapp.removeEventFilter(manager)
        if window is not None:
            window.close()
            window.deleteLater()
        qapp.processEvents()
        if old_manager is None:
            del qapp._openbench_language_manager
        else:
            qapp._openbench_language_manager = old_manager
            qapp.installEventFilter(old_manager)


def test_sidebar_stays_aligned_with_nav_under_theme(qapp):
    from importlib.resources import files

    from PySide6.QtWidgets import QSplitter

    from openbench.gui.main_window import MainWindow

    old_stylesheet = qapp.styleSheet()
    window = None
    try:
        qapp.setStyleSheet((files("openbench.gui") / "styles" / "theme.qss").read_text(encoding="utf-8"))
        window = MainWindow()
        window.resize(1600, 900)
        window.show()
        qapp.processEvents()

        splitter = window.findChild(QSplitter)
        assert splitter is not None
        sidebar = splitter.widget(0)
        assert sidebar.width() == window.nav_list.width() == 220

        splitter.setSizes([320, 1280])
        qapp.processEvents()
        assert sidebar.width() == window.nav_list.width()
        assert sidebar.width() > 220
    finally:
        if window is not None:
            window.close()
            window.deleteLater()
        qapp.setStyleSheet(old_stylesheet)
        qapp.processEvents()


def test_scan_summary_and_folder_counts_switch_languages(qapp):
    from PySide6.QtWidgets import QLabel

    from openbench.gui.dialogs.scan_confirm import ScanConfirmDialog

    manager = LanguageManager(persist=False)
    manager.language = CHINESE
    qapp._openbench_language_manager = manager
    dialog = ScanConfirmDialog([("Case", "/tmp", "")], ["Model"], "", "", None)
    preview = QLabel("Candidate folders · Station 3", dialog)
    manager.apply(dialog)
    summary = next(label for label in dialog.findChildren(QLabel) if "<b>1</b>" in label.text())
    assert "未检查变量" in summary.text() and "Found" not in summary.text()
    assert preview.text() == "候选数据集目录数 · Station 3"
    manager.language = ENGLISH
    manager.apply(dialog)
    assert "Variables not inspected" in summary.text()
    assert preview.text() == "Candidate folders · Station 3"
    dialog.close()


def test_automatic_worker_limit_and_standalone_are_localized(qapp):
    from PySide6.QtWidgets import QSpinBox

    manager = LanguageManager(persist=False)
    control = QSpinBox()
    control.setSpecialValueText("Auto")
    manager.language = CHINESE
    manager.apply(control)
    assert control.specialValueText() == "自动"
    assert translate_text("Standalone HTML", CHINESE) == "单文件 HTML"
    manager.language = ENGLISH
    manager.apply(control)
    assert control.specialValueText() == "Auto"
