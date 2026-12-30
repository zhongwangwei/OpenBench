import pytest

from tests.conftest import require_qt_widgets

require_qt_widgets()

from openbench.gui.controller import WizardController  # noqa: E402
from openbench.gui.pages.page_general import PageGeneral, QMessageBox  # noqa: E402


@pytest.fixture
def project_page(qapp, monkeypatch, tmp_path):
    controller = WizardController()
    page = PageGeneral(controller)
    page.basedir_input.set_path(str(tmp_path / "评估结果"))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, message: warnings.append(message))
    monkeypatch.setattr(QMessageBox, "information", lambda *_args: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, _title, message: pytest.fail(message))
    monkeypatch.setattr(controller, "sync_namelists", lambda: None)
    return page, warnings


@pytest.mark.parametrize("name", ["珠江流域_试验-1.0", "cafe\u0301", "नदी"])
def test_confirm_unicode_project(project_page, tmp_path, name):
    page, warnings = project_page
    page.basename_input.setText(name)
    page._on_confirm_project()
    assert not warnings
    assert page.validate()
    for subdir in ("sim", "ref"):
        assert (tmp_path / "评估结果" / name / "nml" / subdir).is_dir()


@pytest.mark.parametrize(
    "name", [".", "..", "../试验", r"..\试验", "试 验", "试验?", "试验 ", "a*b", "试验.", "CON", "lpt9.txt", "COM¹"]
)
def test_reject_unsafe_project_name(project_page, tmp_path, name):
    page, warnings = project_page
    page.basename_input.setText(name)
    page._on_confirm_project()
    assert warnings
    assert not (tmp_path / "评估结果").exists()
