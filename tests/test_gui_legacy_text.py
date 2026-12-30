"""Legacy GUI definitions must survive export or fail before a lossy write."""

import os
from types import SimpleNamespace

import pytest
import yaml

from openbench.config.user_settings import get_user_settings_path
from openbench.gui.config_manager import ConfigManager
from tests.conftest import require_qt_widgets
from tests.test_unicode_paths import project_dir as project_dir


def _legacy_config(path):
    return {
        "general": {"basename": "测试", "basedir": str(path.parent)},
        "evaluation_items": {"Sensible_Heat": True},
        "metrics": {"bias": True},
        "ref_data": {"general": {"Sensible_Heat_ref_source": "Ref"}},
        "sim_data": {"general": {"Sensible_Heat_sim_source": "A"}, "def_nml": {"A": str(path)}},
    }


@pytest.mark.parametrize("encoding", ["cp936", "utf-8-sig", "utf-8"])
def test_legacy_yaml_round_trips_through_preview_and_export(project_dir, encoding):
    manager = ConfigManager()
    src = project_dir / "定义.yaml"
    general = {"model": "CoLM2024", "root_dir": "D:/模型/模拟", "tim_res": "Month"}
    src.write_text(yaml.safe_dump({"general": general}, allow_unicode=True), encoding=encoding)
    config = _legacy_config(src)
    exported = yaml.safe_load(manager.generate_config_yaml(config))
    assert exported["simulation"]["A"] == {**general, "model": "CoLM"}
    assert manager.validate(config) == []
    assert manager.load_from_yaml(str(src))["general"] == general
    data, model = project_dir / "data.yaml", project_dir / "model.yaml"
    manager._copy_namelist_filtered(str(src), str(data), [], str(project_dir))
    manager._copy_model_definition(str(src), str(model), [])
    for target in (data, model):
        assert yaml.safe_load(target.read_text(encoding="utf-8"))["general"]["tim_res"] == "Month"


@pytest.mark.parametrize("raw", [b"\xff", b"\xef\xbb\xbf# \xd6\xd0", b"general: [", b"[]", b"general: 1"])
def test_unreadable_definition_cannot_replace_previous_export(project_dir, raw):
    src = project_dir / "legacy.yaml"
    src.write_bytes(raw)
    manager = ConfigManager()
    config = _legacy_config(src)
    target = project_dir / "openbench.yaml"
    target.write_text("previous", encoding="utf-8")
    with pytest.raises(ValueError, match="legacy.yaml"):
        manager.export_all(config, str(project_dir))
    assert target.read_text(encoding="utf-8") == "previous"
    assert any("legacy.yaml" in error for error in manager.validate(config))


def test_invalid_settings_do_not_change_reference_root_or_start_scan(tmp_path, monkeypatch):
    require_qt_widgets()
    from openbench.gui.pages.page_ref_data import PageRefData

    settings = get_user_settings_path()
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_bytes(b"bad: [")
    changes, messages, buttons = [], [], []
    page = SimpleNamespace(
        _preview_busy=False,
        controller=None,
        data_root_input=SimpleNamespace(text=lambda: str(tmp_path), setText=changes.append),
        btn_scan=SimpleNamespace(setEnabled=buttons.append),
        _confirm_local_root=lambda p: p,
    )
    monkeypatch.setenv("OPENBENCH_REF_ROOT", "/old/reference")
    monkeypatch.setattr("openbench.gui.path_utils.remote_exec_context", lambda *_: {})
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.warning", lambda *a: messages.append(a[-1]))
    PageRefData._scan_data_root(page)
    assert settings.read_bytes() == b"bad: ["
    assert os.environ["OPENBENCH_REF_ROOT"] == "/old/reference"
    assert buttons == [False, True] and not changes
    assert messages and "settings.yaml" in messages[0]


@pytest.mark.parametrize("name", ["../escape", "CON", "a?b", "x."])
def test_preview_rejects_invalid_name_before_resolving_output(tmp_path, monkeypatch, name):
    require_qt_widgets()
    from openbench.gui.pages.page_preview import PagePreview

    cfg = _legacy_config(tmp_path / "unused.yaml")
    cfg["general"]["basename"] = name
    cfg["sim_data"]["source_configs"] = {"A": {"general": {"model": "CoLM2024", "root_dir": "/sim"}}}
    messages = []
    page = SimpleNamespace(
        controller=SimpleNamespace(config=cfg, get_output_dir=lambda: pytest.fail("unsafe output")),
        config_manager=ConfigManager(),
    )
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.warning", lambda *a: messages.append(a[-1]))
    assert PagePreview._export_and_run_once(page) is False
    assert messages and "project name" in messages[0].lower()


def test_missing_general_fails_clearly_or_loads_relative_definition(tmp_path, monkeypatch):
    manager = ConfigManager()
    config = _legacy_config(tmp_path / "ignored.yaml")
    config["sim_data"]["source_configs"] = {"A": {"general": None}}
    config["sim_data"]["def_nml"] = {}
    assert any("missing configuration" in error for error in manager.validate(config))
    with pytest.raises(ValueError, match="missing configuration"):
        manager.generate_config_yaml(config)
    root = tmp_path / "install"
    src = root / "nml-yaml" / "case.yaml"
    src.parent.mkdir(parents=True)
    src.write_text("general: {model: CoLM2024, root_dir: /sim}", encoding="utf-8")
    config["sim_data"]["def_nml"] = {"A": "nml-Fortran/case.nml"}
    monkeypatch.chdir(tmp_path)
    assert not manager.validate(config, openbench_root=str(root))
    files = manager.export_all(config, str(tmp_path / "out"), openbench_root=str(root))
    assert manager.load_from_yaml(files["config"])["simulation"]["A"]["root_dir"] == "/sim"


def test_preview_displays_no_yaml_or_output_for_invalid_name(tmp_path):
    require_qt_widgets()
    from openbench.gui.pages.page_preview import PagePreview

    outputs, previews = [], []
    page = SimpleNamespace(
        controller=SimpleNamespace(
            config={"general": {"basename": "../escape"}}, get_output_dir=lambda: pytest.fail("unsafe output")
        ),
        config_preview=SimpleNamespace(set_content=previews.append),
        output_dir_label=SimpleNamespace(setText=outputs.append),
    )
    PagePreview.load_from_config(page)
    assert outputs == previews == [""]
