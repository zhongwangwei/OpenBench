"""Keep the routing source chosen in the scan dialog through YAML export and reload."""

import io
import json
from contextlib import redirect_stdout

import pytest
import yaml

from openbench.config.loader import _build_simulation
from tests.test_cama_scan import _write_output
from tests.test_colm_routing_preview import _routing_case


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("choice", ["run_hist_cama_", "run_hist_unitcat_", "Standalone CaMa-Flood"])
def test_select_routing_source(tmp_path, request, monkeypatch, remote, choice):
    pytest.importorskip("PySide6")
    request.getfixturevalue("qapp")
    from openbench.gui.config_manager import ConfigManager
    from openbench.gui.controller import WizardController
    from openbench.gui.dialogs.scan_confirm import ScanConfirmDialog
    from openbench.gui.pages import page_sim_data as page

    root = tmp_path / "experiment"
    root.mkdir()
    _routing_case(root, "unitcat", land=True)
    _routing_case(root, "cama")
    _write_output(root, "nc" if remote else "bin")
    (root / "restart2001010100.nc").unlink()
    if remote:

        def run_locally(ssh_manager, script, **kwargs):
            with redirect_stdout(io.StringIO()) as output:
                exec(compile(script, "<remote-scan-script>", "exec"), {})
            return json.loads(output.getvalue())

        monkeypatch.setattr("openbench.gui.remote_python.run_remote_python_json", run_locally)
        monkeypatch.setattr(page, "_scan_local_cases", lambda path: page.scan_simulation_cases_remote(None, path))

    warnings = []
    monkeypatch.setattr(page.QMessageBox, "warning", lambda _, title, message: warnings.append(message))
    monkeypatch.setattr(page.QMessageBox, "critical", lambda _, title, message: pytest.fail(message))
    monkeypatch.setattr(page.QMessageBox, "information", lambda *_: None)

    def confirm(dialog):
        (combo,) = dialog._model_combos
        from PySide6.QtWidgets import QPlainTextEdit

        preview = dialog.findChild(QPlainTextEdit).toPlainText()
        assert preview.count("0.25° · Day") == (3 if remote else 2)
        dialog.accept()
        assert len(warnings) == 1 and not dialog.result()
        warnings.clear()
        titles = [combo.itemText(i) for i in range(combo.count())]
        assert any("CoLM-CaMa-Flood" in name for name in titles)
        combo.setCurrentIndex(next(i for i, title in enumerate(titles) if choice in title))
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(ScanConfirmDialog, "exec", confirm)
    controller = WizardController()
    controller._config["evaluation_items"] = {"Streamflow": True}
    controller._config["general"].update(syear=2000, eyear=2001)
    widget = page.PageSimData(controller)
    widget._root_input.setText(str(root))
    widget._do_scan_flow()
    manager = ConfigManager()
    native = choice.startswith("Standalone")
    for _ in range(2):
        widget.save_to_config()
        cfg = yaml.safe_load(manager.generate_config_yaml(controller.config))
        (entry,) = _build_simulation(cfg["simulation"]).values()
        assert entry.model == ("CaMa-Flood" if native else "CoLM")
        expected = ("o_outflw" if remote else "outflw") if native else choice
        assert entry.variables["Streamflow"].get("prefix", entry.prefix) == expected
        assert "routing_choices" not in str(cfg)
        widget._validate_data()
        assert not warnings
        controller._config = manager.unified_to_gui_config(cfg)
        widget.load_from_config()


def test_only_coupled_distinct_preview(tmp_path, request):
    pytest.importorskip("PySide6")
    request.getfixturevalue("qapp")
    from openbench.gui.pages import page_sim_data as page

    _routing_case(tmp_path, "cama")
    cases, metadata = page._scan_local_cases(str(tmp_path))
    label = cases[0][0]
    assert "CoLM-CaMa-Flood" in page._scan_summary({label: metadata[label]["model"]}, metadata, [], None, "en")
    assert not metadata[label].get("cama_format")
