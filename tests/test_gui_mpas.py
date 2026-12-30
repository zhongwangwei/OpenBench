"""Native MPAS stream descriptions must survive GUI preview, save and import."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import yaml

from tests.conftest import require_qt_widgets

require_qt_widgets()
from openbench.config.adapter import simulation_file_layout  # noqa: E402
from openbench.config.loader import _build_simulation  # noqa: E402
from openbench.data import sim_scanner  # noqa: E402
from openbench.gui.config_manager import ConfigManager  # noqa: E402
from openbench.gui.controller import WizardController  # noqa: E402
from openbench.gui.pages import page_sim_data  # noqa: E402


@pytest.mark.parametrize("remote", [False, True])
def test_mpas_scan_roundtrip(qapp, tmp_path, monkeypatch, remote):
    streams = {"diag": {"tim_res": "6Hour", "prefix": "diag.", "data_groupby": "Day"}}
    streams["riverlake"] = {"prefix": "case_hist_unitcat_", "tim_res": "Day", "data_groupby": "Month"}
    mpas = {"mesh_file": "china120.init.nc", "land_only": True, "signed_udrunoff": True}
    overrides = {"Sensible_Heat": {"stream": "diag", "varname": "Sensible_Heat", "varunit": "W m-2"}}
    case = sim_scanner.SimulationCase(
        label="coupled",
        root_dir=tmp_path,
        model="MPAS_CoLM",
        depth=0,
        data_type="grid",
        mpas=mpas,
        streams=streams,
        provenance={"riverlake_grid": "0.25°"},
        variable_overrides=overrides,
        variables=["Sensible_Heat"],
    )
    if remote:
        _, metadata = page_sim_data._rehydrate_simulation_cases({"cases": [asdict(case)]})
    else:
        monkeypatch.setattr(sim_scanner, "scan_simulation_roots", lambda *a, **kw: SimpleNamespace(cases=[case]))
        _, metadata = page_sim_data._scan_local_cases(str(tmp_path))
    meta = metadata["coupled"]
    assert meta["mpas"] == mpas
    assert meta["streams"] == streams
    label = "River & Lake Routing (native grid 0.25°)"
    assert label in page_sim_data._scan_summary({"coupled": case.model}, metadata, [], None, "en")
    controller = WizardController()
    controller._config["evaluation_items"] = {"Sensible_Heat": True}
    page = page_sim_data.PageSimData(controller)
    page._add_case_row(
        "coupled",
        str(tmp_path),
        "",
        checked=True,
        model_name=case.model,
        variable_overrides=meta["variable_overrides"],
        scan_metadata=meta,
    )
    assert label in [widget.text() for widget in page.findChildren(page_sim_data.QLabel)]
    assert "Sensible_Heat" in page._get_available_variables()
    manager = ConfigManager()
    for _ in range(2):
        page.save_to_config()
        cfg = yaml.safe_load(manager.generate_config_yaml(controller.config))
        entry = _build_simulation(cfg["simulation"])["coupled"]
        assert "riverlake_grid" not in cfg["simulation"]["coupled"]
        assert entry.model == case.model
        assert entry.mpas == mpas and entry.streams == streams
        assert entry.variables == overrides
        assert simulation_file_layout(entry, None, "Sensible_Heat")["tim_res"] == "6Hour"
        controller._config = manager.unified_to_gui_config(cfg)
        page.load_from_config()


def test_native_model_is_fixed_only_for_mpas_row(qapp):
    from openbench.gui.dialogs.scan_confirm import ScanConfirmDialog

    dialog = ScanConfirmDialog(
        [("coupled", "/sim/coupled", ""), ("ordinary", "/sim/ordinary", "")],
        ["CoLM2024"],
        "",
        "",
        2,
        case_models={"coupled": "MPAS_CoLM", "ordinary": "CoLM2024"},
        fixed_cases={"coupled"},
    )
    native, ordinary = dialog._model_combos
    assert not native.isEnabled() and native.currentData() == "MPAS_CoLM"
    assert ordinary.isEnabled() and ordinary.findData("MPAS_CoLM") == -1
