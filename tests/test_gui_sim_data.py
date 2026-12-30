import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conftest import require_qt_widgets

require_qt_widgets()

from openbench.gui.pages import page_sim_data  # noqa: E402
from tests.gui_fakes import FakeLineEdit as _Text  # noqa: E402


def test_gui_sim_scan_helpers_find_nc4_history_dir(tmp_path: Path):
    case_dir = tmp_path / "CaseA"
    history = case_dir / "history"
    history.mkdir(parents=True)
    (history / "hist_2000.nc4").write_text("placeholder")

    assert page_sim_data._find_nc_dir(str(case_dir)) == str(history)
    assert page_sim_data._detect_prefix(str(case_dir)) == "hist_"


def test_remote_sim_scan_cancel_uses_threading_event(qapp, monkeypatch):
    from openbench.gui.pages import page_sim_data
    from tests.gui_fakes import FakeButton

    class RemoteStorage:
        pass

    class FakeSignal:
        def __init__(self):
            self._slot = None

        def connect(self, slot):
            self._slot = slot

        def emit(self):
            self._slot()

    class FakeProgress:
        def __init__(self, *_args, **_kwargs):
            self.canceled = FakeSignal()

        def setWindowTitle(self, *_args):
            pass

        def setWindowModality(self, *_args):
            pass

        def setMinimumDuration(self, *_args):
            pass

        def show(self):
            self.canceled.emit()

        def wasCanceled(self):
            raise AssertionError("worker cancel check must not read QWidget state")

        def close(self):
            pass

        def deleteLater(self):
            pass

    ssh = SimpleNamespace(is_connected=True)
    controller = SimpleNamespace(storage=RemoteStorage(), remote_settings=lambda: {})
    page = SimpleNamespace(
        controller=controller,
        _root_input=_Text("/remote/sim"),
        _scan_btn=FakeButton(),
        _scan_in_progress=False,
        _clear_cases=lambda: None,
    )
    page._do_scan_flow = lambda: page_sim_data.PageSimData._do_scan_flow(page)

    def fake_scan(*_args, should_abort=None, **_kwargs):
        assert should_abort is not None and should_abort() is True
        return [], {}

    monkeypatch.setattr("openbench.remote.storage.RemoteStorage", RemoteStorage)
    monkeypatch.setattr(page_sim_data, "get_remote_ssh_manager", lambda _controller: ssh)
    monkeypatch.setattr(page_sim_data, "_remote_is_dir", lambda *_args: True)
    monkeypatch.setattr(page_sim_data, "QProgressDialog", FakeProgress)
    monkeypatch.setattr(page_sim_data, "scan_simulation_cases_remote", fake_scan)
    monkeypatch.setattr(page_sim_data.QApplication, "setOverrideCursor", lambda *_args: None)
    monkeypatch.setattr(page_sim_data.QApplication, "restoreOverrideCursor", lambda: None)

    page_sim_data.PageSimData._do_scan(page)

    assert page._scan_in_progress is False
    assert page._scan_btn.enabled is True


def test_remote_sim_scan_keeps_results_when_progress_close_emits_cancel(qapp, monkeypatch):
    from openbench.gui.dialogs import scan_confirm
    from openbench.remote.storage import RemoteStorage

    class Signal:
        def connect(self, slot):
            self.slot = slot

        def emit(self):
            self.slot()

    class Progress:
        def __init__(self, *_args):
            self.canceled = Signal()

        def setWindowTitle(self, *_args):
            pass

        def setWindowModality(self, *_args):
            pass

        def setMinimumDuration(self, *_args):
            pass

        def show(self):
            pass

        def close(self):
            self.canceled.emit()

        def deleteLater(self):
            pass

    class Dialog:
        register_button = SimpleNamespace(clicked=SimpleNamespace(connect=lambda *_args: None))

        def __init__(self, **_kwargs):
            pass

        def exec(self):
            return True

        def get_results(self):
            return [{"label": "CLM5", "nc_dir": "/remote/sim/CLM5", "prefix": "hist_", "model": "CLM5"}]

    added = []
    page = SimpleNamespace(
        controller=SimpleNamespace(storage=RemoteStorage("/remote", object()), remote_settings=lambda: {}),
        _root_input=_Text("/remote/sim"),
        _clear_cases=lambda: None,
        _registry_model_names=lambda: ["CLM5"],
        _compute_variable_overrides=lambda *_args: {},
        _add_case_row=lambda *args, **kwargs: added.append((args, kwargs)),
        _settings_group=SimpleNamespace(setVisible=lambda *_args: None),
        _on_selection_changed=lambda: None,
    )
    monkeypatch.setattr(page_sim_data, "get_remote_ssh_manager", lambda _controller: SimpleNamespace(is_connected=True))
    monkeypatch.setattr(page_sim_data, "_remote_is_dir", lambda *_args: True)
    monkeypatch.setattr(page_sim_data, "QProgressDialog", Progress)
    monkeypatch.setattr(
        page_sim_data,
        "scan_simulation_cases_remote",
        lambda *_args, **_kwargs: (
            [("CLM5", "/remote/sim/CLM5", "hist_")],
            {"CLM5": {"model": "CLM5", "variables": ["Runoff"]}},
        ),
    )
    monkeypatch.setattr(scan_confirm, "ScanConfirmDialog", Dialog)
    monkeypatch.setattr(page_sim_data.QApplication, "setOverrideCursor", lambda *_args: None)
    monkeypatch.setattr(page_sim_data.QApplication, "restoreOverrideCursor", lambda: None)

    page_sim_data.PageSimData._do_scan_flow(page)

    assert added and added[0][0][:3] == ("CLM5", "/remote/sim/CLM5", "hist_")


def test_remote_sim_scan_helpers_quote_paths_and_find_nc4():
    commands = []

    class FakeSSH:
        def execute(self, command, timeout=30):
            commands.append(command)
            if "test -d" in command:
                return "dir\n", "", 0
            if "history" in command:
                return "/remote/project/Case A/history/hist_2000.nc4\n", "", 0
            return "", "", 1

    ssh = FakeSSH()
    case_dir = "/remote/project/Case A"

    assert page_sim_data._remote_find_nc_dir(ssh, case_dir) == f"{case_dir}/history"
    assert page_sim_data._remote_detect_prefix(ssh, case_dir) == "hist_"
    assert any(shlex.quote(f"{case_dir}/history") in command for command in commands)


def test_remote_scan_includes_root_and_nested_directories():
    commands = []

    class FakeSSH:
        def execute(self, command, timeout=30):
            commands.append(command)
            return "/remote/Simulation\n/remote/Simulation/LSMs/CLM5\n", "", 0

    found = page_sim_data._remote_list_dirs(FakeSSH(), "/remote/Simulation")

    assert found == ["/remote/Simulation", "/remote/Simulation/LSMs/CLM5"]
    assert "-mindepth 0 -maxdepth 5" in commands[0]


def test_remote_sim_scan_rehydrates_scanner_metadata_and_fulllist(monkeypatch):
    captured = {}

    def fake_remote_json(ssh_manager, script, *, python_path="", conda_env="", timeout=60, should_abort=None):
        captured.update(
            {
                "script": script,
                "python_path": python_path,
                "conda_env": conda_env,
                "timeout": timeout,
                "should_abort": should_abort,
            }
        )
        return {
            "cases": [
                {
                    "label": "StationCase",
                    "root_dir": "/remote/sim/StationCase",
                    "source_root": "/remote/sim",
                    "model": "CoLM2024",
                    "prefix": "",
                    "suffix": "",
                    "files": [],
                    "variables": ["Latent_Heat"],
                    "variable_overrides": {},
                    "data_type": "stn",
                    "grid_res": None,
                    "tim_res": "Day",
                    "data_groupby": "Single",
                    "fulllist": "/home/alice/.openbench/sim_station_lists/abc/StationCase/StationCase_stations.csv",
                    "station_layout": "nested_multi",
                }
            ]
        }

    monkeypatch.setattr("openbench.gui.remote_python.run_remote_python_json", fake_remote_json)

    discovered, metadata = page_sim_data.scan_simulation_cases_remote(
        object(),
        "/remote/sim",
        python_path="/remote/conda/env/bin/python",
        conda_env="ob",
        openbench_source_path="~/OpenBench",
        should_abort=lambda: False,
    )

    assert discovered == [("StationCase", "/remote/sim/StationCase", "")]
    assert metadata["StationCase"]["model"] == "CoLM"
    assert metadata["StationCase"]["data_type"] == "stn"
    assert metadata["StationCase"]["tim_res"] == "Day"
    assert metadata["StationCase"]["data_groupby"] == "Single"
    assert metadata["StationCase"]["fulllist"].endswith("StationCase_stations.csv")
    assert "stations = []" in captured["script"]
    assert 'model_name="auto", quick=True' in captured["script"]
    assert "materialize_station_cases" in captured["script"]
    assert "num_workers=1" in captured["script"]
    assert "expanduser" in captured["script"]
    assert captured["python_path"] == "/remote/conda/env/bin/python"
    assert captured["conda_env"] == "ob"
    assert captured["timeout"] == 900


def _execute_remote_preview(_ssh, script, **kwargs):
    import io
    import json
    from contextlib import redirect_stdout

    with redirect_stdout(io.StringIO()) as output:
        exec(compile(script, "<remote-simulation-preview>", "exec"), {})
    return json.loads(output.getvalue())


@pytest.mark.parametrize("missing", ["openbench.data.sim_scanner", "netCDF4"])
def test_remote_sim_scan_falls_back_only_when_scanner_is_absent(tmp_path, monkeypatch, missing):
    import builtins

    original_import = builtins.__import__

    def unavailable(name, *args, **kwargs):
        if name == "openbench.data.sim_scanner":
            raise ModuleNotFoundError(f"No module named {missing}", name=missing)
        return original_import(name, *args, **kwargs)

    def remote(*args, **kwargs):
        with monkeypatch.context() as m:
            m.setattr(builtins, "__import__", unavailable)
            return _execute_remote_preview(*args, **kwargs)

    monkeypatch.setattr("openbench.gui.remote_python.run_remote_python_json", remote)
    if missing == "openbench.data.sim_scanner":
        _, meta = page_sim_data.scan_simulation_cases_remote(object(), str(tmp_path))
        assert meta["__scan__"]["filename_only"]
    else:
        with pytest.raises(ModuleNotFoundError, match=missing):
            page_sim_data.scan_simulation_cases_remote(object(), str(tmp_path))


def test_remote_preview_keeps_distinct_posix_cases_on_windows(monkeypatch):
    from pathlib import PureWindowsPath

    monkeypatch.setattr(page_sim_data, "Path", PureWindowsPath)
    monkeypatch.setattr(
        "openbench.gui.remote_python.run_remote_python_json",
        lambda *_args, **_kwargs: {
            "diagnostics": {"root": "/sim"},
            "directories": {"/sim/CoLM": ["q_2020.nc"], "/sim/colm": ["q_2021.nc"]},
        },
    )
    cases, metadata = page_sim_data.scan_simulation_cases_remote(object(), "/sim")
    assert cases == [("CoLM", "/sim/CoLM", "q_"), ("colm", "/sim/colm", "q_")]
    assert metadata["CoLM"]["years"] == [2020, 2020]
    assert metadata["colm"]["years"] == [2021, 2021]


def test_remote_legacy_preview_never_invokes_full_scanner(tmp_path, monkeypatch):
    from openbench.data import sim_scanner

    def legacy_scan(roots, model_name="auto"):
        pytest.fail("A scanner without quick mode must never be called")

    def forbidden(*args, **kwargs):
        pytest.fail("Legacy preview must use filenames only")

    root = tmp_path / "simulation's outputs"
    history = root / "CLM5" / "history"
    history.mkdir(parents=True)
    (history / "hist_200101.nc").touch()
    (history / "hist_200212.NC4").touch()
    (root / "restart").mkdir()
    (root / "restart" / "restart_2001.nc").touch()
    monkeypatch.setattr("openbench.gui.remote_python.run_remote_python_json", _execute_remote_preview)
    monkeypatch.setattr(sim_scanner, "scan_simulation_roots", legacy_scan)
    monkeypatch.setattr(sim_scanner, "materialize_station_cases", forbidden)
    monkeypatch.setattr("netCDF4.Dataset", forbidden)
    monkeypatch.setattr("xarray.open_dataset", forbidden)
    cases, meta = page_sim_data.scan_simulation_cases_remote(object(), str(root))
    assert cases == [("CLM5", history.as_posix(), "hist_")]
    assert meta["__scan__"]["filename_only"]
    assert meta["CLM5"]["years"] == [2001, 2002]
    assert meta["CLM5"]["data_groupby"] == "Month"
    assert not meta["CLM5"]["station_layout"]
    assert not meta["CLM5"]["variables"]
    summary = page_sim_data._scan_summary({"CLM5": "CLM5"}, meta, ["Latent_Heat"], None, "en")
    assert "Only filenames" in summary and "Unknown  Latent_Heat" in summary
    assert "Missing" not in summary


def test_remote_legacy_preview_caps_large_directories(tmp_path, monkeypatch):
    from openbench.data import sim_scanner

    monkeypatch.setattr("openbench.gui.remote_python.run_remote_python_json", _execute_remote_preview)
    monkeypatch.delattr(sim_scanner, "scan_simulation_roots")
    monkeypatch.setattr(page_sim_data, "_REMOTE_PREVIEW_FILES", 3)
    for year in range(2000, 2006):
        (tmp_path / f"data_{year}.nc").touch()
    cases, meta = page_sim_data.scan_simulation_cases_remote(object(), str(tmp_path))
    assert len(cases) == 1 and len(meta[cases[0][0]]["files"]) == 3
    assert meta["__scan__"]["truncated"]
    assert "Preview limit reached" in page_sim_data._scan_summary({}, meta, [], None, "en")


def test_legacy_preview_groups_date_folders_and_preserves_duplicate_case_labels():
    cases = page_sim_data._filename_preview_cases(
        "/sim",
        {
            "/sim/a/CLM5/2000": ["hist.nc"],
            "/sim/a/CLM5/2001": ["hist.nc"],
            "/sim/b/CLM5/history": ["hist_2002.nc"],
        },
    )
    assert len(cases) == 2
    assert cases[0]["label"] == "CLM5" and cases[1]["label"] != "CLM5"
    assert cases[0]["root_dir"] == "/sim/a/CLM5"
    assert cases[0]["years"] == [2000, 2001]
    assert cases[0]["data_groupby"] == "Year"
    assert cases[0]["prefix"] == "hist"


def test_remote_quick_scanner_is_used_when_supported(tmp_path, monkeypatch):
    from openbench.data import sim_scanner

    calls = []

    def modern_scan(roots, model_name, *, quick=False):
        calls.append((roots, model_name, quick))
        case = sim_scanner.SimulationCase(label="Model", root_dir=tmp_path, model="CLM5", depth=0, variables=["LE"])
        return sim_scanner.SimulationScanResult(roots=[tmp_path], cases=[case])

    monkeypatch.setattr("openbench.gui.remote_python.run_remote_python_json", _execute_remote_preview)
    monkeypatch.setattr(sim_scanner, "scan_simulation_roots", modern_scan)
    cases, meta = page_sim_data.scan_simulation_cases_remote(object(), str(tmp_path))
    assert calls == [([str(tmp_path)], "auto", True)]
    assert cases == [("Model", str(tmp_path), "")]
    assert meta["Model"]["variables"] == ["LE"]
    assert not meta["__scan__"].get("filename_only")


def test_filename_only_dialog_does_not_report_zero_variables(qapp):
    from PySide6.QtWidgets import QLabel

    from openbench.gui.dialogs.scan_confirm import ScanConfirmDialog

    dialog = ScanConfirmDialog([("CLM5", "/sim/CLM5", "")], ["CLM5"], "", "", None)
    text = " ".join(label.text() for label in dialog.findChildren(QLabel))
    assert "NC variables" not in text
    assert "None" not in text
    dialog.close()


def test_remote_station_materialization_uses_project_output_dir(monkeypatch):
    captured = {}

    def fake_remote_json(_ssh, script, **_kwargs):
        captured["script"] = script
        return {"cases": []}

    monkeypatch.setattr("openbench.gui.remote_python.run_remote_python_json", fake_remote_json)

    page_sim_data.scan_simulation_cases_remote(
        object(),
        "/remote/sim",
        output_dir="/remote/project/output/MyCase",
        stations=[dict(label="Case", nc_dir="/remote/sim/Case", model="M", station_layout="flat")],
    )

    assert 'station_output_dir = Path("/remote/project/output/MyCase")' in captured["script"]
    assert 'Path.home() / ".openbench" / "sim_station_lists"' not in captured["script"]


def test_local_station_scan_materializes_into_project_output(monkeypatch, tmp_path: Path):
    calls = []
    case = SimpleNamespace(
        label="StationCase",
        root_dir=tmp_path / "StationCase",
        prefix="",
        suffix="",
        variable_overrides={},
        model="CoLM2024",
        variables=["Latent_Heat"],
        data_type="stn",
        grid_res=None,
        tim_res="Day",
        data_groupby="Single",
        fulllist=None,
        station_layout="nested_multi",
        source_root=tmp_path,
    )
    case.root_dir.mkdir()

    def fake_scan(roots, model_name="auto", *, quick=False):
        assert quick is True
        assert roots == [str(tmp_path)]
        assert model_name == "auto"
        return SimpleNamespace(cases=[case])

    def fake_materialize(result, output_dir, num_workers=4):
        calls.append((result, Path(output_dir), num_workers))
        result.cases[0].fulllist = Path(output_dir) / "StationCase" / "StationCase_stations.csv"

    monkeypatch.setattr("openbench.data.sim_scanner.scan_simulation_roots", fake_scan)
    monkeypatch.setattr("openbench.data.sim_scanner.materialize_station_cases", fake_materialize)

    _discovered, metadata = page_sim_data._scan_local_cases(str(tmp_path))
    assert not calls
    assert not metadata["StationCase"]["fulllist"]
    metadata = page_sim_data._prepare_local_stations(
        [dict(label=case.label, nc_dir=str(case.root_dir), model=case.model, station_layout=case.station_layout)],
        str(tmp_path / "output" / "RunA"),
    )

    assert len(calls) == 1
    assert [c.label for c in calls[0][0].cases] == [case.label]
    assert calls[0][1:] == (tmp_path / "output" / "RunA", 1)
    assert metadata["StationCase"]["fulllist"] == str(
        tmp_path / "output" / "RunA" / "StationCase" / "StationCase_stations.csv"
    )


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("partial", [None, "with_csv", "without_csv", "previously_prepared"])
def test_station_confirmation_rejects_partial_lists_before_replacing_rows(qapp, tmp_path, monkeypatch, remote, partial):
    from unittest.mock import Mock

    from openbench.data import sim_scanner
    from openbench.gui.dialogs import scan_confirm
    from openbench.remote.storage import RemoteStorage

    station = tmp_path / "Case"
    station.mkdir()

    def scan(roots, model_name, *, quick):
        assert quick
        case = sim_scanner.SimulationCase(
            label="Case", root_dir=station, model="CoLM", depth=1, data_type="stn", station_layout="flat"
        )
        if partial == "previously_prepared":
            case.station_dropped_sites = ["missing_site"]
            case.fulllist = tmp_path / "partial.csv"
        return sim_scanner.SimulationScanResult(roots=[tmp_path], cases=[case])

    def prepare(result, output_dir, *, num_workers):
        (case,) = result.cases
        if partial != "without_csv":
            case.fulllist = Path(output_dir) / "stations.csv"
        if partial:
            case.station_dropped_sites = ["missing_site"]
            case.unresolved = ["station_partial"]

    ssh = SimpleNamespace(is_connected=True)
    page = SimpleNamespace(
        controller=SimpleNamespace(
            storage=RemoteStorage("/remote", ssh) if remote else object(),
            config={},
            get_output_dir=lambda: str(tmp_path),
        ),
        _root_input=_Text(str(tmp_path)),
        _clear_cases=Mock(),
        _add_case_row=Mock(),
        _settings_group=Mock(),
        _on_selection_changed=Mock(),
    )
    dialog = Mock()
    dialog.exec.return_value = True
    dialog.get_results.return_value = [dict(label="Case", nc_dir=str(station), prefix="", model="CoLM", checked=True)]
    monkeypatch.setattr(scan_confirm, "ScanConfirmDialog", lambda **kwargs: dialog)
    monkeypatch.setattr(page_sim_data.PageSimData, "_registry_model_names", lambda _: ["CoLM"])
    monkeypatch.setattr(page_sim_data, "QProgressDialog", Mock())
    monkeypatch.setattr(page_sim_data, "get_remote_ssh_manager", lambda _: ssh)
    monkeypatch.setattr(page_sim_data, "_remote_is_dir", lambda *_: True)
    monkeypatch.setattr("openbench.gui.remote_python.run_remote_python_json", _execute_remote_preview)
    monkeypatch.setattr(sim_scanner, "scan_simulation_roots", scan)
    monkeypatch.setattr(sim_scanner, "materialize_station_cases", prepare)
    monkeypatch.setattr(page_sim_data.QMessageBox, "question", lambda *_: page_sim_data.QMessageBox.Yes)
    critical = Mock()
    monkeypatch.setattr(page_sim_data.QMessageBox, "critical", critical)

    page_sim_data.PageSimData._do_scan_flow(page)

    if partial:
        critical.assert_called_once()
        assert "Case" in critical.call_args.args[2] and "missing_site" in critical.call_args.args[2]
        page._clear_cases.assert_not_called()
        page._add_case_row.assert_not_called()
        page._on_selection_changed.assert_not_called()
    else:
        critical.assert_not_called()
        page._clear_cases.assert_called_once()
        page._add_case_row.assert_called_once()
        assert page._add_case_row.call_args.kwargs["scan_metadata"]["fulllist"] == str(tmp_path / "stations.csv")


@pytest.mark.parametrize("csv_path", ["", "partial.csv"])
@pytest.mark.parametrize("scanned", [True, False])
def test_station_selection_cannot_advance_after_loading_partial_or_unprepared_cases(monkeypatch, csv_path, scanned):
    case = dict(label="Case", model="CoLM", data_type="stn", fulllist=csv_path)
    if scanned:
        case["station_layout"] = "flat"
    if csv_path:
        case["station_dropped_sites"] = ["missing_site"]
    warnings = []
    monkeypatch.setattr(page_sim_data.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    page = SimpleNamespace(get_selected_cases=lambda: [case])
    assert not page_sim_data.PageSimData.validate(page)
    assert ("missing_site" if csv_path else "fulllist is missing") in warnings[0]


def test_remote_sim_scan_does_not_import_from_workspace(monkeypatch):
    captured = {}

    def fake_remote_json(_ssh, script, **_kwargs):
        captured["script"] = script
        return {"cases": [], "diagnostics": {"root": "/remote/sim"}}

    monkeypatch.setattr("openbench.gui.remote_python.run_remote_python_json", fake_remote_json)

    _discovered, metadata = page_sim_data.scan_simulation_cases_remote(
        object(),
        "/remote/sim",
        openbench_path="/stale/OpenBench",
    )

    assert "/stale/OpenBench" not in captured["script"]
    assert metadata["__scan__"]["root"] == "/remote/sim"


def test_remote_model_match_uses_case_label_and_leaves_unknown_blank():
    models = ["LEM2", "CLM5", "CoLM2024"]

    assert page_sim_data._model_from_case_label("CLM5", models) == "CLM5"
    assert page_sim_data._model_from_case_label("UnknownCase", models) == ""


def test_remote_rehydrate_does_not_use_local_registry_for_blank_model(monkeypatch):
    import openbench.data.sim_scanner as sim_scanner

    calls = []

    def fake_resolve(model_name, root, nc_dir, label, variables):
        calls.append((model_name, root, nc_dir, label, variables))
        return "VariableModel", "variables", None

    monkeypatch.setattr(sim_scanner, "_resolve_model", fake_resolve)

    discovered, metadata = page_sim_data._rehydrate_simulation_cases(
        {
            "cases": [
                {
                    "label": "CaseA",
                    "root_dir": "/remote/sim/CaseA",
                    "source_root": "/remote/sim",
                    "model": "UNRESOLVED",
                    "variables": ["Runoff", "Latent_Heat"],
                }
            ]
        }
    )

    assert discovered == [("CaseA", "/remote/sim/CaseA", "")]
    assert metadata["CaseA"]["model"] == ""
    assert calls == []


def test_remote_rehydrate_keeps_unresolved_model_blank(monkeypatch):
    import openbench.data.sim_scanner as sim_scanner

    monkeypatch.setattr(
        sim_scanner,
        "_resolve_model",
        lambda *_args: ("UNRESOLVED", "unresolved", "model"),
    )

    _discovered, metadata = page_sim_data._rehydrate_simulation_cases(
        {
            "cases": [
                {
                    "label": "CaseA",
                    "root_dir": "/remote/sim/CaseA",
                    "source_root": "/remote/sim",
                    "model": "",
                    "variables": ["unknown"],
                }
            ]
        }
    )

    assert metadata["CaseA"]["model"] == ""


class _Controller:
    def __init__(self):
        self.config = {
            "evaluation_items": {"Runoff": True},
            "sim_data": {
                "general": {"legacy": "keep", "Runoff_sim_source": ["CaseA"]},
                "def_nml": {"CaseA": "/old/def.yaml"},
                "source_configs": {
                    "CaseA": {
                        "general": {"fulllist": "/sim/list.csv", "legacy_general": "keep"},
                        "variables": {"Runoff": {"varname": "q"}},
                    }
                },
            },
        }
        self.updated = None

    def update_section(self, name, value):
        self.updated = (name, value)


def test_save_to_config_preserves_simulation_source_metadata():
    controller = _Controller()
    page = SimpleNamespace(
        controller=controller,
        get_selected_cases=lambda: [{"label": "CaseA", "model": "CoLM2024", "nc_dir": "/sim", "prefix": "hist_"}],
        _prefix_input=_Text(""),
        _data_type_combo=_Text("stn"),
        _grid_res_input=_Text("0.5"),
        _tim_res_combo=_Text("Day"),
        _data_groupby_combo=_Text("Single"),
        _suffix_input=_Text(".nc"),
        _root_input=_Text("/root"),
        _get_available_variables=lambda: set(),
    )

    page_sim_data.PageSimData.save_to_config(page)

    assert controller.updated[0] == "sim_data"
    saved = controller.updated[1]
    assert saved["general"]["legacy"] == "keep"
    assert saved["def_nml"] == {"CaseA": "/old/def.yaml"}
    assert saved["source_configs"]["CaseA"]["general"]["fulllist"] == "/sim/list.csv"
    assert saved["source_configs"]["CaseA"]["general"]["legacy_general"] == "keep"
    assert saved["source_configs"]["CaseA"]["variables"] == {"Total_Runoff": {"varname": "q"}}


def test_remote_sim_helpers_expand_tilde_paths():
    """'~/Simulation' typed in the root field must reach the remote shell as
    "$HOME"/Simulation, not a shlex-quoted literal tilde."""
    commands = []

    class FakeSSH:
        def execute(self, command, timeout=30):
            commands.append(command)
            return "", "", 1

    page_sim_data._remote_is_dir(FakeSSH(), "~/Simulation")

    assert commands
    assert '"$HOME"/Simulation' in commands[0]
    assert "'~/" not in commands[0]


def test_local_gui_sim_scan_runs_off_gui_thread(qapp, monkeypatch, tmp_path):
    from PySide6.QtCore import QThread

    ran_on_gui_thread = []

    def fake_scan(root):
        assert root == str(tmp_path)
        ran_on_gui_thread.append(QThread.currentThread() == qapp.thread())
        return [], {}

    monkeypatch.setattr(page_sim_data, "_scan_local_cases", fake_scan)
    monkeypatch.setattr(page_sim_data.QMessageBox, "information", lambda *args: None)
    page = SimpleNamespace(
        controller=SimpleNamespace(storage=object(), get_output_dir=lambda: str(tmp_path / "output" / "RunA")),
        _root_input=_Text(str(tmp_path)),
        _clear_cases=lambda: None,
    )

    page_sim_data.PageSimData._do_scan_flow(page)

    assert ran_on_gui_thread == [False]


def test_remote_sim_scan_helpers_find_uppercase_nc4():
    class FakeSSH:
        def execute(self, command, timeout=30):
            if "test -d" in command:
                return "dir\n", "", 0
            if "history" in command:
                return "/remote/Case/history/HIST_2000.NC4\n", "", 0
            return "", "", 0

    assert page_sim_data._remote_find_nc_dir(FakeSSH(), "/remote/Case") == "/remote/Case/history"
    assert page_sim_data._remote_detect_prefix(FakeSSH(), "/remote/Case") == "HIST_"


def test_remote_sim_scan_helpers_raise_find_errors():
    class FakeSSH:
        def execute(self, command, timeout=30):
            return "", "permission denied", 1

    try:
        page_sim_data._remote_list_nc_files(FakeSSH(), "/remote/private")
    except RuntimeError as exc:
        assert "permission denied" in str(exc)
    else:
        raise AssertionError("expected remote find failure to raise")


def test_validate_data_requires_local_netcdf_files(monkeypatch, tmp_path):
    warnings = []
    monkeypatch.setattr(page_sim_data.QMessageBox, "warning", lambda *args: warnings.append(args))
    page = SimpleNamespace(
        controller=SimpleNamespace(storage=object()),
        get_selected_cases=lambda: [{"label": "CaseA", "nc_dir": str(tmp_path), "model": "CoLM2024"}],
    )

    page_sim_data.PageSimData._validate_data(page)

    assert "no NetCDF files found" in warnings[0][2]


def test_validate_data_requires_configured_file_pattern(monkeypatch, tmp_path):
    (tmp_path / "other.nc").touch()
    warnings = []
    infos = []
    monkeypatch.setattr(page_sim_data.QMessageBox, "warning", lambda *args: warnings.append(args))
    monkeypatch.setattr(page_sim_data.QMessageBox, "information", lambda *args: infos.append(args))
    page = SimpleNamespace(
        controller=SimpleNamespace(storage=object(), config={"general": {"syear": 2001, "eyear": 2001}}),
        get_selected_cases=lambda: [
            {
                "label": "CaseA",
                "nc_dir": str(tmp_path),
                "model": "CoLM2024",
                "prefix": "missing_",
                "suffix": ".nc",
                "data_groupby": "Year",
            }
        ],
    )

    page_sim_data.PageSimData._validate_data(page)

    assert not infos
    assert warnings
    assert "No files found matching pattern" in warnings[0][2]
    assert "missing_*.nc" in warnings[0][2]


def test_validate_data_checks_each_variable_file_pattern(monkeypatch, tmp_path):
    (tmp_path / "runoff_2001.nc").touch()
    warnings = []
    monkeypatch.setattr(page_sim_data.QMessageBox, "warning", lambda *args: warnings.append(args))
    monkeypatch.setattr(page_sim_data.QMessageBox, "information", lambda *args: None)
    page = SimpleNamespace(
        controller=SimpleNamespace(storage=object(), config={"general": {"syear": 2001, "eyear": 2001}}),
        get_selected_cases=lambda: [
            {
                "label": "CaseA",
                "nc_dir": str(tmp_path),
                "model": "CoLM2024",
                "prefix": "",
                "suffix": "",
                "data_groupby": "Year",
                "variables": {
                    "Runoff": {"prefix": "runoff_", "suffix": ".nc"},
                    "Latent_Heat": {"prefix": "heat_", "suffix": ".nc"},
                },
            }
        ],
    )

    page_sim_data.PageSimData._validate_data(page)

    assert warnings
    assert "CaseA (Latent_Heat)" in warnings[0][2]
    assert "heat_*.nc" in warnings[0][2]


def test_local_station_validation_checks_fulllist_not_case_root(monkeypatch, tmp_path: Path):
    case_root = tmp_path / "StationCase"
    case_root.mkdir()
    fulllist = tmp_path / "output" / "RunA" / "StationCase" / "StationCase_stations.csv"
    fulllist.parent.mkdir(parents=True)
    fulllist.write_text("ID,sim_dir,syear,eyear\nS1,/data/S1,2001,2001\n")
    infos = []

    monkeypatch.setattr(page_sim_data, "_find_nc_dir", lambda *_args: (_ for _ in ()).throw(AssertionError()))
    monkeypatch.setattr(page_sim_data.QMessageBox, "information", lambda *args: infos.append(args))
    monkeypatch.setattr(page_sim_data.QMessageBox, "warning", lambda *_args: None)

    page = SimpleNamespace(
        controller=SimpleNamespace(storage=object(), config={"general": {"syear": 2001, "eyear": 2001}}),
        get_selected_cases=lambda: [
            {
                "label": "StationCase",
                "nc_dir": str(case_root),
                "model": "CoLM2024",
                "data_type": "stn",
                "fulllist": str(fulllist),
            }
        ],
    )

    page_sim_data.PageSimData._validate_data(page)

    assert infos and infos[0][1] == "Validation OK"


def test_local_station_validation_rejects_materialization_error(monkeypatch, tmp_path: Path):
    case_root = tmp_path / "StationCase"
    case_root.mkdir()
    warnings = []
    infos = []

    monkeypatch.setattr(page_sim_data.QMessageBox, "information", lambda *args: infos.append(args))
    monkeypatch.setattr(page_sim_data.QMessageBox, "warning", lambda *args: warnings.append(args))

    page = SimpleNamespace(
        controller=SimpleNamespace(storage=object(), config={"general": {"syear": 2001, "eyear": 2001}}),
        get_selected_cases=lambda: [
            {
                "label": "StationCase",
                "nc_dir": str(case_root),
                "model": "CoLM2024",
                "data_type": "stn",
                "fulllist": str(tmp_path / "missing.csv"),
                "station_materialize_error": "station materialization dropped 1 site(s): bad_site",
            }
        ],
    )

    page_sim_data.PageSimData._validate_data(page)

    assert not infos
    assert warnings
    assert "station materialization dropped 1 site(s): bad_site" in warnings[0][2]


def test_remote_station_validation_checks_fulllist_not_case_root(monkeypatch):
    from openbench.gui.data_validator import ValidationCheck
    from openbench.remote.storage import RemoteStorage

    calls = []
    infos = []

    class SSH:
        is_connected = True

    class FakeRemoteValidator:
        def __init__(self, ssh_manager):
            self.ssh_manager = ssh_manager

        def check_file_exists(self, path):
            calls.append(path)
            return ValidationCheck("file_exists", True, f"File exists: {path}")

    monkeypatch.setattr(page_sim_data, "get_remote_ssh_manager", lambda _controller: SSH())
    monkeypatch.setattr(page_sim_data, "_remote_find_nc_dir", lambda *_args: (_ for _ in ()).throw(AssertionError()))
    monkeypatch.setattr("openbench.gui.data_validator.RemoteNetCDFValidator", FakeRemoteValidator)
    monkeypatch.setattr(page_sim_data.QMessageBox, "information", lambda *args: infos.append(args))
    monkeypatch.setattr(page_sim_data.QMessageBox, "warning", lambda *args: None)

    page = SimpleNamespace(
        controller=SimpleNamespace(
            storage=RemoteStorage("/remote/project", object()),
            config={"general": {"syear": 2001, "eyear": 2001}},
            remote_settings=lambda: {"openbench_path": "/remote/openbench"},
        ),
        get_selected_cases=lambda: [
            {
                "label": "StationCase",
                "nc_dir": "/remote/sim/StationCase",
                "model": "CoLM2024",
                "data_type": "stn",
                "fulllist": "/remote/home/.openbench/sim_station_lists/StationCase.csv",
            }
        ],
    )

    page_sim_data.PageSimData._validate_data(page)

    assert calls == ["/remote/home/.openbench/sim_station_lists/StationCase.csv"]
    assert infos and infos[0][1] == "Validation OK"


def test_remote_grid_validation_lists_each_case_once(monkeypatch):
    from openbench.remote.storage import RemoteStorage

    calls = []
    infos = []
    ssh = SimpleNamespace(is_connected=True)
    monkeypatch.setattr(page_sim_data, "get_remote_ssh_manager", lambda _controller: ssh)
    monkeypatch.setattr(page_sim_data, "_remote_find_nc_dir", lambda *_args: "/remote/sim/CaseA")

    def list_files(*_args):
        calls.append(1)
        return ["/remote/sim/CaseA/runoff_2001.nc", "/remote/sim/CaseA/heat_2001.nc"]

    monkeypatch.setattr(page_sim_data, "_remote_list_nc_files", list_files)
    monkeypatch.setattr(page_sim_data.QMessageBox, "information", lambda *args: infos.append(args))
    monkeypatch.setattr(page_sim_data.QMessageBox, "warning", lambda *_args: None)

    page = SimpleNamespace(
        controller=SimpleNamespace(
            storage=RemoteStorage("/remote", ssh),
            config={"general": {"syear": 2001, "eyear": 2001}},
            remote_settings=lambda: {},
        ),
        get_selected_cases=lambda: [
            {
                "label": "CaseA",
                "nc_dir": "/remote/sim/CaseA",
                "model": "CoLM2024",
                "data_type": "grid",
                "data_groupby": "Year",
                "variables": {
                    "Runoff": {"prefix": "runoff_", "suffix": ".nc"},
                    "Latent_Heat": {"prefix": "heat_", "suffix": ".nc"},
                },
            }
        ],
    )

    page_sim_data.PageSimData._validate_data(page)

    assert calls == [1]
    assert infos and infos[0][1] == "Validation OK"


def test_remote_station_validation_rejects_partial_materialization(monkeypatch):
    from openbench.remote.storage import RemoteStorage

    warnings = []
    infos = []
    payload = {
        "cases": [
            {
                "label": "StationCase",
                "root_dir": "/remote/sim/StationCase",
                "model": "CoLM2024",
                "data_type": "stn",
                "fulllist": "/remote/home/.openbench/sim_station_lists/StationCase.csv",
                "station_layout": "nested_multi",
                "station_dropped_sites": ["bad_a", "bad_b"],
                "unresolved": ["station_partial"],
            }
        ]
    }
    _discovered, metadata = page_sim_data._rehydrate_simulation_cases(payload)

    class SSH:
        is_connected = True

    class FakeRemoteValidator:
        def __init__(self, ssh_manager):
            self.ssh_manager = ssh_manager

        def check_file_exists(self, path):
            raise AssertionError("partial station must fail before fulllist existence check")

    monkeypatch.setattr(page_sim_data, "get_remote_ssh_manager", lambda _controller: SSH())
    monkeypatch.setattr("openbench.gui.data_validator.RemoteNetCDFValidator", FakeRemoteValidator)
    monkeypatch.setattr(page_sim_data.QMessageBox, "information", lambda *args: infos.append(args))
    monkeypatch.setattr(page_sim_data.QMessageBox, "warning", lambda *args: warnings.append(args))

    page = SimpleNamespace(
        controller=SimpleNamespace(
            storage=RemoteStorage("/remote/project", object()),
            config={"general": {"syear": 2001, "eyear": 2001}},
            remote_settings=lambda: {},
        ),
        get_selected_cases=lambda: [
            {
                "label": "StationCase",
                "nc_dir": "/remote/sim/StationCase",
                "model": "CoLM2024",
                "data_type": "stn",
                "fulllist": metadata["StationCase"]["fulllist"],
                "station_materialize_error": metadata["StationCase"]["station_materialize_error"],
            }
        ],
    )

    page_sim_data.PageSimData._validate_data(page)

    assert not infos
    assert warnings
    assert "dropped 2 site(s): bad_a, bad_b" in warnings[0][2]


def test_save_to_config_only_assigns_variables_to_supporting_cases(monkeypatch):
    controller = _Controller()
    controller.config["evaluation_items"] = {"Runoff": True, "Latent_Heat": True}
    monkeypatch.setattr(
        page_sim_data,
        "_get_model_variables",
        lambda model: ["Runoff"] if model == "RunoffModel" else [],
    )
    page = SimpleNamespace(
        controller=controller,
        get_selected_cases=lambda: [
            {"label": "RunoffCase", "model": "RunoffModel", "nc_dir": "/sim/r", "prefix": "", "variables": {}},
            {
                "label": "ManualHeatCase",
                "model": "UnknownModel",
                "nc_dir": "/sim/h",
                "prefix": "",
                "variables": {"Latent_Heat": {"varname": "lh"}},
            },
        ],
        _prefix_input=_Text(""),
        _data_type_combo=_Text("grid"),
        _grid_res_input=_Text("0.5"),
        _tim_res_combo=_Text("Month"),
        _data_groupby_combo=_Text("Year"),
        _suffix_input=_Text(".nc"),
        _root_input=_Text("/sim"),
    )

    page_sim_data.PageSimData.save_to_config(page)

    general = controller.updated[1]["general"]
    assert general["Total_Runoff_sim_source"] == ["RunoffCase"]
    assert general["Latent_Heat_sim_source"] == ["ManualHeatCase"]


def test_remote_save_blocks_on_stale_registry_context(monkeypatch):
    controller = _Controller()
    controller.is_remote_mode = lambda: True
    controller.config["evaluation_items"] = {"Runoff": True}
    controller.config["sim_data"] = {"general": {"Runoff_sim_source": ["CaseA"]}}
    controller.ssh_manager = SimpleNamespace(
        is_connected=True,
        get_active_target_identity=lambda: ("direct", "alice", "login", 22),
    )
    errors = []

    page = SimpleNamespace(
        controller=controller,
        get_selected_cases=lambda: [
            {"label": "CaseA", "model": "RemoteModel", "nc_dir": "/remote/sim", "prefix": "", "variables": {}}
        ],
        _prefix_input=_Text(""),
        _data_type_combo=_Text("grid"),
        _grid_res_input=_Text("0.5"),
        _tim_res_combo=_Text("Month"),
        _data_groupby_combo=_Text("Year"),
        _suffix_input=_Text(".nc"),
        _root_input=_Text("/remote/sim"),
    )

    def stale_registry(self):
        raise RuntimeError("Remote registry target or execution context changed; refresh the controller registry")

    monkeypatch.setattr(page_sim_data.PageSimData, "_registry", stale_registry)
    monkeypatch.setattr(page_sim_data.QMessageBox, "critical", lambda *args: errors.append(args))

    page_sim_data.PageSimData.save_to_config(page)

    assert controller.updated is None
    assert errors and errors[0][1] == "Remote Registry Error"


def test_remote_save_preserves_sources_only_when_registry_is_offline(monkeypatch):
    controller = _Controller()
    controller.is_remote_mode = lambda: True
    controller.config["evaluation_items"] = {"Runoff": True}
    controller.config["sim_data"] = {"general": {"Runoff_sim_source": ["CaseA"]}}

    page = SimpleNamespace(
        controller=controller,
        get_selected_cases=lambda: [
            {"label": "CaseA", "model": "RemoteModel", "nc_dir": "/remote/sim", "prefix": "", "variables": {}}
        ],
        _prefix_input=_Text(""),
        _data_type_combo=_Text("grid"),
        _grid_res_input=_Text("0.5"),
        _tim_res_combo=_Text("Month"),
        _data_groupby_combo=_Text("Year"),
        _suffix_input=_Text(".nc"),
        _root_input=_Text("/remote/sim"),
    )

    monkeypatch.setattr(page_sim_data.PageSimData, "_registry", lambda self: (_ for _ in ()).throw(ValueError("boom")))

    page_sim_data.PageSimData.save_to_config(page)

    assert controller.updated[1]["general"]["Total_Runoff_sim_source"] == ["CaseA"]


def test_remote_registry_identity_failure_is_not_classified_as_offline():
    def fail_identity():
        raise RuntimeError("identity probe failed")

    controller = SimpleNamespace(
        ssh_manager=SimpleNamespace(is_connected=True, get_active_target_identity=fail_identity)
    )

    assert page_sim_data._remote_registry_is_offline(controller) is False


def test_simulation_case_uses_readable_card_layout(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QFormLayout, QGroupBox, QSizePolicy

    from openbench.gui.controller import WizardController
    from openbench.gui.pages.page_sim_data import PageSimData

    page = PageSimData(WizardController())
    page._model_names = ["CLM5"]
    path = r"G:\Cases_for_openbench\Simulation\LSMs\CLM5"
    page._add_case_row(
        "CLM5",
        path,
        "prefix_",
        model_name="CLM5",
        suffix=".nc",
        scan_metadata={"data_type": "grid", "tim_res": "Month", "grid_res": 1.8947},
    )

    scan_group = next(group for group in page.findChildren(QGroupBox) if group.title() == "Scan for Cases")
    case = page._cases[0]

    assert PageSimData.CONTENT_EXPAND is True
    assert scan_group.layout().fieldGrowthPolicy() == QFormLayout.AllNonFixedFieldsGrow
    assert page._case_scroll.minimumHeight() >= 220
    assert page._case_layout.alignment() & Qt.AlignTop
    assert case["path_input"].text() == path
    assert case["path_input"].isReadOnly()
    assert case["path_input"].sizePolicy().horizontalPolicy() == QSizePolicy.Expanding
    assert case["status_label"].text() == "Model: CLM5"
    assert case["model_combo"].isHidden()
    assert case["pattern_widget"].isHidden()


def test_simulation_case_model_picker_updates_hidden_state(qapp, monkeypatch):
    from openbench.gui.controller import WizardController
    from openbench.gui.pages.page_sim_data import PageSimData

    page = PageSimData(WizardController())
    page._model_names = ["CLM5", "CoLM"]
    page._add_case_row(
        "CaseA",
        "/sim/CaseA",
        "hist_",
        model_name="CLM5",
        scan_metadata={"data_type": "grid", "tim_res": "Month", "grid_res": 1.0},
    )
    case = page._cases[0]

    monkeypatch.setattr(
        page_sim_data.QInputDialog,
        "getItem",
        lambda *args: ("CoLM", True),
    )

    page._choose_case_model(case)

    assert case["model_combo"].currentData() == "CoLM"
    assert case["status_label"].text() == "Model: CoLM"
    assert page.get_selected_cases()[0]["model"] == "CoLM"


def test_remote_saved_model_survives_registry_disconnect(qapp):
    from types import SimpleNamespace

    from openbench.gui.controller import WizardController
    from openbench.remote.storage import RemoteStorage

    controller = WizardController()
    controller.storage = RemoteStorage("/remote/project", SimpleNamespace())
    controller.ssh_manager = None
    controller._config["evaluation_items"] = {"Runoff": True}
    controller._config["sim_data"] = {
        "general": {"Runoff_sim_source": ["CaseA"]},
        "_scanned_cases": [
            {
                "label": "CaseA",
                "nc_dir": "/remote/sim/CaseA",
                "prefix": "hist_",
                "checked": True,
                "model": "RemoteOnly",
            }
        ],
    }
    page = page_sim_data.PageSimData(controller)

    page.load_from_config()

    assert page._cases[0]["model_combo"].currentData() == "RemoteOnly"
    page._model_names = ["RemoteOnly"]  # registry was available before the connection dropped
    page.save_to_config()
    assert controller.config["sim_data"]["_scanned_cases"][0]["model"] == "RemoteOnly"
    assert controller.config["sim_data"]["source_configs"]["CaseA"]["general"]["model_namelist"] == "RemoteOnly"
    assert controller.config["sim_data"]["general"]["Total_Runoff_sim_source"] == ["CaseA"]


@pytest.mark.parametrize(
    "old,canonical",
    [
        ("Runoff", "Total_Runoff"),
        ("Transpiration", "Canopy_Transpiration"),
        ("Canopy_Interception", "Canopy_Evaporation"),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("availability", ["local", "remote", "override"])
def test_save_water_alias_sources_preserve_native_fields(monkeypatch, old, canonical, reverse, availability):
    selected, available = (canonical, old) if reverse else (old, canonical)
    controller = _Controller()
    controller.config = {"evaluation_items": {selected: True}, "sim_data": {"custom": "keep"}}
    native = {"varname": old, "prefix": "native_", "suffix": "_daily", "sub_dir": f"Water/{old}"}
    case = {"label": "CaseA", "model": "Custom", "nc_dir": f"/sim/{old}", "prefix": "", "variables": {}}
    if availability == "override":
        case["variables"] = {available: native}
    elif availability == "remote":
        controller.is_remote_mode = lambda: True
        monkeypatch.setattr(
            page_sim_data.PageSimData,
            "_registry",
            lambda self: SimpleNamespace(get_model=lambda model: SimpleNamespace(variables={available: native})),
        )
    else:
        monkeypatch.setattr(page_sim_data, "_get_model_variables", lambda model: [available])
    page = SimpleNamespace(
        controller=controller,
        get_selected_cases=lambda: [case],
        _prefix_input=_Text(""),
        _data_type_combo=_Text("grid"),
        _grid_res_input=_Text("0.5"),
        _tim_res_combo=_Text("Month"),
        _data_groupby_combo=_Text("Year"),
        _suffix_input=_Text(".nc"),
        _root_input=_Text("/sim"),
    )
    page_sim_data.PageSimData.save_to_config(page)
    saved = controller.updated[1]
    assert saved["general"] == {f"{canonical}_sim_source": ["CaseA"]}
    assert saved["custom"] == "keep"
    assert saved["source_configs"]["CaseA"]["general"]["root_dir"] == f"/sim/{old}"
    if availability == "override":
        assert saved["source_configs"]["CaseA"]["variables"] == {canonical: native}


@pytest.mark.parametrize("limited", [True, False])
def test_remote_legacy_preview_keeps_readable_folders_on_permission_error(tmp_path, monkeypatch, limited):
    import os

    from openbench.data import sim_scanner

    monkeypatch.setattr("openbench.gui.remote_python.run_remote_python_json", _execute_remote_preview)
    monkeypatch.delattr(sim_scanner, "scan_simulation_roots")
    blocked = tmp_path / "A"
    blocked.mkdir()
    history = tmp_path / "B" / "history"
    history.mkdir(parents=True)
    (history / "run_2001.nc").touch()
    if limited:
        monkeypatch.setattr(page_sim_data, "_REMOTE_PREVIEW_FILES", 1)
        (history / "run_2002.nc").touch()
    original = os.scandir

    def scandir(path):
        if path == blocked:
            raise PermissionError("denied")
        return original(path)

    monkeypatch.setattr(os, "scandir", scandir)
    cases, meta = page_sim_data.scan_simulation_cases_remote(object(), str(tmp_path))
    assert [case[0] for case in cases] == ["B"]
    assert meta["__scan__"]["truncated"]
    for language, inaccessible, cap in [
        ("en", "unreadable", "Preview limit reached"),
        ("zh_CN", "无法读取", "已达到预览上限"),
    ]:
        summary = page_sim_data._scan_summary({}, meta, [], None, language)
        assert inaccessible in summary
        assert (cap in summary) == limited


def test_cli_station_case_can_use_variable_lists_without_duplicate_validation(monkeypatch, tmp_path):
    from openbench.gui.data_validator import LocalNetCDFValidator

    case = dict(
        label="Case",
        model="CoLM",
        data_type="stn",
        variables={"Latent_Heat": {"fulllist": "station.csv"}, "Sensible_Heat": {"fulllist": "station.csv"}},
    )
    config = {"evaluation_items": {"Latent_Heat": True, "Sensible_Heat": True}}
    controller = SimpleNamespace(config=config, storage=object())
    page = SimpleNamespace(controller=controller, get_selected_cases=lambda: [case])
    calls = []
    warnings = []
    monkeypatch.setattr(
        LocalNetCDFValidator, "check_file_exists", lambda self, path: calls.append(path) or SimpleNamespace(passed=True)
    )
    monkeypatch.setattr(page_sim_data.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    monkeypatch.setattr(page_sim_data.QMessageBox, "information", lambda *_: None)
    assert page_sim_data.PageSimData.validate(page)
    page_sim_data.PageSimData._validate_data(page)
    assert calls == ["station.csv"] and not warnings
    del case["variables"]["Sensible_Heat"]
    assert not page_sim_data.PageSimData.validate(page)
    assert "fulllist is missing" in warnings[-1]


@pytest.mark.parametrize("boundary", ["directories", "entries"])
def test_legacy_remote_preview_bounds_directory_and_entry_visits(monkeypatch, tmp_path, boundary):
    import os
    from contextlib import nullcontext
    from itertools import repeat

    from openbench.data import sim_scanner

    monkeypatch.setattr("openbench.gui.remote_python.run_remote_python_json", _execute_remote_preview)
    monkeypatch.delattr(sim_scanner, "scan_simulation_roots")
    root = tmp_path / "cases"
    root.mkdir()
    visited = []
    original = os.scandir

    def listing(folder):
        if not isinstance(folder, Path) or not folder.is_relative_to(root):
            return original(folder)
        visited.append(folder)
        if folder != root:
            return nullcontext(())
        if boundary == "entries":
            return nullcontext(repeat(SimpleNamespace(name=".hidden"), 16385))
        children = (
            SimpleNamespace(name=f"case{i}", path=str(root / f"case{i}"), is_dir=lambda **_: True) for i in range(513)
        )
        return nullcontext(children)

    monkeypatch.setattr(os, "scandir", listing)
    cases, meta = page_sim_data.scan_simulation_cases_remote(object(), str(root))
    assert not cases and meta["__scan__"]["limit_reached"]
    assert len(visited) == (512 if boundary == "directories" else 1)


def test_station_validation_translates_cli_missing_list(qapp, monkeypatch):
    case = dict(label="Case", model="CoLM", data_type="stn")
    page = SimpleNamespace(get_selected_cases=lambda: [case])
    warnings = []
    monkeypatch.setattr(page_sim_data, "get_language_manager", lambda: SimpleNamespace(language="zh_CN"))
    monkeypatch.setattr(
        page_sim_data.QMessageBox, "warning", lambda _page, title, message: warnings.append((title, message))
    )
    assert not page_sim_data.PageSimData.validate(page)
    assert warnings[0][0] == "准备站点数据" and "缺少站点清单" in warnings[0][1]
