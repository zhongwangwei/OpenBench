"""Regression checks for inexpensive GUI discovery and confirmation."""

from types import SimpleNamespace

import pytest

from tests.conftest import require_qt_widgets

require_qt_widgets()

from PySide6.QtCore import QThread  # noqa: E402
from PySide6.QtWidgets import QCheckBox, QLabel, QLineEdit, QMessageBox  # noqa: E402

from openbench.data.registry import scanner  # noqa: E402
from openbench.gui.pages import _scan_worker, page_ref_data, page_sim_data  # noqa: E402


@pytest.mark.parametrize("accept", [False, True])
def test_reference_browse_confirms_nested_path_without_writing_settings(qapp, tmp_path, monkeypatch, accept):
    from openbench.data import path_guidance

    nested = tmp_path / "Grid" / "LowRes"
    nested.mkdir(parents=True)
    page = page_ref_data.PageRefData.__new__(page_ref_data.PageRefData)
    page.controller = SimpleNamespace(is_remote_mode=lambda: False)
    page.data_root_input = QLineEdit("old")
    page.root_preview = QLabel()
    page.root_preview.hide()
    calls = []

    def preview(path):
        calls.append((path, QThread.currentThread() == qapp.thread()))
        return {"Grid/LowRes": 0}

    monkeypatch.setattr(path_guidance, "reference_overview", preview)
    monkeypatch.setattr(page_ref_data, "browse_directory", lambda *_: str(nested))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes if accept else QMessageBox.Cancel)
    monkeypatch.setattr("openbench.config.user_settings.remember_reference_root", lambda *_: pytest.fail("saved"))
    monkeypatch.setattr(scanner, "scan_reference_directory", lambda *_: pytest.fail("implicit scan"))
    page._browse_data_root()
    assert page.data_root_input.text() == (str(tmp_path) if accept else "old")
    assert calls == ([(tmp_path, False)] if accept else [])
    if accept:
        assert "Grid/LowRes 0" in page.root_preview.text()
    page.root_preview.close()


def _reference_page(monkeypatch, registry, config):
    from PySide6.QtWidgets import QVBoxLayout

    from openbench.gui.pages import page_ref_data

    page = page_ref_data.PageRefData.__new__(page_ref_data.PageRefData)
    page.controller = SimpleNamespace(config=config, is_remote_mode=lambda: False)
    page._registry = lambda: registry
    page._var_advanced_fields = {}
    page._var_combos = {}
    page._source_configs = {}
    page.var_layout = QVBoxLayout()
    page.zenodo_auto = QCheckBox()
    page._available_registry_names = set()
    from openbench.gui.localization import LanguageManager

    manager = LanguageManager(persist=False)
    monkeypatch.setattr(page_ref_data, "get_language_manager", lambda: manager)
    return page


def test_gui_reference_preview_matches_cli_without_filtering_or_opening_files(qapp, tmp_path, monkeypatch):
    from openbench.cli.init_cmd import _format_reference_choice
    from openbench.data import path_guidance
    from openbench.data.registry.schema import ReferenceDataset, VariableMapping

    var = "Latent_Heat"
    config = {"general": {"syear": 2000, "eyear": 2001}, "evaluation_items": {var: True}}
    refs = []
    expected = ["Local", "Partial", "Partial + Zenodo", "Zenodo", "Unavailable", "Unknown"]
    catalog = {}
    for index, status in enumerate(expected):
        name = "Product" + str(index)
        folder = tmp_path / name
        folder.mkdir()
        if status == "Local" or "Partial" in status:
            (folder / "le_2000.nc").touch()
        if status == "Local":
            (folder / "le_2001.nc4").touch()
        if status == "Unknown":
            (folder / "nested").mkdir()
        if "Zenodo" in status:
            catalog[name] = SimpleNamespace(variables={var: {"concept": "example"}})
        mapping = VariableMapping(varname="le", varunit="W/m2", prefix="le_")
        refs.append(
            ReferenceDataset(
                name, "", "Energy", "grid", "Month", "Year", 0, [1990, 2020], {var: mapping}, root_dir=str(folder)
            )
        )
    registry = SimpleNamespace(references_for_variable=lambda _: refs)
    page = _reference_page(monkeypatch, registry, config)
    monkeypatch.setattr("openbench.config.loader.load_zenodo_catalog", lambda: catalog)
    monkeypatch.setattr("netCDF4.Dataset", lambda *a, **k: pytest.fail("opened a NetCDF"))
    monkeypatch.setattr("xarray.open_dataset", lambda *a, **k: pytest.fail("opened a NetCDF"))
    for status, ref in zip(expected, refs):
        assert f"[{status}]" in _format_reference_choice(ref, var, years=(2000, 2001), cache={}, catalog=catalog)
    original = path_guidance._preview_files

    def preview(directory):
        assert QThread.currentThread() != qapp.thread()
        return original(directory)

    monkeypatch.setattr(path_guidance, "_preview_files", preview)
    page._rebuild_variable_groups()
    combo = page._var_combos[var]
    assert combo.count() == len(refs) + 1
    for index, status in enumerate(expected, 1):
        assert combo.itemData(index) == refs[index - 1].name
        assert f"[{status}]" in combo.itemText(index)
    assert not page.zenodo_auto.isChecked()
    assert "_reference_zenodo" not in config
    combo.blockSignals(True)
    combo.setCurrentIndex(2)
    combo.blockSignals(False)
    manager = page_ref_data.get_language_manager()
    manager.language = "zh_CN"
    manager.apply(combo)
    assert "[本地]" in combo.itemText(1) and combo.currentData() == refs[1].name
    manager.language = "en"
    manager.apply(combo)
    assert "[Local]" in combo.itemText(1) and combo.currentData() == refs[1].name
    config["general"]["eyear"] = 2000
    page._rebuild_variable_groups()
    assert "[Local]" in page._var_combos[var].itemText(2)


def test_reference_preview_respects_override_and_keeps_group_selection(qapp, tmp_path, monkeypatch):
    from openbench.data.registry.schema import ReferenceDataset, VariableMapping

    var = "Precipitation"
    refs = {}
    for res in ("LowRes", "MidRes"):
        name = f"Example_{res}"
        refs[name] = ReferenceDataset(
            name,
            "",
            "Water",
            "grid",
            "Day",
            "Year",
            0,
            [2000, 2001],
            {var: VariableMapping(varname="p", varunit="mm", prefix="p_", sub_dir=res)},
            root_dir=str(tmp_path / "catalog"),
        )
    config = {
        "general": {"syear": 2000, "eyear": 2001},
        "evaluation_items": {var: True},
        "ref_data": {
            "general": {"data_root": str(tmp_path), f"{var}_ref_source": "Example_LowRes"},
            "_data_root_explicit": True,
            "_scan_root": str(tmp_path / "ignored"),
            "source_configs": {f"{var}::Example_LowRes": {"prefix": "custom_", "_explicit_override": True}},
        },
    }
    (tmp_path / "LowRes").mkdir()
    for year in (2000, 2001):
        (tmp_path / "LowRes" / f"custom_{year}.nc").touch()
    registry = SimpleNamespace(references_for_variable=lambda _: list(refs.values()), get_reference=refs.get)
    page = _reference_page(monkeypatch, registry, config)
    page._rebuild_variable_groups()
    combo = page._var_combos[var]
    assert "LowRes [Local]" in combo.itemText(1) and "MidRes [Unavailable]" in combo.itemText(1)
    page._select_combo_source(combo, "Example_LowRes")
    assert combo.currentData() == "Example_LowRes"
    assert "[Local]" in combo.currentText()
    assert refs["Example_LowRes"].variables[var].prefix == "p_"
    assert refs["Example_LowRes"].root_dir == str(tmp_path / "catalog")

    selected = config["ref_data"]["source_configs"][f"{var}::Example_LowRes"]
    page._source_configs = {var: {"Example_LowRes": selected}}
    page.save_to_config = lambda: None
    page._var_advanced_fields[var]["prefix"].setText("missing_")
    page._on_advanced_field_edited(var)
    assert combo.currentData() == "Example_LowRes"
    assert "[Unavailable]" in combo.currentText()
    assert "LowRes [Unavailable]" in combo.itemText(1)
    page._pick_resolution = lambda *_: None
    combo.setCurrentIndex(1)
    assert combo.currentData() == "Example_LowRes"
    assert selected["prefix"] == "missing_"


def test_reference_metadata_only_read_for_confirmed_variants(qapp, monkeypatch, tmp_path):
    selected, skipped = [
        scanner.ScannedDataset(name, "LowRes", "Water", "grid", str(tmp_path), {"Runoff": name}) for name in ("A", "B")
    ]
    for name in ("A", "B"):
        (tmp_path / name).mkdir()
    groups = [scanner.DatasetGroup(item.name, {"LowRes": item}) for item in (selected, skipped)]
    inspected = []
    monkeypatch.setattr(scanner, "scan_reference_directory", lambda *args, **kwargs: groups)
    monkeypatch.setattr(scanner, "_inspect_nc_file", lambda path, **kwargs: inspected.append(path) or {"varname": "q"})
    monkeypatch.setattr(scanner, "_detect_data_groupby", lambda _: "Single")
    _scan_worker.FindDatasetsWorker(str(tmp_path)).run()
    assert not inspected
    _scan_worker.enrich_selected_variants([selected], None, None)
    assert inspected == [tmp_path / "A"]
    assert selected.nc_inspections["Runoff"]["varname"] == "q"


def test_simulation_summary_reuses_profile_and_distinguishes_sampled_fields():
    requested = ["Latent_Heat", "Sensible_Heat", "Net_Radiation"]
    lookups = []
    profile = {
        "variables": {
            "Latent_Heat": {"varname": "le"},
            "Sensible_Heat": {"varname": "sh"},
            "Net_Radiation": {"compute": "ds['sw'] - ds['lw']"},
        }
    }
    registry = SimpleNamespace(get_model=lambda name: lookups.append(name) or profile)
    meta = {"years": [2000, 2020], "variables": ["le", "sw", "lw"]}
    summary = page_sim_data._scan_summary(
        {"A": "M", "B": "M"}, {"A": meta, "B": dict(meta, sampled=True)}, requested, registry, "zh_CN"
    )
    assert lookups == ["M"]
    first, second = summary.split("B · M")
    assert "2000–2020" in first and "缺失  Sensible_Heat" in first
    assert "可直接读取  Latent_Heat" in first and "可计算  Net_Radiation" in first
    assert "未知  Sensible_Heat" in second and "缺失" not in second


@pytest.mark.parametrize("accept", [True, False])
def test_station_merge_requires_confirmation_and_excludes_unchecked_cases(qapp, monkeypatch, tmp_path, accept):
    from openbench.gui.dialogs import scan_confirm

    labels = ["Selected", "Unchecked"]
    found = [(label, str(tmp_path / label), "") for label in labels]
    metadata = {label: {"model": "Model", "station_layout": "flat"} for label in labels}
    confirmed = [
        dict(label=label, nc_dir=directory, prefix="", checked=label == "Selected", model="Model")
        for label, directory, _ in found
    ]
    calls = []
    rows = []

    def prepare(stations, output_dir):
        calls.extend(station["label"] for station in stations)
        return {"Selected": {"fulllist": "station.csv"}}

    dialog = SimpleNamespace(
        exec=lambda: True,
        get_results=lambda: confirmed,
        register_button=SimpleNamespace(clicked=SimpleNamespace(connect=lambda *_: None)),
    )
    monkeypatch.setattr(scan_confirm, "ScanConfirmDialog", lambda **_: dialog)
    monkeypatch.setattr(page_sim_data.PageSimData, "_registry_model_names", lambda _: ["Model"])
    monkeypatch.setattr(page_sim_data, "_scan_local_cases", lambda _: (found, metadata))
    monkeypatch.setattr(page_sim_data, "_prepare_local_stations", prepare)
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes if accept else QMessageBox.Cancel)
    page = SimpleNamespace(
        controller=SimpleNamespace(storage=object(), config={}, get_output_dir=lambda: str(tmp_path)),
        _root_input=QLineEdit(str(tmp_path)),
        _clear_cases=lambda: rows.append("cleared"),
        _add_case_row=lambda label, *args, **kwargs: rows.append(label),
        _settings_group=SimpleNamespace(setVisible=lambda *_: None),
        _on_selection_changed=lambda: None,
    )
    page_sim_data.PageSimData._do_scan_flow(page)
    assert calls == (["Selected"] if accept else [])
    assert rows == (["cleared", *labels] if accept else [])
    if accept:
        assert metadata["Selected"]["fulllist"] == "station.csv"
        assert "fulllist" not in metadata["Unchecked"]


@pytest.mark.parametrize("legacy", [False, True])
def test_gui_remote_reference_preview_never_probes_desktop_paths(qapp, monkeypatch, legacy):
    from openbench.data import path_guidance

    monkeypatch.setattr(path_guidance, "reference_statuses", lambda *a, **k: pytest.fail("local lookup"))
    var = "Precipitation"
    ref = SimpleNamespace(name="Rain", data_type="grid", tim_res="Day", grid_res=1.0)
    result = None if legacy else {var: {"Rain": "Partial + Zenodo"}}
    registry = SimpleNamespace(references_for_variable=lambda _: [ref], reference_statuses=lambda *a, **k: result)
    page = _reference_page(monkeypatch, registry, {"evaluation_items": {var: True}})
    page.controller.is_remote_mode = lambda: True
    page.availability_hint = QLabel()
    page._rebuild_variable_groups()
    assert ("[Unknown]" if legacy else "[Partial + Zenodo]") in page._var_combos[var].itemText(1)
    assert ("lacks reference preview" in page.availability_hint.text()) == legacy


@pytest.mark.parametrize("owner", ["reference", "registry"])
@pytest.mark.parametrize("action", ["cancel", "close", "finish", "error", "cancel_choice"])
def test_selected_reference_inspection_guards_scan_and_registration(qapp, monkeypatch, owner, action):
    from PySide6.QtWidgets import QProgressDialog, QPushButton, QWidget

    from openbench.gui.dialogs import data_discovery
    from openbench.gui.pages.page_registry import PageRegistry
    from openbench.gui.widgets import _ssh_worker

    is_ref = owner == "reference"
    cls = page_ref_data.PageRefData if is_ref else PageRegistry
    page = cls.__new__(cls)
    QWidget.__init__(page)
    page.btn_scan = QPushButton("Scan", page)
    page._registry = lambda: SimpleNamespace(list_references=lambda: [])
    page._refresh_registry_after_scan = lambda: None
    page._scan_remote_context = None
    selected = scanner.ScannedDataset("Found", "LowRes", "Water", "grid", "/ref", {"Runoff": "runoff"})
    dlg = SimpleNamespace(exec=lambda: True, get_selected=lambda: [("Found", "LowRes", selected)])
    monkeypatch.setattr(data_discovery, "DataDiscoveryDialog", lambda *_a, **_k: dlg)
    observed = []

    def choose(*_):
        observed.append("choose")
        if action == "cancel_choice":
            page.close()

    page._choose_scanned_nc_variables = choose
    page._start_register_worker = lambda *_: observed.append("register")
    monkeypatch.setattr(QMessageBox, "critical", lambda *_: observed.append("error"))

    def inspect(_fn):
        progress = page.findChild(QProgressDialog)
        observed.append((page.btn_scan.isEnabled(), bool(progress and progress.isModal())))
        if progress:
            (page._scan_data_root if is_ref else page._scan_directory)()
            if action == "cancel":
                progress.canceled.emit()
            elif action == "close":
                page.close()
            elif action == "error":
                raise OSError("unreadable")

    monkeypatch.setattr(_ssh_worker, "call_responsive", inspect)
    callback = page._on_scan_data_root_finished if is_ref else page._on_scan_directory_finished
    callback(([scanner.DatasetGroup("Found", {"LowRes": selected})], []))
    expected = {"finish": ["choose", "register"], "cancel_choice": ["choose"], "error": ["error"]}
    assert observed == [(False, True)] + expected.get(action, [])
    if action != "finish":
        assert page.btn_scan.isEnabled()
    page.close()


def test_reference_empty_scan_preserves_toggle_and_translates_status(qapp, monkeypatch):
    from openbench.gui.localization import LanguageManager
    from tests.test_gui_save_preserves_fields import FakeController

    manager = LanguageManager(persist=False)
    manager.language = "zh_CN"
    qapp._openbench_language_manager = manager
    cls = page_ref_data.PageRefData
    monkeypatch.setattr(cls, "_registry", lambda self: SimpleNamespace(list_references=lambda: []))
    monkeypatch.setattr(cls, "_connect_signals", lambda *_: None)
    monkeypatch.setattr(cls, "_clear_registry_cache", lambda *_: None)
    controller = FakeController({})
    controller.storage = object()
    page = cls(controller)
    page._scan_was_remote = True
    notices = []
    monkeypatch.setattr(QMessageBox, "information", lambda _p, _title, text: notices.append(text))
    page.zenodo_auto.click()
    assert controller.config["_reference_zenodo"] == "auto"
    page._on_scan_data_root_finished(([], []))
    assert page.zenodo_auto.isChecked() and "勾选" not in notices[-1] and "Zenodo" in notices[-1]
    assert "已注册" in page.registry_label.text()
    assert "优先" in page.zenodo_auto.toolTip()
    page.zenodo_auto.click()
    assert "_reference_zenodo" not in controller.config
    page._on_scan_data_root_finished(([], []))
    assert "勾选" in notices[-1]
    controller.config["_reference_zenodo"] = custom = {"Example": {"record_id": 123}}
    page._on_scan_data_root_finished(([], []))
    assert not page.zenodo_auto.isEnabled() and "自定义" in notices[-1]
    assert controller.config["_reference_zenodo"] == custom
    manager.language = "en"
    manager.apply(page)
    assert "Registered datasets" in page.registry_label.text()
    assert "custom Zenodo" in page.zenodo_auto.toolTip()
    page.close()


@pytest.mark.parametrize(("var", "project_key"), [("Precipitation", "Precipitation"), ("Total_Runoff", "Runoff")])
def test_reference_preview_uses_project_download_mapping(qapp, monkeypatch, tmp_path, var, project_key):
    from openbench.data.registry.schema import ReferenceDataset, VariableMapping

    refs = [
        ReferenceDataset(
            name,
            "",
            "Water",
            "grid",
            "Month",
            "Year",
            0,
            [2000, 2001],
            {var: VariableMapping(varname="p", varunit="mm", prefix="p_")},
            root_dir=str(tmp_path / name),
        )
        for name in ("Bundled", "Custom", "Pinned", "Incomplete")
    ]
    registry = SimpleNamespace(references_for_variable=lambda _: refs)
    catalog = {"Bundled": SimpleNamespace(variables={var: {"concept_doi": "10.5281/zenodo.123"}})}
    monkeypatch.setattr("openbench.config.loader.load_zenodo_catalog", lambda: catalog)
    files = {year: {"filename": f"p_{year}.nc", "size": 1, "sha256": "a" * 64} for year in [2000, 2001]}
    custom = {
        "Custom": {"variables": {project_key: {"concept_doi": "10.5281/zenodo.123"}}},
        "Pinned": {"record_id": 123, "years": files},
        "Incomplete": {"record_id": 123, "years": {2000: files[2000]}},
    }
    config = {"general": {"syear": 2000, "eyear": 2001}, "_reference_zenodo": custom}
    page = _reference_page(monkeypatch, registry, config)
    assert page._preview_reference_statuses([var])[var] == {
        "Bundled": "Unavailable",
        "Custom": "Zenodo",
        "Pinned": "Zenodo",
        "Incomplete": "Unavailable",
    }
    (tmp_path / "Incomplete").mkdir()
    (tmp_path / "Incomplete" / "p_2001.nc").touch()
    assert page._preview_reference_statuses([var])[var]["Incomplete"] == "Partial + Zenodo"
    config["_reference_zenodo"] = "auto"
    assert page._preview_reference_statuses([var])[var]["Bundled"] == "Zenodo"


def test_reference_preview_rejects_incompatible_resolution_without_catalog_grid(tmp_path, monkeypatch):
    from openbench.data.path_guidance import reference_statuses
    from openbench.data.registry import RegistryManager

    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    registry = RegistryManager(user_dir=tmp_path / "user")
    var, name = "Net_Radiation", "CLARA_3_LowRes"
    assert reference_statuses(registry, [var], (2000, 2000))[var][name] == "Zenodo"
    for override in [{"grid_res": 1.0}, {"variables": {var: {"grid_res": 1.0}}}]:
        assert reference_statuses(registry, [var], (2000, 2000), overrides={name: override})[var][name] == "Unavailable"


@pytest.mark.parametrize("filename,expected", [("rain.nc", "Zenodo"), ("other.nc", "Unavailable")])
def test_custom_single_file_must_match_reference_layout(tmp_path, filename, expected):
    from openbench.data.path_guidance import reference_statuses
    from openbench.data.registry.schema import ReferenceDataset, VariableMapping

    var = "Precipitation"
    mapping = VariableMapping(varname="p", varunit="mm", prefix="rain")
    ref = ReferenceDataset(
        "Rain", "", "Water", "grid", "Month", "Single", 0, [2000, 2001], {var: mapping}, root_dir=str(tmp_path / "refs")
    )
    registry = SimpleNamespace(references_for_variable=lambda _: [ref])
    config = {"Rain": {"record_id": 123, "filename": filename, "size": 1, "sha256": "a" * 64}}
    assert reference_statuses(registry, [var], (2000, 2001), zenodo=config)[var]["Rain"] == expected


def test_remote_preview_reports_missing_project_mapping_support(qapp, monkeypatch):
    var = "Precipitation"
    calls = []
    registry = SimpleNamespace(reference_statuses=lambda *a, **kw: calls.append(kw))
    page = _reference_page(monkeypatch, registry, {"_reference_zenodo": {}})
    page.controller.is_remote_mode = lambda: True
    page.availability_hint = QLabel()
    manager = page_ref_data.get_language_manager()
    assert page._preview_reference_statuses([var]) == {}
    assert len(calls) == 1 and calls[0]["zenodo"] == {}
    assert "custom Zenodo" in page.availability_hint.text()
    manager.language = "zh_CN"
    manager.apply(page.availability_hint)
    assert "自定义 Zenodo" in page.availability_hint.text()


def test_reference_preview_does_not_reenter_during_nested_events(qapp, monkeypatch):
    variable = "Precipitation"
    calls = []

    def remote(*_args, **_kwargs):
        calls.append("lookup")
        if len(calls) == 1:
            page._preview_reference_statuses([variable])
        return {variable: {"Example": "Local"}}

    page = _reference_page(monkeypatch, SimpleNamespace(reference_statuses=remote), {})
    page.controller.is_remote_mode = lambda: True
    page.availability_hint = QLabel()
    assert page._preview_reference_statuses([variable])[variable]["Example"] == "Local"
    assert calls == ["lookup"]
    manager = page_ref_data.get_language_manager()
    manager.language = "zh_CN"
    manager.apply(page.availability_hint)
    assert "站点数据" in page.availability_hint.text()


def test_reference_browse_ignores_nested_requests_and_stale_results(qapp, monkeypatch, tmp_path):
    from openbench.data import path_guidance

    page = _reference_page(monkeypatch, SimpleNamespace(), {})
    page.data_root_input = QLineEdit("original")
    page.root_preview = QLabel()
    page.root_preview.hide()
    calls = []
    monkeypatch.setattr(page_ref_data, "call_responsive", lambda fn: fn())
    monkeypatch.setattr(page_ref_data, "browse_directory", lambda *_: str(tmp_path))

    def preview(_path):
        calls.append("overview")
        if len(calls) == 1:
            page._browse_data_root()
            page.data_root_input.setText("user edit")
        return {"Station": 1}

    monkeypatch.setattr(path_guidance, "reference_overview", preview)
    page._browse_data_root()
    assert calls == ["overview"]
    assert page.data_root_input.text() == "user edit" and page.root_preview.isHidden()
