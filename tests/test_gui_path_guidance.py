"""Regression checks for inexpensive GUI discovery and confirmation."""

from types import SimpleNamespace

import pytest
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QCheckBox, QLabel, QLineEdit, QMessageBox

from openbench.data.registry import scanner
from openbench.gui.pages import _scan_worker, page_ref_data, page_sim_data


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
    monkeypatch.setattr(page_ref_data, "get_language_manager", lambda: SimpleNamespace(language="en"))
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
