"""Compatibility of retired reference aliases with saved user data."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from openbench.data.registry import manager, overlay_audit
from openbench.data.registry.schema import ReferenceDataset
from tests.conftest import require_qt_widgets

LEGACY = "GIEMS_MC_LowRes"
MODERN = "GIEMS-MC_v1.1_LowRes"


def _reload_legacy() -> ReferenceDataset:
    ref = manager.RegistryManager().get_reference(LEGACY)
    assert ref is not None
    return ref


def _write(entry, filename="reference_catalog.yaml"):
    path = manager.get_writable_reference_catalog_path().with_name(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({LEGACY: entry}), encoding="utf-8")
    return path


@pytest.mark.parametrize("filename", ["reference_catalog.yaml", "local.yaml"])
@pytest.mark.parametrize(
    "variables",
    [
        {"Inundation_Fraction": None},
        {"Inundation_Area": {"prefix": "mine"}},
        {"Inundation_Area": {"varname": "edited_area"}},
    ],
)
def test_retired_variable_deltas_survive_load_audit_and_save(monkeypatch, tmp_path, filename, variables):
    # Old saves compacted unchanged fields independently, retaining case edits.
    entry = {"data_type": "Grid", "tim_res": "month", "variables": variables}
    _write(entry, filename)
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path / "before"))
    registry = manager.RegistryManager()
    ref = registry.get_reference(LEGACY)
    assert ref is not None
    assert registry.get_reference("ERA5LAND_LowRes") is not None
    assert ref.name == LEGACY
    assert ("Inundation_Fraction" in ref.variables) == ("Inundation_Fraction" not in variables)
    expected = variables.get("Inundation_Area", {})
    area = ref.variables["Inundation_Area"]
    assert area.varname == expected.get("varname", "water_surface_area")
    assert area.prefix == expected.get("prefix", "GIEMS-MC_water_area_map_setrange")
    assert area.varunit == "m2"
    assert overlay_audit._catalog_effective("references", None, [entry], LEGACY) == ref
    assert overlay_audit._with_file_entry("references", None, LEGACY, entry) == ref

    registry.save_reference(LEGACY, replace(ref, description="edited"))
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path / "after"))
    restored = _reload_legacy()
    assert Path(restored.root_dir) == tmp_path / "after" / "Grid/LowRes"
    assert restored.description == "edited"
    assert restored.variables == ref.variables


def test_retired_save_keeps_explicitly_pinned_root(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    pinned = str(tmp_path / "Grid/LowRes")
    _write({"root_dir": pinned})
    registry = manager.RegistryManager()
    ref = registry.get_reference(LEGACY)
    assert ref is not None
    registry.save_reference(LEGACY, replace(ref, description="edited"))
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path / "after"))
    assert _reload_legacy().root_dir == pinned


@pytest.mark.parametrize("pinned", [True, False])
def test_cli_metadata_edit_retains_original_root(tmp_path, monkeypatch, pinned):
    from click.testing import CliRunner

    from openbench.cli.main import cli

    first, second = tmp_path / "first", tmp_path / "second"
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(first))
    overlay = {"description": "legacy data"}
    if pinned:
        overlay["root_dir"] = str(first / "Grid/LowRes")
    _write(overlay)
    result = CliRunner().invoke(cli, ["ref", "register", LEGACY, "--years", "1999", "2009"])
    assert result.exit_code == 0, result.output
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(second))
    ref = _reload_legacy()
    assert ref.years == [1999, 2009]
    assert Path(ref.root_dir) == (first if pinned else second) / "Grid/LowRes"


@pytest.mark.parametrize("frequency", ["Day", "Month"])
def test_retired_explicit_registration_stays_independent(tmp_path, frequency):
    _write(
        {
            "data_type": "grid",
            "tim_res": frequency,
            "root_dir": str(tmp_path),
            "variables": {"Inundation_Area": {"varname": "other", "varunit": "km2"}},
        }
    )
    registry = manager.RegistryManager()
    ref = registry.get_reference("GIEMS_MC", frequency, 0.25)
    assert ref is not None
    assert ref.name == LEGACY
    assert list(ref.variables) == ["Inundation_Area"]
    assert not ref.variables["Inundation_Area"].prefix
    registry.save_reference(LEGACY, replace(ref, variables={}))
    assert not _reload_legacy().variables


@pytest.mark.parametrize("name", [LEGACY, "GIEMS_MC", "GIEMS-MC", "GIEMS-MC_LowRes"])
def test_retired_name_deletion_survives_restart(name):
    registry = manager.RegistryManager()
    modern = registry.get_reference(MODERN)
    assert modern is not None
    registry.save_reference(name, replace(modern, name=name))
    saved = registry.get_reference(name)
    assert saved is not None and saved.name == name
    registry.delete_reference(name)
    assert registry.get_reference(name) is None
    restored = manager.RegistryManager()
    assert restored.get_reference(name) is None
    assert restored.get_reference(MODERN) == modern


def test_registry_expands_windows_reference_root(monkeypatch):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", "")
    assert manager._expand_env_path(r"%OPENBENCH_REF_ROOT%\Grid", ref_root=r"D:\saved") == r"D:\saved\Grid"
    assert manager._expand_env_path(r"%OPENBENCH_REF_ROOT%\Grid") == r"%OPENBENCH_REF_ROOT%\Grid"


@pytest.mark.parametrize(
    "entry,expected_unit,expected_root_substr",
    [
        (
            {
                "data_type": "Grid",
                "tim_res": "month",
                "variables": {"Inundation_Area": {"varname": "new_name", "varunit": "km2"}},
            },
            "km2",
            "Grid/LowRes",
        ),
        (
            {
                "data_type": "Grid",
                "tim_res": "month",
                "root_dir": "/custom",
                "variables": {"Inundation_Area": {"varname": "new_name"}},
            },
            "m2",
            "/custom",
        ),
    ],
)
def test_retired_sparse_legacy_overlays_recover_full_base(
    monkeypatch, tmp_path, entry, expected_unit, expected_root_substr
):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path / "ref"))
    _write(entry)
    ref = _reload_legacy()
    assert ref.years == [1992, 2020]
    assert ref.data_groupby.lower() == "single"
    assert expected_root_substr in (ref.root_dir or "")
    assert "Inundation_Fraction" in ref.variables
    area = ref.variables["Inundation_Area"]
    assert area.varname == "new_name"
    assert area.prefix == "GIEMS-MC_water_area_map_setrange"
    assert area.varunit == expected_unit


def test_deleting_retired_giems_blocks_sibling_hyphen_aliases():
    registry = manager.RegistryManager()
    registry.delete_reference(LEGACY)
    reloaded = manager.RegistryManager()
    for spelling in (LEGACY, "GIEMS_MC", "GIEMS-MC", "GIEMS-MC_LowRes"):
        assert reloaded.get_reference(spelling) is None
    assert reloaded.get_reference(MODERN) is not None


def test_gui_new_retired_reference_does_not_inherit_modern_years(tmp_path, monkeypatch):
    from types import SimpleNamespace

    qtwidgets = require_qt_widgets()
    from openbench.gui.pages import page_registry as page

    qtwidgets.QApplication.instance() or qtwidgets.QApplication([])
    reg = manager.RegistryManager()
    prompts = []

    def combo(value):
        widget = qtwidgets.QComboBox()
        widget.addItem(value)
        return widget

    table = qtwidgets.QTableWidget(1, 6)
    for col, val in enumerate(["Inundation_Area", "mine", "km2", "MyGrid", "mine_", ""]):
        table.setItem(0, col, qtwidgets.QTableWidgetItem(val))
    form = SimpleNamespace(
        ds_name=qtwidgets.QLineEdit(LEGACY),
        ds_desc=qtwidgets.QLineEdit("private"),
        ds_tim_res=combo("Day"),
        ds_data_type=combo("grid"),
        ds_grid_res=qtwidgets.QLineEdit("0.25"),
        ds_timezone=qtwidgets.QLineEdit("0"),
        ds_var_table=table,
        ds_category=combo("Water"),
        ds_time_position=combo("auto"),
        ds_data_groupby=combo("Year"),
        ds_root_dir=qtwidgets.QLineEdit(str(tmp_path)),
        _registry=lambda: reg,
        _clear_registry_cache=lambda **kwargs: None,
        _refresh_dataset_list=lambda: None,
    )

    def confirm_replace(parent, kind, name):
        prompts.append(name)
        return True

    monkeypatch.setattr(page, "_confirm_replace", confirm_replace)
    monkeypatch.setattr(
        page,
        "QMessageBox",
        SimpleNamespace(information=lambda *a: None, critical=lambda *a: pytest.fail(str(a))),
    )
    page.PageRegistry._ds_save(form)
    saved = _reload_legacy()
    assert not prompts
    assert saved.name == LEGACY
    assert not saved.years


@pytest.mark.parametrize(
    ("metadata", "paths"),
    [
        ({}, {}),
        ({"description": "My edits"}, {}),
        ({"years": [1995, 2000]}, {}),
        ({}, {"prefix": "my_prefix"}),
    ],
)
def test_retired_combined_legacy_overlay_roundtrip(monkeypatch, tmp_path, metadata, paths):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path / "ref"))
    entry = {
        "data_type": "Grid",
        "tim_res": "month",
        "root_dir": "/custom",
        "variables": {"Inundation_Area": {"varname": "new_name", "varunit": "km2", **paths}},
        **metadata,
    }
    _write(entry)
    reg = manager.RegistryManager()
    legacy = reg.get_reference(LEGACY)
    assert legacy is not None
    assert legacy.years == metadata.get("years", [1992, 2020])
    assert legacy.data_groupby.lower() == "single"
    assert legacy.root_dir == "/custom"
    assert set(legacy.variables) == {"Inundation_Area", "Inundation_Fraction"}
    assert legacy.variables["Inundation_Area"].prefix == paths.get("prefix", "GIEMS-MC_water_area_map_setrange")
    assert legacy.variables["Inundation_Area"].varunit == "km2"
    assert legacy.variables["Inundation_Area"].sub_dir == "Water/Inundation_Area/GIEMS_MC"
    assert overlay_audit._catalog_effective("references", None, [entry], LEGACY) == legacy
    reg.save_reference(LEGACY, legacy)
    assert _reload_legacy() == legacy


def test_retired_new_empty_standalone_roundtrip():
    reg = manager.RegistryManager()
    modern = reg.get_reference(MODERN)
    assert modern is not None
    empty = replace(modern, name=LEGACY, root_dir=None, years=[], variables={})
    reg.save_reference(LEGACY, empty)
    reloaded = _reload_legacy()
    assert reloaded.root_dir is None
    assert not reloaded.years
    assert not reloaded.variables
