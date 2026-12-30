"""Preserve registry editing intent across scans, CLI updates and reloads."""

from types import SimpleNamespace

import pytest
import yaml
from click.testing import CliRunner

from openbench.cli.main import cli
from openbench.data.file_lookup import year_file_paths
from openbench.data.registry import manager, scanner


def test_delete_missing_variant_does_not_hide_alias():
    registry = manager.RegistryManager()
    original = registry.get_reference("GIEMS_MC")
    assert original is not None
    registry.delete_reference("GIEMS_MC_MidRes")
    assert registry.get_reference("GIEMS_MC") == original


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize(
    "before,after",
    [
        (("obs_", "_050_monthly"), ("obs_", "_025_monthly")),
        (("obs_", ""), ("obs_new_", "")),
        (("", "_050_monthly"), ("", "_025_monthly")),
        (("obs_", ""), ("obs_", "_025_monthly")),
        (("old_", "_old"), ("", "")),
    ],
)
def test_rescan_replaces_invalid_unpinned_pattern(tmp_path, monkeypatch, remote, before, after):
    import xarray as xr

    name = "Latent_Heat"
    for year in (2020, 2021):
        xr.DataArray([[1, 2], [3, 4]], coords={"lat": [0, 1], "lon": [0, 1]}, name="q").to_netcdf(
            tmp_path / f"{after[0]}{year}{after[1]}.nc"
        )
    profile = {"variables": {name: {"prefix": "backup_", "suffix": "_old"}}}
    monkeypatch.setattr(scanner, "get_reference_profile", lambda _: profile)
    scanned = scanner.ScannedDataset(
        "Demo",
        "LowRes",
        "Heat",
        "grid",
        str(tmp_path),
        variables={name: "."},
        detected_data_groupby="Year",
        nc_inspections={name: dict(scanner._inspect_nc_file(tmp_path))} if remote else {},
    )
    catalog = {}
    existing = {"variables": {name: {"varname": "q", "prefix": before[0], "suffix": before[1]}}}
    scanner._register_to_dict(scanned, catalog, existing_descriptor=existing, user_descriptor=None)
    result = catalog[scanned.registry_name]
    pattern = scanner._filename_pattern(result["variables"][name])
    assert pattern == result["_provenance"]["scanned_patterns"][name] == {"prefix": after[0], "suffix": after[1]}
    assert len(year_file_paths(str(tmp_path), year=2020, **pattern)) == 1


@pytest.mark.parametrize("pin", ["prefix", "suffix"])
def test_explicit_empty_pattern_is_not_a_missing_profile_default(tmp_path, monkeypatch, caplog, pin):
    name = "Latent_Heat"
    monkeypatch.setattr(scanner, "get_reference_profile", lambda _: {"variables": {name: {pin: "backup"}}})
    scanned = scanner.ScannedDataset(
        "Demo",
        "LowRes",
        "Heat",
        "grid",
        str(tmp_path),
        variables={name: "."},
        nc_inspections={name: {"prefix": "other_", "suffix": "_other"}},
    )
    catalog = {}
    existing = {"variables": {name: {"varname": "q", pin: ""}}}
    scanner._register_to_dict(scanned, catalog, existing_descriptor=existing)
    assert catalog[scanned.registry_name]["variables"][name][pin] == ""
    assert "keeping the explicit filename pattern" in caplog.text


@pytest.mark.parametrize("groupby,prefix", [("Single", "obs_2020"), ("single", "obs_2020"), ("Year", "obs_")])
def test_rescan_checks_literal_and_partitioned_names(tmp_path, monkeypatch, groupby, prefix):
    name = "Latent_Heat"
    profile = {"variables": {name: {"suffix": "_backup"}}}
    if groupby == "single":
        profile["data_groupby"] = groupby
    monkeypatch.setattr(scanner, "get_reference_profile", lambda _: profile)
    sample = {"prefix": "obs_", "suffix": "", "nc_file_count": 1, "sample_stem": "obs_2020"}
    scan = scanner.ScannedDataset(
        "Demo",
        "LowRes",
        "Heat",
        "grid",
        str(tmp_path),
        variables={name: "."},
        nc_inspections={name: sample},
        detected_data_groupby=groupby.title(),
    )
    existing = {"variables": {name: {"varname": "q", "prefix": prefix}}}
    catalog = {}
    scanner._register_to_dict(scan, catalog, existing_descriptor=existing, user_descriptor=None)
    binding = catalog[scan.registry_name]["variables"][name]
    assert (binding["prefix"], binding.get("suffix", "")) == (prefix, "")


@pytest.mark.parametrize("name", ["GPCPv3.2_LowRes", "CARE_LowRes", "SMAP_L4_0p25_MidRes", "GRADES_LowRes"])
def test_annual_cache_rescan_keeps_native_layout_and_each_variable(tmp_path, monkeypatch, name):
    from pathlib import Path

    import xarray as xr

    from openbench.data.file_lookup import prefix_candidates, select_data_files

    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    original = manager.RegistryManager().get_reference(name)
    year = original.years[-1]
    paths = {}
    for variable, mapping in original.variables.items():
        folder = Path(original.root_dir) / (mapping.sub_dir or "")
        folder.mkdir(parents=True, exist_ok=True)
        if not mapping.prefix_fallback:
            # New native-only composite fields have no single-variable annual archive.
            assert name == "SMAP_L4_0p25_MidRes" and variable not in {"Baseflow", "Snow_Depth"}
            continue
        prefix = prefix_candidates(mapping.prefix, mapping.prefix_fallback)[1]
        paths[variable] = folder / f"{prefix}{year}{mapping.suffix}.nc"
        data = xr.DataArray(
            [[1, 2], [3, 4]],
            coords={"lat": [0.0, original.grid_res], "lon": [0.0, original.grid_res]},
            name=mapping.varname,
            attrs={"units": mapping.varunit},
        )
        data.to_netcdf(paths[variable])
        if name == "GRADES_LowRes":
            # The daily sibling sorts before the monthly archive in a shared directory.
            data.to_netcdf(folder / f"runoff_zenodo_daily_{year}.nc")

    for _ in range(2):
        (group,) = scanner.scan_reference_directory(tmp_path)
        scanner.register_scanned_datasets_batch(list(group.variants.values()))
        ref = manager.RegistryManager().get_reference(name)
        assert ref.data_groupby == original.data_groupby
        assert ref.variables == original.variables
        for variable, binding in ref.variables.items():
            files, _ = select_data_files(
                str(Path(ref.root_dir) / (binding.sub_dir or "")),
                binding.prefix,
                binding.suffix,
                year,
                prefix_fallback=binding.prefix_fallback,
                data_groupby=ref.data_groupby,
            )
            assert files == ([str(paths[variable])] if variable in paths else [])

    if name == "SMAP_L4_0p25_MidRes":
        from dataclasses import replace

        assert ref.tim_res == original.tim_res
        # The folder aliases Baseflow, even if the user intentionally removed it.
        snow = {"Snow_Depth": ref.variables["Snow_Depth"]}
        manager.RegistryManager().save_reference(name, replace(ref, variables=snow))
        scanner.register_scanned_datasets_batch(list(group.variants.values()))
        assert manager.RegistryManager().get_reference(name).variables == snow


def test_recreated_builtin_preserves_explicit_path_matching_old_template(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    registry = manager.RegistryManager()
    original = registry.get_reference("ERA5LAND_LowRes")
    registry.delete_reference(original.name)
    registry.save_reference(original.name, original)
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path / "new-root"))
    assert manager.RegistryManager().get_reference(original.name).root_dir == original.root_dir


@pytest.mark.parametrize("variable", ["Custom_Field", "Precipitation"])
def test_recreate_deleted_builtin_survives_cli_update_and_reload(tmp_path, variable):
    name = "ERA5LAND_LowRes"
    manager.RegistryManager().delete_reference(name)
    assert manager.RegistryManager().get_reference(name) is None
    for args in (["--root-dir", str(tmp_path), "-v", f"{variable}:rain:mm"], ["--years", "2004", "2005"]):
        result = CliRunner().invoke(cli, ["ref", "register", name, *args])
        assert result.exit_code == 0, result.output
        ref = manager.RegistryManager().get_reference(name)
        assert list(ref.variables) == [variable]
        assert ref.variables[variable].to_dict() == {"varname": "rain", "varunit": "mm"}
        assert ref.grid_res is None


def test_builtin_metadata_only_cli_edit_preserves_path_expression(tmp_path, monkeypatch):
    monkeypatch.setenv("CUSTOM_TEST_REF_ROOT", str(tmp_path))
    name = "ERA5LAND_LowRes"
    catalog = manager.get_writable_reference_catalog_path()
    catalog.parent.mkdir(parents=True, exist_ok=True)
    expression = "${CUSTOM_TEST_REF_ROOT}/era5"
    catalog.write_text(yaml.safe_dump({name: {"root_dir": expression}}))
    result = CliRunner().invoke(cli, ["ref", "register", name, "--years", "2000", "2001"])
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(catalog.read_text())[name] == {"root_dir": expression, "years": [2000, 2001]}


def test_revert_and_delete_target_loaded_variant(qapp, monkeypatch):
    from openbench.gui.pages import page_registry as gui
    from tests.test_registry_reference_regressions import _registry_list

    page = gui.PageRegistry.__new__(gui.PageRegistry)
    page.dataset_list = _registry_list(["Demo_LowRes", "Another_LowRes"])
    for row, group in enumerate(("Demo", "Another")):
        page.dataset_list.item(row).setData(gui.Qt.UserRole + 1, group)
    page._ds_group_map = {g: [(f"{g}_{r}", r, None) for r in ("LowRes", "MidRes")] for g in ("Demo", "Another")}
    loaded, deleted = [], []
    registry = SimpleNamespace(get_reference=lambda name: SimpleNamespace(name=name), delete_reference=deleted.append)
    page._registry = lambda: registry
    page._populate_dataset_editor = lambda ref: loaded.append(ref.name)
    page._refresh_dataset_list = page._new_dataset = lambda: None
    page._clear_registry_cache = lambda **kw: None
    replies = iter([("Demo_MidRes", True), ("", False)])
    monkeypatch.setattr("PySide6.QtWidgets.QInputDialog.getItem", staticmethod(lambda *args: next(replies)))
    monkeypatch.setattr(gui.QMessageBox, "question", staticmethod(lambda *args: gui.QMessageBox.Yes))
    page.dataset_list.currentRowChanged.connect(page._on_dataset_selected)
    page.dataset_list.setCurrentRow(0)
    page._ds_revert()
    assert loaded == ["Demo_MidRes", "Demo_MidRes"]
    page.dataset_list.setCurrentRow(1)
    assert page.dataset_list.currentRow() == 0
    page._delete_dataset()
    assert deleted == ["Demo_MidRes"]
