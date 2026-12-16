"""Imported station products keep variable-specific files and source IDs."""

import ast
import os
from pathlib import Path

import pandas as pd
import pytest
import xarray as xr
import yaml

from openbench.config.adapter import build_legacy_namelists, reference_data_dir
from openbench.config.schema import EvaluationConfig, OpenBenchConfig, ProjectConfig, ReferenceConfig
from openbench.core.evaluation_items import EVALUATION_ITEMS
from openbench.data.processing import StationDatasetProcessing
from openbench.data.registry import manager, scanner
from openbench.util.station_ids import read_station_csv

SOURCE = "OBRefGen_Filled_LE_daily"
VARIABLES = ("Ground_Heat", "Latent_Heat", "Net_Radiation")


def _fixture(tmp_path, monkeypatch):
    root = tmp_path / "Reference"
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(root))
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    registry = manager.RegistryManager(user_dir=tmp_path / "registry")
    monkeypatch.setattr(manager, "get_registry", lambda: registry)
    reference = registry.get_reference(SOURCE)
    cfg = OpenBenchConfig(
        project=ProjectConfig(name="station_import", output_dir=str(tmp_path / "output"), years=[2001, 2001]),
        evaluation=EvaluationConfig(variables=list(VARIABLES)),
        reference=ReferenceConfig(sources={name: SOURCE for name in VARIABLES}),
        simulation={},
    )
    expected = {}
    for index, name in enumerate(VARIABLES, start=1):
        mapping = reference.variables[name]
        _, directory = reference_data_dir(cfg, reference, mapping, None)
        path = Path(directory) / (mapping.prefix + ".nc")
        path.parent.mkdir(parents=True, exist_ok=True)
        values = [[index * 10.0], [index * 10.0 + 1]]
        xr.Dataset(
            {mapping.varname: (("station", "time"), values, {"units": mapping.varunit})},
            coords={
                "station": [0, 1],
                "source_station_id": ("station", ["0001", "0002"]),
                "lat": ("station", [42.0, 43.0]),
                "lon": ("station", [-72.0, -73.0]),
                "time": pd.date_range("2001-01-01", periods=1),
            },
        ).to_netcdf(path)
        station_list = Path(os.path.expandvars(mapping.fulllist))
        station_list.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "ID": ["0001", "0002"],
                "SYEAR": [2001, 2001],
                "EYEAR": [2001, 2001],
                "LON": [-72.0, -73.0],
                "LAT": [42.0, 43.0],
                "DIR": [path.name, path.name],
            }
        ).to_csv(station_list, index=False)
        expected[name] = (path, station_list, values[1][0])
    assert len({row[0] for row in expected.values()}) == len(VARIABLES)
    assert len({row[1] for row in expected.values()}) == len(VARIABLES)
    return root, registry, cfg, expected


def test_imported_variable_lists_reach_runtime_without_crossing_files(tmp_path, monkeypatch):
    _, _, cfg, expected = _fixture(tmp_path, monkeypatch)
    _, references, _ = build_legacy_namelists(cfg)

    for name, (path, station_list, expected_value) in expected.items():
        section = references[name]
        assert Path(section[f"{SOURCE}_fulllist"]) == station_list
        assert section[f"{SOURCE}_prefix"] == path.stem
        rows = read_station_csv(station_list)
        assert rows["ID"].tolist() == ["0001", "0002"]
        assert len(rows) == 2
        selected_path = Path(section[f"{SOURCE}_dir"]) / rows.iloc[1]["DIR"]
        assert selected_path == path
        processor = StationDatasetProcessing.__new__(StationDatasetProcessing)
        processor.ref_varname = section[f"{SOURCE}_varname"]
        with xr.open_dataset(selected_path) as dataset:
            selected = processor._select_merged_station_data(dataset, rows.iloc[1], "ref")
            assert selected[processor.ref_varname].item() == expected_value


def test_profile_rescan_keeps_each_variable_station_list(tmp_path, monkeypatch):
    root, registry, _, expected = _fixture(tmp_path, monkeypatch)
    for path, _, _ in expected.values():
        path.with_name("._" + path.name).write_bytes(b"AppleDouble metadata, not a NetCDF dataset")
    profiles = yaml.safe_load(Path(scanner.__file__).with_name("reference_profiles.yaml").read_text())
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", profiles)
    combined_list_calls = []

    def forbid_combined_list(*args, **kwargs):
        combined_list_calls.append((args, kwargs))
        raise AssertionError("Variable-specific lists must not be replaced by a combined station list")

    monkeypatch.setattr(scanner, "generate_station_list", forbid_combined_list)
    variants = [variant for group in scanner.scan_reference_directory(root) for variant in group.variants.values()]
    assert {variant.registry_name for variant in variants} == {SOURCE}
    assert variants[0].file_count == len(VARIABLES)
    catalog = tmp_path / "rescanned.yaml"
    scanner.register_scanned_datasets_batch(variants, catalog_path=catalog)
    # A second registration must preserve the same variable-specific bindings.
    scanner.register_scanned_datasets_batch(variants, catalog_path=catalog)
    assert not combined_list_calls
    raw = yaml.safe_load(catalog.read_text())[SOURCE]
    assert not raw.get("fulllist")
    reference = manager._build_reference(raw)
    for name, (path, station_list, _) in expected.items():
        mapping = reference.variables[name]
        assert mapping.fulllist == registry.get_reference(SOURCE).variables[name].fulllist
        assert Path(os.path.expandvars(mapping.fulllist)) == station_list
        assert mapping.prefix == path.stem
        assert len(read_station_csv(station_list)) == 2


@pytest.mark.parametrize("has_storage", [False, True])
def test_resopsus_shared_file_scan_and_preflight_detect_storage(tmp_path, monkeypatch, has_storage):
    from openbench.cli.check import reference_data_findings

    root = tmp_path / "Reference"
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(root))
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    directory = root / "Station/Anth/Dam/ResOpsUS"
    directory.mkdir(parents=True)
    path = directory / "OpenBench_ResOpsUS_Daily_full.nc"
    dataset = xr.Dataset(
        {
            "Dam_Inflow": (("station", "time"), [[1.0]]),
            "Dam_Outflow": (("station", "time"), [[2.0]]),
        },
        coords={"station": ["1"], "time": pd.date_range("2001-01-01", periods=1)},
    )
    dataset["storage"] = (("station", "time"), [[3.0]], {"units": "million cubic meters"})
    if has_storage:
        dataset["Dam_Water_Storage"] = (("station", "time"), [[3.0]], {"units": "m3"})
    dataset.to_netcdf(path)
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", None)

    variants = [variant for group in scanner.scan_reference_directory(root) for variant in group.variants.values()]
    expected = {
        "OpenBench_ResOpsUS_Inflow_Daily": "Dam_Inflow",
        "OpenBench_ResOpsUS_Outflow_Daily": "Dam_Outflow",
    }
    storage_source = "OpenBench_ResOpsUS_Storage_Daily"
    if has_storage:
        expected[storage_source] = "Dam_Water_Storage"
    assert {variant.registry_name for variant in variants} == set(expected)
    catalog = scanner.register_scanned_datasets_batch(variants, catalog_path=tmp_path / "catalog.yaml")
    entries = yaml.safe_load(catalog.read_text())
    for name, variable in expected.items():
        ref = manager._build_reference(entries[name])
        assert Path(ref.root_dir) == directory
        assert list(ref.variables) == [variable]
        assert ref.variables[variable].varname == variable
        assert ref.station_matching.method == "cama_allocation"
        assert ref.station_matching.discharge_var == variable
        assert ref.station_matching.dataset_file == path.name
        assert not ref.fulllist
        assert reference_data_findings(ref, ref.variables[variable], str(directory), str(directory))[:2] == ([], [])

    builtin = manager.RegistryManager(user_dir=tmp_path / "registry").get_reference(storage_source)
    storage = builtin.variables["Dam_Water_Storage"]
    assert not reference_data_findings(builtin, storage, str(directory), str(directory), check_station_fields=False)[0]
    errors, warnings, _ = reference_data_findings(builtin, storage, str(directory), str(directory))
    assert storage.varunit == "m3"
    assert not warnings
    if has_storage:
        assert not errors
    else:
        assert len(errors) == 1
        assert "Dam_Water_Storage" in errors[0]
        assert path.name in errors[0]


@pytest.mark.parametrize("suffix", ["full", "dist"])
def test_resopsus_storage_only_uses_available_shared_fields(tmp_path, monkeypatch, suffix):
    from openbench.cli.check import reference_data_findings

    root = tmp_path / "Reference"
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(root))
    directory = root / "Station/Anth/Dam/ResOpsUS"
    directory.mkdir(parents=True)
    path = directory / f"OpenBench_ResOpsUS_Daily_{suffix}.nc"
    dataset = xr.Dataset({"Dam_Water_Storage": (("station", "time"), [[3e6]], {"units": "m3"})})
    dataset.to_netcdf(path)
    variants = [v.registry_name for group in scanner.scan_reference_directory(root) for v in group.variants.values()]
    assert variants == ["OpenBench_ResOpsUS_Storage_Daily"]
    registry = manager.RegistryManager(user_dir=tmp_path / "registry")
    ref = registry.get_reference(variants[0])
    storage = ref.variables["Dam_Water_Storage"]
    assert not reference_data_findings(ref, storage, str(directory), str(directory))[0]

    dataset["Dam_Water_Storage"].attrs["units"] = "million cubic meters"
    dataset.to_netcdf(path)
    errors, _, _ = reference_data_findings(ref, storage, str(directory), str(directory))
    assert len(errors) == 1 and "million cubic meters" in errors[0] and "m3" in errors[0]


@pytest.mark.parametrize("shared_source", [False, True])
def test_resopsus_storage_matches_independently_and_preserves_station_ids(tmp_path, monkeypatch, shared_source):
    from openbench.config.runtime_info import GeneralInfoReader

    registry = manager.RegistryManager(user_dir=tmp_path / "registry")
    monkeypatch.setattr(manager, "get_registry", lambda: registry)
    path = tmp_path / "OpenBench_ResOpsUS_Daily_full.nc"
    xr.Dataset(
        {
            "Dam_Inflow": (("station", "time"), [[1.0], [float("nan")], [2.0]]),
            "Dam_Outflow": (("station", "time"), [[float("nan")], [4.0], [5.0]]),
            "Dam_Water_Storage": (
                ("station", "time"),
                [[0.0], [3e6], [float("nan")]],
                {"units": "m3", "source_units": "million cubic meters"},
            ),
            "lon": ("station", [10.0, 11.0, 12.0]),
            "lat": ("station", [20.0, 21.0, 22.0]),
            "upstream_area": ("station", [10_000.0, 10_000.0, 10_000.0]),
            "cama_lon_03min": ("station", [10.0, 11.0, 12.0]),
            "cama_lat_03min": ("station", [20.0, 21.0, 22.0]),
            "cama_alloc_err_03min": ("station", [0.0, 0.0, 0.0]),
        },
        coords={
            "station_id": ("station", ["001", "002", "003"]),
            "time": pd.date_range("2001-01-01", periods=1),
        },
    ).to_netcdf(path)

    if shared_source:
        combined = registry.get_reference("OpenBench_ResOpsUS_Inflow_Daily")
        for source in ("Storage", "Outflow"):
            combined.variables.update(registry.get_reference(f"OpenBench_ResOpsUS_{source}_Daily").variables)
        monkeypatch.setattr(registry, "get_reference", lambda name: combined)

    for source, item, ids, values in [
        ("Storage", "Dam_Water_Storage", ["001", "002"], [0.0, 3e6]),
        ("Inflow", "Dam_Inflow", ["001", "003"], [1.0, 2.0]),
        ("Outflow", "Dam_Outflow", ["002", "003"], [4.0, 5.0]),
    ]:
        info = object.__new__(GeneralInfoReader)
        info.__dict__.update(
            ref_source=combined.name if shared_source else f"OpenBench_ResOpsUS_{source}_Daily",
            ref_dir=str(tmp_path),
            ref_varname=item,
            item=item,
            casedir=str(tmp_path),
            sim_source="CaMa",
            sim_grid_res=0.05,
            sim_syear=2001,
            sim_eyear=2001,
            syear=2001,
            eyear=2001,
            min_year=0,
            min_lon=-180,
            max_lon=180,
            min_lat=-90,
            max_lat=90,
        )
        info._get_custom_filter()(info)
        station_list = read_station_csv(info.ref_fulllist)
        assert station_list["ID"].tolist() == ids
        for station_path, value in zip(station_list["ref_dir"], values):
            assert Path(station_path).parent.name == f"{path.stem}_{item}_CaMa"
            with xr.open_dataset(station_path) as station:
                assert station[item].item() == value


@pytest.mark.parametrize("model_name", ["CaMa", "CaMaFlood"])
def test_cama_models_map_resopsus_reservoir_storage(tmp_path, model_name):
    model = manager.RegistryManager(user_dir=tmp_path).get_model(model_name)
    mapping = model.variables["Dam_Water_Storage"]
    assert (mapping.varname, mapping.varunit) == ("damsto", "m3")
    assert "Dam_Storage" not in model.variables


def test_new_reference_catalog_excludes_unqualified_records_and_runoff(tmp_path):
    registry = manager.RegistryManager(user_dir=tmp_path / "registry")
    references = [reference for reference in registry.list_references() if reference.name.startswith("OBRefGen_")]
    assert references
    forbidden_sources = ("GLEAM_History", "NPP_Rodal2025", "GLAST")
    forbidden_variables = {
        "Streamflow",
        "Runoff",
        "Total_Runoff",
        "Surface_Runoff",
        "Subsurface_Runoff",
        "Dam_Inflow",
        "Dam_Outflow",
    }
    for reference in references:
        assert "/Station/OBRefGen" not in reference.root_dir
        parts = Path(reference.root_dir).parts
        assert parts[parts.index("Station") + 1] in {"Water", "Heat", "Bio", "Lake", "Anth", "Composite", "Meteo"}
        for mapping in reference.variables.values():
            assert "/Station/station_lists/openbench_station_new/" in mapping.fulllist
        assert not any(source in reference.name for source in forbidden_sources)
        assert not forbidden_variables.intersection(reference.variables)


def test_category_scan_ignores_received_record_directories(tmp_path, monkeypatch):
    root, _, _, _ = _fixture(tmp_path, monkeypatch)
    profiles = yaml.safe_load(Path(scanner.__file__).with_name("reference_profiles.yaml").read_text())
    ignored = [
        profile["scan"]["root_sub_dir"] for name, profile in profiles.items() if name.startswith("OBRefGen_Received_")
    ]
    assert len(ignored) == 4
    for relative in ignored:
        directory = root / relative
        directory.mkdir(parents=True, exist_ok=True)
        xr.Dataset(
            {"et": (("station", "time"), [[1.0]])},
            coords={"station": ["site"], "time": pd.date_range("2001-01-01", periods=1)},
        ).to_netcdf(directory / "received.nc")
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", profiles)
    variants = [variant for group in scanner.scan_reference_directory(root) for variant in group.variants.values()]
    assert {variant.registry_name for variant in variants} == {SOURCE}


def test_imported_station_variables_are_available_in_gui_selectors():
    editor = Path(manager.__file__).parents[2] / "gui/widgets/model_definition_editor.py"
    tree = ast.parse(editor.read_text())
    model_variables = ast.literal_eval(
        next(
            node.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "EVALUATION_VARIABLES" for target in node.targets)
        )
    )
    atmospheric = {
        "Sea_Level_Pressure",
        "Surface_Air_Temperature",
        "Surface_Dew_Point_Temperature",
        "Surface_Pressure",
        "Surface_Wind_Speed",
        "Surface_Friction_Velocity",
        "Vapor_Pressure_Deficit",
    }
    other_water_variables = {"Water_Surface_Elevation", "Lake_Water_Area", "Lake_Water_Level"}
    assert atmospheric <= set(EVALUATION_ITEMS["Meteorological Fields"])
    assert "Water_Table_Depth" in EVALUATION_ITEMS["Water Cycle"]
    assert other_water_variables <= set(EVALUATION_ITEMS["Other"])
    assert atmospheric | other_water_variables | {"Water_Table_Depth"} <= set(model_variables)
    assert len(model_variables) == len(set(model_variables))
    all_items = [item for items in EVALUATION_ITEMS.values() for item in items]
    assert len(all_items) == len(set(all_items))
