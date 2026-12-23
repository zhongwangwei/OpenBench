"""Imported station products keep variable-specific files and source IDs."""

import ast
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

SOURCES = {
    "Ground_Heat": "OpenBench_Ground_Heat_Daily",
    "Latent_Heat": "OpenBench_Latent_Heat_Daily",
    "Net_Radiation": "OpenBench_Net_Radiation_Daily",
}


def test_flux_products_use_their_own_dataset_prefix(tmp_path, monkeypatch):
    from openbench.data.path_guidance import station_product_files

    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    registry = manager.RegistryManager(user_dir=tmp_path / "registry")
    for period in ("30min", "Hourly", "Daily", "Daily_Benchmark", "Hourly_Benchmark", "Monthly_Benchmark"):
        ref = registry.get_reference("OpenBench_FLUX_" + period)
        root = Path(ref.root_dir)
        expected = root / f"OpenBench_FLUX_{period.lower()}_full.nc"
        for variable in ("Sensible_Heat", "Latent_Heat"):
            assert station_product_files(ref, ref.variables[variable], root, root) == (expected,)


def test_variable_can_override_a_shared_station_file_prefix():
    ref = manager._build_reference(
        {
            "name": "Tower",
            "data_type": "stn",
            "tim_res": "Day",
            "prefix": "OpenBench_Tower_full",
            "variables": {
                "Sensible_Heat": {"varname": "H", "prefix": "OpenBench_Other_full"},
                "Latent_Heat": {"varname": "LE", "prefix": ""},
            },
        }
    )
    assert ref.variables["Sensible_Heat"].prefix == "OpenBench_Other_full"
    assert ref.variables["Latent_Heat"].prefix == ""


@pytest.mark.parametrize(
    "variable,legacy,products",
    [
        ("Methane", "CH4_FluxnetANN", ["OpenBench_Wetland_Methane_Emission_Monthly"]),
        ("Net_Radiation", "GEBA", ["OpenBench_Net_Radiation_Monthly"]),
        ("Surface_Downward_LW_Radiation", "GEBA", ["OpenBench_Surface_Downward_LW_Radiation_Monthly"]),
        ("Leaf_Area_Index", "LAI_Yuan2011", ["OpenBench_Leaf_Area_Index_8day", "OpenBench_Leaf_Area_Index_Monthly"]),
    ],
)
def test_station_choices_exclude_retired_filters(tmp_path, monkeypatch, variable, legacy, products):
    import click

    from openbench.cli.init_cmd import _validate_selected_reference_data
    from openbench.config.user_settings import remember_reference_root
    from openbench.data.path_guidance import preferred_station_sources, reference_statuses

    monkeypatch.delenv("OPENBENCH_REF_ROOT", raising=False)
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    remember_reference_root(tmp_path)
    registry = manager.RegistryManager(user_dir=tmp_path / "registry")
    refs = registry.references_for_variable(variable)

    def choices():
        status = reference_statuses(registry, [variable], (2010, 2011))[variable]
        return [ref.name for ref in preferred_station_sources(refs, lambda ref: status[ref.name] == "Local")]

    assert legacy not in choices()
    for name in products:
        ref = registry.get_reference(name)
        assert ref is not None
        mapping = ref.variables[variable]
        if variable == "Methane":
            assert mapping == ref.variables["Wetland_Methane_Emission"]
            assert mapping.varname == "Wetland_Methane_Emission"
        path = Path(ref.root_dir) / (mapping.prefix + ".nc")
        path.parent.mkdir(parents=True, exist_ok=True)
        assert not mapping.fulllist
        assert path.is_relative_to(tmp_path)
        with pytest.raises(click.ClickException, match="Missing station input"):
            _validate_selected_reference_data({variable: [ref]})
        xr.Dataset(
            {mapping.varname: (("station", "time"), [[1.0, 2.0]])},
            coords={"time": pd.date_range("2010", periods=2, freq="YS")},
        ).to_netcdf(path)
        assert _validate_selected_reference_data({variable: [ref]}) == []
    result = choices()
    assert legacy not in result and all(result.count(name) == 1 for name in products)
    assert registry.get_reference(legacy) is None
    path.unlink()
    assert legacy not in choices()


def test_standard_station_choices_are_variable_specific(tmp_path):
    from openbench.data.path_guidance import preferred_station_sources

    registry = manager.RegistryManager(user_dir=tmp_path)
    for name in ("Sensible_Heat", "Latent_Heat"):
        refs = registry.references_for_variable(name)
        assert "GEBA" not in [ref.name for ref in preferred_station_sources(refs, lambda ref: True)]
    for name in ("Dam_Inflow", "Dam_Outflow", "Dam_Water_Storage", "Dam_Water_Elevation"):
        refs = registry.references_for_variable(name)
        choices = preferred_station_sources(refs, lambda ref: True)
        products = [ref.name for ref in choices if "ResOpsUS" in ref.name]
        expected = {"Dam_Inflow": "Inflow", "Dam_Outflow": "Outflow", "Dam_Water_Storage": "Storage"}
        assert products == ([f"OpenBench_ResOpsUS_{expected[name]}_Daily"] if name in expected else [])
        assert refs == preferred_station_sources(refs, lambda ref: False)


def test_init_writes_standard_methane_source_and_rescan_keeps_both_bindings(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from openbench.cli.main import cli
    from tests.test_cli_stubs import _init_options_input

    root = tmp_path / "Reference"
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(root))
    source = "OpenBench_Wetland_Methane_Emission_Monthly"
    ref = manager.RegistryManager(user_dir=tmp_path / "registry").get_reference(source)
    assert ref is not None
    mapping = ref.variables["Methane"]
    path = Path(ref.root_dir) / (mapping.prefix + ".nc")
    path.parent.mkdir(parents=True)
    xr.Dataset(
        {mapping.varname: (("station", "time"), [[0.05]], {"units": mapping.varunit})},
        coords={"station_id": ("station", ["ANN-002"]), "time": pd.date_range("2010-01-16", periods=1)},
    ).to_netcdf(path)
    output = tmp_path / "config.yaml"
    answers = f"test\n\n2010\n2011\nMethane\n\n\nCoLM\n{tmp_path}\n\n\n" + _init_options_input()
    result = CliRunner().invoke(cli, ["init", "--ref-root", str(root), "-o", str(output)], input=answers)
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(output.read_text())["reference"] == {"Methane": source}
    variants = [v for group in scanner.scan_reference_directory(root) for v in group.variants.values()]
    catalog = scanner.register_scanned_datasets_batch(variants, catalog_path=tmp_path / "scan.yaml")
    scanned = manager._build_reference(yaml.safe_load(catalog.read_text())[source])
    for key in ("Methane", "Wetland_Methane_Emission"):
        assert scanned.variables[key].varname == mapping.varname
        assert scanned.variables[key].fulllist == mapping.fulllist


def _fixture(tmp_path, monkeypatch):
    root = tmp_path / "Reference"
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(root))
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    registry = manager.RegistryManager(user_dir=tmp_path / "registry")
    monkeypatch.setattr(manager, "get_registry", lambda: registry)
    cfg = OpenBenchConfig(
        project=ProjectConfig(name="station_import", output_dir=str(tmp_path / "output"), years=[2001, 2001]),
        evaluation=EvaluationConfig(variables=list(SOURCES)),
        reference=ReferenceConfig(sources=SOURCES.copy()),
        simulation={},
    )
    expected = {}
    for index, name in enumerate(SOURCES, start=1):
        reference = registry.get_reference(SOURCES[name])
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
        expected[name] = (path, values[1][0])
    assert len({row[0] for row in expected.values()}) == len(SOURCES)
    return root, registry, cfg, expected


@pytest.mark.parametrize("sim_type", ["grid", "stn"])
def test_imported_products_reach_runtime_without_external_lists(tmp_path, monkeypatch, sim_type, caplog):
    from openbench.config.runtime_info import GeneralInfoReader

    _, _, cfg, expected = _fixture(tmp_path, monkeypatch)
    main, references, _ = build_legacy_namelists(cfg)
    for name, (path, expected_value) in expected.items():
        source = SOURCES[name]
        section = references[name]
        assert not section.get(f"{source}_fulllist")
        assert section[f"{source}_prefix"] == path.stem
        sim = {
            "Sim_data_type": sim_type,
            "Sim_varname": name,
            "Sim_syear": 2001,
            "Sim_eyear": 2001,
            "Sim_tim_res": "Day",
        }
        if sim_type == "stn":
            csv = tmp_path / "sim.csv"
            csv.write_text("ID,SYEAR,EYEAR,LON,LAT,DIR\n0002,2001,2001,-73,43,sim.nc\n")
            sim["Sim_fulllist"] = str(csv)
        info = GeneralInfoReader(main, {"general": {}, name: sim}, references, [], [], [], [], name, "Sim", source)
        rows = read_station_csv(info.ref_fulllist)
        assert rows["ID"].tolist() == (["0002"] if sim_type == "stn" else ["0001", "0002"])
        assert "ref_fulllist namelist error" not in caplog.text
        assert "Custom filter for OpenBench_" not in caplog.text
        selected_path = Path(rows.iloc[-1]["ref_dir"])
        assert selected_path == path
        processor = StationDatasetProcessing.__new__(StationDatasetProcessing)
        processor.ref_varname = section[f"{source}_varname"]
        with xr.open_dataset(selected_path) as dataset:
            selected = processor._select_merged_station_data(dataset, rows.iloc[-1], "ref")
            assert selected[processor.ref_varname].item() == expected_value


def test_profile_rescan_keeps_each_variable_file_without_station_lists(tmp_path, monkeypatch):
    root, registry, _, expected = _fixture(tmp_path, monkeypatch)
    for path, _ in expected.values():
        path.with_name("._" + path.name).write_bytes(b"AppleDouble metadata, not a NetCDF dataset")
    profiles = yaml.safe_load(Path(scanner.__file__).with_name("reference_profiles.yaml").read_text())
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", profiles)
    combined_list_calls = []

    def forbid_combined_list(*args, **kwargs):
        combined_list_calls.append((args, kwargs))
        raise AssertionError("Variable-specific lists must not be replaced by a combined station list")

    monkeypatch.setattr(scanner, "generate_station_list", forbid_combined_list)
    variants = [variant for group in scanner.scan_reference_directory(root) for variant in group.variants.values()]
    assert {variant.registry_name for variant in variants} == set(SOURCES.values())
    assert len(variants) == len(SOURCES)
    assert all(v.file_count == 1 for v in variants)
    catalog = tmp_path / "rescanned.yaml"
    scanner.register_scanned_datasets_batch(variants, catalog_path=catalog)
    # Old remote scanners may also supply a combined, unfiltered list.
    variants[0].remote_fulllist = "/remote/combined.csv"
    scanner.register_scanned_datasets_batch(variants, catalog_path=catalog)
    assert not combined_list_calls
    entries = yaml.safe_load(catalog.read_text())
    for name, (path, _) in expected.items():
        raw = entries[SOURCES[name]]
        assert not raw.get("fulllist")
        reference = manager._build_reference(raw)
        assert list(reference.variables) == [name]
        mapping = reference.variables[name]
        assert mapping.fulllist == registry.get_reference(SOURCES[name]).variables[name].fulllist
        assert not mapping.fulllist
        assert mapping.prefix == path.stem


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
        assert station_list.ref_dir.nunique() == 1
        for station_id, station_path, value in zip(ids, station_list["ref_dir"], values):
            assert Path(station_path).parent.name == f"{path.stem}_{item}_CaMa"
            with xr.open_dataset(station_path) as station:
                assert station[item].sel(station=station_id).item() == value


@pytest.mark.parametrize("model_name", ["CaMa", "CaMaFlood"])
def test_cama_models_map_resopsus_reservoir_storage(tmp_path, model_name):
    model = manager.RegistryManager(user_dir=tmp_path).get_model(model_name)
    mapping = model.variables["Dam_Water_Storage"]
    assert (mapping.varname, mapping.varunit) == ("damsto", "m3")
    assert "Dam_Storage" not in model.variables


def test_new_reference_catalog_excludes_unqualified_records_and_runoff(tmp_path):
    from openbench.data.registry.station_names import is_station_product

    registry = manager.RegistryManager(user_dir=tmp_path / "registry")
    references = [reference for reference in registry.list_references() if is_station_product(reference.name)]
    assert set(SOURCES.values()) <= {ref.name for ref in references}
    assert "OpenBench_Snowfall_30min" not in {ref.name for ref in references}
    filenames = [next(iter(ref.variables.values())).prefix for ref in references]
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
        assert reference.name.startswith("OpenBench_")
        assert len({mapping.prefix for mapping in reference.variables.values()}) == 1
        parts = Path(reference.root_dir).parts
        assert parts[parts.index("Station") + 1] in {"Water", "Heat", "Bio", "Lake", "Anth", "Composite", "Meteo"}
        for mapping in reference.variables.values():
            assert not mapping.fulllist
            stem = mapping.prefix.removesuffix("_full")
            if not stem.startswith("OpenBench_"):
                stem = f"OpenBench_{stem}_Daily"
            if filenames.count(mapping.prefix) == 1:
                assert reference.name == stem
            else:
                assert reference.name.startswith(stem + "_")
        assert not any(source in reference.name for source in forbidden_sources)
        assert not forbidden_variables.intersection(reference.variables)


def test_category_scan_ignores_received_record_directories(tmp_path, monkeypatch):
    root, _, _, _ = _fixture(tmp_path, monkeypatch)
    profiles = yaml.safe_load(Path(scanner.__file__).with_name("reference_profiles.yaml").read_text())
    ignored = [
        profile["scan"]["root_sub_dir"] for name, profile in profiles.items() if name.startswith("OpenBench_Received_")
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
    assert {variant.registry_name for variant in variants} == set(SOURCES.values())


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


def test_profiled_children_and_release_copies_are_not_new_station_datasets(tmp_path):
    station = tmp_path / "Station"
    wtd = station / "Water/Water_Table_Depth/USGS"
    for period in ("Daily", "Monthly"):
        path = wtd / period.lower() / f"OpenBench_Water_Table_Depth_{period}_full.nc"
        path.parent.mkdir(parents=True)
        path.touch()
    release = station / "Composite/OpenBench_FLUX/releases/v1"
    release.mkdir(parents=True)
    (release / "backup.nc").touch()
    skipped: list[scanner.ScanSkip] = []
    groups = scanner.scan_reference_directory(station, on_skip=skipped.append)
    assert not skipped
    assert {g.base_name for g in groups} == {"OpenBench_Water_Table_Depth_Daily", "OpenBench_Water_Table_Depth_Monthly"}
    (wtd / "other").mkdir()
    (wtd / "other/obs.nc").touch()
    assert "USGS" in {g.base_name for g in scanner.scan_reference_directory(station)}


def test_validate_station_products_checks_compute_dependencies(tmp_path):
    path = tmp_path / "OpenBench_Demo_Daily_full.nc"
    xr.Dataset(
        {"a": (("station", "time"), [[1.0]]), "b": (("station", "time"), [[2.0]])},
        coords={"station_id": ("station", ["001"]), "time": pd.date_range("2001-01-01", periods=1)},
    ).to_netcdf(path)
    desc = {
        "name": "OpenBench_Demo_Daily",
        "data_type": "stn",
        "root_dir": str(tmp_path),
        "prefix": "OpenBench_Demo_Daily_full",
        "variables": {
            "Net_Radiation": {"varname": "virtual_rn", "compute": "ds['a'] + ds['b']"},
            "Sensible_Heat": {"varname": "virtual_h", "compute": "ds['a'] + ds['missing_field']"},
        },
    }
    with pytest.raises(scanner.InvalidStationProduct, match="Sensible_Heat"):
        scanner.validate_station_products(desc, scanned=False)
    scanner.validate_station_products(desc, scanned=True)
    assert list(desc["variables"]) == ["Net_Radiation"]
