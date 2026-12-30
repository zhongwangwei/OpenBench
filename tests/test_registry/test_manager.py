"""Tests for RegistryManager."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import openbench.cli.check as check_module
import openbench.config as config_module
import openbench.data.registry.manager as registry_manager_module
from openbench.config.adapter import build_legacy_namelists
from openbench.config.schema import (
    ComparisonConfig,
    EvaluationConfig,
    OpenBenchConfig,
    ProjectConfig,
    ReferenceConfig,
    SimulationEntry,
)
from openbench.data.registry.manager import RegistryManager, _auto_resolve_variant
from openbench.data.registry.schema import ModelProfile, ReferenceDataset, VariableMapping
from openbench.util.names import canonical_variable_name


def _load_builtin_yaml(filename: str) -> dict:
    import yaml

    path = registry_manager_module.REGISTRY_DIR / filename
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _load_legacy_yaml_dir(dirname: str) -> dict[str, dict]:
    import yaml

    root = _legacy_openbench_wei_root() / "nml" / "nml-yaml" / dirname
    if not root.exists():
        pytest.skip(f"legacy OpenBench-wei definitions not available: {root}")

    return {path.stem: yaml.safe_load(path.read_text(encoding="utf-8")) or {} for path in sorted(root.glob("*.yaml"))}


def _legacy_openbench_wei_root() -> Path:
    return Path(__file__).resolve().parents[2] / "bk" / "external" / "OpenBench-wei"


def _legacy_variable_names(data: dict) -> set[str]:
    return {
        _canonical_variable_name(name)
        for name, value in data.items()
        if name != "general" and isinstance(value, dict) and ("varname" in value or "varunit" in value)
    }


def _canonical_variable_name(name: str) -> str:
    legacy_canopy_name = "Canopy_" + "Interception"
    renamed = {
        legacy_canopy_name: "Canopy_Evaporation",
    }
    return canonical_variable_name(renamed.get(name, name))


def _catalog_variable_names(data: dict) -> set[str]:
    return {_canonical_variable_name(name) for name in data.get("variables", {})}


def _reference_entry_for_legacy_lowres(catalog: dict, legacy_name: str) -> str | None:
    aliases = {
        "CRU_TS_4.08_LowRes_Precipitation": "CRU_TS_4.08_LowRes",
        "GIEMS-MC": "GIEMS-MC_v1.1_LowRes",
    }
    candidates = [
        aliases.get(legacy_name),
        legacy_name,
        f"{legacy_name}_LowRes",
        f"{legacy_name.replace('-', '_')}_LowRes",
    ]
    return next((name for name in candidates if name and name in catalog), None)


def test_builtin_reference_catalog_includes_legacy_lowres_variable_definitions():
    catalog = _load_builtin_yaml("reference_catalog.yaml")
    missing_entries = []
    missing_variables = {}

    for legacy_name, legacy_data in _load_legacy_yaml_dir("Ref_variables_definition_LowRes").items():
        entry_name = _reference_entry_for_legacy_lowres(catalog, legacy_name)
        if entry_name is None:
            missing_entries.append(legacy_name)
            continue

        missing = _legacy_variable_names(legacy_data) - _catalog_variable_names(catalog[entry_name])
        if missing:
            missing_variables[f"{legacy_name}->{entry_name}"] = sorted(missing)

    assert missing_entries == []
    assert missing_variables == {}


def test_lowres_aliases_use_current_reference_tree_subdirs():
    catalog = _load_builtin_yaml("reference_catalog.yaml")

    expected_subdirs = {
        ("AH4GUC_LowRes", "Urban_Anthropogenic_Heat_Flux"): "Anth/Urban/AH4GUC",
        ("ERA5LAND_LowRes", "Surface_Wind_Speed"): "Meteo/Surface_Wind_Speed/ERA5LAND",
        ("ETMonitor_LowRes", "Urban_Latent_Heat_Flux"): "Anth/Urban/ETMonitor",
        ("GGMSEUD_LowRes", "Total_Irrigation_Amount"): "Anth/Crop/GGMSEUD",
        ("GIWUED_LowRes", "Total_Irrigation_Amount"): "Anth/Crop/GIWUED",
        ("GLEAM_v4.2a_LowRes", "Canopy_Transpiration"): "Water/Canopy_Transpiration/GLEAM_v4.2a",
        ("GRFR_LowRes", "Total_Runoff"): "Water/Total_Runoff/GRFR",
        ("MCD43A3_LowRes", "Urban_Albedo"): "Anth/Urban/MCD43A3",
        ("MODIS_LST_LowRes", "Urban_Surface_Temperature"): "Anth/Urban/MODIS_LST",
        ("TEMP_Zhang_etal_2022_LowRes", "Urban_Air_Temperature_Max"): "Anth/Urban/TEMP_Zhang_etal_2022",
        ("TEMP_Zhang_etal_2022_LowRes", "Urban_Air_Temperature_Min"): "Anth/Urban/TEMP_Zhang_etal_2022",
        ("TRIMS_LowRes", "Urban_Surface_Temperature"): "Anth/Urban/TRIMS",
    }

    mismatches = {}
    for (entry_name, variable_name), expected in expected_subdirs.items():
        actual = catalog[entry_name]["variables"][variable_name].get("sub_dir")
        if actual != expected:
            mismatches[f"{entry_name}.{variable_name}"] = actual

    assert mismatches == {}


def test_builtin_reference_catalog_omits_scanner_placeholder_variables():
    catalog = _load_builtin_yaml("reference_catalog.yaml")
    placeholders = {
        "AH4GUC_LowRes": {"Urban"},
        "ETMonitor_LowRes": {"Urban"},
        "GGMSEUD_LowRes": {"Crop"},
        "GIWUED_LowRes": {"Crop"},
        "GRFR_LowRes": {"Runoff"},
        "MCD43A3_LowRes": {"Urban"},
        "MODIS_LST_LowRes": {"Urban"},
        "OpenBench_ResOpsUS_Storage_Daily": {"Dam"},
        "TEMP_Zhang_etal_2022_LowRes": {"Urban"},
        "TRIMS_LowRes": {"Urban"},
    }

    offenders = {
        name: sorted(disallowed & set(catalog[name].get("variables", {})))
        for name, disallowed in placeholders.items()
        if disallowed & set(catalog[name].get("variables", {}))
    }

    assert offenders == {}


def test_fluxnet_plumber2_does_not_advertise_latent_heat_as_evapotranspiration():
    """FLUXNET/PLUMBER2 Qle_cor is an energy flux, not an ET depth flux."""

    catalog = _load_builtin_yaml("reference_catalog.yaml")
    profiles = _load_builtin_yaml("reference_profiles.yaml")

    assert "Evapotranspiration" not in catalog["FLUXNET_PLUMBER2"]["variables"]
    assert "Evapotranspiration" not in profiles["FLUXNET_PLUMBER2"]["variables"]
    assert catalog["FLUXNET_PLUMBER2"]["variables"]["Latent_Heat"]["varname"] == "Qle_cor"
    assert catalog["FLUXNET_PLUMBER2"]["variables"]["Latent_Heat"]["varunit"].lower() == "w m-2"


def test_builtin_reference_catalog_includes_supported_legacy_station_variable_definitions():
    catalog = _load_builtin_yaml("reference_catalog.yaml")
    retired = {"CH4_FluxnetANN", "GEBA", "GRDC_daily", "HydroWeb", "LAI_Yuan2011", "ResOpsUS"}
    assert retired.isdisjoint(catalog)
    missing_entries = []
    missing_variables = {}

    for legacy_name, legacy_data in _load_legacy_yaml_dir("Ref_variables_definition_station").items():
        if legacy_name in retired:
            continue
        if legacy_name not in catalog:
            missing_entries.append(legacy_name)
            continue

        missing = _legacy_variable_names(legacy_data) - set(catalog[legacy_name].get("variables", {}))
        if missing:
            missing_variables[legacy_name] = sorted(missing)

    assert missing_entries == []
    assert missing_variables == {}


def test_plain_reference_profiles_do_not_override_scanned_file_paths():
    profiles = _load_builtin_yaml("reference_profiles.yaml")
    catalog = _load_builtin_yaml("reference_catalog.yaml")
    path_keys = {"sub_dir", "prefix", "suffix", "fulllist", "data_groupby"}
    # These profiles reuse the bundled native filename alongside the annual cache.
    annual_cache_profiles = {
        ("GPCPv3.2", "Precipitation"): "GPCPv3.2_LowRes",
        ("IMERG_v7_LowRes", "Precipitation"): "IMERG_v7_LowRes",
        ("SMAP_L4_MidRes", "Snow_Depth"): "SMAP_L4_MidRes",
    }
    offenders = {}

    for profile_name, profile in profiles.items():
        if not isinstance(profile, dict) or profile.get("scan"):
            continue
        for variable_name, variable in (profile.get("variables") or {}).items():
            if not isinstance(variable, dict):
                continue
            present = path_keys & variable.keys()
            dataset = annual_cache_profiles.get((profile_name, variable_name))
            if dataset and variable.get("prefix_fallback") == ["_zenodo_"]:
                native = catalog[dataset]["variables"][variable_name]
                present -= {key for key in present & {"prefix", "suffix"} if variable[key] == native[key]}
            if present:
                offenders[f"{profile_name}.{variable_name}"] = sorted(present)

    assert offenders == {}


def test_builtin_model_catalog_includes_legacy_model_variable_definitions():
    catalog = _load_builtin_yaml("model_catalog.yaml")
    missing_entries = []
    missing_variables = {}

    for legacy_name, legacy_data in _load_legacy_yaml_dir("Mod_variables_definition").items():
        if legacy_name == "empty":
            continue
        entry_name = {"TE": "Todays_Earth_Global", "CoLM2024": "CoLM"}.get(legacy_name, legacy_name)
        if entry_name not in catalog:
            missing_entries.append(legacy_name)
            continue

        missing = _legacy_variable_names(legacy_data) - _catalog_variable_names(catalog[entry_name])
        if missing:
            missing_variables[legacy_name] = sorted(missing)

    assert missing_entries == []
    assert missing_variables == {}


def test_reference_loader_skips_reserved_overlay_files(tmp_path, caplog):
    """reference_profiles.yaml belongs to scanner profiles, not reference entries."""
    import logging

    import yaml

    references_dir = tmp_path / "references"
    references_dir.mkdir()
    (references_dir / "reference_profiles.yaml").write_text(
        yaml.dump(
            {
                "DemoProfile": {
                    "variables": {
                        "Runoff": {"varname": "ro", "varunit": "mm day-1"},
                    }
                }
            }
        )
    )

    with caplog.at_level(logging.WARNING):
        RegistryManager(user_dir=tmp_path)

    assert "reference_profiles.yaml" not in caplog.text


def test_reference_station_matching_fixed_limits_are_ignored_with_warning(tmp_path, caplog, monkeypatch):
    """Upstream area and allocation error limits are fixed, so catalog values are dropped."""
    import logging

    import yaml

    monkeypatch.setattr(registry_manager_module, "_IGNORED_STATION_MATCHING_WARNED", set())
    references_dir = tmp_path / "references"
    references_dir.mkdir()
    (references_dir / "reference_catalog.yaml").write_text(
        yaml.dump(
            {
                "RiverStn": {
                    "name": "RiverStn",
                    "category": "Water",
                    "data_type": "stn",
                    "tim_res": "Day",
                    "root_dir": str(tmp_path),
                    "station_matching": {
                        "method": "cama_allocation",
                        "dataset_file": "stations.nc",
                        "area_error_threshold": 0.1,
                        "min_uparea": 10.0,
                        "max_uparea": 5000.0,
                    },
                    "variables": {"Streamflow": {"varname": "Q", "varunit": "m3 s-1"}},
                }
            }
        )
    )

    with caplog.at_level(logging.WARNING):
        sm = RegistryManager(user_dir=tmp_path).get_reference("RiverStn").station_matching

    assert not hasattr(sm, "min_uparea")
    assert not hasattr(sm, "area_error_threshold")
    assert sm.max_uparea == 5000.0
    assert "station_matching.min_uparea=10.0 is ignored" in caplog.text
    assert "station_matching.area_error_threshold=0.1 is ignored" in caplog.text


def test_user_reference_overlay_partial_variable_update_preserves_existing_fields(tmp_path):
    import yaml

    references_dir = tmp_path / "references"
    references_dir.mkdir()
    (references_dir / "reference_catalog.yaml").write_text(
        yaml.safe_dump(
            {
                "CARE_LowRes": {
                    "variables": {
                        "Surface_Downward_LW_Radiation": {
                            "varunit": "PATCHED_UNIT",
                        }
                    }
                }
            }
        )
    )

    mgr = RegistryManager(user_dir=tmp_path)
    ref = mgr.get_reference("CARE_LowRes")
    mapping = ref.variables["Surface_Downward_LW_Radiation"]

    assert mapping.varname == "LWDR"
    assert mapping.varunit == "PATCHED_UNIT"
    assert mapping.sub_dir == "Heat/Surface_Downward_LW_Radiation/CARE"


def test_user_reference_overlay_empty_new_variable_uses_blank_varname(tmp_path):
    import yaml

    references_dir = tmp_path / "references"
    references_dir.mkdir()
    (references_dir / "reference_catalog.yaml").write_text(
        yaml.safe_dump(
            {
                "CARE_LowRes": {
                    "variables": {
                        "Custom_Diagnostic": {},
                    }
                }
            }
        )
    )

    mgr = RegistryManager(user_dir=tmp_path)
    ref = mgr.get_reference("CARE_LowRes")
    mapping = ref.variables["Custom_Diagnostic"]

    assert mapping.varname == ""
    assert mapping.varunit == ""


def test_user_model_overlay_partial_variable_update_preserves_existing_fields(tmp_path):
    import yaml

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "model_catalog.yaml").write_text(
        yaml.safe_dump(
            {
                "CoLM2024": {
                    "variables": {
                        "Gross_Primary_Productivity": {
                            "varunit": "PATCHED_UNIT",
                        }
                    }
                }
            }
        )
    )

    mgr = RegistryManager(user_dir=tmp_path)
    model = mgr.get_model("CoLM2024")
    mapping = model.variables["Gross_Primary_Productivity"]

    assert mapping.varname == "f_gpp"
    assert mapping.varunit == "PATCHED_UNIT"
    assert mapping.fallbacks[0].varname == "f_assim"


def test_user_model_overlay_empty_new_variable_uses_blank_varname(tmp_path):
    import yaml

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "model_catalog.yaml").write_text(
        yaml.safe_dump(
            {
                "CoLM2024": {
                    "variables": {
                        "Custom_Diagnostic": {},
                    }
                }
            }
        )
    )

    mgr = RegistryManager(user_dir=tmp_path)
    model = mgr.get_model("CoLM2024")
    mapping = model.variables["Custom_Diagnostic"]

    assert mapping.varname == ""
    assert mapping.varunit == ""


def test_user_model_overlay_delete_variables_tombstone_removes_bundled_variable(tmp_path):
    import yaml

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "model_catalog.yaml").write_text(yaml.safe_dump({"CoLM2024": {"_delete_variables": ["Snow_Depth"]}}))

    mgr = RegistryManager(user_dir=tmp_path)
    model = mgr.get_model("CoLM2024")

    assert "Snow_Depth" not in model.variables
    assert "Evapotranspiration" in model.variables


def test_save_model_rejects_case_insensitive_catalog_conflict(tmp_path, monkeypatch):
    import yaml

    catalog_path = tmp_path / "model_catalog.yaml"
    catalog_path.write_text(
        yaml.safe_dump(
            {
                "MyModel": {
                    "name": "MyModel",
                    "description": "demo",
                    "data_type": "grid",
                    "tim_res": "Month",
                    "variables": {"Runoff": {"varname": "ro", "varunit": "mm"}},
                }
            }
        )
    )
    monkeypatch.setattr(
        registry_manager_module,
        "get_writable_model_catalog_path",
        lambda: catalog_path,
    )
    mgr = RegistryManager(user_dir=tmp_path)
    profile = ModelProfile(
        name="mymodel",
        description="conflict",
        data_type="grid",
        tim_res="Month",
        variables={"Runoff": VariableMapping(varname="ro2", varunit="mm")},
    )

    with pytest.raises(ValueError, match="case-insensitive"):
        mgr.save_model("mymodel", profile)


def test_builtin_reference_catalog_has_no_developer_station_list_paths():
    catalog = _load_builtin_yaml("reference_catalog.yaml")
    bad = {
        name: data["fulllist"]
        for name, data in catalog.items()
        if isinstance(data, dict)
        and isinstance(data.get("fulllist"), str)
        and (
            data["fulllist"].startswith("/Volumes/")
            or "/src/openbench/data/registry/station_lists/" in data["fulllist"]
        )
    }

    assert bad == {}


def test_packaged_station_lists_do_not_embed_developer_absolute_paths():
    root = registry_manager_module.REGISTRY_DIR / "station_lists"
    bad = {}
    for path in sorted(root.glob("*.csv")):
        text = path.read_text(encoding="utf-8")
        matches = [needle for needle in ("/Volumes/", "/Users/", "/tera11/") if needle in text]
        if matches:
            bad[path.name] = matches

    assert bad == {}


def test_gleam_plain_profile_keeps_paths_in_catalog_variants_only():
    catalog = _load_builtin_yaml("reference_catalog.yaml")
    profiles = _load_builtin_yaml("reference_profiles.yaml")

    assert "sub_dir" not in profiles["GLEAM_v4.2a"]["variables"]["Open_Water_Evaporation"]
    profile_subdir = "Water/Open_Water_Evaporation/GLEAM_v4.2a"
    catalog_subdirs = {
        variant: catalog[variant]["variables"]["Open_Water_Evaporation"]["sub_dir"]
        for variant in ("GLEAM_v4.2a_LowRes", "GLEAM_v4.2a_MidRes")
    }

    assert catalog_subdirs == {
        "GLEAM_v4.2a_LowRes": profile_subdir,
        "GLEAM_v4.2a_MidRes": profile_subdir,
    }


def test_station_catalog_entries_have_a_station_list_matching_or_scan_profile():
    catalog = _load_builtin_yaml("reference_catalog.yaml")
    profiles = _load_builtin_yaml("reference_profiles.yaml")
    retired = {"CH4_FluxnetANN", "GEBA", "LAI_Yuan2011", "ResOpsUS", "HydroWeb"}
    assert retired.isdisjoint(catalog)
    assert retired.isdisjoint(profiles)
    incomplete = []

    for name, data in catalog.items():
        if not isinstance(data, dict) or data.get("data_type") != "stn":
            continue
        has_station_source = data.get("fulllist") or data.get("station_matching")
        scan_layout = (profiles.get(name, {}).get("scan") or {}).get("layout")
        can_generate_station_list = scan_layout in {"station_direct", "station_shared_files"}
        if not has_station_source and not can_generate_station_list:
            incomplete.append(name)

    assert incomplete == []


def test_station_matching_is_only_configured_for_station_matched_items():
    from openbench.data.station_matcher import is_station_matched_item

    offenders = {}

    for filename in ("reference_catalog.yaml", "reference_profiles.yaml"):
        entries = _load_builtin_yaml(filename)
        offenders[filename] = [
            name
            for name, data in entries.items()
            if isinstance(data, dict)
            and data.get("station_matching")
            and not any(is_station_matched_item(item) for item in (data.get("variables") or {}))
        ]

    assert offenders == {
        "reference_catalog.yaml": [],
        "reference_profiles.yaml": [],
    }


@pytest.mark.parametrize("filename", ["reference_catalog.yaml", "reference_profiles.yaml"])
def test_builtin_streamflow_station_sources(filename):
    entries = _load_builtin_yaml(filename)
    assert {name for name, entry in entries.items() if "Streamflow" in entry.get("variables", {})} == {
        "OpenBench_Streamflow_Hourly",
        "OpenBench_Streamflow_Daily",
        "OpenBench_Streamflow_Monthly",
        "OpenBench_Streamflow_Lite_Daily",
        "OpenBench_Streamflow_Lite_Monthly",
        "USGS_PR_Hourly",
    }


def test_streamflow_aggregate_entries_use_existing_station_matching_aliases():
    catalog = _load_builtin_yaml("reference_catalog.yaml")
    profiles = _load_builtin_yaml("reference_profiles.yaml")
    expected = {
        "OpenBench_Streamflow_Hourly": (
            "Station/Water/StreamFlow/Hourly",
            "OpenBench_Streamflow_Hourly_full.nc",
        ),
        "OpenBench_Streamflow_Monthly": (
            "Station/Water/StreamFlow/Monthly",
            "OpenBench_Streamflow_Monthly_full.nc",
        ),
    }

    removed_aliases = {
        "Daily",
        "Hourly",
        "Monthly",
        "FLUX_PLUMBER2",
        "FLUX_PLUMBER3",
        "MSWEP_MidRes",
        "MSWX_MidRes",
    }
    assert removed_aliases.isdisjoint(catalog)
    assert removed_aliases.isdisjoint(profiles)

    for name, (root_suffix, dataset_file) in expected.items():
        entry = catalog[name]
        assert "fulllist" not in entry
        assert entry["root_dir"] == f"${{OPENBENCH_REF_ROOT}}/{root_suffix}"
        assert entry["station_matching"]["dataset_file"] == dataset_file
        assert profiles[name]["station_matching"]["dataset_file"] == dataset_file


def test_promoted_reference_scan_entries_are_bundled_and_portable():
    catalog = _load_builtin_yaml("reference_catalog.yaml")
    expected = {
        "ET_Xu_etal_2025_0p25_MidRes": ("grid", "${OPENBENCH_REF_ROOT}/Grid/MidRes", ["Evapotranspiration"]),
        "MSWEP_0p25_MidRes": ("grid", "${OPENBENCH_REF_ROOT}/Grid/MidRes", ["Precipitation"]),
        "MSWX_LowRes": (
            "grid",
            "${OPENBENCH_REF_ROOT}/Grid/LowRes",
            [
                "Surface_Downward_LW_Radiation",
                "Surface_Downward_SW_Radiation",
                "Diurnal_Max_Temperature",
                "Diurnal_Min_Temperature",
                "Surface_Air_Temperature",
                "Surface_Specific_Humidity",
                "Surface_Wind_Speed",
                "Precipitation",
            ],
        ),
        "MSWX_0p25_MidRes": (
            "grid",
            "${OPENBENCH_REF_ROOT}/Grid/MidRes",
            [
                "Surface_Downward_LW_Radiation",
                "Surface_Downward_SW_Radiation",
                "Diurnal_Max_Temperature",
                "Diurnal_Min_Temperature",
                "Surface_Air_Temperature",
                "Surface_Specific_Humidity",
                "Surface_Wind_Speed",
                "Precipitation",
            ],
        ),
    }

    for name, (data_type, root_dir, variables) in expected.items():
        entry = catalog[name]
        assert entry["data_type"] == data_type
        assert entry["root_dir"] == root_dir
        assert sorted(entry["variables"]) == sorted(variables)


def test_formal_reference_scan_entries_are_bundled_and_profiled():
    catalog = _load_builtin_yaml("reference_catalog.yaml")
    profiles = _load_builtin_yaml("reference_profiles.yaml")
    expected = {
        "OpenBench_FLUX_30min": (
            "stn",
            "30min",
            "${OPENBENCH_REF_ROOT}/Station/Composite/OpenBench_FLUX/30min",
            "Station/Composite/OpenBench_FLUX/30min",
            ["Latent_Heat", "Net_Ecosystem_Exchange", "Precipitation", "Surface_Air_Temperature"],
        ),
        "OpenBench_FLUX_Hourly": (
            "stn",
            "Hour",
            "${OPENBENCH_REF_ROOT}/Station/Composite/OpenBench_FLUX/hourly",
            "Station/Composite/OpenBench_FLUX/hourly",
            ["Latent_Heat", "Net_Ecosystem_Exchange", "Precipitation", "Surface_Air_Temperature"],
        ),
        "OpenBench_FLUX_Daily": (
            "stn",
            "Day",
            "${OPENBENCH_REF_ROOT}/Station/Composite/OpenBench_FLUX/daily",
            "Station/Composite/OpenBench_FLUX/daily",
            ["Latent_Heat", "Net_Ecosystem_Exchange", "Precipitation", "Surface_Air_Temperature"],
        ),
        "OpenBench_FLUX_Daily_Benchmark": (
            "stn",
            "Day",
            "${OPENBENCH_REF_ROOT}/Station/Composite/OpenBench_FLUX/daily_benchmark",
            "Station/Composite/OpenBench_FLUX/daily_benchmark",
            ["Latent_Heat", "Net_Ecosystem_Exchange", "Precipitation", "Surface_Air_Temperature"],
        ),
        "OpenBench_FLUX_Hourly_Benchmark": (
            "stn",
            "Hour",
            "${OPENBENCH_REF_ROOT}/Station/Composite/OpenBench_FLUX/hourly_benchmark",
            "Station/Composite/OpenBench_FLUX/hourly_benchmark",
            ["Latent_Heat", "Net_Ecosystem_Exchange", "Precipitation", "Surface_Air_Temperature"],
        ),
        "OpenBench_FLUX_Monthly_Benchmark": (
            "stn",
            "Month",
            "${OPENBENCH_REF_ROOT}/Station/Composite/OpenBench_FLUX/monthly_benchmark",
            "Station/Composite/OpenBench_FLUX/monthly_benchmark",
            ["Latent_Heat", "Net_Ecosystem_Exchange", "Precipitation", "Surface_Air_Temperature"],
        ),
        "UrbanFlux_30min": (
            "stn",
            "30min",
            "${OPENBENCH_REF_ROOT}/Station/Anth/Urban/UrbanFlux/30min",
            "Station/Anth/Urban/UrbanFlux/30min",
            ["Latent_Heat", "Urban_Latent_Heat_Flux", "Precipitation", "Surface_Air_Temperature"],
        ),
        "UrbanFlux_Hourly": (
            "stn",
            "Hour",
            "${OPENBENCH_REF_ROOT}/Station/Anth/Urban/UrbanFlux/hourly",
            "Station/Anth/Urban/UrbanFlux/hourly",
            ["Latent_Heat", "Urban_Latent_Heat_Flux", "Precipitation", "Surface_Air_Temperature"],
        ),
        "UrbanFlux_Daily": (
            "stn",
            "Day",
            "${OPENBENCH_REF_ROOT}/Station/Anth/Urban/UrbanFlux/daily",
            "Station/Anth/Urban/UrbanFlux/daily",
            ["Latent_Heat", "Urban_Latent_Heat_Flux", "Precipitation", "Surface_Air_Temperature"],
        ),
        "LAI_Yuan2011_8Day": (
            "stn",
            "8Day",
            "${OPENBENCH_REF_ROOT}/Station/Bio/Leaf_Area_Index/Yuan2011/8day",
            "Station/Bio/Leaf_Area_Index/Yuan2011/8day",
            ["Leaf_Area_Index"],
        ),
        "LAI_Yuan2011_Monthly": (
            "stn",
            "Month",
            "${OPENBENCH_REF_ROOT}/Station/Bio/Leaf_Area_Index/Yuan2011/monthly",
            "Station/Bio/Leaf_Area_Index/Yuan2011/monthly",
            ["Leaf_Area_Index"],
        ),
        "Transpiration_OpenBench_Daily": (
            "stn",
            "Day",
            "${OPENBENCH_REF_ROOT}/Station/Water/Transpiration",
            "Station/Water/Transpiration",
            ["Canopy_Transpiration"],
        ),
        "Transpiration_SAPFLUXNET_Daily": (
            "stn",
            "Day",
            "${OPENBENCH_REF_ROOT}/Station/Water/Transpiration/SAPFLUXNET",
            "Station/Water/Transpiration/SAPFLUXNET",
            ["Canopy_Transpiration"],
        ),
        "Rodai2025_NPP": (
            "stn",
            "Year",
            "${OPENBENCH_REF_ROOT}/Station/Bio/Net_Primary_Production/Rodai2025",
            "Station/Bio/Net_Primary_Production/Rodai2025",
            ["Net_Primary_Production"],
        ),
        "G_REALM_LakeLevel": (
            "stn",
            "mixed",
            "${OPENBENCH_REF_ROOT}/Station/Lake/Lake_Level/G_REALM",
            "Station/Lake/Lake_Level/G_REALM",
            ["Lake_Water_Level"],
        ),
        "GLAST_LakeSurfaceWaterTemperature": (
            "stn",
            "Day",
            "${OPENBENCH_REF_ROOT}/Station/Lake/Lake_Surface_Water_Temperature/GLAST",
            "Station/Lake/Lake_Surface_Water_Temperature/GLAST",
            ["Lake_Surface_Water_Temperature"],
        ),
        "ReaLSAT_LakeArea": (
            "stn",
            "Month",
            "${OPENBENCH_REF_ROOT}/Station/Lake/Lake_Area/ReaLSAT",
            "Station/Lake/Lake_Area/ReaLSAT",
            ["Lake_Water_Area"],
        ),
        "Rn-Xu2022_0p25_MidRes": (
            "grid",
            "Day",
            "${OPENBENCH_REF_ROOT}/Grid/MidRes",
            "Grid/MidRes/Heat/Net_Radiation/Rn-Xu2022",
            ["Net_Radiation"],
        ),
    }

    for name, (data_type, tim_res, root_dir, profile_root, variables) in expected.items():
        entry = catalog[name]
        profile = profiles[name.removesuffix("_MidRes")]
        assert entry["data_type"] == data_type
        assert entry["tim_res"] == tim_res
        assert entry["root_dir"] == root_dir
        assert profile["scan"]["root_sub_dir"] == profile_root
        if data_type == "stn":
            assert "station_matching" not in entry
            assert "station_matching" not in profile
        for variable in variables:
            assert variable in entry["variables"]
            assert variable in profile["variables"]
        if name == "Rodai2025_NPP":
            assert entry["variables"]["Net_Primary_Production"]["varname"] == "NPP_total_best"
            assert profile["variables"]["Net_Primary_Production"]["varname"] == "NPP_total_best"
        if name == "G_REALM_LakeLevel":
            assert profile["scan"]["file_glob"] == "OpenBench_LAKE_mixed_G-REALM_LakeLevel.nc"
            assert entry["variables"]["Lake_Water_Level"]["varname"] == "LakeLevel"
            assert profile["variables"]["Lake_Water_Level"]["varname"] == "LakeLevel"
        if name == "GLAST_LakeSurfaceWaterTemperature":
            assert profile["scan"]["file_glob"] == "OpenBench_LAKE_daily_GLAST_LakeSurfaceWaterTemperature.nc"
            assert entry["variables"]["Lake_Surface_Water_Temperature"]["varname"] == "LakeSurfaceWaterTemperature"
            assert profile["variables"]["Lake_Surface_Water_Temperature"]["varname"] == "LakeSurfaceWaterTemperature"
        if name == "ReaLSAT_LakeArea":
            assert profile["scan"]["file_glob"] == "OpenBench_LAKE_monthly_ReaLSAT_LakeArea.nc"
            assert entry["variables"]["Lake_Water_Area"]["varname"] == "LakeArea"
            assert profile["variables"]["Lake_Water_Area"]["varname"] == "LakeArea"


@pytest.mark.parametrize("resolution", ["LowRes", "MidRes"])
def test_gleam_raw_composite_is_ignored_because_standardized_entry_exists(resolution):
    catalog = _load_builtin_yaml("reference_catalog.yaml")
    profiles = _load_builtin_yaml("reference_profiles.yaml")

    # Ignore hints are not registrations and remain useful if old originals still exist.
    guard = f"GLEAM_v4.2a_{resolution}_RawComposite"
    assert profiles[guard]["scan"] == {
        "layout": "ignore",
        "root_sub_dir": f"Grid/{resolution}/Composite/GLEAM_v4.2",
    }
    assert guard not in catalog
    assert "scan" not in profiles["GLEAM_v4.2a"]
    assert all("child" not in var for var in profiles["GLEAM_v4.2a"]["variables"].values())

    entry = catalog[f"GLEAM_v4.2a_{resolution}"]
    assert entry["root_dir"] == "${OPENBENCH_REF_ROOT}/Grid/" + resolution
    assert entry["variables"]["Evapotranspiration"]["sub_dir"] == "Water/Evapotranspiration/GLEAM_v4.2a"
    assert entry["variables"]["Canopy_Transpiration"]["sub_dir"] == "Water/Canopy_Transpiration/GLEAM_v4.2a"


def test_expand_env_path_uses_persisted_reference_root_when_env_unset(
    tmp_path: Path,
    monkeypatch,
    caplog,
):
    import logging

    import yaml

    home = tmp_path / "home"
    settings_dir = home / ".openbench"
    settings_dir.mkdir(parents=True)
    (settings_dir / "settings.yaml").write_text(yaml.safe_dump({"reference_root": str(tmp_path / "Reference")}))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("OPENBENCH_REF_ROOT", raising=False)
    registry_manager_module._UNRESOLVED_ENV_VARS_WARNED.clear()

    with caplog.at_level(logging.WARNING):
        expanded = registry_manager_module._expand_env_path(
            "${OPENBENCH_REF_ROOT}/Grid/LowRes",
            context="Demo.root_dir",
        )

    assert expanded.replace("\\", "/") == (tmp_path / "Reference" / "Grid" / "LowRes").as_posix()
    assert "OPENBENCH_REF_ROOT" not in caplog.text


def test_profile_station_matching_matches_catalog():
    """A rescan copies the profile's station_matching into the user catalog."""
    catalog = _load_builtin_yaml("reference_catalog.yaml")
    profiles = _load_builtin_yaml("reference_profiles.yaml")
    mismatches = {}

    for name, profile in profiles.items():
        if not isinstance(profile, dict) or name not in catalog:
            continue
        profile_matching = profile.get("station_matching")
        catalog_matching = catalog[name].get("station_matching")
        if profile_matching and catalog_matching and profile_matching != catalog_matching:
            mismatches[name] = {
                key: (profile_matching.get(key), catalog_matching.get(key))
                for key in set(profile_matching) | set(catalog_matching)
                if profile_matching.get(key) != catalog_matching.get(key)
            }

    assert mismatches == {}


def test_openbench_streamflow_profiles_find_full_or_dist_files():
    import fnmatch

    profiles = _load_builtin_yaml("reference_profiles.yaml")
    for res in ("Daily", "Hourly", "Monthly"):
        file_glob = profiles[f"OpenBench_Streamflow_{res}"]["scan"]["file_glob"]
        for kind in ("full", "dist"):
            assert fnmatch.fnmatch(f"OpenBench_Streamflow_{res}_{kind}.nc", file_glob), (res, kind)


def test_era5land_profile_covers_catalog_variables():
    catalog = _load_builtin_yaml("reference_catalog.yaml")
    profiles = _load_builtin_yaml("reference_profiles.yaml")

    catalog_variables = set()
    for variant in ("ERA5LAND_LowRes", "ERA5LAND_MidRes"):
        catalog_variables.update(catalog[variant]["variables"])

    profile_variables = set(profiles["ERA5LAND"]["variables"])
    assert catalog_variables <= profile_variables


def test_list_references():
    mgr = RegistryManager()
    refs = mgr.list_references()
    assert isinstance(refs, list)
    assert len(refs) >= 1
    names = [r.name for r in refs]
    assert {
        f"GLEAM_v{version}_{resolution}" for version in ("4.2a", "4.3a", "4.3b") for resolution in ("LowRes", "MidRes")
    } <= set(names)


@pytest.mark.parametrize("resolution,grid_res,tim_res", [("LowRes", 0.5, "Month"), ("MidRes", 0.25, "Day")])
@pytest.mark.parametrize("version,years", [("4.3a", [1980, 2025]), ("4.3b", [2003, 2025])])
def test_gleam_v43_catalog_and_candidates(tmp_path, resolution, grid_res, tim_res, version, years):
    mgr = RegistryManager(user_dir=tmp_path)
    name = f"GLEAM_v{version}_{resolution}"
    ref = mgr.get_reference(name)
    assert ref is not None
    assert ref.category == "Water"
    assert ref.data_type == "grid"
    assert list(ref.years) == years
    assert ref.grid_res == grid_res
    assert ref.tim_res == tim_res
    assert ref.data_groupby == "Year"
    catalog = _load_builtin_yaml("reference_catalog.yaml")
    assert catalog[name]["root_dir"] == f"${{OPENBENCH_REF_ROOT}}/Grid/{resolution}"
    expected = {
        "Bare_Soil_Evaporation": ("Eb", "mm day-1"),
        "Canopy_Evaporation": ("Ei", "mm day-1"),
        "Canopy_Transpiration": ("Et", "mm day-1"),
        "Evapotranspiration": ("E", "mm day-1"),
        "Open_Water_Evaporation": ("Ew", "mm day-1"),
        "Root_Zone_Soil_Moisture": ("SMrz", "m3 m-3"),
        "Surface_Soil_Moisture": ("SMs", "m3 m-3"),
        "Sensible_Heat": ("H", "W m-2"),
    }
    assert set(ref.variables) == (set(expected) - {"Bare_Soil_Evaporation"}) | {"Soil_Evaporation"}
    profile = _load_builtin_yaml("reference_profiles.yaml")[f"GLEAM_v{version}"]
    assert "scan" not in profile
    for variable, (varname, unit) in expected.items():
        canonical = "Soil_Evaporation" if variable == "Bare_Soil_Evaporation" else variable
        mapping = ref.variables[canonical]
        category = "Heat" if variable == "Sensible_Heat" else "Water"
        assert mapping.sub_dir == f"{category}/{variable}/GLEAM_v{version}"
        assert mapping.varname == varname
        assert mapping.varunit == unit
        assert mapping.prefix == f"{varname}_"
        assert mapping.suffix == f"_GLEAM_v{version}"
        assert profile["variables"][variable] == {"varname": varname, "varunit": unit}
        assert name in {candidate.name for candidate in mgr.references_for_variable(canonical)}
    assert name in {candidate.name for candidate in mgr.list_references()}
    assert mgr.get_resolution_variants(f"GLEAM_v{version}")[resolution].name == name
    assert mgr.get_reference(f"GLEAM_v{version}", sim_tim_res=tim_res, sim_grid_res=grid_res).name == name


def test_get_reference_exact():
    mgr = RegistryManager()
    ref = mgr.get_reference("GLEAM_v4.2a_LowRes")
    assert ref is not None
    assert ref.name == "GLEAM_v4.2a_LowRes"
    assert ref.data_type == "grid"
    assert "Evapotranspiration" in ref.variables
    assert ref.variables["Evapotranspiration"].varname == "E"


def test_fluxnet_plumber2_registry_preserves_legacy_tim_res_and_units():
    mgr = RegistryManager()
    ref = mgr.get_reference("FLUXNET_PLUMBER2")
    assert ref is not None
    assert ref.tim_res == "Hour"
    assert ref.variables["Surface_Upward_LW_Radiation"].varname == "LWup"
    assert ref.variables["Gross_Primary_Productivity"].varunit == "mumolCO2 m-2 s-1"
    assert ref.variables["Net_Ecosystem_Exchange"].varunit == "mumolCO2 m-2 s-1"
    assert "Ecosystem_Respiration" not in ref.variables


def test_plumber2s_registry_preserves_legacy_carbon_flux_units():
    mgr = RegistryManager()
    ref = mgr.get_reference("PLUMBER2S")
    assert ref is not None
    assert ref.variables["Surface_Upward_LW_Radiation"].varname == "LWup"
    assert ref.variables["Gross_Primary_Productivity"].varunit == "mumolCO2 m-2 s-1"
    assert ref.variables["Net_Ecosystem_Exchange"].varunit == "mumolCO2 m-2 s-1"


def test_get_reference_auto_resolve():
    """Base name auto-resolves when sim context is provided."""
    mgr = RegistryManager()
    ref = mgr.get_reference("CARE", sim_tim_res="Month", sim_grid_res=0.25)
    assert ref is not None
    assert ref.name == "CARE_MidRes"


def test_get_reference_exact_variant_name_wins_over_auto_resolve():
    mgr = RegistryManager()
    ref = mgr.get_reference("CARE_LowRes", sim_tim_res="Month", sim_grid_res=0.25)
    assert ref is not None
    assert ref.name == "CARE_LowRes"


def test_get_reference_base_name_no_context(tmp_path):
    """Base name without sim context: returns exact match if exists, None otherwise."""
    mgr = RegistryManager(user_dir=tmp_path)
    standalone = replace(mgr._references["gleam_v4.2a_lowres"], name="GLEAM_v4.2a")
    mgr._references["gleam_v4.2a"] = standalone

    ref = mgr.get_reference("GLEAM_v4.2a")
    assert ref is standalone
    assert ref.name == "GLEAM_v4.2a"
    assert mgr.get_reference("TotallyFakeDataset") is None


def test_get_reference_base_name_requires_context_when_only_variants_exist():
    mgr = RegistryManager()
    assert mgr.get_reference("CARE") is None

    ref = mgr.get_reference("CARE", sim_tim_res="Month", sim_grid_res=0.25)
    assert ref is not None
    assert ref.name == "CARE_MidRes"


def test_get_reference_auto_resolve_prefers_lower_time_waste_on_spatial_tie():
    mgr = RegistryManager()
    mgr._references = {
        "demo_lowres": ReferenceDataset(
            name="Demo_LowRes",
            description="",
            category="Water",
            data_type="grid",
            tim_res="Month",
            data_groupby="Year",
            timezone=0,
            years=[2000, 2001],
            variables={},
            grid_res=0.25,
        ),
        "demo_midres": ReferenceDataset(
            name="Demo_MidRes",
            description="",
            category="Water",
            data_type="grid",
            tim_res="Day",
            data_groupby="Year",
            timezone=0,
            years=[2000, 2001],
            variables={},
            grid_res=0.25,
        ),
    }

    ref = mgr.get_reference("Demo", sim_tim_res="Month", sim_grid_res=0.25)
    assert ref is not None
    assert ref.name == "Demo_LowRes"


def test_check_scans_later_simulation_fallbacks_while_adapter_stops_at_first_entry(monkeypatch, tmp_path):
    s1 = tmp_path / "s1"
    s2 = tmp_path / "s2"
    s1.mkdir()
    s2.mkdir()
    for directory in (tmp_path, s1, s2):  # data named as preprocessing reads it (empty prefix/suffix)
        for year in (2000, 2001):
            (directory / f"{year}.nc").touch()
    cfg = OpenBenchConfig(
        project=ProjectConfig(name="fallback", output_dir="/out", years=[2000, 2001]),
        evaluation=EvaluationConfig(variables=["Evapotranspiration"]),
        reference=ReferenceConfig(sources={"Evapotranspiration": "CARE"}),
        simulation={
            "First": SimulationEntry(model="FirstModel", root_dir=str(s1)),
            "Second": SimulationEntry(
                model="SecondModel",
                root_dir=str(s2),
                tim_res="Month",
                grid_res=0.25,
            ),
        },
        comparison=ComparisonConfig(),
    )

    class CheckRegistryManager:
        def get_reference(self, name, sim_tim_res=None, sim_grid_res=None):
            check_calls.append((name, sim_tim_res, sim_grid_res))
            if sim_tim_res is None and sim_grid_res is None:
                return None
            return SimpleNamespace(
                name="CARE_MidRes",
                data_type="grid",
                tim_res=sim_tim_res,
                grid_res=sim_grid_res,
                root_dir=str(tmp_path),
                variables={"Evapotranspiration": SimpleNamespace(varname="E", varunit="mm")},
            )

        def get_resolution_variants(self, name):
            if name == "CARE":
                return {"MidRes": SimpleNamespace(name="CARE_MidRes", data_type="grid", tim_res="Month", grid_res=0.25)}
            return {}

    class AdapterRegistryManager:
        def get_reference(self, name, sim_tim_res=None, sim_grid_res=None):
            adapter_calls.append((name, sim_tim_res, sim_grid_res))
            return None

        def get_resolution_variants(self, name):
            return {}

        def get_model(self, name):
            return None

    check_calls = []
    adapter_calls = []

    check_mgr = CheckRegistryManager()
    adapter_mgr = AdapterRegistryManager()

    monkeypatch.setattr(config_module, "load_config", lambda _path: cfg)
    monkeypatch.setattr(config_module, "ConfigError", Exception)
    # check.py imports get_registry from registry_manager_module at call time
    monkeypatch.setattr(registry_manager_module, "get_registry", lambda: check_mgr)
    monkeypatch.setattr(check_module.click, "secho", lambda *args, **kwargs: None)
    monkeypatch.setattr(check_module.click, "echo", lambda *args, **kwargs: None)

    check_module.check.callback("/tmp/fallback.yaml")

    # adapter uses get_registry() too
    monkeypatch.setattr(registry_manager_module, "get_registry", lambda: adapter_mgr)

    main_nl, ref_nml, sim_nml = build_legacy_namelists(cfg)

    # check.py now always passes sim context (unified with adapter logic)
    assert check_calls == [
        ("CARE", "Month", 0.25),
    ]
    # After unification, adapter uses the same resolver as check — same resolution context
    assert adapter_calls == [("CARE", "Month", 0.25)]
    assert ref_nml["general"]["Evapotranspiration_ref_source"] == "CARE"
    assert sim_nml["Evapotranspiration"]["First_varname"] == "Evapotranspiration"
    assert main_nl["general"]["basename"] == "fallback"


def test_auto_resolve_variant_applies_time_filter_grid_priority_and_secondary_waste_penalty():
    variants = {
        "LowRes": ReferenceDataset(
            name="Demo_LowRes",
            description="",
            category="Water",
            data_type="grid",
            tim_res="Month",
            data_groupby="Year",
            timezone=0,
            years=[2000, 2001],
            variables={},
            grid_res=0.10,
        ),
        "MidRes": ReferenceDataset(
            name="Demo_MidRes",
            description="",
            category="Water",
            data_type="grid",
            tim_res="Day",
            data_groupby="Year",
            timezone=0,
            years=[2000, 2001],
            variables={},
            grid_res=0.50,
        ),
        "HigRes": ReferenceDataset(
            name="Demo_HigRes",
            description="",
            category="Water",
            data_type="grid",
            tim_res="Hour",
            data_groupby="Year",
            timezone=0,
            years=[2000, 2001],
            variables={},
            grid_res=0.25,
        ),
    }

    ref, reason = _auto_resolve_variant(variants, sim_tim_res="Day", sim_grid_res=0.25)
    assert ref is not None
    assert ref.name == "Demo_HigRes"
    assert reason  # should contain decision trace


def test_auto_resolve_variant_handles_climatology_time_resolution_aliases():
    variants = {
        "LowRes": ReferenceDataset(
            name="Demo_LowRes",
            description="",
            category="Water",
            data_type="grid",
            tim_res="Year",
            data_groupby="Year",
            timezone=0,
            years=[2000, 2001],
            variables={},
            grid_res=0.25,
        ),
        "MidRes": ReferenceDataset(
            name="Demo_MidRes",
            description="",
            category="Water",
            data_type="grid",
            tim_res="Month",
            data_groupby="Year",
            timezone=0,
            years=[2000, 2001],
            variables={},
            grid_res=0.25,
        ),
    }

    monthly, _ = _auto_resolve_variant(
        variants,
        sim_tim_res="climatology-month",
        sim_grid_res=0.25,
    )
    yearly, _ = _auto_resolve_variant(
        variants,
        sim_tim_res="climatology-year",
        sim_grid_res=0.25,
    )

    assert monthly.name == "Demo_MidRes"
    assert yearly.name == "Demo_LowRes"


def test_get_reference_not_found():
    mgr = RegistryManager()
    ref = mgr.get_reference("NonExistentDataset")
    assert ref is None


def test_list_models():
    mgr = RegistryManager()
    models = mgr.list_models()
    assert isinstance(models, list)
    assert len(models) >= 1
    names = [m.name for m in models]
    assert "CoLM" in names and "CoLM2024" not in names


def test_get_model():
    mgr = RegistryManager()
    model = mgr.get_model("CoLM2024")
    assert model is not None
    assert model.name == "CoLM"
    assert "Evapotranspiration" in model.variables
    assert model.variables["Evapotranspiration"].varname == "f_fevpa"


def test_legacy_colm_profile_matches_colm2024_runtime_mapping():
    mgr = RegistryManager()

    legacy = mgr.get_model("CoLM")
    modern = mgr.get_model("CoLM2024")

    assert legacy is not None
    assert modern is not None
    assert legacy.name == "CoLM"
    assert legacy.data_type == modern.data_type
    assert legacy.grid_res == modern.grid_res
    assert legacy.tim_res == modern.tim_res
    assert legacy.time_offset == modern.time_offset
    assert {name: mapping.to_dict() for name, mapping in legacy.variables.items()} == {
        name: mapping.to_dict() for name, mapping in modern.variables.items()
    }
    assert legacy.variables["Canopy_Evaporation"].compute == "ds['f_fevpl'] - ds['f_etr']"


def test_colm2024_routing_prefix_fallback_variables_include_unitcat_varnames():
    model = RegistryManager().get_model("CoLM2024")

    expected = {
        "Dam_Water_Elevation": ["f_sfcelv"],
        "Dam_Water_Storage": ["volresv"],
        "Depth_Of_Surface_Water": ["f_flddph"],
        "Inundation_Area": ["f_floodarea"],
        "Inundation_Fraction": ["f_floodfrc"],
        "River_Water_Level": ["f_sfcelv", "f_wdpth_ucat"],
        "Streamflow_Ocean": ["f_discharge_rivermouth"],
        "Total_Water_Storage": ["f_storge"],
    }

    for variable, fallback_names in expected.items():
        mapping = model.variables[variable]
        actual = [mapping.varname] + [fallback.varname for fallback in mapping.fallbacks or []]
        assert all(name in actual for name in fallback_names)
        assert mapping.prefix_fallback == ["_cama_", "_unitcat_"]


def test_registry_manager_normalizes_legacy_list_varnames_into_fallbacks(tmp_path: Path):
    # RegistryManager looks for user models at user_dir/models/model_catalog.yaml
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    catalog = models_dir / "model_catalog.yaml"
    catalog.write_text(
        """
LegacyModel:
  name: LegacyModel
  description: legacy list varname test
  data_type: grid
  grid_res: 0.5
  tim_res: Month
  variables:
    Runoff:
      varname:
        - runoff_primary
        - runoff_fallback
      varunit: mm day-1
""".strip()
    )

    mgr = RegistryManager(user_dir=tmp_path)
    model = mgr.get_model("LegacyModel")

    assert model is not None
    assert model.variables["Total_Runoff"].varname == "runoff_primary"
    assert model.variables["Total_Runoff"].fallbacks is not None
    assert [fb.varname for fb in model.variables["Total_Runoff"].fallbacks] == ["runoff_fallback"]
    assert model.variables["Total_Runoff"].fallbacks[0].varunit == "mm day-1"


def test_clm5_model_preserves_legacy_carbon_flux_mappings():
    mgr = RegistryManager()
    model = mgr.get_model("CLM5")
    assert model is not None
    assert model.variables["Gross_Primary_Productivity"].varunit == "g m-2 s-1"
    assert model.variables["Net_Ecosystem_Exchange"].varname == "NEE"
    assert model.variables["Net_Ecosystem_Exchange"].varunit == "g m-2 s-1"
    assert model.variables["Ecosystem_Respiration"].varname == "ER"
    assert model.variables["Ecosystem_Respiration"].varunit == "g m-2 s-1"


def test_bcc_avim_model_preserves_legacy_carbon_flux_placeholders():
    mgr = RegistryManager()
    model = mgr.get_model("BCC_AVIM")
    assert model is not None
    assert model.variables["Gross_Primary_Productivity"].varname == ""
    assert model.variables["Gross_Primary_Productivity"].varunit == "g m-2 s-1"
    assert model.variables["Ecosystem_Respiration"].varname == ""
    assert model.variables["Ecosystem_Respiration"].varunit == "mol m-2 s-1"


def test_get_model_not_found():
    mgr = RegistryManager()
    model = mgr.get_model("NonExistentModel")
    assert model is None


def test_registry_manager_initializes_last_resolve_reason(tmp_path):
    mgr = RegistryManager(user_dir=tmp_path / "does-not-exist")

    assert mgr.last_resolve_reason == ""


def test_references_for_variable():
    mgr = RegistryManager()
    refs = mgr.references_for_variable("Evapotranspiration")
    assert len(refs) >= 1
    assert any("GLEAM" in r.name for r in refs)


def test_references_for_unknown_variable():
    mgr = RegistryManager()
    refs = mgr.references_for_variable("UnknownVariable")
    assert refs == []


def test_get_resolution_variants():
    mgr = RegistryManager()
    variants = mgr.get_resolution_variants("GLEAM_v4.2a")
    assert isinstance(variants, dict)
    assert "LowRes" in variants


def test_delete_builtin_reference_writes_tombstone_and_survives_reload(tmp_path, monkeypatch):
    """Deleting a built-in-only reference must persist across a manager reload (M1)."""
    # Writable overlay path must match where __init__ merges the user catalog from:
    # <user_dir>/references/reference_catalog.yaml.
    refs_dir = tmp_path / "references"
    refs_dir.mkdir()
    catalog_path = refs_dir / "reference_catalog.yaml"
    monkeypatch.setattr(
        registry_manager_module,
        "get_writable_reference_catalog_path",
        lambda: catalog_path,
    )

    builtin = _load_builtin_yaml("reference_catalog.yaml")
    target = next(name for name, data in builtin.items() if isinstance(data, dict) and not data.get("_deleted"))

    mgr = RegistryManager(user_dir=tmp_path)
    assert mgr.get_reference(target) is not None

    mgr.delete_reference(target)
    assert mgr.get_reference(target) is None
    # A tombstone must have been written to the user overlay catalog.
    import yaml

    written = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    assert any(isinstance(v, dict) and v.get("_deleted") for v in written.values())

    # A fresh manager (reload) must NOT resurrect the deleted built-in reference.
    reloaded = RegistryManager(user_dir=tmp_path)
    assert reloaded.get_reference(target) is None


def test_user_reference_catalog_path_follows_openbench_home(tmp_path, monkeypatch):
    """The smoke-test parent and the registry child must agree on this layout."""
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))

    from openbench.data.registry.manager import user_reference_catalog_path

    expected = tmp_path / "home" / ".openbench" / "references" / "reference_catalog.yaml"
    assert user_reference_catalog_path() == expected


@pytest.mark.parametrize("legacy", ["TE", "TE-routing", "TE-Global"])
def test_todays_earth_has_one_profile_with_legacy_customizations(tmp_path, legacy):
    import yaml

    folder = tmp_path / "models"
    folder.mkdir()
    catalog = folder / "model_catalog.yaml"
    original = yaml.safe_dump({legacy: {"name": legacy, "description": "regional settings"}})
    catalog.write_text(original)
    registry = RegistryManager(user_dir=tmp_path)
    model = registry.get_model("Todays_Earth_Global")
    assert model is not None and model is registry.get_model(legacy)
    assert registry.model_write_target(legacy) == model.name == "Todays_Earth_Global"
    assert model.description == "regional settings"
    assert model.variables["Streamflow"].varname == "outflw"
    assert "Sensible_Heat" in model.variables
    assert catalog.read_text() == original


def test_todays_earth_canonical_overlay_keeps_legacy_variable_edits():
    from openbench.data.registry.manager import canonical_model_overlays

    legacy = {
        "TE": {"description": "old", "variables": {"Streamflow": {"varname": "q"}}},
        "Todays_Earth_Global": {"description": "new"},
    }
    assert canonical_model_overlays(legacy) == {
        "Todays_Earth_Global": {"description": "new", "variables": {"Streamflow": {"varname": "q"}}}
    }


def test_save_reference_can_clear_bundled_time_position_and_variable_grid_res(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path))
    registry = RegistryManager()
    usgs = registry.get_reference("USGS_PR_Hourly")
    assert usgs.time_position == "instant"
    registry.save_reference("USGS_PR_Hourly", replace(usgs, time_position=None))

    era = registry.get_reference("ERA5LAND_LowRes")
    assert era.variables["Surface_Wind_Speed"].grid_res == 0.5
    era_vars = dict(era.variables)
    era_vars["Surface_Wind_Speed"] = replace(era_vars["Surface_Wind_Speed"], grid_res=None)
    registry.save_reference("ERA5LAND_LowRes", replace(era, variables=era_vars))

    reloaded = RegistryManager()
    assert reloaded.get_reference("USGS_PR_Hourly").time_position is None
    assert reloaded.get_reference("ERA5LAND_LowRes").variables["Surface_Wind_Speed"].grid_res is None


def test_build_model_accepts_null_streams():
    model = registry_manager_module._build_model({"name": "NullStreams", "streams": None, "variables": {}})
    assert model.streams == {}


def test_legacy_station_group_conflict_does_not_crash_registry_load(tmp_path, caplog):
    refs = tmp_path / "references"
    refs.mkdir()
    (refs / "reference_catalog.yaml").write_text(
        "OBRefGen_GEBA_monthly:\n"
        "  root_dir: /old/geba\n"
        "  variables:\n"
        "    Unknown_Custom_Var:\n"
        "      varname: x\n"
        "OpenBench_Net_Radiation_Monthly:\n"
        "  root_dir: /new/geba\n"
        "CustomValidRef:\n"
        "  data_type: grid\n"
        "  tim_res: Month\n"
        "  root_dir: /valid\n"
        "  variables:\n"
        "    Sensible_Heat:\n"
        "      varname: H\n"
        "      varunit: W m-2\n",
        encoding="utf-8",
    )
    registry = RegistryManager(user_dir=tmp_path)
    assert registry.get_reference("CustomValidRef") is not None
    assert registry.get_reference("OpenBench_Net_Radiation_Monthly").root_dir == "/new/geba"
    assert "Unknown_Custom_Var" in caplog.text
    assert "legacy station group" in caplog.text


def test_per_file_legacy_station_overlay_skips_only_unknown_variable(tmp_path, monkeypatch, caplog):
    from dataclasses import replace

    from openbench.data.registry import overlay_audit

    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path))
    refs = tmp_path / "references"
    refs.mkdir()
    (refs / "obrefgen_stations.yaml").write_text(
        "OBRefGen_Urban_PLUMBER_30min:\n"
        "  root_dir: /old/urban\n"
        "  variables:\n"
        "    Snowfall:\n"
        "      varname: Snowf\n"
        "      varunit: kg m-2 s-1\n"
        "    Sensible_Heat:\n"
        "      varname: Qh\n"
        "      varunit: W m-2\n"
        "OBRefGen_GEBA_monthly:\n"
        "  root_dir: /old/geba\n"
        "  variables:\n"
        "    Net_Radiation:\n"
        "      varname: Rnet\n"
        "OpenBench_Net_Radiation_Monthly:\n"
        "  root_dir: /canonical/geba\n",
        encoding="utf-8",
    )
    registry = RegistryManager(user_dir=tmp_path)
    sensible = registry.get_reference("OpenBench_Sensible_Heat_30min")
    assert sensible is not None
    assert sensible.root_dir == "/old/urban"
    assert registry.get_reference("OpenBench_Net_Radiation_Monthly").root_dir == "/canonical/geba"
    assert "Snowfall" in caplog.text

    audit = overlay_audit.audit_overlays(tmp_path)
    assert audit.references.error is None
    assert any(entry.name == "OpenBench_Sensible_Heat_30min" for entry in audit.references.per_file)

    registry.save_reference("OpenBench_Sensible_Heat_30min", replace(sensible, description="updated"))
    registry.delete_reference("OpenBench_Sensible_Heat_30min")


def test_legacy_station_group_does_not_overwrite_lowercase_canonical_product(tmp_path):
    from openbench.data.registry.station_names import canonical_station_overlays

    expanded = canonical_station_overlays(
        {
            "OBRefGen_GEBA_monthly": {"root_dir": "/old/geba"},
            "openbench_net_radiation_monthly": {"root_dir": "/explicit/geba"},
        },
        strict=False,
    )
    assert expanded["openbench_net_radiation_monthly"]["root_dir"] == "/explicit/geba"
    assert "OpenBench_Net_Radiation_Monthly" not in expanded
