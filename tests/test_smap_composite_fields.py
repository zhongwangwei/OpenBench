"""Coverage and physical units for the daily SMAP L4 reference."""

from openbench.config.loader import load_zenodo_catalog
from openbench.core.evaluation_items import EVALUATION_CATEGORIES
from openbench.data.registry.manager import RegistryManager
from openbench.data.unit import UnitProcessing
from openbench.util.names import normalize_name


def test_smap_native_fields_and_cache_boundaries(tmp_path):
    ref = RegistryManager(user_dir=tmp_path).get_reference("SMAP_L4_0p25_MidRes")
    cached = load_zenodo_catalog()[ref.name].variables
    assert set(cached) == {"Baseflow", "Snow_Depth"}
    assert len(ref.variables) == len({v.varname for v in ref.variables.values()}) == 20
    for logical, mapping in ref.variables.items():
        assert normalize_name(logical) in EVALUATION_CATEGORIES
        assert mapping.prefix == "SMAP_L4_SM_gph_"
        assert bool(mapping.prefix_fallback) == (logical in cached)
        assert UnitProcessing.base_unit(mapping.varunit, logical) is not None
    assert ref.variables["Surface_Runoff"].varname == "overland_runoff_flux"
    assert ref.variables["Surface_Snow_Cover_In_Fraction"].varname == "land_fraction_snow_covered"
    assert ref.variables["Model_Level_Wind_Speed"].varname == "windspeed_lowatmmodlay"
    assert ref.variables["Surface_Soil_Temperature"].varname == "soil_temp_layer1"
    assert not {"Surface_Air_Temperature", "Surface_Downward_LW_Radiation", "Water_Table_Depth"} & ref.variables.keys()


def test_v8_derived_fields_use_matching_inputs_and_preserve_missing_values(tmp_path):
    import numpy as np
    import xarray as xr

    from openbench.data.compute import execute_compute

    ds = xr.Dataset(
        {
            "baseflow_flux": ("time", [1, 2, np.nan]),
            "overland_runoff_flux": ("time", [3, np.nan, 4]),
            "net_downward_longwave_flux": ("time", [-30, -20, 0]),
            "net_downward_shortwave_flux": ("time", [80, 0, np.nan]),
            "radiation_shortwave_downward_flux": ("time", [100, 0, 50]),
            "surface_temp": ("time", [280, 300, np.nan]),
            "soil_temp_layer1": ("time", [280, 290, 270]),
            "soil_temp_layer2": ("time", [280, 280, 270]),
            "soil_temp_layer3": ("time", [280, 270, 270]),
            "soil_temp_layer4": ("time", [280, 260, 270]),
        }
    )
    ref = RegistryManager(user_dir=tmp_path).get_reference("SMAP_L4_V8_0p25_MidRes")
    expected = {
        "Total_Runoff": ([4, np.nan, np.nan], "kg m-2 s-1"),
        "Net_Radiation": ([50, -20, np.nan], "W m-2"),
        "Surface_Upward_SW_Radiation": ([20, 0, np.nan], "W m-2"),
        "Surface_Albedo": ([0.2, np.nan, np.nan], "unitless"),
        "Root_Zone_Soil_Temperature": ([280, 272.727, np.nan], "K"),
    }
    assert {item for item, mapping in ref.variables.items() if mapping.compute} == expected.keys()
    for item, (values, unit) in expected.items():
        mapping = ref.variables[item]
        assert mapping.varname == item and mapping.varunit == unit
        np.testing.assert_allclose(execute_compute(ds, mapping.compute, item), values)

    temperature = ref.variables["Root_Zone_Soil_Temperature"]
    for layer in ["surface_temp", *(f"soil_temp_layer{i}" for i in range(1, 5))]:
        missing = ds.assign({layer: ds[layer] * np.nan})
        assert execute_compute(missing, temperature.compute, temperature.varname).isnull().all()


def test_smap_fractions_remain_fractions():
    assert UnitProcessing.convert_unit(0.4, "dimensionless") == (0.4, "unitless")
    assert UnitProcessing.convert_unit(40.0, "percent") == (0.4, "unitless")


def test_v8_computed_outputs_share_native_preview_without_header_probes(tmp_path, monkeypatch):
    from dataclasses import replace

    from openbench.config.adapter import _resolve_varname
    from openbench.data.path_guidance import reference_availability

    ref = RegistryManager(user_dir=tmp_path).get_reference("SMAP_L4_V8_0p1_HigRes")
    directory = tmp_path / "SMAP_L4_V8_0p1"
    directory.mkdir()
    ref = replace(ref, root_dir=str(directory))
    (directory / "SMAP_L4_V8_SM_gph_201606.nc").touch()
    cache = {}
    reads = []
    monkeypatch.setattr("openbench.data.coordinates.glob_nc", lambda path: reads.append(path) or [])
    for item, field in ref.variables.items():
        if not field.compute:
            continue
        assert _resolve_varname(field, ref.root_dir) == (item, field.varunit, "")
        assert reference_availability(ref, field, (2016, 2016), None, cache) == "Local"
        assert reference_availability(ref, field, (2017, 2017), None, cache) == "Unavailable"
        assert reference_availability(ref, field, (2016, 2017), None, cache) == "Partial"
    assert not reads
    other = replace(ref.variables["Net_Radiation"], compute="ds['external_field']")
    assert reference_availability(ref, other, (2016, 2016), None, cache) == "Unknown"


def test_smap_v8_isolated_from_v7_and_legacy_caches(tmp_path):
    registry = RegistryManager(user_dir=tmp_path)
    v7 = registry.get_reference("SMAP_L4_0p25_MidRes")
    v8 = registry.get_reference("SMAP_L4_V8_0p25_MidRes")
    assert v8.root_dir != v7.root_dir
    assert v8.name not in load_zenodo_catalog()
    direct = {name for name, mapping in v8.variables.items() if not mapping.compute}
    assert direct == v7.variables.keys()
    for name, mapping in v8.variables.items():
        assert not mapping.prefix_fallback
        assert mapping.prefix == "SMAP_L4_V8_SM_gph_"
        assert normalize_name(name) in EVALUATION_CATEGORIES
        if name in direct:
            assert mapping.varunit == v7.variables[name].varunit
            assert mapping.varname == v7.variables[name].varname


def test_smap_v8_grid_paths_and_variables_are_independent(tmp_path, monkeypatch):
    from pathlib import Path

    from openbench.data.file_lookup import year_matches

    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    registry = RegistryManager(user_dir=tmp_path / "user")
    mid = registry.get_reference("SMAP_L4_V8_0p25_MidRes")
    high = registry.get_reference("SMAP_L4_V8_0p1_HigRes")
    assert high is not None and high.variables == mid.variables
    assert high.variables["Baseflow"] is not mid.variables["Baseflow"]
    assert high.name not in load_zenodo_catalog()
    for ref, tier, suffix, spacing in [(mid, "MidRes", "0p25", 0.25), (high, "HigRes", "0p1", 0.1)]:
        assert (ref.grid_res, ref.tim_res, ref.data_groupby) == (spacing, "Day", "Month")
        directory = tmp_path / "Grid" / tier / "Composite" / f"SMAP_L4_V8_{suffix}"
        assert Path(ref.root_dir) == directory
        directory.mkdir(parents=True)
        (directory / "SMAP_L4_V8_SM_gph_201606.nc").touch()
    for ref in (high, mid):
        mapping = ref.variables["Baseflow"]
        matches = year_matches(ref.root_dir, mapping.prefix, mapping.suffix, [2016], mapping.prefix_fallback)
        assert [Path(path) for path in matches[2016]] == [Path(ref.root_dir) / "SMAP_L4_V8_SM_gph_201606.nc"]


def test_all_v8_fields_are_selectable_and_resolve_on_both_grids(tmp_path, monkeypatch):
    import yaml

    from openbench.config import load_config
    from openbench.config.resolver import resolve_all_references
    from openbench.gui.remote_registry import RemoteRegistrySnapshot

    local = RegistryManager(user_dir=tmp_path / "user")
    names = ["SMAP_L4_V8_0p25_MidRes", "SMAP_L4_V8_0p1_HigRes"]
    fields = local.get_reference(names[0]).variables
    remote = RemoteRegistrySnapshot(None, (), {"references": [local.get_reference(n).to_dict() for n in names]})
    monkeypatch.setattr(remote, "_ensure_current_target", lambda: None)
    for item in fields:
        for registry in (local, remote):
            assert set(names) <= {ref.name for ref in registry.references_for_variable(item)}

    project = tmp_path / "smap.yaml"
    config = {
        "project": {"name": "SMAP", "output_dir": "./out", "years": [2016, 2016], "tim_res": "Day", "grid_res": 0.25},
        "evaluation": {"variables": list(fields)},
        "reference": dict.fromkeys(fields, names),
        "simulation": {"case": {"model": "CoLM", "root_dir": str(tmp_path / "sim")}},
    }
    project.write_text(yaml.safe_dump(config), encoding="utf-8")
    bindings = resolve_all_references(load_config(project), local, strict=True)
    assert len(bindings) == 50
    assert {(b.resolved_name, b.var_name, b.var_map.varname) for b in bindings} == {
        (name, item, mapping.varname) for name in names for item, mapping in fields.items()
    }
