"""Water-surface elevation is selectable, with correction configured on observations only."""

from pathlib import Path

import pytest
import yaml

from openbench.config.loader import ConfigError, load_config
from openbench.config.resolver import resolve_reference
from openbench.core.evaluation_items import EVALUATION_ITEMS, selection_variable_name
from openbench.data.registry.manager import RegistryManager

SPEC = {"source_geoid": "egm2008-2_5.pgm", "target_geoid": "egm96-5.pgm"}


def _config():
    return yaml.safe_load((Path(__file__).parent / "test_config/fixtures/minimal.yaml").read_text())


def _load(tmp_path, config):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return load_config(path)


def test_gui_standard_water_surface_elevation(tmp_path):
    assert {
        "Lake_Surface_Water_Temperature",
        "Lake_Water_Area",
        "Lake_Water_Level",
        "Water_Surface_Elevation",
    } <= set(EVALUATION_ITEMS["Other"])
    assert sum(items.count("Water_Surface_Elevation") for items in EVALUATION_ITEMS.values()) == 1
    assert all("Water_Surface_Elevation_Corrected" not in items for items in EVALUATION_ITEMS.values())
    model = RegistryManager(user_dir=tmp_path).get_model("TE")
    assert model.variables["Water_Surface_Elevation"].varname == "sfcelv"
    assert model.variables["Water_Surface_Elevation"].varunit == "m"


@pytest.mark.parametrize("spelling", ["water_surface_elevation", "Water_Surface_Elevation_Corrected"])
def test_wse_menu_spellings_share_the_canonical_name(spelling):
    assert selection_variable_name(spelling) == "Water_Surface_Elevation"


def test_raw_and_corrected_columns_are_distinct_sources_for_one_evaluation_item(tmp_path):
    catalog = tmp_path / "references" / "local.yaml"
    catalog.parent.mkdir()
    catalog.write_text(
        yaml.safe_dump(
            {
                "MyStations": {
                    "data_type": "stn",
                    "tim_res": "Day",
                    "root_dir": "/reference/mystations",
                    "fulllist": "/reference/stations.csv",
                    "variables": {
                        "Water_Surface_Elevation": {"varname": "wse", "varunit": "m", "vertical_datum": SPEC},
                        "Water_Surface_Elevation_Corrected": {"varname": "wse_corrected", "varunit": "m"},
                    },
                }
            }
        )
    )
    registry = RegistryManager(user_dir=tmp_path)
    sources = {ref.name for ref in registry.references_for_variable("Water_Surface_Elevation")}
    assert {"MyStations", "MyStations_Corrected", "OpenBench_Water_Surface_Elevation_Daily"} <= sources

    raw = resolve_reference("Water_Surface_Elevation", "MyStations", registry)
    corrected = resolve_reference("Water_Surface_Elevation", "MyStations_Corrected", registry)
    legacy = resolve_reference("Water_Surface_Elevation_Corrected", "MyStations", registry)
    assert raw.var_map.varname == "wse"
    assert raw.var_map.vertical_datum is not None
    assert corrected.var_map.varname == legacy.var_map.varname == "wse_corrected"
    assert corrected.var_map.vertical_datum is None
    assert corrected.ref_ds._corrected_wse_from == "MyStations"
    assert corrected.ref_ds.root_dir == raw.ref_ds.root_dir
    assert corrected.ref_ds.fulllist == raw.ref_ds.fulllist

    catalog_data = yaml.safe_load(catalog.read_text())
    catalog_data["MyStations_Corrected"] = {
        "data_type": "stn",
        "tim_res": "Day",
        "root_dir": "/unrelated",
        "variables": {"Water_Surface_Elevation": {"varname": "unrelated_wse", "varunit": "m"}},
    }
    catalog.write_text(yaml.safe_dump(catalog_data))
    registry = RegistryManager(user_dir=tmp_path)

    with pytest.raises(ValueError, match="conflicts with the corrected water-surface elevation source"):
        resolve_reference("Water_Surface_Elevation", "MyStations_Corrected", registry)
    canonical_sources = {ref.name for ref in registry.references_for_variable("Water_Surface_Elevation")}
    assert "MyStations_Corrected" not in canonical_sources
    legacy = resolve_reference("Water_Surface_Elevation_Corrected", "MyStations", registry)
    assert legacy.var_map.varname == "wse_corrected"


@pytest.mark.parametrize("scope", ["CoLM2024", "_defaults"])
@pytest.mark.parametrize("value", [SPEC, None])
def test_loader_rejects_simulation_vertical_datum(tmp_path, scope, value):
    config = _config()
    config["simulation"].setdefault(scope, {})["variables"] = {"Water_Surface_Elevation": {"vertical_datum": value}}
    with pytest.raises(ConfigError, match=rf"simulation\.{scope}.*vertical_datum.*reference-only"):
        _load(tmp_path, config)


@pytest.mark.parametrize("value", [SPEC, None])
def test_reference_vertical_datum_still_loads(tmp_path, value):
    config = _config()
    config["evaluation"]["variables"] = ["Water_Surface_Elevation"]
    config["reference"] = {
        "Water_Surface_Elevation": "MyStations",
        "overrides": {"MyStations": {"variables": {"Water_Surface_Elevation": {"vertical_datum": value}}}},
    }
    result = _load(tmp_path, config)
    assert result.reference.overrides["MyStations"]["variables"]["Water_Surface_Elevation"]["vertical_datum"] == value
