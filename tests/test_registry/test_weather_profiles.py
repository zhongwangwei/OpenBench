"""Weather profiles must match the variables offered by init and preserve native clocks."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from openbench.config.adapter import simulation_file_layout
from openbench.config.loader import _build_simulation
from openbench.core.evaluation_items import EVALUATION_ITEMS
from openbench.data.compute import execute_compute
from openbench.data.processing import DatasetProcessing
from openbench.data.registry.manager import RegistryManager
from openbench.data.sim_availability import simulation_availability
from openbench.util.names import canonical_variable_name


def test_icon_precipitation_check_uses_raw_amount_units(tmp_path):
    from openbench.cli._check_headers import declared_units
    from openbench.data.unit import file_unit_differs

    mapping = RegistryManager(user_dir=tmp_path).get_model("ICON").variables["Precipitation"]
    expected = declared_units(mapping)["tot_prec"]
    assert not file_unit_differs("kg m-2", expected, "Precipitation")
    assert file_unit_differs("mm hr-1", expected, "Precipitation")


@pytest.mark.parametrize("model", ["ICON", "WRF"])
def test_weather_profile_clocks_and_mapping(tmp_path, model):
    profile = RegistryManager(user_dir=tmp_path).get_model(model)
    assert profile.data_type == "grid" and profile.grid_res is None
    assert set(profile.variables) <= {item for items in EVALUATION_ITEMS.values() for item in items}
    (entry,) = _build_simulation(yaml.safe_load(f"run: {{model: {model}, root_dir: ., tim_res: 3Hour}}")).values()
    for item, mapping in profile.variables.items():
        layout = simulation_file_layout(entry, profile, item)
        assert layout["tim_res"] == "3Hour"
        assert layout["time_position"] == ("end" if item == "Precipitation" else "instant")
        assert mapping.varname and mapping.varunit
    rain = profile.variables["Precipitation"]
    assert rain.accumulated == "run" and rain.varunit == "mm hr-1"
    u, v = ("U_10M", "V_10M") if model == "ICON" else ("U10", "V10")
    wind = canonical_variable_name("Wind_Speed_10m")
    assert wind == "Surface_Wind_Speed"
    assert simulation_availability([wind], [u, v], profile)[wind] == "Computable"
    assert simulation_availability([wind], [u], profile)[wind] == "Missing"
    actual = execute_compute(
        xr.Dataset({u: ("time", [3.0]), v: ("time", [4.0])}), profile.variables[wind].compute, wind
    )
    assert actual.item() == pytest.approx(5.0)


def test_wrf_mixing_ratio_becomes_specific_humidity(tmp_path):
    profile = RegistryManager(user_dir=tmp_path).get_model("WRF")
    name = "Surface_Specific_Humidity"
    humidity = execute_compute(xr.Dataset({"Q2": ("time", [0.01])}), profile.variables[name].compute, name)
    assert humidity.item() == pytest.approx(0.01 / 1.01)


@pytest.mark.parametrize(
    "item,expected", [("Diurnal_Min_Temperature", [272.0, 280.0]), ("Diurnal_Max_Temperature", [278.0, 290.0])]
)
def test_diurnal_temperature_uses_daily_extreme_before_monthly_mean(item, expected):
    raw = xr.DataArray(
        [272.0, 278.0, 290.0, 280.0], coords={"time": pd.date_range("2001", periods=4, freq="12h")}, name="T2"
    )
    proc = object.__new__(DatasetProcessing)
    proc.item = item
    proc.compare_tim_res = "1D"
    np.testing.assert_allclose(proc._resample_to_compare_resolution(raw, "grid"), expected)
    proc.compare_tim_res = "1ME"
    assert proc._resample_to_compare_resolution(raw, "grid").item() == np.mean(expected)


def test_short_mesh_forecast_only_fills_internal_gaps():
    proc = object.__new__(DatasetProcessing)
    proc.time_alignment = "intersection"
    raw = xr.DataArray(
        [[1, 2], [3, 4]],
        dims=("time", "ncells"),
        coords={
            "lat": ("ncells", [50.0, 51.0]),
            "lon": ("ncells", [10.0, 11.0]),
            "time": pd.date_range("2001-12-21 03:00", periods=2, freq="2h"),
        },
    )
    data = proc.make_time_integrity(raw, 2001, 2001, "1h", "sim")
    np.testing.assert_allclose(data[:, 0], [1, np.nan, 3])
