"""CWRF surface snapshots and diagnostics have different clocks."""

import xarray as xr

from openbench.config.adapter import simulation_file_layout
from openbench.config.schema import SimulationEntry
from openbench.core.evaluation_items import EVALUATION_ITEMS
from openbench.data.compute import execute_compute
from openbench.data.registry.manager import RegistryManager


def test_cwrf_surface_fields_and_clocks(tmp_path):
    profile = RegistryManager(user_dir=tmp_path).get_model("CWRF")
    assert profile is not None and profile.data_type == "grid" and profile.grid_res is None
    fields = profile.variables
    assert set(fields) <= {item for items in EVALUATION_ITEMS.values() for item in items}
    entry = SimulationEntry("CWRF", str(tmp_path))
    for item, field in fields.items():
        layout = simulation_file_layout(entry, profile, item)
        assert layout["tim_res"] == "Day"
        assert layout["time_position"] == ("end" if field.varname in {"PRAVG", "WSAVG", "AGFX"} else "instant")
    humidity = fields["Surface_Specific_Humidity"]
    assert humidity.varname == "Q2M" and not humidity.compute
    rain = fields["Precipitation"]
    assert (rain.varname, rain.varunit) == ("PRAVG", "mm s-1")
    assert not rain.compute and not rain.accumulated and not rain.fallbacks
    assert fields["Surface_Air_Temperature"].varname == "T2M"
    assert fields["Surface_Wind_Speed"].varname == "WSAVG"
    assert fields["Ground_Heat"].varname == "AGFX"
    assert fields["Baseflow"].varname == "XRBAS"
    assert fields["Surface_Runoff"].varname == "XRSUR"
    assert fields["Total_Runoff"].compute == "ds['XRSUR'] + ds['XRBAS']"


def test_cwrf_net_radiation_uses_surface_fluxes(tmp_path):
    fields = RegistryManager(user_dir=tmp_path).get_model("CWRF").variables
    surface = xr.Dataset({"SWDNS": 400.0, "SWUPS": 80.0, "LWDNS": 300.0, "LWUPS": 350.0})
    for item, expected in [
        ("Surface_Net_SW_Radiation", 320),
        ("Surface_Net_LW_Radiation", -50),
        ("Net_Radiation", 270),
    ]:
        assert execute_compute(surface, fields[item].compute, item).item() == expected
