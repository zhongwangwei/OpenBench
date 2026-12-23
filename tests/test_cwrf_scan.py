"""CWRF native snapshots share the WRF filename and Times record."""

import os
from datetime import datetime

import netCDF4
import numpy as np
import pytest

from openbench.data.sim_scanner import scan_simulation_roots


def _snapshot(root, hour):
    stamp = datetime(2000, 7, 1, hour).strftime("%Y-%m-%d_%H:%M:%S")
    name = stamp.replace(":", ".") if os.name == "nt" else stamp
    with netCDF4.Dataset(root / ("wrfout_d01_" + name), "w", format="NETCDF3_64BIT_OFFSET") as ds:
        for dim, n in (("Time", 1), ("DateStrLen", 19), ("south_north", 4), ("west_east", 5)):
            ds.createDimension(dim, n)
        ds.createVariable("Times", "S1", ("Time", "DateStrLen"))[:] = np.asarray([list(stamp)], dtype="S1")
        ds.MAP_PROJ, ds.DX, ds.DY = 1, 15000.0, 15000.0
        ds.CEN_LAT, ds.CEN_LON, ds.STAND_LON = 35.0, 110.0, 110.0
        ds.TRUELAT1, ds.TRUELAT2 = 30.0, 60.0
        for key in "T2M Q2M AT2M AQ2M PRAVG XRSUR XRBAS AHFX ALFX HFX LH".split():
            ds.createVariable(key, "f4", ("Time", "south_north", "west_east"))
        ds.createVariable("TOPO", "f4", ("south_north", "west_east"))


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
def test_cwrf_single_snapshot_has_no_cadence(tmp_path, mode):
    _snapshot(tmp_path, 0)
    (case,) = scan_simulation_roots([tmp_path], **mode).cases
    assert (case.model, case.data_type, case.prefix, case.suffix) == ("CWRF", "grid", "wrfout_d01_", "")
    assert case.provenance["geometry"] == "curvilinear"
    assert case.grid_res is None and case.tim_res is None and case.temporal_kind is None
    assert case.sampled_timestamp == "2000-07-01T00:00:00"
    assert case.time_count == 1
    assert not case.unresolved
    assert {"T2M", "Q2M", "HFX", "LH"} <= set(case.variables)
    assert "TOPO" not in case.variables


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
def test_cwrf_multiple_snapshots_use_native_cadence(tmp_path, mode):
    for hour in range(0, 24, 6):
        _snapshot(tmp_path, hour)
    (case,) = scan_simulation_roots([tmp_path], **mode).cases
    assert (case.model, case.tim_res, case.data_groupby, case.unresolved) == ("CWRF", "6Hour", "Day", [])
    (manual,) = scan_simulation_roots([tmp_path], model_name="WRF", **mode).cases
    assert manual.model == "WRF" and manual.provenance["model"] == "user"


def test_cwrf_init_and_export_keep_profile_and_snapshot_clock(tmp_path, capsys):
    from openbench.cli.init_cmd import _show_simulation_availability
    from openbench.cli.sim import _simulation_yaml

    _snapshot(tmp_path, 0)
    requested = ["Surface_Air_Temperature", "Surface_Specific_Humidity", "Precipitation"]
    result = scan_simulation_roots([tmp_path], quick=True, quick_variables=requested)
    _show_simulation_availability(result.cases, requested)
    assert "Direct: " + ", ".join(requested) in capsys.readouterr().out
    entry = _simulation_yaml(result)["simulation"][result.cases[0].label]
    assert entry["model"] == "CWRF"
    assert "tim_res" not in entry and "grid_res" not in entry


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
def test_one_dimensional_diagnostic_clock_is_a_model_hint(tmp_path, mode):
    _snapshot(tmp_path, 0)
    with netCDF4.Dataset(next(tmp_path.glob("wrfout_*")), "a") as ds:
        for name in ("AT2M", "PRAVG", "XRSUR", "XRBAS"):
            ds.renameVariable(name, "unused_" + name)
        ds.createVariable("DT_DIAG_AVG", "f4", ("Time",))[:] = 86400
    (case,) = scan_simulation_roots([tmp_path], **mode).cases
    assert case.model == "CWRF"
    assert case.tim_res is None
