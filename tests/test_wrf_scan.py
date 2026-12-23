"""Projected WRF domains use native clocks and geolocation, not grid indices."""

from datetime import datetime, timedelta

import netCDF4
import numpy as np
import pytest

from openbench.data.sim_scanner import scan_simulation_roots


def _write(path, start, count=1):
    with netCDF4.Dataset(path, "w") as ds:
        for dim, n in (("Time", count), ("south_north", 3), ("west_east", 4), ("DateStrLen", 19)):
            ds.createDimension(dim, n)
        y, x = np.indices((3, 4))
        for key, data in (("XLAT", y + 35 + x * 0.1), ("XLONG", 120 + x + y * 0.2), ("T2", 280 + y)):
            ds.createVariable(key, "f4", ("Time", "south_north", "west_east"))[:] = np.repeat(data[None], count, axis=0)
        ds.createVariable("Times", "S1", ("Time", "DateStrLen"))[:] = np.array(
            [list((start + timedelta(hours=i * 3)).strftime("%Y-%m-%d_%H:%M:%S")) for i in range(count)], dtype="S1"
        )
        ds.DX = ds.DY = 9000.0


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
@pytest.mark.parametrize("steps", [1, 4])
def test_wrf_native_cadence_and_projection(tmp_path, mode, steps):
    for i in range(0, 8, steps):
        start = datetime(2001, 1, 1) + timedelta(hours=i * 3)
        _write(tmp_path / f"wrfout_d01_{start:%Y-%m-%d_%H.%M.%S}.nc", start, steps)
    (case,) = scan_simulation_roots([tmp_path], **mode).cases
    assert (
        case.model,
        case.data_type,
        case.tim_res,
        case.data_groupby,
        case.prefix,
        case.suffix,
        case.grid_res,
        case.unresolved,
    ) == ("WRF", "grid", "3Hour", "Day", "wrfout_d01_", "", None, []), case
    assert case.provenance["geometry"] == "curvilinear"
    if not mode.get("quick"):
        assert case.time_count == 8


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
def test_extensionless_wrf_keeps_single_stream(tmp_path, mode, monkeypatch, capsys):
    from openbench.cli.sim import _print_scan_summary, _simulation_yaml
    from openbench.data import sim_scanner

    for i in range(16):
        start = datetime(2001, 1, 1) + timedelta(hours=i * 6)
        _write(tmp_path / f"wrfout_d01_{start:%Y-%m-%d_%H.%M.%S}", start, 2)
    opened = []
    original = sim_scanner.open_nc_header

    def counted(*args, **kwargs):
        opened.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(sim_scanner, "open_nc_header", counted)
    result = scan_simulation_roots([tmp_path], **mode)
    (case,) = result.cases
    assert case.tim_res == "3Hour"
    assert case.variables == ["T2"]
    assert not case.unresolved
    entry = _simulation_yaml(result)["simulation"][case.label]
    assert entry["prefix"] == "wrfout_d01_" and "suffix" not in entry
    if mode:
        assert len(opened) <= 3
    if not mode.get("quick"):
        assert case.time_end == "2001-01-04T21:00:00"
        assert case.time_count == 32
    _print_scan_summary(result, dry_run=True)
    assert "2-D lat/lon" in capsys.readouterr().out


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
def test_projected_indices_are_not_geographic_spacing(tmp_path, mode):
    with netCDF4.Dataset(tmp_path / "case_2001.nc", "w") as ds:
        for name, n in (("time", 3), ("y", 3), ("x", 4)):
            ds.createDimension(name, n)
            ds.createVariable(name, "f8", (name,))[:] = np.arange(n)
        ds["time"].units = "days since 2001-01-01"
        y, x = np.indices((3, 4))
        ds.createVariable("lat", "f4", ("y", "x"))[:] = y + 35 + x * 0.1
        ds.createVariable("lon", "f4", ("y", "x"))[:] = 120 + x + y * 0.2
        ds.createVariable("T2", "f4", ("time", "y", "x"))[:] = 282.0
    (case,) = scan_simulation_roots([tmp_path], model_name="WRF", **mode).cases
    assert case.grid_res is None and case.lon_res is None
    assert case.data_type == "grid"


def test_native_wrf_clock_conflict_prevents_auto_export(tmp_path):
    _write(tmp_path / "wrfout_d01_2001-01-01_00.00.00.nc", datetime(2001, 1, 1, 3))
    _write(tmp_path / "wrfout_d01_2001-01-01_03.00.00.nc", datetime(2001, 1, 1, 6))
    (case,) = scan_simulation_roots([tmp_path], sample_files=True).cases
    assert "time_coordinate_mismatch" in case.unresolved
