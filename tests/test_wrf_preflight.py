"""WRF preflight checks the native clock and static mass grid, never field data."""

import netCDF4
import numpy as np
import pytest

from openbench.cli._check_headers import read_header
from openbench.cli.check import _simulation_data_years, data_file_findings


def _write(path, years, *, axis="Times", offset=0, move=False, field="T2"):
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("Time", len(years))
        nc.createDimension("south_north", 2)
        nc.createDimension("west_east", 3)
        if axis == "Times":
            nc.createDimension("DateStrLen", 19)
            dates = np.array([f"{year}-01-01_00:00:00" for year in years], dtype="S19")
            nc.createVariable(axis, "S1", ("Time", "DateStrLen"))[:] = dates.view("S1").reshape(-1, 19)
        else:
            time = nc.createVariable(axis, "f8", ("Time",))
            time.units = "days since 2001-01-01"
            time[:] = [(year - 2001) * 365 for year in years]
        dims = ("Time", "south_north", "west_east")
        nc.createVariable("XLAT", "f4", dims)[:] = [[30, 30.1, 30.2], [31, 31.1, 31.2]]
        lon = nc.createVariable("XLONG", "f4", dims)
        lon[:] = np.array([[99, 100, 101], [99.1, 100.1, 101.1]]) + offset
        if move:
            lon[-1, 1, 1] = 102
        nc.createVariable(field, "f4", dims)


def _find(directory, mode, compute=None):
    return data_file_findings(
        "Simulation",
        str(directory),
        mode=mode,
        model="WRF",
        years=[2001],
        prefix="wrfout_d01_",
        suffix="",
        data_groupby="Year",
        candidate_varnames=["T2"],
        compute=compute,
    )


@pytest.mark.parametrize("axis", ["Times", "XTIME"])
def test_wrf_single_file_years_including_dry_run(tmp_path, axis):
    path = tmp_path / "wrfout.nc"
    _write(path, [2001, 2002], axis=axis)
    values = dict(dir=tmp_path, data_type="grid", data_groupby="Single", prefix="wrfout", suffix="")
    for mode in [None, "quick", "deep"]:
        assert _simulation_data_years(None, values, mode=mode) == [2001, 2002]
    assert "T2" in read_header(str(path), "deep").timed


@pytest.mark.parametrize("separate", [True, False])
def test_wrf_moving_grid_rejected_only_on_deep_check(tmp_path, separate):
    _write(tmp_path / "wrfout_d01_2001-01.nc", [2001, 2002], move=not separate)
    if separate:
        _write(tmp_path / "wrfout_d01_2001-02.nc", [2001], offset=1)
    assert _find(tmp_path, "quick") == ([], [])
    assert "moving" in str(_find(tmp_path, "deep")[0]).lower()


def test_wrf_quick_only_reads_time_endpoints(tmp_path):
    _write(tmp_path / "wrfout_d01_2001.nc", [2001, "oops", 2003])
    assert _find(tmp_path, "quick") == ([], [])
    assert "time" in str(_find(tmp_path, "deep")[0]).lower()


def test_wrf_split_compute_must_share_dates(tmp_path):
    _write(tmp_path / "wrfout_d01_2001-01.nc", [2001, 2002])
    _write(tmp_path / "wrfout_d01_2001-02.nc", [2002], field="HFX")
    assert "different time coverage" in str(_find(tmp_path, "deep", "ds['T2'] + ds['HFX']")[0])


@pytest.mark.parametrize("mode", [None, "quick", "deep"])
def test_missing_native_time_is_reported(tmp_path, mode):
    path = tmp_path / "wrfout_d01_2001.nc"
    _write(path, [2001])
    with netCDF4.Dataset(path, "a") as nc:
        nc.renameVariable("Times", "badclock")
    errors, warnings = _find(tmp_path, mode)
    assert "Times" in str(warnings if mode == "quick" else errors)


def test_same_native_axis_accepts_split_fields(tmp_path):
    _write(tmp_path / "wrfout_d01_2001-01.nc", [2001, 2002])
    _write(tmp_path / "wrfout_d01_2001-02.nc", [2001, 2002], axis="XTIME", field="HFX")
    assert _find(tmp_path, "deep", "ds['T2'] + ds['HFX']") == ([], [])


def test_extensionless_wrfout_dates_do_not_require_quick_header_reads(tmp_path, monkeypatch):
    for hour in range(4):
        _write(tmp_path / f"wrfout_d01_2001-01-01_{hour:02d}.00.00", [2001])
    values = dict(dir=tmp_path, data_type="grid", data_groupby="Day", prefix="wrfout_d01_", suffix="")
    monkeypatch.setattr(netCDF4, "Dataset", lambda *_: pytest.fail("quick years opened a dated file"))
    assert _simulation_data_years(None, values, mode="quick") == [2001, 2001]


@pytest.mark.parametrize("mode", ["quick", "deep"])
def test_wrf_static_lai_is_not_a_time_series(tmp_path, mode):
    from openbench.data.sim_scanner import scan_simulation_roots

    path = tmp_path / "wrfout_d01_2001.nc"
    _write(path, [2001, 2002])
    with netCDF4.Dataset(path, "a") as nc:
        nc.createVariable("LAI", "f4", ("south_north", "west_east"))[:] = 2.0
    for options in [{"quick": True}, {"sample_files": True}, {}]:
        (case,) = scan_simulation_roots([tmp_path], **options).cases
        assert "LAI" not in case.variables and "T2" in case.variables
    errors, _ = data_file_findings(
        "Simulation",
        str(tmp_path),
        model="WRF",
        prefix="wrfout_d01_",
        suffix="",
        data_groupby="Year",
        years=[2001],
        mode=mode,
        candidate_varnames=["LAI"],
    )
    assert "time dimension" in str(errors)
