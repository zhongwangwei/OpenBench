"""Validate each sampled grid stream before writing a simulation config."""

import netCDF4
import pytest
from click.testing import CliRunner

from openbench.cli.main import cli
from openbench.data.sim_scanner import scan_simulation_roots
from tests.test_sim_scanner import _write_grid_nc


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("fault", ["date", "invalid_units", "latitude", "longitude", "annual"])
def test_conflicting_sample_stops_write_even_in_secondary_stream(tmp_path, deep, fault):
    root = tmp_path / "CLM5"
    for stream, field in enumerate(["TLAI", "QRUNOFF"]):
        for i in range(3):
            date = str(2000 + i) if fault == "annual" else f"2001-0{i + 1}"
            path = root / f"case.clm2.h{stream}.{date}.nc"
            bad = stream == 1 and i == 1
            start = (
                "1990-07-15"
                if bad and fault in {"annual", "date"}
                else date + ("-01-01" if fault == "annual" else "-01")
            )
            _write_grid_nc(path, field, periods=12 if fault == "annual" else 1, start=start)
            if bad:
                with netCDF4.Dataset(path, "r+") as nc:
                    if fault == "invalid_units":
                        nc["time"].units = "days since garbage"
                    if fault in {"latitude", "longitude"}:
                        axis = nc[fault[:3]]
                        axis[:] = axis[:] + 10
    out = tmp_path / "out.yaml"
    args = [
        "sim",
        "scan",
        str(root),
        "--auto",
        "--model",
        "CLM5",
        "--output",
        str(out),
        "--report",
        str(tmp_path / "report.yaml"),
    ]
    result = CliRunner().invoke(cli, args + (["--deep"] if deep else []))
    assert result.exit_code != 0, result.output
    assert ("grid" if fault in {"latitude", "longitude"} else "time") in result.output.lower()
    assert not out.exists()


@pytest.mark.parametrize("sample", [False, True])
def test_noleap_clock_preserves_hour_minute_second(tmp_path, sample):
    path = tmp_path / "q_2001.nc"
    _write_grid_nc(path, periods=2)
    with netCDF4.Dataset(path, "r+") as nc:
        nc["time"].units = "seconds since 2001-01-01 12:05:31"
        nc["time"].calendar = "noleap"
        nc["time"][:] = [0, 3600]
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM2024", sample_files=sample).cases
    assert case.time_start == "2001-01-01T12:05:31"
    assert case.time_end == "2001-01-01T13:05:31"


@pytest.mark.parametrize("sample", [False, True])
def test_single_corrupt_cf_clock_never_becomes_valid_raw_time(tmp_path, sample):
    path = tmp_path / "q.nc"
    _write_grid_nc(path)
    with netCDF4.Dataset(path, "r+") as nc:
        nc["time"].units = "days since invalid"
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM2024", sample_files=sample).cases
    assert "time_coordinate_mismatch" in case.unresolved


@pytest.mark.parametrize("sample", [False, True])
def test_missing_sampled_date_does_not_fall_back_to_filename(tmp_path, sample):
    for month in (1, 2, 3):
        path = tmp_path / f"q_2001-{month:02}.nc"
        _write_grid_nc(path, start=f"2001-{month:02}-01", periods=1)
        if month == 2:
            with netCDF4.Dataset(path, "r+") as nc:
                nc["time"].missing_value = -9999
                nc["time"][:] = -9999
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM2024", sample_files=sample).cases
    assert "time_coordinate_mismatch" in case.unresolved


def test_date_without_explicit_time_still_starts_at_midnight():
    from datetime import date, datetime

    from openbench.data.sim_scanner import _datetime_values_from_time_values

    assert _datetime_values_from_time_values([date(2001, 2, 3)]) == [datetime(2001, 2, 3)]


@pytest.mark.parametrize("sample", [False, True])
def test_curvilinear_coordinates_shift_between_dates(tmp_path, sample):
    import numpy as np
    import xarray as xr

    for month in (1, 2, 3):
        path = tmp_path / f"q_2001-{month:02}.nc"
        lat, lon = np.meshgrid(np.arange(4.0), np.arange(5.0), indexing="ij")
        ds = xr.Dataset(
            {"q": (("time", "y", "x"), np.ones((1, 4, 5)))},
            coords={
                "time": [np.datetime64(f"2001-{month:02}-01", "ns")],
                "lat": (("y", "x"), lat + int(month == 2)),
                "lon": (("y", "x"), lon),
            },
        )
        ds.to_netcdf(path)
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM2024", sample_files=sample).cases
    assert "grid_layout_inconsistent" in case.unresolved
