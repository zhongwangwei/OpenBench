"""Date selection and diagnostics for local grid files."""

import json

import pytest
from click.testing import CliRunner
from netCDF4 import Dataset

from openbench.cli.main import cli
from openbench.data.file_lookup import filter_files_by_date_range
from openbench.data.grid_audit import audit_field


def test_daily_wrf_chunks_keep_the_nearest_timestamped_predecessor():
    paths = [f"wrfout_d01_2000-01-{day:02d}_00:00:00.nc" for day in (17, 1, 9, 25)]
    window = ["2000-01-12", "2000-01-20"]
    assert filter_files_by_date_range(paths, window, data_groupby="Day") == [paths[0], paths[2]]
    assert filter_files_by_date_range(paths, window, data_groupby="Hour") == [paths[0]]


def test_empty_audit_can_retry_and_scalar_valid_time_overrides_filename(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    folder = tmp_path / "Grid/LowRes/Water/Evapotranspiration/FLUXCOM-X-BASE"
    folder.mkdir(parents=True)
    with Dataset(folder / "ET_2021_025_monthly.nc", "w") as ds:
        for axis in ("lat", "lon"):
            ds.createDimension(axis, 2)
            ds.createVariable(axis, "f4", axis)[:] = [0, 0.25]
        field = ds.createVariable("ET", "f4", ("lat", "lon"))
        field.coordinates = "lat lon"
        field.units = "mm hr-1"
        field[:] = 42
        clock = ds.createVariable("valid_time", "i4")
        clock.units = "days since 2001-01-01"
        clock.assignValue(0)

    report = tmp_path / "result.jsonl"
    args = ["ref", "audit", "FLUXCOM-X-BASE_0p25_Monthly_LowRes", "--variable", "Evapotranspiration"]
    args.extend(["-o", str(report), "--year"])
    empty = CliRunner().invoke(cli, [*args, "1801"])
    assert empty.exit_code == 1 and "No registered grid fields" in empty.output
    assert not report.exists()
    result = CliRunner().invoke(cli, [*args, "2021"])
    assert result.exit_code == 1, result.output
    assert "no dates in 2021" in json.loads(report.read_text())["error"]


def test_only_unclaimed_scalar_clocks_can_supply_an_implicit_date(tmp_path):
    with Dataset(tmp_path / "clocks.nc", "w") as ds:
        for name, year in (("valid_time", 2001), ("time", 2002)):
            clock = ds.createVariable(name, "i4")
            clock.units = f"days since {year}-01-01"
            clock.assignValue(0)
        ds.createDimension("lat", 2)
        ds.createVariable("lat", "f4", "lat")[:] = [0, 1]
        field = ds.createVariable("rain", "f4", "lat")
        field.coordinates = "lat"
        field[:] = [1, 2]
        args = ds, field, "Precipitation", "mm", 1, "Day"
        with pytest.raises(ValueError, match="ambiguous time"):
            audit_field(*args, year=2001)
        ds.createVariable("snow", "f4", "lat").coordinates = "time"
        assert audit_field(*args, year=2001)["valid"] == 2
        field.coordinates = "lat time"
        assert audit_field(*args, year=2002)["valid"] == 2


@pytest.mark.parametrize("third", [2, 5])
def test_audit_reports_text_range_and_order_after_gap(tmp_path, third):
    with Dataset(tmp_path / "rain.nc", "w") as ds:
        ds.createDimension("time", 5)
        clock = ds.createVariable("time", "i4", "time")
        clock.units = "days since 2001-01-01"
        clock[:] = [0, 5, third, 10, 10]
        field = ds.createVariable("rain", "f4", "time")
        field[:] = 1
        field.setncattr("valid_range", ["0.0", "100.0"])
        field.set_auto_mask(False)
        warnings = audit_field(ds, field, "Precipitation", "mm", 1, "Day")["warnings"]
        for message in ("valid_range stored as text", "time gap", "duplicate or reversed time"):
            assert sum(message in warning for warning in warnings) == 1
        assert any(f"duplicate or reversed time at 2001-01-{third + 1:02d}" in warning for warning in warnings)
