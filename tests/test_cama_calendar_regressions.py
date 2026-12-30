"""CaMa calendar, timestep validation and sub-year grid ingestion."""

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data import cama
from tests.test_cama_native import _output, _processor


@pytest.mark.parametrize("calendar", ["noleap", "365_day", "standard"])
@pytest.mark.parametrize("start", ["2000-03-15", "2001-01-01"])
def test_native_nc_offset_uses_calendar_before_first_record(tmp_path, start, calendar):
    path = _output(tmp_path / "model", "nc", False)
    path = path.rename(path.with_name(f"o_outflw{start[:4]}.nc"))
    with xr.open_dataset(path, decode_times=False) as ds:
        part = ds.isel(time=slice(0, 3)).load()
    edges = pd.date_range(start, periods=4, freq="D")[1:]
    units = "hours since 2000-01-01 00:00"
    part = part.assign_coords(time=netCDF4.date2num(edges.to_pydatetime(), units, calendar=calendar))
    part.time.attrs.update(units=units, calendar=calendar)
    part.to_netcdf(path)
    expected = edges - pd.Timedelta(hours=12)
    for sample in (True, False):
        assert cama.inspect_file(path, sample=sample).time().equals(expected)


@pytest.mark.parametrize("sample", [True, False])
def test_native_nc_time_tolerance_does_not_grow_with_epoch(tmp_path, sample):
    path = _output(tmp_path / "model", "nc", True)
    (path.parent / "input_cmf.nam").write_text("&NOUTPUT\n IFRQ_OUT=24\n/\n")
    with netCDF4.Dataset(path, "r+") as ds:
        time = ds["time"]
        time.units = "hours since 1900-01-01"
        time[:] = netCDF4.date2num(pd.date_range("2000-01-02", periods=366).to_pydatetime(), time.units)
        time[183] += 6
    with pytest.raises(ValueError, match="invalid CaMa-Flood end-of-interval times"):
        cama.inspect_file(path, sample=sample)


@pytest.mark.parametrize("fmt", ["nc", "bin"])
def test_native_grid_accepts_partial_file_only_with_date_range(tmp_path, fmt):
    hours, count = (6, 2) if fmt == "nc" else (24, 91)
    path = _output(tmp_path / "model", fmt, True, hours=hours)
    if fmt == "bin":
        with path.open("r+b") as stream:
            stream.truncate(count * 3 * 4 * 4)
    else:
        with xr.open_dataset(path, decode_times=False) as ds:
            part = ds.isel(time=slice(0, count)).load()
        part.to_netcdf(path)
    proc = _processor(tmp_path, path, "grid", frequency="6Hour" if fmt == "nc" else "Day")
    with pytest.raises(ValueError, match="do not cover the year"):
        proc.prepare_source("sim")
    proc.date_range = ["2000-01-01", "2000-01-01 12:00" if fmt == "nc" else "2000-03-31"]
    proc.prepare_source("sim")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as result:
        assert result.indexes["time"].equals(pd.date_range("2000-01-01", periods=count, freq=f"{hours}h"))
        np.testing.assert_array_equal(result.outflw.sel(lat=30.625, lon=114.625), 10000 + np.arange(count))


@pytest.mark.parametrize("calendar", ["standard", "gregorian", "proleptic_gregorian", None])
def test_cama_ancient_epoch_respects_gregorian_transition(tmp_path, calendar):
    path = _output(tmp_path / "model", "nc", True)
    edges = pd.date_range("2000-01-02", periods=366, freq="D")
    with netCDF4.Dataset(path, "r+") as nc:
        time = nc["time"]
        time.units = "hours since 0001-01-01"
        if calendar:
            time.calendar = calendar
        time[:] = netCDF4.date2num(edges.to_pydatetime(), time.units, calendar=calendar or "standard")
    with cama.open_native(path) as ds:
        assert ds.indexes["time"].equals(edges - pd.Timedelta(hours=12))
