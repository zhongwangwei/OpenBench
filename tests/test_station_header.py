"""Checks for the plain CF station shortcut used while writing station lists."""

import netCDF4
import numpy as np
import pytest
import xarray as xr


def _station():
    return xr.Dataset(
        {"flux": ("time", [1.0, 2.0, 3.0])},
        coords={
            "time": ("time", [24.0, 0.0, 8784.0], {"units": "hours since 2000-01-01 06:00:00"}),
            "lon": -120.5,
            "lat": 35.0,
        },
    )


def test_fast_header_matches_detailed_scan_and_only_decodes_bounds(tmp_path, monkeypatch):
    from openbench.data._station_header import fast_station_header
    from openbench.data.sim_scanner import _read_time_info, _summarize_time_coverage

    path = tmp_path / "US-AAA.nc"
    _station().to_netcdf(path)
    full = _read_time_info(path, station=True)
    expected = _summarize_time_coverage([full], [], True, "Single")
    opened, decoded = [], []
    original, decode = netCDF4.Dataset, netCDF4.num2date

    def track_open(*args, **kwargs):
        opened.append(args[0])
        return original(*args, **kwargs)

    def track_decode(values, **kwargs):
        decoded.extend(values)
        return decode(values, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", track_open)
    monkeypatch.setattr(netCDF4, "num2date", track_decode)
    monkeypatch.setattr(xr, "open_dataset", lambda *a, **k: pytest.fail("unexpected xarray read"))
    metadata, summary = fast_station_header(path)
    assert metadata == full["station"]
    assert summary == {key: expected[key] for key in ("time_start", "time_end", "time_count", "has_time", "years")}
    assert len(opened) == 1 and decoded == [0, 8784]


@pytest.mark.parametrize("issue", ["invalid", "missing", "calendar", "units", "aux", "no_lon", "vector", "nan", "dim"])
def test_fast_header_defers_ambiguous_stations(tmp_path, issue):
    from openbench.data._station_header import fast_station_header

    ds = _station()
    path = tmp_path / "US-AAA.nc"
    if issue == "missing":
        ds = ds.assign_coords(time=("time", [0, np.nan, 1], ds.time.attrs))
    elif issue == "calendar":
        ds.time.attrs["calendar"] = "360_day"
    elif issue == "units":
        ds.time.attrs["units"] = "days"
    elif issue == "aux":
        ds.flux.attrs["units"] = "months since 2000-01-01"
    elif issue == "no_lon":
        ds = ds.drop_vars("lon")
    elif issue == "vector":
        ds = ds.assign_coords(lat=("time", [10, 11, 12]))
    elif issue == "nan":
        ds = ds.assign_coords(lon=np.nan)
    elif issue == "dim":
        ds = ds.rename_dims({"time": "sample"})
    if issue == "invalid":
        path.write_bytes(b"unsupported")
    else:
        ds.to_netcdf(path)
    assert fast_station_header(path) is None
