"""Station prep should read the requested field once and retain its CF coordinates."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from xarray.backends.netCDF4_ import NetCDF4ArrayWrapper

from tests.test_station_gap_classification import _processor


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_direct_station_read_preserves_coordinates_without_loading_other_fields(tmp_path, monkeypatch, dtype):
    path = tmp_path / "site.nc"
    xr.Dataset(
        {
            "Flow": ("time", np.array([5, -9999, 11], dtype=dtype)),
            "other": (("time", "patch"), np.ones((3, 24))),
        },
        coords={"time": pd.date_range("2001", periods=3), "height": ("time", [3.0, 4.0, 5.0]), "lon": 12.0},
    ).to_netcdf(path)
    proc = _processor(tmp_path)
    saved, reads = [], []
    proc.save_station_data = lambda ds, *_: saved.append(ds.load())
    original = NetCDF4ArrayWrapper.__getitem__

    def track(self, key):
        reads.append(self.variable_name)
        return original(self, key)

    monkeypatch.setattr(NetCDF4ArrayWrapper, "__getitem__", track)
    stations = pd.DataFrame([dict(ID="a", use_syear=2001, use_eyear=2001, sim_dir=str(path))])
    assert proc._make_stn_parallel(stations, "sim", 0)["ok"]
    np.testing.assert_equal(saved[0].values, [5, np.nan, 11])
    np.testing.assert_equal(saved[0].height.values, [3, 4, 5])
    assert saved[0].lon.item() == 12
    assert saved[0].dtype == np.float32
    assert "other" not in reads and reads.count("Flow") == 1, reads


@pytest.mark.parametrize("mode", ["compute", "fallback"])
def test_station_expression_keeps_auxiliary_fields(tmp_path, mode):
    path = tmp_path / "site.nc"
    xr.Dataset(
        {"flow": ("time", [7.0, 8.0]), "other": ("time", [3.0, 5.0])},
        coords={"time": pd.date_range("2001", periods=2)},
    ).to_netcdf(path)
    proc = _processor(tmp_path)
    if mode == "compute":
        proc.sim_compute = "ds['flow'] - ds['other']"
    else:
        proc._fb_convert_sim = "value - other"
    saved = []
    proc.save_station_data = lambda ds, *_: saved.append(ds.load())
    stations = pd.DataFrame([dict(ID="a", use_syear=2001, use_eyear=2001, sim_dir=str(path))])
    assert proc._make_stn_parallel(stations, "sim", 0)["ok"]
    np.testing.assert_equal(saved[0].values, [4, 3])


@pytest.mark.parametrize("unit", ["days", "hours"])
@pytest.mark.parametrize("mode", ["direct", "standard", "fallback", "compute", "legacy_time", "months_since"])
def test_station_duration_stays_numeric_through_monthly_output(tmp_path, unit, mode):
    path = tmp_path / "site.nc"
    var = "Duration" if mode == "standard" else "alternate" if mode == "fallback" else "flow"
    time = pd.date_range("2001", periods=2)
    if mode == "legacy_time":
        time = ("time", [20010101, 20010102], {"units": "day as %Y%m%d.%f"})
    elif mode == "months_since":
        time = ("time", [0, 1], {"units": "months since 2001-01-01"})
    xr.Dataset(
        {var: ("time", [2.0, -9999.0], {"units": unit})},
        coords={"time": time},
    ).to_netcdf(path)
    proc = _processor(tmp_path)
    proc.item = "Duration"
    proc.compare_tim_res = "ME"
    del proc._resample_to_compare_resolution
    proc.sim_varunit = unit
    if mode == "fallback":
        proc.Sim_fallbacks = [{"varname": "alternate", "convert": "value * 2"}]
    elif mode == "compute":
        proc.sim_compute = "ds['flow'] * 2"
    stations = pd.DataFrame([dict(ID="a", use_syear=2001, use_eyear=2001, sim_dir=str(path))])
    assert proc._make_stn_parallel(stations, "sim", 0)["ok"]
    with xr.open_dataset(tmp_path / "data/stn_Ref_Sim/Duration_sim_a_2001_2001.nc", decode_timedelta=False) as ds:
        assert ds.flow.dtype.kind == "f"
        expected = [2, np.nan] if mode == "months_since" else [4 if mode in {"compute", "fallback"} else 2]
        np.testing.assert_equal(ds.flow.values, expected)
        assert (ds.time.dt.year == 2001).all()


@pytest.mark.parametrize("calendar", ["Standard", "GREGORIAN", " Proleptic_Gregorian "])
@pytest.mark.parametrize(
    ("units", "offsets"),
    [("months since 2000-01-01", [0, 1, 2]), ("day as %Y%m%d.%f", [20000101, 20000201, 20000301])],
)
def test_station_calendar_case_in_time_fallback(tmp_path, calendar, units, offsets):
    data = xr.Dataset(
        {"flow": ("time", [2.0, 3.0, 4.0], {"units": "days"})},
        coords={"time": ("time", offsets, {"units": units, "calendar": calendar})},
    )
    decoded = _processor(tmp_path)._decode_station_data(data, "sim")
    np.testing.assert_array_equal(decoded.time.values, pd.date_range("2000-01-01", periods=3, freq="MS").values)
    np.testing.assert_array_equal(decoded.flow.values, [2, 3, 4])


def test_station_calendar_case_keeps_360_day_dates(tmp_path):
    data = xr.Dataset(
        {"flow": ("time", [2.0, 3.0])},
        coords={"time": ("time", [0, 1], {"units": "months since 2000-01-30", "calendar": "360_DAY"})},
    )
    decoded = _processor(tmp_path)._decode_station_data(data, "sim")
    assert decoded.indexes["time"].calendar == "360_day"
    assert decoded.time.values[1].day == 30 and decoded.time.values[1].month == 2


def test_station_time_fallback_rejects_unknown_calendar(tmp_path):
    data = xr.Dataset(
        {"flow": ("time", [2.0, 3.0], {"units": "days"})},
        coords={"time": ("time", [0, 1], {"units": "days since 2001-01-01", "calendar": "invalid"})},
    )
    with pytest.raises(ValueError, match="time"):
        _processor(tmp_path)._decode_station_data(data, "sim")


def test_raw_station_read_falls_back_without_low_level_xarray_store(tmp_path, monkeypatch):
    from openbench.data._processing_station_core import _station_source
    from openbench.data.registry.scanner import _parse_merged_station_file

    path = tmp_path / "merged.nc"
    xr.Dataset(
        {"q": (("station", "time"), [[2.0, -9999.0]], {"units": "days"}), "station_id": ("station", ["001"])},
        coords={"lat": ("station", [20.0]), "lon": ("station", [120.0]), "time": pd.date_range("2001", periods=2)},
    ).to_netcdf(path)
    monkeypatch.delattr(xr.Dataset, "load_store", raising=False)
    with _station_source(path) as raw:
        assert raw.q.values.tolist() == [[2.0, -9999.0]]
        assert raw.time.dtype.kind in "iu"
    assert _parse_merged_station_file(path, path.parent, strict=True)[0][0] == "001"
