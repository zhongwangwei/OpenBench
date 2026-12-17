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
