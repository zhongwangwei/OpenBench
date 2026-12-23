"""One bounded merged read per operand, while retaining station-level semantics."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from xarray.backends.netCDF4_ import NetCDF4ArrayWrapper

from openbench.data import _processing_station_core as core
from tests.test_station_gap_classification import _processor


@pytest.mark.parametrize("mode", ["compute", "derived", "convert", "fallback"])
def test_merged_expression_batches_native_fields(tmp_path, monkeypatch, mode):
    path = tmp_path / "network.nc"
    times = pd.date_range("2001-01-01", periods=3)
    xr.Dataset(
        {
            "station_id": ("station", ["a", "b", "c", "d"]),
            "flow": (("station", "time"), np.arange(12.0).reshape(4, 3)),
            "other": (("time", "station"), [[2.0, -9999, 4, 5], [1.0] * 4, [0.0] * 4]),
            "unused": (("time", "station"), np.zeros((3, 4))),
        },
        coords={"time": times, "height": ("station", [1, 2, 3, 4])},
    ).to_netcdf(path, encoding={"flow": {"dtype": "int16", "scale_factor": 0.5, "_FillValue": -999}})
    proc = _processor(tmp_path)
    if mode in ("derived", "fallback"):
        proc.ref_varname = ["derived"]
    if mode in ("compute", "derived"):
        proc.ref_compute = "ds['FLOW'] - ds['other']"
    elif mode == "convert":
        proc._fb_convert_ref = "value - other"
    else:
        proc.Ref_fallbacks = [{"varname": "flow", "convert": "value - other"}]
    proc.station_list = pd.DataFrame(dict(ID=list("dbac"), use_syear=2001, use_eyear=2001, ref_dir=str(path)))
    monkeypatch.setattr(core, "_BATCH_VALUES", 12)
    saved, reads = [], []
    proc.save_station_data = lambda data, *_: saved.append(data.load())
    original = NetCDF4ArrayWrapper.__getitem__

    def track(self, key):
        result = original(self, key)
        if self.variable_name in {"flow", "other", "unused"}:
            reads.append((self.variable_name, result.size))
        return result

    monkeypatch.setattr(NetCDF4ArrayWrapper, "__getitem__", track)
    proc.process_station_data({"datasource": "ref"})
    np.testing.assert_equal([a.values.tolist() for a in saved], [[4, 9, 11], [np.nan, 3, 5], [-2, 0, 2], [2, 6, 8]])
    assert [a.height.item() for a in saved] == [4, 2, 1, 3]
    assert all(a.time.to_index().equals(times) for a in saved)
    assert sorted(reads) == [("flow", 6)] * 2 + [("other", 6)] * 2

    # A one-station worker must produce identical values, coordinates and dates.
    expected = saved[0]
    proc.station_list = proc.station_list.iloc[:1]
    proc.process_station_data({"datasource": "ref"})
    xr.testing.assert_identical(saved[-1], expected)


@pytest.mark.parametrize(
    "expression",
    [
        "ds['flow'] if 'x' in ds else ds['other']",
        "ds.sum_prefix('part', 2)",
        "ds['flow'] * ds.sizes['aux']",
        "key='flow'; ds[key]",
        "ds['flow'] + ds['missing']",
    ],
)
def test_expressions_requiring_full_namespace_keep_station_path(tmp_path, expression):
    ds = xr.Dataset(
        {"flow": (("station", "time"), [[2.0], [3.0]]), "other": (("station", "time"), [[4.0], [5.0]])},
        coords={"time": [1], "station": [1, 2]},
    )
    proc = _processor(tmp_path)
    proc.ref_compute = expression
    assert list(proc._direct_station_rows(ds, "ref", pd.Series([1, 2]))) == [None, None]
