"""Numeric durations must not change representation at yearly NetCDF boundaries."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tests.test_yearly_grid_io import _processor


def _year(year, units):
    values = np.full((12, 2, 2), (year - 2000) / 3, dtype="f4")
    values[0, 0, 1] = np.nan
    return xr.Dataset(
        {"q": (("time", "lat", "lon"), values, {"units": units})},
        coords={"time": pd.date_range(str(year), periods=12, freq="MS"), "lat": [0.5, 1.5], "lon": [0.5, 1.5]},
    )


@pytest.mark.parametrize("units", ["days", "hours"])
def test_scratch_duration_matches_in_memory_year(tmp_path, units):
    proc = _processor(tmp_path)
    field = _year(2001, units)
    saved = []
    proc.save_remapped_data = lambda ds, *_: saved.append(ds.load())
    field.to_netcdf(tmp_path / "sim_data_2001.nc")
    proc._make_grid_parallel("sim", "", "data_", str(tmp_path), 2001, 1)
    finish = proc._prepare_matching_year(field, "sim", 2001, 1)
    assert finish is not None
    finish()
    assert saved[0].q.dtype == np.float32
    assert saved[0].q.attrs["units"] == units
    assert saved[0].indexes["time"].equals(pd.date_range("2001", periods=12, freq=proc.compare_tim_res))
    xr.testing.assert_identical(*saved)


@pytest.mark.parametrize("first_in_memory", [True, False])
def test_combining_memory_and_disk_years_preserves_fractional_days(tmp_path, first_in_memory):
    proc = _processor(tmp_path)
    (tmp_path / "scratch").mkdir()
    (tmp_path / "data").mkdir()
    params = {"datasource": "sim", "varname": ["q"]}
    fast, slow = (2001, 2002) if first_in_memory else (2002, 2001)
    finish = proc._prepare_matching_year(_year(fast, "days"), "sim", fast, 1)
    assert finish is not None
    finish()
    _year(slow, "days").to_netcdf(tmp_path / f"sim_data_{slow}.nc")
    proc._make_grid_parallel("sim", "", "data_", str(tmp_path), slow, 1)
    paths = [proc._remap_scratch_file("sim", year) for year in (2001, 2002)]
    proc.combine_and_save_data(paths, params)
    with xr.open_dataset(proc.get_output_filename(params), decode_timedelta=False) as result:
        assert result.q.dtype == np.float32
        assert result.q.attrs["units"] == "days"
        assert result.indexes["time"].equals(pd.date_range("2001", periods=24, freq=proc.compare_tim_res))
        expected = np.concatenate([_year(year, "days").q.values for year in (2001, 2002)])
        np.testing.assert_equal(result.q.values, expected)
