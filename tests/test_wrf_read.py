"""Native WRF time, mass-grid coordinates and horizontal staggering."""

import numpy as np
import pytest
import xarray as xr

from openbench.data.processing import BaseDatasetProcessing


def _case(hours):
    dates = np.array([f"2001-01-01_{hour:02}:00:00" for hour in hours], dtype="S19")
    ny, nx = 2, 3
    shape = (len(hours), ny, nx)
    dims = ("Time", "south_north", "west_east")
    return xr.Dataset(
        {
            "Times": ("Time", dates),
            "XLAT": (dims, np.broadcast_to(np.array([[10, 10.1, 10.2], [11, 11.1, 11.2]]), shape)),
            "XLONG": (dims, np.broadcast_to([110, 111, 112], shape)),
            "T2": (dims, np.broadcast_to(np.array(hours)[:, None, None], shape)),
            "U": (
                ("Time", "bottom_top", "south_north", "west_east_stag"),
                np.broadcast_to([0.0, 2.0, 4.0, 6.0], (len(hours), 2, ny, nx + 1)),
            ),
            "V": (
                ("Time", "bottom_top", "south_north_stag", "west_east"),
                np.broadcast_to(np.array([0.0, 4.0, 8.0])[:, None], (len(hours), 2, ny + 1, nx)),
            ),
        }
    )


def _select(paths, field="T2", expr=""):
    proc = object.__new__(BaseDatasetProcessing)
    proc.__dict__.update(
        item="Demo",
        sim_source="run",
        run_model="WRF",
        sim_varname=[field],
        sim_data_type="grid",
        sim_varunit="K",
        run_compute=expr,
    )
    return proc.select_var(2001, 2001, "Hour", paths, [field], "sim")


def test_multifile_times_are_decoded_before_combining(tmp_path):
    paths = []
    for h in [6, 0]:
        path = tmp_path / f"wrfout_d01_{h}.nc"
        _case([h]).to_netcdf(path)
        paths.append(str(path))
    result = _select(paths)
    np.testing.assert_array_equal(result.time.dt.hour, [0, 6])
    np.testing.assert_array_equal(result[:, 0, 0], [0, 6])
    assert result.XLAT.dims == result.XLONG.dims == result.dims == ("time", "south_north", "west_east")


def test_sampled_char_and_cf_time(tmp_path):
    import netCDF4

    from openbench.data.wrf import read_wrf_time

    for clock in ("Times", "XTIME"):
        path = tmp_path / f"{clock}.nc"
        ds = _case([0, 3, 6])
        if clock == "XTIME":
            ds = ds.drop_vars("Times").assign(
                XTIME=("Time", [0, 180, 360], {"units": "minutes since 2001-01-01 00:00:00"})
            )
        ds.to_netcdf(path)
        with netCDF4.Dataset(path) as nc:
            np.testing.assert_array_equal(
                read_wrf_time(nc, [0, 2]), np.array(["2001-01-01", "2001-01-01T06"], dtype="datetime64[ns]")
            )
        np.testing.assert_array_equal(_select(str(path)).time.dt.hour, [0, 3, 6])


def test_horizontal_staggering_before_expression_and_explicit_level(tmp_path):
    path = tmp_path / "wind.nc"
    _case([0]).to_netcdf(path)
    with pytest.raises(ValueError, match="bottom_top"):
        _select(str(path), "U")
    result = _select(str(path), "speed", "ds['U'].isel(bottom_top=0) + ds['V'].isel(bottom_top=0)")
    np.testing.assert_allclose(result, [[[3, 5, 7], [7, 9, 11]]])
    assert result.XLAT.dims == result.XLONG.dims == result.dims
    _case([0]).isel(bottom_top=0).to_netcdf(path)
    np.testing.assert_allclose(_select(str(path), "U"), [[[1, 3, 5], [1, 3, 5]]])


@pytest.mark.parametrize("stamp", [b"bad", b"1500-01-01_00:00:00"])
def test_bad_times_cannot_create_synthetic_clock(tmp_path, stamp):
    path = tmp_path / "bad.nc"
    _case([0]).assign(Times=("Time", [stamp])).to_netcdf(path)
    with pytest.raises(ValueError, match="Times"):
        _select(str(path))


def test_wrf_compute_requires_time_overlap(tmp_path):
    from openbench.data.compute import ComputeIntegrityError

    paths = []
    for h, missing in [(0, "U"), (6, "V")]:
        path = tmp_path / f"wrfout_{h}.nc"
        _case([h]).drop_vars(missing).to_netcdf(path)
        paths.append(str(path))
    with pytest.raises(ComputeIntegrityError):
        _select(paths, "speed", "ds['U'].isel(bottom_top=0) + ds['V'].isel(bottom_top=0)")


def test_wrong_staggered_size_is_not_broadcast(tmp_path):
    path = tmp_path / "bad_stag.nc"
    _case([0]).isel(west_east_stag=slice(None, 3)).to_netcdf(path)
    with pytest.raises(ValueError, match="west_east_stag"):
        _select(str(path), "U")


def test_read_wrf_time_supports_xarray_xtime_without_dict():
    import pandas as pd

    from openbench.data.wrf import read_wrf_time

    ds = xr.Dataset({"XTIME": ("Time", np.array([0.0, 60.0, 120.0]), {"units": "minutes since 2001-01-01 00:00:00"})})
    stamps = read_wrf_time(ds)
    assert list(stamps) == list(pd.date_range("2001-01-01 00:00", periods=3, freq="h"))
