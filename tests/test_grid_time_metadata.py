"""The grid fast path must agree with decoded time metadata without reading model fields."""

from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest


def _grid(tmp_path, values, units="hours since 2000-02-01 00:00:00", calendar="standard"):
    path = tmp_path / "grid.nc"
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", len(values))
        axis = nc.createVariable("time", "f8", ("time",))
        axis.units = units
        axis.calendar = calendar
        axis[:] = values
    return path


@pytest.mark.parametrize(
    ("values", "units", "calendar"),
    [
        ([52617600], "minutes since 1900-1-1 0:0:0", "standard"),
        ([730000, 730031], "days since 0001-01-01 00:00:00", "noleap"),
        ([15.5], "days since 2001-01-01", "standard"),
        ([0], "seconds since 2001-01-01 01:30:00", "gregorian"),
        (np.arange(29), "days since 2000-02-01", "proleptic_gregorian"),
        (np.arange(0, 744, 3), "hours since 2000-02-01 01:30:00", "standard"),
        ([0, 15, 45, 105, 225], "minutes since 2000-12-31 22:30:00", "standard"),
        ([0, 31, 120], "days since 2000-01-01", "gregorian"),
    ],
)
def test_grid_time_matches_xarray(tmp_path, values, units, calendar):
    from openbench.data._grid_time import grid_time_info
    from openbench.data.sim_scanner import _read_time_info

    path = _grid(tmp_path, values, units, calendar)
    with netCDF4.Dataset(path) as nc:
        header = SimpleNamespace(variables={"time": nc.variables["time"], "model_field": object()})
        actual = grid_time_info(header)
    assert actual == _read_time_info(path)


@pytest.mark.parametrize("reason", ["no_date", "360_day", "invalid", "packed", "missing", "scalar"])
def test_grid_time_ambiguous_axis_defers_to_full_reader(tmp_path, reason):
    from openbench.data._grid_time import grid_time_info

    path = _grid(tmp_path, [0, 1])
    with netCDF4.Dataset(path, "a") as nc:
        axis = nc.variables["time"]
        if reason == "no_date":
            axis.units = "hours"
        elif reason == "360_day":
            axis.calendar = "360_day"
        elif reason == "invalid":
            axis.units = "days since 2000-02-31"
        elif reason == "packed":
            axis.scale_factor = 0.5
        elif reason == "missing":
            axis[:] = [0, np.nan]
        else:
            nc.renameVariable("time", "other")
            nc.createVariable("time", "f8")
        assert grid_time_info(nc) is None
