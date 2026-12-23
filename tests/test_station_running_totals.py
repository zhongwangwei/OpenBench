"""Station running totals use the same native intervals as grid inputs."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data.processing import DatasetProcessing, StationDatasetProcessing


def _processor(cls, position):
    proc = object.__new__(cls)
    proc.sim_source, proc.ref_source = "case", "Obs"
    proc.case_accumulated = "run"
    proc.item = "Precipitation"
    proc.sim_tim_res = proc.compare_tim_res = "3h"
    proc.sim_time_position = position
    proc.sim_varname, proc.sim_varunit = ["q"], "mm hr-1"
    proc.time_alignment = "intersection"
    proc.coordinate_map = {}
    proc.timezone = 0
    proc.minyear = proc.maxyear = 2001
    proc.ref_data_type = proc.sim_data_type = "stn" if cls is StationDatasetProcessing else "grid"
    return proc


@pytest.mark.parametrize("position", ["instant", "end", "auto"])
@pytest.mark.parametrize("lag", [3, 6])
def test_station_running_precipitation_matches_grid_across_year_and_gap(position, lag):
    # First requested interval has a predecessor only when lag is one step.
    stamps = pd.Timestamp("2001-01-01") + pd.to_timedelta([-lag, 0, 3, 9, 12], unit="h")
    raw = stamps if position == "instant" else stamps + pd.Timedelta(hours=3)
    data = xr.Dataset({"q": ("time", [0.0, 3.0, 6.0, 12.0, 15.0], {"units": "mm"})}, coords={"time": raw})
    grid_input = data.q
    if position == "auto":
        data["time_bnds"] = (("time", "nv"), np.column_stack([stamps, raw]))
        data.time.attrs["bounds"] = "time_bnds"
        grid_input = data.q.assign_coords(_ob_interval_start=("time", stamps))

    station = _processor(StationDatasetProcessing, position)
    result = station.process_single_station_data(data, 2001, 2001, "sim")
    grid = _processor(DatasetProcessing, position)
    amounts = grid._aligned_grid_amounts(grid_input, "sim", None, 2001, 2001, "3h", "mm hr-1", [])
    reference, unit = grid.process_units(amounts, "mm hr-1", "sim")
    expected = [24 if lag == 3 else np.nan, 24, np.nan, np.nan, 24]
    assert unit == "mm day-1"
    for actual in [reference, result]:
        np.testing.assert_allclose(actual.reindex(time=result.time[:5]), expected)


def test_noleap_station_running_total_respects_calendar_and_restart():
    date = pytest.importorskip("cftime").DatetimeNoLeap
    proc = _processor(StationDatasetProcessing, "start")
    proc.item = "Total_Runoff"
    proc.sim_tim_res = proc.compare_tim_res = "1D"
    proc.sim_varunit = "mm day-1"
    proc.minyear = proc.maxyear = 2000
    dates = [date(2000, 2, 27), date(2000, 2, 28), date(2000, 3, 1), date(2000, 3, 2), date(2000, 3, 3)]
    data = xr.Dataset({"q": ("time", [1.0, 3.0, 4.0, 0.0, 5.0])}, coords={"time": dates})
    result = proc.process_single_station_data(data, 2000, 2000, "sim")
    np.testing.assert_allclose(result.sel(time=slice("2000-02-28", "2000-03-03")), [2.0, np.nan, 1.0, np.nan, 5.0])
