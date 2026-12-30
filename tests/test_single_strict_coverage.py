"""Strict coverage applies to the requested years of a multi-year single file."""

import numpy as np
import pandas as pd
import pytest

from openbench.core.statistics.Mod_Statistics import BasicProcessing
from openbench.data.processing import DatasetProcessing
from tests.test_windowed_time_processing import _field, _handler


def _single(data, freq, position="start", years=(2001, 2001), timezone=0):
    proc = _handler(DatasetProcessing, freq, freq, None, position)
    proc.time_alignment = "strict"
    proc.sim_timezone, proc.compare_tzone = 0, timezone
    return proc._aligned_grid_amounts(data, "sim", None, *years, freq, "m3 s-1", [], single=True)


@pytest.mark.parametrize("freq", ["1h", "1D", "1ME"])
@pytest.mark.parametrize("position", ["start", "center", "instant"])
def test_single_grid_validates_only_the_evaluation_year(freq, position):
    data = _field(pd.date_range("2000-01-01", "2002-12-31 23:00", freq=freq))
    result = _single(data, freq, position)
    np.testing.assert_array_equal(result, data.sel(time="2001"))


def test_single_grid_uses_project_range_after_positioning_and_timezone_conversion():
    # End label 2000-12-31 23:00 represents the first project hour in UTC+2.
    data = _field(pd.date_range("2000-12-31 23:00", periods=8760, freq="h"))
    result = _single(data, "1h", "end", (2000, 2002), timezone=2)
    np.testing.assert_array_equal(result, data)
    assert result.indexes["time"][0] == pd.Timestamp("2001-01-01 00:30")


def test_single_grid_clips_only_after_decoding_raw_dates():
    dates = pd.date_range("2000-12-31", "2002-01-01", freq="D")
    data = _field(dates.strftime("%Y%m%d").astype(float))
    data.time.attrs["units"] = "day as %Y%m%d.%f"
    result = _single(data, "1D")
    np.testing.assert_array_equal(result, data[1:-1])


@pytest.mark.parametrize("defect", ["gap", "duplicate", "drift"])
def test_single_grid_rejects_in_range_clock_errors(defect):
    times = pd.date_range("2000-12-31", "2002-01-02", freq="3h")
    i = times.get_loc("2001-06-01 03:00")
    if defect == "gap":
        times = times.delete(i)
    elif defect == "duplicate":
        times = times.insert(i, times[i])
    else:
        times = times.delete(i).insert(i, times[i] + pd.Timedelta(minutes=10))
    with pytest.raises(ValueError, match="duplicate timestamps" if defect == "duplicate" else "missing=.*2001-06-01"):
        _single(_field(times), "3h")


def test_statistics_single_keeps_selected_months_and_rejects_missing_ones(tmp_path):
    proc = BasicProcessing({"time_alignment": "strict"})
    data = _field(pd.date_range("2000-01-31", "2002-12-31", freq="ME"))
    path = tmp_path / "q.nc"
    args = (str(tmp_path), "", "q", ["q"], "m3 s-1", 2001, 2001, "1ME")
    data.to_netcdf(path)
    np.testing.assert_array_equal(proc.process_single_groupby(*args), data.sel(time="2001"))
    data.drop_sel(time=pd.Timestamp("2001-06-30")).to_netcdf(path)
    with pytest.raises(ValueError, match="missing=.*2001-06"):
        proc.process_single_groupby(*args)
    data.to_netcdf(tmp_path / "q2001.nc")
    with pytest.raises(ValueError, match="extra=.*2000-01"):
        proc.process_yearly_groupby(*args)
