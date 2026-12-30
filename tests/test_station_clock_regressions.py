"""Station summaries and values must use the intervals represented by each field."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data._processing_config import USE_NEW_FREQ_ALIASES
from openbench.data.processing import StationDatasetProcessing
from openbench.data.registry.scanner import generate_station_list
from openbench.data.station_missing import StationDataUnavailable
from openbench.data.station_scanner import scan_station_sim_dir
from tests.test_station_running_totals import _processor


def _station(position="auto"):
    proc = _processor(StationDatasetProcessing, position)
    proc.case_accumulated = "none"
    proc.sim_tim_res = proc.compare_tim_res = "1D"
    proc.item, proc.sim_varunit = "Streamflow", "m3 s-1"
    return proc


def _bounded(labels, step, values, name="q", methods="time: mean"):
    data = xr.Dataset(
        {
            name: ("time", values, {"cell_methods": methods}),
            "time_bnds": (("time", "nv"), np.column_stack([labels - step, labels])),
        },
        coords={"time": labels, "lat": 1.0, "lon": 2.0},
    )
    data.time.attrs["bounds"] = "time_bnds"
    data.time.encoding["units"] = "hours since 2001-01-01"
    return data


@pytest.mark.parametrize("mode", ["intersection", "strict"])
def test_station_aggregate_only_requested_days(mode):
    proc = _station("start")
    proc.compare_tim_res = "1ME"
    proc.time_alignment = mode
    proc.date_range = ["2001-03-01", "2001-03-15"]
    days = pd.date_range("2001-03-01", periods=31)
    data = xr.Dataset({"q": ("time", np.arange(1.0, 32.0))}, coords={"time": days})
    result = proc.process_single_station_data(data, 2001, 2001, "sim")
    np.testing.assert_allclose(result, [8.0])


def test_lone_daily_sample_outside_window_is_not_a_monthly_mean():
    proc = _station("start")
    proc.compare_tim_res = "1ME"
    proc.date_range = ["2001-03-01", "2001-03-15"]
    data = xr.Dataset({"q": ("time", [4.0])}, coords={"time": [pd.Timestamp("2001-03-27")]})
    with pytest.raises(StationDataUnavailable, match="No station samples"):
        proc.process_single_station_data(data, 2001, 2001, "sim")


@pytest.mark.parametrize("position,offset", [("auto", 0), ("end", 0), ("center", 0), ("end", 8)])
def test_station_daily_reset_uses_original_clock_before_window(position, offset):
    proc = _processor(StationDatasetProcessing, position)
    proc.case_accumulated = "day"
    proc.sim_varunit = "mm"
    proc.sim_tim_res = proc.compare_tim_res = "1h"
    proc.sim_timezone = offset
    start = pd.Timestamp("2001-01-01 23:00:00") - pd.Timedelta(hours=offset)
    proc.date_range = [str(start), str(start + pd.Timedelta(hours=4, seconds=-1))]
    labels = pd.date_range("2001-01-01 01:00", periods=48, freq="h")
    data = _bounded(labels, pd.Timedelta(hours=1), np.tile(np.cumsum(np.arange(1.0, 25.0)), 2))
    if position == "center":
        data = data.assign_coords(time=labels - pd.Timedelta(minutes=30))
    result = proc.process_single_station_data(data, 2001, 2001, "sim")
    np.testing.assert_allclose(result, [24.0, 1.0, 2.0, 3.0])


@pytest.mark.parametrize("name", ["Q", "q2", "Streamflow", "streamFLOW"])
def test_station_point_metadata_follows_actual_variable(name):
    proc = _station()
    proc.case_fallbacks = [{"varname": "q2"}]
    proc.date_range = ["2001-03-01", "2001-03-03"]
    labels = pd.date_range("2001-03-01", periods=4)
    data = _bounded(labels, pd.Timedelta(days=1), [1.0, 2.0, 3.0, 4.0], name, "time: point")
    result = proc.process_single_station_data(data, 2001, 2001, "sim")
    np.testing.assert_allclose(result, [1.0, 2.0, 3.0])


@pytest.mark.parametrize("missing_input", [True, False])
def test_standard_item_clock_only_applies_when_selected(missing_input):
    proc = _station()
    proc.sim_compute = "ds['flow'] * 2"
    proc.date_range = ["2001-03-01", "2001-03-03"]
    labels = pd.date_range("2001-03-01", periods=4)
    data = _bounded(labels, pd.Timedelta(days=1), [1.0, 2.0, 3.0, 4.0], "Streamflow", "time: point")
    if not missing_input:
        data["flow"] = ("time", [10.0, 20.0, 30.0, 40.0], {"cell_methods": "time: mean"})
    result = proc.process_single_station_data(data, 2001, 2001, "sim")
    np.testing.assert_allclose(result, [1, 2, 3] if missing_input else [40, 60, 80])


def test_station_filter_keeps_interval_clock_when_standard_item_is_unused(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENBENCH_CUSTOM_DIR", str(tmp_path))
    (tmp_path / "case_filter.py").write_text("def filter_case(info, ds):\n    return info, ds['flow']\n")
    proc = _station()
    proc.date_range = ["2001-03-01", "2001-03-03"]
    labels = pd.date_range("2001-03-01", periods=4)
    data = _bounded(labels, pd.Timedelta(days=1), [1.0, 2.0, 3.0, 4.0], "Streamflow", "time: point")
    data["flow"] = ("time", [10.0, 20.0, 30.0, 40.0], {"cell_methods": "time: mean"})
    result = proc.process_single_station_data(data, 2001, 2001, "sim")
    np.testing.assert_allclose(result, [20.0, 30.0, 40.0])


@pytest.mark.parametrize("mode", ["intersection", "strict"])
@pytest.mark.parametrize(
    ("freq", "start", "end"),
    [
        ("1YE" if USE_NEW_FREQ_ALIASES else "1Y", "2001-12-30", "2002-01-10"),
        ("2YE" if USE_NEW_FREQ_ALIASES else "2Y", "2001-12-30", "2002-01-10"),
        ("3ME" if USE_NEW_FREQ_ALIASES else "3M", "2001-11-28", "2002-12-31"),
        ("1W", "2001-12-30", "2002-01-10"),
    ],
)
def test_station_preserves_bins_with_labels_outside_sample_window(mode, freq, start, end):
    proc = _station("start")
    proc.compare_tim_res, proc.time_alignment = freq, mode
    proc.date_range = [start, end]
    dates = pd.date_range("2001-01-01", "2002-12-31")
    data = xr.Dataset({"q": ("time", np.arange(len(dates), dtype=float))}, coords={"time": dates})
    expected = data.q.to_series().loc[start:end].resample(freq).mean()
    result = proc.process_single_station_data(data, 2001, 2002, "sim")
    np.testing.assert_array_equal(result.indexes["time"], expected.index)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_station_lists_cover_point_and_mean_years(tmp_path, merged, mixed):
    labels = pd.to_datetime(["2001-01-01", "2002-01-01"])
    data = _bounded(labels, pd.Timedelta(days=1), [1.0, 2.0], methods="time: point")
    if mixed:
        data["avg"] = ("time", [4.0, 5.0], {"cell_methods": "time: mean"})
    if merged:
        data = data.expand_dims(station=["A", "B"]).assign_coords(lat=("station", [1, 2]), lon=("station", [3, 4]))
        data["time_bnds"] = data.time_bnds.isel(station=0, drop=True)
    data.to_netcdf(tmp_path / "US-AAA.nc")
    first = 2000 if mixed else 2001
    ref = pd.read_csv(generate_station_list(tmp_path, tim_res="Day"))
    assert ref.SYEAR.tolist() == [first] * (2 if merged else 1)
    assert ref.EYEAR.tolist() == [2002] * (2 if merged else 1)
    if not merged:
        sim = scan_station_sim_dir(str(tmp_path), num_workers=1, clock={"position": "auto", "tim_res": "Day"})
        assert sim.use_syear.tolist() == [first]
        assert sim.use_eyear.tolist() == [2002]


@pytest.mark.parametrize("position", ["start", "end"])
@pytest.mark.parametrize("offset", [0, 8])
def test_daily_reset_on_text_clock_matches_source_timestamps(position, offset):
    proc = _processor(StationDatasetProcessing, position)
    proc.case_accumulated = "day"
    proc.sim_varunit = "mm"
    proc.sim_tim_res = proc.compare_tim_res = "1h"
    proc.compare_tzone, proc.sim_timezone = offset, 0
    proc.date_range = ["2001-01-01", "2001-01-02"]
    labels = pd.date_range("2000-12-31 01:00", periods=72, freq="h")
    data = xr.Dataset({"q": ("time", np.tile(np.arange(1.0, 25.0), 3))}, coords={"time": labels})
    expected = proc.process_single_station_data(data, 2001, 2001, "sim")
    np.testing.assert_allclose(expected, 1.0)
    actual = proc.process_single_station_data(data.assign_coords(time=labels.astype(str)), 2001, 2001, "sim")
    xr.testing.assert_equal(actual, expected)
