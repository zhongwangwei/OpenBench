"""Native sample selection must precede aggregation and preserve partial bins."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data._processing_transforms import effective_date_bounds
from openbench.data.processing import DatasetProcessing, StationDatasetProcessing
from tests.test_station_running_totals import _processor


def _handler(cls, native, target, window, position="start"):
    proc = _processor(cls, position)
    proc.case_accumulated = "none"
    proc.sim_tim_res, proc.compare_tim_res = native, target
    proc.item, proc.sim_varunit = "Streamflow", "m3 s-1"
    proc.date_range = window
    proc.num_cores = 1
    proc.get_optimal_cores = lambda _: 1
    return proc


def _field(times):
    return xr.DataArray(np.arange(1.0, len(times) + 1), coords={"time": times}, name="q", attrs={"units": "m3 s-1"})


@pytest.mark.parametrize("freq", ["4W", "28D", "29D", "30D", "60D", "90D", "365D", "52W", "1ME", "1YE"])
def test_fixed_periods_can_be_resampled_at_their_own_resolution(freq):
    proc = _handler(DatasetProcessing, freq, freq, None)
    for length in (4, 25):
        data = _field(pd.date_range("2001-01-15", periods=length, freq=freq).values)
        result = proc._resample_to_compare_resolution(data, "sim")
        np.testing.assert_array_equal(result, data)


def test_known_frequency_and_monthly_anchors_protect_against_upsampling():
    proc = _handler(DatasetProcessing, "1ME", "30D", None)
    for freq in ("MS", "ME"):
        data = _field(pd.date_range("2001-01-01", periods=6, freq=freq).values)
        with pytest.raises(ValueError, match="upsample"):
            proc._guard_against_temporal_upsampling(data, "30D", "sim")
    data = _field(pd.date_range("2001-01-15", periods=2, freq="28D"))
    data.time.attrs["_openbench_temporal_resolution"] = "1ME"
    with pytest.raises(ValueError, match="upsample"):
        proc._guard_against_temporal_upsampling(data, "30D", "sim")


@pytest.mark.parametrize("year,hours", [(2000, 5), (2003, 72)])
def test_strict_reduced_bins_start_on_source_day(year, hours):
    proc = _handler(DatasetProcessing, "1h", f"{hours}h", None)
    proc.time_alignment = "strict"
    data = _field(pd.date_range(str(year), str(year + 1), freq="h", inclusive="left"))
    reduced = proc._resample_to_compare_resolution(data, "sim")
    proc._validate_strict_time_coverage(reduced, year, year, proc.compare_tim_res)
    with pytest.raises(ValueError, match="missing="):
        proc._validate_strict_time_coverage(reduced.drop_isel(time=-1), year, year, proc.compare_tim_res)


def test_strict_rejects_drift_inside_an_hourly_slot():
    proc = _handler(DatasetProcessing, "3h", "3h", ["2001-01-01", "2001-01-01"])
    proc.time_alignment = "strict"
    times = pd.date_range("2001-01-01", periods=8, freq="3h").to_numpy(copy=True)
    times[0] += np.timedelta64(1, "h")
    with pytest.raises(ValueError, match="strict time alignment"):
        proc._validate_strict_time_coverage(_field(times), 2001, 2001, "3h")


@pytest.mark.parametrize("mode", ["intersection", "strict"])
@pytest.mark.parametrize(
    "native,target,position,start,end,expected",
    [
        ("1h", "1D", "start", "01 00:00", "02 11:00", [12.5, 30.0]),
        ("1h", "1D", "start", "01 13:00", "02 11:00", [19.0, 30.0]),
        ("1h", "1D", "instant", "01 13:00", "02 11:00", [19.0, 30.5]),
        ("1h", "1h", "instant", "01 01:00", "01 03:00", [2, 3, 4]),
        ("1h", "1h", "start", "01 01:00", "01 03:00", [2, 3]),
        ("1D", "1D", "start", "01 12:00", "05 12:00", [1, 2, 3, 4, 5]),
    ],
)
def test_station_and_grid_use_same_native_window(mode, native, target, position, start, end, expected):
    window = [f"2001-01-{start}", f"2001-01-{end}"]
    data = _field(pd.date_range("2001-01-01", "2001-01-06", freq=native))
    for cls in (StationDatasetProcessing, DatasetProcessing):
        proc = _handler(cls, native, target, window, position)
        proc.time_alignment = mode
        if cls is StationDatasetProcessing:
            result = proc.process_single_station_data(data.to_dataset(), 2001, 2001, "sim")
        else:
            raw = proc._aligned_grid_amounts(data, "sim", None, 2001, 2001, native, "m3 s-1", [], single=True)
            result = proc._resample_to_compare_resolution(raw, "sim")
        np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("cls", [DatasetProcessing, StationDatasetProcessing])
@pytest.mark.parametrize("position,hour", [("start", 0), ("instant", 5)])
def test_strict_daily_window_checks_only_selected_samples(cls, position, hour):
    window = ["2001-01-01 13:00", "2001-01-03 04:00"]
    proc = _handler(cls, "1D", "1D", window, position)
    proc.time_alignment = "strict"
    data = _field(pd.date_range("2001-01-01", periods=3, freq="D") + pd.Timedelta(hours=hour))

    def process(field):
        if cls is StationDatasetProcessing:
            return proc.process_single_station_data(field.to_dataset(), 2001, 2001, "sim")
        return proc._aligned_grid_amounts(field, "sim", None, 2001, 2001, "1D", "m3 s-1", [], single=True)

    np.testing.assert_array_equal(process(data.isel(time=[1])), [2])
    np.testing.assert_array_equal(process(data), [2])
    with pytest.raises(ValueError, match="missing=.*2001-01-02"):
        process(data.drop_isel(time=1))
    # At the sample timestamp itself the last day is required.
    window[1] = f"2001-01-03 {hour if position == 'instant' else 12:02d}:00"
    with pytest.raises(ValueError, match="missing=.*2001-01-03"):
        process(data.isel(time=[1]))


def test_strict_daily_bins_keep_partial_edge_days():
    proc = _handler(DatasetProcessing, "1h", "1D", ["2001-01-01 13:00", "2001-01-03 04:00"])
    proc.time_alignment = "strict"
    days = proc._resample_to_compare_resolution(_field(pd.date_range(*proc.date_range, freq="h")), "sim", "1h")
    proc._validate_strict_time_coverage(days, 2001, 2001, "1D")
    with pytest.raises(ValueError, match="missing=.*2001-01-01"):
        proc._validate_strict_time_coverage(days.drop_isel(time=0), 2001, 2001, "1D")


def test_station_late_start_preserves_eight_day_anchor():
    proc = _handler(StationDatasetProcessing, "1D", "8D", ["2001-12-28", "2002-01-09"])
    data = _field(pd.date_range("2001-12-29 12:00", periods=12))
    result = proc.process_single_station_data(data.to_dataset(), 2001, 2002, "sim")
    np.testing.assert_allclose(result, [4.5, 10.5])
    assert result.indexes["time"].equals(pd.date_range("2001-12-29", periods=2, freq="8D"))


@pytest.mark.parametrize("freq", ["1D", "1h"])
@pytest.mark.parametrize("single", [True, False])
def test_year_total_retains_predecessor_before_window(freq, single):
    proc = _handler(DatasetProcessing, freq, freq, ["2001-06-01", "2001-06-05"])
    proc.case_accumulated = "year"
    data = _field(pd.date_range("2001-01-01", "2001-06-06", freq=freq)) * 10
    raw = proc._aligned_grid_amounts(data, "sim", None, 2001, 2001, freq, "mm", [], single=single)
    result = proc.select_timerange(raw, 2001, 2001, freq)
    np.testing.assert_allclose(result.values[:5], [10] * 5)


@pytest.mark.parametrize("following_months", [1, 12])
def test_colm_monthly_last_label_in_next_file(tmp_path, following_months):
    proc = _handler(DatasetProcessing, "1ME", "1ME", None, "auto")
    proc.case_model, proc.sim_data_groupby, proc.time_alignment = "CoLM", "year", "strict"
    data = _field(pd.date_range("2001-02-01", periods=11 + following_months, freq="MS"))
    (tmp_path / "scratch").mkdir()
    for year in (2001, 2002):
        data.sel(time=str(year)).to_netcdf(tmp_path / f"hist_cama_{year}.nc")
    proc.preprocess_yearly_files(
        str(tmp_path), 2001, 2001, "1ME", "m3 s-1", ["q"], str(tmp_path), "", "hist_cama_", "sim"
    )
    with xr.open_dataset(tmp_path / "scratch/sim_hist_cama_2001.nc") as ds:
        np.testing.assert_allclose(ds.q, data[:12])


def test_monthly_selection_follows_native_calendar():
    date = pytest.importorskip("cftime").Datetime360Day
    proc = _handler(DatasetProcessing, "1ME", "1ME", ["2001-02-01", "2001-02-28"])
    data = _field([date(2001, month, 30) for month in (1, 2, 3)])
    np.testing.assert_array_equal(proc.select_timerange(data, 2001, 2001, "1ME"), [2])
    assert not proc.select_timerange(data, 2001, 2001, "1D").sizes["time"]


@pytest.mark.parametrize("cls", [StationDatasetProcessing, DatasetProcessing])
def test_monthly_february_30_survives_processing(cls):
    date = pytest.importorskip("cftime").Datetime360Day
    proc = _handler(cls, "1ME", "1ME", ["2001-02-01", "2001-02-28"])
    proc.time_alignment = "strict"
    data = _field([date(2001, month, 30) for month in range(1, 13)])
    if cls is StationDatasetProcessing:
        result = proc.process_single_station_data(data.to_dataset(), 2001, 2001, "sim")
    else:
        result = proc._aligned_grid_amounts(data, "sim", None, 2001, 2001, "1ME", "m3 s-1", [], single=True)
    np.testing.assert_array_equal(result, [2])
    assert result.indexes["time"][0].month == 2


@pytest.mark.parametrize("cls", [StationDatasetProcessing, DatasetProcessing])
def test_single_february_30_requires_an_interval_label(cls):
    date = pytest.importorskip("cftime").Datetime360Day
    data = _field([date(2001, 2, 30)])

    def process(position):
        proc = _handler(cls, "1ME", "1ME", ["2001-02-01", "2001-02-28"], position)
        if cls is StationDatasetProcessing:
            return proc.process_single_station_data(data.to_dataset(), 2001, 2001, "sim")
        return proc.check_dataset_time_integrity(data, 2001, 2001, "1ME", "sim")

    np.testing.assert_array_equal(process("start"), [1.0])
    with pytest.raises(ValueError, match="Cannot losslessly convert"):
        process("instant")


@pytest.mark.parametrize("freq", ["28D", "365D"])
def test_declared_fixed_period_with_two_month_start_labels(freq):
    proc = _handler(DatasetProcessing, freq, freq, None)
    times = pd.date_range("2001-02-01", periods=2, freq=freq)
    assert proc._infer_time_rank(_field(times)) == proc._frequency_rank(freq)
    data = _field(times.values)
    np.testing.assert_array_equal(proc._resample_to_compare_resolution(data, "sim", freq), data)


def test_explicit_month_start_end_is_exclusive_for_all_resolutions():
    window = ["2001-01-01 00:00", "2001-02-01 00:00"]
    for monthly in (False, True):
        assert effective_date_bounds(2001, 2001, window, monthly=monthly)[1].month == 1
    assert effective_date_bounds(2001, 2001, [window[1]] * 2)[1] == pd.Timestamp(window[1])
    assert effective_date_bounds(2001, 2001, [window[0], "2001-02-01"])[1].day == 1


def test_year_total_does_not_span_missing_predecessor():
    proc = _handler(DatasetProcessing, "1h", "1h", ["2001-06-01", "2001-06-01"])
    proc.case_accumulated = "year"
    data = _field(pd.date_range("2001-05-31 22:00", periods=4, freq="h")).drop_isel(time=1)
    result = proc._aligned_grid_amounts(data, "sim", None, 2001, 2001, "1h", "mm", [], single=True)
    np.testing.assert_allclose(result.values[:2], [np.nan, 1])


def test_station_without_window_keeps_five_hour_labels_in_year():
    proc = _handler(StationDatasetProcessing, "1h", "5h", None)
    proc.time_alignment = "strict"
    data = _field(pd.date_range("2000-01-01", "2001-01-01", freq="h", inclusive="left"))
    actual = proc.process_single_station_data(data.to_dataset(), 2000, 2000, "sim")
    expected = data.resample(time="5h").mean()
    np.testing.assert_allclose(actual, expected)
    assert actual.indexes["time"].equals(expected.indexes["time"])


@pytest.mark.parametrize(
    "freq,window,dates",
    [
        ("1ME", ["2020-03-15", "2020-05-10"], ["2020-03-01", "2020-04-01", "2020-05-01"]),
        ("1YE", ["2020-03-15", "2022-05-10"], ["2020-01-01", "2021-01-01", "2022-01-01"]),
        ("1YE", ["2020-03-15", "2023-01-01 00:00"], ["2020-01-01", "2021-01-01", "2022-01-01"]),
    ],
)
@pytest.mark.parametrize("gap", [True, False])
def test_calendar_period_clipping_keeps_both_partial_edges(freq, window, dates, gap):
    proc = _handler(DatasetProcessing, freq, freq, window)
    proc.minyear, proc.maxyear = 2020, int(window[-1][:4])
    data = _field(pd.to_datetime(dates))
    if gap:
        data = data.drop_isel(time=1)
    actual = proc._aligned_grid_amounts(data, "sim", None, proc.minyear, proc.maxyear, freq, "m3 s-1", [], single=True)
    np.testing.assert_allclose(actual, [1, np.nan if gap else 2, 3])


@pytest.mark.parametrize("cls", [StationDatasetProcessing, DatasetProcessing])
@pytest.mark.parametrize("freq,step,end", [("1ME", "MS", "2020-05-10"), ("1YE", "YS", "2022-05-10")])
def test_partial_calendar_periods_do_not_expand_point_observations(cls, freq, step, end):
    proc = _handler(cls, freq, freq, ["2020-03-15", end], "instant")
    proc.minyear, proc.maxyear = 2020, int(end[:4])
    data = _field(pd.date_range("2020-03-01" if step == "MS" else "2020-01-01", periods=3, freq=step))
    if cls is StationDatasetProcessing:
        actual = proc.process_single_station_data(data.to_dataset(), 2020, proc.maxyear, "sim")
    else:
        actual = proc._aligned_grid_amounts(data, "sim", None, 2020, proc.maxyear, freq, "m3 s-1", [], single=True)
    np.testing.assert_allclose(actual, [2, 3])
