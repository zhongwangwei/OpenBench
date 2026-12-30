"""Local clocks are shifted before selecting the project window and resampling."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.config.loader import _build_project
from openbench.data.processing import DatasetProcessing, StationDatasetProcessing
from tests.test_station_running_totals import _processor


def test_iso_window_and_years_use_the_project_clock():
    project = _build_project(
        dict(name="x", output_dir=".", timezone=8, date_range=["2000-12-31T16:00Z", "2001-01-01T08:00+08:00"])
    )
    assert project.years == [2001, 2001]
    assert list(map(pd.Timestamp, project.date_range)) == [pd.Timestamp("2001-01-01"), pd.Timestamp("2001-01-01 08:00")]


def _hourly(cls, source, target):
    p = _processor(cls, "start")
    p.case_accumulated = "none"
    p.sim_tim_res = "1h"
    p.compare_tim_res = "1D"
    p.sim_timezone = source
    p.compare_tzone = target
    p.date_range = ["2001-01-01", "2001-01-01"]
    p.item, p.sim_varunit = "Streamflow", "m3 s-1"
    return p


@pytest.mark.parametrize("source, target", [(8, 0), (0, 8), (-5.5, 0), (5.5, 5.5)])
@pytest.mark.parametrize("cls", [DatasetProcessing, StationDatasetProcessing])
def test_project_day_uses_native_hours_across_year_boundaries(cls, source, target):
    p = _hourly(cls, source, target)
    raw = pd.date_range("2000-12-31", periods=72, freq="h")
    values = np.arange(len(raw), dtype=float)
    data = xr.Dataset({"q": ("time", values, {"units": "m3 s-1"})}, coords={"time": raw})
    if cls is StationDatasetProcessing:
        result = p.process_single_station_data(data, 2001, 2001, "sim")
    else:
        result = p.check_dataset_time_integrity(data.q, 2001, 2001, "1h", "sim")
        result = p._resample_to_compare_resolution(result, "grid")
    expected = values[(raw + pd.Timedelta(hours=target - source, minutes=30)).day == 1]
    np.testing.assert_allclose(result.values, [expected.mean()])


@pytest.mark.parametrize("offset", [-8, 8])
def test_yearly_grid_fetches_shifted_hours_from_neighbour(tmp_path, offset):
    p = _hourly(DatasetProcessing, 0, offset)
    p.sim_data_groupby = "year"
    if offset < 0:
        p.date_range = ["2001-12-31", "2001-12-31"]
    (tmp_path / "scratch").mkdir()
    times = pd.date_range("2000-12-31", "2002-01-02", freq="h", inclusive="left")
    values = np.arange(len(times), dtype=float)
    for year in (2000, 2001, 2002):
        ds = xr.Dataset({"q": ("time", values, {"units": "m3 s-1"})}, coords={"time": times})
        ds.sel(time=str(year)).to_netcdf(tmp_path / f"q_{year}.nc")
    p.preprocess_yearly_files(str(tmp_path), 2001, 2001, "1h", "m3 s-1", ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        expected = values[(times + pd.Timedelta(hours=offset)).normalize() == pd.Timestamp(p.date_range[0])]
        np.testing.assert_allclose(out.q.values, [expected.mean()])


@pytest.mark.parametrize("mode", ["strict", "intersection"])
@pytest.mark.parametrize(
    "hours,offset,position,window_start",
    [
        (1, 1, "end", None),
        (3, 3, "auto", None),
        (6, 6, "end", None),
        (1, 8, "end", 7),
        (6, 8, "auto", 2),
        (6, 8, "end", 3),
    ],
)
def test_january_midnight_in_previous_file_starts_local_window(tmp_path, hours, offset, position, window_start, mode):
    freq = f"{hours}h"
    step = pd.Timedelta(hours=hours)
    for year in (2000, 2001):
        # Writers that group by interval start put the January midnight label in December's file.
        starts = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq=freq, inclusive="left")
        q = xr.DataArray(np.arange(1.0, len(starts) + 1), coords={"time": starts + step}, name="q")
        q.attrs["units"] = "m3 s-1"
        q.to_netcdf(tmp_path / f"q_{year}.nc")
    (tmp_path / "scratch").mkdir()
    p = _hourly(DatasetProcessing, 0, offset)
    p.sim_data_groupby, p.sim_time_position, p.time_alignment = "year", position, mode
    p.sim_tim_res = p.compare_tim_res = freq
    first = pd.Timestamp("2001-01-01") + pd.Timedelta(hours=window_start or 0)
    last = "2001-12-31 23:59:59" if window_start is None else "2001-01-01 23:59:59"
    p.date_range = None if window_start is None else [str(first), last]
    p.preprocess_yearly_files(str(tmp_path), 2001, 2001, freq, "m3 s-1", ["q"], str(tmp_path), "", "q_", "sim")
    midnight_label = pd.Timestamp("2001-01-01") + pd.Timedelta(hours=offset)
    expected = pd.date_range(midnight_label - step / 2, last, freq=freq)
    assert expected[0] >= first
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        np.testing.assert_array_equal(out.indexes["time"], expected)
        np.testing.assert_array_equal(out.q, np.r_[366 * 24 // hours, np.arange(1, len(expected))])


def test_positive_model_correction_does_not_hide_next_year_from_negative_zone():
    from openbench.data._processing_yearly import _timezone_edge_years

    labels = pd.date_range("2001-12-31 20:00", periods=3, freq="h")
    starts = labels + pd.Timedelta(hours=1)
    window = ["2001-12-31 22:00", "2001-12-31"]
    assert list(_timezone_edge_years(2001, window, labels, starts, (1, "h"), -1, "auto")) == [2002]


def test_missing_midnight_start_cannot_be_borrowed_from_previous_year():
    from openbench.data._processing_yearly import _timezone_edge_years

    labels = pd.date_range("2001-01-01 12:00", periods=3, freq="6h")
    starts = labels - pd.Timedelta(hours=6)
    # The missing 03:00 sample has both its start and its label in January.
    assert list(_timezone_edge_years(2001, ["2001-01-01"] * 2, labels, starts, (6, "h"), 0, "end")) == []


@pytest.mark.parametrize(
    "day,first_hour,offset,window_start,count",
    [
        ("07-01", 6, 2, 0, 4),
        ("01-01", 0, 6, 0, 4),
        ("01-01", 6, 2, 0, 4),
        ("01-01", 6, 8, 6, 3),  # The previous year's final midpoint is 05:00 local.
        ("12-31", 6, 2, 0, 4),
    ],
)
def test_covered_grid_window_does_not_open_adjacent_years(tmp_path, day, first_hour, offset, window_start, count):
    p = _hourly(DatasetProcessing, 0, offset)
    p.sim_data_groupby, p.sim_time_position, p.time_alignment = "year", "end", "strict"
    p.sim_tim_res = p.compare_tim_res = "6h"
    p.date_range = [f"2001-{day} {window_start:02d}:00", f"2001-{day}"]
    times = pd.date_range(f"2001-{day} {first_hour:02d}:00", periods=4, freq="6h")
    data = xr.Dataset({"q": ("time", np.arange(4.0), {"units": "m3 s-1"})}, coords={"time": times})
    data.to_netcdf(tmp_path / "q_2001.nc")
    for year in (2000, 2002):
        (tmp_path / f"q_{year}.nc").write_bytes(b"outside selected window")
    (tmp_path / "scratch").mkdir()
    p.preprocess_yearly_files(str(tmp_path), 2001, 2001, "6h", "m3 s-1", ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        np.testing.assert_array_equal(out.q, np.arange(count))


@pytest.mark.parametrize("offset", [0, 6, 8])
def test_midyear_grid_totals_use_only_the_current_year(tmp_path, offset):
    p = _hourly(DatasetProcessing, 0, offset)
    p.item, p.sim_varunit, p.case_accumulated = "Precipitation", "mm", "run"
    p.sim_data_groupby, p.sim_time_position, p.time_alignment = "year", "end", "strict"
    p.sim_tim_res = p.compare_tim_res = "6h"
    p.date_range = ["2001-07-01", "2001-07-01"]
    p.process_units = lambda data, unit, source: (data, unit)
    times = pd.date_range("2001-01-01", "2002-01-01", freq="6h", inclusive="left")
    q = xr.DataArray(np.arange(len(times), dtype=float), coords={"time": times}, name="q", attrs={"units": "mm"})
    q.to_netcdf(tmp_path / "q_2001.nc")
    for year in (2000, 2002):
        (tmp_path / f"q_{year}.nc").write_bytes(b"outside selected window")
    (tmp_path / "scratch").mkdir()
    p.preprocess_yearly_files(str(tmp_path), 2001, 2001, "6h", "mm", ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        np.testing.assert_array_equal(out.q, np.ones(4))


@pytest.mark.parametrize("group", ["year", "month"])
@pytest.mark.parametrize(
    "mode,position,hours,offset,start,alignment",
    [
        ("run", "end", 6, 8, "06:00", "strict"),
        ("run", "start", 6, 8, "08:00", "intersection"),
        ("run", "auto", 6, 6, "06:00", "strict"),
        ("run", "end", 1, 2, "02:00", "intersection"),
        ("day", "end", 1, 8, "07:00", "strict"),
        ("day", "end", 1, 5.5, "04:30", "intersection"),
        ("day", "end", 6, 12, "06:00", "strict"),
        ("year", "end", 6, 6, "00:00", "strict"),
        ("year", "end", 1, 1, "00:00", "intersection"),
        ("year", "end", 1, 8, "07:00", "strict"),
        ("year", "end", 6, 12, "06:00", "intersection"),
        ("year", "auto", 6, 8, "00:00", "strict"),
    ],
)
def test_window_starts_with_shifted_total_but_excludes_predecessor(
    tmp_path, group, mode, position, hours, offset, start, alignment
):
    from tests.test_station_clock_regressions import _bounded

    freq = f"{hours}h"
    step = pd.Timedelta(hours=hours)
    # Running totals are filed by interval start, resetting totals by raw label.
    midnight = pd.Timestamp("2001-01-01")
    first = midnight + step if mode == "run" and position != "start" else midnight
    times = pd.date_range(first - step, periods=24 // hours + 1, freq=freq)
    increments = np.arange(3.0, len(times) + 2)
    totals = np.r_[10.0, 10.0 + increments.cumsum()]
    if mode in {"day", "year"}:
        totals = np.r_[10.0, 13.0, increments[1:].cumsum()]
    if position == "auto":
        data = _bounded(times, step, totals, methods="time: sum")
    else:
        data = xr.Dataset({"q": ("time", totals)}, coords={"time": times})
    data.q.attrs["units"] = "mm"
    prev, current = ("2000", "2001") if group == "year" else ("200012", "200101")
    data.isel(time=[0]).to_netcdf(tmp_path / f"q_{prev}.nc")
    data.isel(time=slice(1, None)).to_netcdf(tmp_path / f"q_{current}.nc")
    (tmp_path / "scratch").mkdir()
    p = _hourly(DatasetProcessing, 0, offset)
    p.item, p.sim_varunit, p.case_accumulated = "Precipitation", "mm", mode
    p.sim_data_groupby, p.sim_time_position, p.time_alignment = group, position, alignment
    p.sim_tim_res = p.compare_tim_res = freq
    p.date_range = [f"2001-01-01 {start}", "2001-01-01"]
    p.process_units = lambda data, unit, source: (data, unit)
    preprocess = p.preprocess_yearly_files if group == "year" else p.preprocess_non_yearly_files
    preprocess(str(tmp_path), 2001, 2001, freq, "mm", ["q"], str(tmp_path), "", "q_", "sim")
    local = times[1:] + pd.Timedelta(hours=offset) - (step if position != "start" else pd.Timedelta(0))
    expected = local + step / 2
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        np.testing.assert_array_equal(out.indexes["time"], expected[expected.day == 1])
        np.testing.assert_array_equal(out.q, increments[expected.day == 1])


@pytest.mark.parametrize("lag", [6, 12])
def test_year_reset_uses_adjacent_december_total_on_native_calendar(tmp_path, lag):
    pytest.importorskip("cftime")
    times = xr.date_range("2001-01-01", periods=1460, freq="6h", calendar="noleap", use_cftime=True)
    totals = np.r_[99.0, np.arange(1, len(times), dtype=float)]
    data = xr.DataArray(totals, coords={"time": times}, name="q", attrs={"units": "mm"})
    data.to_netcdf(tmp_path / "q_2001.nc")
    previous = data[:1].copy(data=[95.0]).assign_coords(time=times[:1] - pd.Timedelta(hours=lag))
    previous.to_netcdf(tmp_path / "q_2000.nc")
    (tmp_path / "scratch").mkdir()
    p = _hourly(DatasetProcessing, 0, 6)
    p.item, p.sim_varunit, p.case_accumulated = "Precipitation", "mm", "year"
    p.sim_data_groupby, p.sim_time_position, p.time_alignment = "year", "end", "strict"
    p.sim_tim_res = p.compare_tim_res = "6h"
    p.date_range = None
    p.process_units = lambda data, unit, source: (data, unit)
    p.preprocess_yearly_files(str(tmp_path), 2001, 2001, "6h", "mm", ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        np.testing.assert_allclose(out.q, np.r_[4.0 if lag == 6 else np.nan, np.ones(len(times) - 1)])


@pytest.mark.parametrize("mode", ["day", "year"])
def test_first_six_hour_total_after_reset_needs_no_previous_file(tmp_path, mode):
    p = _hourly(DatasetProcessing, 0, 8)
    p.item, p.sim_varunit, p.case_accumulated = "Precipitation", "mm", mode
    p.sim_data_groupby, p.sim_time_position, p.time_alignment = "year", "end", "strict"
    p.sim_tim_res = p.compare_tim_res = "6h"
    p.date_range = ["2001-01-01 08:00", "2001-01-01 11:59"]
    p.process_units = lambda data, unit, source: (data, unit)
    times = [pd.Timestamp("2001-01-01 06:00")]
    q = xr.DataArray([3.0], coords={"time": times}, name="q", attrs={"units": "mm"})
    q.to_netcdf(tmp_path / "q_2001.nc")
    (tmp_path / "q_2000.nc").write_bytes(b"before the reset")
    (tmp_path / "scratch").mkdir()
    p.preprocess_yearly_files(str(tmp_path), 2001, 2001, "6h", "mm", ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        np.testing.assert_array_equal(out.q, [3.0])


@pytest.mark.parametrize(
    "freq,dates,position,start,end",
    [
        ("1D", "D", "start", "2001-01-01 06:00", "2001-01-03"),
        ("1D", "D", "start", "2001-07-01", "2001-07-03"),
        ("1ME", "MS", "start", "2001-01-15", "2001-03-31"),
        ("1ME", "MS", "instant", "2001-01-15", "2001-03-31"),
        ("1ME", "MS", "start", "2001-07-01", "2001-09-30"),
    ],
)
def test_calendar_totals_only_read_previous_year_for_overlapping_period(tmp_path, freq, dates, position, start, end):
    p = _hourly(DatasetProcessing, 0, 0)
    p.item, p.sim_varunit, p.case_accumulated = "Precipitation", "mm", "run"
    p.sim_data_groupby, p.time_alignment, p.sim_time_position = "year", "strict", position
    p.sim_tim_res = p.compare_tim_res = freq
    p.process_units = lambda data, unit, source: (data, unit)
    p.date_range = [start, end]
    times = pd.date_range("2000-12-01", "2001-12-31", freq=dates)
    q = xr.DataArray(np.arange(len(times), dtype=float), coords={"time": times}, name="q", attrs={"units": "mm"})
    q.sel(time="2001").to_netcdf(tmp_path / "q_2001.nc")
    previous = tmp_path / "q_2000.nc"
    if pd.Timestamp(start).month == 1:
        q.sel(time="2000").to_netcdf(previous)
    else:
        previous.write_bytes(b"outside selected window")
    (tmp_path / "scratch").mkdir()
    p.preprocess_yearly_files(str(tmp_path), 2001, 2001, freq, "mm", ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        np.testing.assert_array_equal(out.q, np.ones(3))


@pytest.mark.parametrize("offset,expected", [(2, [1, 2, 3, 4]), (-8, [2, 3, 4, 5])])
def test_grid_borrows_january_records_on_last_day_of_360_day_year(tmp_path, offset, expected):
    pytest.importorskip("cftime")
    times = xr.date_range("2001-12-30", periods=8, freq="6h", calendar="360_day", use_cftime=True)
    q = xr.DataArray(np.arange(8.0), coords={"time": times}, name="q", attrs={"units": "m3 s-1"})
    for year in (2001, 2002):
        q.isel(time=times.year == year).to_netcdf(tmp_path / f"q_{year}.nc")
    (tmp_path / "scratch").mkdir()
    p = _hourly(DatasetProcessing, 0, offset)
    p.sim_data_groupby, p.sim_time_position, p.time_alignment = "year", "end", "strict"
    p.sim_tim_res = p.compare_tim_res = "6h"
    p.date_range = ["2001-12-30", "2001-12-30"]
    p.preprocess_yearly_files(str(tmp_path), 2001, 2001, "6h", "m3 s-1", ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        np.testing.assert_array_equal(out.q, expected)


@pytest.mark.parametrize("kind", ["grid", "stn"])
def test_native_cama_sample_crossing_into_next_day(tmp_path, kind):
    from tests.test_cama_native import _output
    from tests.test_cama_native import _processor as cama_processor

    path = _output(tmp_path / "model", "bin", True, hours=6)
    second = _output(tmp_path / "second", "bin", False, hours=6)
    (np.fromfile(second, dtype="<f4") + 366 * 4).astype("<f4").tofile(path.parent / "outflw2001.bin")
    proc = cama_processor(tmp_path, path, kind, "6h")
    proc.sim_eyear = 2001
    proc.compare_tzone = -6
    proc.compare_tim_res = "1D"
    proc.date_range = ["2000-12-31", "2000-12-31"]
    proc.prepare_source("sim")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as ds:
        actual = ds.outflw.sel(lat=30.625, lon=114.625)
        np.testing.assert_allclose(actual.values, [10000 + 365 * 4 + 2.5])


def test_daily_point_shifts_but_calendar_average_keeps_its_day():
    stamp = pd.Timestamp("2000-12-31 18:00")
    data = xr.DataArray([7.0], coords={"time": [stamp]})
    proc = _hourly(DatasetProcessing, 0, 8)
    proc.sim_time_position = "instant"
    actual = proc.check_dataset_time_integrity(data, 2001, 2001, "1D", "sim")
    assert list(actual.indexes["time"]) == [pd.Timestamp("2001-01-01 02:00")]
    proc.sim_time_position = "center"
    proc.date_range = ["2000-12-31", "2000-12-31"]
    actual = proc.check_dataset_time_integrity(data, 2000, 2000, "1D", "sim")
    assert actual.item() == 7.0
    assert actual.indexes["time"][0].day == 31


@pytest.mark.parametrize("kind", ["grid", "stn"])
def test_midyear_shift_does_not_probe_unneeded_years(tmp_path, kind):
    from tests.test_cama_native import _output
    from tests.test_cama_native import _processor as cama_processor

    path = _output(tmp_path / "model", "bin", True, hours=6)
    (path.parent / "outflw2001.bin").write_bytes(b"outside selected window")
    proc = cama_processor(tmp_path, path, kind, "6h")
    proc.compare_tzone = -6
    proc.compare_tim_res = "1D"
    proc.date_range = ["2000-01-02", "2000-01-02"]
    proc.prepare_source("sim")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as ds:
        np.testing.assert_allclose(ds.outflw.sel(lat=30.625, lon=114.625), [10006.5])


@pytest.mark.parametrize("model,methods", [("case", "time: point"), ("CAM6", "")])
def test_auto_daily_instant_uses_project_clock_for_grid_and_station(tmp_path, model, methods):
    stamps = pd.date_range("2000-12-31 18:00", periods=2, freq="D")
    data = xr.Dataset(
        {"q": ("time", [7.0, 9.0], {"units": "m3 s-1", "cell_methods": methods})}, coords={"time": stamps}
    )
    for year in (2000, 2001):
        data.sel(time=str(year)).to_netcdf(tmp_path / f"q_{year}.nc")
    (tmp_path / "scratch").mkdir()
    for cls in (DatasetProcessing, StationDatasetProcessing):
        p = _hourly(cls, 0, 8)
        p.case_model = model
        p.sim_time_position = "auto"
        p.sim_tim_res = "1D"
        p.time_alignment = "strict"
        if cls is StationDatasetProcessing:
            result = p.process_single_station_data(data, 2001, 2001, "sim")
            np.testing.assert_array_equal(result, [7.0])
        else:
            p.sim_data_groupby = "year"
            p.preprocess_yearly_files(str(tmp_path), 2001, 2001, "1D", "m3 s-1", ["q"], str(tmp_path), "", "q_", "sim")
            with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
                assert list(out.indexes["time"]) == [pd.Timestamp("2001-01-01 02:00")]
                np.testing.assert_array_equal(out.q, [7.0])


@pytest.mark.parametrize(
    "position,offset,prefix",
    [("end", 2, "q_"), ("auto", 5.5, "q_"), ("auto", 2, "hist_cama_"), ("auto", 0, "hist_cama_")],
)
@pytest.mark.parametrize("mode", ["strict", "intersection"])
def test_year_end_interval_from_next_file(tmp_path, position, offset, prefix, mode):
    from tests.test_station_clock_regressions import _bounded

    stamps = pd.date_range("2001-12-31", periods=5, freq="6h")
    data = _bounded(stamps, pd.Timedelta(hours=6), np.arange(5.0))
    if position == "end" or prefix == "hist_cama_":
        data = data.drop_vars("time_bnds")
        data.time.attrs.clear()
    data.q.attrs["units"] = "m3 s-1"
    for year in (2001, 2002):
        data.sel(time=str(year)).to_netcdf(tmp_path / f"{prefix}{year}.nc")
    (tmp_path / "scratch").mkdir()
    p = _hourly(DatasetProcessing, 0, offset)
    if prefix == "hist_cama_":
        p.case_model = "CoLM"
    p.sim_data_groupby = "year"
    p.sim_time_position = position
    p.sim_tim_res = p.compare_tim_res = "6h"
    p.time_alignment = mode
    p.date_range = ["2001-12-31", "2001-12-31"]
    p.preprocess_yearly_files(str(tmp_path), 2001, 2001, "6h", "m3 s-1", ["q"], str(tmp_path), "", prefix, "sim")
    with xr.open_dataset(tmp_path / f"scratch/sim_{prefix}2001.nc") as out:
        centers = stamps + pd.Timedelta(hours=offset - 3)
        np.testing.assert_array_equal(out.q, np.arange(5.0)[centers.day == 31])


@pytest.mark.parametrize("mode", ["run", "day"])
@pytest.mark.parametrize(
    "position,offset,layout",
    [("auto", 6, "year"), ("end", 8, "year"), ("end", 6, "split"), ("auto", 8, "split"), ("end", 6, "gap")],
)
def test_shifted_january_total_needs_its_december_predecessor(tmp_path, mode, position, offset, layout):
    from tests.test_station_clock_regressions import _bounded

    stamps = pd.date_range("2000-12-31 18:00", periods=5, freq="6h")
    totals = [6, 10, 11, 13, 16] if mode == "run" else [6, 10, 1, 3, 6]
    data = _bounded(stamps, pd.Timedelta(hours=6), totals, methods="time: sum")
    if position == "end":
        data = data.drop_vars("time_bnds")
        data.time.attrs.clear()
    data.q.attrs["units"] = "mm"
    split = layout != "year"
    if split:
        # The midnight total and its predecessor are in separate December files.
        previous = data.isel(time=[0])
        if layout == "gap":
            previous = previous.assign_coords(time=[pd.Timestamp("2000-12-31 12:00")])
        previous.to_netcdf(tmp_path / "q_2000123112.nc")
        data.isel(time=[1]).to_netcdf(tmp_path / "q_2000123118.nc")
        data.isel(time=slice(2, None)).to_netcdf(tmp_path / "q_20010101.nc")
    else:
        for year in (2000, 2001):
            data.sel(time=str(year)).to_netcdf(tmp_path / f"q_{year}.nc")
    (tmp_path / "scratch").mkdir()
    p = _hourly(DatasetProcessing, 0, offset)
    p.item, p.sim_varunit, p.case_accumulated = "Precipitation", "mm", mode
    p.sim_data_groupby, p.sim_time_position, p.time_alignment = "day" if split else "year", position, "strict"
    p.sim_tim_res = p.compare_tim_res = "6h"
    p.process_units = lambda data, unit, source: (data, unit)
    preprocess = p.preprocess_non_yearly_files if split else p.preprocess_yearly_files
    preprocess(str(tmp_path), 2001, 2001, "6h", "mm", ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        np.testing.assert_array_equal(out.q, [np.nan if layout == "gap" else 4, 1, 2, 3])


@pytest.mark.parametrize("hours,zone", [(3, 8), (1, 5.5), (6, -2), (3, 6)])
@pytest.mark.parametrize("position", ["start", "center", "end", "auto"])
def test_local_daily_mean_uses_interval_midpoints(hours, zone, position):
    step = pd.Timedelta(hours=hours)
    starts = pd.date_range("2000-12-30", "2001-01-04", freq=f"{hours}h", inclusive="left")
    values = np.arange(1.0, len(starts) + 1)
    labels = starts + step * {"start": 0, "center": 0.5, "end": 1, "auto": 0.5}[position]
    data = xr.Dataset(
        {"q": ("time", values, {"units": "m3 s-1", "cell_methods": "time: mean"})}, coords={"time": labels}
    )
    raw = data.q
    if position == "auto":
        data["time_bnds"] = (("time", "nv"), np.column_stack([starts, starts + step]))
        data.time.attrs["bounds"] = "time_bnds"
        raw = raw.assign_coords(_ob_interval_start=("time", starts))
    centers = starts + step / 2 + pd.Timedelta(hours=zone)
    expected = [values[centers.normalize() == day].mean() for day in pd.date_range("2001-01-01", periods=2)]
    for cls in (DatasetProcessing, StationDatasetProcessing):
        proc = _hourly(cls, 0, zone)
        proc.sim_tim_res, proc.sim_time_position, proc.time_alignment = f"{hours}h", position, "strict"
        proc.date_range = ["2001-01-01", "2001-01-02"]
        if cls is DatasetProcessing:
            grid = proc._aligned_grid_amounts(raw, "sim", None, 2001, 2001, proc.sim_tim_res, "m3 s-1", [], single=True)
            result = proc._resample_to_compare_resolution(grid, "grid")
        else:
            result = proc.process_single_station_data(data, 2001, 2001, "sim")
        np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("group", ["year", "month"])
@pytest.mark.parametrize("position", ["start", "end", "auto"])
@pytest.mark.parametrize("alignment", ["intersection", "strict"])
def test_shifted_midpoint_selects_previous_year_in_narrow_window(tmp_path, group, position, alignment):
    step = pd.Timedelta(hours=3)
    starts = pd.date_range("2000-12-31 12:00", periods=7, freq="3h")
    labels = starts if position == "start" else starts + step
    data = xr.Dataset({"q": ("time", np.cumsum(np.arange(1.0, 8)), {"units": "mm"})}, coords={"time": labels})
    if position == "auto":
        data["time_bnds"] = (("time", "nv"), np.column_stack([starts, starts + step]))
        data.time.attrs["bounds"] = "time_bnds"
        data.time.encoding["units"] = "hours since 2000-12-31"
    for year in (2000, 2001):
        filename = str(year) if group == "year" else ("200012" if year == 2000 else "200101")
        data.sel(time=str(year)).to_netcdf(tmp_path / f"q_{filename}.nc")
    (tmp_path / "scratch").mkdir()
    p = _hourly(DatasetProcessing, 0, 8)
    p.sim_data_groupby, p.sim_time_position, p.time_alignment = group, position, alignment
    p.sim_tim_res, p.item, p.sim_varunit, p.case_accumulated = "3h", "Precipitation", "mm", "run"
    p.date_range = ["2001-01-01 06:30", "2001-01-01 09:30"]
    p.process_units = lambda data, unit, source: (data, unit)
    p.check_all(str(tmp_path), 2001, 2001, "3h", "mm", ["q"], group, str(tmp_path), "", "q_", "sim")
    # The 21–00 and 00–03 UTC intervals both contribute, including their predecessor for differencing.
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        np.testing.assert_array_equal(out.q, [4 + 5])


@pytest.mark.parametrize("group", ["year", "stn"])
def test_cf_hourly_bounds_override_midnight_phase(tmp_path, group):
    # Non-aligned 3h intervals, each labelled at its right edge.
    starts = pd.date_range("2000-12-31 12:30", periods=12, freq="3h")
    ends = starts + pd.Timedelta(hours=3)
    values = np.arange(len(starts), dtype=float)
    data = xr.Dataset(
        {
            "q": ("time", values, {"units": "m3 s-1", "cell_methods": "time: mean"}),
            "time_bnds": (("time", "nv"), np.column_stack([starts, ends])),
        },
        coords={"time": ends},
    )
    data.time.attrs["bounds"] = "time_bnds"
    data.time.encoding["units"] = "minutes since 2000-12-31"
    p = _hourly(StationDatasetProcessing if group == "stn" else DatasetProcessing, 0, 8)
    p.sim_time_position, p.sim_tim_res, p.time_alignment = "auto", "3h", "strict"
    p.date_range = ["2001-01-01 01:00", "2001-01-01 04:00"]
    if group == "stn":
        actual = p.process_single_station_data(data, 2001, 2001, "sim")
    else:
        p.sim_data_groupby = group
        (tmp_path / "scratch").mkdir()
        for year in (2000, 2001):
            data.sel(time=str(year)).to_netcdf(tmp_path / f"q_{year}.nc")
        p.preprocess_yearly_files(str(tmp_path), 2001, 2001, "3h", "m3 s-1", ["q"], str(tmp_path), "", "q_", "sim")
        with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as result:
            assert "_ob_interval_midpoint" not in result
            actual = result.q.load()
    np.testing.assert_allclose(actual, [1.5])


@pytest.mark.parametrize("first, expected", [("00:00", 4.5), ("04:00", 5.0)])
def test_short_first_cf_interval_preserves_later_midpoints(tmp_path, first, expected):
    edges = pd.date_range("2001-01-01", periods=9, freq="3h")
    bounds = np.column_stack([edges[:-1], edges[1:]])
    bounds[0, 0] = pd.Timestamp("2001-01-01 01:00")
    data = xr.Dataset(
        {"q": ("time", np.arange(1.0, 9.0), {"units": "m3 s-1"}), "time_bnds": (("time", "nv"), bounds)},
        coords={"time": edges[1:]},
    )
    data.time.attrs["bounds"] = "time_bnds"
    data.time.encoding["units"] = "minutes since 2001-01-01"
    data.to_netcdf(tmp_path / "q_2001.nc")
    (tmp_path / "scratch").mkdir()
    for cls in (StationDatasetProcessing, DatasetProcessing):
        p = _hourly(cls, 0, 0)
        p.sim_time_position, p.sim_tim_res = "auto", "3h"
        p.date_range = [f"2001-01-01 {first}", "2001-01-01"]
        if cls is StationDatasetProcessing:
            actual = p.process_single_station_data(data, 2001, 2001, "sim")
        else:
            p.sim_data_groupby = "year"
            p.preprocess_yearly_files(str(tmp_path), 2001, 2001, "3h", "m3 s-1", ["q"], str(tmp_path), "", "q_", "sim")
            actual = xr.load_dataset(tmp_path / "scratch/sim_q_2001.nc").q
        np.testing.assert_allclose(actual, [expected])


@pytest.mark.parametrize("freq,source_freq", [("1YE", "YS"), ("1ME", "MS"), ("1D", "D"), ("6h", "6h")])
def test_colm_end_labels_filed_by_timestamp_keep_second_year_in_phase(tmp_path, freq, source_freq):
    p = _hourly(DatasetProcessing, 0, 0)
    p.case_model, p.sim_data_groupby, p.sim_time_position = "CoLM", "year", "auto"
    p.sim_tim_res = p.compare_tim_res = freq
    p.date_range, p.time_alignment = None, "strict"
    edges = pd.date_range("2000-01-01" if freq == "1YE" else "2001-01-01", "2003-01-01", freq=source_freq)
    data = xr.DataArray(np.arange(1.0, len(edges)), coords={"time": edges[1:]}, name="q", attrs={"units": "m3 s-1"})
    (tmp_path / "scratch").mkdir()
    for year in (2001, 2002, 2003):
        data.sel(time=str(year)).to_netcdf(tmp_path / f"case_hist_cama_{year}.nc")
    for year in (2001, 2002):
        p.minyear = p.maxyear = year
        p.preprocess_yearly_files(
            str(tmp_path), year, year, freq, "m3 s-1", ["q"], str(tmp_path), "", "case_hist_cama_", "sim"
        )
        with xr.open_dataset(tmp_path / f"scratch/sim_case_hist_cama_{year}.nc") as out:
            np.testing.assert_array_equal(out.q, data.values[edges[:-1].year == year])


@pytest.mark.parametrize("offset", [-8, 8])
def test_overlapping_files_do_not_stop_timezone_borrowing_or_hide_seed(tmp_path, offset):
    p = _hourly(DatasetProcessing, 0, offset)
    p.sim_data_groupby, p.compare_tim_res, p.time_alignment = "month", "1h", "strict"
    p.item, p.sim_varunit, p.case_accumulated = "Precipitation", "mm", "run"
    p.process_units = lambda data, unit, source: (data, unit)
    if offset < 0:
        p.date_range = ["2001-12-31 16:00", "2001-12-31"]
        files = [("20011231", 0, 10), ("2002010100", 9, 15), ("2002010105", 14, 15), ("2002010106", 14, 20)]
    else:
        p.date_range = ["2001-01-01", "2001-01-01 07:59"]
        files = [("2000123115", 0, 2), ("2000123116", 1, 4), ("2000123118", 3, 10), ("20010101", 9, 20)]
    year = 2001 if offset < 0 else 2000
    times = pd.date_range(f"{year}-12-31 15:00", periods=20, freq="h")
    increments = np.arange(1.0, 21.0)
    totals = xr.DataArray(increments.cumsum(), coords={"time": times}, name="q", attrs={"units": "mm"})
    for name, start, stop in files:
        totals[start:stop].to_netcdf(tmp_path / f"q_{name}.nc")
    (tmp_path / "scratch").mkdir()
    p.preprocess_non_yearly_files(str(tmp_path), 2001, 2001, "1h", "mm", ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        np.testing.assert_array_equal(out.q, increments[9:17] if offset < 0 else increments[1:9])


@pytest.mark.parametrize("position,long_file", [("auto", True), ("auto", False), ("end", True)])
def test_interval_filed_by_start_is_borrowed_without_timezone_shift(tmp_path, position, long_file):
    p = _hourly(DatasetProcessing, 0, 0)
    p.sim_time_position, p.sim_data_groupby, p.time_alignment = position, "year", "strict"
    p.sim_tim_res = p.compare_tim_res = "3h"
    starts = pd.date_range("2000-12-31 23:00", periods=2921 if long_file else 10, freq="3h")
    centers = starts + pd.Timedelta(minutes=90)
    ends = starts + pd.Timedelta(hours=3)
    data = xr.Dataset(
        {"q": ("time", np.arange(1.0, len(starts) + 1), {"units": "m3 s-1"})},
        coords={"time": centers if position == "auto" else ends},
    )
    if position == "auto":
        data["time_bnds"] = (("time", "nv"), np.column_stack([starts, ends]))
        data.time.attrs["bounds"] = "time_bnds"
        data.time.encoding["units"] = "minutes since 2000-12-31"
    data.isel(time=slice(0, 1)).to_netcdf(tmp_path / "q_2000.nc")
    data.isel(time=slice(1, None)).to_netcdf(tmp_path / "q_2001.nc")
    (tmp_path / "scratch").mkdir()
    p.preprocess_yearly_files(str(tmp_path), 2001, 2001, "3h", "m3 s-1", ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        np.testing.assert_array_equal(out.q, data.q[:8])
        np.testing.assert_array_equal(out.time, centers[:8])
