"""Regression checks for streamed interval statistics and ordinary grid inputs."""

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data import mpas_monthly
from openbench.data.processing import DatasetProcessing


def test_snapshot_leap_year_signed_runoff_and_missing_intervals(monkeypatch):
    def records(*args, wind=None):
        assert wind is None
        for i in range(367):
            yield (
                str(i),
                {
                    "sfcrunoff": np.array([2.0 * i, np.nan]),
                    "udrunoff": np.array([-float(i), 0.0]),
                    "t2m": np.array([float(i), np.nan if i == 31 else 0.0]),
                },
            )

    monkeypatch.setattr(mpas_monthly, "_year_records", records)
    mesh = SimpleNamespace(ids=[1, 2])
    variables = ["Total_Runoff", "Surface_Air_Temperature"]
    with pytest.raises(ValueError, match="Negative udrunoff increment"):
        next(mpas_monthly.iter_cells([], mesh, 2000, "Day", variables))
    blocks = list(mpas_monthly.iter_cells([], mesh, 2000, "Day", variables, signed_udrunoff=True))
    assert len(blocks) == 12
    assert blocks[1][0] == [datetime(2000, 2, 15)]
    for month, (_, block) in enumerate(blocks, 1):
        np.testing.assert_allclose(block["Total_Runoff"], [[1.0, np.nan]])
        assert bool(np.isnan(block["Surface_Air_Temperature"][0, 1])) == (month <= 2)
    assert blocks[-1][1]["Surface_Air_Temperature"][0, 0] == 366 - 31 / 2


@pytest.mark.parametrize("group", ["year", "month"])
def test_subdaily_grid_monthly_result_matches_whole_year(tmp_path, group):
    processor = object.__new__(DatasetProcessing)
    processor.sim_source = "case"
    processor.case_model = "CoLM"
    processor.sim_time_position = "start"
    processor.sim_data_type = processor.ref_data_type = "grid"
    processor.time_alignment = "strict"
    processor.item = "Sensible_Heat"
    processor.sim_varname = ["q"]
    processor.sim_varunit = "W m-2"
    processor.compare_tim_res = "1ME"
    processor.sim_data_groupby = group
    processor.apply_custom_filter = lambda source, ds, names: ds[names[0]]
    processor.process_units = lambda ds, units, source: (ds, units)
    processor.coordinate_map = {}
    stamps = pd.date_range("2000-01-01", periods=366 * 4, freq="6h")
    data = xr.DataArray(np.arange(len(stamps), dtype=float), coords={"time": stamps}, name="q")
    data[stamps.month == 2] = np.nan
    data[1] = np.nan
    (tmp_path / "scratch").mkdir()
    if group == "year":
        data.to_netcdf(tmp_path / "q_2000.nc")
        method = processor.preprocess_yearly_files
    else:
        for month, block in data.groupby("time.month"):
            block.to_netcdf(tmp_path / f"q_2000-{month:02}.nc")
        method = processor.preprocess_non_yearly_files
    method(str(tmp_path), 2000, 2000, "6h", "W m-2", ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2000.nc") as out:
        assert out.sizes["time"] == 12
        actual = processor._resample_to_compare_resolution(out.q, "grid")
        xr.testing.assert_allclose(actual, data.resample(time="1ME").mean())


def test_generic_snapshot_blocks_handle_rectangular_grids_and_bound_consumption():
    from openbench.data.interval_aggregation import iter_snapshot_blocks

    consumed = []

    def records():
        for i in range(125):
            consumed.append(i)
            yield str(i), {"storage": np.full((2, 3), i * 2.0), "temp": np.full((2, 3), i * 1.0)}

    blocks = iter_snapshot_blocks(
        records(),
        2001,
        6,
        24,
        (2, 3),
        {"flow": ("storage",), "temperature": ("temp",)},
        {"flow"},
        lambda key, delta, path: delta,
    )
    dates, block = next(blocks)
    assert len(consumed) == 125
    assert dates[-1] == datetime(2001, 1, 31, 12)
    assert block["flow"].shape == (31, 2, 3)
    np.testing.assert_allclose(block["flow"], 8)
    np.testing.assert_allclose(block["temperature"][-1], 122)
    with pytest.raises(ValueError, match="Missing snapshot"):
        next(blocks)


@pytest.mark.parametrize("group", ["year", "month"])
@pytest.mark.parametrize(
    "position,seed", [("start", 100.0), ("auto", 100.0), ("end", 100.0), ("start", 500.0), ("start", None)]
)
@pytest.mark.parametrize("hours", [6, 24])
def test_run_differences_require_adjacent_predecessor(tmp_path, group, position, seed, hours):
    processor = object.__new__(DatasetProcessing)
    processor.sim_source = "case"
    processor.case_model = "WRF"
    processor.case_accumulated = "run"
    processor.sim_time_position = position
    processor.sim_data_type = processor.ref_data_type = "grid"
    processor.time_alignment = "strict"
    processor.item = "Precipitation"
    processor.sim_varname = ["q"]
    processor.sim_varunit = "mm"
    processor.compare_tim_res = "1D"
    processor.sim_data_groupby = group
    processor.apply_custom_filter = lambda source, ds, names: ds[names[0]]
    processor.process_units = lambda ds, units, source: (ds, units)
    processor.coordinate_map = {}
    freq = "1D" if hours == 24 else "6h"
    stamps = pd.date_range("2001-01-01", periods=365 * 24 // hours, freq=freq)
    if position == "end":
        stamps += pd.Timedelta(hours=hours)
    stamps = stamps.insert(0, stamps[0] - pd.Timedelta(hours=hours if seed is not None else 2 * hours))
    data = xr.DataArray(100.0 + np.arange(len(stamps)), coords={"time": stamps}, name="q", attrs={"units": "mm"})
    data[0] = seed if seed is not None else 100.0
    (tmp_path / "scratch").mkdir()
    for year, subset in data.groupby("time.year"):
        if group == "year":
            subset.to_netcdf(tmp_path / f"q_{year}.nc")
        else:
            for month, block in subset.groupby("time.month"):
                block.to_netcdf(tmp_path / f"q_{year}-{month:02}.nc")
    method = processor.preprocess_yearly_files if group == "year" else processor.preprocess_non_yearly_files
    method(str(tmp_path), 2001, 2001, freq, "mm", ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        expected = np.full(365, 24 / hours)
        if seed != 100.0:
            expected[0] = np.nan if hours == 24 else 3.0
        np.testing.assert_allclose(out.q.values, expected)


@pytest.mark.parametrize("group", ["single", "year", "month"])
@pytest.mark.parametrize("hours", [1, 3])
def test_end_labelled_precipitation_rates_use_adjacent_snapshots(tmp_path, group, hours):
    proc = object.__new__(DatasetProcessing)
    proc.sim_source = "case"
    proc.case_model = "WRF" if hours == 3 else "ICON"
    proc.case_accumulated = "run"
    proc.sim_time_position = "end"
    proc.sim_data_type = proc.ref_data_type = "grid"
    proc.time_alignment = "intersection"
    proc.item = "Precipitation"
    proc.sim_varname = ["q"]
    proc.sim_varunit = "mm hr-1"
    proc.compare_tim_res = f"{hours}h"
    proc.sim_data_groupby = group
    proc.apply_custom_filter = lambda source, ds, names: ds[names[0]]
    proc.coordinate_map = {}
    proc.minyear = proc.maxyear = 2001
    proc.num_cores = 1
    proc.get_optimal_cores = lambda _: 1
    times = pd.date_range("2001-01-01", periods=7, freq=proc.compare_tim_res).delete(2)
    times = times.append(pd.date_range("2002-01-01", periods=2, freq=proc.compare_tim_res) - pd.Timedelta(hours=hours))
    data = xr.DataArray(
        np.array([0, 2, 6, 8, 1, 3, 100, 102], dtype=float) * hours,
        coords={"time": times},
        name="q",
        attrs={"units": "mm"},
    )
    (tmp_path / "scratch").mkdir()
    if group == "single":
        data.to_netcdf(tmp_path / "q_.nc")
        method = proc.preprocess_single_file
    else:
        for year, subset in data.groupby("time.year"):
            if group == "year":
                subset.to_netcdf(tmp_path / f"q_{year}.nc")
            else:
                for month, block in subset.groupby("time.month"):
                    block.to_netcdf(tmp_path / f"q_{year}-{month:02}.nc")
        method = proc.preprocess_yearly_files if group == "year" else proc.preprocess_non_yearly_files
    method(str(tmp_path), 2001, 2001, proc.compare_tim_res, proc.sim_varunit, ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        np.testing.assert_allclose(out.q[:6], [48, np.nan, np.nan, 48, np.nan, 48])
        assert out.q[-1].item() == 48


@pytest.mark.parametrize("seed", [None, 4.0])
def test_running_precipitation_rate_needs_previous_snapshot(seed):
    proc = object.__new__(DatasetProcessing)
    proc.item = "Precipitation"
    proc.sim_source = "case"
    proc.case_accumulated = "run"
    proc.sim_time_position = "instant"
    ds = xr.DataArray([10.0, 16.0], coords={"time": pd.date_range("2001-01-01", periods=2, freq="3h")}, name="q")
    previous = (
        None if seed is None else xr.DataArray([seed], coords={"time": [pd.Timestamp("2000-12-31 21:00")]}, name="q")
    )
    result = proc._aligned_grid_amounts(ds, "sim", previous, 2001, 2001, "3h", "mm hr-1", [])
    np.testing.assert_allclose(result, [np.nan if seed is None else 2.0, 2.0])
    assert result.attrs["units"] == "mm hr-1"


@pytest.mark.parametrize(
    "position,unit,window",
    [
        ("auto", "mm", None),
        ("end", "mm hr-1", None),
        ("center", "mm", None),
        ("center", "mm", ["2000-02-01", "2000-02-05"]),
    ],
)
def test_subdaily_files_close_each_month_and_keep_previous_total(tmp_path, monkeypatch, position, unit, window):
    from xarray.backends.netCDF4_ import NetCDF4ArrayWrapper

    from openbench.data import _processing_yearly as yearly

    if position == "end":
        monkeypatch.setattr(yearly, "_REDUCED_YEAR_MEMORY", 1)
    proc = object.__new__(DatasetProcessing)
    proc.sim_source, proc.case_model, proc.item = "case", "WRF", "Precipitation"
    proc.sim_data_type = proc.ref_data_type = "grid"
    proc.sim_time_position, proc.case_accumulated = position, "run"
    proc.date_range = window
    proc.sim_varname, proc.sim_varunit = ["q"], unit
    proc.sim_data_groupby, proc.compare_tim_res, proc.time_alignment = "day", "1ME", "strict"
    proc.coordinate_map = {}
    proc.apply_custom_filter = lambda source, ds, names: ds[names[0]]
    proc.process_units = lambda ds, units, source: (ds, units)
    (tmp_path / "scratch").mkdir()
    edge = pd.date_range("2000-01-01", periods=366 * 4, freq="6h")
    stamps = edge + pd.Timedelta(hours={"auto": 0, "end": 6, "center": 3}[position])
    raw = np.arange(len(edge), dtype=float) * 6
    raw[edge.month >= 3] -= raw[edge.month == 3][0]  # March restart
    raw[edge.month == 5] = np.nan
    data = xr.DataArray(raw, coords={"time": stamps}, name="q", attrs={"units": "mm"})
    for month in range(1, 13):
        for part, indices in enumerate(np.array_split(np.where(edge.month == month)[0], 2)):
            data.isel(time=indices).to_netcdf(tmp_path / f"q_2000-{month:02}-{1 + part * 15:02}.nc")

    open_sources = set()
    select = proc.select_var
    reads = []
    getitem = NetCDF4ArrayWrapper._getitem

    def read(wrapper, *args, **kwargs):
        result = getitem(wrapper, *args, **kwargs)
        if wrapper.variable_name == "q":
            reads.append(result.size)
        return result

    def tracked(*args, **kwargs):
        field, source = select(*args, **kwargs)
        path = args[3]
        open_sources.add(path)
        close = source._close

        def release():
            open_sources.remove(path)
            close()

        source.set_close(release)
        assert len(open_sources) <= 2
        return field, source

    monkeypatch.setattr(proc, "select_var", tracked)
    monkeypatch.setattr(NetCDF4ArrayWrapper, "_getitem", read)
    proc.preprocess_non_yearly_files(str(tmp_path), 2000, 2000, "6h", unit, ["q"], str(tmp_path), "", "q_", "sim")
    assert not open_sources
    if position != "end" and not window:  # In-memory reduction can share the read with the next month's seed.
        assert sum(reads) == len(edge)
    amounts = data.assign_coords(time=edge).diff("time")
    amounts = amounts.where(amounts >= 0)
    if window:
        amounts = amounts.sel(time=slice(*window))
    expected = (
        amounts.resample(time="1ME").sum(min_count=1) if unit == "mm" else (amounts / 6).resample(time="1ME").mean()
    )
    with xr.open_dataset(tmp_path / "scratch/sim_q_2000.nc") as out:
        xr.testing.assert_allclose(out.q, expected)
        assert out.time.attrs["_openbench_temporal_resolution"] == "1ME"
    assert [p.name for p in (tmp_path / "scratch").iterdir()] == ["sim_q_2000.nc"]


@pytest.mark.parametrize("defect", ["gap", "duplicate", "misfiled", "partial_window", "empty_window"])
def test_monthly_windows_fall_back_to_whole_year_time_validation(tmp_path, monkeypatch, defect):
    from openbench.data import _processing_yearly as yearly

    monkeypatch.setattr(yearly, "_REDUCED_YEAR_MEMORY", 1)
    proc = object.__new__(DatasetProcessing)
    proc.sim_source, proc.item = "case", "Sensible_Heat"
    proc.sim_data_type = proc.ref_data_type = "grid"
    proc.sim_time_position, proc.time_alignment = "start", "strict"
    proc.sim_varname, proc.sim_varunit, proc.compare_tim_res = ["q"], "W m-2", "1ME"
    proc.coordinate_map = {}
    proc.apply_custom_filter = lambda source, ds, names: ds[names[0]]
    proc.process_units = lambda ds, units, source: (ds, units)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    stamps = pd.date_range("2001-01-01", periods=365 * 4, freq="6h")
    if defect == "partial_window":
        proc.item, proc.sim_varunit, proc.case_accumulated = "Precipitation", "mm", "run"
    for month in range(1, 13):
        times = stamps[stamps.month == month]
        if month == 4 and defect == "gap":
            times = times.delete(1)
        if month == 4 and defect == "duplicate":
            times = times.delete(1).insert(1, times[0])
        label = {4: 5, 5: 4}.get(month, month) if defect == "misfiled" else month
        values = stamps.get_indexer(times).astype(float) if defect == "partial_window" else times.month.astype(float)
        xr.DataArray(values, coords={"time": times}, name="q", attrs={"units": proc.sim_varunit}).to_netcdf(
            tmp_path / f"q_2001-{label:02}.nc"
        )
    args = (str(tmp_path), 2001, 2001, "6h", proc.sim_varunit, ["q"], str(tmp_path), "", "q_", "sim")
    if defect == "empty_window":
        proc.date_range = ["2001-03-01 00:00", "2001-03-01 02:00"]
        assert proc.preprocess_non_yearly_files(*args) == "empty"
        assert not list(scratch.iterdir())
    elif defect == "partial_window":
        proc.date_range = ["2001-03-01", "2001-04-10"]
        proc.preprocess_non_yearly_files(*args)
        with xr.open_dataset(scratch / "sim_q_2001.nc") as out:
            # The first increment in March needs the final total from February.
            np.testing.assert_array_equal(out.q, [31 * 4, 10 * 4])
    elif defect != "misfiled":
        with pytest.raises(ValueError, match="complete|duplicate"):
            proc.preprocess_non_yearly_files(*args)
        assert not list(scratch.iterdir())
    else:
        proc.preprocess_non_yearly_files(*args)
        with xr.open_dataset(scratch / "sim_q_2001.nc") as out:
            np.testing.assert_array_equal(out.q, np.arange(1, 13))


def test_snapshot_output_budget_subdivides_month_without_losing_boundary(monkeypatch):
    from openbench.data import interval_aggregation as agg

    def records():
        for i in range(366 * 4 + 1):
            yield str(i), {"rain": np.full(2, float(i)), "temp": np.full(2, 2.0 * i)}

    def blocks():
        return agg.iter_snapshot_blocks(
            records(), 2000, 6, 24, (2,), {"P": ("rain",), "T": ("temp",)}, {"P"}, lambda k, d, p: d
        )

    baseline = list(blocks())
    monkeypatch.setattr(agg, "_MAX_OUTPUT_BYTES", 5 * 2 * 2 * 8)
    split = list(blocks())
    assert max(len(t) for t, _ in split) == 5
    assert [d for t, _ in split for d in t] == [d for t, _ in baseline for d in t]
    for name in ("P", "T"):
        np.testing.assert_array_equal(
            np.concatenate([v[name] for _, v in split]), np.concatenate([v[name] for _, v in baseline])
        )


@pytest.mark.parametrize("bounded", [True, False])
@pytest.mark.parametrize("lag", [None, 6, 12])
@pytest.mark.parametrize("unit,amount", [("mm hr-1", 1), ("mm", 6)])
def test_running_totals_use_interval_start_and_adjacent_raw_clock(tmp_path, bounded, lag, unit, amount):
    proc = object.__new__(DatasetProcessing)
    proc.item = "Precipitation"
    proc.sim_source, proc.case_accumulated = "case", "run"
    proc.sim_varname, proc.sim_data_type = ["q"], "grid"
    proc.sim_time_position = "auto" if bounded else "end"
    proc.coordinate_map = {}
    proc.apply_custom_filter = lambda source, ds, names: ds[names[0]]
    stamps = pd.date_range("2001-01-01 06:00", periods=3, freq="6h")
    delta = pd.Timedelta(hours=6)
    data = xr.DataArray([16.0, 22.0, 28.0], coords={"time": stamps}, name="q", attrs={"units": "mm"})
    if bounded:
        data = data.assign_coords(_ob_interval_start=("time", stamps - delta))
    if lag:
        prev = stamps[:1] - pd.Timedelta(hours=lag)
        previous = xr.Dataset({"q": ("time", [10.0], {"units": "mm"})}, coords={"time": prev})
        if bounded:
            previous["time_bnds"] = (("time", "bounds"), np.column_stack([prev - delta, prev]))
        previous.to_netcdf(tmp_path / "q_2000.nc")

    seed = proc._run_seed(data, 2001, str(tmp_path), "q_", "", ["q"], "sim", "6h", yearly=True)
    result = proc._aligned_grid_amounts(data, "sim", seed, 2001, 2001, "6h", unit, [])
    np.testing.assert_allclose(result[:4], [amount if lag == 6 else np.nan, amount, amount, np.nan])


@pytest.mark.parametrize("bounded", [False, True])
def test_single_running_amount_keeps_previous_year_endpoint(tmp_path, bounded):
    proc = object.__new__(DatasetProcessing)
    proc.item = "Precipitation"
    proc.sim_source, proc.case_accumulated = "case", "run"
    proc.sim_data_type = proc.ref_data_type = "grid"
    proc.sim_varname, proc.sim_varunit = ["q"], "mm"
    proc.sim_time_position = "auto" if bounded else "end"
    proc.time_alignment, proc.compare_tim_res = "strict", "6h"
    proc.minyear = proc.maxyear = 2001
    proc.num_cores = 1
    proc.get_optimal_cores = lambda _: 1
    proc.coordinate_map = {}
    proc.apply_custom_filter = lambda source, ds, names: ds[names[0]]
    proc.process_units = lambda ds, units, source: (ds, units)
    proc._find_data_files = lambda *args, **kwargs: pytest.fail("Single should not read another file")
    stamps = pd.date_range("2001-01-01", "2002-01-01", freq="6h")
    data = xr.Dataset({"q": ("time", np.arange(len(stamps), dtype=float))}, coords={"time": stamps})
    if bounded:
        data["time_bnds"] = (("time", "bounds"), np.column_stack([stamps - pd.Timedelta(hours=6), stamps]))
    data.to_netcdf(tmp_path / "q_.nc")
    (tmp_path / "scratch").mkdir()
    proc.preprocess_single_file(str(tmp_path), 2001, 2001, "6h", "mm", ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        np.testing.assert_array_equal(out.q.values, np.ones(1460))


@pytest.mark.parametrize("yearly", [False, True])
def test_cf_bounds_recover_december_even_if_january_started_in_year(tmp_path, yearly):
    proc = object.__new__(DatasetProcessing)
    proc.item = "Precipitation"
    proc.sim_source = "case"
    proc.sim_varname, proc.sim_data_type = ["q"], "grid"
    proc.sim_time_position = "auto"
    proc.apply_custom_filter = lambda source, ds, names: ds[names[0]]
    stamps = pd.DatetimeIndex(["2001-01-01 06:00", "2001-12-31 18:00", "2002-01-01 00:00"])
    starts = stamps - pd.Timedelta(hours=6)
    data = xr.DataArray(
        [1.0, 2.0], dims="time", coords={"time": stamps[:-1], "_ob_interval_start": ("time", starts[:-1])}, name="q"
    )
    following = xr.Dataset(
        {"q": ("time", [3.0]), "time_bnds": (("time", "bnds"), [[starts[-1], stamps[-1]]])},
        coords={"time": stamps[-1:]},
    )
    following.to_netcdf(tmp_path / "q_2002.nc")
    out = proc._include_year_end(data, 2001, str(tmp_path), "q_", "", ["q"], "sim", "6h", yearly=yearly)
    np.testing.assert_array_equal(out.values, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(out["_ob_interval_start"].values, starts)


@pytest.mark.parametrize(
    "frequency,calendar,unit",
    [
        ("1ME", "standard", "mm"),
        ("1D", "noleap", "mm"),
        ("1D", "noleap", "mm hr-1"),
    ],
)
def test_run_seed_uses_native_calendar(tmp_path, frequency, calendar, unit):
    proc = object.__new__(DatasetProcessing)
    proc.sim_source, proc.case_accumulated = "case", "run"
    proc.sim_time_position, proc.sim_data_groupby = "start", "year"
    proc.sim_data_type = proc.ref_data_type = "grid"
    proc.item, proc.sim_varname, proc.sim_varunit = "Precipitation", ["q"], unit
    proc.compare_tim_res = frequency
    proc.coordinate_map = {}
    proc.apply_custom_filter = lambda source, ds, names: ds[names[0]]
    proc.process_units = lambda ds, units, source: (ds, units)
    if calendar == "noleap":
        date = pytest.importorskip("cftime").DatetimeNoLeap
        dates = [date(2000, 12, 31)] + [date(2001, 1, day) for day in range(1, 4)]
    else:
        dates = pd.date_range("2000-12-01", periods=13, freq="MS")
    data = xr.DataArray(100.0 + np.arange(len(dates)), coords={"time": dates}, name="q", attrs={"units": "mm"})
    for year, subset in data.groupby("time.year"):
        subset.to_netcdf(tmp_path / f"q_{year}.nc")
    (tmp_path / "scratch").mkdir()
    proc.preprocess_yearly_files(str(tmp_path), 2001, 2001, frequency, unit, ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2001.nc") as out:
        np.testing.assert_allclose(out.q[:3], 1 if unit == "mm" else 1 / 24)


@pytest.mark.parametrize(
    "frequency,dates",
    [
        ("1D", ["2001-01-01", "2001-01-03", "2001-01-04"]),
        ("1ME", ["2001-01-31", "2001-03-31", "2001-04-30"]),
    ],
)
def test_instant_run_does_not_bridge_missing_periods(frequency, dates):
    proc = object.__new__(DatasetProcessing)
    proc.sim_source, proc.case_accumulated, proc.sim_time_position = "case", "run", "instant"
    proc.item = "Total_Runoff"
    data = xr.DataArray([1.0, 3.0, 4.0], coords={"time": pd.to_datetime(dates)}, name="q")
    result = proc._aligned_grid_amounts(data, "sim", None, 2001, 2001, frequency, "mm", [])
    np.testing.assert_allclose(result, [np.nan, np.nan, 1])


def test_noleap_total_uses_native_clock_before_expanding_february():
    date = pytest.importorskip("cftime").DatetimeNoLeap
    proc = object.__new__(DatasetProcessing)
    proc.sim_source, proc.case_accumulated, proc.sim_time_position = "case", "run", "start"
    proc.item = "Total_Runoff"
    dates = [date(2000, 2, 27), date(2000, 2, 28), date(2000, 3, 1)]
    data = xr.DataArray([1.0, 3.0, 4.0], coords={"time": dates}, name="q")
    result = proc._aligned_grid_amounts(data, "sim", None, 2000, 2000, "1D", "mm", [])
    np.testing.assert_allclose(result.sel(time=slice("2000-02-28", "2000-03-01")), [2.0, np.nan, 1.0])


@pytest.mark.parametrize("target_res", ["1ME", "1D"])
def test_year_accumulated_hourly_grid_month_and_year_groups_agree(tmp_path, target_res):
    dates = pd.date_range("2001-01-01 00:30", "2001-12-31 23:30", freq="h")
    # Cumulative hourly total incrementing by 1 each hour through the year.
    values = np.arange(1, len(dates) + 1, dtype=float)
    results = {}
    for group in ("year", "month"):
        folder = tmp_path / group
        folder.mkdir()
        (folder / "scratch").mkdir()
        if group == "year":
            xr.Dataset(
                {"irrig": ("time", values, {"units": "mm"})},
                coords={"time": dates},
            ).to_netcdf(folder / "case_2001.nc")
        else:
            for month in range(1, 13):
                mask = dates.month == month
                xr.Dataset(
                    {"irrig": ("time", values[mask], {"units": "mm"})},
                    coords={"time": dates[mask]},
                ).to_netcdf(folder / f"case_2001-{month:02d}.nc")
        proc = object.__new__(DatasetProcessing)
        proc.sim_source = "case"
        proc.case_model = "CoLM"
        proc.case_accumulated = "year"
        proc.sim_time_position = "center"
        proc.sim_data_type = proc.ref_data_type = "grid"
        proc.time_alignment = "strict"
        proc.item = "Total_Irrigation_Amount"
        proc.sim_varname = ["irrig"]
        proc.sim_varunit = "mm"
        proc.sim_data_groupby = group
        proc.compare_tim_res = target_res
        proc.minyear = proc.maxyear = 2001
        proc.apply_custom_filter = lambda source, ds, names: ds[names[0]]
        proc.process_units = lambda ds, units, source: (ds, units)
        proc.coordinate_map = {}
        proc.num_cores = 1
        proc.get_optimal_cores = lambda _: 1
        proc.casedir = str(folder)
        method = proc.preprocess_yearly_files if group == "year" else proc.preprocess_non_yearly_files
        method(str(folder), 2001, 2001, "1h", "mm", ["irrig"], str(folder), "", "case_", "sim")
        with xr.open_dataset(next((folder / "scratch").glob("*.nc"))) as ds:
            results[group] = ds["irrig"].load()
    xr.testing.assert_allclose(results["month"], results["year"])
    if target_res == "1ME":
        expected = np.array([744, 672, 744, 720, 744, 720, 744, 744, 720, 744, 720, 744], dtype=float)
        np.testing.assert_allclose(results["month"].values, expected)
