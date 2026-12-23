"""Station clocks must describe the source period before year slicing."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data.time_utils import align_station_times
from tests.test_station_gap_classification import _processor


@pytest.mark.parametrize("source", ["sim", "ref"])
@pytest.mark.parametrize("metadata", ["bounds", "window", "explicit"])
def test_station_end_stamp_survives_year_selection(tmp_path, source, metadata):
    proc = _processor(tmp_path)
    setattr(proc, f"{source}_tim_res", "Day")
    setattr(proc, f"{source}_time_position", "end" if metadata == "explicit" else "auto")
    times = pd.date_range("2001-12-31", periods=3)
    ds = xr.Dataset({"flow": ("time", [1.0, 2.0, 3.0])}, coords={"time": times})
    if metadata == "bounds":
        ds.time.attrs["bounds"] = "observation_bounds"
        ds.time.encoding["units"] = "days since 2001-01-01"
        ds["observation_bounds"] = (("time", "nv"), np.column_stack([times - pd.Timedelta(days=1), times]))
    elif metadata == "window":
        ds["history_window_end_minutes"] = ("time", times)
        ds["history_window_seconds"] = ("time", [86400] * 3)
    path = tmp_path / "site.nc"
    ds.to_netcdf(path)
    stations = pd.DataFrame([{"ID": "test", "use_syear": 2001, "use_eyear": 2001, f"{source}_dir": str(path)}])
    output = []
    proc.save_station_data = lambda data, *_: output.append(data.load())
    assert proc._make_stn_parallel(stations, source, 0)["ok"]
    assert output[0].values.tolist() == [1.0, 2.0]
    assert output[0].time.dt.day.values.tolist() == [30, 31]


def test_station_alignment_recovers_partially_matching_periods():
    sim = xr.DataArray([1, 2], coords={"time": pd.to_datetime(["2001-01-01T00", "2001-01-02T00"])})
    ref = xr.DataArray([3, 4], coords={"time": pd.to_datetime(["2001-01-01T00", "2001-01-02T12"])})
    a, b = align_station_times(sim, ref, "test", "Day")
    xr.testing.assert_equal(a.time, b.time)
    assert a.values.tolist() == [1, 2]
    assert b.values.tolist() == [3, 4]


def test_station_alignment_keeps_exact_matches_when_periods_are_ambiguous():
    sim = xr.DataArray([1, 2, 3], coords={"time": pd.to_datetime(["2001-01-01T00", "2001-01-02T00", "2001-01-02T06"])})
    ref = xr.DataArray([4, 5], coords={"time": pd.to_datetime(["2001-01-01T00", "2001-01-02T12"])})
    a, b = align_station_times(sim, ref, "test", "Day")
    xr.testing.assert_equal(a.time, b.time)
    assert a.values.tolist() == [1]
    assert b.values.tolist() == [4]


def test_station_months_use_native_bounds_before_resampling(tmp_path):
    proc = _processor(tmp_path)
    del proc._resample_to_compare_resolution, proc.check_dataset_time_integrity
    proc.sim_data_type = "stn"
    proc.sim_tim_res = proc.compare_tim_res = "1ME"
    proc.time_alignment = "strict"
    edges = pd.date_range("2000-01-01", periods=13, freq="MS")
    data = xr.Dataset(
        {
            "flow": ("time", np.arange(1.0, 13.0)),
            "time_bnds": (("time", "nv"), np.column_stack([edges[:-1], edges[1:]])),
        },
        coords={"time": edges[1:]},
    )
    data.time.attrs["bounds"] = "time_bnds"
    result = proc.process_single_station_data(data, 2000, 2000, "sim")
    np.testing.assert_array_equal(result.values, np.arange(1.0, 13.0))
    np.testing.assert_array_equal(result.time.dt.month, np.arange(1, 13))
    xr.testing.assert_equal(data.time, xr.DataArray(edges[1:], dims="time", coords={"time": edges[1:]}))


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("position", ["auto", "end", "instant"])
def test_materialized_station_years_use_configured_intervals(tmp_path, monkeypatch, nested, position):
    from openbench.data.sim_scanner import materialize_station_cases, scan_simulation_roots

    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path))
    root = tmp_path / "stn"
    folder = root / "US-AAA/history" if nested else root
    folder.mkdir(parents=True)
    times = pd.date_range("2001-12-30", periods=3)
    for i, labels in enumerate([times[:2], times[2:]] if nested else [times]):
        data = xr.Dataset({"flow": ("time", np.ones(len(labels)))}, coords={"time": labels, "lat": 1.0, "lon": 2.0})
        if position != "end":
            data["time_bnds"] = (("time", "nv"), np.column_stack([labels - pd.Timedelta(days=1), labels]))
            data.time.attrs["bounds"] = "time_bnds"
            data.time.encoding["units"] = "days since 2001-01-01"
        data.to_netcdf(folder / (f"part_{i}.nc" if nested else "US-AAA.nc"))
    result = scan_simulation_roots([root], model_name="CoLM", sample_files=True)
    (case,) = result.cases
    case.time_position = position
    case.tim_res = "Day"
    materialize_station_cases(result, tmp_path / "lists", num_workers=1)
    frame = pd.read_csv(case.fulllist)
    assert frame.use_syear.tolist() == [2001]
    assert frame.use_eyear.tolist() == [2002 if position == "instant" else 2001]
    assert case.years == [2001, 2002 if position == "instant" else 2001]
    with xr.open_dataset(frame.sim_dir[0]) as raw:
        np.testing.assert_array_equal(raw.time.values, times.values)


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("position", ["auto", "end", "instant"])
def test_reference_station_list_uses_represented_years(tmp_path, position, merged):
    from openbench.data.registry.scanner import generate_station_list

    times = pd.date_range("2001-12-31", periods=2)
    data = xr.Dataset({"flow": ("time", [4.0, 5.0])}, coords={"time": times, "lat": 1.0, "lon": 2.0})
    if merged:
        data = data.expand_dims(station=["A", "B"]).assign_coords(lat=("station", [1, 2]), lon=("station", [3, 4]))
    if position != "end":
        data["period"] = (("time", "nv"), np.column_stack([times - pd.Timedelta(days=1), times]))
        data.time.attrs["bounds"] = "period"
        data.time.encoding["units"] = "days since 2001-01-01"
    data.to_netcdf(tmp_path / "US-AAA.nc")
    frame = pd.read_csv(generate_station_list(tmp_path, position=position, tim_res="Day"))
    assert frame.SYEAR.tolist() == [2001] * (2 if merged else 1)
    assert frame.EYEAR.tolist() == [2002 if position == "instant" else 2001] * (2 if merged else 1)


def test_init_recomputes_station_lists_when_clock_changes(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from openbench.cli._init_stations import _source_digest
    from openbench.data import sim_scanner

    case = sim_scanner.SimulationCase(label="case", root_dir=tmp_path, model="Model", depth=0, station_layout="flat")
    result = sim_scanner.SimulationScanResult([tmp_path], [case])
    monkeypatch.setattr(sim_scanner, "_model_profile", lambda _: SimpleNamespace(time_position="end"))
    case.tim_res = "Day"
    inherited = _source_digest(result)
    case.time_position = "end"
    assert inherited == _source_digest(result)
    case.tim_res = "Hour"
    assert inherited != _source_digest(result)
    case.tim_res = "Day"
    case.time_position = "instant"
    assert inherited != _source_digest(result)


def test_runtime_station_list_uses_native_clock(tmp_path):
    source = tmp_path / "sim"
    source.mkdir()
    times = pd.date_range("2001-12-31", periods=2)
    xr.Dataset({"flow": ("time", [4.0, 5.0])}, coords={"time": times, "lat": 1.0, "lon": 2.0}).to_netcdf(
        source / "US-AAA.nc"
    )
    proc = _processor(tmp_path)
    proc.sim_time_position = "end"
    proc.sim_tim_res = "Day"
    frame = pd.read_csv(proc._auto_generate_station_list(str(source)))
    assert frame.use_eyear.tolist() == [2001]
