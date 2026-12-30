"""UnitCat time coverage is independent of the file grouping."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.config.loader import _build_simulation
from openbench.data.mpas import prepare_entry
from openbench.data.mpas_river import prepare_river
from openbench.util.netcdf import write_netcdf_atomic


def _unitcat(path, dates, *, lon=105.0, windows=False, unit="m^3/s"):
    data = np.ones((len(dates), 2, 2))
    data[:, 0, 0] = dates.day
    data[:, 0, 1] = np.nan
    ds = xr.Dataset(
        {
            "f_discharge": (("time", "lat_ucat", "lon_ucat"), data, {"units": unit}),
            "mask_complete_upstream": (("lat_ucat", "lon_ucat"), np.zeros((2, 2))),
        },
        coords={"time": dates, "lat_ucat": [40.25, 40], "lon_ucat": [lon, lon + 0.25]},
    )
    if windows:
        ds["history_window_seconds"] = ("time", np.full(len(dates), 86400.0))
        ds["history_window_end_minutes"] = ("time", dates + pd.Timedelta(hours=12))
    write_netcdf_atomic(
        ds,
        path,
        encoding={
            name: {"units": "minutes since 1900-1-1 0:0:0"}
            for name in ("time", "history_window_end_minutes")
            if name in ds
        },
    )
    return path


@pytest.mark.parametrize("freq,start,split", [("D", "12:00", True), ("h", "00:30", False), ("MS", "00:00", False)])
def test_river_temporal_layouts(tmp_path, freq, start, split):
    dates = pd.date_range(f"2000-01-01 {start}", "2000-12-31 23:59:59", freq=freq)
    groups = [dates[dates.month == month] for month in range(1, 13)] if split else [dates]
    paths = [_unitcat(tmp_path / f"input{i}.nc", group, windows=split) for i, group in enumerate(groups)]
    assert prepare_river(paths, 2000, 2000, tmp_path) == 0.25
    with xr.open_dataset(tmp_path / "riverlake_2000.nc") as ds:
        assert ds.f_discharge.dims == ("time", "lat", "lon")
        assert ds.f_discharge.attrs["units"] == "m3 s-1"
        np.testing.assert_equal(ds.lat.values, [40.25, 40])
        np.testing.assert_equal(ds.time.dt.month.values, np.arange(1, 13))
        np.testing.assert_allclose(ds.f_discharge.values[:2, 0, 0], [1, 1] if freq == "MS" else [16, 15])
        assert np.isnan(ds.f_discharge.values[:, 0, 1]).all()


@pytest.mark.parametrize("problem", ["gap", "overlap", "changed_grid", "units", "missing_year"])
def test_river_rejects_bad_inputs(tmp_path, problem):
    dates = pd.date_range("2001-01-01 12:00", periods=365, freq="D")
    offset = {"gap": 1, "overlap": -1}.get(problem, 0)
    a = _unitcat(tmp_path / "a.nc", dates[:31], windows=True)
    b = _unitcat(
        tmp_path / "b.nc",
        dates[31 + offset :],
        windows=True,
        lon=103 if problem == "changed_grid" else 105,
        unit="kg" if problem == "units" else "m3 s-1",
    )
    with pytest.raises(ValueError, match="UnitCat"):
        prepare_river([a, b], 2001, 2002 if problem == "missing_year" else 2001, tmp_path)


def test_year_boundary_in_one_file_and_split_december(tmp_path):
    dates = pd.date_range("2000-01-01 12:00", "2001-12-31 12:00", freq="D")
    files = [
        _unitcat(tmp_path / "first.nc", dates[:350], windows=True),
        _unitcat(tmp_path / "second.nc", dates[350:], windows=True),
    ]
    prepare_river(files, 2000, 2001, tmp_path)
    for year, value in [(2000, 15), (2001, 14.5)]:
        with xr.open_dataset(tmp_path / f"riverlake_{year}.nc") as ds:
            np.testing.assert_allclose(ds.f_discharge.values[[0, 1, 11], 0, 0], [16, value, 16])


def test_discharge_weighted_by_history_window(tmp_path):
    dates = pd.date_range("2001-01-01 12:00", periods=365, freq="D")
    path = _unitcat(tmp_path / "input.nc", dates, windows=True)
    with xr.open_dataset(path, decode_timedelta=False) as source:
        ds = source.load()
    ds = ds.assign_coords(time=dates + pd.to_timedelta([3, 3] + [0] * 363, unit="h"))
    ds.history_window_end_minutes.values[0] += np.timedelta64(6, "h")
    ds.history_window_seconds.values[:2] = [30 * 3600, 18 * 3600]
    write_netcdf_atomic(ds, path)
    prepare_river([path], 2001, 2001, tmp_path)
    with xr.open_dataset(tmp_path / "riverlake_2001.nc") as result:
        assert result.f_discharge.values[0, 0, 0] == pytest.approx(16 - 0.25 / 31)


@pytest.mark.parametrize("tim_res,hours", [("Hour", 1), ("3Hour", 3), ("6Hour", 6), ("Day", 24)])
def test_hourly_source_aggregates_to_actual_target_windows(tmp_path, tim_res, hours):
    dates = pd.date_range("2001-01-01 00:30", periods=365 * 24, freq="h")
    paths = []
    for j, part in enumerate([dates[:5], dates[5:]]):
        path = _unitcat(tmp_path / f"{j}.nc", part)
        with xr.open_dataset(path) as source:
            ds = source.load()
        ds.f_discharge.values[:, 0, 0] = part.hour
        write_netcdf_atomic(ds, path)
        paths.append(path)
    prepare_river(paths, 2001, 2001, tmp_path, tim_res=tim_res)
    with xr.open_dataset(tmp_path / "riverlake_2001.nc") as ds:
        assert ds.sizes["time"] == 365 * 24 // hours
        assert ds.indexes["time"][0] == pd.Timestamp("2001-01-01") + pd.Timedelta(hours=hours / 2)
        expected = np.arange(24).reshape(-1, hours).mean(axis=1)
        np.testing.assert_allclose(ds.f_discharge.values[:, 0, 0], np.tile(expected, 365))
        assert np.isnan(ds.f_discharge.values[:, 0, 1]).all()


@pytest.mark.parametrize("source,target", [("MS", "Day"), ("D", "6Hour"), ("6h", "3Hour"), ("D", "Week")])
def test_river_rejects_upsampling_even_for_check(tmp_path, source, target):
    dates = pd.date_range("2001-01-01", "2001-12-31 23:59", freq=source)
    path = _unitcat(tmp_path / "input.nc", dates)
    for out in (None, tmp_path):
        with pytest.raises(ValueError, match="UnitCat"):
            prepare_river([path], 2001, 2001, out, tim_res=target)
    assert not (tmp_path / "riverlake_2001.nc").exists()


def test_window_crossing_day_rejected_without_overwriting_output(tmp_path):
    dates = pd.date_range("2001-01-01 12:00", periods=365, freq="D")
    path = _unitcat(tmp_path / "input.nc", dates, windows=True)
    with xr.open_dataset(path, decode_timedelta=False) as source:
        ds = source.load()
    ds.history_window_end_minutes.values[2] += np.timedelta64(6, "h")
    ds.history_window_seconds.values[2:4] = [30 * 3600, 18 * 3600]
    write_netcdf_atomic(ds, path)
    output = tmp_path / "riverlake_2001.nc"
    output.write_bytes(b"existing")
    with pytest.raises(ValueError, match="UnitCat"):
        prepare_river([path], 2001, 2001, tmp_path, tim_res="Day")
    assert output.read_bytes() == b"existing"


def test_cama_allocations_require_coincident_native_grid_centers(tmp_path):
    from openbench.data.mpas_river import check_cama_grid

    dates = pd.date_range("2001-01-01", periods=12, freq="MS")
    for start, valid in [(105.125, True), (105.0, False)]:
        path = _unitcat(tmp_path / f"grid{start}.nc", dates, lon=start)
        with xr.open_dataset(path) as ds:
            shifted = ds.load().assign_coords(lat_ucat=[40.375, 40.125])
        write_netcdf_atomic(shifted, path)
        if valid:
            check_cama_grid(path)
        else:
            with pytest.raises(ValueError, match="CaMA"):
                check_cama_grid(path)


def test_window_end_midnight_belongs_to_previous_day(tmp_path):
    dates = pd.date_range("2001-01-01 12:00", periods=365, freq="D")
    path = _unitcat(tmp_path / "input.nc", dates, windows=True)
    with xr.open_dataset(path, decode_timedelta=False) as f:
        ds = f.load().assign_coords(time=f.history_window_end_minutes.values)
    write_netcdf_atomic(ds, path)
    prepare_river([path], 2001, 2001, tmp_path, tim_res="Day")
    with xr.open_dataset(tmp_path / "riverlake_2001.nc") as result:
        np.testing.assert_array_equal(result.f_discharge.values[:, 0, 0], dates.day)


@pytest.mark.parametrize("metadata", ["cf", "numeric_window"])
def test_river_interval_edges_weight_discharge_before_year_clipping(tmp_path, metadata):
    edges = pd.date_range("2001-01-01", "2002-01-01", freq="D").to_numpy().copy()
    edges[1] += np.timedelta64(6, "h")
    path = _unitcat(tmp_path / "q_hist_unitcat_2001.nc", pd.DatetimeIndex(edges[1:]))
    with xr.open_dataset(path) as f:
        ds = f.load()
    ds.f_discharge.values[:, 0, 0] = np.arange(1, 366)
    if metadata == "cf":
        ds["edges"] = (("nv", "time"), np.stack([edges[:-1], edges[1:]]))
        ds.time.attrs["bounds"] = "edges"
    else:
        ds["history_window_end_minutes"] = ("time", (edges[1:] - np.datetime64("1900-01-01")) / np.timedelta64(1, "m"))
        ds["history_window_seconds"] = ("time", np.diff(edges) / np.timedelta64(1, "s"), {"units": "seconds"})
    write_netcdf_atomic(ds, path)
    path = _prepare_monthly(tmp_path, "q_hist_unitcat_", "auto")
    with xr.open_dataset(path) as out:
        np.testing.assert_allclose(out.f_discharge.values[[0, -1], 0, 0], [16 - 0.25 / 31, 350])


def test_river_rejects_inconsistent_cf_bounds_before_writing(tmp_path):
    dates = pd.date_range("2001-01-01", periods=365, freq="D")
    path = _unitcat(tmp_path / "q_2001.nc", dates)
    with xr.open_dataset(path) as f:
        ds = f.load()
    ds["time_bnds"] = (("time", "nv"), np.column_stack([dates, dates + pd.Timedelta(days=1)]))
    ds.time_bnds.values[1, 1] += np.timedelta64(1, "h")
    write_netcdf_atomic(ds, path)
    for dest in (None, tmp_path):
        with pytest.raises(ValueError, match="overlapping"):
            prepare_river([path], 2001, 2001, dest)
    assert not (tmp_path / "riverlake_2001.nc").exists()


def _prepare_monthly(tmp_path, prefix, position, override=None, *, check=True):
    flow = {"stream": "riverlake"}
    if override:
        flow["time_position"] = override
    case = {
        "model": "MPAS_CoLM",
        "root_dir": str(tmp_path),
        "mpas": {"mesh_file": "unused.nc"},
        "streams": {"RiverLake": {"sub_dir": ".", "prefix": prefix, "time_position": position}},
        "variables": {"Streamflow": flow},
    }
    entry = _build_simulation({"case": case})["case"]
    project = SimpleNamespace(tim_res="Month", grid_res=None, years=[2001, 2001], output_dir=tmp_path / "out")
    if check:
        prepare_entry(entry, project, ["Streamflow"], mode="deep")
    prepared = prepare_entry(entry, project, ["Streamflow"])
    assert prepared.time_position == "center"
    return Path(prepared.root_dir) / prepared.variables["Streamflow"]["sub_dir"] / "riverlake_2001.nc"


@pytest.mark.parametrize("kind,override", [("unitcat", "end"), ("unitcat", "auto"), ("cama", "auto")])
def test_river_native_month_clock_uses_next_file_and_separates_cache(tmp_path, kind, override):
    prefix = f"q_hist_{kind}_"
    for year in (2001, 2002):
        dates = pd.date_range(f"{year}-01-01", periods=12, freq="MS")
        path = _unitcat(tmp_path / f"{prefix}{year}.nc", dates)
        with xr.open_dataset(path) as f:
            ds = f.load()
        ds.f_discharge.values[:, 0, 0] = dates.month
        if kind == "cama":
            ds = ds.rename({"f_discharge": "outflw"})
        elif override == "auto":
            ds["time_bounds"] = (("time", "nv"), np.column_stack([dates - pd.DateOffset(months=1), dates]))
        write_netcdf_atomic(ds, path)
    for rule, expected in [(None, [1, 12]), (override, [2, 1])]:
        with xr.open_dataset(_prepare_monthly(tmp_path, prefix, "start", rule)) as out:
            np.testing.assert_array_equal(out.f_discharge.values[[0, -1], 0, 0], expected)
    assert len(list((tmp_path / "out").rglob("riverlake_2001.nc"))) == 2


@pytest.mark.parametrize("clock", ["last_minute", "midnight", "point"])
def test_coupled_cama_respects_the_native_day_when_target_is_monthly(tmp_path, clock):
    dates = pd.date_range("2000-01-01", periods=366, freq="D")
    labels = dates if clock == "point" else dates + pd.Timedelta(days=1)
    if clock == "last_minute":
        labels -= pd.Timedelta(minutes=1)
    path = _unitcat(tmp_path / "q_hist_cama_2000.nc", labels)
    with xr.open_dataset(path) as f:
        ds = f.load().rename({"f_discharge": "outflw"})
    ds.outflw.values[:, 0, 0] = dates.day
    if clock == "point":
        ds.outflw.attrs["cell_methods"] = "time: point"
        ds["time_bounds"] = (("time", "nv"), np.column_stack([dates - pd.Timedelta(days=1), dates]))
    write_netcdf_atomic(ds, path)
    prepare_river([path], 2000, 2000, tmp_path, "Month", source_res="Day")
    with xr.open_dataset(tmp_path / "riverlake_2000.nc") as out:
        np.testing.assert_array_equal(out.f_discharge.values[[0, 1, -1], 0, 0], [16, 15, 16])


def test_river_clock_change_cannot_reuse_a_complete_year_with_the_wrong_labels(tmp_path):
    prefix = "q_hist_unitcat_"
    _unitcat(tmp_path / f"{prefix}2001.nc", pd.date_range("2001-01-01", periods=365, freq="D"))
    assert _prepare_monthly(tmp_path, prefix, "start").is_file()
    with pytest.raises(ValueError, match="incomplete"):
        _prepare_monthly(tmp_path, prefix, "end", check=False)


def test_custom_prefix_cama_outflw_is_recognized_and_normalized(tmp_path):
    from openbench.data.mpas import _mapping

    assert _mapping({"riverlake": {"prefix": "custom_", "variables": {"outflw"}}})["Streamflow"]["varname"] == "outflw"
    dates = pd.date_range("2001-01-01 00:00", periods=365, freq="D") + pd.Timedelta(days=1)
    path = tmp_path / "custom_2001.nc"
    xr.Dataset(
        {"outflw": (("time", "lat_cama", "lon_cama"), np.full((365, 2, 2), 5.0), {"units": "m3 s-1"})},
        coords={"time": dates, "lat_cama": [40.375, 40.125], "lon_cama": [105.125, 105.375]},
    ).to_netcdf(path)
    prepare_river([path], 2001, 2001, tmp_path, tim_res="Month")
    with xr.open_dataset(tmp_path / "riverlake_2001.nc") as ds:
        assert "f_discharge" in ds
        np.testing.assert_allclose(ds.f_discharge.values, 5.0)


def _shifted_river(tmp_path, shift, position, years, *, prefix="exp_hist_unitcat_"):
    for year in years:
        dates = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", inclusive="left", freq="6h")
        path = _unitcat(tmp_path / f"{prefix}{year}.nc", dates)
        if position == "auto" and "unitcat" in prefix:
            with xr.open_dataset(path) as source:
                ds = source.load()
            ds["time_bounds"] = (("time", "nv"), np.column_stack([dates - pd.Timedelta(hours=6), dates]))
            write_netcdf_atomic(ds, path)
    case = {
        "model": "MPAS_CoLM",
        "root_dir": str(tmp_path),
        "mpas": {"mesh_file": "unused.nc"},
        "streams": {"riverlake": {"sub_dir": ".", "prefix": prefix, "time_position": position}},
        "variables": {"Streamflow": {"stream": "riverlake"}},
    }
    project = SimpleNamespace(
        timezone=shift, tim_res="Day", grid_res=None, years=[2001, 2001], output_dir=tmp_path / "out"
    )
    return _build_simulation({"case": case})["case"], project


@pytest.mark.parametrize("shift", [2, 5.5])
@pytest.mark.parametrize("kind,position", [("unitcat", "end"), ("cama", "auto")])
def test_shifted_river_reads_next_january_end_label(tmp_path, shift, kind, position):
    entry, project = _shifted_river(tmp_path, shift, position, [2000, 2001, 2002], prefix=f"exp_hist_{kind}_")
    prepare_entry(entry, project, ["Streamflow"], mode="deep")
    prepare_entry(entry, project, ["Streamflow"])
    with xr.open_dataset(next(project.output_dir.rglob("riverlake_2001.nc"))) as ds:
        assert ds.sizes["time"] == 365
        np.testing.assert_allclose(ds.f_discharge.values[[0, -1], 0, 0], [1.25, 23.5])


@pytest.mark.parametrize("shift,neighbor", [(8, 2000), (-2, 2002)])
def test_shifted_quick_requires_main_river_year(tmp_path, shift, neighbor):
    entry, project = _shifted_river(tmp_path, shift, "end", [neighbor])
    with pytest.raises(ValueError, match="Incomplete UnitCat file coverage for 2001"):
        prepare_entry(entry, project, ["Streamflow"], mode="quick")


def test_shifted_river_keeps_cf_windows_whole(tmp_path):
    entry, project = _shifted_river(tmp_path, 2, "auto", [2000, 2001, 2002])
    for mode in ("deep", "run"):
        with pytest.raises(ValueError, match=r"2000-12-31 20:00:00.*2001-01-01 02:00:00.*crosses"):
            prepare_entry(entry, project, ["Streamflow"], mode=mode)
    assert not list(project.output_dir.rglob("riverlake_2001.nc"))
    project.timezone = 6
    prepare_entry(entry, project, ["Streamflow"])
    with xr.open_dataset(next(project.output_dir.rglob("riverlake_2001.nc"))) as ds:
        np.testing.assert_allclose(ds.f_discharge.values[[0, -1], 0, 0], [1, 31])


@pytest.mark.parametrize(
    "shift,year,start,end,day",
    [(8, 2000, "2001-01-01 00:00", "2001-01-01 08:00", 31), (-8, 2002, "2001-12-31 16:00", "2002-01-01 00:00", 1)],
)
def test_shifted_river_window_can_use_only_neighbor_year(tmp_path, shift, year, start, end, day):
    entry, project = _shifted_river(tmp_path, shift, "start", [year])
    _unitcat(
        next(tmp_path.glob("*.nc")), pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left")
    )
    project.date_range = [start, end]
    project.tim_res = "Hour"
    for mode in ("quick", "deep", "run"):
        prepare_entry(entry, project, ["Streamflow"], mode=mode)
    with xr.open_dataset(next(project.output_dir.rglob("riverlake_2001.nc"))) as ds:
        np.testing.assert_array_equal(ds.f_discharge.values[:, 0, 0], [day] * 8)


def test_river_cannot_publish_an_empty_time_axis(tmp_path):
    entry, project = _shifted_river(tmp_path, 0, "start", [2001])
    project.date_range = ["2001-01-01 00:00", "2001-01-01 12:00"]
    for mode in ("quick", "deep", "run"):
        with pytest.raises(ValueError, match="complete.*Day"):
            prepare_entry(entry, project, ["Streamflow"], mode=mode)
    bounds = {2001: tuple(map(pd.Timestamp, project.date_range))}
    with pytest.raises(ValueError, match="complete.*Day"):
        prepare_river(list(tmp_path.glob("*.nc")), 2001, 2001, tmp_path, "Day", bounds_by_year=bounds)
    assert not list(tmp_path.rglob("riverlake_2001.nc"))


@pytest.mark.parametrize(
    "position,shift,year,start,end",
    [
        ("auto", 6, 2001, "2001-01-01 00:00", "2001-01-01 06:00"),
        ("end", 8, 2001, "2001-01-01 00:00", "2001-01-01 06:00"),
        ("end", 2, 2002, "2001-12-31 18:00", "2002-01-01 00:00"),
        ("end", 5.5, 2002, "2001-12-31 18:00", "2002-01-01 00:00"),
    ],
)
def test_shifted_river_needs_only_the_midnight_end_label(tmp_path, position, shift, year, start, end):
    entry, project = _shifted_river(tmp_path, shift, position, [year])
    project.tim_res = "6Hour"
    project.date_range = [start, end]
    for mode in ("quick", "deep", "run"):
        prepare_entry(entry, project, ["Streamflow"], mode=mode)
    with xr.open_dataset(next(project.output_dir.rglob("riverlake_2001.nc"))) as ds:
        np.testing.assert_array_equal(ds.f_discharge.values[:, 0, 0], [1])
