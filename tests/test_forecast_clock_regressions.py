"""Verify the time and the selected value for each rolling-forecast layout."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.config.schema import ProjectConfig, SimulationEntry
from openbench.core._comparison_forecast import _align_forecast_pair
from openbench.data.forecast import prepare_entry

INIT = pd.Timestamp("2026-12-20")
DATES = pd.date_range("2026-12-21", periods=2)


def _prepare(tmp_path, layout, *, var="Surface_Air_Temperature", end="2026-12-26", **opts):
    project = ProjectConfig("fc", str(tmp_path / "out"), [2026, 2026], date_range=["2026-12-20", end], tim_res="Day")
    entry = SimulationEntry(model="IFS", root_dir=str(tmp_path), forecast={"layout": layout, **opts})
    result = prepare_entry(entry, project, [var])
    return xr.load_dataset(Path(result.root_dir) / f"{var}.nc")[var]


@pytest.mark.parametrize("time", [[0, 1], DATES])
def test_integer_valid_time_cannot_mask_dates_or_leads(time):
    sim = xr.DataArray(
        [1, 2],
        dims="time",
        coords={
            "time": time,
            "valid_time": ("time", [0, 1]),
            "forecast_reference_time": INIT,
            "step": ("time", [24, 48], {"units": "hours"}),
        },
    )
    obs = xr.DataArray([1, 2], coords={"time": DATES})
    actual, _ = _align_forecast_pair(sim, obs)
    np.testing.assert_array_equal(actual.time, DATES)
    earlier = sim.assign_coords(
        time=DATES - pd.Timedelta(days=730), forecast_reference_time=INIT - pd.Timedelta(days=730)
    )
    with pytest.raises(ValueError, match="No overlapping"):
        _align_forecast_pair(sim, earlier)
    with pytest.raises(ValueError, match="valid time"):
        _align_forecast_pair(sim.assign_coords(valid_time=("time", DATES + pd.Timedelta(days=1))), obs)


@pytest.mark.parametrize("use_valid", [True, False])
def test_file_per_init_uses_physical_leads_for_positional_time(tmp_path, use_valid):
    ds = xr.Dataset(
        {"t2m": ("time", [281, 282])},
        coords={"time": [0, 1], "forecast_reference_time": INIT, "step": ("time", [24, 48], {"units": "hours"})},
    )
    if use_valid:
        ds = ds.assign_coords(valid_time=("time", DATES))
    ds.to_netcdf(tmp_path / "ifs_20261220_00z.nc")
    result = _prepare(tmp_path, "file_per_init", lead_hours=24)
    np.testing.assert_array_equal(result.time, DATES[:1])
    assert result.item() == 281


@pytest.mark.parametrize("layout", ["file_per_init", "file_per_init_step", "multi_init_dataset"])
def test_forecast_rejects_inconsistent_lead_metadata(tmp_path, layout):
    name = "ifs_20261220_00z.nc"
    if layout == "file_per_init_step":
        name = "20261220000000-24h-oper-fc.nc"
        ds = xr.Dataset({"t2m": ("time", [282])}, coords={"time": DATES[1:]})
    elif layout == "file_per_init":
        ds = xr.Dataset(
            {"t2m": ("time", [281, 282])},
            coords={"time": DATES, "step": ("time", [48, 72], {"units": "hours"})},
        )
    else:
        ds = xr.Dataset(
            {"t2m": (("init_time", "step"), [[281, 282]])},
            coords={
                "init_time": [INIT],
                "step": ("step", [24, 48], {"units": "hours"}),
                "valid_time": (("init_time", "step"), [DATES + pd.Timedelta(days=1)]),
            },
        )
    ds.to_netcdf(tmp_path / name)
    with pytest.raises(ValueError, match="Inconsistent forecast"):
        _prepare(tmp_path, layout, lead_hours=24)


@pytest.mark.parametrize("layout", ["file_per_init", "file_per_init_step", "multi_init_dataset"])
@pytest.mark.parametrize("previous", [0, 18])
def test_deaccumulation_uses_actual_interval_before_clipping(tmp_path, layout, previous):
    times = INIT + pd.to_timedelta([previous, 24], unit="h")
    rain = xr.Dataset({"tp": ("time", [0.001, 0.025])}, coords={"time": times})
    if layout == "file_per_init_step":
        for i, step in enumerate((previous, 24)):
            rain.isel(time=[i]).to_netcdf(tmp_path / f"20261220000000-{step}h-oper-fc.nc")
    elif layout == "multi_init_dataset":
        rain.rename(time="step").assign_coords(step=("step", [previous, 24], {"units": "hours"})).expand_dims(
            init_time=[INIT]
        ).to_netcdf(tmp_path / "fc.nc")
    else:
        rain.to_netcdf(tmp_path / "fc_2026122000.nc")
    args = dict(var="Precipitation", end="2026-12-20")
    point = _prepare(tmp_path, layout, lead_hours=24, **args)
    window = _prepare(tmp_path, layout, lead_window=[previous, 24], **args)
    xr.testing.assert_equal(point, window)
    assert point.indexes["time"][0] == INIT + pd.Timedelta(hours=(previous + 24) / 2)
    assert point.item() == pytest.approx(0.024 / (24 - previous))


@pytest.mark.parametrize("model,limit", [("IFS", 1e-13), ("AIFS", 1e-10)])
@pytest.mark.parametrize("selection", [{"lead_hours": 24}, {"lead_window": [0, 24]}])
def test_forecast_rain_roundoff_keeps_dry_cells_but_masks_resets(tmp_path, model, limit, selection):
    rain = xr.Dataset(
        {"tp": (("time", "lon"), [[limit, 2 * limit, np.nan, 0, 1], [0, 0, 0, 24, 0]])},
        coords={"time": [INIT, DATES[0]], "lon": range(5)},
    )
    rain.to_netcdf(tmp_path / "fc_2026122000.nc")
    project = ProjectConfig("rain", str(tmp_path / "out"), [2026, 2026], tim_res="Day")
    entry = SimulationEntry(model=model, root_dir=str(tmp_path), forecast={"layout": "file_per_init", **selection})
    prepared = prepare_entry(entry, project, ["Precipitation"])
    result = xr.load_dataset(Path(prepared.root_dir) / "Precipitation.nc").Precipitation
    np.testing.assert_array_equal(result.values.ravel(), [0, np.nan, np.nan, 1, np.nan])


def test_utc_files_follow_project_timezone_across_new_year_and_cache(tmp_path):
    for day in ("20251231", "20260101"):
        instant = pd.Timestamp(day) + pd.Timedelta(hours=18)
        xr.Dataset({"t2m": ("time", [281])}, coords={"time": [instant]}).to_netcdf(tmp_path / f"fc_{day}00.nc")
    project = ProjectConfig(
        "fc", str(tmp_path / "out"), [2026, 2026], date_range=["2026-01-01", "2026-01-01"], timezone=8
    )
    entry = SimulationEntry(model="IFS", root_dir=str(tmp_path), forecast={"layout": "file_per_init", "lead_hours": 18})
    var = "Surface_Air_Temperature"
    east = prepare_entry(entry, project, [var])
    project.timezone = -5.5
    west = prepare_entry(entry, project, [var])
    assert east.root_dir != west.root_dir
    for result, zone, expected in ((east, 8, "2026-01-01 02:00"), (west, -5.5, "2026-01-01 12:30")):
        assert result.variables[var]["timezone"] == zone
        actual = xr.load_dataset(Path(result.root_dir) / f"{var}.nc")
        assert list(actual.indexes["time"]) == [pd.Timestamp(expected)]


def test_forecast_rejects_conflicting_file_init(tmp_path):
    ds = xr.Dataset(
        {"t2m": ("time", [281, 282])}, coords={"time": DATES}, attrs={"forecast_reference_time": "2026-12-19"}
    )
    ds.to_netcdf(tmp_path / "ifs_20261220_00z.nc")
    with pytest.raises(ValueError, match="Inconsistent forecast initialization"):
        _prepare(tmp_path, "file_per_init", lead_hours=24)


def test_deaccumulation_does_not_include_interval_ending_at_window_start(tmp_path):
    for day in (19, 20):
        times = pd.date_range(f"2026-12-{day}", periods=2)
        xr.Dataset({"tp": ("time", [0.0, float(day)])}, coords={"time": times}).to_netcdf(
            tmp_path / f"fc_202612{day}00.nc"
        )
    args = dict(var="Precipitation", end="2026-12-20")
    point = _prepare(tmp_path, "file_per_init", lead_hours=24, **args)
    window = _prepare(tmp_path, "file_per_init", lead_window=[0, 24], **args)
    xr.testing.assert_equal(point, window)
    assert point.item() == pytest.approx(20 / 24)
