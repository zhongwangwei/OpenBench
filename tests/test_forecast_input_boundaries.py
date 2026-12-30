"""Forecast clock and preflight boundaries with on-disk fields."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.core._comparison_forecast import _align_forecast_pair
from openbench.runner.preflight import validate_comparison_only_inputs
from tests.test_forecast_clock_regressions import DATES, INIT, _prepare
from tests.test_forecast_verification_plots import _Harness, _make_fixture


@pytest.mark.parametrize("clock", ["Time", "TIME", "Times"])
def test_last_accumulation_in_window_uses_normalized_clock(tmp_path, clock):
    for init in pd.date_range(INIT, periods=2):
        dates = pd.date_range(init, periods=2)
        if clock == "Times":
            dims = ("south_north", "west_east")
            ds = xr.Dataset(
                {
                    "tp": (("Time", *dims), np.broadcast_to(np.arange(2)[:, None, None], (2, 2, 2))),
                    "XLAT": (dims, [[0, 0], [1, 1]]),
                    "XLONG": (dims, [[10, 11], [10, 11]]),
                    "Times": (
                        ("Time", "DateStrLen"),
                        np.array([list(t.strftime("%Y-%m-%d_%H:%M:%S")) for t in dates], dtype="S1"),
                    ),
                }
            )
        else:
            ds = xr.Dataset({"tp": (clock, [0.0, 1.0])}, coords={clock: dates})
        ds.to_netcdf(tmp_path / f"fc_{init:%Y%m%d}00.nc")
    result = _prepare(tmp_path, "file_per_init", var="Precipitation", end="2026-12-21", lead_hours=24)
    np.testing.assert_array_equal(result.time, pd.date_range(INIT + pd.Timedelta(hours=12), periods=2))
    np.testing.assert_allclose(result, 1 / 24)


@pytest.mark.parametrize("valid_time", [(("init_time", "step"), [[INIT]]), ("init_time", [INIT]), INIT])
def test_explicit_valid_time_equal_to_init_conflicts_with_24h_lead(tmp_path, valid_time):
    if isinstance(valid_time, tuple):
        layout = "multi_init_dataset"
        ds = xr.Dataset(
            {"t2m": (("init_time", "step"), [[280.0]])},
            coords={
                "init_time": [INIT],
                "step": ("step", [24], {"units": "hours"}),
                "valid_time": valid_time,
            },
        )
        ds.to_netcdf(tmp_path / "fc.nc")
    else:
        layout = "file_per_init_step"
        xr.Dataset({"t2m": 280.0}, coords={"step": 24, "valid_time": valid_time}).to_netcdf(
            tmp_path / "20261220000000-24h-oper-fc.nc"
        )
    with pytest.raises(ValueError, match="Inconsistent forecast"):
        _prepare(tmp_path, layout, lead_hours=24)


def test_single_step_valid_time_axis_is_not_a_grib_initialization(tmp_path):
    xr.Dataset(
        {"t2m": (("valid_time", "step"), [[280.0]])},
        coords={"valid_time": [INIT], "step": [np.timedelta64(24, "h")]},
    ).to_netcdf(tmp_path / "20261220000000-24h-oper-fc.nc")
    with pytest.raises(ValueError, match="Inconsistent forecast"):
        _prepare(tmp_path, "file_per_init_step", lead_hours=24)


def test_generic_init_attribute_may_be_a_name_but_dates_must_match(tmp_path):
    ds = xr.Dataset({"t2m": ("time", [280, 281])}, coords={"time": DATES}, attrs={"init": "ERA5"})
    path = tmp_path / "fc_2026122000.nc"
    ds.to_netcdf(path)
    assert _prepare(tmp_path, "file_per_init", lead_hours=24).item() == 280
    ds.assign_attrs(init="2026-12-19").to_netcdf(path)
    with pytest.raises(ValueError, match="Inconsistent forecast initialization"):
        _prepare(tmp_path, "file_per_init", lead_hours=24)


@pytest.mark.parametrize("aliases", [("lat", "latitude"), ("latitude", "lat")])
def test_equal_spatial_aliases_do_not_depend_on_order(aliases):
    obs = xr.DataArray([2, 3], coords={"lat": [10, 11]})
    sim = obs.rename(lat="y").assign_coords({name: ("y", [10, 11]) for name in aliases})
    s, o = _align_forecast_pair(sim, obs)
    xr.testing.assert_equal(s, o)
    with pytest.raises(ValueError, match="Ambiguous spatial"):
        _align_forecast_pair(sim.assign_coords(latitude=("y", [0, 1])), obs)


@pytest.mark.parametrize("axis", ["init_time", "step"])
def test_scalar_valid_time_labels_exactly_one_step(axis):
    obs = xr.DataArray([1, 2], coords={"time": DATES})
    sim = obs.rename(time=axis).assign_coords(
        {axis: [INIT, INIT] if axis == "init_time" else [24, 48], "valid_time": DATES[0]}
    )
    s, o = _align_forecast_pair(sim.isel({axis: [0]}), obs)
    xr.testing.assert_equal(s, o)
    with pytest.raises(ValueError, match="scalar valid time"):
        _align_forecast_pair(sim, obs)


@pytest.mark.parametrize("case", ["height", "deterministic", "members"])
def test_rank_preflight_matches_runtime(tmp_path, case):
    root, sims, refs, obs, _ = _make_fixture(tmp_path)
    sim = "DET" if case == "deterministic" else "ENS"
    sims["general"]["Precipitation_sim_source"] = [sim]
    ref = root / "data/Precipitation_ref_ERA5_tp.nc"
    if case == "deterministic":
        ref.unlink()
    else:
        dims = {"height": [2.0]} if case == "height" else {"member": np.arange(5)}
        xr.load_dataset(ref).expand_dims(dims).to_netcdf(ref)
    (root / "metrics").mkdir()
    xr.DataArray([1.0], name="RMSE").to_netcdf(root / f"metrics/Precipitation_ref_ERA5_sim_{sim}_RMSE.nc")
    task = dict(
        var_name="Precipitation",
        sim_source=sim,
        ref_source="ERA5",
        metric_vars=["RMSE"],
        bindings=SimpleNamespace(
            cfg=SimpleNamespace(comparison=SimpleNamespace(enabled=True, items=["Rank_Histogram"])),
            namelists=SimpleNamespace(simulation=sims, reference=refs),
        ),
    )
    errors = validate_comparison_only_inputs(root, [task])
    run = _Harness().scenarios_Rank_Histogram_comparison
    args = (str(root), sims, refs, ["Precipitation"], [], ["RMSE"], {"dpi": 40})
    if case == "members":
        assert "ensemble" in errors[0]["message"]
        with pytest.raises(RuntimeError, match="ensemble"):
            run(*args)
    else:
        assert not errors
        run(*args)
        csv = root / "comparisons/Rank_Histogram/Rank_Histogram_Precipitation_ERA5.csv"
        if case == "height":
            assert pd.read_csv(csv).Count.sum() == obs.size
        else:
            assert not csv.exists()


@pytest.mark.parametrize(
    "y,x,projected",
    [
        ("y", "x", False),
        ("y", "x", True),
        ("south_north", "west_east", False),
        ("south_north", "west_east", True),
        ("latitude", "longitude", True),
    ],
)
def test_forecast_auxiliary_xy_do_not_align_distant_grids(y, x, projected):
    sim = xr.DataArray([[1, 2], [3, 4]], coords={"lat": [30, 31], "lon": [100, 101]})
    sim = sim.assign_coords({y: ("lat", [0, 1]), x: ("lon", [0, 1])})
    if projected:
        sim[y].attrs["standard_name"] = "projection_y_coordinate"
        sim[x].attrs["standard_name"] = "projection_x_coordinate"
    obs = sim.assign_coords(lat=[-50, -49], lon=[-10, -9])
    with pytest.raises(ValueError, match="overlapping"):
        _align_forecast_pair(sim, obs)


def test_forecast_projection_only_axes_do_not_match_degrees():
    obs = xr.DataArray([[1, 2], [3, 4]], coords={"lat": [30, 31], "lon": [100, 101]})
    sim = obs.rename(lat="y", lon="x")
    xr.testing.assert_equal(_align_forecast_pair(sim, obs)[0], obs)
    sim.y.attrs["standard_name"] = "projection_y_coordinate"
    sim.x.attrs["standard_name"] = "projection_x_coordinate"
    with pytest.raises(ValueError, match="geographic"):
        _align_forecast_pair(sim, obs)


def test_forecast_wrf_indices_need_geographic_labels():
    obs = xr.DataArray([[1, 2], [3, 4]], coords={"lat": [10, 11], "lon": [20, 21]})
    sim = obs.rename(lat="south_north", lon="west_east")
    with pytest.raises(ValueError, match="geographic"):
        _align_forecast_pair(sim, obs)
    sim.south_north.attrs["standard_name"] = "latitude"
    sim.west_east.attrs["standard_name"] = "longitude"
    xr.testing.assert_equal(_align_forecast_pair(sim, obs)[0], obs)


def test_forecast_inputs_are_required_even_without_applicable_metrics(tmp_path):
    from openbench.runner.preflight import has_complete_outputs, missing_expected_outputs, post_phase_preflight_errors

    root, sims, refs, *_ = _make_fixture(tmp_path)
    task = dict(
        var_name="Precipitation",
        sim_source="DET",
        ref_source="ERA5",
        metric_vars=["Inundation_CSI"],
        bindings=SimpleNamespace(
            cfg=SimpleNamespace(comparison=SimpleNamespace(enabled=True, items=["Performance_Diagram"])),
            namelists=SimpleNamespace(simulation=sims, reference=refs),
        ),
    )
    assert has_complete_outputs(root, task)
    assert not validate_comparison_only_inputs(root, [task])
    assert not post_phase_preflight_errors(task["bindings"], root, ["Precipitation"], task["metric_vars"], [])
    (root / "metrics").mkdir()
    xr.DataArray([1.0], name="RMSE").to_netcdf(root / "metrics/Precipitation_ref_ERA5_sim_DET_RMSE.nc")
    sim = root / "data/Precipitation_sim_DET_tp.nc"
    sim.unlink()
    assert not has_complete_outputs(root, task)
    assert missing_expected_outputs(root, task) == [sim]
