"""Regression tests covering all Round 6 P2 findings and noleap Feb 29 slicing."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from openbench.config.loader import load_config
from openbench.core._comparison_stations import common_station_comparisons
from openbench.core.evaluation import Evaluation_grid
from openbench.data import forecast
from openbench.data._processing_time_integrity import TimeIntegrityWorkflowMixin
from openbench.data._processing_transforms import ProcessingTransformMixin
from openbench.data.mpas_river import _aggregate, _check_year
from openbench.data.registry.manager import _build_reference
from openbench.gui.config_manager import ConfigManager


def test_r6_p2_1_noleap_valid_time_cross_leap_day():
    cftime = pytest.importorskip("cftime")
    init_ts = pd.Timestamp("2024-02-28 00:00:00")
    raw = [
        cftime.DatetimeNoLeap(2024, 2, 28, 0),
        cftime.DatetimeNoLeap(2024, 3, 1, 0),
        cftime.DatetimeNoLeap(2024, 3, 2, 0),
    ]
    da = xr.DataArray(np.array([1.0, 2.0, 3.0]), dims=("time",), coords={"time": raw})
    steps = forecast._time_deltas_hours(raw, init_ts)
    val, valid_ts, _, _ = forecast._slice_one_series(da, steps, init_ts, {"lead_hours": 24}, {}, "K")
    assert float(val.values) == 2.0
    assert valid_ts == pd.Timestamp("2024-03-01 00:00:00")


def test_r6_p2_2_accumulated_day_midnight_reset():
    init_ts = pd.Timestamp("2026-12-20 00:00:00")
    # Hourly ERA5-Land style: 00Z belongs to prior day; 01Z resets to 1.0 (not 1 - 24).
    t_hourly = pd.date_range(init_ts, periods=26, freq="h")
    vals_hourly = np.array([float(h if h <= 24 else h - 24) for h in range(26)])
    da_h = xr.DataArray(vals_hourly, dims=("time",), coords={"time": t_hourly})
    steps_h = np.arange(26, dtype=float)
    inc25, vt25, _, deacc25 = forecast._slice_one_series(
        da_h, steps_h, init_ts, {"lead_hours": 25}, {"accumulated": "day"}, "mm"
    )
    assert deacc25 is True
    assert vt25 == pd.Timestamp("2026-12-21 01:00:00")
    np.testing.assert_allclose(float(inc25.values), 1.0)

    # 6-hourly: 24h=24.0 (prior day), 30h=6.0 (new day) -> inc at 30h is 6.0 (not NaN)
    t_6h = pd.date_range(init_ts, periods=7, freq="6h")
    vals_6h = np.array([0.0, 6.0, 12.0, 18.0, 24.0, 6.0, 12.0])
    da_6 = xr.DataArray(vals_6h, dims=("time",), coords={"time": t_6h})
    steps_6 = np.arange(0, 37, 6, dtype=float)
    inc30, vt30, _, _ = forecast._slice_one_series(
        da_6, steps_6, init_ts, {"lead_hours": 30}, {"accumulated": "day"}, "mm"
    )
    assert vt30 == pd.Timestamp("2026-12-21 06:00:00")
    np.testing.assert_allclose(float(inc30.values), 6.0)

    # Intra-day 12h and midnight 24h still subtract prior step within the same bucket.
    inc12, _, _, _ = forecast._slice_one_series(
        da_6, steps_6, init_ts, {"lead_hours": 12}, {"accumulated": "day"}, "mm"
    )
    inc24, _, _, _ = forecast._slice_one_series(
        da_6, steps_6, init_ts, {"lead_hours": 24}, {"accumulated": "day"}, "mm"
    )
    np.testing.assert_allclose(float(inc12.values), 6.0)
    np.testing.assert_allclose(float(inc24.values), 6.0)


def test_r6_p2_3_48h_cadence_no_epoch_shift():
    class _Proc(TimeIntegrityWorkflowMixin):
        date_range = ["2026-12-21", "2026-12-27"]
        time_alignment = "intersection"

        @staticmethod
        def validate_year(y, default=1990):
            return int(y)

        @staticmethod
        def _is_climatology_frequency_value(v):
            return False

    times = pd.DatetimeIndex(["2026-12-21", "2026-12-23", "2026-12-25", "2026-12-27"])
    ds = xr.Dataset({"t2m": (("time",), np.array([1.0, 2.0, 3.0, 4.0]))}, coords={"time": times})
    out = _Proc().make_time_integrity(ds, 2026, 2026, "48Hour", "sim")
    assert list(pd.DatetimeIndex(out.time.values)) == list(times)
    np.testing.assert_allclose(out["t2m"].values, [1.0, 2.0, 3.0, 4.0])


def test_r6_p2_4_mixed_lead_time_skill_and_taylor_disjoint_station(tmp_path, monkeypatch):
    from openbench.core import _comparison_stations as cs

    def _raise_disjoint(self, handler, context, item, ref, sources, redraw=False):
        raise ValueError(f"{item}/{ref}: no common stations with shared finite time steps across {', '.join(sources)}")

    monkeypatch.setattr(cs._CommonStations, "prepare", _raise_disjoint)
    handler = SimpleNamespace()
    context = SimpleNamespace(
        namelists=SimpleNamespace(
            simulation={
                "general": {"Precipitation_sim_source": ["IFS_0h_24h", "IFS_24h_48h"]},
                "Precipitation": {
                    "IFS_0h_24h_data_type": "grid",
                    "IFS_24h_48h_data_type": "grid",
                },
            },
            reference={
                "general": {"Precipitation_ref_source": ["Ref"]},
                "Precipitation": {"Ref_data_type": "stn"},
            },
        )
    )
    errors: list = []
    with common_station_comparisons(
        handler,
        context,
        tmp_path,
        ["Precipitation"],
        errors=errors,
        comparison_vars=["Lead_Time_Skill", "Taylor_Diagram"],
    ):
        pass
    assert errors == []

    # Non-lead multi-model comparisons must still fail loudly.
    context_non_lead = SimpleNamespace(
        namelists=SimpleNamespace(
            simulation={
                "general": {"Precipitation_sim_source": ["ModelA", "ModelB"]},
                "Precipitation": {"ModelA_data_type": "grid", "ModelB_data_type": "grid"},
            },
            reference={
                "general": {"Precipitation_ref_source": ["Ref"]},
                "Precipitation": {"Ref_data_type": "stn"},
            },
        )
    )
    non_lead_errors: list = []
    with common_station_comparisons(
        handler,
        context_non_lead,
        tmp_path,
        ["Precipitation"],
        errors=non_lead_errors,
        comparison_vars=["Lead_Time_Skill", "Taylor_Diagram"],
    ):
        pass
    assert len(non_lead_errors) == 1


def test_r6_p2_5_chunked_ensemble_brier_bss_extras_match_serial(tmp_path):
    rng = np.random.default_rng(42)
    t = pd.date_range("2026-01-01", periods=8, freq="D")
    lat = np.array([10.0, 20.0])
    lon = np.array([100.0, 110.0])
    ens_np = rng.uniform(0.0, 3.0, size=(8, 5, 2, 2))
    obs_np = rng.uniform(0.0, 3.0, size=(8, 2, 2))

    ens = xr.DataArray(
        ens_np,
        dims=("time", "number", "lat", "lon"),
        coords={"time": t, "number": np.arange(5), "lat": lat, "lon": lon},
    )
    obs = xr.DataArray(obs_np, dims=("time", "lat", "lon"), coords={"time": t, "lat": lat, "lon": lon})
    sim_mean = ens.mean(dim="number")

    def _run(mode_dir, chunked):
        ev = Evaluation_grid(
            {
                "item": "Precipitation",
                "casedir": str(mode_dir),
                "ref_source": "Ref",
                "sim_source": "EnsSim",
                "metrics": ["Brier_Score", "BSS"],
                "scores": [],
                "forecast_threshold": [0.5, 1.5],
                "num_cores": 2 if chunked else 1,
            },
            {},
        )
        ev._ensemble_sim = ens.chunk({"time": 4}) if chunked else ens
        ev._ensemble_obs = obs.chunk({"time": 4}) if chunked else obs
        if chunked:
            ev._process_chunked_metrics(sim_mean.chunk({"time": 4}), obs.chunk({"time": 4}), {}, workers=2)
        else:
            ev._process_metrics_in_order(sim_mean, obs, {})
        return mode_dir / "metrics"

    serial_dir = _run(tmp_path / "serial", chunked=False)
    chunked_dir = _run(tmp_path / "chunked", chunked=True)

    for suffix in ("Brier_Score.nc", "Brier_Score_thr1p5.nc", "BSS.nc", "BSS_thr1p5.nc"):
        p_s = next(serial_dir.glob(f"*{suffix}"))
        p_c = next(chunked_dir.glob(f"*{suffix}"))
        with xr.open_dataset(p_s) as ds_s, xr.open_dataset(p_c) as ds_c:
            var = next(iter(ds_s.data_vars))
            np.testing.assert_allclose(ds_c[var].values, ds_s[var].values, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_r6_p2_6_build_reference_preserves_pressure_level_and_filter_by_keys():
    ref = _build_reference(
        {
            "name": "CustomPressureRef",
            "data_type": "grid",
            "tim_res": "Day",
            "variables": {
                "Geopotential": {
                    "varname": "z",
                    "varunit": "m2 s-2",
                    "pressure_level": 500.0,
                    "filter_by_keys": {"typeOfLevel": "isobaricInhPa"},
                }
            },
        },
        expand_paths=False,
    )
    vm = ref.variables["Geopotential"]
    assert vm.pressure_level == 500.0
    assert vm.filter_by_keys == {"typeOfLevel": "isobaricInhPa"}


def test_r6_p2_7_mpas_river_monthly_points_and_midmonth_windows():
    # Monthly point labels inside explicit bounds
    _check_year(
        [pd.Timestamp("2026-06-15"), pd.Timestamp("2026-07-15"), pd.Timestamp("2026-08-15")],
        2026,
        bounds=(datetime(2026, 6, 1), datetime(2026, 9, 1)),
    )
    # Monthly history windows clipped by mid-month subyear_bounds
    bounds = pd.DatetimeIndex(["2026-06-15", "2026-07-01", "2026-07-16"])
    out = np.zeros((2, 1, 1), dtype=float)
    records = [
        (pd.Timestamp("2026-06-01"), pd.Timestamp("2026-07-01"), np.array([[6.0]]), None),
        (pd.Timestamp("2026-07-01"), pd.Timestamp("2026-08-01"), np.array([[7.0]]), None),
    ]
    _aggregate(records, 2026, bounds, out, subyear_bounds=(datetime(2026, 6, 15), datetime(2026, 7, 16)))
    np.testing.assert_allclose(out[:, 0, 0], [6.0, 7.0])


def test_r6_p2_8_gui_roundtrip_tz_aware_date_range_only(tmp_path):
    mgr = ConfigManager()
    raw = {
        "project": {
            "name": "tz_fc",
            "output_dir": str(tmp_path / "out"),
            "date_range": ["2025-12-31T20:00:00-05:00", "2026-01-03T00:00:00Z"],
            "tim_res": "Day",
            "grid_res": 1.0,
        },
        "evaluation": {"variables": ["Surface_Air_Temperature"]},
        "reference": {"Surface_Air_Temperature": "CustomRef"},
        "simulation": {"IFS": {"model": "IFS", "root_dir": str(tmp_path)}},
    }
    gui = mgr.unified_to_gui_config(raw)
    assert gui["general"]["syear"] == 2026 and gui["general"]["eyear"] == 2026
    exported_text = mgr.generate_config_yaml(gui)
    exported = yaml.safe_load(exported_text)
    assert exported["project"]["years"] == [2026, 2026]
    cfg_path = tmp_path / "tz.yaml"
    cfg_path.write_text(exported_text, encoding="utf-8")
    loaded = load_config(cfg_path)
    assert loaded.project.years == [2026, 2026]


def test_r6_p3_select_timerange_noleap_feb29():
    cftime = pytest.importorskip("cftime")

    class _Tr(ProcessingTransformMixin):
        date_range = ["2024-02-28", "2024-02-29"]

    raw = [cftime.DatetimeNoLeap(2024, 2, 27), cftime.DatetimeNoLeap(2024, 2, 28), cftime.DatetimeNoLeap(2024, 3, 1)]
    ds = xr.Dataset({"x": (("time",), np.array([1.0, 2.0, 3.0]))}, coords={"time": raw})
    sliced = _Tr().select_timerange(ds, 2024, 2024)
    assert sliced.sizes["time"] == 1
    np.testing.assert_allclose(sliced["x"].values, [2.0])


def test_r7_p2_1_and_2_cftime_multi_init_and_file_per_init_step_and_window(tmp_path):
    cftime = pytest.importorskip("cftime")
    import netCDF4

    # 1. multi_init_dataset with noleap init 2024-02-28 + lead 24h -> 2024-03-01 (kept inside Mar 1..5)
    mi_dir = tmp_path / "mi"
    mi_dir.mkdir()
    mi_path = mi_dir / "noleap_mi.nc"
    with netCDF4.Dataset(mi_path, "w") as nc:
        nc.createDimension("init_time", 2)
        nc.createDimension("step", 2)
        nc.createDimension("lat", 1)
        nc.createDimension("lon", 1)
        init_v = nc.createVariable("init_time", "f8", ("init_time",))
        init_v.units = "hours since 2024-02-28 00:00:00"
        init_v.calendar = "noleap"
        init_v[:] = [0.0, 24.0]
        step_v = nc.createVariable("step", "f8", ("step",))
        step_v.units = "hours"
        step_v[:] = [0.0, 24.0]
        nc.createVariable("lat", "f4", ("lat",))[:] = [10.0]
        nc.createVariable("lon", "f4", ("lon",))[:] = [100.0]
        t2m = nc.createVariable("t2m", "f4", ("init_time", "step", "lat", "lon"))
        t2m.units = "K"
        t2m[:] = [[[[280.0]], [[281.0]]], [[[282.0]], [[283.0]]]]

    proj_mi = SimpleNamespace(years=[2024, 2024], date_range=["2024-03-01", "2024-03-05"])
    opts = {"lead_hours": 24}
    binding = {"varname": "t2m", "varunit": "K"}
    layout, runs = forecast.discover_forecast_runs(mi_dir, opts, proj_mi)
    assert layout == "multi_init_dataset"
    out_mi, _, _, vt_mi = forecast._extract_variable_series(layout, runs, opts, binding, "T2M", proj_mi)
    assert vt_mi == [pd.Timestamp("2024-03-01 00:00:00"), pd.Timestamp("2024-03-02 00:00:00")]
    assert out_mi.sizes["time"] == 2

    # 2. file_per_init_step with noleap time coord inside step file
    fis_dir = tmp_path / "fis"
    fis_dir.mkdir()
    step_file = fis_dir / "20240228000000-24h-oper-fc.nc"
    with netCDF4.Dataset(step_file, "w") as nc:
        nc.createDimension("time", 1)
        nc.createDimension("lat", 1)
        nc.createDimension("lon", 1)
        tv = nc.createVariable("time", "f8", ("time",))
        tv.units = "days since 2024-02-28 00:00:00"
        tv.calendar = "noleap"
        tv[:] = [1.0]
        nc.createVariable("lat", "f4", ("lat",))[:] = [10.0]
        nc.createVariable("lon", "f4", ("lon",))[:] = [100.0]
        v = nc.createVariable("t2m", "f4", ("time", "lat", "lon"))
        v.units = "K"
        v[:] = [[[285.0]]]

    layout_s, runs_s = forecast.discover_forecast_runs(fis_dir, opts, proj_mi)
    assert layout_s == "file_per_init_step" and len(runs_s) == 1
    out_s, _, _, vt_s = forecast._extract_variable_series(layout_s, runs_s, opts, binding, "T2M", proj_mi)
    assert vt_s == [pd.Timestamp("2024-03-01 00:00:00")]
    assert out_s.sizes["time"] == 1

    # 3. file_per_init with noleap kept, while Gregorian 2024-02-29 is filtered out
    fpi_dir = tmp_path / "fpi_noleap"
    fpi_dir.mkdir()
    fpi_noleap = fpi_dir / "fc_2024022800.nc"
    with netCDF4.Dataset(fpi_noleap, "w") as nc:
        nc.createDimension("time", 2)
        nc.createDimension("lat", 1)
        nc.createDimension("lon", 1)
        tv = nc.createVariable("time", "f8", ("time",))
        tv.units = "hours since 2024-02-28 00:00:00"
        tv.calendar = "noleap"
        tv[:] = [0.0, 24.0]
        nc.createVariable("lat", "f4", ("lat",))[:] = [10.0]
        nc.createVariable("lon", "f4", ("lon",))[:] = [100.0]
        v = nc.createVariable("t2m", "f4", ("time", "lat", "lon"))
        v.units = "K"
        v[:] = [[[280.0]], [[281.0]]]

    layout_n, runs_n = forecast.discover_forecast_runs(fpi_dir, opts, proj_mi)
    assert len(runs_n) == 1
    _, _, _, vt_n = forecast._extract_variable_series(layout_n, runs_n, opts, binding, "T2M", proj_mi)
    assert vt_n == [pd.Timestamp("2024-03-01 00:00:00")]

    fpi_greg_dir = tmp_path / "fpi_greg"
    fpi_greg_dir.mkdir()
    fpi_greg = fpi_greg_dir / "fc_2024022800.nc"
    xr.Dataset(
        {"t2m": (("time", "lat", "lon"), np.array([[[280.0]], [[281.0]]]))},
        coords={"time": [pd.Timestamp("2024-02-28"), pd.Timestamp("2024-02-29")], "lat": [10.0], "lon": [100.0]},
    ).to_netcdf(fpi_greg)
    layout_g, runs_g = forecast.discover_forecast_runs(fpi_greg_dir, opts, proj_mi)
    with pytest.raises(ValueError, match="No forecast samples matched"):
        forecast._extract_variable_series(layout_g, runs_g, opts, binding, "T2M", proj_mi)
    _ = cftime  # silence unused warning


def test_r7_p2_3_mpas_river_monthly_points_midmonth_date_range(tmp_path):
    from openbench.data.mpas_river import prepare_river

    src = tmp_path / "river_2026.nc"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    xr.Dataset(
        {
            "f_discharge": (
                ("time", "lat_ucat", "lon_ucat"),
                np.arange(1, 13, dtype=float)[:, None, None] * np.ones((12, 2, 2)),
            )
        },
        coords={
            "time": pd.date_range("2026-01-01", periods=12, freq="MS") + pd.Timedelta(days=14),
            "lat_ucat": [30.0, 31.0],
            "lon_ucat": [110.0, 111.0],
        },
    ).assign(f_discharge=lambda d: d["f_discharge"].assign_attrs(units="m3 s-1")).to_netcdf(src)

    for start_day in (10, 15, 20):
        dest = out_dir / f"d{start_day}"
        dest.mkdir()
        prepare_river(
            [src],
            2026,
            2026,
            dest,
            tim_res="Month",
            source_res="Month",
            bounds_by_year={2026: (datetime(2026, 6, start_day), datetime(2026, 8, 20))},
        )
        with xr.open_dataset(dest / "riverlake_2026.nc") as ds:
            months = list(pd.DatetimeIndex(ds.time.values).month)
            days = list(pd.DatetimeIndex(ds.time.values).day)
            assert months == [6, 7, 8]
            assert days == [15, 15, 15]
            np.testing.assert_allclose(ds["f_discharge"].values[:, 0, 0], [6.0, 7.0, 8.0])


def test_r8_p2_1_forecast_version_and_source_fingerprint_in_digest(tmp_path):
    assert forecast.FORECAST_VERSION == "forecast-v2"
    f = tmp_path / "fc.nc"
    f.write_bytes(b"data")
    run = forecast.ForecastRun(init_time=pd.Timestamp("2026-12-20"), files=(f,))
    d1 = forecast._cache_digest("file_per_init", [run], {"lead_hours": 24}, {})
    orig = forecast.FORECAST_VERSION
    try:
        forecast.FORECAST_VERSION = "forecast-v1"
        d_old = forecast._cache_digest("file_per_init", [run], {"lead_hours": 24}, {})
    finally:
        forecast.FORECAST_VERSION = orig
    assert d1 != d_old


def test_r8_p2_2_padded_incomplete_gregorian_ignored_and_noleap_lead_window(tmp_path):
    # 1. file_per_init: out-of-window 2026122100.nc only has step 0 (missing lead 24h)
    fpi = tmp_path / "fpi"
    fpi.mkdir()
    xr.Dataset(
        {"t2m": (("time", "lat", "lon"), np.array([[[270.0]]]))},
        coords={"time": [pd.Timestamp("2026-12-21 00:00")], "lat": [10.0], "lon": [100.0]},
    ).to_netcdf(fpi / "fc_2026122100.nc")
    xr.Dataset(
        {"t2m": (("time", "lat", "lon"), np.array([[[280.0]], [[281.0]]]))},
        coords={
            "time": [pd.Timestamp("2026-12-22 00:00"), pd.Timestamp("2026-12-23 00:00")],
            "lat": [10.0],
            "lon": [100.0],
        },
    ).to_netcdf(fpi / "fc_2026122200.nc")

    proj = SimpleNamespace(years=[2026, 2026], date_range=["2026-12-23", "2026-12-25"])
    opts = {"lead_hours": 24}
    binding = {"varname": "t2m", "varunit": "K"}
    layout, runs = forecast.discover_forecast_runs(fpi, opts, proj)
    by_name = {r.files[0].name: r.padded for r in runs}
    assert by_name["fc_2026122100.nc"] is True
    assert by_name["fc_2026122200.nc"] is False
    out, _, _, vts = forecast._extract_variable_series(layout, runs, opts, binding, "T2M", proj)
    assert vts == [pd.Timestamp("2026-12-23 00:00")]
    assert out.sizes["time"] == 1

    # 2. file_per_init_step: padded incomplete run with only step 0 is skipped cleanly
    fis = tmp_path / "fis"
    fis.mkdir()
    xr.Dataset(
        {"t2m": (("time", "lat", "lon"), np.array([[[270.0]]]))},
        coords={"time": [pd.Timestamp("2026-12-21 00:00")], "lat": [10.0], "lon": [100.0]},
    ).to_netcdf(fis / "20261221000000-0h-oper-fc.nc")
    xr.Dataset(
        {"t2m": (("time", "lat", "lon"), np.array([[[281.0]]]))},
        coords={"time": [pd.Timestamp("2026-12-23 00:00")], "lat": [10.0], "lon": [100.0]},
    ).to_netcdf(fis / "20261222000000-24h-oper-fc.nc")
    layout_s, runs_s = forecast.discover_forecast_runs(fis, opts, proj)
    out_s, _, _, vts_s = forecast._extract_variable_series(layout_s, runs_s, opts, binding, "T2M", proj)
    assert vts_s == [pd.Timestamp("2026-12-23 00:00")]
    assert out_s.sizes["time"] == 1

    # 3. dir_per_init noleap lead_window=[0, 24] crossing Feb 28 -> Mar 1 stays inside Mar 1..5
    import netCDF4

    dpi = tmp_path / "dpi"
    d = dpi / "2024022800"
    d.mkdir(parents=True)
    with netCDF4.Dataset(d / "fc.nc", "w") as nc:
        nc.createDimension("time", 2)
        nc.createDimension("lat", 1)
        nc.createDimension("lon", 1)
        tv = nc.createVariable("time", "f8", ("time",))
        tv.units = "hours since 2024-02-28 00:00:00"
        tv.calendar = "noleap"
        tv[:] = [0.0, 24.0]
        nc.createVariable("lat", "f4", ("lat",))[:] = [10.0]
        nc.createVariable("lon", "f4", ("lon",))[:] = [100.0]
        v = nc.createVariable("t2m", "f4", ("time", "lat", "lon"))
        v.units = "K"
        v[:] = [[[280.0]], [[282.0]]]
    proj_nl = SimpleNamespace(years=[2024, 2024], date_range=["2024-03-01", "2024-03-05"])
    opts_lw = {"lead_window": [0, 24]}
    layout_d, runs_d = forecast.discover_forecast_runs(dpi, opts_lw, proj_nl)
    out_d, _, _, vts_d = forecast._extract_variable_series(layout_d, runs_d, opts_lw, binding, "T2M", proj_nl)
    assert out_d.sizes["time"] == 1
    assert vts_d == [pd.Timestamp("2024-02-28 12:00:00")]


def test_r8_p2_3_mpas_river_prepare_then_select_timerange_midmonth(tmp_path):
    from openbench.data.mpas_river import prepare_river

    src = tmp_path / "river_2026.nc"
    xr.Dataset(
        {
            "f_discharge": (
                ("time", "lat_ucat", "lon_ucat"),
                np.arange(1, 13, dtype=float)[:, None, None] * np.ones((12, 2, 2)),
            )
        },
        coords={
            "time": pd.date_range("2026-01-01", periods=12, freq="MS") + pd.Timedelta(days=14),
            "lat_ucat": [30.0, 31.0],
            "lon_ucat": [110.0, 111.0],
        },
    ).assign(f_discharge=lambda d: d["f_discharge"].assign_attrs(units="m3 s-1")).to_netcdf(src)

    class _Tr(ProcessingTransformMixin):
        def __init__(self, dr, tim_res="Month"):
            self.date_range = dr
            self.compare_tim_res = tim_res

    cases = [
        (["2026-06-20", "2026-08-31"], (datetime(2026, 6, 20), datetime(2026, 9, 1)), [6, 7, 8]),
        (["2026-06-20", "2026-06-30"], (datetime(2026, 6, 20), datetime(2026, 7, 1)), [6]),
        (["2026-06-01", "2026-06-10"], (datetime(2026, 6, 1), datetime(2026, 6, 11)), [6]),
        (["2026-06-01", "2026-08-10"], (datetime(2026, 6, 1), datetime(2026, 8, 11)), [6, 7, 8]),
    ]
    for idx, (dr, sb, expected_months) in enumerate(cases):
        dest = tmp_path / f"case_{idx}"
        dest.mkdir()
        prepare_river(
            [src],
            2026,
            2026,
            dest,
            tim_res="Month",
            source_res="Month",
            bounds_by_year={2026: sb},
        )
        with xr.open_dataset(dest / "riverlake_2026.nc") as ds:
            sliced = _Tr(dr).select_timerange(ds, 2026, 2026)
            assert list(pd.DatetimeIndex(sliced.time.values).month) == expected_months

    # Daily data must NOT be expanded to full months.
    daily_ds = xr.Dataset(
        {"x": (("time",), np.arange(30, dtype=float))},
        coords={"time": pd.date_range("2026-06-01", periods=30, freq="D")},
    )
    daily_sliced = _Tr(["2026-06-20", "2026-06-25"], tim_res="Day").select_timerange(daily_ds, 2026, 2026)
    assert daily_sliced.sizes["time"] == 6


def test_r9_p2_1_padded_noleap_incomplete_and_missing_var(tmp_path):
    pytest.importorskip("cftime")
    import netCDF4

    fpi = tmp_path / "fpi_r9"
    fpi.mkdir()
    # Padded noleap Feb 28 with only step 0 (missing lead 24h)
    with netCDF4.Dataset(fpi / "fc_2024022800.nc", "w") as nc:
        nc.createDimension("time", 1)
        nc.createDimension("lat", 1)
        nc.createDimension("lon", 1)
        tv = nc.createVariable("time", "f8", ("time",))
        tv.units = "hours since 2024-02-28 00:00:00"
        tv.calendar = "noleap"
        tv[:] = [0.0]
        nc.createVariable("lat", "f4", ("lat",))[:] = [10.0]
        nc.createVariable("lon", "f4", ("lon",))[:] = [100.0]
        v = nc.createVariable("t2m", "f4", ("time", "lat", "lon"))
        v.units = "K"
        v[:] = [[[280.0]]]
    # Valid in-window noleap Mar 1 -> valid Mar 2
    with netCDF4.Dataset(fpi / "fc_2024030100.nc", "w") as nc:
        nc.createDimension("time", 2)
        nc.createDimension("lat", 1)
        nc.createDimension("lon", 1)
        tv = nc.createVariable("time", "f8", ("time",))
        tv.units = "hours since 2024-03-01 00:00:00"
        tv.calendar = "noleap"
        tv[:] = [0.0, 24.0]
        nc.createVariable("lat", "f4", ("lat",))[:] = [10.0]
        nc.createVariable("lon", "f4", ("lon",))[:] = [100.0]
        v = nc.createVariable("t2m", "f4", ("time", "lat", "lon"))
        v.units = "K"
        v[:] = [[[281.0]], [[282.0]]]
    # Out-of-window padded noleap Mar 5 (+24h = Mar 6 > Mar 5) missing requested variable t2m
    with netCDF4.Dataset(fpi / "fc_2024030500.nc", "w") as nc:
        nc.createDimension("time", 2)
        nc.createDimension("lat", 1)
        nc.createDimension("lon", 1)
        tv = nc.createVariable("time", "f8", ("time",))
        tv.units = "hours since 2024-03-05 00:00:00"
        tv.calendar = "noleap"
        tv[:] = [0.0, 24.0]
        nc.createVariable("lat", "f4", ("lat",))[:] = [10.0]
        nc.createVariable("lon", "f4", ("lon",))[:] = [100.0]
        v = nc.createVariable("other_var", "f4", ("time", "lat", "lon"))
        v[:] = [[[1.0]], [[2.0]]]

    proj = SimpleNamespace(years=[2024, 2024], date_range=["2024-03-01", "2024-03-05"])
    opts = {"lead_hours": 24}
    binding = {"varname": "t2m", "varunit": "K"}
    layout, runs = forecast.discover_forecast_runs(fpi, opts, proj)
    out, _, _, vts = forecast._extract_variable_series(layout, runs, opts, binding, "T2M", proj)
    assert vts == [pd.Timestamp("2024-03-02 00:00:00")]
    assert out.sizes["time"] == 1


def test_r9_p2_2_select_timerange_monthly_midnight_first_of_month():
    class _Tr(ProcessingTransformMixin):
        def __init__(self, dr):
            self.date_range = dr
            self.compare_tim_res = "Month"

    times = pd.date_range("2001-01-01", periods=24, freq="MS") + pd.Timedelta(days=14)
    ds = xr.Dataset({"x": (("time",), np.arange(24, dtype=float))}, coords={"time": times})

    # Half-open first-of-month midnight stops at prior month
    s1 = _Tr(["2001-06-01", "2001-09-01 00:00:00"]).select_timerange(ds, 2001, 2002)
    assert list(pd.DatetimeIndex(s1.time.values).month) == [6, 7, 8]

    s2 = _Tr(["2001-01-01", "2002-01-01 00:00:00"]).select_timerange(ds, 2001, 2002)
    assert s2.sizes["time"] == 12
    assert set(pd.DatetimeIndex(s2.time.values).year) == {2001}

    # Date-only closed range keeps September
    s3 = _Tr(["2001-06-01", "2001-09-01"]).select_timerange(ds, 2001, 2002)
    assert list(pd.DatetimeIndex(s3.time.values).month) == [6, 7, 8, 9]
