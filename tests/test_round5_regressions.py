"""Regression tests covering all Round 5 review findings (P1, P2, and key P3 items)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from openbench.config.loader import ConfigError, load_config
from openbench.config.schema import (
    EvaluationConfig,
    OpenBenchConfig,
    ProjectConfig,
    ReferenceConfig,
    SimulationEntry,
)
from openbench.core._comparison_lead_time import _parse_hour_token
from openbench.core.evaluation import Evaluation_grid, _load_climatology_for_acc
from openbench.data import cama, forecast
from openbench.data._processing_time_integrity import TimeIntegrityWorkflowMixin
from openbench.data._processing_transforms import ProcessingTransformMixin
from openbench.data.coordinates import healpix_pix2ang, select_pressure_level
from openbench.data.interval_aggregation import iter_snapshot_blocks
from openbench.data.mpas_river import _write_year
from openbench.data.registry.manager import _merge_variable_mapping
from openbench.data.registry.overlay_audit import _audit_catalog, _prune_catalog
from openbench.data.registry.schema import VariableMapping
from openbench.runner.hashing import task_hash_payload
from openbench.util.station_ids import read_station_csv  # noqa: F401


def _make_base_cfg(tmp_path: Path, **project_kwargs) -> OpenBenchConfig:
    sim_dir = tmp_path / "sim"
    ref_dir = tmp_path / "ref"
    sim_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    p = ProjectConfig(
        name="r5",
        output_dir=str(tmp_path / "out"),
        years=[2026, 2026],
        tim_res="Day",
        grid_res=1.0,
        **project_kwargs,
    )
    return OpenBenchConfig(
        project=p,
        evaluation=EvaluationConfig(variables=["Precipitation"]),
        reference=ReferenceConfig(
            sources={"Precipitation": "CustomRef"},
            overrides={
                "CustomRef": {
                    "root_dir": str(ref_dir),
                    "data_type": "grid",
                    "tim_res": "Day",
                    "data_groupby": "Single",
                    "variables": {"Precipitation": {"varname": "pr", "varunit": "mm day-1", "prefix": "ref"}},
                }
            },
        ),
        simulation={
            "SimA": SimulationEntry(
                model="IFS",
                root_dir=str(sim_dir),
                data_type="grid",
                tim_res="Day",
                data_groupby="Single",
                variables={"Precipitation": {"varname": "pr", "varunit": "mm day-1", "prefix": "sim"}},
            )
        },
    )


def _hash_of(cfg: OpenBenchConfig) -> str:
    from openbench.config.adapter import build_runner_bindings

    bindings = build_runner_bindings(cfg)
    payload = task_hash_payload(
        cfg=cfg,
        bindings=bindings,
        var_name="Precipitation",
        sim_source="SimA",
        ref_source="CustomRef",
        metric_vars=["POD", "FSS"],
        score_vars=["Forecast_Score"],
        comparison_vars=[],
        statistic_vars=[],
        openbench_version_fn=lambda: "3.2.4",
        regrid_backend_signature_fn=lambda: {"default": "scipy"},
    )
    return json.dumps(payload, sort_keys=True, default=str)


def test_r5_p1_1_task_hash_tracks_date_range_threshold_and_fss_window(tmp_path):
    base = _hash_of(_make_base_cfg(tmp_path))
    with_dr = _hash_of(_make_base_cfg(tmp_path, date_range=["2026-12-20", "2026-12-24"]))
    with_thr = _hash_of(_make_base_cfg(tmp_path, forecast_threshold=10.0))
    with_win = _hash_of(_make_base_cfg(tmp_path, fss_window=5))
    assert len({base, with_dr, with_thr, with_win}) == 4


def test_r5_p1_2_forecast_cadence_preserves_12h_and_48h_and_retains_samples():
    t12 = list(pd.date_range("2026-12-20 00:00", periods=4, freq="12h"))
    t48 = list(pd.date_range("2026-12-20 00:00", periods=4, freq="48h"))
    assert forecast._infer_cadence_from_times(t12) == "12Hour"
    assert forecast._infer_cadence_from_times(t48) == "48Hour"

    class _Proc(TimeIntegrityWorkflowMixin):
        date_range = ["2026-12-20", "2026-12-22"]
        time_alignment = "intersection"

        @staticmethod
        def validate_year(y, default=1990):
            return int(y)

        @staticmethod
        def _is_climatology_frequency_value(v):
            return False

    ds = xr.Dataset(
        {"t2m": (("time",), np.array([1.0, 2.0, 3.0, 4.0]))},
        coords={"time": pd.DatetimeIndex(t12)},
    )
    out = _Proc().make_time_integrity(ds, 2026, 2026, "12Hour", "sim")
    assert np.isfinite(out["t2m"].values[:4]).all()
    np.testing.assert_allclose(out["t2m"].values[:4], [1.0, 2.0, 3.0, 4.0])


def test_r5_p1_3_healpix_nested_exact_pixel_order():
    # Exact Górski et al. (2005) / healpy 1.20.1 reference values for nside=2,4.
    lat2, lon2 = healpix_pix2ang(2, [0, 1, 15], nest=True)
    np.testing.assert_allclose(lat2[0], np.rad2deg(np.arcsin(1.0 / 3.0)), atol=1e-9)
    np.testing.assert_allclose(lon2[0], 45.0, atol=1e-9)
    # Check ring vs nested equatorial longitude parity across nside=1,2,4,8
    for nside in (1, 2, 4, 8):
        ipix = np.arange(12 * nside * nside)
        lat_r, lon_r = healpix_pix2ang(nside, ipix, nest=False)
        lat_n, lon_n = healpix_pix2ang(nside, ipix, nest=True)
        # Every ring pixel should appear exactly once in nested with identical (lat, lon)
        pairs_r = sorted(zip(np.round(lat_r, 8), np.round(lon_r, 8)))
        pairs_n = sorted(zip(np.round(lat_n, 8), np.round(lon_n, 8)))
        assert pairs_r == pairs_n


def test_r5_p1_4_mpas_river_subyear_time_anchor_and_midpoints(tmp_path):
    out_nc = tmp_path / "river_2026.nc"
    bounds = pd.DatetimeIndex(["2026-06-01", "2026-07-01", "2026-08-01", "2026-09-01"])
    recs = [
        (
            pd.Timestamp("2026-06-01"),
            pd.Timestamp("2026-07-01"),
            np.array([[6.0]]),
            (np.array([30.0]), np.array([110.0])),
        ),
        (
            pd.Timestamp("2026-07-01"),
            pd.Timestamp("2026-08-01"),
            np.array([[7.0]]),
            (np.array([30.0]), np.array([110.0])),
        ),
        (
            pd.Timestamp("2026-08-01"),
            pd.Timestamp("2026-09-01"),
            np.array([[8.0]]),
            (np.array([30.0]), np.array([110.0])),
        ),
    ]
    _write_year(
        out_nc,
        recs,
        2026,
        bounds,
        (np.array([30.0]), np.array([110.0])),
        subyear_bounds=(datetime(2026, 6, 1), datetime(2026, 9, 1)),
    )
    with xr.open_dataset(out_nc) as ds:
        months = list(pd.DatetimeIndex(ds.time.values).month)
        assert months == [6, 7, 8]
        np.testing.assert_allclose(ds["f_discharge"].values[:, 0, 0], [6.0, 7.0, 8.0])
        bnds = pd.DatetimeIndex(ds["time_bnds"].values[:, 0])
        assert list(bnds.month) == [6, 7, 8]


def test_r5_p2_1_chunked_metrics_write_extra_thresholds_and_windows(tmp_path):
    t = pd.date_range("2026-01-01", periods=6, freq="D")
    lat = np.linspace(20.0, 25.0, 6)
    lon = np.linspace(100.0, 105.0, 6)
    rng = np.random.default_rng(7)
    s = xr.DataArray(
        rng.uniform(0, 20, (6, 6, 6)), dims=("time", "lat", "lon"), coords={"time": t, "lat": lat, "lon": lon}
    ).chunk({"time": 3})
    o = xr.DataArray(
        rng.uniform(0, 20, (6, 6, 6)), dims=("time", "lat", "lon"), coords={"time": t, "lat": lat, "lon": lon}
    ).chunk({"time": 3})
    ev = Evaluation_grid(
        {
            "item": "Precipitation",
            "casedir": str(tmp_path),
            "ref_source": "Ref",
            "sim_source": "Sim",
            "metrics": ["POD", "FSS"],
            "scores": [],
            "forecast_threshold": [0.1, 10.0],
            "fss_window": [3, 5],
            "num_cores": 2,
        },
        {},
    )
    ev._process_chunked_metrics(s, o, {}, workers=2)
    metrics_dir = tmp_path / "metrics"
    names = sorted(p.name for p in metrics_dir.glob("*.nc"))
    assert any("POD.nc" in n for n in names)
    assert any("POD_thr10.nc" in n for n in names)
    assert any("FSS.nc" in n for n in names)
    assert any("FSS_thr0p1_w5.nc" in n for n in names)
    assert any("FSS_thr10_w3.nc" in n for n in names)
    assert any("FSS_thr10_w5.nc" in n for n in names)


def test_r5_p2_2_lead_time_skill_station_bypasses_empty_common_intersection(tmp_path):
    from openbench.core._comparison_lead_time import LeadTimeSkillComparisonMixin

    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir(parents=True)
    for sim, val in (("IFS_0h_24h", 1.5), ("IFS_24h_48h", 2.5)):
        pd.DataFrame({"ID": ["S1"], "RMSE": [val]}).to_csv(
            metrics_dir / f"Precipitation_stn_Ref_{sim}_evaluations.csv", index=False
        )

    class _Handler(LeadTimeSkillComparisonMixin):
        weight = "none"

    sim_nml = {
        "general": {"Precipitation_sim_source": ["IFS_0h_24h", "IFS_24h_48h"]},
        "Precipitation": {
            "IFS_0h_24h_data_type": "grid",
            "IFS_24h_48h_data_type": "grid",
        },
    }
    ref_nml = {
        "general": {"Precipitation_ref_source": ["Ref"]},
        "Precipitation": {"Ref_data_type": "stn", "Ref_varname": "pr"},
    }
    from unittest.mock import patch

    with patch("openbench.core._comparison_lead_time._comparison_callable", return_value=lambda *a, **kw: None):
        _Handler().scenarios_Lead_Time_Skill_comparison(
            str(tmp_path), sim_nml, ref_nml, ["Precipitation"], [], ["RMSE"], {}
        )
    csv_path = tmp_path / "comparisons" / "Lead_Time_Skill" / "Lead_Time_Skill_Precipitation_Ref.csv"
    df = pd.read_csv(csv_path)
    assert len(df) == 2
    assert list(df.sort_values("Lead_Hours")["Value"]) == [1.5, 2.5]
    assert _parse_hour_token("0P5") == 0.5


def test_r5_p2_3_cftime_noleap_time_deltas_and_select_timerange():
    cftime = pytest.importorskip("cftime")
    init_ts = pd.Timestamp("2024-02-28 00:00:00")
    raw = [
        cftime.DatetimeNoLeap(2024, 2, 28, 0),
        cftime.DatetimeNoLeap(2024, 3, 1, 0),
        cftime.DatetimeNoLeap(2024, 3, 2, 0),
    ]
    deltas = forecast._time_deltas_hours(raw, init_ts)
    np.testing.assert_allclose(deltas, [0.0, 24.0, 48.0])

    class _Tr(ProcessingTransformMixin):
        date_range = ["2024-02-28", "2024-03-01"]

    ds = xr.Dataset({"x": (("time",), np.array([1.0, 2.0, 3.0]))}, coords={"time": raw})
    sliced = _Tr().select_timerange(ds, 2024, 2024)
    assert sliced.sizes["time"] == 2
    np.testing.assert_allclose(sliced["x"].values, [1.0, 2.0])


def test_r5_p2_5_forecast_cache_digest_tracks_date_range_and_mesh(tmp_path):
    f = tmp_path / "fc.nc"
    f.write_bytes(b"abc")
    mesh = tmp_path / "mesh.nc"
    mesh.write_bytes(b"m1")
    run = forecast.ForecastRun(init_time=pd.Timestamp("2026-12-20"), files=(f,))
    d1 = forecast._cache_digest(
        "file_per_init",
        [run],
        {"lead_hours": 24},
        {},
        years=[2026, 2026],
        date_range=["2026-12-20", "2026-12-22"],
        mesh_file=str(mesh),
    )
    d2 = forecast._cache_digest(
        "file_per_init",
        [run],
        {"lead_hours": 24},
        {},
        years=[2026, 2026],
        date_range=["2026-12-22", "2026-12-24"],
        mesh_file=str(mesh),
    )
    assert d1 != d2
    mesh.write_bytes(b"mesh-changed-content")
    d3 = forecast._cache_digest(
        "file_per_init",
        [run],
        {"lead_hours": 24},
        {},
        years=[2026, 2026],
        date_range=["2026-12-20", "2026-12-22"],
        mesh_file=str(mesh),
    )
    assert d1 != d3


def test_r5_p2_6_non_midnight_date_range_time_integrity():
    class _Proc(TimeIntegrityWorkflowMixin):
        date_range = ["2026-12-20 12:00", "2026-12-23 12:00"]
        time_alignment = "intersection"

        @staticmethod
        def validate_year(y, default=1990):
            return int(y)

        @staticmethod
        def _is_climatology_frequency_value(v):
            return False

    ds = xr.Dataset(
        {"t2m": (("time",), np.array([10.0, 20.0, 30.0]))},
        coords={"time": pd.DatetimeIndex(["2026-12-20 12:00", "2026-12-21 12:00", "2026-12-23 12:00"])},
    )
    out = _Proc().make_time_integrity(ds, 2026, 2026, "D", "sim")
    assert np.isfinite(out["t2m"].values).sum() == 3
    assert np.isnan(out["t2m"].values[2])


def test_r5_p2_7_registry_merge_preserves_pressure_level_and_filter_by_keys():
    base = VariableMapping(
        varname="z", varunit="m2 s-2", pressure_level=500.0, filter_by_keys={"typeOfLevel": "isobaricInhPa"}
    )
    merged = _merge_variable_mapping(base, {"varunit": "m"}, include_reference_fields=False)
    assert merged.pressure_level == 500.0
    assert merged.filter_by_keys == {"typeOfLevel": "isobaricInhPa"}


def test_r5_p2_8_acc_climatology_normalizes_latitude_longitude(tmp_path):
    clim_path = tmp_path / "clim.nc"
    xr.Dataset(
        {
            "t2m": (
                ("month", "latitude", "longitude"),
                np.ones((12, 2, 2), dtype=np.float32) * 280.0,
            )
        },
        coords={"month": np.arange(1, 13), "latitude": [10.0, 20.0], "longitude": [100.0, 110.0]},
    ).to_netcdf(clim_path)
    target = xr.DataArray(
        np.ones((2, 2, 2), dtype=np.float32) * 282.0,
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2026-01-01", periods=2, freq="D"), "lat": [10.0, 20.0], "lon": [100.0, 110.0]},
    )
    aligned = _load_climatology_for_acc(str(clim_path), target, "Surface_Air_Temperature")
    assert set(aligned.dims) == {"time", "lat", "lon"}
    assert aligned.shape == target.shape


def test_load_climatology_for_acc_multivar_and_lon_wrap(tmp_path):
    clim_path = tmp_path / "clim_multi_0_360.nc"
    lons_360 = np.array([10.0, 170.0, 190.0, 350.0])
    lats = np.array([10.0, 20.0])
    tas_vals = np.broadcast_to(lons_360[None, None, :], (12, 2, 4)).astype(np.float32) + 200.0
    pr_vals = np.broadcast_to(np.arange(1, 13, dtype=np.float32)[:, None, None], (12, 2, 4)).copy()
    xr.Dataset(
        {
            "tas": (("month", "latitude", "longitude"), tas_vals),
            "pr": (("month", "latitude", "longitude"), pr_vals),
        },
        coords={"month": np.arange(1, 13), "latitude": lats, "longitude": lons_360},
    ).to_netcdf(clim_path)

    target_tas = xr.DataArray(
        np.zeros((2, 2, 4), dtype=np.float32),
        dims=("time", "lat", "lon"),
        coords={
            "time": pd.date_range("2026-01-01", periods=2, freq="MS"),
            "lat": lats,
            "lon": np.array([-170.0, -10.0, 10.0, 170.0]),
        },
        name="tas",
    )
    aligned_tas = _load_climatology_for_acc(str(clim_path), target_tas, "Surface_Air_Temperature")
    assert np.isfinite(aligned_tas.values).all()
    np.testing.assert_allclose(aligned_tas.values[0, 0, :], [390.0, 550.0, 210.0, 370.0])

    # Generic target.name still resolves via preferred_vars (e.g. ref_varname/sim_varname).
    target_pr = target_tas.copy().rename("generic_var")
    aligned_pr = _load_climatology_for_acc(
        str(clim_path),
        target_pr,
        "Precipitation",
        preferred_vars=("pr",),
    )
    assert np.isfinite(aligned_pr.values).all()
    np.testing.assert_allclose(aligned_pr.values[:, 0, 0], [1.0, 2.0])

    with pytest.raises(KeyError, match="cannot disambiguate"):
        _load_climatology_for_acc(
            str(clim_path),
            target_pr,
            "Unrelated_Item",
            preferred_vars=("missing_var",),
        )


def test_r5_p2_11_interval_aggregation_handles_mid_month_bounds():
    times = [datetime(2026, 6, 15) + pd.Timedelta(days=i) for i in range(32)]
    records = ((t, {"x": np.array([1.0])}) for t in times)
    blocks = list(
        iter_snapshot_blocks(
            records,
            2026,
            24,
            None,
            (1,),
            {"x": ("x",)},
            set(),
            lambda key, delta, src: delta,
            bounds=(datetime(2026, 6, 15), datetime(2026, 7, 16)),
        )
    )
    assert len(blocks) == 2


def test_r5_p2_12_cama_offset_zero_start_labelled(tmp_path):
    path = tmp_path / "o_outflw2000.nc"
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("lat", 2)
        nc.createDimension("lon", 2)
        nc.createDimension("time", 366)
        nc.createVariable("lat", "f4", ("lat",))[:] = [30.5, 30.0]
        nc.createVariable("lon", "f4", ("lon",))[:] = [110.0, 110.5]
        tvar = nc.createVariable("time", "f8", ("time",))
        tvar.units = "hours since 2000-01-01 00:00:00"
        tvar[:] = np.arange(366, dtype=float) * 24.0
        v = nc.createVariable("outflw", "f4", ("time", "lat", "lon"))
        v.units = "m3/s"
        v[:] = 1.0
    layout = cama.inspect_file(path)
    assert layout.start == datetime(2000, 1, 1, 0, 0)


def test_r5_p2_13_gui_roundtrip_climatology_and_daterange_only(tmp_path):
    from openbench.gui.config_manager import ConfigManager

    mgr = ConfigManager()
    raw = {
        "project": {
            "name": "fc",
            "output_dir": str(tmp_path / "out"),
            "date_range": ["2026-12-20", "2026-12-24"],
            "tim_res": "Day",
            "grid_res": 1.0,
        },
        "evaluation": {
            "variables": ["Surface_Air_Temperature"],
            "climatology": {"Surface_Air_Temperature": str(tmp_path / "c.nc")},
        },
        "reference": {"Surface_Air_Temperature": "CustomRef"},
        "simulation": {"IFS": {"model": "IFS", "root_dir": str(tmp_path)}},
    }
    gui = mgr.unified_to_gui_config(raw)
    assert gui["general"]["syear"] == 2026 and gui["general"]["eyear"] == 2026
    assert gui["evaluation_climatology"]["Surface_Air_Temperature"] == str(tmp_path / "c.nc")
    exported = yaml.safe_load(mgr.generate_config_yaml(gui))
    assert exported["project"]["years"] == [2026, 2026]
    assert exported["evaluation"]["climatology"]["Surface_Air_Temperature"] == str(tmp_path / "c.nc")


def test_r5_p2_14_forecast_config_dialog_lossless_and_exclusive(qapp):
    from openbench.gui.pages.page_sim_data import ForecastConfigDialog

    dlg = ForecastConfigDialog(
        "IFS",
        {"layout": "file_per_init", "lead_windows": [[0, 24], [24, 48]], "agg": "sum", "init_pattern": "%Y%m%d"},
    )
    out = dlg.forecast_config()
    assert out["lead_windows"] == [[0, 24], [24, 48]]
    assert out["agg"] == "sum"
    assert out["init_pattern"] == "%Y%m%d"
    dlg.lead_hours_input.setText("24")
    with pytest.raises(ValueError, match="only one"):
        dlg.forecast_config()


def test_r5_p3_pressure_level_loader_and_overlay_audit(tmp_path):
    da = xr.DataArray(np.ones((2,)), dims=("level",), coords={"level": [1010.0, 500.0]})
    with pytest.raises(ValueError, match="not found"):
        select_pressure_level(da, 1000.0)

    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(
        yaml.safe_dump(
            {
                "project": {"name": "x", "output_dir": str(tmp_path / "o"), "years": [2026, 2026]},
                "evaluation": {"variables": ["Surface_Air_Temperature"]},
                "reference": {"Surface_Air_Temperature": "CustomRef"},
                "simulation": {
                    "IFS": {
                        "model": "IFS",
                        "root_dir": str(tmp_path),
                        "variables": {"Surface_Air_Temperature": {"pressure_level": "abc"}},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="pressure_level"):
        load_config(bad_cfg)

    bundled = tmp_path / "bundled.yaml"
    overlay = tmp_path / "overlay.yaml"
    bundled.write_text(
        yaml.safe_dump({"OpenBench_Net_Radiation_Monthly": {"data_type": "stn", "variables": {}}}), encoding="utf-8"
    )
    overlay.write_text(
        yaml.safe_dump(
            {"OBRefGen_Urban_PLUMBER_30min": {"data_type": "stn", "variables": {"Snowfall": {"varname": "sf"}}}}
        ),
        encoding="utf-8",
    )
    audit = _audit_catalog("references", bundled, overlay)
    assert audit.error is None
    _prune_catalog(audit, dry_run=True)


def test_r5_p2_4_and_9_mpas_forecast_wind_and_cum_step_scaling(tmp_path, monkeypatch):
    from openbench.data import mpas_mesh, mpas_monthly, mpas_wind

    mesh_path = tmp_path / "init.nc"
    mesh_path.write_bytes(b"placeholder")
    hist_path = tmp_path / "2026122000.nc"
    hist_path.write_bytes(b"placeholder")

    class _FakeMesh:
        has_polygons = False
        valid = np.array([True])

        def target(self, res):
            return np.array([10.0]), np.array([100.0]), np.array([[0]])

    seen_stencil = {}

    class _FakeWind:
        def __init__(self, nc, level):
            seen_stencil["level"] = level
            seen_stencil["nc"] = nc

    class _FakeNC:
        def __enter__(self):
            return "fake_nc_handle"

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(mpas_mesh.MpasMesh, "from_file", lambda *a, **kw: _FakeMesh())
    monkeypatch.setattr(mpas_wind, "WindStencil", _FakeWind)
    monkeypatch.setattr(netCDF4, "Dataset", lambda *a, **kw: _FakeNC())

    def _fake_records(path, mesh, keys, wind=None):
        if "rainc" in keys:
            # Cumulative totals: 0 at 0h, 10 at 24h, 20 at 48h -> 24..48h rate is 10 mm/day (not 5).
            for h, val in ((0, 0.0), (24, 10.0), (48, 20.0)):
                yield (
                    datetime(2026, 12, 20) + pd.Timedelta(hours=h),
                    {"rainc": np.array([val]), "rainnc": np.array([0.0])},
                )
        else:
            for h, val in ((0, 1.0), (24, 2.0), (48, 3.0)):
                yield datetime(2026, 12, 20) + pd.Timedelta(hours=h), {keys[0]: np.array([val])}

    monkeypatch.setattr(mpas_monthly, "_records", _fake_records)

    run = forecast.ForecastRun(init_time=pd.Timestamp("2026-12-20 00:00"), files=(hist_path,))
    entry = SimpleNamespace(root_dir=str(tmp_path), mpas={"mesh_file": "init.nc", "wind_level": 2})
    proj = SimpleNamespace(grid_res=1.0)

    out_p, _, deacc, _ = forecast._extract_mpas_forecast_series([run], {"lead_hours": 48}, entry, "Precipitation", proj)
    assert deacc is True
    np.testing.assert_allclose(out_p.values[0, 0, 0], 10.0)

    out_w, _, _, _ = forecast._extract_mpas_forecast_series(
        [run], {"lead_hours": 24}, entry, "Model_Level_Wind_Speed", proj
    )
    assert seen_stencil == {"level": 2, "nc": "fake_nc_handle"}
    np.testing.assert_allclose(out_w.values[0, 0, 0], 2.0)


def test_r5_p3_forecast_sub_dir_file_glob_accum_day_and_only_drawing_skip(tmp_path):
    from unittest.mock import patch

    from openbench.visualization.only_drawing import ComparisonProcessing_only_drawing

    sub = tmp_path / "atm"
    sub.mkdir()
    kept = sub / "ifs_20261220_00z.nc"
    ignored = sub / "other_20261220_00z.nc"
    for p, val in ((kept, 2.0), (ignored, 99.0)):
        xr.Dataset(
            {"tp": (("time", "lat", "lon"), np.array([[[0.0]], [[val]], [[val * 3.0]]]))},
            coords={"time": pd.date_range("2026-12-20 00:00", periods=3, freq="6h"), "lat": [10.0], "lon": [100.0]},
        ).to_netcdf(p)

    opts = {"sub_dir": "atm", "file_glob": "ifs_*.nc", "lead_hours": 12}
    layout, runs = forecast.discover_forecast_runs(tmp_path, opts)
    assert layout == "file_per_init"
    assert [r.files[0].name for r in runs] == ["ifs_20261220_00z.nc"]

    # accumulated: day deaccumulates step 12h (6.0) minus step 6h (2.0) = 4.0
    da = xr.DataArray(
        np.array([0.0, 2.0, 6.0]),
        dims=("time",),
        coords={"time": pd.date_range("2026-12-20 00:00", periods=3, freq="6h")},
    )
    inc, valid_ts, _, deacc = forecast._slice_one_series(
        da,
        np.array([0.0, 6.0, 12.0]),
        pd.Timestamp("2026-12-20 00:00"),
        {"lead_hours": 12},
        {"accumulated": "day"},
        "mm",
    )
    assert deacc is True
    assert valid_ts == pd.Timestamp("2026-12-20 12:00")
    np.testing.assert_allclose(float(inc.values), 4.0)

    # only_drawing Lead_Time_Skill skips non-lead evaluation items cleanly
    handler = object.__new__(ComparisonProcessing_only_drawing)
    sim_nml = {"general": {"NonLead_sim_source": ["CoLM_Run"]}}
    ref_nml = {"general": {"NonLead_ref_source": ["RefA"]}}
    with patch("openbench.visualization.Fig_Lead_Time_Skill.make_scenarios_comparison_Lead_Time_Skill") as mock_plot:
        handler.scenarios_Lead_Time_Skill_comparison(str(tmp_path), sim_nml, ref_nml, ["NonLead"], [], ["RMSE"], {})
        mock_plot.assert_not_called()


def test_explicit_new_year_midnight_is_an_exclusive_boundary_in_utc():
    from openbench.config.schema import evaluation_years
    from openbench.data.mpas import _year_bounds

    project = ProjectConfig("case", ".", [2000, 2001], date_range=["2000-06-01", "2001-01-01T08:00:00+08:00"])
    assert evaluation_years(project) == [2000, 2000]
    assert _year_bounds({}, 2000, project, "Day") == (datetime(2000, 6, 1), datetime(2001, 1, 1))
    for end in ("2001-01-01", "2001-01-01 00:00:01", "2001-01-01T00:00:00-01:00"):
        project.date_range = ["2000-06-01", end]
        assert evaluation_years(project) == [2000, 2001]
    project.date_range = ["2001-01-01 00:00:00"] * 2
    assert evaluation_years(project) == [2001, 2001]


def test_r5_p2_10_mpas_date_range_narrows_required_years(tmp_path, monkeypatch):
    from openbench.data import mpas

    seen_years = []

    def _fake_discover(root, opts=None, streams=None):
        return {
            "history": {
                "tim_res": "Hour",
                "first_time": datetime(2001, 1, 1),
                "last_time": datetime(2001, 1, 10),
                "multi_record": True,
                "files": [tmp_path / "hist_2001.nc"],
                "data_groupby": "Year",
                "prefix": "hist_",
                "variables": {"hfx"},
            }
        }

    def _fake_year_files(info, year, *, bounds=None):
        seen_years.append(year)
        return [tmp_path / f"hist_{year}.nc"]

    mesh_path = tmp_path / "mesh.nc"
    mesh_path.write_bytes(b"m")
    monkeypatch.setattr(mpas, "discover_mpas", _fake_discover)
    monkeypatch.setattr(mpas, "_year_files", _fake_year_files)
    from openbench.data import mpas_mesh

    class _FakeMesh:
        has_polygons = False
        valid = np.array([True])

        def target(self, res):
            return np.array([10.0]), np.array([100.0]), np.array([[0]])

    monkeypatch.setattr(mpas_mesh.MpasMesh, "from_file", lambda *a, **kw: _FakeMesh())
    entry = SimpleNamespace(
        root_dir=str(tmp_path),
        mpas={"mesh_file": "mesh.nc", "land_only": True, "remap": "nearest"},
        streams=None,
        variables={},
    )
    project = SimpleNamespace(
        years=[2001, 2002],
        date_range=["2001-01-01", "2001-01-05"],
        tim_res="Day",
        grid_res=1.0,
        output_dir=str(tmp_path / "out"),
        time_alignment="intersection",
    )
    mpas.prepare_entry(entry, project, ["Sensible_Heat"], mode="quick")
    assert seen_years == [2001]
