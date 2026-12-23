"""Tests for advanced forecast features: MPAS+forecast, Lead_Time_Skill, ensemble metrics, GRIB/level, WMO ACC."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import openbench.core.comparison as comparison_mod
import openbench.visualization as viz
from openbench.config.adapter import build_legacy_namelists
from openbench.config.loader import load_config
from openbench.config.schema import ProjectConfig, SimulationEntry
from openbench.core._comparison_lead_time import LeadTimeSkillComparisonMixin, parse_lead_label
from openbench.core.evaluation import Evaluation_grid
from openbench.core.metrics import metrics as Metrics
from openbench.data._processing_grid_regrid import GridRegridMixin
from openbench.data._processing_selection import open_field_dataset
from openbench.data.coordinates import is_grib_name, select_pressure_level
from openbench.data.forecast import _reduce_ensemble, prepare_entry
from openbench.runner.hashing import task_hash_payload
from openbench.visualization.only_drawing import ComparisonProcessing_only_drawing

# ---------------------------------------------------------------------------
# 1. Combined MPAS + forecast pipeline
# ---------------------------------------------------------------------------


def _write_mpas_init_mesh(path: Path) -> None:
    """Create a minimal 4-cell global-quad MPAS mesh with polygon vertices."""
    # 4 cells covering quadrants on the equator around (lat=0, lon=0..4)
    lon_cell = np.deg2rad(np.array([0.5, 1.5, 0.5, 1.5]))
    lat_cell = np.deg2rad(np.array([0.5, 0.5, 1.5, 1.5]))
    lon_verts_deg = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
    lat_verts_deg = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    # 1-based verticesOnCell (4 cells x 4 vertices each)
    voc = np.array(
        [
            [1, 2, 5, 4],
            [2, 3, 6, 5],
            [4, 5, 8, 7],
            [5, 6, 9, 8],
        ],
        dtype=np.int32,
    )
    ds = xr.Dataset(
        {
            "indexToCellID": (("nCells",), np.arange(1, 5, dtype=np.int32)),
            "bdyMaskCell": (("nCells",), np.zeros(4, dtype=np.int32)),
            "landmask": (("nCells",), np.ones(4, dtype=np.int32)),
            "latCell": (("nCells",), lat_cell),
            "lonCell": (("nCells",), lon_cell),
            "areaCell": (("nCells",), np.ones(4, dtype=np.float64)),
            "latVertex": (("nVertices",), np.deg2rad(lat_verts_deg)),
            "lonVertex": (("nVertices",), np.deg2rad(lon_verts_deg)),
            "verticesOnCell": (("nCells", "maxEdges"), voc),
            "nEdgesOnCell": (("nCells",), np.full(4, 4, dtype=np.int32)),
        }
    )
    ds.to_netcdf(path)


def test_mpas_plus_forecast_dir_per_init_deaccum_and_remap(tmp_path: Path):
    """Combined mpas + forecast prepares conservative remapped daily rain rates."""
    root = tmp_path / "mpas_fc"
    out_dir = tmp_path / "out"
    root.mkdir()
    out_dir.mkdir()
    mesh_path = tmp_path / "case.init.nc"
    _write_mpas_init_mesh(mesh_path)

    for init_str, rain_base in (("2025070100", 2.0), ("2025070200", 4.0)):
        init_dir = root / init_str
        init_dir.mkdir()
        init_ts = pd.Timestamp(f"{init_str[:4]}-{init_str[4:6]}-{init_str[6:8]} {init_str[8:10]}:00:00")
        times = [init_ts + pd.Timedelta(hours=h) for h in (0, 24)]
        xtime = np.array([t.strftime("%Y-%m-%d_%H:%M:%S").encode("ascii") for t in times], dtype="S19")
        # Cumulative rainc + rainnc over 24h in mm: step0 = 10, step1 = 10 + rain_base
        rainc = np.array([[10.0, 10.0, 10.0, 10.0], [10.0 + rain_base] * 4], dtype=np.float32)
        rainnc = np.zeros_like(rainc)
        ds = xr.Dataset(
            {
                "indexToCellID": (("nCells",), np.arange(1, 5, dtype=np.int32)),
                "xtime": (("Time",), xtime),
                "rainc": (("Time", "nCells"), rainc, {"units": "mm"}),
                "rainnc": (("Time", "nCells"), rainnc, {"units": "mm"}),
            }
        )
        ds.to_netcdf(init_dir / "diag.nc")

    project = ProjectConfig(
        name="mpas_fc_test",
        output_dir=str(out_dir),
        years=[2025, 2025],
        lat_range=[0.0, 2.0],
        lon_range=[0.0, 2.0],
        tim_res="Day",
        grid_res=1.0,
        min_year_threshold=0,
    )
    entry = SimulationEntry(
        model="MPAS",
        root_dir=str(root),
        mpas={"mesh_file": str(mesh_path), "remap": "conservative"},
        forecast={"layout": "dir_per_init", "lead_window": [0, 24], "file_glob": "diag.nc"},
    )
    prepared = prepare_entry(entry, project, ["Precipitation"], label="MPAS_0h_24h", mode="run")
    assert prepared.mpas is None
    assert prepared.forecast is None
    assert prepared.mesh_file is None

    nc_files = list(Path(prepared.root_dir).glob("*.nc"))
    assert len(nc_files) == 1
    with xr.open_dataset(nc_files[0]) as ds:
        da = ds["Precipitation"].load()
    assert da.dims == ("time", "lat", "lon")
    assert da.sizes["time"] == 2
    assert da.attrs["units"] == "mm day-1"
    # First init has 2.0 mm over 24h; second init has 4.0 mm over 24h.
    np.testing.assert_allclose(float(da.isel(time=0).mean()), 2.0, atol=1e-4)
    np.testing.assert_allclose(float(da.isel(time=1).mean()), 4.0, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. Lead_Time_Skill comparison & figure
# ---------------------------------------------------------------------------


def test_parse_lead_label_variants():
    assert parse_lead_label("IFS_0h_24h") == ("IFS", 12.0, "0-24h")
    assert parse_lead_label("AIFS_24h_48h") == ("AIFS", 36.0, "24-48h")
    assert parse_lead_label("WRF_12h") == ("WRF", 12.0, "12h")
    assert parse_lead_label("MPAS_0p5h_1p5h") == ("MPAS", 1.0, "0.5-1.5h")
    assert parse_lead_label("CoLM_control") is None


def test_lead_time_skill_export_csv_figure_and_only_drawing(tmp_path: Path):
    assert hasattr(viz, "make_scenarios_comparison_Lead_Time_Skill")
    assert hasattr(comparison_mod, "make_scenarios_comparison_Lead_Time_Skill")

    casedir = tmp_path / "case"
    metrics_dir = casedir / "metrics"
    metrics_dir.mkdir(parents=True)
    lat = np.array([0.5, 1.5])
    lon = np.array([0.5, 1.5])
    values = {
        ("IFS_0h_24h", "RMSE"): 1.0,
        ("IFS_24h_48h", "RMSE"): 2.2,
        ("AIFS_0h_24h", "RMSE"): 0.8,
        ("AIFS_24h_48h", "RMSE"): 1.6,
        ("IFS_0h_24h", "bias"): -0.1,
        ("IFS_24h_48h", "bias"): 0.3,
        ("AIFS_0h_24h", "bias"): 0.05,
        ("AIFS_24h_48h", "bias"): 0.15,
    }
    for (sim, metric), val in values.items():
        xr.DataArray(np.full((2, 2), val), dims=("lat", "lon"), coords={"lat": lat, "lon": lon}, name=metric).to_netcdf(
            metrics_dir / f"Precipitation_ref_ERA5_sim_{sim}_{metric}.nc"
        )

    sim_sources = ["IFS_0h_24h", "IFS_24h_48h", "AIFS_0h_24h", "AIFS_24h_48h"]
    sim_nml = {
        "general": {"Precipitation_sim_source": sim_sources},
        "Precipitation": {f"{s}_data_type": "grid" for s in sim_sources},
    }
    ref_nml = {
        "general": {"Precipitation_ref_source": "ERA5"},
        "Precipitation": {"ERA5_data_type": "grid", "ERA5_varname": "tp"},
    }

    class _Comp(LeadTimeSkillComparisonMixin):
        weight = "area"

    _Comp().scenarios_Lead_Time_Skill_comparison(
        str(casedir),
        sim_nml,
        ref_nml,
        ["Precipitation"],
        [],
        ["RMSE", "bias"],
        {"saving_format": "png", "dpi": 80},
    )
    csv_path = casedir / "comparisons" / "Lead_Time_Skill" / "Lead_Time_Skill_Precipitation_ERA5.csv"
    assert csv_path.is_file()
    df = pd.read_csv(csv_path)
    assert set(df["Model"]) == {"IFS", "AIFS"}
    assert set(df["Lead_Hours"]) == {12.0, 36.0}
    rmse_plot = casedir / "comparisons" / "Lead_Time_Skill" / "Lead_Time_Skill_Precipitation_ERA5_RMSE.png"
    assert rmse_plot.is_file() and rmse_plot.stat().st_size > 0

    # Verify only_drawing redraws from the CSV without reading metric NCs.
    rmse_plot.unlink()
    only = ComparisonProcessing_only_drawing.__new__(ComparisonProcessing_only_drawing)
    only.scenarios_Lead_Time_Skill_comparison(
        str(casedir),
        sim_nml,
        ref_nml,
        ["Precipitation"],
        [],
        ["RMSE", "bias"],
        {"saving_format": "png", "dpi": 80},
    )
    assert rmse_plot.is_file() and rmse_plot.stat().st_size > 0


# ---------------------------------------------------------------------------
# 3. Ensemble probabilistic metrics & mixed Evaluation_grid
# ---------------------------------------------------------------------------


def test_reduce_ensemble_all_renames_dimension():
    da = xr.DataArray(np.ones((2, 3, 2, 2)), dims=("time", "number", "lat", "lon"), name="tp")
    out = _reduce_ensemble(da, "all")
    assert out.dims == ("time", "member", "lat", "lon")
    assert out.sizes["member"] == 3


def test_probabilistic_metrics_analytical():
    m = Metrics()
    m.forecast_threshold = 1.0
    times = pd.date_range("2025-01-01", periods=4, freq="D")
    lat = [0.5]
    lon = [0.5]

    # Obs: [0, 2, 0, 2] -> exceedance [0, 1, 0, 1], base rate o_bar = 0.5, bs_ref = 0.25
    o = xr.DataArray(
        np.array([0.0, 2.0, 0.0, 2.0])[:, None, None],
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": lat, "lon": lon},
    )
    # 2-member ensemble bracketing obs symmetrically around obs with spread 1.0
    ens_vals = np.array(
        [
            [-1.0, 1.0],
            [1.0, 3.0],
            [-1.0, 1.0],
            [1.0, 3.0],
        ]
    )
    s_ens = xr.DataArray(
        ens_vals[:, :, None, None],
        dims=("time", "member", "lat", "lon"),
        coords={"time": times, "member": [0, 1], "lat": lat, "lon": lon},
    )
    # For obs=0 with members [-1, 1]: prob(>=1)=0.5; obs=2 with [1,3]: prob(>=1)=1.0
    # Errors: (0.5-0)^2=0.25, (1-1)^2=0, (0.5-0)^2=0.25, (1-1)^2=0 -> BS = 0.125, BSS = 0.5
    bs = float(m.Brier_Score(s_ens, o).values.item())
    bss = float(m.BSS(s_ens, o).values.item())
    np.testing.assert_allclose(bs, 0.125, atol=1e-12)
    np.testing.assert_allclose(bss, 0.5, atol=1e-12)

    # CRPS on deterministic falls back to MAE
    s_det = s_ens.mean(dim="member")
    np.testing.assert_allclose(
        float(m.CRPS(s_det, o).values.item()), float(m.mean_absolute_error(s_det, o).values.item())
    )
    # CRPS on ensemble is strictly finite and positive here (perfect mean, nonzero spread -> 0.5)
    np.testing.assert_allclose(float(m.CRPS(s_ens, o).values.item()), 0.5, atol=1e-12)

    # Spread_Skill_Ratio is NaN for deterministic
    assert np.isnan(float(m.Spread_Skill_Ratio(s_det, o).values.item()))
    # With nonzero error on ens mean, SSR is finite and positive
    s_shifted = s_ens + 0.5
    ssr = float(m.Spread_Skill_Ratio(s_shifted, o).values.item())
    # var_m with ddof=1 for [-0.5, 1.5] is 2.0 -> spread = sqrt(2.0); RMSE = 0.5 -> SSR = 2*sqrt(2)
    np.testing.assert_allclose(ssr, np.sqrt(2.0) / 0.5, atol=1e-12)


def test_evaluation_grid_mixed_ensemble_and_deterministic(tmp_path: Path):
    casedir = tmp_path / "ens_case"
    (casedir / "data").mkdir(parents=True)
    times = pd.date_range("2025-01-01", periods=5, freq="D")
    lat = np.array([0.5, 1.5])
    lon = np.array([0.5, 1.5])
    rng = np.random.default_rng(42)
    obs_vals = rng.uniform(0.0, 3.0, size=(5, 2, 2))
    # Guarantee mixed exceedance/non-exceedance at every grid cell so BSS reference variance > 0.
    obs_vals[0] = 0.2
    obs_vals[1] = 2.5
    obs = xr.DataArray(
        obs_vals,
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": lat, "lon": lon},
        name="Precipitation",
        attrs={"units": "mm day-1"},
    )
    sim = xr.DataArray(
        obs.values[:, None, :, :] + rng.normal(0.2, 0.5, size=(5, 4, 2, 2)),
        dims=("time", "member", "lat", "lon"),
        coords={"time": times, "member": [0, 1, 2, 3], "lat": lat, "lon": lon},
        name="Precipitation",
        attrs={"units": "mm day-1"},
    )
    obs.to_dataset(name="Precipitation").to_netcdf(casedir / "data" / "Precipitation_ref_Obs_Precipitation.nc")
    sim.to_dataset(name="Precipitation").to_netcdf(casedir / "data" / "Precipitation_sim_Ens_Precipitation.nc")

    info = {
        "item": "Precipitation",
        "ref_source": "Obs",
        "sim_source": "Ens",
        "ref_varname": "Precipitation",
        "sim_varname": "Precipitation",
        "casedir": str(casedir),
        "metrics": ["RMSE", "bias", "CRPS", "Spread_Skill_Ratio", "Brier_Score", "BSS"],
        "scores": [],
        "forecast_threshold": 1.0,
        "num_cores": 1,
        "only_drawing": False,
        "compare_tim_res": "Day",
        "syear": 2025,
        "eyear": 2025,
        "min_year": 0,
    }
    with patch("openbench.core.evaluation.make_plot_index_grid"):
        Evaluation_grid(info, {}).make_Evaluation()
    for metric in info["metrics"]:
        out_nc = casedir / "metrics" / f"Precipitation_ref_Obs_sim_Ens_{metric}.nc"
        assert out_nc.is_file(), f"Missing {out_nc}"
        with xr.open_dataset(out_nc) as ds:
            da = ds[metric]
            assert da.dims == ("lat", "lon")
            assert np.isfinite(da.values).all()


def test_conservative_regrid_preserves_member_dim():
    lat_src = np.linspace(0.5, 3.5, 4)
    lon_src = np.linspace(0.5, 3.5, 4)
    ds = xr.Dataset(
        {
            "tp": (
                ("time", "member", "lat", "lon"),
                np.ones((2, 3, 4, 4), dtype=np.float64),
            )
        },
        coords={"time": pd.date_range("2025-01-01", periods=2), "member": [0, 1, 2], "lat": lat_src, "lon": lon_src},
    )
    target = xr.Dataset({"lat": np.array([1.0, 3.0]), "lon": np.array([1.0, 3.0])})
    regridder = GridRegridMixin()
    out = regridder.remap_interpolate(ds, target)
    assert out["tp"].dims == ("time", "member", "lat", "lon")
    assert out["tp"].sizes["member"] == 3
    np.testing.assert_allclose(out["tp"].values, 1.0)


# ---------------------------------------------------------------------------
# 4. pressure_level, GRIB2, and evaluation.climatology WMO ACC
# ---------------------------------------------------------------------------


def test_select_pressure_level_hpa_and_pa():
    da_hpa = xr.DataArray(
        np.arange(3, dtype=float)[:, None, None],
        dims=("isobaricInhPa", "lat", "lon"),
        coords={"isobaricInhPa": [850.0, 500.0, 200.0], "lat": [0.0], "lon": [0.0]},
    )
    assert float(select_pressure_level(da_hpa, 500.0).values.item()) == 1.0

    da_pa = xr.DataArray(
        np.arange(3, dtype=float)[:, None, None],
        dims=("plev", "lat", "lon"),
        coords={"plev": [85000.0, 50000.0, 20000.0], "lat": [0.0], "lon": [0.0]},
        attrs={},
    )
    da_pa["plev"].attrs["units"] = "Pa"
    assert float(select_pressure_level(da_pa, 500.0).values.item()) == 1.0

    with pytest.raises(ValueError, match="no pressure dimension"):
        select_pressure_level(xr.DataArray(np.ones((2, 2)), dims=("lat", "lon")), 500.0)
    with pytest.raises(ValueError, match="positive finite"):
        select_pressure_level(da_hpa, -500.0)


def test_grib_extension_and_missing_cfgrib_error(tmp_path: Path):
    assert is_grib_name("sample.grib2")
    assert is_grib_name("sample.GRIB")
    assert not is_grib_name("sample.nc")

    grib_file = tmp_path / "sample.grib2"
    grib_file.write_bytes(b"GRIB")

    import builtins

    real_import = builtins.__import__

    def _no_cfgrib(name, *args, **kwargs):
        if name == "cfgrib":
            raise ImportError("No module named 'cfgrib'")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=_no_cfgrib):
        with pytest.raises(ImportError, match=r"colm-openbench\[grib\]"):
            open_field_dataset(str(grib_file))

    fake_ds = xr.Dataset({"tp": (("lat", "lon"), np.ones((2, 2)))})
    with patch(
        "builtins.__import__",
        side_effect=lambda n, *a, **kw: SimpleNamespace() if n == "cfgrib" else real_import(n, *a, **kw),
    ):
        with patch("xarray.open_dataset", return_value=fake_ds) as mock_open:
            ds = open_field_dataset(str(grib_file))
            assert ds is fake_ds
            assert mock_open.call_args.kwargs.get("engine") == "cfgrib"


def test_config_adapter_hashing_and_wmo_acc(tmp_path: Path):
    clim_path = tmp_path / "clim_precip.nc"
    ref_dir = tmp_path / "ref"
    sim_dir = tmp_path / "sim"
    ref_dir.mkdir()
    sim_dir.mkdir()
    times = pd.date_range("2025-01-01", periods=6, freq="MS")
    lat = np.array([0.5, 1.5])
    lon = np.array([0.5, 1.5])

    # Static climatology with strong spatial gradient; anomalies relative to clim have exact correlation -1.
    clim_vals = np.array([[0.0, 10.0], [20.0, 30.0]])
    xr.DataArray(clim_vals, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}, name="Precipitation").to_netcdf(
        clim_path
    )

    cfg_path = tmp_path / "openbench.yaml"
    cfg_path.write_text(
        f"""
project:
  name: adv_test
  output_dir: {tmp_path / "out"}
  years: [2025, 2025]
  tim_res: Month
  grid_res: 1.0
evaluation:
  variables: [Precipitation]
  climatology:
    Precipitation: {clim_path}
reference:
  data_root: {ref_dir}
  Precipitation: ERA5
simulation:
  IFS_ens:
    model: IFS
    root_dir: {sim_dir}
    forecast:
      layout: file_per_init
      lead_hours: 24
      member: all
    variables:
      Precipitation:
        pressure_level: 500
metrics: [ACC]
scores: []
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.evaluation.climatology == {"Precipitation": str(clim_path)}
    assert cfg.simulation["IFS_ens"].forecast["member"] == "all"
    assert cfg.simulation["IFS_ens"].variables["Precipitation"]["pressure_level"] == 500

    _, ref_nml, sim_nml = build_legacy_namelists(cfg, comparison_only=True)
    assert ref_nml["Precipitation"]["climatology_file"] == str(clim_path.resolve())
    assert sim_nml["Precipitation"]["IFS_ens_pressure_level"] == 500.0

    # Hashing includes climatology only when configured.
    fake_bindings = SimpleNamespace(
        runner_cfg=SimpleNamespace(general={"syear": 2025, "eyear": 2025}),
        namelists=SimpleNamespace(reference=ref_nml, simulation=sim_nml),
    )
    with_clim = task_hash_payload(
        cfg=cfg,
        bindings=fake_bindings,
        var_name="Precipitation",
        sim_source="IFS_ens",
        ref_source="ERA5",
        metric_vars=["ACC"],
        score_vars=[],
        comparison_vars=[],
        statistic_vars=[],
    )
    assert with_clim["project"]["climatology_file"] == str(clim_path)
    assert "climatology_signature" in with_clim["project"]

    cfg_no_clim = load_config(cfg_path)
    cfg_no_clim.evaluation.climatology = None
    without_clim = task_hash_payload(
        cfg=cfg_no_clim,
        bindings=fake_bindings,
        var_name="Precipitation",
        sim_source="IFS_ens",
        ref_source="ERA5",
        metric_vars=["ACC"],
        score_vars=[],
        comparison_vars=[],
        statistic_vars=[],
    )
    assert "climatology_file" not in without_clim["project"]

    # End-to-end Evaluation_grid ACC with climatology_file
    casedir = tmp_path / "acc_case"
    (casedir / "data").mkdir(parents=True)
    anom = np.linspace(-2.0, 2.0, 6)[:, None, None]
    obs_acc = xr.DataArray(
        clim_vals[None, :, :] + anom,
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": lat, "lon": lon},
        name="Precipitation",
    )
    sim_acc = xr.DataArray(
        clim_vals[None, :, :] - anom,
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": lat, "lon": lon},
        name="Precipitation",
    )
    obs_acc.to_dataset(name="Precipitation").to_netcdf(casedir / "data" / "Precipitation_ref_ERA5_Precipitation.nc")
    sim_acc.to_dataset(name="Precipitation").to_netcdf(casedir / "data" / "Precipitation_sim_IFS_Precipitation.nc")
    info = {
        "item": "Precipitation",
        "ref_source": "ERA5",
        "sim_source": "IFS",
        "ref_varname": "Precipitation",
        "sim_varname": "Precipitation",
        "casedir": str(casedir),
        "metrics": ["ACC"],
        "scores": [],
        "climatology_file": str(clim_path),
        "num_cores": 1,
        "only_drawing": False,
        "compare_tim_res": "Month",
        "syear": 2025,
        "eyear": 2025,
        "min_year": 0,
    }
    with patch("openbench.core.evaluation.make_plot_index_grid"):
        Evaluation_grid(info, {}).make_Evaluation()
    with xr.open_dataset(casedir / "metrics" / "Precipitation_ref_ERA5_sim_IFS_ACC.nc") as ds:
        np.testing.assert_allclose(ds["ACC"].values, -1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Batch 5A real-data regressions
# ---------------------------------------------------------------------------


def test_lead_time_skill_validates_in_check_and_fig_nml_and_bare_basic_rejected(tmp_path: Path):
    import json

    from openbench.cli.check import _config_findings
    from openbench.config.adapter import build_fig_nml
    from openbench.core._comparison_basic import BasicComparisonMixin

    fig_nml = build_fig_nml()
    assert "Lead_Time_Skill" in fig_nml["Comparison"]

    ref_dir = tmp_path / "ref"
    sim_dir = tmp_path / "sim"
    ref_dir.mkdir()
    sim_dir.mkdir()
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        json.dumps(
            {
                "project": {
                    "name": "lead_check",
                    "output_dir": str(tmp_path / "out"),
                    "years": [2026, 2026],
                    "tim_res": "Day",
                    "grid_res": 1.0,
                },
                "evaluation": {"variables": ["Precipitation"]},
                "reference": {"data_root": str(ref_dir), "Precipitation": "ERA5"},
                "simulation": {"IFS_0h_24h": {"model": "IFS", "root_dir": str(sim_dir)}},
                "metrics": ["RMSE"],
                "scores": [],
                "comparison": {"enabled": True, "items": ["Lead_Time_Skill", "Mean"]},
            }
        ),
        encoding="utf-8",
    )
    ok_errors, _ = _config_findings(load_config(cfg_path))
    assert not any("Lead_Time_Skill" in e for e in ok_errors), ok_errors
    assert not any("Mean" in e for e in ok_errors), ok_errors

    bad_cfg = load_config(cfg_path)
    bad_cfg.comparison.items = ["Basic"]
    bad_errors, _ = _config_findings(bad_cfg)
    assert any("Unknown comparison item 'Basic'" in e for e in bad_errors), bad_errors

    with pytest.raises(ValueError, match="concrete aggregation method"):
        BasicComparisonMixin().scenarios_Basic_comparison(str(tmp_path), {}, {}, ["Precipitation"], [], ["RMSE"], {})


def test_forecast_only_drawing_and_comparison_only_accept_prepared_varname(tmp_path: Path):
    import json

    from openbench.config.adapter import comparison_only_binding_context

    ref_dir = tmp_path / "ref"
    sim_dir = tmp_path / "sim"
    out_root = tmp_path / "out"
    case_dir = out_root / "fc_draw"
    ref_dir.mkdir()
    sim_dir.mkdir()
    case_dir.mkdir(parents=True)

    manifest = {
        "schema_version": 1,
        "resolved_runtime": {
            "namelists": {
                "reference": {"Precipitation": {"ERA5_varname": "Precipitation"}},
                "simulation": {"Precipitation": {"IFS_0h_24h_varname": "Precipitation"}},
            }
        },
    }
    (case_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    cfg_path = tmp_path / "fc.yaml"
    cfg_path.write_text(
        f"""
project:
  name: fc_draw
  output_dir: {out_root}
  years: [2026, 2026]
  tim_res: Day
  grid_res: 1.0
  only_drawing: false
evaluation:
  variables: [Precipitation]
reference:
  data_root: {ref_dir}
  Precipitation: ERA5
simulation:
  IFS_0h_24h:
    model: IFS
    root_dir: {sim_dir}
    forecast:
      layout: file_per_init
      lead_window: [0, 24]
metrics: [RMSE]
scores: []
""",
        encoding="utf-8",
    )
    cfg_comp = load_config(cfg_path)
    with comparison_only_binding_context(True):
        _, _, sim_nml_comp = build_legacy_namelists(cfg_comp, comparison_only=True)
    assert sim_nml_comp["Precipitation"]["IFS_0h_24h_varname"] == "Precipitation"

    cfg_draw = load_config(cfg_path)
    cfg_draw.project.only_drawing = True
    _, _, sim_nml_draw = build_legacy_namelists(cfg_draw)
    assert sim_nml_draw["Precipitation"]["IFS_0h_24h_varname"] == "Precipitation"


def test_apply_unified_mask_preserves_ref_dims_for_ensemble_sim(tmp_path: Path):
    from openbench.runner.masking import apply_unified_mask

    times = pd.date_range("2026-12-22", periods=2, freq="D")
    lat = np.array([20.0, 21.0])
    lon = np.array([100.0, 101.0])
    members = np.array([0, 1, 2])

    def _write_nc(da: xr.DataArray, path: str, compression: bool = False):
        da.to_dataset(name=da.name or "Precipitation").to_netcdf(path)

    for multi_sim in (False, True):
        case_dir = tmp_path / ("multi" if multi_sim else "single")
        data_dir = case_dir / "data"
        data_dir.mkdir(parents=True)

        ref_vals = np.array(
            [
                [[1.0, 2.0], [3.0, 4.0]],
                [[5.0, 6.0], [7.0, 8.0]],
            ],
            dtype=np.float64,
        )
        xr.DataArray(
            ref_vals, dims=("time", "lat", "lon"), coords={"time": times, "lat": lat, "lon": lon}, name="Precipitation"
        ).to_netcdf(data_dir / "Precipitation_ref_Obs_Precipitation.nc")

        sim_vals = np.ones((2, 3, 2, 2), dtype=np.float64)
        # (0, 0, 0): all members NaN -> ref must be masked to NaN
        sim_vals[0, :, 0, 0] = np.nan
        # (0, 0, 1): one member finite, two NaN -> ref must be kept
        sim_vals[0, 0, 0, 1] = np.nan
        sim_vals[0, 1, 0, 1] = np.nan
        xr.DataArray(
            sim_vals,
            dims=("time", "member", "lat", "lon"),
            coords={"time": times, "member": members, "lat": lat, "lon": lon},
            name="Precipitation",
        ).to_netcdf(data_dir / "Precipitation_sim_ENS1_Precipitation.nc")

        sim_arg = "ENS1"
        if multi_sim:
            sim2_vals = np.ones((2, 2, 2), dtype=np.float64)
            sim2_vals[1, 1, 1] = np.nan
            xr.DataArray(
                sim2_vals,
                dims=("time", "lat", "lon"),
                coords={"time": times, "lat": lat, "lon": lon},
                name="Precipitation",
            ).to_netcdf(data_dir / "Precipitation_sim_DET2_Precipitation.nc")
            sim_arg = [("ENS1", "Precipitation"), ("DET2", "Precipitation")]

        info = {
            "casedir": str(case_dir),
            "ref_varname": "Precipitation",
            "sim_varname": "Precipitation",
            "time_alignment": "intersection",
        }
        apply_unified_mask(info, "Precipitation", "Obs", sim_arg, write_netcdf_atomic_fn=_write_nc)

        with xr.open_dataset(data_dir / "Precipitation_ref_Obs_Precipitation.nc") as ds:
            out = ds["Precipitation"]
            assert out.dims == ("time", "lat", "lon")
            assert "member" not in out.dims
            assert np.isnan(out.values[0, 0, 0])
            assert out.values[0, 0, 1] == 2.0
            if multi_sim:
                assert np.isnan(out.values[1, 1, 1])
            else:
                assert out.values[1, 1, 1] == 8.0
