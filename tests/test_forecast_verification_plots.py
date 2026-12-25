"""Tests for the six forecast-verification comparison plots and wiring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import openbench.core.comparison as comparison_mod
import openbench.visualization as viz
from openbench.cli.check import _config_findings
from openbench.cli.init_cmd import COMPARISON_OPTIONS
from openbench.config.adapter import build_fig_nml
from openbench.config.loader import load_config
from openbench.core._comparison_common import CommonComparisonMixin
from openbench.core._comparison_forecast import ForecastVerificationComparisonMixin
from openbench.core._comparison_lead_time import FORECAST_COMPARISON_ITEMS
from openbench.visualization.only_drawing import ComparisonProcessing_only_drawing

_NEW_ITEMS = (
    "Performance_Diagram",
    "Threshold_Skill",
    "FSS_Scale",
    "Reliability_Diagram",
    "Rank_Histogram",
    "ROC_Curve",
)
_ALL_FORECAST = ("Lead_Time_Skill", *_NEW_ITEMS)


def _make_fixture(tmp_path: Path):
    rng = np.random.default_rng(42)
    casedir = tmp_path / "case"
    data_dir = casedir / "data"
    data_dir.mkdir(parents=True)

    times = pd.date_range("2026-12-20", periods=6, freq="D")
    lat = np.linspace(20.5, 27.5, 8)
    lon = np.linspace(100.5, 107.5, 8)
    members = np.arange(5)

    ref_vals = rng.gamma(shape=1.5, scale=1.2, size=(6, 8, 8))
    det_vals = np.clip(ref_vals + rng.normal(0.0, 0.8, size=(6, 8, 8)), 0.0, None)
    ens_vals = np.clip(ref_vals[:, None, :, :] + rng.normal(0.0, 1.0, size=(6, 5, 8, 8)), 0.0, None)

    xr.DataArray(
        ref_vals, dims=("time", "lat", "lon"), coords={"time": times, "lat": lat, "lon": lon}, name="tp"
    ).to_netcdf(data_dir / "Precipitation_ref_ERA5_tp.nc")
    xr.DataArray(
        det_vals, dims=("time", "lat", "lon"), coords={"time": times, "lat": lat, "lon": lon}, name="tp"
    ).to_netcdf(data_dir / "Precipitation_sim_DET_tp.nc")
    xr.DataArray(
        ref_vals, dims=("time", "lat", "lon"), coords={"time": times, "lat": lat, "lon": lon}, name="tp"
    ).to_netcdf(data_dir / "Precipitation_sim_PERFECT_tp.nc")
    xr.DataArray(
        ens_vals,
        dims=("time", "member", "lat", "lon"),
        coords={"time": times, "member": members, "lat": lat, "lon": lon},
        name="tp",
    ).to_netcdf(data_dir / "Precipitation_sim_ENS_tp.nc")

    sim_sources = ["DET", "ENS", "PERFECT"]
    sim_nml = {
        "general": {"Precipitation_sim_source": sim_sources},
        "Precipitation": {
            **{f"{s}_data_type": "grid" for s in sim_sources},
            **{f"{s}_varname": "tp" for s in sim_sources},
        },
    }
    ref_nml = {
        "general": {"Precipitation_ref_source": "ERA5"},
        "Precipitation": {"ERA5_data_type": "grid", "ERA5_varname": "tp"},
    }
    return casedir, sim_nml, ref_nml, ref_vals, det_vals


class _Harness(ForecastVerificationComparisonMixin, CommonComparisonMixin):
    time_alignment = "intersection"
    forecast_threshold = [0.5, 2.0]
    fss_window = [3]


def _run_all(handler, casedir, sim_nml, ref_nml, option):
    for name in _NEW_ITEMS:
        getattr(handler, f"scenarios_{name}_comparison")(
            str(casedir), sim_nml, ref_nml, ["Precipitation"], [], ["RMSE"], option
        )


def test_all_six_forecast_verification_plots_and_values(tmp_path: Path):
    casedir, sim_nml, ref_nml, ref_vals, det_vals = _make_fixture(tmp_path)
    opt = {"saving_format": "png", "dpi": 60}
    handler = _Harness()
    _run_all(handler, casedir, sim_nml, ref_nml, opt)

    for name in _NEW_ITEMS:
        comp_dir = casedir / "comparisons" / name
        csv_path = comp_dir / f"{name}_Precipitation_ERA5.csv"
        assert csv_path.is_file(), f"missing CSV for {name}"
        pngs = list(comp_dir.glob("*.png"))
        assert pngs and all(p.stat().st_size > 0 for p in pngs), f"missing PNG for {name}"

    # Performance_Diagram checks
    pd_df = pd.read_csv(casedir / "comparisons" / "Performance_Diagram" / "Performance_Diagram_Precipitation_ERA5.csv")
    assert set(pd_df["Model"]) == {"DET", "ENS", "PERFECT"}
    perf = pd_df[pd_df["Model"] == "PERFECT"]
    for col in ("POD", "SR", "CSI", "FBI"):
        np.testing.assert_allclose(perf[col].values, 1.0, atol=1e-12)
    for col in ("POD", "SR", "CSI"):
        vals = pd_df[col].dropna()
        assert ((vals >= 0.0) & (vals <= 1.0)).all()

    # Exact pooled contingency check for DET at threshold 0.5
    det_row = pd_df[(pd_df["Model"] == "DET") & (pd_df["Threshold"] == 0.5)].iloc[0]
    fy = det_vals >= 0.5
    oy = ref_vals >= 0.5
    assert int(det_row["Hits"]) == int((fy & oy).sum())
    assert int(det_row["Misses"]) == int(((~fy) & oy).sum())
    assert int(det_row["False_Alarms"]) == int((fy & (~oy)).sum())
    assert int(det_row["Correct_Negatives"]) == int(((~fy) & (~oy)).sum())

    # FSS_Scale checks
    fss_df = pd.read_csv(casedir / "comparisons" / "FSS_Scale" / "FSS_Scale_Precipitation_ERA5.csv")
    perf_fss = fss_df[fss_df["Model"] == "PERFECT"]["FSS"].values
    np.testing.assert_allclose(perf_fss, 1.0, atol=1e-12)
    assert ((fss_df["FSS"].dropna() >= 0.0) & (fss_df["FSS"].dropna() <= 1.0)).all()
    assert {1, 3}.issubset(set(fss_df["Window"]))
    assert fss_df["Window"].max() <= 8

    # Ensemble-only checks: Reliability, Rank_Histogram, ROC_Curve
    rel_df = pd.read_csv(casedir / "comparisons" / "Reliability_Diagram" / "Reliability_Diagram_Precipitation_ERA5.csv")
    assert set(rel_df["Model"]) == {"ENS"}
    obs_freq = rel_df["Observed_Frequency"].dropna()
    assert ((obs_freq >= 0.0) & (obs_freq <= 1.0)).all()

    rank_df = pd.read_csv(casedir / "comparisons" / "Rank_Histogram" / "Rank_Histogram_Precipitation_ERA5.csv")
    assert set(rank_df["Model"]) == {"ENS"}
    assert len(rank_df) == 6
    np.testing.assert_allclose(rank_df["Frequency"].sum(), 1.0, atol=1e-12)

    roc_df = pd.read_csv(casedir / "comparisons" / "ROC_Curve" / "ROC_Curve_Precipitation_ERA5.csv")
    assert set(roc_df["Model"]) == {"ENS"}
    auc_vals = roc_df["AUC"].dropna()
    assert ((auc_vals >= 0.0) & (auc_vals <= 1.0)).all()

    # only_drawing regenerates deleted PNGs and ignores missing CSVs gracefully
    for name in _NEW_ITEMS:
        for p in (casedir / "comparisons" / name).glob("*.png"):
            p.unlink()
    only = ComparisonProcessing_only_drawing.__new__(ComparisonProcessing_only_drawing)
    _run_all(only, casedir, sim_nml, ref_nml, opt)
    for name in _NEW_ITEMS:
        pngs = list((casedir / "comparisons" / name).glob("*.png"))
        assert pngs and all(p.stat().st_size > 0 for p in pngs), f"only_drawing missing PNG for {name}"

    import shutil

    import pytest

    shutil.rmtree(casedir / "comparisons" / "Rank_Histogram")
    with pytest.raises(FileNotFoundError, match="Rank_Histogram"):
        only.scenarios_Rank_Histogram_comparison(str(casedir), sim_nml, ref_nml, ["Precipitation"], [], ["RMSE"], opt)


def test_threshold_skill_auto_extends_ladder(tmp_path: Path):
    casedir, sim_nml, ref_nml, _, _ = _make_fixture(tmp_path)

    class _SingleThr(_Harness):
        forecast_threshold = 0.5

    _SingleThr().scenarios_Threshold_Skill_comparison(
        str(casedir), sim_nml, ref_nml, ["Precipitation"], [], ["RMSE"], {"saving_format": "png", "dpi": 60}
    )
    df = pd.read_csv(casedir / "comparisons" / "Threshold_Skill" / "Threshold_Skill_Precipitation_ERA5.csv")
    assert len(df["Threshold"].unique()) >= 3


def test_station_sims_are_skipped(tmp_path: Path):
    casedir, sim_nml, ref_nml, _, _ = _make_fixture(tmp_path)
    sim_nml["Precipitation"]["DET_data_type"] = "stn"
    _Harness().scenarios_Performance_Diagram_comparison(
        str(casedir), sim_nml, ref_nml, ["Precipitation"], [], ["RMSE"], {"saving_format": "png", "dpi": 60}
    )
    df = pd.read_csv(casedir / "comparisons" / "Performance_Diagram" / "Performance_Diagram_Precipitation_ERA5.csv")
    assert "DET" not in set(df["Model"])
    assert set(df["Model"]) == {"ENS", "PERFECT"}


def _gui_comparison_items() -> dict[str, list[str]]:
    import ast

    src_path = Path(__file__).resolve().parents[1] / "src/openbench/gui/pages/page_comparisons.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "COMPARISON_ITEMS" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("COMPARISON_ITEMS not found in page_comparisons.py")


def test_forecast_verification_exports_config_cli_gui(tmp_path: Path):
    for name in _NEW_ITEMS:
        fn = f"make_scenarios_comparison_{name}"
        assert hasattr(viz, fn)
        assert hasattr(comparison_mod, fn)

    fig_nml = build_fig_nml()
    for name in _ALL_FORECAST:
        assert name in fig_nml["Comparison"]

    assert set(_ALL_FORECAST) == FORECAST_COMPARISON_ITEMS
    assert all(name in COMPARISON_OPTIONS for name in _ALL_FORECAST)
    gui_items = _gui_comparison_items()
    assert list(gui_items["Forecast"]) == list(_ALL_FORECAST)
    assert "Lead_Time_Skill" not in gui_items["Plots"]

    ref_dir = tmp_path / "ref"
    sim_dir = tmp_path / "sim"
    ref_dir.mkdir()
    sim_dir.mkdir()
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        json.dumps(
            {
                "project": {
                    "name": "fc_all_check",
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
                "comparison": {"enabled": True, "items": list(_ALL_FORECAST)},
            }
        ),
        encoding="utf-8",
    )
    errors, _ = _config_findings(load_config(cfg_path))
    assert not any("Unknown comparison item" in e for e in errors), errors


def test_empty_csv_returns_empty_list(tmp_path: Path):
    from openbench.visualization import Fig_Forecast_Verification as mod

    empty = tmp_path / "empty.csv"
    empty.write_text("Model,Threshold\n", encoding="utf-8")
    for name in _NEW_ITEMS:
        assert getattr(mod, f"make_scenarios_comparison_{name}")(str(empty), "Precipitation", "ERA5") == []
