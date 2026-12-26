"""Regression tests for all 13 findings (6 P1, 5 P2, 2 P3) fixed in OpenBench 3.4.3."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from types import SimpleNamespace

import click
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
from click.testing import CliRunner

from openbench.cli._project_wizard import choose_project
from openbench.cli._reference_wizard import new_reference
from openbench.cli.main import cli
from openbench.cli.run import _expand_config_paths
from openbench.config.adapter import (
    _apply_reference_override,
    _resolve_root_relative_path,
    build_legacy_namelists,
    reference_data_dir,
)
from openbench.config.loader import load_config
from openbench.core._comparison_common import CommonComparisonMixin
from openbench.core._comparison_forecast import ForecastVerificationComparisonMixin
from openbench.core.evaluation import _load_climatology_for_acc
from openbench.core.metrics import metrics
from openbench.core.statistics.stat_partial_least_squares_regression import stat_partial_least_squares_regression
from openbench.data import forecast as fc
from openbench.data._processing_selection import SelectionMixin
from openbench.data._processing_transforms import ProcessingTransformMixin
from openbench.data.registry.manager import _build_reference
from openbench.runner.local import run_evaluation
from openbench.util.converttype import Convert_Type
from openbench.visualization import (
    Fig_ANOVA,
    Fig_Hellinger_Distance,
    Fig_Partial_Least_Squares_Regression,
    Fig_Three_Cornered_Hat,
)
from openbench.visualization import Fig_Forecast_Verification as fig_fv
from openbench.visualization.only_drawing import ComparisonProcessing_only_drawing


class _ForecastHarness(ForecastVerificationComparisonMixin, CommonComparisonMixin):
    def __init__(self, threshold=0.5):
        self.forecast_threshold = threshold
        self.fss_window = None
        self.time_alignment = "intersection"
        self.unified_mask = True


def _write_case(tmp_path: Path, *, heights: int | None = None):
    o = xr.DataArray(
        np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0]).reshape(2, 2, 2),
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2025-01-01", periods=2), "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    s = o.expand_dims(member=[0, 1])
    if heights:
        s = s.expand_dims(height=np.arange(heights))
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    xr.Dataset({"obs": o}).to_netcdf(data_dir / "Precipitation_ref_Ref_obs.nc")
    xr.Dataset({"sim": s}).to_netcdf(data_dir / "Precipitation_sim_Sim_sim.nc")
    ref_nml = {
        "general": {"Precipitation_ref_source": ["Ref"]},
        "Precipitation": {"Ref_varname": "obs", "Ref_data_type": "grid"},
    }
    sim_nml = {
        "general": {"Precipitation_sim_source": ["Sim"]},
        "Precipitation": {"Sim_varname": "sim", "Sim_data_type": "grid"},
    }
    return str(tmp_path), sim_nml, ref_nml, ["Precipitation"], {}, {}, {"saving_format": "png", "dpi": 40}


def _base_cfg(tmp_path: Path) -> dict:
    return {
        "project": {"name": "Case", "output_dir": str(tmp_path / "out"), "years": [2025, 2025], "num_cores": 2},
        "evaluation": {"variables": ["Precipitation", "Temperature"]},
        "reference": {"Precipitation": "Ref", "Temperature": "Ref"},
        "simulation": {"Sim": {"model": "IFS", "root_dir": str(tmp_path / "sim"), "tim_res": "Day", "grid_res": 0.5}},
    }


def _prepare_rerun(tmp_path: Path, *, with_sim: bool = True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    data = _base_cfg(tmp_path)
    data["project"].update(
        tim_res="Month", grid_res=1.0, years=[2018, 2018], forecast_threshold=0.5, generate_report=False, num_cores=1
    )
    data["evaluation"]["variables"] = ["Precipitation"]
    data.update(
        reference={"data_root": str(tmp_path / "ref"), "Precipitation": "ERA5LAND_LowRes"},
        metrics=["RMSE"],
        scores=[],
        comparison={"enabled": True, "items": ["ROC_Curve"]},
    )
    data["simulation"]["Sim"].update(forecast={"layout": "file_per_init", "lead_hours": 24, "member": "all"})
    p = tmp_path / "rerun.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = load_config(p)
    _, ref, sim = build_legacy_namelists(cfg, comparison_only=True)
    obs = ref["Precipitation"]["ERA5LAND_LowRes_varname"]
    pred = sim["Precipitation"]["Sim_varname"]
    root = tmp_path / "out" / "Case"
    (root / "data").mkdir(parents=True)
    (root / "metrics").mkdir()
    a = xr.DataArray(
        np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0]).reshape(2, 2, 2),
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2018-01-01", periods=2, freq="MS"), "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    a.rename(obs).to_netcdf(root / f"data/Precipitation_ref_ERA5LAND_LowRes_{obs}.nc")
    if with_sim:
        a.expand_dims(member=[0, 1]).rename(pred).to_netcdf(root / f"data/Precipitation_sim_Sim_{pred}.nc")
    (a.isel(time=0, drop=True) * 0).rename("RMSE").to_netcdf(
        root / "metrics/Precipitation_ref_ERA5LAND_LowRes_sim_Sim_RMSE.nc"
    )
    return cfg, root / "comparisons/ROC_Curve/ROC_Curve_Precipitation_ERA5LAND_LowRes.csv"


@pytest.mark.parametrize("name", ["Performance_Diagram", "Threshold_Skill"])
def test_p1_1_contingency_broadcasts_extra_dim(tmp_path: Path, name: str):
    args = _write_case(tmp_path, heights=1)
    getattr(_ForecastHarness(0.5), f"scenarios_{name}_comparison")(*args)
    df = pd.read_csv(tmp_path / "comparisons" / name / f"{name}_Precipitation_Ref.csv")
    row = df[df["Threshold"] == 0.5].iloc[0]
    actual = tuple(row[c] for c in ("Hits", "Misses", "False_Alarms", "Correct_Negatives", "CSI", "HSS"))
    assert actual == (4, 0, 0, 4, 1, 1)


def test_p1_2_monthly_files_with_day_label_not_pruned(tmp_path: Path):
    class Reader(SelectionMixin, ProcessingTransformMixin):
        sim_data_groupby = "Month"
        sim_tim_res = "Day"
        date_range = ["2012-01-15", "2012-02-15"]

    for month, n in ((1, 31), (2, 29)):
        times = pd.date_range(f"2012-{month:02d}-01", periods=n)
        xr.DataArray(np.full(n, float(month)), dims="time", coords={"time": times}, name="q").to_netcdf(
            tmp_path / f"q_2012{month:02d}01.nc"
        )
    r = Reader()
    files = r._find_data_files(str(tmp_path), "q_", 2012, "", varname=["q"])

    def read(paths):
        a = xr.concat([xr.load_dataarray(p) for p in paths], dim="time")
        return r.select_timerange(a, 2012, 2012)

    got = read(files)
    expected = read(sorted(tmp_path.glob("*.nc")))
    assert expected.size == 32
    xr.testing.assert_identical(got, expected)


def test_p1_3_plsr_joint_mask_before_standardization():
    t = np.arange(24.0)
    x, z = np.sin(t), np.cos(t)
    y = 2.0 * x + 0.1 * z
    y[0] = np.nan
    ctx = SimpleNamespace(
        stats_nml={"Partial_Least_Squares_Regression": {"n_jobs": 1, "max_components": 1, "n_splits": 3}}
    )

    def run_multi(ignored: float) -> float:
        xx = x.copy()
        xx[0] = ignored
        arrays = [
            xr.DataArray(a[:, None, None], dims=("time", "lat", "lon"), coords={"time": t, "lat": [0.0], "lon": [0.0]})
            for a in (y, xx, z)
        ]
        return float(stat_partial_least_squares_regression(ctx, *arrays).r_squared.item())

    assert run_multi(0.0) == pytest.approx(run_multi(1000.0))

    y1 = 0.1 * x + np.cos(t)
    y1[0] = np.nan
    ctx1 = SimpleNamespace(
        stats_nml={"Partial_Least_Squares_Regression": {"n_jobs": 1, "max_components": 10, "n_splits": 5}}
    )

    def run_single(ignored: float) -> tuple[float, float, float]:
        xx = x.copy()
        xx[0] = ignored
        arrays = [
            xr.DataArray(a[:, None, None], dims=("time", "lat", "lon"), coords={"time": t, "lat": [0.0], "lon": [0.0]})
            for a in (y1, xx)
        ]
        r = stat_partial_least_squares_regression(ctx1, *arrays)
        return (float(r.p_values.item()), float(r.r_squared.item()), float(r.coefficients.item()))

    assert run_single(0.0) == pytest.approx(run_single(1000.0))


@pytest.mark.parametrize(
    "src,tgt",
    [
        ([0.0, 90.0, 180.0, 270.0, 360.0], [-180.0, -90.0, 0.0, 90.0]),
        ([0.0, 90.0, 180.0, 270.0], [-135.0, -45.0, 45.0, 135.0]),
    ],
)
def test_p1_4_acc_longitude_dedup_and_cyclic_interp(tmp_path: Path, src, tgt):
    def grid(lon):
        return xr.DataArray(
            np.ones((2, len(lon))), dims=("lat", "lon"), coords={"lat": [0.0, 1.0], "lon": lon}, name="Precipitation"
        )

    p = tmp_path / "clim.nc"
    grid(src).to_netcdf(p)
    aligned = _load_climatology_for_acc(str(p), grid(tgt), "Precipitation")
    assert (aligned == 1.0).all()


def test_p1_4_acc_decimal_longitude_label_snap(tmp_path: Path):
    lon = [239.05, 239.15, 239.25]
    tgt = [-120.95, -120.85, -120.75]
    clim = xr.DataArray(
        np.zeros((2, 3)), dims=("lat", "lon"), coords={"lat": [0.0, 1.0], "lon": lon}, name="Precipitation"
    )
    ref = Convert_Type.convert_nc(
        (clim + 1).assign_coords(lon=tgt).expand_dims(time=pd.date_range("2024-01-01", periods=2))
    )
    clim.to_netcdf(tmp_path / "clim.nc")
    c = _load_climatology_for_acc(str(tmp_path / "clim.nc"), ref, "Precipitation")
    acc = metrics().ACC(ref, ref, climatology=c)
    assert acc.shape == (2, 3) and (acc == 1).all()


def test_p1_5_missing_sim_fails_runner_and_cli_comparison_only(tmp_path: Path):
    cfg, csv_path = _prepare_rerun(tmp_path, with_sim=False)
    result = run_evaluation(cfg, comparison_only=True)
    assert result["errors"] and result["status"] != "success" and not csv_path.exists()

    # Two models configured, second model missing preprocessed NC.
    sub = tmp_path / "cli_case"
    sub.mkdir()
    _, csv2 = _prepare_rerun(sub, with_sim=True)
    yaml_path = sub / "rerun.yaml"
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    raw["simulation"]["Sim48"] = {
        **raw["simulation"]["Sim"],
        "forecast": {"layout": "file_per_init", "lead_hours": 48, "member": "all"},
    }
    yaml_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    metric = sub / "out" / "Case" / "metrics" / "Precipitation_ref_ERA5LAND_LowRes_sim_Sim_RMSE.nc"
    metric.with_name(metric.name.replace("_Sim_", "_Sim48_")).write_bytes(metric.read_bytes())

    runner = CliRunner()
    for cmd in (("check",), ("run", "--dry-run"), ("run",)):
        res = runner.invoke(cli, [*cmd, str(yaml_path), "--comparison-only"])
        assert res.exit_code != 0, f"{cmd} unexpectedly succeeded: {res.output}"
    assert not csv2.exists()


def test_p1_6_roc_degenerate_rerun_cleans_stale_csv_and_figs(tmp_path: Path):
    args = _write_case(tmp_path)
    _ForecastHarness(0.5).scenarios_ROC_Curve_comparison(*args)
    csv_path = tmp_path / "comparisons" / "ROC_Curve" / "ROC_Curve_Precipitation_Ref.csv"
    assert csv_path.exists()
    _ForecastHarness(2.0).scenarios_ROC_Curve_comparison(*args)
    assert not csv_path.exists()
    assert not list((tmp_path / "comparisons" / "ROC_Curve").glob("ROC_Curve_Precipitation_Ref*"))

    cfg, rcsv = _prepare_rerun(tmp_path / "runner_case")
    assert run_evaluation(cfg, comparison_only=True)["status"] == "success" and rcsv.exists()
    cfg.project.forecast_threshold = 2.0
    assert run_evaluation(cfg, comparison_only=True)["status"] == "success" and not rcsv.exists()


def test_p2_7_noleap_file_per_init_padded_without_time_coord(tmp_path: Path):
    cftime = pytest.importorskip("cftime")
    for month, day, val in ((2, 28, 280.0), (3, 1, 290.0)):
        ds = xr.Dataset(
            {"t2m": (("step", "lat", "lon"), np.array([[[val]]]))},
            coords={
                "forecast_reference_time": cftime.DatetimeNoLeap(2024, month, day),
                "step": [np.timedelta64(24, "h")],
                "lat": [0.0],
                "lon": [0.0],
            },
        )
        ds.to_netcdf(tmp_path / f"fc_2024{month:02d}{day:02d}00.nc")
    project = SimpleNamespace(years=[2024, 2024], date_range=["2024-03-01", "2024-03-02"])
    opts = {"lead_hours": 24}
    layout, runs = fc.discover_forecast_runs(tmp_path, opts, project)
    da, _, _, valid = fc._extract_variable_series(
        layout, runs, opts, {"varname": "t2m", "varunit": "K"}, "Temperature", project
    )
    assert da is not None
    assert valid == [pd.Timestamp("2024-03-01"), pd.Timestamp("2024-03-02")]


@pytest.mark.parametrize("root_env", ["Reference", ""])
def test_p2_8_cli_expand_config_paths_preserves_ref_root(tmp_path: Path, monkeypatch, root_env: str):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENBENCH_REF_ROOT", root_env)
    station = tmp_path / "Reference" / "Station" / "F"
    station.mkdir(parents=True)
    (station / "list.csv").write_text("ID,lat,lon\nS1,0,0\n", encoding="utf-8")
    if not root_env:
        settings = tmp_path / "home" / ".openbench"
        settings.mkdir(parents=True)
        (settings / "settings.yaml").write_text(
            yaml.safe_dump({"reference_root": str(tmp_path / "Reference")}), encoding="utf-8"
        )
    data = _base_cfg(tmp_path)
    tmpl = "${OPENBENCH_REF_ROOT}/Station/F"
    data["reference"]["overrides"] = {"Ref": {"root_dir": tmpl, "fulllist": f"{tmpl}/list.csv"}}
    p = tmp_path / "case.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = load_config(p)
    ref = _build_reference(
        {
            "name": "Ref",
            "root_dir": tmpl,
            "data_type": "stn",
            "tim_res": "Day",
            "variables": {"Precipitation": {"varname": "p"}},
        }
    )
    _expand_config_paths(cfg)
    out, _ = _apply_reference_override(
        ref, ref.variables["Precipitation"], "Precipitation", cfg.reference.overrides["Ref"]
    )
    assert Path(_resolve_root_relative_path(out.fulllist, out.root_dir)).resolve() == (station / "list.csv").resolve()


def test_p2_8_empty_env_without_persisted_root_keeps_token(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "empty_home"))
    monkeypatch.setenv("OPENBENCH_REF_ROOT", "")
    tmpl = "${OPENBENCH_REF_ROOT}/Station/F"
    ref = _build_reference({"name": "Ref", "root_dir": tmpl, "data_type": "stn", "tim_res": "Day"})
    cfg = SimpleNamespace(reference=SimpleNamespace(data_root=None))
    assert reference_data_dir(cfg, ref, None, None) == (tmpl, tmpl)


def test_p2_9_new_reference_profile_resolves_dotdot_outside_ref_root(tmp_path: Path, monkeypatch):
    root = tmp_path / "Reference" / "Station" / "Water" / "Runoff" / "Demo"
    root.mkdir(parents=True)
    xr.Dataset({"q": ("time", [1.0, 2.0])}, coords={"time": pd.date_range("2020-01-01", periods=2)}).to_netcdf(
        root / "s1.nc"
    )
    other = tmp_path / "external.csv"
    other.write_text("ID,lat,lon\nS1,0,0\n", encoding="utf-8")
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path / "Reference"))
    result = {}

    @click.command()
    def run_cmd():
        result.update(new_reference(lambda _: None, profile=True))

    text = f"Demo\n{root}\nstn\nDay\n{os.path.relpath(other, root)}\nTotal_Runoff\nq\nmm day-1\nyes\n"
    res = CliRunner().invoke(run_cmd, input=text)
    assert res.exit_code == 0, res.output
    assert result["fulllist"] == str(other.resolve())


def test_p2_10_project_wizard_clears_draft_on_switching_yaml(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for i in (1, 2):
        data = _base_cfg(tmp_path)
        data["project"]["years"] = [2020 + i, 2020 + i]
        data["simulation"][f"Model{i}"] = data["simulation"].pop("Sim")
        (tmp_path / f"{i}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    out = {}

    @click.command()
    def run_cmd():
        cfg, mode = choose_project(run=True)
        out.update(mode=mode, cores=cfg.project.num_cores, variables=cfg.evaluation.variables, years=cfg.project.years)

    res = CliRunner().invoke(run_cmd, input="1\n2\nforce\n9\nback\nback\nback\nback\n2\n\n\n\nyes\n")
    assert res.exit_code == 0, res.output
    assert out == {"mode": "normal", "cores": 2, "variables": ["Precipitation", "Temperature"], "years": [2022, 2022]}


def test_p2_11_roc_preserves_leading_zero_model_labels(tmp_path: Path, monkeypatch):
    labels = []
    monkeypatch.setattr(
        fig_fv, "save_figure", lambda f, *a, **kw: labels.extend(f.axes[0].get_legend_handles_labels()[1])
    )
    path = tmp_path / "roc.csv"
    path.write_text(
        "Model,Threshold,Threshold_Tag,POD,POFD,AUC\n01,0.5,thr0p5,1,0,1\n1,0.5,thr0p5,0,1,0\n", encoding="utf-8"
    )
    fig_fv.make_scenarios_comparison_ROC_Curve(str(path), "Precipitation", "Ref")
    assert {"01 (AUC=1.000)", "1 (AUC=0.000)"}.issubset(labels)


def test_p3_12_only_drawing_rank_mismatch_reports_dimensions(tmp_path: Path, caplog):
    args = _write_case(tmp_path, heights=2)
    drawer = ComparisonProcessing_only_drawing(
        {
            "general": {
                "time_alignment": "intersection",
                "compare_grid_res": 1.0,
                "compare_tim_res": "Day",
                "basedir": str(tmp_path.parent),
                "basename": tmp_path.name,
                "forecast_threshold": 0.5,
            }
        },
        [],
        [],
    )
    with caplog.at_level(logging.WARNING):
        drawer.scenarios_Rank_Histogram_comparison(*args)
    assert "incompatible dimensions" in caplog.text
    assert "partial-missing ensemble samples" not in caplog.text


@pytest.mark.parametrize(
    "mod",
    [Fig_ANOVA, Fig_Hellinger_Distance, Fig_Partial_Least_Squares_Regression, Fig_Three_Cornered_Hat],
)
def test_p3_13_stat_colorbar_small_ticks_and_reversed_bounds(mod):
    ticks, _, _ = mod.get_index(0.001, 0.005, "coolwarm")
    assert np.all(np.diff(ticks) > 0)
    assert np.all((np.asarray(ticks) >= 0.001) & (np.asarray(ticks) <= 0.005))

    rev_ticks, _, _ = mod.get_index(1.0, 0.0, "coolwarm")
    assert np.all(np.diff(rev_ticks) > 0)
    assert np.all((np.asarray(rev_ticks) >= 0.0) & (np.asarray(rev_ticks) <= 1.0))
