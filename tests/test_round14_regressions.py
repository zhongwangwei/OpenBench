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

import openbench.core.comparison  # noqa: F401 - load production renderer dispatch explicitly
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
from openbench.core._comparison_forecast import ForecastVerificationComparisonMixin, _align_forecast_pair, _load_pair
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
    out: dict[str, object] = {}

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

    lo, hi = 0.0010001, 0.0099999
    tight_ticks, _, _ = mod.get_index(lo, hi, "coolwarm")
    assert min(tight_ticks) >= lo and max(tight_ticks) <= hi, tight_ticks


def test_recheck_cleanup_literal_dir_and_neighbors(tmp_path: Path):
    from openbench.core._comparison_forecast import _emit

    wanted = tmp_path / "case[1]" / "ROC_Curve_Precipitation_Ref.csv"
    other = tmp_path / "case1" / wanted.name
    for path in (wanted, other):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("one", encoding="utf-8")
    _emit("ROC_Curve", str(wanted.parent), "Precipitation", "Ref", [], {})
    assert not wanted.exists() and other.exists()

    stem = "ROC_Curve_Precipitation_Ref"
    neighbors = tmp_path / "neighbors"
    neighbors.mkdir()
    keep_suffixes = [".v2.csv", ".notes.txt", "_thrAlt.csv"]
    for suffix in [*keep_suffixes, ".csv", "_thr0p5.png", "_thr1p2eneg05.png"]:
        (neighbors / (stem + suffix)).write_text("one", encoding="utf-8")
    _emit("ROC_Curve", str(neighbors), "Precipitation", "Ref", [], {})
    for suffix in keep_suffixes:
        assert (neighbors / (stem + suffix)).exists()
    for suffix in (".csv", "_thr0p5.png", "_thr1p2eneg05.png"):
        assert not (neighbors / (stem + suffix)).exists()


def test_recheck_no_stale_performance_image(tmp_path: Path):
    args = _write_case(tmp_path)
    _ForecastHarness(0.5).scenarios_Performance_Diagram_comparison(*args)
    path = tmp_path / "comparisons/Performance_Diagram/Performance_Diagram_Precipitation_Ref.png"
    assert path.exists()
    _ForecastHarness(2.0).scenarios_Performance_Diagram_comparison(*args)
    rows = pd.read_csv(path.with_suffix(".csv"))
    assert rows["Threshold"].tolist() == [2.0] and rows[["POD", "SR"]].isna().all().all()
    assert not path.exists()


def _malformed_forecast_sim(tmp_path: Path):
    cfg, csv_path = _prepare_rerun(tmp_path)
    assert run_evaluation(cfg, comparison_only=True)["status"] == "success" and csv_path.exists()
    sim_path = next((tmp_path / "out/Case/data").glob("*_sim_Sim_*.nc"))
    with xr.open_dataset(sim_path) as ds:
        var = next(iter(ds.data_vars.values())).load()
    xr.Dataset({"wrong1": var, "wrong2": var}).to_netcdf(sim_path)
    return cfg, csv_path


def test_recheck_wrong_forecast_var_runner_and_cli(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "test-home"))
    monkeypatch.delenv("OPENBENCH_REF_ROOT", raising=False)
    cfg, csv_path = _malformed_forecast_sim(tmp_path)
    result = run_evaluation(cfg, comparison_only=True)
    assert result["status"] != "success" and result["errors"] and csv_path.exists()

    yaml_path = tmp_path / "rerun.yaml"
    runner = CliRunner()
    for cmd in (["check"], ["run", "--dry-run"], ["run"]):
        res = runner.invoke(cli, [*cmd, str(yaml_path), "--comparison-only"])
        assert res.exit_code != 0, f"{cmd} unexpectedly succeeded: {res.output}"
    assert csv_path.exists()


def test_recheck_forecast_load_error_preserves_prior_csv(tmp_path: Path):
    args = _write_case(tmp_path)
    _ForecastHarness(0.5).scenarios_ROC_Curve_comparison(*args)
    csv_path = tmp_path / "comparisons/ROC_Curve/ROC_Curve_Precipitation_Ref.csv"
    before = csv_path.read_bytes()
    sim_path = tmp_path / "data/Precipitation_sim_Sim_sim.nc"
    with xr.open_dataset(sim_path) as ds:
        var = next(iter(ds.data_vars.values())).load()
    xr.Dataset({"wrong1": var, "wrong2": var}).to_netcdf(sim_path)
    with pytest.raises(RuntimeError, match="failed to load preprocessed inputs"):
        _ForecastHarness(0.5).scenarios_ROC_Curve_comparison(*args)
    assert csv_path.exists() and csv_path.read_bytes() == before


@pytest.fixture
def offline_map(monkeypatch):
    # Exercise the real redraw without fetching optional Natural Earth layers.
    from openbench.visualization import Fig_Basic_Plot

    monkeypatch.setattr(Fig_Basic_Plot, "add_map_features", lambda *a, **kw: None)


def test_recheck_only_drawing_redraw_without_data_dir(tmp_path: Path, monkeypatch, offline_map):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "test-home"))
    monkeypatch.delenv("OPENBENCH_REF_ROOT", raising=False)
    cfg, csv_path = _prepare_rerun(tmp_path)
    assert run_evaluation(cfg, comparison_only=True)["status"] == "success" and csv_path.exists()
    root = tmp_path / "out/Case"
    (root / "data").rename(root / "data_offline")
    _, ref, sim = build_legacy_namelists(cfg, comparison_only=True)
    drawer = ComparisonProcessing_only_drawing.__new__(ComparisonProcessing_only_drawing)
    drawer.scenarios_ROC_Curve_comparison(
        str(root), sim, ref, ["Precipitation"], {}, {}, {"saving_format": "png", "dpi": 40}
    )
    assert list(csv_path.parent.glob("*.png"))
    cfg.project.only_drawing = True
    result = run_evaluation(cfg)
    assert result["status"] == "success", result["errors"]


@pytest.mark.parametrize(
    "src,tgt,vals,expected",
    [
        ([0.0, 90.0, 180.0, 270.0, 360.0], [45.0, 135.0, 225.0, 315.0], None, [1.0, 1.0, 1.0, 1.0]),
        ([-180.0, -90.0, 0.0, 90.0, 180.0], [-135.0, -45.0, 45.0, 135.0], None, [1.0, 1.0, 1.0, 1.0]),
        ([270.0, 180.0, 90.0, 0.0], [45.0, 135.0, 225.0, 315.0], None, [1.0, 1.0, 1.0, 1.0]),
        (
            [170.0, 175.0, 180.0, 185.0, 190.0],
            [-175.0, -90.0, 0.0, 90.0, 175.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [4.0, np.nan, np.nan, np.nan, 2.0],
        ),
        ([100.0, 100.001, 100.002], [100.0009, 100.0019, 100.0029], [1.0, 2.0, 3.0], [1.9, 2.9, np.nan]),
        ([175.0, 185.0], [0.0, 180.0], [1.0, 3.0], [np.nan, 2.0]),
    ],
)
def test_recheck_acc_longitude_edge_cases(tmp_path: Path, src, tgt, vals, expected):
    def grid(lons, values):
        return xr.DataArray(
            np.tile(values, (2, 1)), dims=("lat", "lon"), coords={"lat": [0.0, 1.0], "lon": lons}, name="Precipitation"
        )

    p = tmp_path / "clim.nc"
    grid(src, np.ones(len(src)) if vals is None else vals).to_netcdf(p)
    aligned = _load_climatology_for_acc(str(p), grid(tgt, np.ones(len(tgt))), "Precipitation").values[0]
    np.testing.assert_allclose(aligned, expected, atol=0.02)


def test_recheck_plsr_excluded_timestamp_does_not_change_cv():
    x = np.random.default_rng(10).normal(size=(12, 4)).T
    y = x[0] + 0.1 * x[1]
    y[0] = np.nan
    ctx = SimpleNamespace(
        stats_nml={"Partial_Least_Squares_Regression": {"n_jobs": 1, "n_splits": 3, "max_components": 4}}
    )

    def fit(start: int):
        arrays = [
            xr.DataArray(
                a[start:, None, None],
                dims=("time", "lat", "lon"),
                coords={"time": np.arange(12)[start:], "lat": [0.0], "lon": [0.0]},
            )
            for a in (y, *x)
        ]
        result = stat_partial_least_squares_regression(ctx, *arrays)
        return result.best_n_components.item(), result.r_squared.item(), result.p_values.values.ravel()[3]

    assert fit(0) == pytest.approx(fit(1))


def test_recheck_preflight_preserves_empty_root_and_windows_env(tmp_path: Path, monkeypatch):
    import ntpath
    from importlib import import_module

    from openbench.cli.check import reference_data_findings
    from openbench.cli.run import _expand_path_value

    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "empty-home"))
    monkeypatch.setenv("OPENBENCH_REF_ROOT", "")
    root = _expand_path_value("${OPENBENCH_REF_ROOT}/Station/F")
    errors, _warnings, _info = reference_data_findings(SimpleNamespace(data_type="stn"), None, root, root)
    assert errors and "unresolved environment variable" in errors[0]

    run_module = import_module("openbench.cli.run")
    settings = import_module("openbench.config.user_settings")
    monkeypatch.setenv("OBROOT", r"C:\Data")
    win = SimpleNamespace(path=ntpath, environ=os.environ)
    monkeypatch.setattr(run_module, "os", win)
    monkeypatch.setattr(settings, "os", win)
    assert run_module._expand_path_value(r"%OBROOT%\results") == r"C:\Data\results"


def test_recheck_monthly_mixed_date_tokens(tmp_path: Path):
    class Reader(SelectionMixin, ProcessingTransformMixin):
        sim_data_groupby = "Month"
        sim_tim_res = "Day"
        date_range = ["2012-08-15", "2012-09-15"]

    for month, n, stamp in [(8, 31, "20120101_201208"), (9, 30, "20120801_201209")]:
        times = pd.date_range(f"2012-{month:02d}-01", periods=n)
        xr.DataArray(np.full(n, float(month)), dims="time", coords={"time": times}, name="q").to_netcdf(
            tmp_path / f"q_{stamp}.nc"
        )
    r = Reader()

    def summary(paths):
        a = xr.concat([xr.load_dataarray(path) for path in paths], dim="time")
        v = r.select_timerange(a, 2012, 2012)
        return v.size, v.mean().item()

    full = summary(sorted(tmp_path.glob("*.nc")))
    assert full == (32, 8.46875)
    assert summary(r._find_data_files(str(tmp_path), "q_", 2012, "", varname=["q"])) == full


def test_followup_preserve_both_reference_plots(tmp_path: Path):
    case_dir, sim, ref, *rest = _write_case(tmp_path)
    other = "Ref_thr0p5"
    ref["general"]["Precipitation_ref_source"] = [other, "Ref"]
    ref["Precipitation"].update({other + "_varname": "obs", other + "_data_type": "grid"})
    src = tmp_path / "data/Precipitation_ref_Ref_obs.nc"
    src.with_name(src.name.replace("_Ref_", "_" + other + "_")).write_bytes(src.read_bytes())
    _ForecastHarness(0.5).scenarios_Performance_Diagram_comparison(case_dir, sim, ref, *rest)
    folder = tmp_path / "comparisons/Performance_Diagram"
    assert sorted(p.stem for p in folder.glob("*.png")) == sorted(p.stem for p in folder.glob("*.csv"))
    assert len(list(folder.glob("*.csv"))) == 2


def test_followup_valid_time_alias_matches_time(tmp_path: Path):
    args = _write_case(tmp_path)
    sim = next((tmp_path / "data").glob("*_sim_Sim_*.nc"))
    xr.load_dataset(sim).rename({"time": "valid_time"}).to_netcdf(sim)
    _ForecastHarness(0.5).scenarios_Performance_Diagram_comparison(*args)
    row = pd.read_csv(tmp_path / "comparisons/Performance_Diagram/Performance_Diagram_Precipitation_Ref.csv").iloc[0]
    counts = sum(int(row[k]) for k in ("Hits", "Misses", "False_Alarms", "Correct_Negatives"))
    assert (counts, float(row.CSI), float(row.HSS)) == (8, 1.0, 1.0)


def test_followup_non_overlapping_inputs_fail_and_keep_prior_csv(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENBENCH_REF_ROOT", raising=False)
    cfg, csv_path = _prepare_rerun(tmp_path)
    assert run_evaluation(cfg, comparison_only=True)["status"] == "success" and csv_path.exists()
    prior = csv_path.read_bytes()
    sim = next((tmp_path / "out/Case/data").glob("*_sim_Sim_*.nc"))
    xr.load_dataset(sim).assign_coords(time=pd.date_range("2019-01-01", periods=2, freq="MS")).to_netcdf(sim)
    codes = [
        CliRunner().invoke(cli, [*cmd, str(tmp_path / "rerun.yaml"), "--comparison-only"]).exit_code
        for cmd in (["check"], ["run", "--dry-run"], ["run"])
    ]
    result = run_evaluation(cfg, comparison_only=True)
    assert all(codes)
    assert result["status"] != "success" and result["errors"]
    assert csv_path.exists() and csv_path.read_bytes() == prior


def test_followup_only_drawing_per_pair_without_data_dir(tmp_path: Path, monkeypatch, offline_map):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENBENCH_REF_ROOT", raising=False)
    cfg, csv_path = _prepare_rerun(tmp_path)
    cfg.project.time_alignment = "per_pair"
    cfg.project.unified_mask = True
    root = tmp_path / "out/Case"
    ref = next((root / "data").glob("*_ref_*.nc"))
    ref.with_name(ref.name.replace("_LowRes_", "_LowRes_Sim_")).write_bytes(ref.read_bytes())
    assert run_evaluation(cfg, comparison_only=True)["status"] == "success" and csv_path.exists()
    (root / "data").rename(root / "offline")
    cfg.project.only_drawing = True
    result = run_evaluation(cfg)
    assert result["status"] == "success", result["errors"]


def test_followup_invalid_auc_fails_redraw(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENBENCH_REF_ROOT", raising=False)
    cfg, csv_path = _prepare_rerun(tmp_path)
    assert run_evaluation(cfg, comparison_only=True)["status"] == "success" and csv_path.exists()
    data = pd.read_csv(csv_path)
    assert data.AUC.notna().any()
    data["AUC"] = "invalid"
    data.to_csv(csv_path, index=False)
    cfg.project.only_drawing = True
    result = run_evaluation(cfg)
    assert result["status"] != "success" and result["errors"]


@pytest.mark.parametrize(
    "src,tgt,values,expected,atol",
    [
        (
            [-180.0, -90.0, 0.0, 90.0],
            [-180.0, -90.0, 0.0, 90.0],
            [np.nan, 1.0, 2.0, 3.0],
            [np.nan, 1.0, 2.0, 3.0],
            1e-6,
        ),
        (
            np.asarray([100.3, 100.4, 100.5], dtype=np.float32),
            [100.3, 100.4, 100.5],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            1e-4,
        ),
        (
            np.asarray([239.1, 239.2, 239.3], dtype=np.float32),
            np.asarray([-120.9, -120.8, -120.7], dtype=np.float32),
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            1e-4,
        ),
        ([0.0, 90.0, 180.0], [0.0, 90.0, 270.0], [0.0, 1.0, 2.0], [0.0, 1.0, np.nan], 1e-6),
    ],
)
def test_followup_acc_exact_reindex_float32_and_half_globe(tmp_path: Path, src, tgt, values, expected, atol):
    def field(lon):
        return xr.DataArray(
            np.tile(values, (2, 1)), dims=("lat", "lon"), coords={"lat": [0.0, 1.0], "lon": lon}, name="Precipitation"
        )

    p = tmp_path / "clim.nc"
    field(src).to_netcdf(p)
    got = _load_climatology_for_acc(str(p), field(tgt), "Precipitation").values[0]
    np.testing.assert_allclose(got, expected, atol=atol, equal_nan=True)


def test_followup_plsr_cv_scales_inside_training_folds():
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.model_selection import TimeSeriesSplit, cross_val_score

    rng = np.random.default_rng(2)
    x = rng.normal(size=(24, 3))
    y = x[:, 0] + 0.2 * x[:, 1] + 0.1 * rng.normal(size=24)
    x[18:, 2] *= 100
    ctx = SimpleNamespace(
        stats_nml={"Partial_Least_Squares_Regression": {"n_jobs": 1, "n_splits": 3, "max_components": 3}}
    )
    arrays = [
        xr.DataArray(
            v[:, None, None], dims=("time", "lat", "lon"), coords={"time": np.arange(24), "lat": [0.0], "lon": [0.0]}
        )
        for v in (y, *x.T)
    ]
    got = stat_partial_least_squares_regression(ctx, *arrays).best_n_components.item()
    scores = [
        cross_val_score(PLSRegression(n_components=n, scale=True), x, y, cv=TimeSeriesSplit(n_splits=3)).mean()
        for n in (1, 2, 3)
    ]
    assert got == int(np.argmax(scores)) + 1


def test_r4_grid_and_station_reference_in_same_run(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENBENCH_REF_ROOT", raising=False)
    _, csv_path = _prepare_rerun(tmp_path)
    raw = yaml.safe_load((tmp_path / "rerun.yaml").read_text(encoding="utf-8"))
    station = "OpenBench_Precipitation_Daily"
    raw["reference"]["Precipitation"] = ["ERA5LAND_LowRes", station]
    mixed = tmp_path / "mixed.yaml"
    mixed.write_text(yaml.safe_dump(raw), encoding="utf-8")
    stn_csv = tmp_path / "out/Case/metrics" / f"Precipitation_stn_{station}_Sim_evaluations.csv"
    stn_csv.write_text("ID,lon,lat,RMSE\nS1,0,0,1\n", encoding="utf-8")
    result = run_evaluation(load_config(mixed), comparison_only=True)
    assert result["status"] == "success" and csv_path.exists(), result["errors"]


@pytest.mark.parametrize("mode", ["scalar_init", "numeric_days", "both_valid_time", "aux_xy", "aux_2d", "aux_alias"])
def test_r4_forecast_coord_aliases_preserve_sample_count(tmp_path: Path, mode: str):
    args = _write_case(tmp_path)
    sim = next((tmp_path / "data").glob("*_sim_Sim_*.nc"))
    ref = next((tmp_path / "data").glob("*_ref_Ref_*.nc"))
    ds = xr.load_dataset(sim).rename({"time": "valid_time"})
    if mode == "both_valid_time":
        xr.load_dataset(ref).rename({"time": "valid_time"}).to_netcdf(ref)
        ds = ds.assign_coords(time=np.datetime64("2024-12-31T00:00:00"))
    elif mode.startswith("aux_"):
        obs = xr.load_dataset(ref).rename({"lat": "y", "lon": "x"})
        ds = xr.load_dataset(sim).rename({"lat": "y", "lon": "x"})
        if mode == "aux_2d":
            ds = ds.assign_coords(
                lat=(("y", "x"), [[0.0, 0.0], [1.0, 1.0]]), lon=(("y", "x"), [[0.0, 1.0], [0.0, 1.0]])
            )
        elif mode == "aux_alias":
            ds = ds.assign_coords(lat=("y", [30.0, 31.0]), lon=("x", [50.0, 51.0]))
            obs = obs.assign_coords(latitude=("y", [30.0, 31.0]), longitude=("x", [50.0, 51.0]))
        else:
            ds = ds.assign_coords(lat=("y", [0.0, 1.0]), lon=("x", [0.0, 1.0]))
        obs.to_netcdf(ref)
    elif mode == "scalar_init":
        ds = ds.assign_coords(time=np.datetime64("2024-12-31T00:00:00"))
    else:
        days = np.array([20250101.0, 20250102.0], dtype=np.float64)
        ds = ds.assign_coords(valid_time=days)
        xr.load_dataset(ref).assign_coords(time=days).to_netcdf(ref)
    ds.to_netcdf(sim)
    _ForecastHarness(0.5).scenarios_Performance_Diagram_comparison(*args)
    row = pd.read_csv(tmp_path / "comparisons/Performance_Diagram/Performance_Diagram_Precipitation_Ref.csv").iloc[0]
    n = sum(int(row[k]) for k in ("Hits", "Misses", "False_Alarms", "Correct_Negatives"))
    assert (n, float(row.CSI), float(row.HSS)) == (8, 1.0, 1.0)


def test_r4_preflight_and_runner_align_float32_float64_lats(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENBENCH_REF_ROOT", raising=False)
    cfg, csv_path = _prepare_rerun(tmp_path)
    data = tmp_path / "out/Case/data"
    for path, dtype in ((next(data.glob("*_sim_Sim_*.nc")), np.float32), (next(data.glob("*_ref_*.nc")), np.float64)):
        xr.load_dataset(path).assign_coords(lat=np.array([0.1, 0.2], dtype=dtype)).to_netcdf(path)
    res = run_evaluation(cfg, comparison_only=True)
    assert res["status"] == "success" and csv_path.exists(), res["errors"]


@pytest.mark.parametrize("dim", ["lat", "lon"])
def test_r4_acc_partial_interpolation_preserves_exact_hits(tmp_path: Path, dim: str):
    def field(points, vals):
        other = "lat" if dim == "lon" else "lon"
        return xr.DataArray(
            np.tile(vals, (2, 1)), dims=(other, dim), coords={other: [0.0, 1.0], dim: points}, name="Precipitation"
        )

    p = tmp_path / "clim.nc"
    field([0.0, 1.0, 2.0], [np.nan, 1.0, 2.0]).to_netcdf(p)
    got = _load_climatology_for_acc(str(p), field([0.0, 0.5, 1.0, 1.5, 2.0], np.ones(5)), "Precipitation")
    np.testing.assert_allclose(got.values[0], [np.nan, np.nan, 1.0, 1.5, 2.0], equal_nan=True)


def test_r4_acc_float32_longitude_round_trip(tmp_path: Path):
    def field(points, vals):
        return xr.DataArray(
            np.tile(vals, (2, 1)),
            dims=("lat", "lon"),
            coords={"lat": [0.0, 1.0], "lon": np.asarray(points, dtype=np.float32)},
            name="Precipitation",
        )

    p = tmp_path / "clim.nc"
    field([300.001, 300.002, 300.003], [np.nan, 2.0, 3.0]).to_netcdf(p)
    got = _load_climatology_for_acc(str(p), field([-59.999, -59.998, -59.997], np.ones(3)), "Precipitation")
    np.testing.assert_allclose(got.values[0], [np.nan, 2.0, 3.0], equal_nan=True)


@pytest.mark.parametrize(
    "name",
    ["Performance_Diagram", "Threshold_Skill", "FSS_Scale", "Reliability_Diagram", "Rank_Histogram", "ROC_Curve"],
)
def test_disjoint_masks_preserve_previous_outputs(tmp_path: Path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENBENCH_REF_ROOT", raising=False)
    cfg, roc_csv = _prepare_rerun(tmp_path)
    cfg.comparison.items = [name]
    csv_path = roc_csv.parent.parent / name / f"{name}_Precipitation_ERA5LAND_LowRes.csv"
    assert run_evaluation(cfg, comparison_only=True)["status"] == "success" and csv_path.exists()
    prior = {p: p.read_bytes() for p in csv_path.parent.iterdir() if p.is_file()}
    data = tmp_path / "out/Case/data"
    for side, missing in (("sim", 0), ("ref", 1)):
        path = next(data.glob(f"*_{side}_*.nc"))
        ds = xr.load_dataset(path)
        ds.where(ds.lat != missing).to_netcdf(path)
    res = run_evaluation(cfg, comparison_only=True)
    assert res["status"] != "success" and "no paired finite samples" in str(res["errors"])
    # Direct comparison calls bypass runner preflight and must protect the same files.
    _, ref_nml, sim_nml = build_legacy_namelists(cfg, comparison_only=True)
    compare = getattr(_ForecastHarness(), f"scenarios_{name}_comparison")
    with pytest.raises(RuntimeError, match="no paired finite samples"):
        compare(str(data.parent), sim_nml, ref_nml, ["Precipitation"], {}, {}, {"dpi": 40})
    assert {p: p.read_bytes() for p in csv_path.parent.iterdir() if p.is_file()} == prior


def test_regular_latitudes_preserve_all_rows_and_partial_overlap():
    lat = np.arange(-89.95, 90.0, 0.1)
    sim = xr.DataArray(np.arange(lat.size), dims="lat", coords={"lat": lat})
    obs = sim.assign_coords(lat=lat.round(2))
    for expected in (obs, obs.isel(lat=slice(10, 90))):
        s, o = _align_forecast_pair(sim.isel(lat=slice(None, None, -1)), expected)
        xr.testing.assert_equal(s, expected.isel(lat=slice(None, None, -1)))
        xr.testing.assert_equal(s, o)


def test_float_steps_match_integer_grid_labels():
    lat = np.arange(35, 50, 0.1)
    sim = xr.DataArray(lat, coords={"lat": lat})
    obs = xr.DataArray(np.arange(35, 50), coords={"lat": np.arange(35, 50)})
    for left, right in ((sim, obs), (obs, sim)):
        a, b = _align_forecast_pair(left, right)
        assert a.sizes["lat"] == b.sizes["lat"] == 15
        np.testing.assert_allclose(a.values, b.values)


def test_curvilinear_grid_requires_matching_coordinates():
    obs = xr.DataArray(np.ones((2, 2, 2)), dims=("time", "y", "x"))
    sim = obs.assign_coords(lat=(("y", "x"), [[0.0, 0.1], [1.0, 1.2]]), lon=(("y", "x"), [[0.0, 1.0], [0.1, 1.2]]))
    s, o = _align_forecast_pair(sim, sim)
    assert s.size == o.size == 8
    for incompatible in (obs, sim.assign_coords(lat=sim.lat + 0.5)):
        with pytest.raises(ValueError, match="spatial"):
            _align_forecast_pair(sim, incompatible)


@pytest.mark.parametrize("threshold", [0.5, 0.7])
def test_forecast_threshold_matches_grid_evaluation(tmp_path, threshold):
    args = _write_case(tmp_path)
    obs = xr.DataArray([threshold, 0.0], dims="time").expand_dims(lat=[0.0], lon=[1.0])
    sim = obs - 1e-10
    for side, field, var in (("sim", sim, "sim"), ("ref", obs, "obs")):
        field.rename(var).to_netcdf(next((tmp_path / "data").glob(f"*_{side}_*.nc")))
    score = metrics().CSI(Convert_Type.convert_nc(sim), Convert_Type.convert_nc(obs), threshold=threshold)
    _ForecastHarness(threshold).scenarios_Performance_Diagram_comparison(*args)
    row = pd.read_csv(tmp_path / "comparisons/Performance_Diagram/Performance_Diagram_Precipitation_Ref.csv").iloc[0]
    assert row.CSI == score.item() == 1.0


@pytest.mark.parametrize("thresholds,windows", [([], [1, 3]), ([0.0, 0.1], ())])
def test_extra_fss_uses_primary_defaults_for_empty_options(tmp_path, monkeypatch, thresholds, windows):
    from openbench.core.evaluation import Evaluation_grid

    runner = Evaluation_grid(dict(casedir=str(tmp_path), forecast_threshold=thresholds, fss_window=windows), {})
    field = xr.DataArray(np.ones((2, 3, 3)), dims=("time", "lat", "lon"))
    saved = []
    monkeypatch.setattr(runner, "_save_metric_array", lambda metric, data, suffix: saved.append(suffix))
    runner._save_extra_threshold_window_metrics("FSS", field, field)
    assert saved == ["_thr0p1_w3"]


def test_r4_rank_singleton_height(tmp_path: Path):
    sub = tmp_path / "rank_case"
    cfg2, rcsv = _prepare_rerun(sub)
    cfg2.comparison.items = ["Rank_Histogram"]
    rank_csv = rcsv.parent.parent / "Rank_Histogram/Rank_Histogram_Precipitation_ERA5LAND_LowRes.csv"
    assert run_evaluation(cfg2, comparison_only=True)["status"] == "success" and rank_csv.exists()
    before_sum = pd.read_csv(rank_csv).Count.sum()
    sim_path = next((sub / "out/Case/data").glob("*_sim_Sim_*.nc"))
    xr.load_dataset(sim_path).expand_dims(height=[2.0]).to_netcdf(sim_path)
    res2 = run_evaluation(cfg2, comparison_only=True)
    assert res2["status"] == "success" and pd.read_csv(rank_csv).Count.sum() == before_sum


def test_r4_plsr_time_order_and_impossible_cv_split():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(24, 3))
    y = x[:, 0] + 0.2 * x[:, 1] + 0.1 * rng.normal(size=24)
    x[18:, 2] *= 100
    arrays = [
        xr.DataArray(
            v[:, None, None],
            dims=("time", "lat", "lon"),
            coords={"time": pd.date_range("2018-01-01", periods=24), "lat": [0.0], "lon": [0.0]},
        )
        for v in (y, *x.T)
    ]
    ctx = SimpleNamespace(
        stats_nml={"Partial_Least_Squares_Regression": {"n_jobs": 1, "max_components": 3, "n_splits": 3}}
    )
    asc = stat_partial_least_squares_regression(ctx, *arrays).best_n_components.item()
    desc = stat_partial_least_squares_regression(
        ctx, *[a.isel(time=slice(None, None, -1)) for a in arrays]
    ).best_n_components.item()
    assert asc == desc

    short = xr.DataArray(
        np.arange(5.0)[:, None, None],
        dims=("time", "lat", "lon"),
        coords={"time": np.arange(5), "lat": [0.0], "lon": [0.0]},
    )
    bad_ctx = SimpleNamespace(
        stats_nml={"Partial_Least_Squares_Regression": {"n_jobs": 1, "max_components": 1, "n_splits": 5}}
    )
    with pytest.raises(ValueError):
        stat_partial_least_squares_regression(bad_ctx, 2 * short + 1, short)


def test_r4_windows_percent_ref_root_and_inf_auc(tmp_path: Path, monkeypatch):
    import ntpath

    from openbench.config import user_settings

    monkeypatch.setenv("OPENBENCH_REF_ROOT", "")
    monkeypatch.setattr(user_settings, "os", SimpleNamespace(path=ntpath, environ=os.environ))
    assert (
        user_settings.expand_path_with_ref_root(r"%OPENBENCH_REF_ROOT%\Grid", ref_root=r"D:\saved") == r"D:\saved\Grid"
    )

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("Model,Threshold,Threshold_Tag,POFD,POD,AUC\nSim,0.5,thr0p5,0,1,inf\n", encoding="utf-8")
    with pytest.raises(ValueError):
        fig_fv.make_scenarios_comparison_ROC_Curve(str(bad_csv), "Precipitation", "Ref", {"dpi": 40})


def test_r6_fine_grid_float64_roundoff_preserves_all_cells(tmp_path: Path):
    cfg, roc = _prepare_rerun(tmp_path)
    cfg.comparison.items = ["Performance_Diagram"]
    csv = roc.parent.parent / "Performance_Diagram/Performance_Diagram_Precipitation_ERA5LAND_LowRes.csv"
    lon = np.arange(-179.995, 180.0, 0.01)
    for kind in ("sim", "ref"):
        path = next((tmp_path / "out/Case/data").glob(f"*_{kind}_*.nc"))
        ds = xr.load_dataset(path)
        cur_lon = lon.round(3) if kind == "ref" else lon
        ds = ds.isel(lon=np.arange(36000) % 2).assign_coords(lon=cur_lon)
        if kind == "sim":
            ds = ds.where(ds.lon < 0, 1 - ds)
        ds.to_netcdf(path)
    result = run_evaluation(cfg, comparison_only=True)
    assert result["status"] == "success", result["errors"]
    row = pd.read_csv(csv).iloc[0]
    total = int(row["Hits"] + row["Misses"] + row["False_Alarms"] + row["Correct_Negatives"])
    assert total == 144000
    assert row["CSI"] == pytest.approx(1.0 / 3.0)


def test_r6_valid_time_normalization_and_disjoint_step_rejection(tmp_path: Path):
    from openbench.core._comparison_forecast import _normalize_forecast_coords

    valid = pd.date_range("2025-01-02", periods=3, freq="D")
    init = pd.date_range("2025-01-01", periods=3, freq="D")
    da = xr.DataArray(
        np.ones((3, 2, 2)),
        dims=("valid_time", "lat", "lon"),
        coords={"valid_time": valid, "time": ("valid_time", init), "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    norm = _normalize_forecast_coords(da)
    assert "time" in norm.dims
    np.testing.assert_array_equal(pd.to_datetime(norm["time"].values), valid)

    cfg, roc = _prepare_rerun(tmp_path)
    cfg.comparison.items = ["Performance_Diagram"]
    csv = roc.parent.parent / "Performance_Diagram/Performance_Diagram_Precipitation_ERA5LAND_LowRes.csv"
    assert run_evaluation(cfg, comparison_only=True)["status"] == "success"
    prior = {p: p.read_bytes() for p in csv.parent.iterdir() if p.is_file()}
    sim_path = next((tmp_path / "out/Case/data").glob("*_sim_*.nc"))
    ds = (
        xr.load_dataset(sim_path)
        .rename({"time": "step"})
        .assign_coords(
            step=[1, 2],
            valid_time=("step", pd.date_range("2020-01-01", periods=2, freq="MS")),
            time=pd.Timestamp("2019-12-01"),
        )
    )
    ds.to_netcdf(sim_path)
    after = run_evaluation(cfg, comparison_only=True)
    assert after["status"] != "success"
    assert all(p.exists() and p.read_bytes() == content for p, content in prior.items())


def test_r6_curvilinear_nav_rejection_and_nan_mask_alignment(tmp_path: Path):
    from openbench.core._comparison_forecast import _align_forecast_pair

    lat2d = np.array([[10.0, 10.0], [20.0, np.nan]])
    lon2d = np.array([[100.0, 110.0], [100.0, np.nan]])
    s2d = xr.DataArray(
        np.ones((2, 2)), dims=("j", "i"), coords={"nav_lat": (("j", "i"), lat2d), "nav_lon": (("j", "i"), lon2d)}
    )
    o2d = xr.DataArray(
        np.ones((2, 2)),
        dims=("j", "i"),
        coords={"nav_lat": (("j", "i"), lat2d.copy()), "nav_lon": (("j", "i"), lon2d.copy())},
    )
    _align_forecast_pair(s2d, o2d)

    shifted = s2d.assign_coords(nav_lat=(("j", "i"), lat2d + 30.0), nav_lon=(("j", "i"), lon2d + 90.0))
    with pytest.raises(ValueError, match="Different spatial coordinates"):
        _align_forecast_pair(shifted, o2d)


@pytest.mark.parametrize("case", ["two_levels", "curved"])
def test_r6_unsupported_dims_fail_and_preserve_existing_outputs(tmp_path: Path, case: str):
    name = "Rank_Histogram" if case == "two_levels" else "FSS_Scale"
    cfg, roc = _prepare_rerun(tmp_path)
    cfg.comparison.items = [name]
    csv = roc.parent.parent / name / f"{name}_Precipitation_ERA5LAND_LowRes.csv"
    assert run_evaluation(cfg, comparison_only=True)["status"] == "success"
    prior = {p: p.read_bytes() for p in csv.parent.iterdir() if p.is_file()}
    for kind in ("sim", "ref"):
        path = next((tmp_path / "out/Case/data").glob(f"*_{kind}_*.nc"))
        ds = xr.load_dataset(path)
        if case == "two_levels" and kind == "sim":
            ds = ds.expand_dims(height=[2, 10])
        elif case == "curved":
            ds = ds.rename({"lat": "y", "lon": "x"}).assign_coords(
                lat=(("y", "x"), [[0, 0.01], [1, 1.01]]), lon=(("y", "x"), [[0, 1], [0.01, 1.01]])
            )
        ds.to_netcdf(path)
    after = run_evaluation(cfg, comparison_only=True)
    assert after["status"] != "success"
    assert all(p.exists() and p.read_bytes() == content for p, content in prior.items())


@pytest.mark.parametrize("comp_name", ["ROC_Curve", "Reliability_Diagram", "Rank_Histogram"])
def test_r6_mixed_all_nan_deterministic_does_not_block_ensemble_comparisons(tmp_path: Path, comp_name: str):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    times = pd.date_range("2025-01-01", periods=3, freq="D")
    coords = {"time": times, "lat": [0.0, 1.0], "lon": [0.0, 1.0]}
    ref = xr.Dataset(
        {"pr": (("time", "lat", "lon"), np.array([[[0.0, 1.0], [1.0, 0.0]]] * 3, dtype=float))}, coords=coords
    )
    det = xr.Dataset({"pr": (("time", "lat", "lon"), np.full((3, 2, 2), np.nan))}, coords=coords)
    ens = xr.Dataset(
        {
            "pr": (
                ("time", "member", "lat", "lon"),
                np.array([[[[0.0, 1.0], [1.0, 0.0]], [[0.0, 1.0], [1.0, 0.0]]]] * 3, dtype=float),
            )
        },
        coords={**coords, "member": [0, 1]},
    )
    ref.to_netcdf(data_dir / "Precipitation_ref_Ref_pr.nc")
    det.to_netcdf(data_dir / "Precipitation_sim_DetSim_pr.nc")
    ens.to_netcdf(data_dir / "Precipitation_sim_EnsSim_pr.nc")
    ref_nml = {
        "general": {"Precipitation_ref_source": ["Ref"]},
        "Precipitation": {"Ref_varname": "pr", "Ref_data_type": "grid"},
    }
    sim_nml = {
        "general": {"Precipitation_sim_source": ["DetSim", "EnsSim"]},
        "Precipitation": {
            "DetSim_varname": "pr",
            "DetSim_data_type": "grid",
            "EnsSim_varname": "pr",
            "EnsSim_data_type": "grid",
        },
    }
    getattr(_ForecastHarness(), f"scenarios_{comp_name}_comparison")(
        str(tmp_path), sim_nml, ref_nml, ["Precipitation"], [], [], {"dpi": 40}
    )
    out_csv = tmp_path / "comparisons" / comp_name / f"{comp_name}_Precipitation_Ref.csv"
    assert out_csv.exists()
    assert set(pd.read_csv(out_csv)["Model"]) == {"EnsSim"}


@pytest.mark.parametrize("order", [("time", "lat", "lon"), ("time", "lon", "lat"), ("lat", "lon", "time")])
def test_r6_plsr_transposes_to_time_lat_lon(order):
    from openbench.core.statistics.stat_partial_least_squares_regression import stat_partial_least_squares_regression

    ctx = SimpleNamespace(
        stats_nml={"Partial_Least_Squares_Regression": {"n_jobs": 1, "max_components": 1, "n_splits": 3}}
    )
    x = xr.DataArray(
        np.broadcast_to(np.arange(24, dtype=float)[:, None, None], (24, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": np.arange(24), "lat": [5.0, 10.0], "lon": [30.0, 40.0]},
    )
    beta = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = x * beta
    ds = stat_partial_least_squares_regression(ctx, y.transpose(*order), x)
    np.testing.assert_allclose(ds.anomaly.values[0], beta)


@pytest.mark.parametrize(
    "case", ["time_init_valid", "t_init_time", "t_index_match", "multi_step", "canonical_2d", "shared_cell"]
)
def test_r7_forecast_time_semantics_and_physical_spatial_coords(tmp_path: Path, case: str):
    cfg, roc = _prepare_rerun(tmp_path)
    cfg.comparison.items = ["Performance_Diagram"]
    path = roc.parent.parent / "Performance_Diagram" / "Performance_Diagram_Precipitation_ERA5LAND_LowRes.csv"
    for kind in ("ref", "sim"):
        p = next((tmp_path / "out/Case/data").glob(f"*_{kind}_*.nc"))
        ds = xr.load_dataset(p)
        if case == "time_init_valid" and kind == "sim":
            ds["time"].attrs["standard_name"] = "forecast_reference_time"
            ds = ds.assign_coords(valid_time=("time", pd.date_range("2020-01-01", periods=2, freq="MS")))
            ds["valid_time"].attrs["standard_name"] = "time"
        elif case == "t_init_time" and kind == "sim":
            ds = ds.rename(time="t").assign_coords(time=("t", pd.date_range("2020-01-01", periods=2, freq="MS")))
            ds["time"].attrs["standard_name"] = "time"
            ds["t"].attrs["standard_name"] = "forecast_reference_time"
        elif case == "t_index_match" and kind == "sim":
            ds = ds.rename(time="t").assign_coords(
                t=[0, 1], time=("t", pd.date_range("2018-01-01", periods=2, freq="MS"))
            )
            ds["time"].attrs["standard_name"] = "time"
        elif case == "multi_step" and kind == "sim":
            ds = ds.expand_dims(step=[1, 2]).assign_coords(
                valid_time=(("time", "step"), pd.date_range("2020-01-01", periods=4, freq="MS").values.reshape(2, 2))
            )
            ds["time"].attrs["standard_name"] = "forecast_reference_time"
            ds["valid_time"].attrs["standard_name"] = "time"
        elif case == "canonical_2d":
            lat, lon = np.array([[0.0, 0.01], [1.0, 1.01]]), np.array([[0.0, 1.0], [0.01, 1.01]])
            if kind == "sim":
                lat, lon = lat + 30.0, lon + 90.0
            ds = ds.drop_vars(["lat", "lon"]).assign_coords(
                latitude=(("lat", "lon"), lat), longitude=(("lat", "lon"), lon)
            )
        elif case == "shared_cell":
            ds = (
                ds.stack(cell=("lat", "lon"))
                .reset_index("cell")
                .assign_coords(
                    lat=("cell", [10.0, 20.0, 30.0, 40.0]),
                    lon=("cell", np.arange(4, dtype=float) + (100.0 if kind == "sim" else 0.0)),
                )
            )
        ds.to_netcdf(p)
    result = run_evaluation(cfg, comparison_only=True)
    if case == "t_index_match":
        assert result["status"] == "success", result["errors"]
        assert pd.read_csv(path).iloc[0]["CSI"] == pytest.approx(1.0)
    else:
        assert result["status"] != "success"
        assert not path.exists()


@pytest.mark.parametrize("all_inf", [False, True])
def test_r7_nonfinite_inf_ensemble_member_handled_safely(tmp_path: Path, all_inf: bool):
    cfg, roc = _prepare_rerun(tmp_path)
    cfg.comparison.items = ["Performance_Diagram"]
    csv = roc.parent.parent / "Performance_Diagram" / "Performance_Diagram_Precipitation_ERA5LAND_LowRes.csv"
    assert run_evaluation(cfg, comparison_only=True)["status"] == "success"
    prior = {p: p.read_bytes() for p in csv.parent.iterdir() if p.is_file()}
    sim_path = next((tmp_path / "out/Case/data").glob("*_sim_Sim_*.nc"))
    ds = xr.load_dataset(sim_path)
    var = ds[next(iter(ds.data_vars))]
    if all_inf:
        var[...] = np.inf
    else:
        var[0, ...] = np.inf
    ds.to_netcdf(sim_path)
    result = run_evaluation(cfg, comparison_only=True)
    if all_inf:
        assert result["status"] != "success"
        assert all(p.exists() and p.read_bytes() == content for p, content in prior.items())
    else:
        assert result["status"] == "success", result["errors"]
        row = pd.read_csv(csv).iloc[0]
        assert int(row["Hits"] + row["Misses"] + row["False_Alarms"] + row["Correct_Negatives"]) == 8
        assert row["CSI"] == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["ROC_Curve", "Rank_Histogram", "Reliability_Diagram", "Performance_Diagram"])
def test_r7_mixed_runner_preflight_skips_det_for_ensemble_only(tmp_path: Path, name: str):
    import yaml

    from openbench.config.adapter import build_legacy_namelists
    from openbench.config.loader import load_config

    cfg, roc = _prepare_rerun(tmp_path)
    path = tmp_path / "rerun.yaml"
    config = yaml.safe_load(path.read_text())
    config["simulation"]["Det"] = {k: v for k, v in config["simulation"]["Sim"].items() if k != "forecast"}
    config["comparison"]["items"] = [name]
    path.write_text(yaml.safe_dump(config))
    cfg = load_config(path)
    root = tmp_path / "out/Case"
    sim = next((root / "data").glob("*_sim_Sim_*.nc"))
    _, _, nml = build_legacy_namelists(cfg, comparison_only=True)
    det_name = nml["Precipitation"]["Det_varname"]
    det = xr.load_dataset(sim).isel(member=0, drop=True)
    det = xr.full_like(det.rename({next(iter(det.data_vars)): det_name}), np.nan)
    det.to_netcdf(sim.with_name(f"Precipitation_sim_Det_{det_name}.nc"))
    metric_nc = next((root / "metrics").glob("*_Sim_RMSE.nc"))
    metric_nc.with_name(metric_nc.name.replace("_Sim_", "_Det_")).write_bytes(metric_nc.read_bytes())
    result = run_evaluation(cfg, comparison_only=True)
    csv = roc.parent.parent / name / f"{name}_Precipitation_ERA5LAND_LowRes.csv"
    if name == "Performance_Diagram":
        assert result["status"] != "success"
    else:
        assert result["status"] == "success", result["errors"]
        assert set(pd.read_csv(csv)["Model"]) == {"Sim"}


@pytest.mark.parametrize("indexed", [True, False])
def test_forecast_aux_spatial_axes_replace_positional_indices(indexed):
    coords = {"lat": [0, 1], "lon": [0, 1]} if indexed else {}
    sim = xr.DataArray([[1, 2], [3, 4]], dims=("lat", "lon"), coords=coords)
    sim = sim.assign_coords(latitude=("lat", [20.0, 10.0]), longitude=("lon", [30.0, 40.0]))
    obs = xr.DataArray([[3, 4], [1, 2]], coords={"lat": [10.0, 20.0], "lon": [30.0, 40.0]})
    s, o = _align_forecast_pair(sim, obs)
    xr.testing.assert_equal(s, o)
    with pytest.raises(ValueError, match="overlapping"):
        _align_forecast_pair(sim, sim.assign_coords(longitude=sim.longitude + 90))
    with pytest.raises(ValueError, match="spatial"):
        _align_forecast_pair(obs.drop_vars("lat"), obs)
    with pytest.raises(ValueError, match="Ambiguous spatial"):
        _align_forecast_pair(sim.assign_coords(geo=("lat", [30, 40], {"standard_name": "latitude"})), obs)


def test_forecast_curvilinear_cf_standard_names_must_match():
    sim = xr.DataArray(
        np.ones((2, 2)),
        dims=("j", "i"),
        coords={
            "geo_lat": (("j", "i"), [[0, 0.1], [1, 1.1]], {"standard_name": "latitude"}),
            "geo_lon": (("j", "i"), [[0, 1], [0.1, 1.1]], {"standard_name": "longitude"}),
        },
    )
    _align_forecast_pair(sim, sim)
    shifted = sim.copy(deep=True)
    shifted["geo_lat"].values[:] += 30
    with pytest.raises(ValueError, match="spatial"):
        _align_forecast_pair(shifted, sim)


def test_forecast_scalar_valid_time_and_unlabelled_time():
    obs = xr.DataArray([[1, 2], [3, 4]], coords={"time": pd.date_range("2018-01-01", periods=2), "lat": [0, 1]})
    sim = obs.isel(time=0, drop=True).assign_coords(valid_time=np.datetime64("2018-01-01"))
    s, o = _align_forecast_pair(sim, obs)
    xr.testing.assert_equal(s, o)
    with pytest.raises(ValueError, match="overlapping"):
        _align_forecast_pair(sim, obs.isel(time=1))
    with pytest.raises(ValueError, match="time"):
        _align_forecast_pair(obs.drop_vars("time"), obs)


def test_scalar_cf_time_takes_precedence_over_positional_index():
    field = xr.DataArray([1], coords={"time": [0]})
    obs = field.assign_coords(when=((), np.datetime64("2018-01-01"), {"standard_name": "time"}))
    sim = field.assign_coords(when=((), np.datetime64("2020-01-01"), {"standard_name": "time"}))
    with pytest.raises(ValueError, match="overlapping"):
        _align_forecast_pair(sim, obs)


@pytest.mark.parametrize("duration", [np.timedelta64(24, "h"), xr.Variable((), 1, attrs={"units": "days"})])
def test_forecast_reference_time_requires_actual_valid_dates(duration):
    obs = xr.DataArray([[1], [2]], coords={"time": pd.date_range("2018-01-01", periods=2, freq="MS"), "lat": [0]})
    sim = obs.assign_coords(step=duration)
    sim.time.attrs["standard_name"] = "forecast_reference_time"
    with pytest.raises(ValueError, match="overlapping"):
        _align_forecast_pair(sim, obs)
    s, o = _align_forecast_pair(sim, obs.assign_coords(time=obs.time + np.timedelta64(24, "h")))
    np.testing.assert_array_equal(s.time, o.time)
    with pytest.raises(ValueError, match="time"):
        _align_forecast_pair(sim.drop_vars("step"), obs)


@pytest.mark.parametrize("units", ["hours", "hrs"])
def test_forecast_positional_time_uses_init_and_leads(tmp_path, units):
    case, sim_nml, ref_nml, *_ = _write_case(tmp_path)
    sim_path = tmp_path / "data/Precipitation_sim_Sim_sim.nc"
    ref_path = tmp_path / "data/Precipitation_ref_Ref_obs.nc"
    coords = dict(
        time=[0, 1],
        forecast_reference_time=np.datetime64("2024-12-31"),
        step=("time", [24, 48], {"units": units}),
    )
    xr.load_dataset(sim_path).assign_coords(coords).to_netcdf(sim_path)
    args = (_ForecastHarness(0.5), case, "Precipitation", "Ref", "Sim", ref_nml, sim_nml)
    sim, obs = _load_pair(*args)
    np.testing.assert_array_equal(sim.time, obs.time)
    np.testing.assert_array_equal(sim.time, pd.date_range("2025-01-01", periods=2))

    coords["forecast_reference_time"] = np.datetime64("2022-12-31")
    xr.load_dataset(ref_path).assign_coords(coords).to_netcdf(ref_path)
    with pytest.raises(ValueError, match="No overlapping coordinates"):
        _load_pair(*args)


def test_forecast_positional_time_does_not_override_valid_dates():
    obs = xr.DataArray([1, 2], coords={"time": pd.date_range("2020-01-01", periods=2)})
    indexed = obs.assign_coords(time=[0, 1])
    with pytest.raises(ValueError, match="Incompatible time coordinates"):
        _align_forecast_pair(indexed, obs)
    sim = indexed.assign_coords(forecast_reference_time=np.datetime64("2022-01-01"))
    with pytest.raises(ValueError, match="valid time"):
        _align_forecast_pair(sim, sim)
    explicit = sim.assign_coords(valid_time=("time", obs.time.values))
    s, o = _align_forecast_pair(explicit, obs)
    np.testing.assert_array_equal(s.time, o.time)


def test_forecast_reference_time_respects_noleap_calendar():
    cftime = pytest.importorskip("cftime")
    sim = xr.DataArray(
        [1],
        coords={
            "time": ("time", [cftime.DatetimeNoLeap(2020, 2, 28)], {"standard_name": "forecast_reference_time"}),
            "step": np.timedelta64(24, "h"),
        },
        dims="time",
    )
    obs = xr.DataArray([1], coords={"time": [cftime.DatetimeNoLeap(2020, 3, 1)]})
    s, o = _align_forecast_pair(sim, obs)
    np.testing.assert_array_equal(s.time, o.time)


def test_forecast_conflicting_valid_times_are_ambiguous():
    obs = xr.DataArray([1], coords={"time": pd.date_range("2018-01-01", periods=1)})
    sim = obs.assign_coords(
        when1=("time", obs.time.values, {"standard_name": "time"}),
        when2=("time", obs.time.values + np.timedelta64(1, "D"), {"standard_name": "time"}),
    )
    with pytest.raises(ValueError, match="Ambiguous valid time"):
        _align_forecast_pair(sim, obs)


@pytest.mark.parametrize("items", [["Performance_Diagram"], ["HeatMap", "Performance_Diagram"]])
def test_comparison_only_forecast_renders_without_metric_files(tmp_path, items):
    cfg, roc = _prepare_rerun(tmp_path)
    cfg.comparison.items = items
    cfg.metrics = ["Inundation_CSI"]
    next((tmp_path / "out/Case/metrics").glob("*.nc")).unlink()
    result = run_evaluation(cfg, comparison_only=True)
    assert result["status"] == "success", result["errors"]
    csv = roc.parent.parent / "Performance_Diagram/Performance_Diagram_Precipitation_ERA5LAND_LowRes.csv"
    assert pd.read_csv(csv).iloc[0].CSI == pytest.approx(1.0)
