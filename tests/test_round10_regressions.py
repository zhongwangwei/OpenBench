"""Regression tests for Round 10 deep review findings (P2-1..P2-8 and targeted P3)."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
from click.testing import CliRunner

import openbench.core.comparison  # noqa: F401
from openbench.cli.check import data_file_findings
from openbench.cli.main import cli
from openbench.core._comparison_common import CommonComparisonMixin
from openbench.core._comparison_forecast import ForecastVerificationComparisonMixin, _prob_and_obs
from openbench.core._comparison_helpers import _grid_score_mean
from openbench.core._comparison_lead_time import _grid_metric_mean
from openbench.data import forecast as fc
from openbench.data._processing_transforms import ProcessingTransformMixin
from openbench.data.registry.schema import ModelProfile, ReferenceDataset, VariableMapping
from openbench.util.report import ReportGenerator
from openbench.visualization import Fig_Forecast_Verification as fig_fv
from openbench.visualization.only_drawing import ComparisonProcessing_only_drawing


class _RefObj(ReferenceDataset):
    def __init__(self, name: str, root_dir: str, *, varname: str = "runoff", prefix: str = ""):
        super().__init__(
            name=name,
            description="",
            category="Water",
            data_type="grid",
            tim_res="Day",
            data_groupby="Year",
            timezone=0,
            years=[2001, 2002],
            grid_res=0.5,
            root_dir=root_dir,
            variables={"Total_Runoff": VariableMapping(varname=varname, varunit="mm day-1", prefix=prefix)},
        )


class _ModelObj(ModelProfile):
    def __init__(self, name: str, variables: dict):
        super().__init__(
            name=name,
            description="",
            data_type="grid",
            tim_res="Day",
            grid_res=0.5,
            variables=variables,
        )


class _DummyRegistry:
    def __init__(self, refs: dict, models: dict):
        self._refs = refs
        self._models = models

    def get_reference(self, name, **kwargs):
        return self._refs.get(name)

    def get_model(self, name):
        return self._models.get(name)

    def resolve_reference(self, name, **kwargs):
        return self._refs.get(name)

    def list_references(self):
        return list(self._refs.values())

    def list_models(self):
        return list(self._models.values())

    def get_resolution_variants(self, name):
        return {}


def _install_registry(monkeypatch, reg):
    import openbench.data.registry.manager as manager

    monkeypatch.setattr(manager, "get_registry", lambda: reg)
    monkeypatch.setattr(manager, "RegistryManager", lambda *a, **kw: reg)


def _var(varname: str):
    return VariableMapping(varname=varname, varunit="mm day-1")


def _write_nc(path: Path, varname: str = "x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({varname: ("t", [1.0])}).to_netcdf(path)


class _ForecastHarness(ForecastVerificationComparisonMixin, CommonComparisonMixin):
    time_alignment = "intersection"
    forecast_threshold = [0.5]
    fss_window = None


def _make_nml(sim_sources: list[str], *, ref_name: str = "ERA5", varname: str = "tp"):
    sim_nml = {
        "general": {"Precipitation_sim_source": sim_sources},
        "Precipitation": {
            **{f"{s}_data_type": "grid" for s in sim_sources},
            **{f"{s}_varname": varname for s in sim_sources},
        },
    }
    ref_nml = {
        "general": {"Precipitation_ref_source": ref_name},
        "Precipitation": {f"{ref_name}_data_type": "grid", f"{ref_name}_varname": varname},
    }
    return sim_nml, ref_nml


# ---------------------------------------------------------------------------
# P2-1: layout-only inline variable & output-only placeholder variable
# ---------------------------------------------------------------------------


def test_p2_1_inline_layout_only_and_output_only_placeholder(tmp_path: Path, monkeypatch):
    ref_root = tmp_path / "ref"
    sim_root = tmp_path / "sim"
    ref_root.mkdir()
    sim_root.mkdir()
    for y in (2001, 2002):
        _write_nc(ref_root / f"ref_{y}.nc", "runoff")
        _write_nc(sim_root / f"runoff_{y}.nc", "Total_Runoff")

    cfg_inline = {
        "project": {"name": "inline_layout", "output_dir": str(tmp_path / "out1"), "years": [2001, 2002]},
        "evaluation": {"variables": ["Runoff"]},
        "reference": {"Runoff": "DemoRef"},
        "simulation": {
            "CaseA": {
                "model": "KnownModel",
                "root_dir": str(sim_root),
                "tim_res": "Day",
                "data_groupby": "Year",
                "grid_res": 0.5,
                "variables": {"Runoff": {"prefix": "runoff_"}},
            }
        },
    }
    p_inline = tmp_path / "inline.yaml"
    p_inline.write_text(yaml.safe_dump(cfg_inline), encoding="utf-8")
    _install_registry(
        monkeypatch,
        _DummyRegistry(
            {"DemoRef": _RefObj("DemoRef", str(ref_root), prefix="ref_")},
            {"KnownModel": _ModelObj("KnownModel", {"OtherVar": _var("other")})},
        ),
    )
    runner = CliRunner()
    res_check = runner.invoke(cli, ["check", str(p_inline)])
    assert res_check.exit_code == 0, res_check.output
    res_dry = runner.invoke(cli, ["run", "--dry-run", str(p_inline)])
    assert res_dry.exit_code == 0, res_dry.output

    # Placeholder varname: '' still rejected in normal check, allowed in output-only modes
    out_dir = tmp_path / "out2" / "placeholder_case"
    stem = "Total_Runoff_ref_DemoRef_sim_CaseA"
    for sub, suffix in (
        ("metrics", "bias"),
        ("metrics", "RMSE"),
        ("metrics", "correlation"),
        ("scores", "Overall_Score"),
    ):
        _write_nc(out_dir / sub / f"{stem}_{suffix}.nc", suffix)
    cfg_ph = {
        "project": {"name": "placeholder_case", "output_dir": str(tmp_path / "out2"), "years": [2001, 2002]},
        "evaluation": {"variables": ["Runoff"]},
        "reference": {"Runoff": "DemoRef"},
        "simulation": {
            "CaseA": {
                "model": "PlaceholderModel",
                "root_dir": str(tmp_path / "missing_sim"),
                "tim_res": "Day",
                "data_groupby": "Year",
                "grid_res": 0.5,
            }
        },
        "comparison": {"enabled": True, "items": ["HeatMap"]},
    }
    p_ph = tmp_path / "placeholder.yaml"
    p_ph.write_text(yaml.safe_dump(cfg_ph), encoding="utf-8")
    _install_registry(
        monkeypatch,
        _DummyRegistry(
            {"DemoRef": _RefObj("DemoRef", str(ref_root), prefix="ref_")},
            {"PlaceholderModel": _ModelObj("PlaceholderModel", {"Total_Runoff": _var("")})},
        ),
    )
    assert runner.invoke(cli, ["check", str(p_ph)]).exit_code == 1
    res_co = runner.invoke(cli, ["check", "--comparison-only", str(p_ph)])
    assert res_co.exit_code == 0, res_co.output
    res_co_dry = runner.invoke(cli, ["run", "--comparison-only", "--dry-run", str(p_ph)])
    assert res_co_dry.exit_code == 0, res_co_dry.output


# ---------------------------------------------------------------------------
# P2-2: permuted dimension order in ensemble forecast verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dims", [("time", "member", "lon", "lat"), ("lat", "lon", "time", "member")])
def test_p2_2_permuted_dims_produce_exact_perfect_scores(tmp_path: Path, dims):
    casedir = tmp_path / "case"
    data_dir = casedir / "data"
    data_dir.mkdir(parents=True)

    times = pd.date_range("2026-12-20", periods=3, freq="D")
    lat = np.array([10.0, 11.0])
    lon = np.array([100.0, 101.0, 102.0])
    members = np.arange(5)

    obs = np.array(
        [
            [[0.0, 1.0, 0.2], [1.5, 0.0, 2.0]],
            [[1.0, 0.0, 1.8], [0.1, 1.2, 0.0]],
            [[0.0, 0.0, 1.1], [2.2, 0.3, 1.4]],
        ],
        dtype=float,
    )
    ref_da = xr.DataArray(obs, dims=("time", "lat", "lon"), coords={"time": times, "lat": lat, "lon": lon}, name="tp")
    ens_da = ref_da.expand_dims(member=members).transpose(*dims)
    ref_da.to_netcdf(data_dir / "Precipitation_ref_ERA5_tp.nc")
    ens_da.to_netcdf(data_dir / "Precipitation_sim_ENS_tp.nc")

    sim_nml, ref_nml = _make_nml(["ENS"])
    opt = {"saving_format": "png", "dpi": 50}
    h = _ForecastHarness()
    for name in ("Performance_Diagram", "Threshold_Skill", "Reliability_Diagram", "ROC_Curve"):
        getattr(h, f"scenarios_{name}_comparison")(str(casedir), sim_nml, ref_nml, ["Precipitation"], [], ["RMSE"], opt)

    pd_df = pd.read_csv(casedir / "comparisons" / "Performance_Diagram" / "Performance_Diagram_Precipitation_ERA5.csv")
    assert set(pd_df["Model"]) == {"ENS"}
    np.testing.assert_allclose(pd_df["POD"].values, 1.0, atol=1e-12)
    np.testing.assert_allclose(pd_df["SR"].values, 1.0, atol=1e-12)

    roc_df = pd.read_csv(casedir / "comparisons" / "ROC_Curve" / "ROC_Curve_Precipitation_ERA5.csv")
    assert set(roc_df["Model"]) == {"ENS"}
    np.testing.assert_allclose(roc_df["AUC"].dropna().values, 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# P2-3: half-open first-of-month midnight upper bound in per-year preprocessing
# ---------------------------------------------------------------------------


def test_p2_3_monthly_half_open_midnight_per_year_select_timerange():
    class _Proc(ProcessingTransformMixin):
        date_range = ["2001-06-01", "2002-01-01 00:00:00"]

    proc = _Proc()
    times = pd.date_range("2001-01-01", "2002-12-01", freq="MS")
    ds = xr.Dataset({"pr": ("time", np.arange(len(times), dtype=float))}, coords={"time": times})

    sel_2001 = proc.select_timerange(ds, 2001, 2001)
    assert sel_2001.sizes["time"] == 7
    assert pd.Timestamp(sel_2001.time.values[0]) == pd.Timestamp("2001-06-01")
    assert pd.Timestamp(sel_2001.time.values[-1]) == pd.Timestamp("2001-12-01")

    sel_2002 = proc.select_timerange(ds, 2002, 2002)
    assert sel_2002.sizes["time"] == 0


# ---------------------------------------------------------------------------
# P2-4: HTML report includes Lead_Time_Skill and all 6 forecast verification plots
# ---------------------------------------------------------------------------


def test_p2_4_report_collects_forecast_comparison_figures(tmp_path: Path):
    gen = ReportGenerator.__new__(ReportGenerator)
    gen.metrics_dir = str(tmp_path / "metrics")
    gen.scores_dir = str(tmp_path / "scores")
    gen.comparisons_dir = str(tmp_path / "comparisons")
    gen.data_dir = str(tmp_path / "data")
    gen.metadata = {"evaluation_items": ["Precipitation"]}
    gen.enabled_comparisons = []

    expected = (
        "Lead_Time_Skill",
        "Performance_Diagram",
        "Threshold_Skill",
        "FSS_Scale",
        "Reliability_Diagram",
        "Rank_Histogram",
        "ROC_Curve",
    )
    for name in expected:
        d = tmp_path / "comparisons" / name
        d.mkdir(parents=True)
        (d / f"{name}_Precipitation_ERA5.png").write_bytes(b"png")

    figs = gen._collect_figures("Precipitation")["comparisons"]
    for name in expected:
        assert f"{name}/{name}_Precipitation_ERA5.png" in figs


# ---------------------------------------------------------------------------
# P2-5: only_drawing fails loudly on missing CSV unless provably det/station-only
# ---------------------------------------------------------------------------


def test_p2_5_only_drawing_missing_csv_behavior(tmp_path: Path, caplog):
    casedir = tmp_path / "case"
    data_dir = casedir / "data"
    data_dir.mkdir(parents=True)
    times = pd.date_range("2026-12-20", periods=2, freq="D")
    xr.DataArray(
        np.ones((2, 2, 2)), dims=("time", "lat", "lon"), coords={"time": times, "lat": [0, 1], "lon": [0, 1]}
    ).to_netcdf(data_dir / "Precipitation_sim_DET_tp.nc")

    only = ComparisonProcessing_only_drawing.__new__(ComparisonProcessing_only_drawing)
    sim_nml, ref_nml = _make_nml(["DET"])
    opt = {"saving_format": "png", "dpi": 50}

    # Performance_Diagram is valid for DET -> missing CSV must raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Performance_Diagram"):
        only.scenarios_Performance_Diagram_comparison(
            str(casedir), sim_nml, ref_nml, ["Precipitation"], [], ["RMSE"], opt
        )

    # Rank_Histogram is ensemble-only and all gridded sim files exist with no ens dim -> warn + skip
    with caplog.at_level(logging.WARNING):
        only.scenarios_Rank_Histogram_comparison(str(casedir), sim_nml, ref_nml, ["Precipitation"], [], ["RMSE"], opt)
    assert any("deterministic-only" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# P2-6: padded noleap cftime run under lead_window + accumulated='run'
# ---------------------------------------------------------------------------


def test_p2_6_padded_cftime_lead_window_accumulated_run(tmp_path: Path):
    cftime = pytest.importorskip("cftime")
    f_pad = tmp_path / "fc_2024022800.nc"
    f_ok = tmp_path / "fc_2024030100.nc"

    xr.Dataset(
        {
            "tp": (("time", "lat", "lon"), np.array([[[0.0]]]), {"units": "mm"}),
        },
        coords={
            "time": [cftime.DatetimeNoLeap(2024, 2, 28, 0)],
            "lat": [10.0],
            "lon": [100.0],
        },
    ).to_netcdf(f_pad)
    xr.Dataset(
        {
            "tp": (("time", "lat", "lon"), np.array([[[0.0]], [[6.0]]]), {"units": "mm"}),
        },
        coords={
            "time": [cftime.DatetimeNoLeap(2024, 3, 1, 0), cftime.DatetimeNoLeap(2024, 3, 2, 0)],
            "lat": [10.0],
            "lon": [100.0],
        },
    ).to_netcdf(f_ok)

    runs = [
        fc.ForecastRun(init_time=pd.Timestamp("2024-02-28 00:00:00"), files=(f_pad,), padded=True),
        fc.ForecastRun(init_time=pd.Timestamp("2024-03-01 00:00:00"), files=(f_ok,), padded=False),
    ]
    opts = {"layout": "file_per_init", "lead_window": [0, 24]}
    binding = {"varname": "tp", "varunit": "mm", "compute": None, "accumulated": "run", "fallbacks": []}
    project = SimpleNamespace(years=[2024, 2024], date_range=["2024-03-01", "2024-03-05"])

    merged, _, deaccum, vtimes = fc._extract_variable_series(
        "file_per_init", runs, opts, binding, "Precipitation", project
    )
    assert deaccum is True
    assert vtimes == [pd.Timestamp("2024-03-01 12:00:00")]
    np.testing.assert_allclose(merged.values.ravel(), [6.0])


# ---------------------------------------------------------------------------
# P2-7: available-member probability semantics & Rank_Histogram warning
# ---------------------------------------------------------------------------


def test_p2_7_partial_missing_member_semantics(tmp_path: Path, caplog):
    times = pd.date_range("2026-12-20", periods=4, freq="D")
    lat = [0.0, 1.0]
    lon = [0.0, 1.0]
    members = [0, 1, 2]
    obs = np.ones((4, 2, 2), dtype=float)
    ens = np.ones((4, 3, 2, 2), dtype=float)
    ens[0, 0, 0, 0] = np.nan
    ens[1, 2, 1, 1] = np.nan
    o_da = xr.DataArray(obs, dims=("time", "lat", "lon"), coords={"time": times, "lat": lat, "lon": lon})
    s_da = xr.DataArray(
        ens, dims=("time", "member", "lat", "lon"), coords={"time": times, "member": members, "lat": lat, "lon": lon}
    )

    probs, obs_v, m = _prob_and_obs(s_da, o_da, "member", 0.5)
    assert m == 3
    assert probs.size == 16 and obs_v.size == 16
    np.testing.assert_allclose(probs, 1.0)

    casedir = tmp_path / "case"
    data_dir = casedir / "data"
    data_dir.mkdir(parents=True)
    o_da.rename("tp").to_netcdf(data_dir / "Precipitation_ref_ERA5_tp.nc")
    s_da.rename("tp").to_netcdf(data_dir / "Precipitation_sim_ENS_tp.nc")
    sim_nml, ref_nml = _make_nml(["ENS"])
    with caplog.at_level(logging.WARNING):
        _ForecastHarness().scenarios_Rank_Histogram_comparison(
            str(casedir), sim_nml, ref_nml, ["Precipitation"], [], ["RMSE"], {"saving_format": "png", "dpi": 50}
        )
    assert any("excluded 2 sample(s) with partial missing ensemble members" in r.message for r in caplog.records)
    rank_df = pd.read_csv(casedir / "comparisons" / "Rank_Histogram" / "Rank_Histogram_Precipitation_ERA5.csv")
    assert int(rank_df["Count"].sum()) == 14


# ---------------------------------------------------------------------------
# P2-8 & P3-10: monthly gap diagnostics remain active under date_range
# ---------------------------------------------------------------------------


def test_p2_8_monthly_gap_diagnostics_with_date_range(tmp_path: Path):
    data_dir = tmp_path / "monthly"
    data_dir.mkdir()
    for month in range(1, 13):
        if month == 6:
            continue
        (data_dir / f"sim_2012-{month:02d}.nc").touch()

    errs, warns = data_file_findings(
        "Simulation",
        str(data_dir),
        prefix="sim_",
        suffix="",
        data_groupby="Month",
        years=[2012],
        mode="quick",
        strict=False,
        date_range=["2012-06-01", "2012-06-30"],
    )
    assert not errs
    assert any("2012-06" in w for w in warns)

    errs_strict, _ = data_file_findings(
        "Simulation",
        str(data_dir),
        prefix="sim_",
        suffix="",
        data_groupby="Month",
        years=[2012],
        mode="quick",
        strict=True,
        date_range=["2012-06-01", "2012-06-30"],
    )
    assert any("2012-06" in e for e in errs_strict)

    # Window covering only existing months has no gap warning
    errs_ok, warns_ok = data_file_findings(
        "Simulation",
        str(data_dir),
        prefix="sim_",
        suffix="",
        data_groupby="Month",
        years=[2012],
        mode="quick",
        strict=True,
        date_range=["2012-01-01", "2012-03-31"],
    )
    assert not any("monthly files missing" in e for e in errs_ok)
    assert not any("monthly files missing" in w for w in warns_ok)

    # Only Jan exists while date_range asks for June -> still reports 2012-06 missing
    jan_dir = tmp_path / "jan_only"
    jan_dir.mkdir()
    (jan_dir / "sim_2012-01.nc").touch()
    errs_jan, _ = data_file_findings(
        "Simulation",
        str(jan_dir),
        prefix="sim_",
        suffix="",
        data_groupby="Month",
        years=[2012],
        mode="quick",
        strict=True,
        date_range=["2012-06-01", "2012-06-30"],
    )
    assert any("2012-06" in e for e in errs_jan)


# ---------------------------------------------------------------------------
# P3-1, P3-2, P3-3, P3-4, P3-5, P3-7, P3-12
# ---------------------------------------------------------------------------


def test_p3_1_reliability_exact_decimal_bin_edges(tmp_path: Path):
    casedir = tmp_path / "case"
    data_dir = casedir / "data"
    data_dir.mkdir(parents=True)
    times = pd.date_range("2026-12-20", periods=1, freq="D")
    members = np.arange(10)
    obs = np.array([[[0.0, 1.0, 0.0]]])
    # Exact probabilities: 0.3, 0.6, 0.7
    ens = np.zeros((1, 10, 1, 3), dtype=float)
    ens[0, :3, 0, 0] = 1.0
    ens[0, :6, 0, 1] = 1.0
    ens[0, :7, 0, 2] = 1.0
    xr.DataArray(obs, dims=("time", "lat", "lon"), coords={"time": times, "lat": [0], "lon": [0, 1, 2]}).rename(
        "tp"
    ).to_netcdf(data_dir / "Precipitation_ref_ERA5_tp.nc")
    xr.DataArray(
        ens,
        dims=("time", "member", "lat", "lon"),
        coords={"time": times, "member": members, "lat": [0], "lon": [0, 1, 2]},
    ).rename("tp").to_netcdf(data_dir / "Precipitation_sim_ENS_tp.nc")
    sim_nml, ref_nml = _make_nml(["ENS"])
    _ForecastHarness().scenarios_Reliability_Diagram_comparison(
        str(casedir), sim_nml, ref_nml, ["Precipitation"], [], ["RMSE"], {"saving_format": "png", "dpi": 50}
    )
    df = pd.read_csv(casedir / "comparisons" / "Reliability_Diagram" / "Reliability_Diagram_Precipitation_ERA5.csv")
    by_lower = {round(float(r["Bin_Lower"]), 1): int(r["Count"]) for _, r in df.iterrows()}
    assert by_lower[0.3] == 1
    assert by_lower[0.6] == 1
    assert by_lower[0.7] == 1
    assert by_lower[0.5] == 0


def test_p3_2_roc_skips_degenerate_observations(tmp_path: Path, caplog):
    casedir = tmp_path / "case"
    data_dir = casedir / "data"
    data_dir.mkdir(parents=True)
    times = pd.date_range("2026-12-20", periods=2, freq="D")
    obs = np.full((2, 2, 2), 10.0)  # all positive above 0.5
    ens = np.full((2, 3, 2, 2), 5.0)
    xr.DataArray(obs, dims=("time", "lat", "lon"), coords={"time": times, "lat": [0, 1], "lon": [0, 1]}).rename(
        "tp"
    ).to_netcdf(data_dir / "Precipitation_ref_ERA5_tp.nc")
    xr.DataArray(
        ens,
        dims=("time", "member", "lat", "lon"),
        coords={"time": times, "member": [0, 1, 2], "lat": [0, 1], "lon": [0, 1]},
    ).rename("tp").to_netcdf(data_dir / "Precipitation_sim_ENS_tp.nc")
    sim_nml, ref_nml = _make_nml(["ENS"])
    with caplog.at_level(logging.WARNING):
        _ForecastHarness().scenarios_ROC_Curve_comparison(
            str(casedir), sim_nml, ref_nml, ["Precipitation"], [], ["RMSE"], {"saving_format": "png", "dpi": 50}
        )
    assert any("degenerate observations" in r.message for r in caplog.records)
    assert not (casedir / "comparisons" / "ROC_Curve").exists()


def test_p3_3_close_thresholds_do_not_collide(tmp_path: Path):
    opt = {"saving_format": "png", "dpi": 50}
    t1, t2 = 0.1234567, 0.1234568
    shared_tag = "thr0p123457"

    fss_csv = tmp_path / "FSS_Scale_P_R.csv"
    pd.DataFrame(
        [
            {"Model": "M", "Threshold": t1, "Threshold_Tag": shared_tag, "Window": 1, "FSS": 0.5, "FSS_Useful": 0.6},
            {"Model": "M", "Threshold": t2, "Threshold_Tag": shared_tag, "Window": 1, "FSS": 0.8, "FSS_Useful": 0.6},
        ]
    ).to_csv(fss_csv, index=False)
    assert len(fig_fv.make_scenarios_comparison_FSS_Scale(str(fss_csv), "P", "R", opt)) == 2

    rel_csv = tmp_path / "Reliability_Diagram_P_R.csv"
    pd.DataFrame(
        [
            {
                "Model": "M",
                "Threshold": t1,
                "Threshold_Tag": shared_tag,
                "Bin_Lower": 0.0,
                "Bin_Upper": 0.1,
                "Forecast_Probability": 0.05,
                "Observed_Frequency": 0.1,
                "Count": 5,
                "Climatology": 0.2,
            },
            {
                "Model": "M",
                "Threshold": t2,
                "Threshold_Tag": shared_tag,
                "Bin_Lower": 0.0,
                "Bin_Upper": 0.1,
                "Forecast_Probability": 0.05,
                "Observed_Frequency": 0.2,
                "Count": 5,
                "Climatology": 0.2,
            },
        ]
    ).to_csv(rel_csv, index=False)
    assert len(fig_fv.make_scenarios_comparison_Reliability_Diagram(str(rel_csv), "P", "R", opt)) == 2

    roc_csv = tmp_path / "ROC_Curve_P_R.csv"
    pd.DataFrame(
        [
            {"Model": "M", "Threshold": t1, "Threshold_Tag": shared_tag, "POFD": 0.0, "POD": 0.0, "AUC": 0.7},
            {"Model": "M", "Threshold": t1, "Threshold_Tag": shared_tag, "POFD": 1.0, "POD": 1.0, "AUC": 0.7},
            {"Model": "M", "Threshold": t2, "Threshold_Tag": shared_tag, "POFD": 0.0, "POD": 0.0, "AUC": 0.9},
            {"Model": "M", "Threshold": t2, "Threshold_Tag": shared_tag, "POFD": 1.0, "POD": 1.0, "AUC": 0.9},
        ]
    ).to_csv(roc_csv, index=False)
    assert len(fig_fv.make_scenarios_comparison_ROC_Curve(str(roc_csv), "P", "R", opt)) == 2


def test_p3_4_explicit_fss_window_larger_than_grid_is_retained(tmp_path: Path, caplog):
    casedir = tmp_path / "case"
    data_dir = casedir / "data"
    data_dir.mkdir(parents=True)
    times = pd.date_range("2026-12-20", periods=2, freq="D")
    da = xr.DataArray(
        np.ones((2, 8, 8)), dims=("time", "lat", "lon"), coords={"time": times, "lat": range(8), "lon": range(8)}
    ).rename("tp")
    da.to_netcdf(data_dir / "Precipitation_ref_ERA5_tp.nc")
    da.to_netcdf(data_dir / "Precipitation_sim_DET_tp.nc")

    class _LargeWin(_ForecastHarness):
        fss_window = [9]

    sim_nml, ref_nml = _make_nml(["DET"])
    with caplog.at_level(logging.WARNING):
        _LargeWin().scenarios_FSS_Scale_comparison(
            str(casedir), sim_nml, ref_nml, ["Precipitation"], [], ["RMSE"], {"saving_format": "png", "dpi": 50}
        )
    assert any("larger than grid" in r.message for r in caplog.records)
    df = pd.read_csv(casedir / "comparisons" / "FSS_Scale" / "FSS_Scale_Precipitation_ERA5.csv")
    assert 9 in set(df["Window"])


def test_p3_5_all_nan_csv_skips_blank_plots(tmp_path: Path):
    opt = {"saving_format": "png", "dpi": 50}
    pd_csv = tmp_path / "Performance_Diagram.csv"
    pd.DataFrame([{"Model": "M", "Threshold": 100.0, "SR": np.nan, "POD": np.nan}]).to_csv(pd_csv, index=False)
    assert fig_fv.make_scenarios_comparison_Performance_Diagram(str(pd_csv), "P", "R", opt) == []

    ts_csv = tmp_path / "Threshold_Skill.csv"
    pd.DataFrame(
        [
            {
                "Model": "M",
                "Threshold": 100.0,
                "ETS": np.nan,
                "CSI": np.nan,
                "HSS": np.nan,
                "POD": np.nan,
                "FAR": np.nan,
                "FBI": np.nan,
            }
        ]
    ).to_csv(ts_csv, index=False)
    assert fig_fv.make_scenarios_comparison_Threshold_Skill(str(ts_csv), "P", "R", opt) == []

    fss_csv = tmp_path / "FSS_Scale.csv"
    pd.DataFrame(
        [
            {
                "Model": "M",
                "Threshold": 100.0,
                "Threshold_Tag": "thr100",
                "Window": 1,
                "FSS": np.nan,
                "FSS_Useful": np.nan,
            }
        ]
    ).to_csv(fss_csv, index=False)
    assert fig_fv.make_scenarios_comparison_FSS_Scale(str(fss_csv), "P", "R", opt) == []

    rel_csv = tmp_path / "Reliability_Diagram.csv"
    pd.DataFrame(
        [
            {
                "Model": "M",
                "Threshold": 100.0,
                "Threshold_Tag": "thr100",
                "Bin_Lower": 0.0,
                "Bin_Upper": 0.1,
                "Forecast_Probability": np.nan,
                "Observed_Frequency": np.nan,
                "Count": 0,
                "Climatology": np.nan,
            }
        ]
    ).to_csv(rel_csv, index=False)
    assert fig_fv.make_scenarios_comparison_Reliability_Diagram(str(rel_csv), "P", "R", opt) == []

    rank_csv = tmp_path / "Rank_Histogram.csv"
    pd.DataFrame([{"Model": "M", "Rank": 0, "Frequency": np.nan, "Expected": 0.5}]).to_csv(rank_csv, index=False)
    assert fig_fv.make_scenarios_comparison_Rank_Histogram(str(rank_csv), "P", "R", opt) == []

    roc_csv = tmp_path / "ROC_Curve.csv"
    pd.DataFrame(
        [{"Model": "M", "Threshold": 100.0, "Threshold_Tag": "thr100", "POFD": np.nan, "POD": np.nan, "AUC": np.nan}]
    ).to_csv(roc_csv, index=False)
    assert fig_fv.make_scenarios_comparison_ROC_Curve(str(roc_csv), "P", "R", opt) == []


def test_p3_7_lead_time_grid_metric_mean_mass_weight(tmp_path: Path):
    casedir = tmp_path / "case"
    (casedir / "data").mkdir(parents=True)
    (casedir / "metrics").mkdir(parents=True)
    (casedir / "scores").mkdir(parents=True)
    lat = np.array([0.0, 60.0])
    lon = np.array([0.0])
    times = pd.date_range("2026-01-01", periods=1, freq="D")
    ref = xr.DataArray(
        np.array([[[10.0], [1.0]]]),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": lat, "lon": lon},
        name="tp",
    )
    vals = xr.DataArray(np.array([[2.0], [8.0]]), dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    ref.to_netcdf(casedir / "data" / "Precipitation_ref_ERA5_tp.nc")
    vals.rename("RMSE").to_netcdf(casedir / "metrics" / "Precipitation_ref_ERA5_sim_IFS_24h_RMSE.nc")
    vals.rename("RMSE").to_netcdf(casedir / "scores" / "Precipitation_ref_ERA5_sim_IFS_24h_RMSE.nc")

    class _Handler:
        weight = "mass"

        def _ref_data_path(self, cdir, item, ref_source, ref_varname, sim_source):
            return str(Path(cdir) / "data" / f"{item}_ref_{ref_source}_{ref_varname}.nc")

    h = _Handler()
    metric_val = _grid_metric_mean(h, str(casedir), "Precipitation", "ERA5", "IFS_24h", "tp", "RMSE")
    score_val = float(_grid_score_mean(h, str(casedir), "Precipitation", "ERA5", "IFS_24h", "tp", "RMSE"))
    np.testing.assert_allclose(metric_val, score_val, rtol=1e-12)


def test_p3_12_deterministic_only_prob_plots_warn_and_skip_empty_dirs(tmp_path: Path, caplog):
    casedir = tmp_path / "case"
    data_dir = casedir / "data"
    data_dir.mkdir(parents=True)
    times = pd.date_range("2026-12-20", periods=2, freq="D")
    da = xr.DataArray(
        np.ones((2, 2, 2)), dims=("time", "lat", "lon"), coords={"time": times, "lat": [0, 1], "lon": [0, 1]}
    ).rename("tp")
    da.to_netcdf(data_dir / "Precipitation_ref_ERA5_tp.nc")
    da.to_netcdf(data_dir / "Precipitation_sim_DET_tp.nc")
    sim_nml, ref_nml = _make_nml(["DET"])
    h = _ForecastHarness()
    opt = {"saving_format": "png", "dpi": 50}
    with caplog.at_level(logging.WARNING):
        for name in ("Reliability_Diagram", "Rank_Histogram", "ROC_Curve"):
            getattr(h, f"scenarios_{name}_comparison")(
                str(casedir), sim_nml, ref_nml, ["Precipitation"], [], ["RMSE"], opt
            )
            assert not (casedir / "comparisons" / name).exists()
    assert sum("deterministic sim" in r.message for r in caplog.records) == 3


def test_perf_fss_scale_integral_matches_rolling():
    from openbench.core._comparison_forecast import _fss_scale_integral

    rng = np.random.default_rng(123)
    s_np = rng.standard_normal((5, 7, 9))
    o_np = rng.standard_normal((5, 7, 9))
    s_np[rng.random(s_np.shape) < 0.25] = np.nan
    o_np[rng.random(o_np.shape) < 0.25] = np.nan
    s_np[0] = np.nan  # all-NaN slice
    coords = {"time": pd.date_range("2026-01-01", periods=5, freq="D"), "lat": np.arange(7), "lon": np.arange(9)}
    # Non-canonical dim order (lat, time, lon)
    s_da = xr.DataArray(s_np, dims=("time", "lat", "lon"), coords=coords).transpose("lat", "time", "lon")
    o_da = xr.DataArray(o_np, dims=("time", "lat", "lon"), coords=coords).transpose("lat", "time", "lon")
    windows = [1, 3, 5, 7, 11]  # includes oversized window > 7
    thr = 0.0

    valid = np.isfinite(s_da) & np.isfinite(o_da)
    bs = (s_da >= thr).astype("float64").where(valid)
    bo = (o_da >= thr).astype("float64").where(valid)
    ref_base = float(bo.mean(skipna=True).values)
    got_base, got_fss = _fss_scale_integral(s_da, o_da, thr, windows)
    np.testing.assert_allclose(got_base, ref_base, rtol=0, atol=1e-14)
    for w in windows:
        if w > 1:
            fs = bs.rolling(lat=w, lon=w, center=True, min_periods=1).mean()
            fo = bo.rolling(lat=w, lon=w, center=True, min_periods=1).mean()
        else:
            fs, fo = bs, bo
        num = float(((fs - fo) ** 2).where(valid).sum().values)
        den = float((fs**2 + fo**2).where(valid).sum().values)
        ref = (den - num) / den if den > 0 else float("nan")
        np.testing.assert_allclose(got_fss[w], ref, rtol=0, atol=1e-14, equal_nan=True)


def test_perf_metrics_fss_integral_and_dask_fallback():
    from openbench.core.metrics import metrics

    m = metrics()
    rng = np.random.default_rng(7)
    s_np = rng.standard_normal((4, 6, 8))
    o_np = rng.standard_normal((4, 6, 8))
    s_np[rng.random(s_np.shape) < 0.2] = np.nan
    o_np[rng.random(o_np.shape) < 0.2] = np.nan
    s_np[0, 0, :] = np.nan
    s_da = xr.DataArray(s_np, dims=("time", "lat", "lon"))
    o_da = xr.DataArray(o_np, dims=("time", "lat", "lon"))
    valid = np.isfinite(s_da) & np.isfinite(o_da)
    bs = (s_da >= 0.1).astype("float64").where(valid)
    bo = (o_da >= 0.1).astype("float64").where(valid)

    for win in (2, 3, 4, 5, 9):
        fs = bs.rolling(lat=win, lon=win, center=True, min_periods=1).mean()
        fo = bo.rolling(lat=win, lon=win, center=True, min_periods=1).mean()
        num = ((fs - fo) ** 2).sum(dim="time")
        den = (fs**2 + fo**2).sum(dim="time")
        ref = xr.where(den > 0, 1.0 - num / den, np.nan)

        np.testing.assert_allclose(
            m.FSS(s_da, o_da, threshold=0.1, window=win).values, ref.values, atol=1e-13, equal_nan=True
        )
        # Time-chunked dask uses integral-image path
        s_tc = s_da.chunk({"time": 2})
        o_tc = o_da.chunk({"time": 2})
        got_tc = m.FSS(s_tc, o_tc, threshold=0.1, window=win)
        assert hasattr(got_tc.data, "dask")
        np.testing.assert_allclose(got_tc.compute().values, ref.values, atol=1e-13, equal_nan=True)
        # Spatially-chunked dask falls back to rolling
        s_sc = s_da.chunk({"lat": 3, "lon": 4})
        o_sc = o_da.chunk({"lat": 3, "lon": 4})
        got_sc = m.FSS(s_sc, o_sc, threshold=0.1, window=win)
        assert hasattr(got_sc.data, "dask")
        np.testing.assert_allclose(got_sc.compute().values, ref.values, atol=1e-13, equal_nan=True)


def test_perf_metrics_crps_vectorized_equivalence():
    from openbench.core.metrics import metrics

    m = metrics()
    rng = np.random.default_rng(99)

    def _ref_crps(s_da, o_da, ens_dim="member"):
        s_a, o_a = xr.align(s_da, o_da, join="inner")
        s_t = s_a.transpose(*o_a.dims, ens_dim).values.astype(np.float64)
        o_v = o_a.values.astype(np.float64)
        out = np.full(o_v.shape, np.nan, dtype=np.float64)
        for idx in np.ndindex(o_v.shape):
            ov = o_v[idx]
            if not np.isfinite(ov):
                continue
            ev = s_t[idx]
            x = np.sort(ev[np.isfinite(ev)])
            k = x.size
            if k == 0:
                continue
            term1 = np.mean(np.abs(x - ov))
            ii = np.arange(1, k + 1, dtype=np.float64)
            term2 = np.sum((2.0 * ii - k - 1.0) * x) / (k * k)
            out[idx] = term1 - term2
        return xr.DataArray(out, dims=o_a.dims, coords=o_a.coords).mean(dim="time", skipna=True)

    # All-finite, partial-NaN + inf, permuted dims, m=1, m=0
    cases = [
        ("all_finite", rng.normal(size=(4, 3, 5, 6)), rng.normal(size=(4, 3, 5)), ("time", "lat", "lon", "member")),
        (
            "partial_nan_inf",
            rng.normal(size=(4, 3, 5, 6)),
            rng.normal(size=(4, 3, 5)),
            ("time", "lat", "lon", "member"),
        ),
        ("permuted", rng.normal(size=(6, 4, 5, 3)), rng.normal(size=(4, 3, 5)), ("member", "time", "lon", "lat")),
        ("m1", rng.normal(size=(4, 3, 5, 1)), rng.normal(size=(4, 3, 5)), ("time", "lat", "lon", "member")),
        ("m0", np.empty((4, 3, 5, 0)), rng.normal(size=(4, 3, 5)), ("time", "lat", "lon", "member")),
    ]
    for name, s_np, o_np, dims_s in cases:
        if name == "partial_nan_inf":
            s_np = s_np.copy()
            o_np = o_np.copy()
            s_np[rng.random(s_np.shape) < 0.3] = np.nan
            s_np[0, 0, 0, 0] = np.inf
            s_np[0, 0, 0, 1] = -np.inf
            s_np[1, 1, 1, :] = np.nan
            o_np[2, 2, 2] = np.nan
        s_da = xr.DataArray(s_np, dims=dims_s)
        o_da = xr.DataArray(o_np, dims=("time", "lat", "lon"))
        ref = _ref_crps(s_da, o_da)
        got = m.CRPS(s_da, o_da)
        np.testing.assert_allclose(got.transpose(*ref.dims).values, ref.values, rtol=1e-13, atol=1e-13, equal_nan=True)
        if name == "partial_nan_inf":
            s_d = s_da.chunk({"time": 2, "member": 2})
            o_d = o_da.chunk({"time": 2})
            got_d = m.CRPS(s_d, o_d)
            assert hasattr(got_d.data, "dask")
            np.testing.assert_allclose(
                got_d.compute().transpose(*ref.dims).values, ref.values, rtol=1e-13, atol=1e-13, equal_nan=True
            )


def test_perf_coalesce_duplicate_times_localized_variants():
    import cftime

    from openbench.data._processing_time_integrity import coalesce_duplicate_times

    # 1. Sparse eager (1 dup / 50 steps) + inf replaced by finite
    times = pd.date_range("2026-01-01", periods=50, freq="D")
    times_dup = times.insert(20, times[20])
    vals = np.arange(51, dtype=np.float64)[:, None] * np.ones((1, 2))
    vals[20, 0] = np.nan
    vals[20, 1] = np.inf
    vals[21, 0] = 999.0
    vals[21, 1] = 888.0
    da_sparse = xr.DataArray(
        vals, dims=("time", "lat"), coords={"time": times_dup, "lat": [0.0, 1.0]}, attrs={"unit": "m"}
    )
    out_sparse = coalesce_duplicate_times(da_sparse)
    assert out_sparse.sizes["time"] == 50
    np.testing.assert_allclose(out_sparse.values[20], [999.0, 888.0])
    assert out_sparse.attrs["unit"] == "m"

    # 2. Sparse dask preserves laziness and matches eager
    da_sparse_d = da_sparse.chunk({"time": 10})
    out_sparse_d = coalesce_duplicate_times(da_sparse_d)
    assert hasattr(out_sparse_d.data, "dask")
    np.testing.assert_allclose(out_sparse_d.compute().values, out_sparse.values, equal_nan=True)

    # 3. Dense all-duplicate (2x and 3x) eager & dask
    t_dense = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-01", "2026-01-02", "2026-01-01", "2026-01-02"])
    v_dense = np.array([[np.nan], [np.nan], [np.inf], [2.0], [1.0], [9.0]], dtype=np.float32)
    da_dense = xr.DataArray(v_dense, dims=("time", "lat"), coords={"time": t_dense, "lat": [0.0]})
    out_dense = coalesce_duplicate_times(da_dense)
    np.testing.assert_allclose(out_dense.values[:, 0], [1.0, 2.0])
    out_dense_d = coalesce_duplicate_times(da_dense.chunk({"time": 2}))
    assert hasattr(out_dense_d.data, "dask")
    np.testing.assert_allclose(out_dense_d.compute().values[:, 0], [1.0, 2.0])

    # 4. Non-axis-0 time dimension ("lat", "time")
    da_t1 = da_sparse.transpose("lat", "time")
    out_t1 = coalesce_duplicate_times(da_t1)
    assert out_t1.dims == ("lat", "time")
    np.testing.assert_allclose(out_t1.values[:, 20], [999.0, 888.0])

    # 5. cftime & unsorted timestamps
    cf_times = [
        cftime.DatetimeNoLeap(2026, 2, 28),
        cftime.DatetimeNoLeap(2026, 3, 1),
        cftime.DatetimeNoLeap(2026, 2, 28),
    ]
    da_cf = xr.DataArray(
        np.array([[np.nan], [5.0], [3.0]]), dims=("time", "lat"), coords={"time": cf_times, "lat": [0.0]}
    )
    out_cf = coalesce_duplicate_times(da_cf)
    assert out_cf.sizes["time"] == 2
    np.testing.assert_allclose(out_cf.values[:, 0], [3.0, 5.0])


def test_perf_rank_histogram_single_pass_mask(tmp_path: Path, caplog):
    casedir = tmp_path / "case"
    data_dir = casedir / "data"
    data_dir.mkdir(parents=True)
    times = pd.date_range("2026-12-20", periods=2, freq="D")
    o = xr.DataArray(
        np.ones((2, 2, 2)), dims=("time", "lat", "lon"), coords={"time": times, "lat": [0, 1], "lon": [0, 1]}
    ).rename("tp")
    s_vals = np.broadcast_to(np.arange(3, dtype=float)[None, None, None, :], (2, 2, 2, 3)).copy()
    s_vals[0, 0, 0, 1] = np.nan  # partial missing
    s_vals[0, 0, 1, :] = np.nan  # all missing
    s = xr.DataArray(
        s_vals,
        dims=("time", "lat", "lon", "member"),
        coords={"time": times, "lat": [0, 1], "lon": [0, 1], "member": [0, 1, 2]},
    ).rename("tp")
    o.to_netcdf(data_dir / "Precipitation_ref_ERA5_tp.nc")
    s.to_netcdf(data_dir / "Precipitation_sim_ENS_tp.nc")
    sim_nml, ref_nml = _make_nml(["ENS"])
    h = _ForecastHarness()
    opt = {"saving_format": "png", "dpi": 50}
    with caplog.at_level(logging.WARNING):
        h.scenarios_Rank_Histogram_comparison(str(casedir), sim_nml, ref_nml, ["Precipitation"], [], ["RMSE"], opt)
    csv_path = casedir / "comparisons" / "Rank_Histogram" / "Rank_Histogram_Precipitation_ERA5.csv"
    df = pd.read_csv(csv_path)
    assert int(df["Count"].sum()) == 6  # 8 total - 1 partial - 1 all-missing
    assert any("excluded 1 sample(s)" in r.message for r in caplog.records)


def test_perf_lead_time_skill_mass_weight_cache(tmp_path: Path, monkeypatch):
    import openbench.core._comparison_lead_time as lt_mod

    casedir = tmp_path / "case"
    (casedir / "data").mkdir(parents=True)
    (casedir / "metrics").mkdir(parents=True)
    (casedir / "scores").mkdir(parents=True)
    lat = np.array([0.0, 60.0])
    lon = np.array([0.0])
    times = pd.date_range("2026-01-01", periods=1, freq="D")
    ref_path = casedir / "data" / "Precipitation_ref_ERA5_tp.nc"
    xr.DataArray(
        np.array([[[10.0], [1.0]]]),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": lat, "lon": lon},
        name="tp",
    ).to_netcdf(ref_path)
    vals = xr.DataArray(np.array([[2.0], [8.0]]), dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    for lead in ("24h", "48h"):
        vals.rename("RMSE").to_netcdf(casedir / "metrics" / f"Precipitation_ref_ERA5_sim_IFS_{lead}_RMSE.nc")
        vals.rename("bias").to_netcdf(casedir / "metrics" / f"Precipitation_ref_ERA5_sim_IFS_{lead}_bias.nc")
        vals.rename("KGE").to_netcdf(casedir / "scores" / f"Precipitation_ref_ERA5_sim_IFS_{lead}_KGE.nc")

    open_counts: dict[str, int] = {}
    real_open = lt_mod.open_nc_dataset

    def _spy_open(opener, path, *args, **kwargs):
        key = str(Path(path).resolve())
        open_counts[key] = open_counts.get(key, 0) + 1
        return real_open(opener, path, *args, **kwargs)

    import openbench.core._comparison_helpers as helpers_mod

    monkeypatch.setattr(lt_mod, "open_nc_dataset", _spy_open)
    monkeypatch.setattr(helpers_mod, "open_nc_dataset", _spy_open)
    import openbench.core.comparison as comp_mod

    monkeypatch.setattr(comp_mod, "make_scenarios_comparison_Lead_Time_Skill", lambda *a, **kw: None, raising=False)

    class _LeadHarness(lt_mod.LeadTimeSkillComparisonMixin):
        weight = "mass"

        def _ref_data_path(self, cdir, item, ref_source, ref_varname, sim_source):
            return str(Path(cdir) / "data" / f"{item}_ref_{ref_source}_{ref_varname}.nc")

    sim_nml, ref_nml = _make_nml(["IFS_24h", "IFS_48h"])
    _LeadHarness().scenarios_Lead_Time_Skill_comparison(
        str(casedir), sim_nml, ref_nml, ["Precipitation"], ["KGE"], ["RMSE", "bias"], {}
    )
    assert open_counts[str(ref_path.resolve())] == 1
    csv_path = casedir / "comparisons" / "Lead_Time_Skill" / "Lead_Time_Skill_Precipitation_ERA5.csv"
    df = pd.read_csv(csv_path)
    assert len(df) == 6
    expected = _grid_metric_mean(_LeadHarness(), str(casedir), "Precipitation", "ERA5", "IFS_24h", "tp", "RMSE")
    got = float(df.loc[(df["Sim_Source"] == "IFS_24h") & (df["Metric"] == "RMSE"), "Value"].iloc[0])
    np.testing.assert_allclose(got, expected, rtol=1e-12)
