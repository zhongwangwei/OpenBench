"""Regression tests for Round 11 deep review and CLI guidance findings."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from click.testing import CliRunner

import openbench.core.comparison  # noqa: F401
from openbench.cli._options import TIM_RES_TYPE
from openbench.cli._profile_rescue import (
    _prompt_grid_dataset_choice_profile,
    _prompt_profile_variables_for_child,
    _prompt_standard_variable_name,
)
from openbench.cli._project_wizard import choose_project
from openbench.cli._reference_wizard import new_reference
from openbench.cli._register import _check_canonical_variable_conflicts
from openbench.cli.check import data_file_findings
from openbench.cli.main import cli
from openbench.config.loader import _validated_optional_tim_res
from openbench.core._comparison_common import CommonComparisonMixin
from openbench.core._comparison_forecast import (
    ForecastVerificationComparisonMixin,
    _fss_scale_integral,
)
from openbench.core.metrics import _crps_block, metrics
from openbench.data import _preview_cache
from openbench.data import forecast as fc
from openbench.data._processing_time_integrity import coalesce_duplicate_times
from openbench.data._processing_transforms import monthly_date_bounds
from openbench.data.sim_scanner import _derive_case_label
from openbench.visualization import Fig_Forecast_Verification as fig_fv
from openbench.visualization.only_drawing import ComparisonProcessing_only_drawing


class _ForecastHarness(ForecastVerificationComparisonMixin, CommonComparisonMixin):
    def __init__(self, threshold=None, fss_window=None):
        self.forecast_threshold = threshold
        self.fss_window = fss_window
        self.time_alignment = "intersection"
        self.unified_mask = True


def _write_case_nc(
    casedir: Path,
    item: str,
    ref_name: str,
    sim_name: str,
    ref_da: xr.DataArray,
    sim_da: xr.DataArray,
    *,
    extra_sim_vars: dict[str, xr.DataArray] | None = None,
):
    data_dir = casedir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    ref_ds = xr.Dataset({"obs": ref_da})
    sim_ds = xr.Dataset({"sim": sim_da, **(extra_sim_vars or {})})
    ref_ds.to_netcdf(data_dir / f"{item}_ref_{ref_name}_obs.nc")
    sim_ds.to_netcdf(data_dir / f"{item}_sim_{sim_name}_sim.nc")
    ref_nml = {
        "general": {f"{item}_ref_source": [ref_name]},
        item: {f"{ref_name}_varname": "obs", f"{ref_name}_data_type": "grid"},
    }
    sim_nml = {
        "general": {f"{item}_sim_source": [sim_name]},
        item: {f"{sim_name}_varname": "sim", f"{sim_name}_data_type": "grid"},
    }
    return ref_nml, sim_nml


# ---------------------------------------------------------------------------
# R11-P2-1 & R11-P3-11: partial-missing ensemble ROC & no 1.01 pseudo-row
# ---------------------------------------------------------------------------


def test_r11_p2_1_roc_partial_missing_exact_probabilities_and_no_sentinel(tmp_path):
    times = pd.date_range("2026-01-01", periods=2, freq="D")
    # Grid A (t=0): obs=1, 4 finite members with 1 >= 0.5 -> prob = 0.25
    # Grid B (t=1): obs=0, 3 finite + 1 NaN member with 1 >= 0.5 -> prob = 1/3
    ref = xr.DataArray(
        np.array([[[1.0]], [[0.0]]]),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": [0.0], "lon": [0.0]},
    )
    sim = xr.DataArray(
        np.array(
            [
                [[[1.0]], [[0.0]], [[0.0]], [[0.0]]],
                [[[1.0]], [[0.0]], [[0.0]], [[np.nan]]],
            ]
        ),
        dims=("time", "member", "lat", "lon"),
        coords={"time": times, "member": [0, 1, 2, 3], "lat": [0.0], "lon": [0.0]},
    )
    ref_nml, sim_nml = _write_case_nc(tmp_path, "Precipitation", "Ref", "Ens", ref, sim)
    h = _ForecastHarness(threshold=0.5)
    h.scenarios_ROC_Curve_comparison(
        str(tmp_path), sim_nml, ref_nml, ["Precipitation"], {}, {}, {"saving_format": "png", "dpi": 72}
    )
    csv_path = tmp_path / "comparisons" / "ROC_Curve" / "ROC_Curve_Precipitation_Ref.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    # No pseudo-threshold 1.01 row
    assert not np.isclose(df["Probability_Threshold"].to_numpy(dtype=float), 1.01).any()
    # Exact probability 1/3 is scanned, so AUC must be 0.0 (positive 0.25 < negative 1/3)
    assert np.isclose(df["AUC"].iloc[0], 0.0, atol=1e-12)
    assert any(np.isclose(df["Probability_Threshold"].to_numpy(dtype=float), 1.0 / 3.0, atol=1e-9))


# ---------------------------------------------------------------------------
# R11-P2-2 & R11-P3-12: only_drawing handles legal empty ROC/Rank outputs
# ---------------------------------------------------------------------------


def _make_drawer(casedir: Path, threshold: float = 0.5) -> ComparisonProcessing_only_drawing:
    return ComparisonProcessing_only_drawing(
        {
            "general": {
                "time_alignment": "intersection",
                "compare_grid_res": 1.0,
                "compare_tim_res": "Day",
                "basedir": str(casedir.parent),
                "basename": casedir.name,
                "forecast_threshold": threshold,
            }
        },
        [],
        [],
    )


def test_r11_p2_2_only_drawing_skips_degenerate_roc_and_all_partial_rank(tmp_path, caplog):
    times = pd.date_range("2026-01-01", periods=2, freq="D")
    # Obs all >= 0.5 -> degenerate ROC
    ref = xr.DataArray(
        np.full((2, 2, 2), 10.0),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    # Every sample has 1 NaN member -> legal empty Rank_Histogram
    sim_vals = np.full((2, 3, 2, 2), 5.0)
    sim_vals[:, 2, :, :] = np.nan
    sim = xr.DataArray(
        sim_vals,
        dims=("time", "member", "lat", "lon"),
        coords={"time": times, "member": [0, 1, 2], "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    ref_nml, sim_nml = _write_case_nc(tmp_path, "Precipitation", "Ref", "Ens", ref, sim)
    h = _ForecastHarness(threshold=0.5)
    h.scenarios_ROC_Curve_comparison(str(tmp_path), sim_nml, ref_nml, ["Precipitation"], {}, {}, {})
    h.scenarios_Rank_Histogram_comparison(str(tmp_path), sim_nml, ref_nml, ["Precipitation"], {}, {}, {})
    assert not (tmp_path / "comparisons" / "ROC_Curve").exists()
    assert not (tmp_path / "comparisons" / "Rank_Histogram").exists()

    drawer = _make_drawer(tmp_path, threshold=0.5)
    with caplog.at_level(logging.WARNING):
        drawer.scenarios_ROC_Curve_comparison(str(tmp_path), sim_nml, ref_nml, ["Precipitation"], {}, {}, {})
        drawer.scenarios_Rank_Histogram_comparison(str(tmp_path), sim_nml, ref_nml, ["Precipitation"], {}, {}, {})
    assert "Skipping ROC_Curve only_drawing" in caplog.text
    assert "Skipping Rank_Histogram only_drawing" in caplog.text


def test_r11_p3_12_only_drawing_checks_selected_data_array_for_ens_dim(tmp_path, caplog):
    times = pd.date_range("2026-01-01", periods=2, freq="D")
    ref = xr.DataArray(
        np.array([[[0.0, 1.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]]),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    # Selected variable "sim" is deterministic, while unrelated "aux" carries member dim.
    sim = ref.copy()
    aux = xr.DataArray(np.ones((2, 3)), dims=("time", "member"), coords={"time": times, "member": [0, 1, 2]})
    ref_nml, sim_nml = _write_case_nc(tmp_path, "Precipitation", "Ref", "Det", ref, sim, extra_sim_vars={"aux": aux})
    drawer = _make_drawer(tmp_path, threshold=0.5)
    with caplog.at_level(logging.WARNING):
        drawer.scenarios_Reliability_Diagram_comparison(str(tmp_path), sim_nml, ref_nml, ["Precipitation"], {}, {}, {})
    assert "deterministic-only" in caplog.text


# ---------------------------------------------------------------------------
# R11-P2-3 & R11-P3-7: _fss_scale_integral broadcast & zero-size guard
# ---------------------------------------------------------------------------


def test_r11_p2_3_fss_scale_integral_broadcasts_static_and_extra_dims():
    times = pd.date_range("2026-01-01", periods=3, freq="D")
    o = xr.DataArray(
        np.array([[[0.0, 1.0], [1.0, 0.0]], [[1.0, 1.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 1.0]]]),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    s_static = xr.DataArray(
        np.array([[1.0, 1.0], [0.0, 0.0]]),
        dims=("lat", "lon"),
        coords={"lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    base_rate, fss = _fss_scale_integral(s_static, o, 0.5, [1, 3])
    assert np.isclose(base_rate, 0.5)
    assert np.isfinite(fss[1]) and np.isfinite(fss[3])

    s_extra = s_static.expand_dims(height=[2.0])
    base_rate_e, fss_e = _fss_scale_integral(s_extra, o, 0.5, [1, 3])
    assert np.isclose(base_rate_e, base_rate)
    assert np.isclose(fss_e[1], fss[1])
    assert np.isclose(fss_e[3], fss[3])


def test_r11_p3_7_fss_scale_integral_empty_grid_returns_nan():
    o = xr.DataArray(np.empty((2, 0, 3)), dims=("time", "lat", "lon"))
    s = o.copy()
    br, fss = _fss_scale_integral(s, o, 0.5, [1, 3])
    assert np.isnan(br)
    assert np.isnan(fss[1]) and np.isnan(fss[3])


# ---------------------------------------------------------------------------
# R11-P2-4 & R11-P2-5: coalesce_duplicate_times dask finite parity & >16 segs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [None, {"time": 2}, {"time": 3}])
def test_r11_p2_4_coalesce_nan_inf_finite_parity(chunk):
    times = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-01", "2025-01-02", "2025-01-01"])
    da = xr.DataArray(
        [[np.nan], [np.inf], [np.inf], [2.0], [5.0]],
        dims=("time", "x"),
        coords={"time": times, "x": [0]},
    )
    if chunk is not None:
        pytest.importorskip("dask")
        da = da.chunk(chunk)
    res = coalesce_duplicate_times(da).compute().values.ravel()
    # First entry: NaN -> Inf (ignored) -> 5.0 (accepted)
    # Second entry: Inf -> 2.0 (accepted)
    np.testing.assert_allclose(res, [5.0, 2.0])


def test_r11_p2_4_coalesce_nan_to_inf_stays_nan():
    pytest.importorskip("dask")
    times = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-01", "2025-01-02"])
    da = xr.DataArray([[np.nan], [np.nan], [np.inf], [2.0]], dims=("time", "x"), coords={"time": times, "x": [0]})
    eager = coalesce_duplicate_times(da).values.ravel()
    lazy = coalesce_duplicate_times(da.chunk({"time": 2})).compute().values.ravel()
    assert np.isnan(eager[0]) and np.isnan(lazy[0])
    assert eager[1] == 2.0 and lazy[1] == 2.0


def test_r11_p2_5_coalesce_over_16_segments_matches_eager():
    pytest.importorskip("dask")
    base_times = pd.date_range("2025-01-01", periods=40, freq="D")
    dup_times = base_times[:18]
    times = base_times.append(dup_times)
    vals = np.arange(len(times), dtype=np.float64).reshape(-1, 1)
    vals[0, 0] = np.inf
    vals[40, 0] = 5.0
    vals[1, 0] = np.nan
    vals[41, 0] = np.inf
    da = xr.DataArray(vals, dims=("time", "x"), coords={"time": times, "x": [0]})
    eager = coalesce_duplicate_times(da).values.ravel()
    lazy = coalesce_duplicate_times(da.chunk({"time": 10})).compute().values.ravel()
    assert lazy[0] == 5.0
    assert np.isnan(lazy[1])
    np.testing.assert_array_equal(np.isnan(eager), np.isnan(lazy))
    np.testing.assert_allclose(eager, lazy, equal_nan=True)


# ---------------------------------------------------------------------------
# R11-P3-1: monthly_date_bounds half-open midnight clip in check.py
# ---------------------------------------------------------------------------


def test_r11_p3_1_monthly_half_open_midnight_not_flagged_missing(tmp_path):
    for m in (6,):
        xr.Dataset({"p": ("t", [1.0])}).to_netcdf(tmp_path / f"sim_2012-{m:02d}.nc")
    dr = ["2012-06-01 00:00:00", "2012-07-01 00:00:00"]
    lo, hi = monthly_date_bounds(2012, 2012, dr)
    assert lo == pd.Timestamp("2012-06-01 00:00:00")
    assert hi == pd.Timestamp("2012-06-30 23:59:59.999999")
    errs, warns = data_file_findings(
        "Simulation",
        str(tmp_path),
        prefix="sim_",
        suffix="",
        data_groupby="Month",
        years=[2012],
        date_range=dr,
        mode="quick",
        strict=True,
    )
    assert errs == []
    assert warns == []


# ---------------------------------------------------------------------------
# R11-P3-2: high-precision threshold tag disambiguation
# ---------------------------------------------------------------------------


def test_r11_p3_2_threshold_groups_disambiguates_13_digit_thresholds():
    df = pd.DataFrame(
        {
            "Threshold": [0.1234567890123, 0.1234567890124],
            "Threshold_Tag": ["thr0p123457", "thr0p123457"],
        }
    )
    groups = fig_fv._threshold_groups(df)
    assert len(groups) == 2
    assert groups[0][1] != groups[1][1]
    assert groups[0][2] != groups[1][2]


# ---------------------------------------------------------------------------
# R11-P3-4, P3-5, P3-6: _crps_block m=0 broadcast & metrics.FSS dim order
# ---------------------------------------------------------------------------


def test_r11_p3_4_crps_block_zero_members_broadcasts_shape():
    ens = np.empty((4, 3, 0), dtype=np.float64)
    obs = np.ones((4, 1), dtype=np.float64)
    res = _crps_block(ens, obs)
    assert res.shape == (4, 3)
    assert np.isnan(res).all()


def test_r11_p3_6_metrics_fss_preserves_input_dim_order():
    times = pd.date_range("2026-01-01", periods=2, freq="D")
    arr = np.array([[[0.0, 1.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]])
    s = xr.DataArray(arr, dims=("time", "lon", "lat"), coords={"time": times, "lon": [0.0, 1.0], "lat": [0.0, 1.0]})
    o = s.copy()
    out = metrics().FSS(s, o, threshold=0.5, window=3)
    assert out.dims == ("lon", "lat")


# ---------------------------------------------------------------------------
# R11-P3-13: Nhour accepted by loader and CLI TIM_RES_TYPE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw,expected", [("12hour", "12Hour"), ("48Hour", "48Hour"), ("2HOUR", "2Hour")])
def test_r11_p3_13_nhour_accepted_by_loader_and_cli(raw, expected):
    assert _validated_optional_tim_res(raw, "tim_res") == expected
    assert TIM_RES_TYPE.convert(raw, None, None) == expected


# ---------------------------------------------------------------------------
# CLI-P2-1: project wizard preserves mode/variables/cores on back
# ---------------------------------------------------------------------------


def test_cli_p2_1_project_wizard_preserves_draft_on_back(tmp_path, monkeypatch):
    cfg = SimpleNamespace(
        project=SimpleNamespace(
            name="Demo",
            output_dir=str(tmp_path / "out"),
            years=[2020, 2021],
            num_cores=2,
            only_drawing=False,
            force=False,
        ),
        evaluation=SimpleNamespace(variables=["Precipitation", "Temperature"]),
        comparison=SimpleNamespace(enabled=False),
        reference=SimpleNamespace(zenodo=False),
        simulation={"SimA": {}},
    )
    monkeypatch.setattr("openbench.cli._project_wizard._choose_config", lambda: cfg)
    monkeypatch.setattr("openbench.cli._project_wizard.require_bare", lambda _arg: None)

    runner = CliRunner()

    @cli.command("_test_choose_proj")
    def _cmd():
        res = choose_project(run=True)
        assert res is not None
        out_cfg, mode = res
        assert mode == "dry-run"
        assert out_cfg.evaluation.variables == ["Temperature"]
        assert out_cfg.project.num_cores == 4

    try:
        # Select Temperature, dry-run, 4 cores, then at review go back to cores -> mode, accept defaults.
        inputs = "Temperature\ndry-run\n4\nback\nback\n\n\nyes\n"
        result = runner.invoke(cli, ["_test_choose_proj"], input=inputs)
        assert result.exit_code == 0, result.output
    finally:
        cli.commands.pop("_test_choose_proj", None)


# ---------------------------------------------------------------------------
# CLI-P2-2: guided dry-run enables preview_cache read_only
# ---------------------------------------------------------------------------


def test_cli_p2_2_guided_dry_run_sets_preview_cache_read_only(tmp_path, monkeypatch):
    cfg = SimpleNamespace(
        project=SimpleNamespace(
            name="Demo",
            output_dir=str(tmp_path / "out"),
            years=[2020, 2021],
            num_cores=1,
            only_drawing=False,
            force=False,
            time_alignment="intersection",
            unified_mask=True,
        ),
        evaluation=SimpleNamespace(variables=["Precipitation"]),
        comparison=SimpleNamespace(enabled=False),
        reference=SimpleNamespace(sources={"Precipitation": ["Ref"]}, zenodo=False),
        simulation={"SimA": SimpleNamespace(root_dir=str(tmp_path))},
        metrics=[],
    )
    observed = {}
    monkeypatch.setattr("openbench.cli._project_wizard.choose_project", lambda run=True: (cfg, "dry-run"))
    monkeypatch.setattr("openbench.cli.run._expand_config_paths", lambda c: None)
    monkeypatch.setattr("openbench.cli.run._run_static_preflight", lambda c, **kw: None)
    monkeypatch.setattr("openbench.cli.run.simulation_root_errors", lambda c: [])
    monkeypatch.setattr("openbench.cli.run._simulation_fulllist_errors", lambda c: [])
    monkeypatch.setattr("openbench.cli.run._resolve_references_for_run", lambda c: [])
    monkeypatch.setattr("openbench.cli.run._run_model_preflight", lambda c, **kw: None)
    monkeypatch.setattr("openbench.config.zenodo.prepare_zenodo", lambda c, **kw: c)

    def _capture(c, r):
        observed["read_only"] = _preview_cache.read_only.get()

    monkeypatch.setattr("openbench.cli.run._validate_data_files_dry_run", _capture)
    res = CliRunner().invoke(cli, ["run"])
    assert res.exit_code == 0, res.output
    assert observed.get("read_only") is True
    assert _preview_cache.read_only.get() is False


# ---------------------------------------------------------------------------
# CLI-P2-4: _derive_case_label resolves relative history / ./history / ../history
# ---------------------------------------------------------------------------


def test_cli_p2_4_derive_case_label_relative_paths(tmp_path, monkeypatch):
    from pathlib import PurePosixPath

    case_dir = tmp_path / "MyModel"
    hist_dir = case_dir / "history"
    hist_dir.mkdir(parents=True)
    sibling = case_dir / "other"
    sibling.mkdir()

    monkeypatch.chdir(case_dir)
    assert _derive_case_label(Path("history"), Path("history")) == "MyModel"
    assert _derive_case_label(Path("./history"), Path("./history")) == "MyModel"
    monkeypatch.chdir(sibling)
    assert _derive_case_label(Path("../history"), Path("../history")) == "MyModel"
    assert _derive_case_label(PurePosixPath("/remote"), PurePosixPath("/remote/B/history")) == "B"

    # Inner symlink preserves the logical parent case label (does not resolve through symlink).
    external = tmp_path / "external_out"
    external.mkdir()
    link_case = tmp_path / "CaseA"
    link_case.mkdir()
    link_hist = link_case / "history"
    link_hist.symlink_to(external)
    assert _derive_case_label(link_case, link_hist) == "CaseA"


# ---------------------------------------------------------------------------
# CLI-P2-5 & CLI-P2-6: file_per_init_step length-1 step squeeze & cftime step-dim
# ---------------------------------------------------------------------------


def test_cli_p2_5_file_per_init_step_squeezes_length_1_step_dim(tmp_path):
    for step_h, val in ((12, 283.0), (24, 287.0)):
        ds = xr.Dataset(
            {"t2m": (("time", "step", "lat", "lon"), np.full((1, 1, 2, 2), val))},
            coords={
                "time": [pd.Timestamp("2026-01-01 00:00:00")],
                "step": [np.timedelta64(step_h, "h")],
                "lat": [0.0, 1.0],
                "lon": [0.0, 1.0],
            },
        )
        ds.to_netcdf(tmp_path / f"20260101000000-{step_h}h-fc.nc")
    layout, runs = fc.discover_forecast_runs(tmp_path, {"layout": "file_per_init_step"})
    assert layout == "file_per_init_step"
    binding = {"varname": "t2m", "varunit": "K"}
    project = SimpleNamespace(years=[2026, 2026], date_range=None)
    da, _unit, _deacc, _vt = fc._extract_variable_series(
        "file_per_init_step",
        runs,
        {"lead_window": [0, 24], "agg": "mean"},
        binding,
        "Temperature",
        project,
    )
    assert da is not None
    assert da.dims == ("time", "lat", "lon")
    np.testing.assert_allclose(da.values, 285.0)


def test_cli_p2_6_file_per_init_noleap_scalar_time_step_dim(tmp_path):
    cftime = pytest.importorskip("cftime")
    init_cf = cftime.DatetimeNoLeap(2024, 2, 28, 0, 0, 0)
    ds = xr.Dataset(
        {"t2m": (("step", "lat", "lon"), np.array([[[280.0]], [[290.0]]]))},
        coords={
            "time": init_cf,
            "step": [0.0, 24.0],
            "lat": [0.0],
            "lon": [0.0],
        },
    )
    ds["step"].attrs["units"] = "hours"
    ds.to_netcdf(tmp_path / "fc_2024022800.nc")
    layout, runs = fc.discover_forecast_runs(tmp_path, {"layout": "file_per_init"})
    assert layout == "file_per_init"
    binding = {"varname": "t2m", "varunit": "K"}
    project = SimpleNamespace(years=[2024, 2024], date_range=["2024-03-01", "2024-03-05"])
    da, _unit, _deacc, vt = fc._extract_variable_series(
        "file_per_init",
        runs,
        {"lead_hours": 24},
        binding,
        "Temperature",
        project,
    )
    assert da is not None
    assert vt == [pd.Timestamp("2024-03-01 00:00:00")]


# ---------------------------------------------------------------------------
# CLI-P2-7..P2-10: wizard back, canonical dedup, profile fulllist, empty guard
# ---------------------------------------------------------------------------


def test_cli_p2_8_canonical_dedup_prompt_and_register():
    with pytest.raises(Exception, match="Conflicting variable names"):
        _check_canonical_variable_conflicts({"Runoff": {"varname": "a"}, "Total_Runoff": {"varname": "b"}})
    runner = CliRunner()

    @cli.command("_test_std_dedup")
    def _cmd():
        res = _prompt_standard_variable_name("demo", {"Runoff"}, default=None, allow_empty=False)
        assert res == "Precipitation"

    try:
        out = runner.invoke(cli, ["_test_std_dedup"], input="Total_Runoff\nPrecipitation\n")
        assert out.exit_code == 0, out.output
        assert "already exists" in out.output
    finally:
        cli.commands.pop("_test_std_dedup", None)


def test_cli_p2_9_new_reference_profile_saves_station_relative_fulllist(tmp_path, monkeypatch):
    from openbench.config.adapter import _resolve_root_relative_path

    stn_dir = tmp_path / "Reference" / "Station" / "Water" / "Runoff" / "MyStn"
    stn_dir.mkdir(parents=True)
    xr.Dataset({"q": ("time", [1.0, 2.0])}, coords={"time": pd.date_range("2020-01-01", periods=2)}).to_netcdf(
        stn_dir / "s1.nc"
    )
    (stn_dir / "list.csv").write_text("ID,lat,lon\nS1,0,0\n", encoding="utf-8")

    comp_dir = tmp_path / "Reference" / "Station" / "Composite" / "CompStn"
    comp_dir.mkdir(parents=True)
    xr.Dataset({"q": ("time", [1.0, 2.0])}, coords={"time": pd.date_range("2020-01-01", periods=2)}).to_netcdf(
        comp_dir / "s1.nc"
    )
    (comp_dir / "list.csv").write_text("ID,lat,lon\nS1,0,0\n", encoding="utf-8")

    runner = CliRunner()
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path / "Reference"))

    for label, target_dir, expected_rel, root_dir in (
        (
            "MyStnProf",
            stn_dir,
            "${OPENBENCH_REF_ROOT}/Station/Water/Runoff/MyStn/list.csv",
            str(tmp_path / "Reference" / "Station"),
        ),
        (
            "CompStnProf",
            comp_dir,
            "${OPENBENCH_REF_ROOT}/Station/Composite/CompStn/list.csv",
            str(comp_dir),
        ),
    ):
        captured = {}

        @cli.command(f"_test_new_ref_prof_{label}")
        def _cmd():
            captured["res"] = new_reference(lambda _n: None, profile=True)

        try:
            inputs = f"{label}\n{target_dir}\nstn\nDay\nlist.csv\nTotal_Runoff\nq\nmm day-1\nyes\n"
            out = runner.invoke(cli, [f"_test_new_ref_prof_{label}"], input=inputs)
            assert out.exit_code == 0, out.output
        finally:
            cli.commands.pop(f"_test_new_ref_prof_{label}", None)
        assert captured["res"] is not None
        assert captured["res"]["fulllist"] == expected_rel
        resolved = _resolve_root_relative_path(captured["res"]["fulllist"], root_dir)
        assert Path(resolved) == (target_dir / "list.csv").resolve()


def test_cli_p2_10_grid_dataset_choice_rejects_blank_first_multivar(tmp_path, monkeypatch):
    ds_dir = tmp_path / "Grid" / "LowRes" / "Water" / "Runoff" / "DemoSet" / "v1"
    ds_dir.mkdir(parents=True)
    xr.Dataset(
        {
            "ro": (("time", "lat", "lon"), np.ones((2, 2, 2))),
            "et": (("time", "lat", "lon"), np.ones((2, 2, 2))),
        },
        coords={"time": pd.date_range("2020-01-01", periods=2), "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    ).to_netcdf(ds_dir / "demo_2020.nc")

    runner = CliRunner()

    @cli.command("_test_ds_choice")
    def _cmd():
        prof_name, prof = _prompt_grid_dataset_choice_profile(
            "Grid/LowRes/Water/Runoff/DemoSet",
            ("Grid", "LowRes", "Water", "Runoff", "DemoSet"),
            tmp_path,
        )
        assert prof_name == "DemoSet"
        assert "Total_Runoff" in prof["variables"]

    try:
        # Blank at index=0 is rejected; then Total_Runoff/ro/mm/blank finishes cleanly.
        inputs = "DemoSet\n1\n*.nc\n\nTotal_Runoff\nro\nmm\n\n"
        out = runner.invoke(cli, ["_test_ds_choice"], input=inputs)
        assert out.exit_code == 0, out.output
        assert "cannot be empty" in out.output
    finally:
        cli.commands.pop("_test_ds_choice", None)


def test_cli_p2_7_prompt_profile_variables_preserves_initial_entries():
    runner = CliRunner()
    captured = {}

    @cli.command("_test_init_entries")
    def _cmd():
        captured["vars"] = _prompt_profile_variables_for_child(
            child_rel="demo",
            nc_rel="",
            child_name="demo",
            all_vars=[{"name": "ro", "unit": "mm"}, {"name": "et", "unit": "mm"}],
            default_nc="ro",
            default_unit="mm",
            existing_names=set(),
            file_glob=None,
            default_std=None,
            allow_skip_single=False,
            include_root_sub_dir=False,
            initial_entries={"Total_Runoff": {"varname": "ro", "varunit": "mm"}},
        )

    try:
        # Press Enter through pre-populated Total_Runoff, ro, mm, then blank to finish.
        out = runner.invoke(cli, ["_test_init_entries"], input="\n\n\n\n")
        assert out.exit_code == 0, out.output
    finally:
        cli.commands.pop("_test_init_entries", None)
    assert captured["vars"] == {"Total_Runoff": {"varname": "ro", "varunit": "mm"}}


# ---------------------------------------------------------------------------
# CLI-P2-3: init wizard does not persist rejected year defaults
# ---------------------------------------------------------------------------


def test_cli_p2_3_init_year_defaults_not_mutated_before_validation(tmp_path):
    # Verify init_cmd.py no longer mutates project_defaults[key] inside project_year().
    init_src = (Path(__file__).resolve().parents[1] / "src" / "openbench" / "cli" / "init_cmd.py").read_text(
        encoding="utf-8"
    )
    marker = "def project_year(key, text):"
    idx = init_src.index(marker)
    snippet = init_src[idx : idx + 200]
    assert "project_defaults[key] = value" not in snippet


# ---------------------------------------------------------------------------
# Round 12 P2 & P3 regressions
# ---------------------------------------------------------------------------


def test_r12_p2_1_file_per_init_step_cftime_cfgrib_init_time_and_accum_day(tmp_path):
    cftime = pytest.importorskip("cftime")
    init_cf = cftime.DatetimeNoLeap(2024, 2, 28, 0, 0, 0)
    for step_h, val in ((0, 0.0), (18, 10.0), (24, 15.0)):
        ds = xr.Dataset(
            {"tp": (("lat", "lon"), np.full((2, 2), val))},
            coords={
                "time": init_cf,
                "step": np.float64(step_h),
                "lat": [0.0, 1.0],
                "lon": [0.0, 1.0],
            },
        )
        ds["step"].attrs["units"] = "hours"
        ds.to_netcdf(tmp_path / f"20240228000000-{step_h}h-fc.nc")

    layout, runs = fc.discover_forecast_runs(tmp_path, {"layout": "file_per_init_step"})
    assert layout == "file_per_init_step"
    binding = {"varname": "tp", "varunit": "mm", "accumulated": "day"}
    project = SimpleNamespace(years=[2024, 2024], date_range=["2024-03-01", "2024-03-05"])
    da, _unit, deacc, vt = fc._extract_variable_series(
        "file_per_init_step",
        runs,
        {"lead_hours": 24},
        binding,
        "Precipitation",
        project,
    )
    assert da is not None
    assert deacc is True
    assert vt == [pd.Timestamp("2024-03-01 00:00:00")]
    # 18h -> 24h stays inside the noleap Feb 28 accumulation bucket: 15 - 10 = 5.
    np.testing.assert_allclose(da.values, 5.0)

    # Padded run keeps non-Gregorian cftime step files inside the March window.
    padded_runs = [
        fc.ForecastRun(init_time=r.init_time, files=r.files, step_files=r.step_files, padded=True) for r in runs
    ]
    da_p, _, _, vt_p = fc._extract_variable_series(
        "file_per_init_step",
        padded_runs,
        {"lead_hours": 24},
        binding,
        "Precipitation",
        project,
    )
    assert da_p is not None and vt_p == [pd.Timestamp("2024-03-01 00:00:00")]
    np.testing.assert_allclose(da_p.values, 5.0)

    # Padded scalar-step preserves non-hour units (days -> 24h).
    sc_dir = tmp_path / "scalar_days"
    sc_dir.mkdir()
    ds_day = xr.Dataset(
        {"t2m": (("lat", "lon"), np.full((1, 1), 290.0))},
        coords={"time": init_cf, "step": np.float64(1.0), "lat": [0.0], "lon": [0.0]},
    )
    ds_day["step"].attrs["units"] = "days"
    ds_day.to_netcdf(sc_dir / "fc_2024022800.nc")
    run_day = [fc.ForecastRun(init_time=pd.Timestamp("2024-02-28"), files=(sc_dir / "fc_2024022800.nc",), padded=True)]
    da_d, _, _, vt_d = fc._extract_variable_series(
        "file_per_init",
        run_day,
        {"lead_hours": 24},
        {"varname": "t2m", "varunit": "K"},
        "Temperature",
        project,
    )
    assert da_d is not None and vt_d == [pd.Timestamp("2024-03-01 00:00:00")]


def test_r12_p2_3_register_update_and_fallback_canonical_dedup(tmp_path, monkeypatch):
    import yaml

    from openbench.cli._register import register_reference_profile

    prof_path = tmp_path / "reference_profiles.yaml"
    prof_path.write_text(
        yaml.safe_dump(
            {"DemoProf": {"description": "d", "variables": {"Total_Runoff": {"varname": "ro", "varunit": "mm"}}}}
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "openbench.data.registry.manager.get_writable_reference_profiles_path",
        lambda: prof_path,
    )
    monkeypatch.setattr("openbench.data.registry.scanner._invalidate_registry_caches", lambda: None)

    def _load(p: Path) -> dict:
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}

    # Updating with alias "Runoff" merges onto existing "Total_Runoff" instead of duplicating.
    register_reference_profile(
        "DemoProf",
        ("Runoff:q:mm day-1",),
        load_catalog_for_cli_fn=_load,
    )
    updated = _load(prof_path)["DemoProf"]["variables"]
    assert list(updated.keys()) == ["Total_Runoff"]
    assert updated["Total_Runoff"]["varname"] == "q"

    # Fallback touching canonical alias alongside new primary raises ClickException.
    with pytest.raises(Exception, match="Conflicting variable names"):
        register_reference_profile(
            "DemoProf",
            ("Runoff:q2:mm day-1",),
            fallback=("Total_Runoff:q_fb:mm day-1",),
            load_catalog_for_cli_fn=_load,
        )


def test_r12_p2_4_only_drawing_per_pair_degenerate_roc_and_missing_var_guard(tmp_path, caplog):
    times = pd.date_range("2026-01-01", periods=2, freq="D")
    ref = xr.DataArray(
        np.full((2, 2, 2), 10.0),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    sim_vals = np.full((2, 3, 2, 2), 5.0)
    sim_vals[:, 2, :, :] = np.nan
    sim = xr.DataArray(
        sim_vals,
        dims=("time", "member", "lat", "lon"),
        coords={"time": times, "member": [0, 1, 2], "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    # Write ONLY the per-pair reference file (no shared flat ref file).
    xr.Dataset({"obs": ref}).to_netcdf(data_dir / "Precipitation_ref_Ref_Ens_obs.nc")
    xr.Dataset({"sim": sim}).to_netcdf(data_dir / "Precipitation_sim_Ens_sim.nc")
    ref_nml = {
        "general": {"Precipitation_ref_source": ["Ref"]},
        "Precipitation": {"Ref_varname": "obs", "Ref_data_type": "grid"},
    }
    sim_nml = {
        "general": {"Precipitation_sim_source": ["Ens"]},
        "Precipitation": {"Ens_varname": "sim", "Ens_data_type": "grid"},
    }
    drawer = ComparisonProcessing_only_drawing(
        {
            "general": {
                "time_alignment": "per_pair",
                "unified_mask": True,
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
        drawer.scenarios_ROC_Curve_comparison(str(tmp_path), sim_nml, ref_nml, ["Precipitation"], {}, {}, {})
        drawer.scenarios_Rank_Histogram_comparison(str(tmp_path), sim_nml, ref_nml, ["Precipitation"], {}, {}, {})
    assert "Skipping ROC_Curve only_drawing" in caplog.text
    assert "Skipping Rank_Histogram only_drawing" in caplog.text

    # Missing selected variable inside sim_nc must surface FileNotFoundError (not raw KeyError).
    bad_sim_nml = {
        "general": {"Precipitation_sim_source": ["Ens"]},
        "Precipitation": {"Ens_varname": "missing_var", "Ens_data_type": "grid"},
    }
    xr.Dataset({"other1": sim, "other2": sim}).to_netcdf(data_dir / "Precipitation_sim_Ens_missing_var.nc")
    with pytest.raises(FileNotFoundError, match="only_drawing missing required file"):
        drawer.scenarios_ROC_Curve_comparison(str(tmp_path), bad_sim_nml, ref_nml, ["Precipitation"], {}, {}, {})


def test_r12_p2_5_coalesce_duplicate_nat_first_order():
    times = pd.to_datetime([pd.NaT, "2025-01-01", pd.NaT, "2025-01-01"])
    da = xr.DataArray(
        [[np.nan], [1.0], [5.0], [2.0]],
        dims=("time", "x"),
        coords={"time": times, "x": [0]},
    )
    eager = coalesce_duplicate_times(da).values.ravel()
    np.testing.assert_allclose(eager, [5.0, 1.0])
    dask = pytest.importorskip("dask")
    _ = dask
    lazy = coalesce_duplicate_times(da.chunk({"time": 2})).compute().values.ravel()
    np.testing.assert_allclose(lazy, [5.0, 1.0])


# ---------------------------------------------------------------------------
# Round 13 conditional P2 & P3 regressions
# ---------------------------------------------------------------------------


def test_r13_p2_relative_and_empty_openbench_ref_root_fulllist(tmp_path, monkeypatch):
    import yaml

    from openbench.config.adapter import _resolve_root_relative_path
    from openbench.data.registry import manager as registry_manager

    ref_dir = tmp_path / "Reference"
    stn_csv = ref_dir / "Station" / "Water" / "Runoff" / "MyStn" / "list.csv"
    comp_csv = ref_dir / "Station" / "Composite" / "CompStn" / "list.csv"
    stn_csv.parent.mkdir(parents=True)
    comp_csv.parent.mkdir(parents=True)
    stn_csv.write_text("ID,lat,lon\nS1,0,0\n", encoding="utf-8")
    comp_csv.write_text("ID,lat,lon\nS1,0,0\n", encoding="utf-8")

    # 1. Relative OPENBENCH_REF_ROOT="Reference" resolves to absolute path without doubling root_dir.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENBENCH_REF_ROOT", "Reference")
    monkeypatch.delenv("OPENBENCH_REF_ROOT_EXTRA", raising=False)
    for tmpl, root_dir, expected in (
        ("${OPENBENCH_REF_ROOT}/Station/Water/Runoff/MyStn/list.csv", "Reference/Station", stn_csv),
        ("${OPENBENCH_REF_ROOT}/Station/Composite/CompStn/list.csv", "Reference/Station/Composite/CompStn", comp_csv),
    ):
        expanded = registry_manager._expand_env_path(tmpl, context="Demo.fulllist")
        assert Path(expanded) == expected.resolve()
        resolved = _resolve_root_relative_path(tmpl, root_dir)
        assert Path(resolved) == expected.resolve()

    # $OPENBENCH_REF_ROOT_EXTRA must remain untouched.
    extra = registry_manager._expand_env_path("${OPENBENCH_REF_ROOT}/$OPENBENCH_REF_ROOT_EXTRA", context="Demo.extra")
    assert extra.endswith("/$OPENBENCH_REF_ROOT_EXTRA")

    # 2. Empty OPENBENCH_REF_ROOT="" falls back to persisted settings.yaml.
    home = tmp_path / "home"
    (home / ".openbench").mkdir(parents=True)
    (home / ".openbench" / "settings.yaml").write_text(
        yaml.safe_dump({"reference_root": str(ref_dir)}), encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("OPENBENCH_REF_ROOT", "")
    tmpl = "${OPENBENCH_REF_ROOT}/Station/Water/Runoff/MyStn/list.csv"
    assert Path(registry_manager._expand_env_path(tmpl, context="Demo.fulllist")) == stn_csv.resolve()
    assert Path(_resolve_root_relative_path(tmpl, str(ref_dir / "Station"))) == stn_csv.resolve()

    # 3. Empty OPENBENCH_REF_ROOT="" with NO persisted root preserves token unexpanded.
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    monkeypatch.setenv("HOME", str(empty_home))
    monkeypatch.setenv("USERPROFILE", str(empty_home))
    assert registry_manager._expand_env_path(tmpl, context="Demo.fulllist") == tmpl
    assert _resolve_root_relative_path(tmpl, str(ref_dir / "Station")) == tmpl


def test_r13_p3_only_drawing_rank_extra_dim_does_not_crash(tmp_path, caplog):
    times = pd.date_range("2026-01-01", periods=2, freq="D")
    ref = xr.DataArray(
        np.ones((2, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    sim = xr.DataArray(
        np.ones((2, 3, 2, 2, 2)),
        dims=("time", "member", "height", "lat", "lon"),
        coords={"time": times, "member": [0, 1, 2], "height": [2.0, 10.0], "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    ref_nml, sim_nml = _write_case_nc(tmp_path, "Temperature", "Ref", "Ens", ref, sim)
    h = _ForecastHarness(threshold=0.5)
    with pytest.raises(RuntimeError, match="Rank_Histogram"):
        h.scenarios_Rank_Histogram_comparison(str(tmp_path), sim_nml, ref_nml, ["Temperature"], {}, {}, {})
    assert not (tmp_path / "comparisons" / "Rank_Histogram").exists()

    drawer = _make_drawer(tmp_path, threshold=0.5)
    with caplog.at_level(logging.WARNING):
        drawer.scenarios_Rank_Histogram_comparison(str(tmp_path), sim_nml, ref_nml, ["Temperature"], {}, {}, {})
    assert "Skipping Rank_Histogram only_drawing" in caplog.text


def test_r13_p3_new_reference_profile_nested_station_dirname(tmp_path, monkeypatch):
    # Case 1: Configured ref_root with nested Station dataset name.
    nested_dir = tmp_path / "Reference" / "Station" / "Water" / "Runoff" / "Station"
    nested_dir.mkdir(parents=True)
    xr.Dataset({"q": ("time", [1.0, 2.0])}, coords={"time": pd.date_range("2020-01-01", periods=2)}).to_netcdf(
        nested_dir / "s1.nc"
    )
    (nested_dir / "list.csv").write_text("ID,lat,lon\nS1,0,0\n", encoding="utf-8")
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path / "Reference"))

    runner = CliRunner()
    captured = {}

    @cli.command("_test_nested_station_prof")
    def _cmd():
        captured["res"] = new_reference(lambda _n: None, profile=True)

    try:
        inputs = f"NestedStn\n{nested_dir}\nstn\nDay\nlist.csv\nTotal_Runoff\nq\nmm day-1\nyes\n"
        out = runner.invoke(cli, ["_test_nested_station_prof"], input=inputs)
        assert out.exit_code == 0, out.output
    finally:
        cli.commands.pop("_test_nested_station_prof", None)
    assert captured["res"] is not None
    assert captured["res"]["fulllist"] == "${OPENBENCH_REF_ROOT}/Station/Water/Runoff/Station/list.csv"

    # Case 2: Configured ref_root points elsewhere -> outside Station path stores absolute path (no dangling token).
    other_dir = tmp_path / "Other" / "Station" / "Water" / "Runoff" / "MyStn"
    other_dir.mkdir(parents=True)
    xr.Dataset({"q": ("time", [1.0, 2.0])}, coords={"time": pd.date_range("2020-01-01", periods=2)}).to_netcdf(
        other_dir / "s1.nc"
    )
    (other_dir / "list.csv").write_text("ID,lat,lon\nS1,0,0\n", encoding="utf-8")
    captured_out = {}

    @cli.command("_test_outside_station_prof")
    def _cmd_out():
        captured_out["res"] = new_reference(lambda _n: None, profile=True)

    try:
        inputs = f"OutsideStn\n{other_dir}\nstn\nDay\nlist.csv\nTotal_Runoff\nq\nmm day-1\nyes\n"
        out = runner.invoke(cli, ["_test_outside_station_prof"], input=inputs)
        assert out.exit_code == 0, out.output
    finally:
        cli.commands.pop("_test_outside_station_prof", None)
    assert captured_out["res"]["fulllist"] == str((other_dir / "list.csv").resolve())

    # Case 3: Unconfigured ref_root with BOTH outer and inner Station dirs picks canonical Ref/Station.
    empty_home = tmp_path / "empty_home_r14"
    empty_home.mkdir()
    monkeypatch.setenv("HOME", str(empty_home))
    monkeypatch.setenv("USERPROFILE", str(empty_home))
    monkeypatch.delenv("OPENBENCH_REF_ROOT", raising=False)
    multi_dir = tmp_path / "home" / "Station" / "Ref" / "Station" / "Water" / "Runoff" / "Station"
    multi_dir.mkdir(parents=True)
    xr.Dataset({"q": ("time", [1.0, 2.0])}, coords={"time": pd.date_range("2020-01-01", periods=2)}).to_netcdf(
        multi_dir / "s1.nc"
    )
    (multi_dir / "list.csv").write_text("ID,lat,lon\nS1,0,0\n", encoding="utf-8")
    captured_multi = {}

    @cli.command("_test_multi_station_prof")
    def _cmd_multi():
        captured_multi["res"] = new_reference(lambda _n: None, profile=True)

    try:
        inputs = f"MultiStn\n{multi_dir}\nstn\nDay\nlist.csv\nTotal_Runoff\nq\nmm day-1\nyes\n"
        out = runner.invoke(cli, ["_test_multi_station_prof"], input=inputs)
        assert out.exit_code == 0, out.output
    finally:
        cli.commands.pop("_test_multi_station_prof", None)
    assert captured_multi["res"]["fulllist"] == "${OPENBENCH_REF_ROOT}/Station/Water/Runoff/Station/list.csv"


def test_r14_p3_prob_and_obs_extra_dim_broadcasts():
    from openbench.core._comparison_forecast import _prob_and_obs

    times = pd.date_range("2026-01-01", periods=2, freq="D")
    o = xr.DataArray(
        np.array([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]]),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    s = xr.DataArray(
        np.ones((2, 3, 2, 2, 2)),
        dims=("time", "member", "height", "lat", "lon"),
        coords={"time": times, "member": [0, 1, 2], "height": [2.0, 10.0], "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    probs, obs, m = _prob_and_obs(s, o, "member", 0.5)
    assert m == 3
    assert probs.ndim == 1 and obs.ndim == 1
    assert probs.size == obs.size == 16
    assert np.isfinite(probs).all() and np.isfinite(obs).all()
