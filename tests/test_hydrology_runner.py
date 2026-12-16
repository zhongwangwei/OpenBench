"""Mixed evaluations request only meaningful metrics, including during cache reuse."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.cli._metric_guidance import metric_score_errors
from openbench.runner import preflight
from openbench.runner.task_planning import build_evaluation_tasks

FLOW = "Streamflow"
FLOOD = "Inundation_Fraction"
CSI = "Inundation_CSI"
METRICS = ["Q95_Bias", "bias", CSI, "PeakTimingError", "Q99_Bias", "PeakTimingMatchRate"]


def _tasks(root):
    sources = [SimpleNamespace(var_name=v, sim_source="sim", ref_source="ref") for v in (FLOW, FLOOD)]
    return build_evaluation_tasks(
        cfg=SimpleNamespace(evaluation=SimpleNamespace(variables=[FLOW, FLOOD])),
        bindings=SimpleNamespace(iter_task_sources=lambda _: sources),
        output_dir=root,
        metric_vars=METRICS,
        score_vars=["nBiasScore"],
        comparison_vars=[],
        statistic_vars=[],
        use_cache=True,
        only_drawing=False,
        task_hash_payload_fn=lambda **kwargs: {"metrics": kwargs["metric_vars"]},
    )


def test_mixed_plan_hash_and_required_outputs_use_the_same_metrics(tmp_path):
    flow, flood = _tasks(tmp_path)
    for task, expected in ((flow, [m for m in METRICS if m != CSI]), (flood, ["bias", CSI])):
        assert task["output_requirements"]["metrics"] == task["hash_payload"]["metrics"] == expected
        assert preflight.task_output_requirement(task, "metrics") == expected
        assert preflight.task_output_requirement(task, "scores") == ["nBiasScore"]
    assert (
        preflight.task_output_requirement(dict(var_name=FLOW, metric_vars=METRICS), "metrics")
        == flow["hash_payload"]["metrics"]
    )


def test_csi_reuse_requires_spatial_tables_and_valid_columns(tmp_path):
    from openbench.core.evaluation import Evaluation_grid

    task = dict(
        var_name=FLOOD, sim_source="S", ref_source="R", metric_vars=[CSI, "Q95_Bias"], score_vars=["nBiasScore"]
    )
    data = xr.DataArray(
        np.ones((2, 1, 1)), coords={"time": [0, 1], "lat": [12.0], "lon": [30.0]}, dims=("time", "lat", "lon")
    )
    grid = Evaluation_grid(
        dict(item=FLOOD, metrics=[CSI], scores=[], casedir=str(tmp_path), sim_source="S", ref_source="R"), {}
    )
    grid.output_manager = None
    (tmp_path / "scores").mkdir(exist_ok=True)
    (tmp_path / "metrics").mkdir(exist_ok=True)
    grid.process_metric(CSI, data, data)
    stem = "Inundation_Fraction_ref_R_sim_S"
    data[0].rename("nBiasScore").to_netcdf(tmp_path / "scores" / f"{stem}_nBiasScore.nc")
    assert not preflight.missing_expected_outputs(tmp_path, task)
    assert preflight.validate_comparison_only_inputs(tmp_path, [task]) == []
    for name in ("timeseries", "summary"):
        path = tmp_path / "metrics" / f"{stem}_Inundation_CSI_spatial_{name}.csv"
        original = path.read_bytes()
        path.unlink()
        assert preflight.missing_expected_outputs(tmp_path, task) == [path]
        assert preflight.validate_comparison_only_inputs(tmp_path, [task])
        path.write_text("wrong_column\n1\n")
        assert not preflight.has_complete_outputs(tmp_path, task)
        path.write_bytes(original)
    assert preflight.has_complete_outputs(tmp_path, task)


def test_mixed_station_requires_only_flow_columns(tmp_path):
    task = dict(var_name=FLOW, sim_source="S", ref_source="R", ref_data_type="stn", metric_vars=["Q99_Bias", CSI])
    folder = tmp_path / "metrics"
    folder.mkdir()
    path = folder / "Streamflow_stn_R_S_evaluations.csv"
    pd.DataFrame({"ID": ["01"], "Q99_Bias": [-2.0]}).to_csv(path, index=False)
    assert preflight.expected_output_paths(tmp_path, task) == [path]
    assert preflight.has_complete_outputs(tmp_path, task)


@pytest.mark.parametrize("resolution", ["Year", "climatology-year"])
def test_quantiles_need_at_least_two_observations(resolution):
    cfg = SimpleNamespace(
        metrics=["Q95_Bias", "Q99_Bias"],
        scores=[],
        project=SimpleNamespace(years=[2001, 2001]),
        evaluation=SimpleNamespace(variables=[FLOW]),
    )
    errors = metric_score_errors(cfg, resolution)
    assert all(any(metric in e for e in errors) for metric in cfg.metrics)
    assert metric_score_errors(cfg, "Month") == []
