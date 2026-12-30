"""Shared runner and renderer behavior at existing entry points."""

import importlib

import pytest

from tests.conftest import require_qt_widgets


@pytest.mark.parametrize(
    "module",
    [
        "Fig_radarmap",
        "Fig_heatmap",
        "Fig_Single_Model_Performance_Index",
        "Fig_parallel_coordinates",
        "Fig_portrait_plot_seasonal",
    ],
)
def test_comparison_table_extension_precedence_and_separator(tmp_path, module):
    read = importlib.import_module(f"openbench.visualization.{module}")._read_comparison_file
    csv = tmp_path / "comparison.csv"
    txt = tmp_path / "comparison.txt"
    with pytest.raises(FileNotFoundError, match="nor alternative extension found"):
        read(str(csv))
    txt.write_text("ID\tvalue\nA\t5\n", encoding="utf-8-sig")
    assert read(str(csv)).at[0, "value"] == 5
    csv.write_text("ID,value\nB,6\n", encoding="utf-8")
    assert read(str(csv)).at[0, "value"] == 6
    assert read(str(txt)).at[0, "value"] == 5
    txt.unlink()
    assert read(str(txt)).at[0, "value"] == 6


@pytest.mark.parametrize("module", ["_combinations", "_sampling", "_diagram_sampling", "_downsample"])
def test_nested_plot_options_override_without_mutation(module):
    options = importlib.import_module(f"openbench.visualization.{module}")._plot_options
    config = {"quality": "high", "visualization": {"quality": "low"}, "alpha": 1}
    resolved = options(config)
    assert resolved["quality"] == "low" and resolved["alpha"] == 1
    assert config["quality"] == "high"
    assert options(None) == {}


def test_remote_and_local_task_progress_and_reset():
    require_qt_widgets()
    from openbench.gui.remote_runner import RemoteRunner
    from openbench.gui.runner import EvaluationRunner
    from openbench.runner.progress_events import GUI_PROGRESS_PREFIX

    local = EvaluationRunner("case.yaml")
    remote = RemoteRunner("case.yaml", object(), {}, config_already_remote=True)
    args = (2, 1, 2, 1, 1, 0, 0)
    line = GUI_PROGRESS_PREFIX + '{"event":"evaluation_completed","variable":"ET","ref":"R","sim":"S"}'
    for runner in (local, remote):
        runner.set_task_counts(*args)
        assert runner._total_tasks == 4
    assert local._parse_progress(line, 0)[1:] == ("ET", "Evaluation")
    assert not remote._completed_eval_tasks
    assert remote._parse_progress(line, 0)[1:] == ("ET", "Evaluation")
    for runner in (local, remote):
        assert runner._completed_eval_tasks == {("ET", "R", "S")}
        runner.set_task_counts(*args, num_evaluation_tasks=3)
        assert not runner._completed_eval_tasks
        assert runner._total_tasks == 3
