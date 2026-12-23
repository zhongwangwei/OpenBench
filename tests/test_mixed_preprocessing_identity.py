"""A station pair must never share its preprocessing result with a flat grid."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from openbench.data import processing
from openbench.runner import hashing, preprocessing
from openbench.runner.preflight import station_preprocess_marker_path, station_preprocessed_inputs_ready


def _run(tmp_path, monkeypatch, pairs, *, omit=None, skip=None, row=("001", 2001, 2002)):
    calls = []
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)

    def info(task):
        return {**task, "casedir": str(tmp_path), "ref_varname": "q", "sim_varname": "q"}

    class Processor:
        def __init__(self, values):
            self.info = values
            self.station_list = pd.DataFrame([row], columns=["ID", "use_syear", "use_eyear"])

        def prepare_source(self, side):
            ref, sim = self.info["ref_source"], self.info["sim_source"]
            calls.append((ref, sim, side))
            if "stn" not in (self.info["ref_data_type"], self.info["sim_data_type"]):
                (data / f"Q_{side}_{self.info[side + '_source']}_q.nc").write_bytes(b"grid")
                return
            folder = data / f"stn_{ref}_{sim}"
            folder.mkdir(exist_ok=True)
            self.station_list.to_csv(tmp_path / f"stn_{ref}_{sim}_list.txt", index=False)
            if omit == side:
                return
            path = folder / f"Q_{side}_{row[0]}_{row[1]}_{row[2]}.nc"
            if skip == side:
                path.unlink(missing_ok=True)
                path = path.with_suffix(".skip.txt")
            preprocessing.write_file_atomic(path, lambda f: f.write_bytes(b"fresh"))

    monkeypatch.setattr(processing, "DatasetProcessing", Processor)
    tasks = [
        dict(
            var_name="Q",
            ref_source=ref,
            sim_source=sim,
            ref_data_type=ref_type,
            sim_data_type=sim_type,
            preprocess_signature="new",
        )
        for ref, sim, ref_type, sim_type in pairs
    ]
    errors = preprocessing.preprocess_variable(
        "Q",
        tasks,
        unified_mask=False,
        time_alignment="per_pair",
        build_bridge_runtime_info_fn=info,
        make_phase_error_fn=lambda phase, message, **kw: {"phase": phase, "message": message},
        clone_or_link_ref_for_pair_fn=None,
        apply_unified_mask_fn=None,
    )
    return errors, calls, tasks


def test_station_coverage_before_evaluation_and_on_resume(tmp_path, monkeypatch, capsys):
    from openbench.cli.run import _run_file_logging

    cfg = SimpleNamespace(project=SimpleNamespace(output_dir=str(tmp_path), name="logs"))
    with _run_file_logging(cfg):
        errors, _, tasks = _run(tmp_path, monkeypatch, [("Ref", "Sim", "stn", "grid")])
        assert not errors
        message = capsys.readouterr().err
        assert message.count("Q (Sim / Ref)") == 1
        assert "1/1 stations" in message and "2001-2002" in message

        table = tmp_path / "stn_Ref_Sim_list.txt"
        with table.open("a") as out:
            out.write("002,1990,2020\n003,2002,2005\n")
        folder = tmp_path / "data" / "stn_Ref_Sim"
        for name in (
            "ref_002_1990_2020.skip.txt",
            "sim_002_1990_2020.nc",
            "ref_003_2002_2005.nc",
            "sim_003_2002_2005.nc",
        ):
            (folder / f"Q_{name}").write_bytes(b"artifact")
        assert station_preprocessed_inputs_ready(tmp_path, tasks[0], build_runtime_info_fn=lambda _: {})[0]
        message = capsys.readouterr().err
        assert message.count("Q (Sim / Ref)") == 1
        assert "2/3 stations" in message and "2001-2005" in message
    assert message.strip() in (tmp_path / "logs/run.log").read_text()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(
    "grid,station,side",
    [
        (("Grid", "Tower", "grid", "grid"), ("Tower", "Tower", "stn", "grid"), "sim"),
        (("Grid", "Model", "grid", "grid"), ("Grid", "_grid", "grid", "stn"), "ref"),
    ],
)
def test_pair_and_grid_are_distinct_even_when_names_collide(
    tmp_path, monkeypatch, grid, station, side, existing, reverse
):
    pairs = [station, grid] if reverse else [grid, station]
    marker = station_preprocess_marker_path(tmp_path, "Q", *station[:2])
    artifact = marker.parent / f"Q_{side}_001_2001_2002.nc"
    if existing:
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(b"stale")
        marker.write_text('{"signature":"old"}')
    errors, calls, tasks = _run(tmp_path, monkeypatch, pairs)
    assert not errors
    assert (*station[:2], side) in calls
    assert (*grid[:2], side) in calls
    assert artifact.read_bytes() == b"fresh"
    assert json.loads(marker.read_text())["signature"] == "new"
    task = tasks[pairs.index(station)]
    assert station_preprocessed_inputs_ready(tmp_path, task, build_runtime_info_fn=lambda _: {})[0]


@pytest.mark.parametrize("row", [("001", 2001.0, 2002.0), (" 001 ", 2001, 2002)])
def test_station_files_keep_the_same_labels_as_the_writer_and_evaluator(tmp_path, monkeypatch, row):
    errors, _, tasks = _run(tmp_path, monkeypatch, [("Ref", "Sim", "stn", "grid")], row=row)
    assert not errors
    assert station_preprocessed_inputs_ready(tmp_path, tasks[0], build_runtime_info_fn=lambda _: {})[0]
    folder = tmp_path / "data" / "stn_Ref_Sim"
    (folder / f"Q_sim_{row[0]}_{row[1]}_{row[2]}.nc").rename(folder / "Q_sim_001_2001_2002.nc")
    assert not station_preprocessed_inputs_ready(tmp_path, tasks[0], build_runtime_info_fn=lambda _: {})[0]


@pytest.mark.parametrize("year", ["unknown", float("inf"), 2001.5])
def test_invalid_year_cannot_be_certified_even_if_named_files_exist(tmp_path, monkeypatch, year):
    errors, _, _ = _run(tmp_path, monkeypatch, [("Ref", "Sim", "stn", "grid")], row=("001", year, 2002))
    assert errors and "invalid station year bounds" in errors[0]["message"]
    assert not station_preprocess_marker_path(tmp_path, "Q", "Ref", "Sim").exists()


@pytest.mark.parametrize("old", [None, "nc", "skip.txt"])
def test_missing_or_unchanged_side_cannot_be_certified(tmp_path, monkeypatch, old):
    marker = station_preprocess_marker_path(tmp_path, "Q", "Ref", "Sim")
    marker.parent.mkdir(parents=True)
    marker.write_text('{"signature":"old"}')
    if old:
        (marker.parent / f"Q_sim_001_2001_2002.{old}").write_bytes(b"stale")
    errors, _, tasks = _run(tmp_path, monkeypatch, [("Ref", "Sim", "stn", "grid")], omit="sim")
    assert errors and tasks[0]["preprocess_failed"]
    assert not marker.exists()


def test_new_skip_reason_can_replace_old_station_data(tmp_path, monkeypatch):
    marker = station_preprocess_marker_path(tmp_path, "Q", "Ref", "Sim")
    marker.parent.mkdir(parents=True)
    (marker.parent / "Q_sim_001_2001_2002.nc").write_bytes(b"old")
    errors, _, tasks = _run(tmp_path, monkeypatch, [("Ref", "Sim", "stn", "grid")], skip="sim")
    assert not errors and marker.exists()
    assert station_preprocessed_inputs_ready(tmp_path, tasks[0], build_runtime_info_fn=lambda _: {})[0]


def test_preprocessing_changes_invalidate_cached_evaluations_and_resume(tmp_path, monkeypatch):
    from openbench.config.schema import EvaluationConfig, OpenBenchConfig, ProjectConfig, ReferenceConfig

    cfg = OpenBenchConfig(
        project=ProjectConfig(name="test", output_dir=str(tmp_path), years=[2001, 2002]),
        evaluation=EvaluationConfig(variables=["Runoff"]),
        reference=ReferenceConfig(sources={}),
        simulation={},
    )
    bindings = SimpleNamespace(
        runner_cfg=SimpleNamespace(general={}),
        namelists=SimpleNamespace(reference={"Runoff": {"Ref_data_type": "stn"}}, simulation={}),
    )
    seen = []

    def fingerprint(modules):
        seen.append(modules)
        return "fingerprint"

    monkeypatch.setattr(hashing, "algorithm_source_fingerprint", fingerprint)
    hashing.task_hash_payload(
        cfg=cfg,
        bindings=bindings,
        var_name="Runoff",
        sim_source="Sim",
        ref_source="Ref",
        metric_vars=[],
        score_vars=[],
        comparison_vars=[],
        statistic_vars=[],
    )
    assert len(seen) == 2
    assert all("openbench.runner.preprocessing" in parts for parts in seen)
