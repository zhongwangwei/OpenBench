"""The same reference-driven input selection is used in preflight and execution."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from openbench.cli.check import _simulation_findings
from openbench.config import adapter, resolver
from openbench.config.schema import EvaluationConfig, OpenBenchConfig, ProjectConfig, ReferenceConfig, SimulationEntry
from openbench.data import mpas, simulation_inputs
from openbench.runner import local


def _config(tmp_path):
    return OpenBenchConfig(
        ProjectConfig("region", str(tmp_path / "results"), [2004, 2005], tim_res="Day"),
        EvaluationConfig(["Streamflow", "Sensible_Heat"]),
        ReferenceConfig(),
        {"coupled": SimulationEntry("MPAS_CoLM", str(tmp_path), mpas={"mesh_file": "static.nc"})},
    )


def test_preflight_checks_each_root_once(tmp_path, monkeypatch):
    from openbench.cli import check

    cfg = _config(tmp_path)
    cfg.simulation["coupled"] = SimulationEntry("custom", str(tmp_path / "absent"))
    calls = []

    def roots(config):
        calls.append(config)
        return [("coupled", "missing directory")]

    monkeypatch.setattr(check, "simulation_root_errors", roots)
    result = _simulation_findings(cfg, object(), comparison_only=False, resolved_refs=[])
    assert calls == [cfg]
    assert result["coupled"]["errors"] == ["missing directory"]


def test_explicit_target_resolution_needs_no_native_probe(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    cfg.project.grid_res = 0.25
    monkeypatch.setattr(adapter, "simulation_file_layout", lambda *a, **kw: pytest.fail("unnecessary file probe"))
    target = resolver.derive_target_resolution_context(cfg, object())
    assert (target.tim_res, target.grid_res) == ("Day", 0.25)


def test_preflight_and_run_dispatch_identical_targets_without_changing_case(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    refs = [
        SimpleNamespace(var_name=var, status="ok", ref_ds=SimpleNamespace(data_type=kind, station_matching=method))
        for var, kind, method in [
            ("Streamflow", "stn", SimpleNamespace(method="cama_allocation")),
            ("Sensible_Heat", "stn", None),
            ("Sensible_Heat", "grid", None),
        ]
    ]
    monkeypatch.setattr(adapter, "effective_reference_layout", lambda cfg, r: (r.ref_ds, None, None, None))
    monkeypatch.setattr(resolver, "resolve_all_references", lambda *_: refs)
    from openbench.cli import check

    monkeypatch.setattr(check, "_simulation_probe_years", lambda *_: [2004, 2005])
    calls = []

    def prepare(entry, project, variables, *, mode, station_vars, allocation_vars, force=False, warnings=None):
        assert entry is cfg.simulation["coupled"] and project is cfg.project
        assert variables == cfg.evaluation.variables
        assert station_vars == {"Streamflow": "native", "Sensible_Heat": "mixed"}
        assert allocation_vars == {"Streamflow"}
        calls.append((mode, force))
        if warnings is not None:
            warnings.append("sample")
        return replace(entry, mpas=None)

    monkeypatch.setattr(mpas, "prepare_entry", prepare)
    for mode in [None, "deep"]:
        result = _simulation_findings(cfg, object(), comparison_only=False, resolved_refs=refs, mode=mode)
        assert result["coupled"]["errors"] == []
        assert result["coupled"]["warnings"] == ["sample"]
    ordinary = SimulationEntry("WRF", str(tmp_path))
    cfg.simulation["ordinary"] = ordinary
    prepared = simulation_inputs.prepare_simulations(cfg, force=True)
    assert cfg.simulation["coupled"].mpas
    assert prepared.simulation["coupled"].mpas is None
    assert prepared.simulation["ordinary"] is ordinary
    assert calls == [("quick", False), ("deep", False), ("run", True)]
    assert simulation_inputs.prepare_simulations(prepared) is prepared


@pytest.mark.parametrize("comparison,drawing", [(True, False), (False, True)])
def test_output_only_never_prepares_native_inputs(tmp_path, monkeypatch, comparison, drawing):
    cfg = _config(tmp_path)
    cfg.project.only_drawing = drawing
    monkeypatch.setattr(simulation_inputs, "native_input_plans", lambda *_: pytest.fail("read native data"))
    monkeypatch.setattr(local, "_start_optional_dask_client", lambda *a, **k: None)
    monkeypatch.setattr(local, "_config_uses_station_data", lambda *_: False)
    monkeypatch.setattr(local, "_run_evaluation_impl", lambda current, **kw: current)
    assert local.run_evaluation(cfg, comparison_only=comparison) is cfg
    assert (
        _simulation_findings(cfg, object(), comparison_only=comparison, only_drawing=drawing)["coupled"]["errors"] == []
    )


def test_native_input_cache_preserves_explicit_clocks_only(tmp_path):
    from openbench.runner.hashing import algorithm_source_modules_for_task, stable_hash_data

    entry = SimulationEntry("MPAS", str(tmp_path))
    assert "time_position" not in stable_hash_data(entry)
    for position in ["auto", "center", "end"]:
        assert stable_hash_data(replace(entry, time_position=position))["time_position"] == position
    modules = algorithm_source_modules_for_task("stn", "grid")
    assert "openbench.data.native_intervals" in modules
    assert "openbench.data.mpas_stations" in modules
    assert "openbench.data.cama" in modules
    assert "openbench.data.simulation_inputs" in modules
    assert "openbench.data.routing" in modules


@pytest.mark.parametrize(
    "bad_status,bad_source,expected",
    [("no_variable", "invalid", "mixed"), ("not_found", "missing", "mixed"), ("not_found", "", "native")],
)
def test_missing_binding_cannot_request_native_points_or_allocation(
    tmp_path, monkeypatch, bad_status, bad_source, expected
):
    cfg = _config(tmp_path)
    station = SimpleNamespace(data_type="stn", station_matching=SimpleNamespace(method="cama_allocation"))
    broken = SimpleNamespace(
        var_name="Streamflow", source_name=bad_source, status=bad_status, ref_ds=station, var_map=None
    )
    good = SimpleNamespace(
        var_name="Streamflow",
        source_name="Obs",
        resolved_name="Obs",
        status="ok",
        ref_ds=SimpleNamespace(data_type="stn", station_matching=None),
    )
    monkeypatch.setattr(adapter, "effective_reference_layout", lambda *_: pytest.fail("planning searched a directory"))
    assert simulation_inputs.station_variables(cfg, [broken]) == {}
    targets = simulation_inputs.reference_targets(cfg, [good, broken])
    assert targets.stations == {"Streamflow": expected}
    assert not targets.allocations


def test_mixed_reference_only_allocates_river_variables(tmp_path, monkeypatch):
    from openbench.config.runtime_info import GeneralInfoReader

    dataset = SimpleNamespace(
        data_type="stn",
        variables={"Sensible_Heat": object(), "Streamflow": object()},
        station_matching=SimpleNamespace(method="cama_allocation"),
    )
    refs = [SimpleNamespace(var_name=name, ref_ds=dataset) for name in dataset.variables]
    targets = simulation_inputs.reference_targets(_config(tmp_path), refs)
    assert targets.stations == {"Sensible_Heat": "native", "Streamflow": "native"}
    assert targets.allocations == {"Streamflow"}

    registry = SimpleNamespace(get_reference=lambda _: dataset)
    monkeypatch.setattr("openbench.data.registry.manager.get_registry", lambda: registry)
    monkeypatch.setattr("openbench.data.custom.load_filter", lambda _: None)
    reader = GeneralInfoReader.__new__(GeneralInfoReader)
    reader.ref_source = "Mixed"
    reader.item = "Sensible_Heat"
    assert reader._get_custom_filter() is None
    reader.item = "Streamflow"
    assert reader._get_custom_filter().is_station_matcher


def test_target_overrides_use_registered_alias_without_directory_probe(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    cfg.reference.overrides = {"Stations": {"data_type": "grid"}}
    station = SimpleNamespace(data_type="stn", station_matching=SimpleNamespace(method="cama_allocation"))
    ref = SimpleNamespace(
        var_name="Streamflow", source_name="alias", resolved_name="stations", status="ok", ref_ds=station
    )
    monkeypatch.setattr(adapter, "effective_reference_layout", lambda *_: pytest.fail("planning searched a directory"))
    targets = simulation_inputs.reference_targets(cfg, [ref])
    assert not targets.stations and not targets.allocations
    assert station.data_type == "stn"


@pytest.mark.parametrize(
    "role,ref,sim,options,action",
    [
        ("sim", "grid", "grid", {}, "remap"),
        ("sim", "grid", "grid", {"run_native_cells": "mixed"}, "remap"),
        ("sim", "grid", "grid", {"run_cama_format": "bin"}, "remap"),
        ("ref", "grid", "stn", {"run_cama_format": "bin"}, "sample_grid"),
        ("sim", "grid", "stn", {}, "station_series"),
        ("ref", "stn", "grid", {"run_native_cells": "native"}, "station_series"),
        ("sim", "stn", "grid", {}, "sample_grid"),
        ("sim", "stn", "grid", {"run_native_cells": "native"}, "sample_cells"),
        ("sim", "stn", "grid", {"run_native_cells": "mixed"}, "sample_cells"),
        ("sim", "stn", "grid", {"run_cama_format": "nc"}, "sample_indexed_grid"),
        ("sim", "stn", "grid", {"run_cama_format": "bin"}, "sample_indexed_grid"),
    ],
)
def test_processing_plan_uses_the_current_pair_only(role, ref, sim, options, action):
    proc = SimpleNamespace(sim_source="run", sim_data_type=sim, ref_data_type=ref, **options)
    params = dict(datasource=role, data_type=getattr(proc, role + "_data_type"), data_groupby="year")
    assert simulation_inputs.source_plan(proc, params).action == action
    assert "plan" not in params


@pytest.mark.parametrize(
    "options", [{"run_cama_format": "bin", "run_native_cells": "native"}, {"run_native_cells": "unknown"}]
)
def test_conflicting_native_layout_is_not_silently_sampled(options):
    proc = SimpleNamespace(sim_source="run", sim_data_type="grid", ref_data_type="stn", **options)
    with pytest.raises(ValueError, match="native cell layout"):
        simulation_inputs.source_plan(proc, dict(datasource="sim", data_groupby="year"))


def test_run_and_check_reject_the_same_misaligned_native_grid(tmp_path, monkeypatch):
    from openbench.config import ConfigError
    from openbench.data.registry import manager
    from tests.test_cama_scan import _write_output

    folder = tmp_path / "sim"
    _write_output(folder, "nc")
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    registry = manager.RegistryManager(user_dir=tmp_path / "registry")
    monkeypatch.setattr(manager, "get_registry", lambda: registry)
    cfg = OpenBenchConfig(
        ProjectConfig("river", str(tmp_path / "results"), [2001, 2001], tim_res="Day"),
        EvaluationConfig(["Streamflow"]),
        ReferenceConfig(sources={"Streamflow": "OpenBench_Streamflow_Daily"}),
        {"model": SimulationEntry("CaMa-Flood", str(folder))},
    )
    for mode in ("quick", "deep"):
        findings = _simulation_findings(cfg, registry, comparison_only=False, mode=mode)
        assert any("Cell centers" in err for err in findings["model"]["errors"])
    with pytest.raises(ConfigError, match="Cell centers"):
        adapter.build_legacy_namelists(cfg)
