"""CoLM transport streams and independent CaMa runs must not shadow each other."""

import json
from dataclasses import replace

import pytest

from openbench.cli.sim import _show_native_streams, _simulation_yaml
from openbench.config.adapter import simulation_file_layout
from openbench.config.loader import _build_simulation
from openbench.data.registry.manager import get_registry
from openbench.data.sim_scanner import scan_simulation_roots
from tests.test_cama_scan import _write_output
from tests.test_colm_routing_preview import _routing_case


@pytest.mark.parametrize("mode", ["quick", "sample", "deep"])
def test_coupled_cama_identification_without_land(tmp_path, mode, capsys):
    _routing_case(tmp_path, "cama")
    (case,) = scan_simulation_roots([tmp_path], quick=mode == "quick", sample_files=mode == "sample").cases
    assert case.model == "CoLM"
    assert case.prefix == "run_hist_cama_"
    assert not case.unresolved
    _show_native_streams(case)
    assert "CoLM-CaMa-Flood" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["quick", "sample", "deep"])
@pytest.mark.parametrize("fmt", ["nc", "bin", None])
def test_routing_choices_are_self_contained(tmp_path, mode, fmt):
    _routing_case(tmp_path, "unitcat", land=True)
    _routing_case(tmp_path, "cama")
    if fmt:
        _write_output(tmp_path, fmt)
    result = scan_simulation_roots(
        [tmp_path], quick=mode == "quick", sample_files=mode == "sample", quick_variables=["Streamflow"]
    )
    (case,) = result.cases
    assert case.unresolved == ["ambiguous_routing"]
    assert "Streamflow" not in case.variable_overrides
    assert len(case.routing_choices) == (3 if fmt else 2)
    for title, item in json.loads(json.dumps(case.routing_choices)).items():
        choice = replace(case, **item, routing_choices={})
        assert not choice.unresolved
        result.cases = [choice]
        entry = _build_simulation(_simulation_yaml(result)["simulation"])[case.label]
        profile = get_registry().get_model(entry.model)
        flow = simulation_file_layout(entry, profile, "Streamflow")
        prefix = choice.provenance["routing_prefix"]
        assert flow["prefix"] == prefix and not flow["routing_error"]
        if entry.model == "CaMa-Flood":
            assert fmt == flow["inline_vars"]["cama_format"]
            assert "f_fsena" not in item["variables"]
        else:
            assert entry.model == "CoLM"
            assert "f_fsena" in item["variables"]
            assert prefix in ("run_hist_unitcat_", "run_hist_cama_")
            land = simulation_file_layout(entry, profile, "Sensible_Heat")
            assert land["prefix"] == "run_hist_"
            assert land["inline_vars"].get("grid_res", entry.grid_res) == 0.5
            assert flow["inline_vars"].get("grid_res", entry.grid_res) == 0.25
            assert flow["inline_vars"].get("tim_res", entry.tim_res) == "Day"


def test_land_only_needs_no_routing_choice(tmp_path):
    _routing_case(tmp_path, "cama", land=True)
    _routing_case(tmp_path, "unitcat")
    _write_output(tmp_path, "nc")
    (case,) = scan_simulation_roots([tmp_path], quick=True, quick_variables=["Sensible_Heat"]).cases
    assert case.model == "CoLM" and not case.routing_choices
    assert case.prefix == "run_hist_"
    assert not case.unresolved


def test_mixed_land_and_streamflow_requires_land_capable_source(tmp_path):
    _routing_case(tmp_path, "cama", land=True)
    _write_output(tmp_path, "nc")
    (case,) = scan_simulation_roots([tmp_path], quick=True, quick_variables=["Streamflow", "Sensible_Heat"]).cases
    assert case.model == "CoLM" and not case.routing_choices and not case.unresolved
    assert case.variable_overrides["Streamflow"]["prefix"] == "run_hist_cama_"


def test_explicit_colm_isolates_land_from_standalone_outputs(tmp_path):
    _routing_case(tmp_path, "cama", land=True)
    _write_output(tmp_path, "nc")
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM2024", quick=True).cases
    assert case.prefix == "run_hist_"
    assert case.variable_overrides["Streamflow"]["prefix"] == "run_hist_cama_"
    assert not case.unresolved and not case.routing_choices


def test_quick_routing_choices_reuse_land_header(tmp_path, monkeypatch):
    from openbench.data import sim_scanner

    _routing_case(tmp_path, "cama", land=True)
    _routing_case(tmp_path, "unitcat")
    opened = []
    original = sim_scanner.open_nc_header

    def record_header(dataset, path, *args, **kwargs):
        opened.append(path)
        return original(dataset, path, *args, **kwargs)

    monkeypatch.setattr(sim_scanner, "open_nc_header", record_header)
    (case,) = scan_simulation_roots([tmp_path], quick=True).cases
    assert len(case.routing_choices) == 2
    assert len(set(opened)) == len(opened) == 3
