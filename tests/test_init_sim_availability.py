from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner

from openbench.cli.init_cmd import _choose_simulation_cases, _scan_simulation_config
from openbench.data import sim_scanner
from openbench.data.registry.schema import FallbackVar, VariableMapping
from openbench.data.sim_scanner import SimulationCase, SimulationScanResult


def test_simulation_availability_uses_only_scanned_metadata():
    from openbench.data.sim_availability import simulation_availability

    profile = SimpleNamespace(
        variables={
            "Total_Runoff": VariableMapping("ro", "", fallbacks=[FallbackVar("runoff_total")]),
            "Latent_Heat": VariableMapping("le", ""),
            "Net_Radiation": VariableMapping("rn", "", compute="ds['sw'] - ds['lw']"),
            "Surface_Albedo": VariableMapping("alb", "", compute="ds[var]"),
            "Sensible_Heat": VariableMapping("sh", ""),
        }
    )
    requested = ["Runoff", "Latent_Heat", "Net_Radiation", "Surface_Albedo", "Sensible_Heat"]
    fields = ["RUNOFF_TOTAL", "sw", "lw", "LE_sim"]
    overrides = {"Latent_Heat": {"varname": "le_sim"}}
    assert simulation_availability(requested, fields, profile, overrides) == {
        "Runoff": "Direct",
        "Latent_Heat": "Direct",
        "Net_Radiation": "Computable",
        "Surface_Albedo": "Unknown",
        "Sensible_Heat": "Missing",
    }
    assert simulation_availability(["Net_Radiation"], ["sw"], profile) == {"Net_Radiation": "Missing"}
    assert simulation_availability(["Net_Radiation"], ["sw"], profile, sampled=True) == {"Net_Radiation": "Unknown"}
    assert simulation_availability(["Latent_Heat"], [], profile) == {"Latent_Heat": "Unknown"}


@pytest.mark.parametrize("answer", ["all", "yes", "no"])
def test_multiple_simulation_cases_support_previous_confirmation_answers(monkeypatch, tmp_path, answer):
    cases = [SimulationCase(name, tmp_path / name, "CoLM", 1) for name in ("A", "B")]
    monkeypatch.setattr(click, "prompt", lambda *args, **kwargs: answer)
    assert _choose_simulation_cases(cases) == ([] if answer == "no" else cases)


@pytest.mark.parametrize("selection", ["1", "control", "bad\n4\n1,Control"])
def test_select_simulation_before_station_materialization_and_model_retry(tmp_path, monkeypatch, selection):
    cases = [
        SimulationCase("Control", tmp_path / "control", "CoLM2024", 1, years=[2000, 2001], variables=["QRUNOFF"]),
        SimulationCase("Other", tmp_path / "other", "UNRESOLVED", 1, unresolved=["model"], station_layout="flat"),
    ]

    def scan(roots, **kwargs):
        assert kwargs["quick"] is True
        assert kwargs["model_name"] == "auto"
        return SimulationScanResult(roots, cases, [cases[1]])

    monkeypatch.setattr(sim_scanner, "scan_simulation_roots", scan)
    monkeypatch.setattr(sim_scanner, "materialize_station_cases", lambda *args, **kwargs: pytest.fail("full scan"))

    @click.command()
    def select():
        selected = _scan_simulation_config(
            [str(tmp_path)],
            model_name="auto",
            output_path=tmp_path / "openbench.yaml",
            variables=["Total_Runoff"],
            case_depth=5,
            case_pattern=None,
            exclude=(),
            climatology="auto",
        )
        assert list(selected) == ["Control"]

    result = CliRunner().invoke(select, input=selection + "\n")
    assert result.exit_code == 0, result.output
    assert "2000-2001" in result.output and str(cases[0].root_dir) in result.output
    assert "Total_Runoff" in result.output


def test_retry_scans_only_selected_unresolved_case_and_preserves_its_label(tmp_path, monkeypatch):
    unresolved = SimulationCase("Control", tmp_path / "history", "UNRESOLVED", 1, unresolved=["model"])
    resolved = SimulationCase("Known", tmp_path / "known", "CLM5", 1)
    other = SimulationCase("Other", tmp_path / "other", "UNRESOLVED", 1, unresolved=["model"])

    def scan(roots, **kwargs):
        if kwargs["model_name"] == "auto":
            return SimulationScanResult(roots, [unresolved, resolved, other], [unresolved, other])
        assert roots == [unresolved.root_dir]
        assert kwargs["case_depth"] == 0 and kwargs["case_pattern"] is None
        return SimulationScanResult(roots, [SimulationCase("History", unresolved.root_dir, "CoLM", 0)])

    monkeypatch.setattr(sim_scanner, "scan_simulation_roots", scan)
    answers = iter(["1,2", "CoLM"])
    monkeypatch.setattr(click, "prompt", lambda *args, **kwargs: next(answers))
    selected = _scan_simulation_config(
        [str(tmp_path)],
        model_name="auto",
        output_path=tmp_path / "openbench.yaml",
        case_depth=5,
        case_pattern="*",
        exclude=(),
        climatology="auto",
    )
    assert selected["Control"]["model"] == "CoLM"
    assert selected["Known"]["model"] == "CLM5"
    assert "Other" not in selected
