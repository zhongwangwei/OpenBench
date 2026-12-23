"""Routing decisions apply only to selected cases and survive final validation."""

import click
import pytest
import yaml
from click.testing import CliRunner

from openbench.cli.init_cmd import _scan_simulation_config
from openbench.cli.sim import sim
from openbench.data.sim_scanner import scan_simulation_roots
from tests.test_cama_scan import _write_output
from tests.test_colm_routing_preview import _routing_case


@pytest.fixture()
def roots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "run"
    root.mkdir()
    _routing_case(root, "unitcat", land=True)
    _routing_case(root, "cama")
    return root


def _prefix(entry):
    return entry.get("variables", {}).get("Streamflow", {}).get("prefix", entry.get("prefix"))


@pytest.mark.parametrize("source", ["run_hist_unitcat_", "run_hist_cama_"])
def test_interactive_choice_survives_validation(roots, source):
    (case,) = scan_simulation_roots([roots], quick=True).cases
    number = next(i for i, label in enumerate(case.routing_choices, 1) if source in label)
    result = CliRunner().invoke(sim, ["scan", str(roots), "--output", "cases.yaml"], input=f"{number}\nyes\nyes\n")
    assert result.exit_code == 0, result.output
    assert "CoLM-CaMa-Flood" in result.output
    assert result.output.count("Select routing source") == 1
    entry = yaml.safe_load((roots.parent / "cases.yaml").read_text())["simulation"]["run"]
    assert _prefix(entry) == source
    assert "routing_choices" not in entry


@pytest.mark.parametrize(
    "args", [["--dry-run"], ["--auto", "--allow-unresolved"], ["--auto", "--routing-prefix", "missing"]]
)
def test_noninteractive_ambiguity_does_not_guess(roots, args):
    result = CliRunner().invoke(sim, ["scan", str(roots), *args])
    assert result.exit_code == 1, result.output
    assert "run_hist_cama_" in result.output and "run_hist_unitcat_" in result.output
    assert "Select routing source" not in result.output
    assert not list(roots.parent.glob("*.yaml"))


def test_noninteractive_source_by_prefix(roots):
    result = CliRunner().invoke(
        sim, ["scan", str(roots), "--auto", "--routing-prefix", "run_hist_cama_", "--output", "cases.yaml"]
    )
    assert result.exit_code == 0, result.output
    entry = yaml.safe_load((roots.parent / "cases.yaml").read_text())["simulation"]["run"]
    assert _prefix(entry) == "run_hist_cama_"


def test_init_selects_standalone_among_coupled_streams(roots):
    _write_output(roots, "bin")
    (case,) = scan_simulation_roots([roots], quick=True, quick_variables=["Streamflow"]).cases
    number = next(i for i, label in enumerate(case.routing_choices, 1) if "Standalone" in label)

    @click.command()
    def wizard():
        entries = _scan_simulation_config(
            [str(roots)],
            model_name="auto",
            variables=["Streamflow"],
            case_depth=5,
            case_pattern=None,
            exclude=(),
            climatology="auto",
            output_path=roots.parent / "openbench.yaml",
        )
        assert _prefix(entries["run"]) == "outflw"
        assert entries["run"]["model"] == "CaMa-Flood"

    result = CliRunner().invoke(wizard, input=f"yes\n99\n{number}\n")
    assert result.exit_code == 0, (result.output, result.exception)
    assert "CoLM-CaMa-Flood" in result.output and "Standalone" in result.output


def test_coupled_only_is_labelled(tmp_path):
    _routing_case(tmp_path, "cama")
    result = CliRunner().invoke(sim, ["scan", str(tmp_path), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "CoLM-CaMa-Flood" in result.output
    assert "Select routing source" not in result.output
