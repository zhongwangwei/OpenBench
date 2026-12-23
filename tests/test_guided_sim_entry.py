"""The sim scan wizard previews all inputs but only writes selected cases."""

import click
import pytest
import xarray as xr
import yaml
from click.testing import CliRunner

from openbench.cli.main import cli


@pytest.fixture
def cases(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    root = tmp_path / "Simulation data"
    for case in ("Alpha", "Beta"):
        directory = root / case / "history"
        directory.mkdir(parents=True)
        xr.Dataset(
            {"unknown_flux": (("time", "lat", "lon"), [[[1, 2], [3, 4]], [[1, 2], [3, 4]]])},
            coords={"time": ("time", [0, 1], {"units": "days since 2000-01-01"}), "lat": [1, 2], "lon": [1, 2]},
        ).to_netcdf(directory / "field_2000.nc")
    return root


@pytest.mark.parametrize("flag", ["--auto", "--dry-run", "--deep"])
def test_unattended_scan_requires_roots(flag):
    run = CliRunner().invoke(cli, ["sim", "scan", flag])
    assert run.exit_code == 2
    assert "ROOTS" in run.output and "Simulation directory" not in run.output


def test_empty_variadic_roots_can_be_marked_as_commandline(monkeypatch):
    original = click.Context.get_parameter_source

    def source(ctx, name):
        if name == "roots":
            return click.core.ParameterSource.COMMANDLINE
        return original(ctx, name)

    monkeypatch.setattr(click.Context, "get_parameter_source", source)
    result = CliRunner().invoke(cli, ["sim", "scan"], input="back\n")
    assert result.exit_code == 0 and "Simulation directories" in result.output
    result = CliRunner().invoke(cli, ["sim", "scan", "--model", "auto"])
    assert result.exit_code == 2 and "ROOTS" in result.output


def test_guided_scan_retries_only_selected_model(cases, monkeypatch):
    from openbench.data import sim_scanner

    reads = []
    scan = sim_scanner.scan_simulation_roots

    def record(roots, **kwargs):
        reads.append((list(map(str, roots)), kwargs["quick"], kwargs["model_name"]))
        return scan(roots, **kwargs)

    monkeypatch.setattr(sim_scanner, "scan_simulation_roots", record)
    run = CliRunner().invoke(cli, ["sim", "scan"], input=f'"{cases}"\n2\ninvalid-profile\nCoLM\ny\n')
    assert run.exit_code == 0, run.output
    assert "[1] Alpha" in run.output and "[2] Beta" in run.output
    assert "Unknown model" in run.output
    assert reads[0] == ([str(cases)], True, "auto")
    assert all(roots == [str(cases / "Beta/history")] for roots, quick, _ in reads if not quick)
    report = yaml.safe_load(next(cases.parent.glob("openbench_sim_scan_report_*.yaml")).read_text())
    assert [(c["label"], c["model"]) for c in report["cases"]] == [("Beta", "CoLM")]


def test_guided_scan_back_and_cancel_do_not_write(cases):
    run = CliRunner().invoke(
        cli, ["sim", "scan"], input=f"missing\n{cases}\nback\n{cases}\n1\nback\n2\nCoLM\nback\n1\nCoLM\nn\n"
    )
    assert run.exit_code == 0, run.output
    assert "does not exist" in run.output
    assert run.output.count("Returning to case selection") == 2
    assert not list(cases.parent.glob("*.yaml"))
