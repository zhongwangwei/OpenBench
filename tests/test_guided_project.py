"""Project selection never starts a check or run until the user accepts."""

import pytest
import yaml
from click.testing import CliRunner

from openbench.cli.main import cli


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    file = tmp_path / "test case.yml"
    file.write_text(
        yaml.safe_dump(
            {
                "project": {"name": "Demo", "years": [2000, 2001], "output_dir": "./out", "num_cores": 3},
                "evaluation": {"variables": ["Sensible_Heat", "Latent_Heat"]},
                "simulation": {"CaseA": {"model": "CoLM", "root_dir": "./sim"}},
                "reference": {
                    "Sensible_Heat": "OpenBench_Sensible_Heat_Daily",
                    "Latent_Heat": "OpenBench_Latent_Heat_Daily",
                },
                "comparison": {"enabled": True},
            },
            sort_keys=False,
        )
    )
    return file


@pytest.mark.parametrize("cmd", ["run", "check"])
def test_unattended_requires_config(cmd):
    result = CliRunner().invoke(cli, [cmd, "--variable", "Runoff"])
    assert result.exit_code == 2 and "CONFIG" in result.output


@pytest.mark.parametrize("cmd", ["run", "check"])
def test_cancel_before_preflight(project, monkeypatch, cmd):
    monkeypatch.setattr("openbench.cli.run._run_static_preflight", lambda *a, **k: pytest.fail("run started"))
    monkeypatch.setattr("openbench.cli.check._config_findings", lambda *a, **k: pytest.fail("check started"))
    answers = ["missing.yml", "1", "back", f'"{project}"', "2", "", "back", "1", "deep", "no"]
    if cmd == "run":
        answers = ["1", "all", "resume", "0", "auto", "back", "2", "no"]
    result = CliRunner().invoke(cli, [cmd], input="\n".join(answers) + "\n")
    assert result.exit_code == 0, result.output
    assert "Demo" in result.output and "Returning to" in result.output
    assert not (project.parent / "out").exists()


def test_check_uses_selected_variables_and_depth(project, monkeypatch):
    class StopCheck(Exception):
        pass

    def inspect(cfg):
        assert cfg.evaluation.variables == ["Latent_Heat"]
        raise StopCheck

    monkeypatch.setattr("openbench.cli.check._config_findings", inspect)
    result = CliRunner().invoke(cli, ["check"], input="1\n99\n2\ndeep\nyes\n")
    assert isinstance(result.exception, StopCheck), result.output
    assert "Deep check" in result.output


@pytest.mark.parametrize(("mode", "cores"), [("resume", "2"), ("force", "auto"), ("comparison", "")])
def test_run_uses_selected_mode_and_cores(project, monkeypatch, mode, cores):
    import openbench.cli.run as run

    expected = project.read_bytes()
    monkeypatch.setattr(run, "_run_static_preflight", lambda *a, **kw: None)
    monkeypatch.setattr(run, "simulation_root_errors", lambda cfg: [])
    monkeypatch.setattr(run, "_simulation_fulllist_errors", lambda cfg: [])
    monkeypatch.setattr(run, "_resolve_references_for_run", lambda cfg: [])
    monkeypatch.setattr(run, "_run_model_preflight", lambda cfg, **kw: None)
    monkeypatch.setattr(run, "_release_worker_pools", lambda: None)
    monkeypatch.setattr(run, "_arm_exit_watchdog", lambda status: None)
    seen = []

    def evaluate(cfg, **options):
        seen.append((cfg.evaluation.variables, cfg.project.num_cores, options))
        return {"status": "success"}

    monkeypatch.setattr("openbench.runner.local.run_evaluation", evaluate)
    result = CliRunner().invoke(cli, ["run"], input=f"{project.name}\nlatent_heat\n{mode}\n{cores}\nyes\n")
    assert result.exit_code == 0, result.output
    assert seen == [
        (
            ["Latent_Heat"],
            {"2": 2, "auto": None, "": 3}[cores],
            {"force": mode == "force", "comparison_only": mode == "comparison", "resume": mode == "resume"},
        )
    ]
    assert project.read_bytes() == expected
