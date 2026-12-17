"""Portable project names shared by the wizard and YAML reader."""

import pytest
from click.testing import CliRunner

from openbench.cli import init_cmd
from openbench.cli.main import cli
from openbench.config.loader import ConfigError, _build_project
from openbench.config.schema import is_simple_project_name
from tests.test_cli_stubs import _install_single_reference_registry


@pytest.mark.parametrize(
    "name", ["CON", "con.nml", "Lpt9.foo.yaml", "COM¹", "NUL", "a?b", "a*b", "foo.", "case ", "a\x00b"]
)
def test_invalid_project_names_are_rejected_everywhere(name, tmp_path, monkeypatch):
    assert not is_simple_project_name(name)
    with pytest.raises(ConfigError, match="project.name must be a simple directory name"):
        _build_project({"name": name, "years": [2000, 2001], "output_dir": "output"})

    output = tmp_path / "openbench.yaml"
    monkeypatch.setattr(init_cmd, "ensure_user_registry_overlays", lambda: tmp_path / "user")
    _install_single_reference_registry(monkeypatch)
    result = CliRunner().invoke(cli, ["init", "--no-ref-check", "-o", str(output)], input=name + "\n")
    assert result.exit_code != 0
    assert "project.name must be a simple directory name" in result.output
    assert not output.exists()


@pytest.mark.parametrize("name", ["cafe\u0301", "नदी", "试验_一.2", "com10", "con-model_3"])
def test_portable_project_names_are_preserved(name):
    assert is_simple_project_name(name)
    assert _build_project({"name": name, "years": [2000, 2001], "output_dir": "output"}).name == name
