"""The menu must reach the same Click commands as explicit invocation."""

from pathlib import Path

import click
import pytest
import yaml
from click.testing import CliRunner

from openbench.cli.main import _may_compact_registry, cli


def invoke(*argv, keys):
    return CliRunner().invoke(cli, argv, input=keys)


def test_exit_and_help_keep_registry_untouched():
    for args, keys in (((), "0\n"), (("--help",), ""), ((), "4\nback\n0\n")):
        result = invoke(*args, keys=keys)
        assert result.exit_code == 0, result.output
        assert "OpenBench" in result.output
    assert "Select an action" not in invoke("--help", keys="").output
    assert not (Path.home() / ".openbench").exists()


@pytest.mark.parametrize(
    "choice,command",
    [
        ("1", "init"),
        ("2", "check"),
        ("3", "run"),
        ("4\n1", "ref scan"),
        ("4\n2", "ref register"),
        ("4\n3", "ref register-profile"),
        ("4\n4", "ref generate-station-list"),
        ("5", "sim scan"),
        ("6\n1", "model register"),
        ("6\n2", "model import"),
        ("6\n3", "model export"),
        ("7", "migrate"),
        ("8\n1", "cache status"),
        ("8\n2", "cache clear"),
        ("9", "gui"),
        ("10\n1", "registry diff"),
    ],
)
def test_dispatches_to_real_command(monkeypatch, choice, command):
    cmd = cli
    with click.Context(cli) as ctx:
        for part in command.split():
            cmd = cmd.get_command(ctx, part)
    calls = []
    monkeypatch.setattr(cmd, "callback", lambda **kwargs: calls.append(click.get_current_context().command_path))
    out = invoke(keys=choice + "\n")
    assert out.exit_code == 0, out.output
    assert calls == ["cli " + command]


def test_nested_invalid_then_back_then_read_only_command():
    result = invoke(keys="4\n99\n0\n6\n4\n")
    assert result.exit_code == 0, result.output
    assert "CoLM" in result.output


@pytest.mark.parametrize(
    "argv", [["run"], ["model", "register"], ["model", "import"], ["ref", "register"], ["ref", "register-profile"]]
)
def test_cancelled_wizard_does_not_compact(argv):
    assert not _may_compact_registry(argv)


@pytest.mark.parametrize(
    "group,folder,catalog", [("ref", "references", "reference_catalog.yaml"), ("model", "models", "model_catalog.yaml")]
)
def test_no_write_on_declining_catalog_delete(group, folder, catalog):
    p = Path.home() / ".openbench" / folder / catalog
    p.parent.mkdir(parents=True)
    original = yaml.safe_dump({"Example": {"name": "Example", "description": "custom", "variables": {}}})
    p.write_text(original)
    result = invoke(group, "delete", keys="1\nback\n1\nn\n")
    assert result.exit_code == 0, result.output
    assert "Example" in result.output and result.output.count(str(p)) == 2
    assert p.read_text() == original and list(p.parent.iterdir()) == [p]


def test_no_flags_injected_by_menu_name():
    result = invoke("model", keys="5\n--help\nCoLM\n")
    assert result.exit_code == 0, result.output
    assert "CoLM" in result.output and "Usage:" not in result.output


@pytest.mark.parametrize("command", ["model delete", "ref delete", "registry reset"])
def test_destructive_flags_need_named_target(command):
    result = invoke(*command.split(), "--yes", keys="1\n")
    assert result.exit_code == 2 and "Missing argument" in result.output


def test_restore_bundled_value_from_menu():
    p = Path.home() / ".openbench/models/model_catalog.yaml"
    p.parent.mkdir(parents=True)
    p.write_text("CoLM:\n  description: My description\n")
    result = invoke(keys="10\n2\n1\nback\n1\ny\n")
    assert result.exit_code == 0, result.output
    assert result.output.count("My description") == 2
    assert "CoLM" not in (yaml.safe_load(p.read_text()) or {})


def test_cannot_delete_a_changed_entry(monkeypatch):
    p = Path.home() / ".openbench/references/reference_catalog.yaml"
    p.parent.mkdir(parents=True)
    p.write_text("Local:\n  description: Original\n")

    def confirm(*args, **kwargs):
        p.write_text("Local:\n  description: Revised\n")
        return True

    monkeypatch.setattr("openbench.cli._wizard.confirm", confirm)
    result = invoke("ref", "delete", keys="1\n")
    assert result.exit_code == 1 and "changed during review" in result.output
    assert "Revised" in p.read_text()
