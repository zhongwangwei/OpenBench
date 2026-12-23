"""Interactive migration and model transfer use the existing command paths."""

from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from openbench.cli.main import cli


def run(command, *answers):
    return CliRunner().invoke(cli, command.split(), input="".join(f"{value}\n" for value in answers))


@pytest.mark.parametrize("args", ["migrate --force", "model import --yes", "model export -o file.yaml"])
def test_no_prompt_with_options(args):
    assert run(args).exit_code == 2


def test_migration_paths_and_backup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    old = Path("old config.json")
    old.write_text('{"general":{"basename":"Migrated"}}')
    dest = Path("openbench.yaml")
    dest.write_text("precious")
    cancelled = run("migrate", old, "", "no")
    assert cancelled.exit_code == 0 and dest.read_text() == "precious"
    assert not list(tmp_path.glob("*.bak"))
    result = run("migrate", "missing", f'"{old}"', old, "wrong.yaml", "back", f"'{dest}'", "yes")
    assert result.exit_code == 0, result.output
    assert "same file" in result.output and not Path("wrong.yaml").exists()
    assert yaml.safe_load(dest.read_text())["project"]["name"] == "Migrated"
    assert [p.read_text() for p in tmp_path.glob("*.bak")] == ["precious"]


@pytest.mark.parametrize("exists", [True, False])
def test_export_rechecks_destination_after_confirmation(tmp_path, monkeypatch, exists):
    out = tmp_path / "profile.yaml"
    if exists:
        out.write_text("original")

    def confirm(*args, **kwargs):
        out.write_text("another edit")
        return True

    monkeypatch.setattr("openbench.cli._transfer_wizard.confirm", confirm)
    result = run("model export", "CoLM", out)
    assert result.exit_code == 1 and "changed during confirmation" in result.output
    assert out.read_text() == "another edit"
    assert not list(tmp_path.glob("*.bak"))


def test_model_transfer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = Path("profile.yaml")
    export = run("model export", "9999", "1", out, "yes")
    assert export.exit_code == 0, export.output
    profile = yaml.safe_load(out.read_text())
    assert f"[1] {profile['name']}" in export.output
    profile["name"] = "DemoImport"
    out.write_text(yaml.safe_dump(profile))
    old = out.read_bytes()
    assert run("model export", "CoLM", out, "no").exit_code == 0
    assert out.read_bytes() == old
    catalogue = Path.home() / ".openbench/models/model_catalog.yaml"
    cancel = run("model import", out, "no")
    assert cancel.exit_code == 0 and not catalogue.exists()
    result = run("model import", out, "back", out, "yes")
    assert result.exit_code == 0, result.output
    assert "DemoImport" in yaml.safe_load(catalogue.read_text())
    first = catalogue.read_bytes()
    profile["description"] = "changed"
    out.write_text(yaml.safe_dump(profile))
    replace = run("model import", out, "yes")
    assert replace.exit_code == 0 and "Overwrite" in replace.output
    assert catalogue.read_bytes() != first
    assert Path(str(catalogue) + ".bak").read_bytes() == first


@pytest.mark.parametrize("command", ["migrate", "model import", "model export"])
def test_first_back(command):
    assert run(command, "back").exit_code == 0
