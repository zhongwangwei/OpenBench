"""Cache status must be observational and clearing is scoped to the preview."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from openbench.cli.main import cli


@pytest.fixture
def families(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_REGRID_WEIGHT_CACHE_DIR", str(tmp_path / "regrid"))
    monkeypatch.setenv("OPENBENCH_REGRID_WEIGHT_CACHE_MAX_MB", "0")
    root = Path.home() / ".openbench/cache"
    paths = [
        tmp_path / "regrid" / ("weights-" + "a" * 64 + ".npz"),
        root / "sim-scan" / ("a" * 64 + ".json"),
        root / "merged-stations" / ("b" * 64 + ".npz"),
        root / "headers" / "header-abc.json",
    ]
    for path in paths:
        path.parent.mkdir(parents=True)
        path.write_bytes(b"cache")
        path.with_name("notes" + path.suffix).write_bytes(b"keep")
    paths[0].with_name("weights-other.npz").write_bytes(b"keep")
    return paths


def test_status_without_flags_reports_all_without_pruning(families):
    result = CliRunner().invoke(cli, ["cache", "status"])
    assert result.exit_code == 0, result.output
    for path in families:
        assert str(path.parent) in result.output
        assert path.exists()
    result = CliRunner().invoke(cli, ["cache", "status", "--json"])
    data = json.loads(result.output)
    assert set(data) == {"regrid", "sim-scan", "merged-stations", "headers"}
    assert all(v["bytes"] == 5 and v["files"] == 1 for v in data.values())
    assert all(p.exists() for p in families)


@pytest.mark.parametrize("pick", [1, 2, 3, 4])
def test_confirm_only_selected_cache(pick, families):
    result = CliRunner().invoke(cli, ["cache", "clear"], input=f"{pick}\nyes\n")
    assert result.exit_code == 0, result.output
    assert "5 B" in result.output and str(families[pick - 1].parent) in result.output
    assert families[0].with_name("weights-other.npz").exists()
    for i, path in enumerate(families, 1):
        assert path.exists() == (i != pick)
        assert path.with_name("notes" + path.suffix).exists()


@pytest.mark.parametrize("response", ["back\n", "0\n", "1\nback\n2\nno\n"])
def test_cancel_or_back_does_not_delete(response, families):
    result = CliRunner().invoke(cli, ["cache", "clear"], input=response)
    assert result.exit_code == 0, result.output
    assert all(p.exists() for p in families)


@pytest.mark.parametrize("args", [["clear", "--yes"], ["clear", "--dir", "."], ["status", "--dir", "."]])
def test_flags_require_explicit_family(args, families):
    result = CliRunner().invoke(cli, ["cache", *args])
    assert result.exit_code != 0 and "--regrid" in result.output
    assert all(p.exists() for p in families)


def test_protect_links_and_replaced_files(families, monkeypatch):
    from openbench.cli import _wizard

    victim = families[1]
    link = victim.with_name("c" * 64 + ".json")
    try:
        link.symlink_to(families[0])
    except OSError:
        pytest.skip("Creating symlinks is unavailable")

    def change_during_prompt(*args, **kwargs):
        victim.write_bytes(b"updated entry")
        return True

    monkeypatch.setattr(_wizard, "confirm", change_during_prompt)
    result = CliRunner().invoke(cli, ["cache", "clear"], input="2\n")
    assert result.exit_code == 0, result.output
    assert link.is_symlink() and families[0].exists() and victim.read_bytes() == b"updated entry"
