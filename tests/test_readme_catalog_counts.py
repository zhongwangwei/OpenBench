"""Keep README counts and sample rows in sync with the bundled registries."""

from pathlib import Path

import pytest
from click.testing import CliRunner

from openbench.cli.main import cli
from openbench.data.registry import RegistryManager


@pytest.mark.parametrize("catalog", ["ref", "model"])
def test_readme_matches_bundled_catalog(catalog, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path))
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path / "Reference"))
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    manager = RegistryManager()
    if catalog == "ref":
        refs = manager.list_references()
        grid = sum(ref.data_type == "grid" for ref in refs)
        stations = sum(ref.data_type == "stn" for ref in refs)
        count = len(refs)
        assert f"**{count}** built-in reference datasets" in readme
        assert f"{grid} gridded and {stations} station" in readme
    else:
        count = len(manager.list_models())
        assert f"**{count}** built-in profiles" in readme

    result = CliRunner().invoke(cli, [catalog, "list"])
    assert result.exit_code == 0, result.output
    example = readme.split(f"Example `openbench {catalog} list` output:", 1)[1].split("```", 2)[1]
    lines = [line.rstrip() for line in result.output.splitlines() if line.strip()]
    # Two header lines, one row per entry and the total. The README shows the first seven entries.
    assert len(lines) == count + 3
    assert example.strip().splitlines() == [*lines[:9], "...", lines[-1]]
