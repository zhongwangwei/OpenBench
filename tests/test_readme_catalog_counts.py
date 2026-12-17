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
        assert f"**{len(refs)}** built-in reference datasets" in readme
        assert f"{grid} gridded and {stations} station" in readme
    else:
        assert f"**{len(manager.list_models())}** built-in profiles" in readme

    result = CliRunner().invoke(cli, [catalog, "list"])
    assert result.exit_code == 0, result.output
    example = readme.split(f"Example `openbench {catalog} list` output:", 1)[1].split("```", 2)[1]
    lines = {" ".join(line.split()) for line in result.output.splitlines()}
    assert example.strip().splitlines()[-1] == result.output.strip().splitlines()[-1]
    for row in example.strip().splitlines():
        if not row.startswith(("...", "─")):
            assert " ".join(row.split()) in lines
