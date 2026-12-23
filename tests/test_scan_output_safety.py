"""Scan destinations must never replace source data or unrelated user files."""

import os
from pathlib import Path

import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from openbench.cli.main import cli
from tests.test_sim_scanner import _write_grid_nc, _write_station_nc


def _scan(tmp_path, root, target, *args):
    return CliRunner().invoke(
        cli,
        [
            "sim",
            "scan",
            str(root),
            "--model",
            "CoLM2024",
            "--auto",
            "--station-output",
            str(target),
            "--output",
            str(tmp_path / "sim.yaml"),
            "--report",
            str(tmp_path / "report.yaml"),
            *args,
        ],
    )


@pytest.mark.parametrize("kind", ["self", "ancestor", "child", "alias", "unmanaged", "inside_output"])
def test_refuse_unsafe_station_destinations(tmp_path, kind):
    root = tmp_path / "source" / "stations"
    nc = root / "US-AAA.nc"
    _write_station_nc(nc)
    target = tmp_path / "lists"
    if kind == "self":
        target = root
    elif kind == "ancestor":
        target = root.parent
    elif kind == "child":
        target = root / "lists"
    elif kind == "alias":
        try:
            target.symlink_to(root, target_is_directory=True)
        except OSError:
            pytest.skip("Creating a directory symlink requires additional privileges")
    elif kind == "inside_output":
        target = tmp_path / "outputs"
        tmp_path = target
    marker = target / "personal.txt"
    if kind == "unmanaged":
        target.mkdir()
        marker.write_text("keep", encoding="utf-8")
    result = _scan(tmp_path, root, target)
    assert result.exit_code != 0 and "--station-output" in result.output
    assert nc.is_file() and not (tmp_path / "sim.yaml").exists()
    if kind == "unmanaged":
        assert marker.read_text(encoding="utf-8") == "keep"
    if kind == "alias":
        assert target.is_symlink()


@pytest.mark.parametrize("action", ["add", "change"])
def test_repeat_scan_preserves_user_files(tmp_path, action):
    root, target = tmp_path / "source", tmp_path / "lists"
    _write_station_nc(root / "US-AAA.nc")
    target.mkdir()
    for _ in range(2):
        result = _scan(tmp_path, root, target)
        assert result.exit_code == 0, (result.output, result.exception)
    csv = next(target.rglob("*.csv"))
    assert pd.read_csv(csv)["ID"].tolist() == ["US-AAA"]
    personal = csv.parent / "personal.txt" if action == "add" else csv
    personal.write_text("keep these edits", encoding="utf-8")
    result = _scan(tmp_path, root, target)
    assert result.exit_code != 0 and "--station-output" in result.output
    assert personal.read_text(encoding="utf-8") == "keep these edits"


def test_output_must_not_replace_report_or_netcdf(tmp_path):
    source = tmp_path / "case" / "f_2000.nc"
    _write_grid_nc(source)
    before = source.read_bytes()
    for report in (tmp_path / "alias" / ".." / "sim.yaml", source):
        result = CliRunner().invoke(
            cli,
            [
                "sim",
                "scan",
                str(source.parent),
                "--model",
                "CoLM2024",
                "--auto",
                "--output",
                str(tmp_path / "sim.yaml"),
                "--report",
                str(report),
            ],
        )
        assert result.exit_code != 0
        assert not (tmp_path / "sim.yaml").exists()
        assert source.read_bytes() == before


def test_report_failure_rolls_back_simulation_and_station_lists(tmp_path, monkeypatch):
    import openbench.cli.sim as sim

    root, target = tmp_path / "source", tmp_path / "lists"
    _write_station_nc(root / "US-AAA.nc")
    result = _scan(tmp_path, root, target)
    assert result.exit_code == 0, result.output
    csv = next(target.rglob("*.csv"))
    sim_path, report = tmp_path / "sim.yaml", tmp_path / "report.yaml"
    sim_path.write_text("previous config", encoding="utf-8")
    old_report = report.read_bytes()
    _write_station_nc(root / "US-BBB.nc", site_id="US-BBB")
    replace = sim.os.replace

    def fail_report(src, dst):
        if Path(dst) == report and ".old." not in str(src):
            raise OSError("simulated report failure")
        return replace(src, dst)

    monkeypatch.setattr(sim.os, "replace", fail_report)
    result = _scan(tmp_path, root, target)
    assert result.exit_code != 0
    assert pd.read_csv(csv)["ID"].tolist() == ["US-AAA"]
    assert sim_path.read_text(encoding="utf-8") == "previous config"
    assert report.read_bytes() == old_report


@pytest.mark.parametrize(("option", "suffix"), [("--output", ""), ("--report", ".bak")])
def test_model_registration_cannot_use_catalog_as_scan_output(tmp_path, monkeypatch, option, suffix):
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    catalog = tmp_path / ".openbench/models/model_catalog.yaml"
    catalog.parent.mkdir(parents=True)
    original = b"PriorModel: {name: PriorModel}\n"
    catalog.write_bytes(original)
    backup = catalog.with_suffix(".yaml.bak")
    backup.write_bytes(b"previous backup")
    root = tmp_path / "data"
    _write_grid_nc(root / "flux_2000.nc", var_name="f_fsena")
    result = CliRunner().invoke(
        cli,
        ["sim", "scan", str(root), "--model", "NewModel", "--register-model", "--auto", option, str(catalog) + suffix],
    )
    assert result.exit_code != 0 and "catalog" in result.output.lower()
    assert catalog.read_bytes() == original and backup.read_bytes() == b"previous backup"
    assert not list(tmp_path.glob("*.yaml"))


@pytest.mark.parametrize("relative", ["settings.yaml", "references/reference_profiles.yaml", "reference_profiles.yaml"])
@pytest.mark.parametrize("suffix", ["", ".bak", ".lock"])
def test_scan_preserves_user_settings_and_profiles(tmp_path, monkeypatch, relative, suffix):
    import click

    from openbench.cli._scan_outputs import validate_destinations

    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path))
    target = tmp_path / ".openbench" / (relative + suffix)
    config, report = tmp_path / "sim.yaml", tmp_path / "report.yaml"
    for args in ((target, report, None), (config, target, None), (config, None, target.parent)):
        with pytest.raises(click.ClickException, match="catalog"):
            validate_destinations(*args, inputs=[])
    assert not target.parent.exists()
    validate_destinations(tmp_path / relative, report, None, inputs=[])


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_existing_yaml_permissions_are_preserved(tmp_path):
    root = tmp_path / "data"
    _write_grid_nc(root / "flux_2000.nc")
    modes = {tmp_path / "sim.yaml": 0o644, tmp_path / "report.yaml": 0o640}
    for path, mode in modes.items():
        path.touch()
        path.chmod(mode)
    result = _scan(tmp_path, root, tmp_path / "station")
    assert result.exit_code == 0, result.output
    assert {path: path.stat().st_mode & 0o777 for path in modes} == modes


@pytest.mark.parametrize("kind", ["ref", "sim"])
def test_cancelled_scan_does_not_compact_catalog(tmp_path, monkeypatch, kind):
    home = tmp_path / "home"
    monkeypatch.setenv("OPENBENCH_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    model = home / ".openbench/models/model_catalog.yaml"
    model.parent.mkdir(parents=True)
    original = yaml.safe_dump({"CoLM2024": {"name": "CoLM2024"}})
    model.write_text(original, encoding="utf-8")
    root = tmp_path / "data"
    data = root / "Grid/LowRes/Heat/Sensible_Heat/Example" if kind == "ref" else root
    _write_grid_nc(data / "flux_2000.nc", var_name="f_fsena")
    args = ["--rescan"] if kind == "ref" else ["--model", "ExampleDraft", "--register-model"]
    result = CliRunner().invoke(cli, [kind, "scan", str(root), *args], input="n\n")
    assert result.exit_code == 0, result.output
    assert model.read_text(encoding="utf-8") == original
    assert [p for p in home.rglob("*") if p.is_file()] == [model]


@pytest.mark.parametrize("option", ["--output", "--report"])
@pytest.mark.parametrize(
    "name",
    [
        "201202290000.CHRTOUT_DOMAIN1",
        "201202290000.chrtout_domain1",
        "WRFOUT_D01_2012-02-29_00.00.00",
        "outflw2012.bin",
        "a.Nc4",
    ],
)
def test_scan_protects_native_inputs(tmp_path, option, name):
    root = tmp_path / "source"
    _write_grid_nc(root / "f_2000.nc")
    target = tmp_path / name
    target.write_bytes(b"original")
    result = _scan(tmp_path, root, tmp_path / "station_lists", option, str(target))
    assert result.exit_code != 0 and "Refusing to overwrite" in result.output
    assert target.read_bytes() == b"original"
