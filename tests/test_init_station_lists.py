"""Only accepted station cases need CSVs. Publish them together with the YAML."""

from pathlib import Path

import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from openbench.cli import init_cmd
from openbench.cli.main import cli
from openbench.data import sim_scanner
from tests.test_cli_stubs import _init_options_input, _install_single_reference_registry
from tests.test_sim_scanner import _write_station_nc


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    _install_single_reference_registry(monkeypatch)
    return tmp_path / "Simulation" / "DEF_Interception_scheme", tmp_path / "方案 1" / "openbench_station.yaml"


def _init(root, output, *args, selection="yes", finish=True):
    answers = ("yes\n" if output.exists() else "") + "\n\n2000\n2005\n\n" + selection + "\n"
    if finish:
        answers += _init_options_input()
    return CliRunner().invoke(
        cli,
        ["init", "--no-ref-check", "--sim-root", str(root), "--sim-model", "CoLM2024", "-o", str(output), *args],
        input=answers,
    )


def _table(output, label):
    cfg = yaml.safe_load(output.read_bytes())
    csv = Path(cfg["simulation"][label]["fulllist"])
    assert csv.is_absolute() and csv.is_file()
    return csv


def test_init_builds_selected_station_csv_and_reuses_only_current_inputs(project, monkeypatch):
    root, output = project
    _write_station_nc(root / "US-AAA.nc", var_name="f_lfevpa")
    other = root.parent / "Other"
    _write_station_nc(other / "US-BBB.nc", site_id="US-BBB", var_name="f_lfevpa")
    result = _init(root.parent, output, selection=root.name)
    assert result.exit_code == 0, (result.output, result.exception)
    assert yaml.safe_load(output.read_bytes())["simulation"][root.name]["model"] == "CoLM"
    assert "Existing station CSV for" not in result.output
    csv = _table(output, root.name)
    assert csv == output.parent / "openbench_station_sim_station_lists" / root.name / f"{root.name}_stations.csv"
    assert list(output.parent.rglob("*.csv")) == [csv]
    assert not list(root.parent.rglob("*.csv"))
    assert pd.read_csv(csv).sim_dir.tolist() == [str(root / "US-AAA.nc")]
    stamp = csv.stat().st_mtime_ns
    with monkeypatch.context() as patch:
        patch.setattr(sim_scanner, "materialize_station_cases", lambda *a, **kw: pytest.fail("reopened stations"))
        again = _init(root.parent, output, selection=root.name)
        assert again.exit_code == 0, (again.output, again.exception)
        assert "Reusing" in again.output and csv.stat().st_mtime_ns == stamp
    _write_station_nc(root / "US-CCC.nc", site_id="US-CCC", var_name="f_lfevpa")
    updated = _init(root.parent, output, selection=root.name)
    assert updated.exit_code == 0, (updated.output, updated.exception)
    assert pd.read_csv(_table(output, root.name)).ID.tolist() == ["US-AAA", "US-CCC"]


def test_init_nested_merges_keep_final_paths_and_exclusions(project):
    import dask.array as da

    # Reproduce a long-lived process that already has Dask worker threads.
    da.arange(4, chunks=2).sum().compute(scheduler="threads")
    root, output = project
    for site in ("US-AAA", "US-BBB", "US-CCC"):
        for year in (2000, 2001):
            _write_station_nc(root / site / "history" / f"{year}.nc", site_id=site, start=f"{year}-01-01")
    result = _init(root, output, "--sim-exclude", "US-BBB")
    assert result.exit_code == 0, (result.output, result.exception)
    csv = _table(output, root.name)
    df = pd.read_csv(csv)
    assert sorted(df.ID.tolist()) == ["US-AAA", "US-CCC"]
    assert all(Path(p).is_file() and Path(p).parent == csv.parent / "merged" for p in df.sim_dir)


@pytest.mark.parametrize("failure", ["cancel", "write", "bad_station"])
def test_failed_init_preserves_prior_yaml_and_station_lists(project, monkeypatch, failure):
    root, output = project
    _write_station_nc(root / "US-AAA.nc")
    result = _init(root, output)
    assert result.exit_code == 0, (result.output, result.exception)
    csv = _table(output, root.name)
    before = (output.read_bytes(), csv.read_bytes())
    new = root / "US-ZZZ.nc"
    if failure == "bad_station":
        new.write_bytes(b"broken")
    else:
        _write_station_nc(new, site_id="US-ZZZ")
    if failure == "write":

        def fail(*args):
            raise OSError("test write failure")

        monkeypatch.setattr(init_cmd, "_atomic_text_write", fail)
    result = _init(root, output, finish=failure != "cancel")
    assert result.exit_code != 0
    if failure == "bad_station":
        assert "US-ZZZ" in result.output
    assert (output.read_bytes(), csv.read_bytes()) == before
    assert not list(output.parent.glob(".ob-*"))


def test_init_never_replaces_edited_station_csv(project):
    root, output = project
    _write_station_nc(root / "US-AAA.nc")
    result = _init(root, output)
    assert result.exit_code == 0, (result.output, result.exception)
    csv = _table(output, root.name)
    csv.write_text("keep my edits", encoding="utf-8")
    result = _init(root, output)
    assert result.exit_code == 0, (result.output, result.exception)
    assert csv.read_text(encoding="utf-8") == "keep my edits"
    assert _table(output, root.name) != csv


def test_manual_option_accepts_custom_list_without_materialization(project, monkeypatch):
    root, output = project
    _write_station_nc(root / "US-AAA.nc")
    table = root.parent / "选定站点.csv"
    table.write_text("ID,sim_dir\nUS-AAA,US-AAA.nc\n", encoding="utf-8")
    monkeypatch.setattr(sim_scanner, "materialize_station_cases", lambda *a, **kw: pytest.fail("auto scan"))
    result = _init(root, output, "--manual-station-lists", selection=f'yes\n"{table}"')
    assert result.exit_code == 0, (result.output, result.exception)
    assert _table(output, root.name) == table
    assert not list(output.parent.glob("*_sim_station_lists*"))


def test_same_stem_configs_cannot_redirect_each_others_data(project):
    root, output = project
    second = output.with_suffix(".yml")
    other = root.parents[1] / "Elsewhere" / root.name
    for directory in (root, other):
        _write_station_nc(directory / "US-AAA.nc")
    for folder, path in ((root, output), (other, second)):
        result = _init(folder, path)
        assert result.exit_code == 0, (result.output, result.exception)
    for folder, path in ((root, output), (other, second)):
        assert pd.read_csv(_table(path, root.name)).sim_dir.tolist() == [str(folder / "US-AAA.nc")]


@pytest.mark.parametrize("reuse", [True, False])
def test_station_membership_change_before_saving_is_detected(project, monkeypatch, reuse):
    root, output = project
    _write_station_nc(root / "US-AAA.nc")
    if reuse:
        assert _init(root, output).exit_code == 0
    old = output.read_bytes() if reuse else None
    prompt = init_cmd._prompt_analysis_options

    def add_station(*args):
        _write_station_nc(root / "US-BBB.nc", site_id="US-BBB")
        return prompt(*args)

    monkeypatch.setattr(init_cmd, "_prompt_analysis_options", add_station)
    result = _init(root, output)
    assert result.exit_code != 0 and "Station inputs changed" in result.output
    assert (output.read_bytes() if output.exists() else None) == old


def test_init_relative_simulation_root_and_sidecar_invalidation(project):
    root, output = project
    _write_station_nc(root / "US-AAA.nc", start="2000-01-01", periods=48)
    sidecar = root / "station_case.csv"
    for start in (2000, 2002):
        sidecar.write_text(f"ID,SYEAR,EYEAR,LON,LAT\nUS-AAA,{start},2003,-100,40\n")
        result = _init(root.relative_to(Path.cwd()), output)
        assert result.exit_code == 0, (result.output, result.exception)
        frame = pd.read_csv(_table(output, root.name))
        assert frame.sim_dir.tolist() == [str(root / "US-AAA.nc")]
        assert frame.use_syear.tolist() == [start]


def test_init_station_from_simulation_cwd_uses_private_lists(project, monkeypatch, tmp_path):
    root, _ = project
    _write_station_nc(root / "US-AAA.nc")
    monkeypatch.chdir(root)
    result = CliRunner().invoke(
        cli,
        ["init", "--no-ref-check", "--sim-root", ".", "--sim-model", "CoLM2024"],
        input="\n\n2000\n2005\n\nyes\n" + _init_options_input(),
    )
    assert result.exit_code == 0, (result.output, result.exception)
    output = next(root.glob("openbench_init_*.yaml"))
    csv = _table(output, root.name)
    assert csv.is_relative_to(tmp_path / "home/.openbench/station_lists")
    assert "outside" in result.output and str(csv) in result.output
    assert not list(root.rglob("*.csv"))
    assert pd.read_csv(csv).sim_dir.tolist() == [str(root / "US-AAA.nc")]
    repeated = _init(".", output)
    assert repeated.exit_code == 0 and "Reusing station CSV" in repeated.output
    assert _table(output, root.name) == csv


def test_init_station_with_both_destinations_inside_inputs_explains_output_option(project, monkeypatch):
    root, _ = project
    _write_station_nc(root / "US-AAA.nc")
    monkeypatch.chdir(root)
    monkeypatch.setenv("OPENBENCH_HOME", str(root / "home"))
    result = _init(".", root / "openbench.yaml")
    assert result.exit_code == 1
    assert "--output" in result.output and "--station-output" not in result.output
    assert not list(root.rglob("*.csv"))


@pytest.mark.parametrize("link", [False, True])
def test_init_numbers_lists_when_name_taken_by_file_or_link(project, link):
    root, output = project
    _write_station_nc(root / "US-AAA.nc")
    output.parent.mkdir()
    taken = output.with_name(f"{output.stem}_sim_station_lists")
    if link:
        try:
            taken.symlink_to(root, target_is_directory=True)
        except OSError:
            pytest.skip("directory symlinks unavailable")
    else:
        taken.write_text("user")
    result = _init(root, output)
    assert result.exit_code == 0, (result.output, result.exception)
    csv = _table(output, root.name)
    assert csv.parent.parent.name == taken.name + "_2"
    assert taken.is_symlink() if link else taken.read_text() == "user"
    assert not list(root.rglob("*.csv"))
