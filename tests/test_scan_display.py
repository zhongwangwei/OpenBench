"""Scan diagnostics stay visible without becoming evaluation configuration."""

import click
import pytest

from openbench.cli import init_cmd, sim
from openbench.data.sim_scanner import SimulationCase, SimulationScanResult
from tests.conftest import require_qt_widgets


@pytest.fixture
def case(tmp_path):
    case = SimulationCase("Case", tmp_path, "CoLM", 0, data_type="grid", grid_res=1.875, prefix="hist_")
    case.lon_res = 2.5
    case.time_count = 24
    case.time_count_kind = "estimated"
    case.coverage_periods = ["2001", "2003"]
    case.coverage_gaps = ["2002"]
    case.excluded_files = ["mergetime.nc"]
    case.damaged_files = [f"hist_2002_{month:02d}.nc (empty file)" for month in range(1, 6)]
    return case


def _assert_details(output):
    assert "2.5° × 1.875°" in output
    assert "Time steps (estimated): 24" in output
    assert "File periods: 2001, 2003" in output
    assert "Missing file periods: 2002" in output
    assert "mergetime.nc" in output
    assert "hist_2002_01.nc (empty file)" in output
    assert "hist_2002_05.nc" not in output


def test_scan_report_and_wizard(case, capsys, monkeypatch):
    result = SimulationScanResult([case.root_dir], [case])
    sim._print_scan_summary(result, dry_run=True)
    _assert_details(capsys.readouterr().out)
    monkeypatch.setattr(init_cmd, "_wizard_confirm", lambda *args, **kwargs: True)
    assert init_cmd._choose_simulation_cases([case]) == [case]
    _assert_details(capsys.readouterr().out)
    report = sim._report_yaml(result, case_depth=2)["cases"][0]
    config = sim._simulation_yaml(result)
    for key in ("time_count_kind", "coverage_periods", "coverage_gaps", "excluded_files", "damaged_files", "lon_res"):
        assert report[key] == getattr(case, key)
        assert key not in str(config)


def test_gui_scan_summary_local_and_remote(case, monkeypatch):
    from openbench.data import sim_scanner

    require_qt_widgets()
    from openbench.gui.pages import page_sim_data as page

    files = ["hist_2001.nc", "hist_2003.nc", "mergetime.nc"]
    monkeypatch.setattr(page, "_glob_nc_local", lambda folder: files)
    monkeypatch.setattr(
        sim_scanner, "scan_simulation_roots", lambda *a, **kw: SimulationScanResult([case.root_dir], [case])
    )
    for _, meta in (
        page._scan_local_cases(str(case.root_dir)),
        page._rehydrate_simulation_cases([dict(vars(case), files=files)]),
    ):
        assert meta["Case"]["files"] == files[:2]
        _assert_details(page._scan_summary({"Case": "CoLM"}, meta, [], None, "en"))


def test_missing_periods_warn_only_when_intersecting_project(case, capsys):
    case.years = [1990, 2005]
    case.coverage_gaps = ["1991", "1998-11..2001-01", "2004-06-22"]
    init_cmd._warn_simulation_case_year_coverage([case], (2002, 2003))
    assert not capsys.readouterr().out
    init_cmd._warn_simulation_case_year_coverage([case], (2000, 2000))
    message = capsys.readouterr().out
    assert "1998-11..2001-01" in message
    assert "1991" not in message and "2004" not in message


def test_station_materialization_retains_damage_reason(case):
    require_qt_widgets()
    from openbench.gui.pages import page_sim_data as page

    case.station_dropped_sites = ["Site1"]
    detail = page._station_materialize_error(vars(case))
    assert "Site1" in detail and "empty file" in detail


@pytest.mark.parametrize("kind", ["measured", "sample"])
def test_time_count_kind_translated(case, kind):
    require_qt_widgets()
    from openbench.gui.pages import page_sim_data as page

    case.time_count_kind = kind
    meta = {case.label: vars(case)}
    assert f"Time steps ({kind}): 24" in page._scan_summary({"Case": "CoLM"}, meta, [], None, "en")
    output = page._scan_summary({"Case": "CoLM"}, meta, [], None, "zh_CN")
    assert "时间步数" in output and "缺失文件时段" in output


def test_init_blocks_selected_damaged_grid_only(case, monkeypatch, tmp_path):
    from openbench.data import sim_scanner

    case.unresolved = ["damaged_files"]
    intact = SimulationCase("Intact", tmp_path / "other", "CoLM", 0, data_type="grid", grid_res=1.0)
    intact.coverage_gaps = ["2001-02"]
    monkeypatch.setattr(
        sim_scanner, "scan_simulation_roots", lambda *a, **kw: SimulationScanResult([tmp_path], [case, intact])
    )
    selection = "1"
    monkeypatch.setattr(init_cmd, "_wizard_prompt", lambda *a, **kw: selection)

    def scan():
        return init_cmd._scan_simulation_config(
            [str(tmp_path)],
            model_name="auto",
            output_path=tmp_path / "case.yaml",
            case_depth=1,
            case_pattern=None,
            exclude=(),
            climatology="off",
            project_years=(2001, 2001),
        )

    with pytest.raises(click.ClickException, match="Damaged simulation files for Case"):
        scan()
    selection = "2"
    assert list(scan()) == ["Intact"]
