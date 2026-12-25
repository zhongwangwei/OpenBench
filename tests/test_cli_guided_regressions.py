"""Regression tests for CLI auto-guided / wizard fixes."""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xarray as xr
import yaml
from click.testing import CliRunner

from openbench.cli.init_cmd import _infer_project_resolution_fields, _parse_simulation_roots
from openbench.cli.main import cli
from openbench.data.registry._tim_res import _tim_res_rank


class _TerminalInput(BytesIO):
    def __init__(self, text: str):
        super().__init__(text.encode("utf-8"))

    def isatty(self) -> bool:
        return True


def test_parse_simulation_roots_resolves_parent_dir_token(tmp_path, monkeypatch):
    parent = tmp_path / "MySimParent"
    child = parent / "work"
    child.mkdir(parents=True)
    monkeypatch.chdir(child)
    assert _parse_simulation_roots("..") == [str(parent.resolve())]
    assert Path(_parse_simulation_roots("..")[0]).name == "MySimParent"
    assert _parse_simulation_roots(".") == [str(child.resolve())]


def test_init_date_range_mismatch_non_tty_fails_and_tty_reprompts(tmp_path, monkeypatch):
    env = {"OPENBENCH_HOME": str(tmp_path / "ob_home")}
    out_yaml = tmp_path / "dr_mismatch.yaml"
    runner = CliRunner()

    # Non-TTY rejects years that do not cover --date-range
    bad_inputs = "\n".join(
        [
            "demo",
            "./out",
            "2004",
            "2010",
            "Precipitation",
            "1",
            "",
            "",
            "-90,90",
            "-180,180",
            "Month",
            "0.5",
            "intersection",
            "n",
            "n",
            "n",
            "auto",
            "",
            "",
            "n",
            "n",
        ]
    )
    res_nontty = runner.invoke(
        cli,
        ["init", "-o", str(out_yaml), "--no-ref-check", "--date-range", "2026-12-20,2026-12-24"],
        input=bad_inputs + "\n",
        env=env,
    )
    assert res_nontty.exit_code == 1
    assert "must cover --date-range" in res_nontty.output
    assert not out_yaml.exists()

    # TTY re-prompts cleanly on invalid project name, eyear < syear, date_range mismatch,
    # invalid variable name, and invalid reference selection.
    tty_inputs = "\n".join(
        [
            "bad/name",
            "good_demo",
            "./out",
            "2020",
            "2010",  # eyear < syear -> re-prompt step 1
            "",
            "",
            "2004",
            "2010",  # outside --date-range -> re-prompt step 1
            "",
            "",
            "2026",
            "2026",
            "NotARealVar",
            "Precipitation",
            "999",
            "1",
            "",
            "",  # manual sim placeholder
            "-90,90",
            "-180,180",
            "Month",
            "0.5",
            "intersection",
            "n",
            "n",
            "n",
            "auto",
            "",
            "",
            "n",
            "n",
        ]
    )
    res_tty = runner.invoke(
        cli,
        ["init", "-o", str(out_yaml), "--no-ref-check", "--date-range", "2026-12-20,2026-12-24"],
        input=_TerminalInput(tty_inputs + "\n"),
        env=env,
    )
    assert res_tty.exit_code == 0, res_tty.output
    assert "must be a simple directory name" in res_tty.output
    assert "Start year must be <= end year" in res_tty.output
    assert "must cover --date-range" in res_tty.output
    assert "Invalid variable selection" in res_tty.output
    assert "Reference choice out of range" in res_tty.output
    loaded = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert loaded["project"]["name"] == "good_demo"
    assert loaded["project"]["years"] == [2026, 2026]
    assert loaded["project"]["date_range"] == ["2026-12-20", "2026-12-24"]


def test_ref_register_single_var_prompt_omits_blank_to_skip(tmp_path):
    rdir = tmp_path / "grid_day"
    rdir.mkdir()
    xr.Dataset(
        {"pr": (("time", "lat", "lon"), np.ones((4, 2, 2)), {"units": "mm day-1"})},
        coords={
            "time": np.arange("2026-01-01", "2026-01-05", dtype="datetime64[D]"),
            "lat": [10.0, 11.0],
            "lon": [100.0, 101.0],
        },
    ).to_netcdf(rdir / "pr_2026.nc")
    env = {"OPENBENCH_HOME": str(tmp_path / "ob_home")}
    res = CliRunner().invoke(
        cli,
        ["ref", "register"],
        input=f"RefDay\n{rdir}\n\n\n\n\nPrecipitation\n\n\nno\n",
        env=env,
    )
    assert res.exit_code == 0, res.output
    assert "(blank to skip/finish)" not in res.output
    assert "Standard variable name:" in res.output


def test_ref_scan_bare_back_at_create_directory_reprompts(tmp_path):
    missing1 = tmp_path / "missing_one"
    missing2 = tmp_path / "missing_two"
    env = {"OPENBENCH_HOME": str(tmp_path / "ob_home")}
    res = CliRunner().invoke(
        cli,
        ["ref", "scan"],
        input=f"{missing1}\nback\n{missing2}\nno\n",
        env=env,
    )
    assert res.exit_code == 0, res.output
    assert "Returning to reference root." in res.output
    assert "Reference scan cancelled." in res.output
    assert not missing1.exists()
    assert not missing2.exists()


def test_tim_res_rank_monotonic_and_init_infers_12hour_over_6hour():
    ordered = [
        "Year",
        "3month",
        "Month",
        "8Day",
        "Week",
        "48Hour",
        "Day",
        "12Hour",
        "6Hour",
        "3Hour",
        "2Hour",
        "Hour",
        "30min",
    ]
    ranks = [_tim_res_rank(val) for val in ordered]
    assert all(r > 0 for r in ranks), list(zip(ordered, ranks))
    assert ranks == sorted(ranks)
    assert len(set(ranks)) == len(ranks)
    assert _tim_res_rank("Day") == _tim_res_rank("24Hour")
    assert _tim_res_rank("climatology-year") == _tim_res_rank("Year")
    assert _tim_res_rank("climatology-month") == _tim_res_rank("Month")
    assert _tim_res_rank("unknown-cadence") == -1

    ref_12h = SimpleNamespace(name="Ref12h", tim_res="12Hour", data_type="grid", grid_res=0.25, variables={})
    sim_6h = {"Case1": {"model": "IFS", "tim_res": "6Hour", "grid_res": 0.25}}
    assert _infer_project_resolution_fields({"Precipitation": [ref_12h]}, sim_6h) == {
        "tim_res": "12Hour",
        "grid_res": 0.25,
    }
    # Ensure env isolation sanity
    assert os.path.sep in str(Path("a") / "b")
