"""Exercise the complete preview command in a fresh interpreter."""

import os
import subprocess
import sys
from pathlib import Path

import netCDF4


def test_sim_scan_preview_skips_evaluation_and_dataframe_imports(tmp_path):
    case = tmp_path / "CoLM2024"
    case.mkdir()
    with netCDF4.Dataset(case / "US-AAA.nc", "w") as nc:
        nc.createDimension("time", 12)
        nc.createVariable("time", "i4", ("time",))
        nc.createVariable("f_fsena", "f4", ("time",))

    src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ, OPENBENCH_HOME=str(tmp_path), OPENBENCH_REF_ROOT=str(tmp_path))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (src, env.get("PYTHONPATH"))))
    preview = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from openbench.cli.main import cli
cli.main(args=["sim", "scan", sys.argv[1], "--dry-run"], standalone_mode=False)
unneeded = {"openbench.core.metrics", "openbench.core.scores", "xarray", "pandas"}
assert not (unneeded & sys.modules.keys()), unneeded & sys.modules.keys()
""",
            str(case),
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        env=env,
    )
    assert "model=CoLM2024" in preview.stdout


def test_scan_does_not_compact_unrelated_catalogs_before_confirmation():
    from openbench.cli.main import _may_compact_registry

    args = ["sim", "scan", "/cases", "--auto"]
    assert not _may_compact_registry(args)
    assert not _may_compact_registry([*args, "--register-model"])
    assert not _may_compact_registry([*args, "--register-model", "--dry-run"])
    assert not _may_compact_registry(["ref", "scan", "/refs", "--rescan"])


def test_grid_scan_writes_regular_colm_config_without_xarray(tmp_path):
    case = tmp_path / "CoLM2024"
    case.mkdir()
    with netCDF4.Dataset(case / "case_hist_2000-01.nc", "w") as nc:
        for name, values in (("lat", [1.0, 2.0]), ("lon", [3.0, 4.0]), ("time", [52617600])):
            nc.createDimension(name, len(values))
            nc.createVariable(name, "f8", (name,))[:] = values
        nc.variables["time"].units = "minutes since 1900-1-1 0:0:0"
        nc.createVariable("f_fsena", "f4", ("time", "lat", "lon"))
        nc.createVariable("f_lfevpa", "f4", ("time", "lat", "lon"))
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ, OPENBENCH_HOME=str(tmp_path), OPENBENCH_REF_ROOT=str(tmp_path))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (src, env.get("PYTHONPATH"))))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from openbench.cli.main import cli
cli.main(args=["sim","scan",sys.argv[1],"--auto","--output","sim.yaml","--report","report.yaml"], standalone_mode=False)
assert not ({"pandas","xarray"} & sys.modules.keys())
""",
            str(case),
        ],
        check=True,
        cwd=tmp_path,
        env=env,
    )
    assert "tim_res: Month" in (tmp_path / "sim.yaml").read_text()
    assert "2000-01-17" in (tmp_path / "report.yaml").read_text()
