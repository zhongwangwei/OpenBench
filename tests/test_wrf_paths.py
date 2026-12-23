"""Native WRF filenames are NetCDF inputs even without an extension."""

import os
from pathlib import Path

import click
import pytest

from openbench.cli._scan_outputs import validate_destinations
from openbench.data._nc_integrity import file_problem
from openbench.data.coordinates import glob_nc, list_nc_directory
from openbench.data.file_lookup import (
    has_netcdf,
    netcdf_inventory,
    single_file_paths,
    year_file_paths,
    year_matches,
)
from openbench.runner.hashing import InputSnapshot, input_file_signature

NAME = "wrfout_d01_2001-01-01_00.00.00"


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "separator",
    [".", pytest.param(":", marks=pytest.mark.skipif(os.name == "nt", reason="Windows forbids filename colons"))],
)
def test_native_wrf_paths_are_consistent_in_runtime_and_inventory(tmp_path, nested, separator):
    name = NAME.replace(".", separator)
    folder = tmp_path / "2001" if nested else tmp_path
    folder.mkdir(exist_ok=True)
    hourly = [name, name.replace("_00", "_01") + ".nc"]
    for filename in (*hourly, name.replace("d01", "d02"), name + ".log", "._" + name, "wrfout_d01_2001"):
        (folder / filename).touch()

    inventory = netcdf_inventory(str(tmp_path))
    expected = [str(folder / name) for name in hourly]
    assert year_file_paths(str(tmp_path), "wrfout_d01_", 2001, "") == expected
    assert year_matches(str(tmp_path), "wrfout_d01_", "", [2001, 2002], inventory=inventory) == {
        2001: expected,
        2002: [],
    }
    assert single_file_paths(str(folder), name, "") == expected[:1]
    assert name in list_nc_directory(folder)[1]
    assert sorted(map(str, glob_nc(tmp_path, recursive=True))) == inventory
    assert len(inventory) == 3
    assert file_problem(folder / name) == "empty file"


def test_native_wrf_inputs_are_protected_and_invalidate_cache(tmp_path):
    data = tmp_path / NAME
    data.write_bytes(b"test")
    assert has_netcdf(tmp_path) and has_netcdf(tmp_path, recursive=True)
    assert InputSnapshot().netcdf_files(tmp_path.parent, Path(tmp_path.name)) == [data]
    section = {"run_dir": str(tmp_path), "run_prefix": "wrfout_d01_", "run_varname": "T2"}
    before = input_file_signature(section, "run")
    assert [item["path"] for item in before["files"]] == [str(data.resolve())]
    with pytest.raises(click.ClickException, match="NetCDF"):
        validate_destinations(data, None, None, [tmp_path])
    data.write_bytes(b"modified")
    assert before != input_file_signature(section, "run")
