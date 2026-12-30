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


def test_filter_files_by_date_range_prunes_hourly_and_monthly_safely():
    from openbench.data.file_lookup import filter_files_by_date_range

    hourly = [
        "/d/201201300000.CHRTOUT_DOMAIN1",
        "/d/201201312300.CHRTOUT_DOMAIN1",
        "/d/201202010000.CHRTOUT_DOMAIN1",
        "/d/201202052300.CHRTOUT_DOMAIN1",
        "/d/201202060000.CHRTOUT_DOMAIN1",
        "/d/201202070000.CHRTOUT_DOMAIN1",
    ]
    assert filter_files_by_date_range(hourly, ["2012-02-01", "2012-02-05"]) == hourly[1:5]

    daily = [f"/d/q_2012-01-{day:02d}.nc" for day in range(1, 32)]
    window = ["2012-01-16", "2012-01-18"]
    assert filter_files_by_date_range(daily, window, data_groupby="Day") == daily[14:19]
    chunks = [daily[15], daily[0], daily[7], daily[23]]
    assert filter_files_by_date_range(chunks, window, data_groupby="Day") == [daily[15], daily[7]]

    monthly = [f"/d/sim_{month:02d}.nc" for month in range(1, 13)]  # no year token: kept unchanged
    assert filter_files_by_date_range(monthly, ["2012-06-01", "2012-06-30"]) == monthly

    year_month = [f"/d/sim_2012-{month:02d}.nc" for month in range(1, 13)]
    assert filter_files_by_date_range(year_month, ["2012-06-10", "2012-06-20"]) == year_month[4:7]

    # Range-named and annual files are always kept.
    mixed = ["/d/sim_20120101-20121231.nc", "/d/sim_2012.nc", "/d/sim_20120201.nc"]
    assert filter_files_by_date_range(mixed, ["2012-08-01", "2012-08-05"]) == mixed[:2]

    # Empty-match fallback returns the original list unchanged.
    only_jan = ["/d/sim_20120101.nc", "/d/sim_20120102.nc"]
    assert filter_files_by_date_range(only_jan, ["2012-06-01", "2012-06-05"]) == only_jan


def test_data_file_findings_deep_prunes_headers_with_date_range(tmp_path, monkeypatch):
    from openbench.cli import _check_headers, check

    files = []
    for day in ("20120101", "20120131", "20120201", "20120205", "20120206", "20120815"):
        path = tmp_path / f"{day}0000.CHRTOUT_DOMAIN1"
        path.touch()
        files.append(str(path))

    opened = []

    def fake_check_fields(kind, data_dir, data_groupby, selected, **kwargs):
        opened.extend(selected.get(2012, []))
        return [], []

    monkeypatch.setattr(_check_headers, "check_fields", fake_check_fields)
    errors, warnings = check.data_file_findings(
        "Simulation",
        str(tmp_path),
        prefix="",
        suffix=".CHRTOUT_DOMAIN1",
        data_groupby="Day",
        years=[2012],
        inventory=files,
        mode="deep",
        date_range=["2012-02-01", "2012-02-05"],
    )
    assert errors == [] and warnings == []
    assert [Path(p).name for p in opened] == [
        "201201310000.CHRTOUT_DOMAIN1",
        "201202010000.CHRTOUT_DOMAIN1",
        "201202050000.CHRTOUT_DOMAIN1",
        "201202060000.CHRTOUT_DOMAIN1",
    ]


def test_select_timerange_accepts_lazy_single_step_dataarray():
    import dask.array as da
    import pandas as pd
    import xarray as xr

    from openbench.data._processing_transforms import ProcessingTransformMixin

    class _Proc(ProcessingTransformMixin):
        date_range = ["2000-07-01", "2000-07-02"]
        compare_tim_res = "Day"

    arr = xr.DataArray(
        da.ones((1, 2, 2), dtype="float32"),
        dims=("time", "lat", "lon"),
        coords={"time": pd.DatetimeIndex(["2000-07-01 00:00"]), "lat": [20.0, 21.0], "lon": [100.0, 101.0]},
        name="T2M",
    )
    out = _Proc().select_timerange(arr, 2000, 2000)
    assert out.shape == (1, 2, 2)
