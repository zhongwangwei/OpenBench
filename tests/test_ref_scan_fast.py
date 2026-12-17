"""I/O bounds for reference discovery and sampled metadata inspection."""

import os
from collections import Counter
from pathlib import Path

import netCDF4
from click.testing import CliRunner

from openbench.cli.main import cli
from openbench.data.registry import scanner


def test_dry_run_lists_each_standard_dataset_once_without_reading_headers(tmp_path, monkeypatch):
    root = tmp_path / "Reference"
    home = tmp_path / "home"
    monkeypatch.setenv("OPENBENCH_HOME", str(home))
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", None)
    monkeypatch.setattr(scanner, "_load_package_reference_profiles", lambda: {})
    dirs = [root / "Grid/LowRes/Water/Runoff/A", root / "Station/Heat/Flux/B"]
    for directory in dirs:
        directory.mkdir(parents=True)
        for year in range(2000, 2006):
            (directory / f"daily_{year}.NC4").touch()
    calls = Counter()
    scan = os.scandir

    def counted(path):
        calls[path] += 1
        return scan(path)

    opened = []
    monkeypatch.setattr(os, "scandir", counted)
    monkeypatch.setattr(netCDF4, "Dataset", lambda *args: opened.append(args))
    result = CliRunner().invoke(cli, ["ref", "scan", str(root), "--dry-run", "--rescan"])
    assert result.exit_code == 0, result.output
    assert result.output.count("6 files") == 2
    assert not opened
    assert [calls[p] + calls[str(p)] for p in dirs] == [1, 1]
    assert not (home / ".openbench").exists()

    (dirs[0] / "daily_2006.nc").touch()
    groups = scanner.scan_reference_directory(root)
    assert groups[0].variants["LowRes"].file_count == 7


def test_flat_grid_opens_each_sample_once_and_keeps_resolution_checks(tmp_path, monkeypatch):
    directory = tmp_path / "Grid/Water/Runoff/Example"
    directory.mkdir(parents=True)
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", {})
    for year in range(2000, 2005):
        first = directory / f"data_{year}_01.nc"
        with netCDF4.Dataset(first, "w") as ds:
            ds.createDimension("lat", 2)
            ds.createDimension("lon", 2)
            ds.createVariable("lat", "f4", ("lat",))[:] = [0, 0.25 if year == 2002 else 0.5]
            ds.createVariable("runoff", "f4", ("lat", "lon"))
        for month in range(2, 13):
            (directory / f"data_{year}_{month:02}.nc").hardlink_to(first)
    opened = []
    dataset = netCDF4.Dataset

    def counted(path, *args, **kwargs):
        opened.append(Path(path).name)
        return dataset(path, *args, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", counted)
    groups = scanner.scan_reference_directory(tmp_path)
    inspection = groups[0].variants["LowRes"].nc_inspections["Runoff"]
    assert inspection["inconsistent_grid_res"] == [0.25, 0.5]
    assert inspection["varname"] == "runoff"
    assert opened == ["data_2000_01.nc", "data_2002_07.nc", "data_2004_12.nc"]


def test_shared_profile_lists_directory_once_and_matches_all_variables(tmp_path, monkeypatch):
    relative = "Grid/LowRes/Composite/Example"
    directory = tmp_path / relative
    directory.mkdir(parents=True)
    for filename in ("Rain_daily_2001.NC", "SNOW_daily_2001.nc4", "extra.nc"):
        (directory / filename).touch()
    profile = {
        "scan": {"layout": "grid_composite_files", "root_sub_dir": relative},
        "variables": {
            "Rain": {"file_glob": ["rain*.nc", "rain*.nc4"]},
            "Snow": {"file_glob": "snow*.NC4"},
        },
    }
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", {"Example": profile})
    calls = []
    scan = os.scandir

    def counted(path):
        if path == directory:
            calls.append(path)
        return scan(path)

    monkeypatch.setattr(os, "scandir", counted)
    groups = scanner.scan_reference_directory(tmp_path)
    variant = groups[0].variants["LowRes"]
    assert set(variant.variables) == {"Rain", "Snow"}
    assert variant.file_count == 2
    assert variant.tim_res == "Day"
    assert calls == [directory]


def test_absent_profile_root_with_mixed_globs_does_not_abort_discovery(tmp_path, monkeypatch):
    profile = {
        "scan": {"layout": "grid_composite_files", "root_sub_dir": "Grid/LowRes/Composite/Absent"},
        "variables": {"Rain": {"file_glob": ["*.nc", "**/*.nc4"]}},
    }
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", {"Absent": profile})
    assert scanner.scan_reference_directory(tmp_path) == []


def test_failed_first_sample_keeps_readable_fallback(tmp_path):
    (tmp_path / "a.nc").touch()
    with netCDF4.Dataset(tmp_path / "b.nc", "w") as ds:
        ds.createDimension("time", 2)
        ds.createVariable("heat", "f4", ("time",))
    info = scanner.inspect_nc_file(tmp_path)
    assert info["varname"] == "heat"
    assert info["detected_data_type"] == "stn"
    assert info["prefix"] == "b"
    assert "inspection_failed" not in info
