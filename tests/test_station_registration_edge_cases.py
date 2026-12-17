"""Protect reference publication and station metadata against malformed inputs."""

from pathlib import Path

import netCDF4
import numpy as np
import pytest
import xarray as xr

from openbench.data import station_scanner as stn
from openbench.data._station_header import StationIndex, fast_station_header
from openbench.data.registry import scanner
from tests.test_ref_scan_publication import _source
from tests.test_station_header import _station


def test_unreadable_samples_block_existing_catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", {})
    (tmp_path / "broken.nc").touch()
    variant = scanner.ScannedDataset("Weather", "LowRes", "Water", "grid", str(tmp_path), {"Streamflow": ""})
    existing = {"variables": {"Streamflow": {"varname": "q"}}}
    with pytest.raises(RuntimeError, match="broken.nc"):
        scanner.register_scanned_dataset(variant, tmp_path / "catalog.yaml", existing)
    assert not (tmp_path / "catalog.yaml").exists()


def test_disappearing_sample_reports_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(scanner, "_glob_nc", lambda d: [d / "missing.nc"])
    info = scanner.inspect_nc_file(tmp_path)
    assert "missing.nc" in info["inspection_failed"]


def test_bad_climatology_time_does_not_drop_grid_resolution(tmp_path):
    ds = xr.Dataset(
        {"q": (("time", "lat", "lon"), np.ones((12, 2, 2)))},
        coords={"time": ("time", np.arange(12), {"units": "days"}), "lat": [0, 0.5], "lon": [1, 1.5]},
    )
    ds.to_netcdf(tmp_path / "climatology.nc")
    assert scanner.inspect_nc_file(tmp_path)["detected_grid_res"] == 0.5


@pytest.mark.parametrize("calendar", ["360_day", "noleap"])
def test_merged_cftime_years_survive_registration(tmp_path, calendar):
    path = tmp_path / "merged.nc"
    xr.Dataset(
        {"q": (("time", "station"), np.ones((2, 2)))},
        coords={
            "time": ("time", [0, 365], {"units": "days since 2000-01-01", "calendar": calendar}),
            "lat": ("station", [2.0, 3.0]),
            "lon": ("station", [5.0, 6.0]),
        },
    ).to_netcdf(path)
    rows = scanner._parse_merged_station_file(path, tmp_path, strict=True)
    assert [r[1:3] for r in rows] == [[2000, 2001], [2000, 2001]]


def test_reference_station_only_decodes_endpoints(tmp_path, monkeypatch):
    path = tmp_path / "station.nc"
    _station().to_netcdf(path)
    decode = netCDF4.num2date
    sizes = []

    def track(values, *a, **kw):
        sizes.append(len(values))
        return decode(values, *a, **kw)

    monkeypatch.setattr(netCDF4, "num2date", track)
    assert scanner._parse_single_station_file(path)[1:3] == [2000, 2001]
    assert sizes == [2]


def test_reference_station_rejects_bad_coords(tmp_path):
    path = tmp_path / "station.nc"
    _source(path)
    with netCDF4.Dataset(str(path), "r+") as nc:
        nc["lon"].assignValue(float("nan"))
    assert scanner._parse_single_station_file(path) is None


def test_sim_station_uses_csv_when_coordinates_are_not_finite(tmp_path):
    path = tmp_path / "sim_US-ARM_2000-2001.NC4"
    _station().assign_coords(lon=np.nan).to_netcdf(path)
    (tmp_path / "stations.csv").write_text("ID,LON,LAT\nUS-ARM,23,45\n")
    row = stn._parse_station_file(path, metadata=stn._load_station_metadata(tmp_path))
    assert (row["ID"], row["use_syear"], row["use_eyear"], row["sim_lon"]) == ("US-ARM", 2000, 2001, 23.0)


def test_sidecar_fallback_selects_exact_path_instead_of_substring(tmp_path):
    path = tmp_path / "1.nc"
    path.touch()
    (tmp_path / "stations.csv").write_text("ID,dir,LON,LAT\nAAA,11.nc,10,11\nBBB,1.nc,12,13\n")
    row = stn._station_metadata_row(stn._load_station_metadata(tmp_path), "1", path)
    assert row["ID"] == "BBB"


def test_verified_cache_survives_relative_path_but_rejects_bool(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    path = Path("stations/A.nc")
    path.parent.mkdir()
    _station().to_netcdf(path)
    index = StationIndex(path.parent)
    metadata, coverage = fast_station_header(path)
    index.remember(path, (1,), metadata, coverage)
    index.save()
    again = StationIndex(path.parent.resolve())
    assert again.lookup(path.resolve(), (1,))[0] == metadata
    next(iter(again.rows.values()))[1] = True
    assert again.lookup(path.resolve(), (1,)) is None


@pytest.mark.parametrize("size", [1, 2])
def test_singleton_station_axes_but_not_grids(tmp_path, size):
    ds = _station().drop_vars(["lat", "lon"]).expand_dims(lat=[35.0] * size, lon=[30.0] * size)
    path = tmp_path / "station.nc"
    ds.to_netcdf(path)
    if size == 2:
        assert fast_station_header(path) is None
    else:
        assert fast_station_header(path)[0].coords == (30.0, 35.0)


def test_failed_batch_identifies_station_and_allows_explicit_subset(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from openbench.cli.main import cli

    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path))
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", {})
    ref = tmp_path / "Reference"
    _source(ref / "Grid/LowRes/Water/Streamflow/Healthy/file.nc", grid=True)
    bad = ref / "Station/Water/Streamflow/MissingCoords/file.nc"
    _source(bad)
    with netCDF4.Dataset(str(bad), "r+") as ds:
        ds["lat"].assignValue(float("nan"))
    args = ["ref", "scan", str(ref), "--rescan", "--auto"]
    runner = CliRunner()
    failed = runner.invoke(cli, args)
    catalog = tmp_path / ".openbench/references/reference_catalog.yaml"
    assert failed.exit_code != 0 and "MissingCoords" in failed.output and "--only" in failed.output
    assert not catalog.exists()
    valid = runner.invoke(cli, [*args, "--only", "Healthy*"])
    assert valid.exit_code == 0, valid.output
    assert "Healthy" in catalog.read_text(encoding="utf-8")
    assert "MissingCoords" not in catalog.read_text(encoding="utf-8")


@pytest.mark.parametrize("remove_directory", [False, True])
def test_standard_preview_requires_a_matching_source_at_publication(tmp_path, monkeypatch, remove_directory):
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", {})
    path = tmp_path / "Grid/LowRes/Water/Streamflow/Source/q_2000.nc"
    _source(path, grid=True)
    variant = scanner.scan_reference_directory(tmp_path)[0].variants["LowRes"]
    assert variant.file_count == 1 and not variant.nc_inspections
    path.unlink()
    if remove_directory:
        path.parent.rmdir()
    with pytest.raises(RuntimeError, match="Source.*rescan"):
        scanner.register_scanned_dataset(variant, tmp_path / "catalog.yaml")
    assert not (tmp_path / "catalog.yaml").exists()


def test_duplicate_station_filenames_index_full_path_once(tmp_path, monkeypatch):
    paths = [tmp_path / name / "history.nc" for name in ("a", "b", "c")]
    for p in paths:
        p.parent.mkdir()
        p.touch()
    (tmp_path / "stations.csv").write_text("ID,DIR\nA,a/history.nc\nB,b/history.nc\nC,c/history.nc\n")
    data = stn._load_station_metadata(tmp_path)
    calls = []
    original = stn._metadata_column

    def trace(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(stn, "_metadata_column", trace)
    assert [stn._station_metadata_row(data, "unmatched", p)["ID"] for p in paths] == ["A", "B", "C"]
    assert len(calls) <= 1
