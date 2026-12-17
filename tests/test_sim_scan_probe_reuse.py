"""Probe counts and clock consistency for simulation scans."""

from pathlib import Path

import netCDF4
import pytest

from openbench.data import sim_scanner as scanner
from tests.test_sim_scanner import _write_grid_nc, _write_station_nc


def test_detailed_regular_months_keep_sampled_endpoint_days_and_extra_checks(tmp_path):
    for i in range(24):
        month = f"{2000 + i // 12}-{i % 12 + 1:02}"
        _write_grid_nc(tmp_path / f"q_{month}.nc", periods=1, start=month + "-17", freq="D")
    for sample in (True, False):
        (case,) = scanner.scan_simulation_roots([tmp_path], model_name="CoLM2024", sample_files=sample).cases
        assert case.time_start == "2000-01-17T00:00:00"
        assert case.time_end == "2001-12-17T00:00:00"
        assert case.time_count == 24 and not case.unresolved
    _write_grid_nc(tmp_path / "q_2000-03.nc", periods=1, start="1999-03-17", freq="D")
    (case,) = scanner.scan_simulation_roots([tmp_path], model_name="CoLM2024").cases
    assert "time_coordinate_mismatch" in case.unresolved


@pytest.mark.parametrize("kind", ["scalar", "empty", "wrong_dim"])
def test_station_probe_requires_real_time_axis(tmp_path, kind):
    with netCDF4.Dataset(tmp_path / "example.nc", "w") as ds:
        if kind != "scalar":
            ds.createDimension("x" if kind == "wrong_dim" else "time", 2 if kind == "wrong_dim" else 0)
        ds.createVariable("time", "f8", tuple(ds.dimensions))
    assert not scanner._station_nc_dir_has_time(tmp_path)
    assert not scanner._quick_header(tmp_path / "example.nc")["has_time"]


def test_auto_grid_history_does_not_reopen_headers_to_probe_stations(tmp_path, monkeypatch):
    root = tmp_path / "simulation"
    for i in range(6):
        _write_grid_nc(root / f"case{i}" / "history" / "q_2000-01.nc", periods=1)
    native = netCDF4.Dataset
    opened = []

    def track(path, *a, **kw):
        opened.append(Path(path))
        return native(path, *a, **kw)

    monkeypatch.setattr(netCDF4, "Dataset", track)
    cases = scanner.scan_simulation_roots([root], model_name="CoLM2024", sample_files=True).cases
    assert len(cases) == 6
    assert len(opened) == len(set(opened)) == 6


def test_multi_station_sampling_reuses_metadata_and_still_checks_unsampled_sites(tmp_path, monkeypatch):
    from openbench.data import station_scanner

    root = tmp_path / "stations"
    for i in range(5):
        site = f"US-A{i}"
        for year in (2000, 2001):
            _write_station_nc(root / site / "history" / f"{year}.nc", site_id=site, start=f"{year}-01-01", periods=12)
    (root / "US-A1/history/2001.nc").write_bytes(b"bad")
    result = scanner.scan_simulation_roots([root], model_name="CoLM2024", sample_files=True)
    (case,) = result.cases
    assert case.station_layout == "nested_multi"
    snapshots = result._station_files[root]
    assert {p.parent.parent.name for p in snapshots} == {"US-A0", "US-A2", "US-A4"}
    assert len(snapshots) == 6 and case.time_count == 24
    read = station_scanner._read_metadata

    def check(path):
        assert path not in snapshots
        return read(path)

    monkeypatch.setattr(station_scanner, "_read_metadata", check)
    scanner.materialize_station_cases(result, tmp_path / "lists", num_workers=1)
    assert case.station_dropped_sites == ["US-A1"]
    assert case.station_count == 4 and case.fulllist is None
    assert case in result.unresolved


def test_repeated_patch_station_scan_reuses_clock_but_not_sidecar_coords(tmp_path, monkeypatch):
    import pandas as pd

    from openbench.data import _station_header
    from tests.test_station_relocated import _source

    root = tmp_path / "stn"
    path = root / "US-AAA.nc"
    _source(path)
    for lon in (123, 77):
        (root / "stations.csv").write_text(f"ID,LON,LAT\nUS-AAA,{lon},12\n")
        result = scanner.scan_simulation_roots([root], model_name="CoLM2024", sample_files=True)
        scanner.materialize_station_cases(result, tmp_path / "lists")
        (case,) = result.cases
        assert case.years == [2000, 2002]
        assert pd.read_csv(case.fulllist).sim_lon.iloc[0] == lon
        monkeypatch.setattr(_station_header, "fast_station_header", lambda *args: pytest.fail("cached clock reopened"))
        monkeypatch.setattr(scanner, "_read_time_info", lambda *args, **kwargs: pytest.fail("cached clock reopened"))
