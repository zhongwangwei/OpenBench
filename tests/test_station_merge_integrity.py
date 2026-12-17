"""Station identity and source membership must survive incremental scans."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data import station_scanner as scanner


def _write(path, year, coords=(110.0, 25.0), value=1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset({"Q": ("time", [value])}, coords={"time": pd.date_range(str(year), periods=1)})
    if coords is not None:
        ds = ds.assign_coords(lon=coords[0], lat=coords[1])
    ds.to_netcdf(path)


def _scan(tmp_path):
    return scanner.scan_station_sim_dir(
        str(tmp_path / "raw"), output_dir=str(tmp_path / "combined"), num_workers=1, return_dropped=True
    )


@pytest.mark.parametrize("coords", [(-9999, -9999), (30, 91), (361, 45)])
def test_invalid_nc_coordinates_can_use_a_valid_table(tmp_path, coords):
    root = tmp_path / "raw"
    _write(root / "US-AAA.nc", 2001, coords)
    (root / "station_case.csv").write_text("ID,LON,LAT\nUS-AAA,120,45\n")
    frame, dropped = _scan(tmp_path)
    assert not dropped
    assert tuple(frame.loc[0, ["sim_lon", "sim_lat"]]) == (120, 45)


def test_invalid_table_coordinates_never_become_geographic_locations(tmp_path, caplog):
    root = tmp_path / "raw"
    _write(root / "US-AAA.nc", 2001, None)
    (root / "station_case.csv").write_text("ID,LON,LAT\nUS-AAA,999,999\n")
    frame, _ = _scan(tmp_path)
    assert np.isnan(frame.loc[0, "sim_lon"]) and np.isnan(frame.loc[0, "sim_lat"])
    assert "blank coordinates" in caplog.text


def test_merge_only_reuses_exact_source_set_even_when_year_bounds_are_unchanged(tmp_path, monkeypatch):
    site = tmp_path / "raw/US-AAA/history"
    for year in (2000, 2001, 2002):
        _write(site / f"{year}.nc", year)
    initial, _ = _scan(tmp_path)
    path = Path(initial.loc[0, "sim_dir"])
    with monkeypatch.context() as mp:
        mp.setattr(scanner, "_open_mfdataset_chunked", lambda *a, **k: pytest.fail("unchanged files must reuse"))
        assert _scan(tmp_path)[0].equals(initial)
    middle = site / "2001.nc"
    middle.unlink()
    _scan(tmp_path)
    with xr.open_dataset(path) as merged:
        assert list(merged.time.dt.year.values) == [2000, 2002]
    _write(middle, 2001, value=42)
    os.utime(middle, (1, 1))
    _scan(tmp_path)
    with xr.open_dataset(path) as merged:
        assert list(merged.Q.values) == [1, 42, 1]


def test_conflicting_locations_cannot_be_merged_silently(tmp_path, caplog):
    for site, longitudes in (("US-AAA", [110, 112]), ("US-BBB", [250, -110])):
        for year, lon in enumerate(longitudes, 2001):
            _write(tmp_path / "raw" / site / f"{year}.nc", year, (lon, 30))
    frame, dropped = _scan(tmp_path)
    assert dropped == ["US-AAA"] and list(frame.ID) == ["US-BBB"]
    assert "US-AAA" in caplog.text and "coordinates" in caplog.text
    assert not list((tmp_path / "combined").glob("sim_US-AAA*"))


def test_legacy_merge_without_source_identity_is_not_trusted(tmp_path):
    site = tmp_path / "raw/US-AAA/history"
    _write(site / "a.nc", 2000, value=10)
    _write(site / "b.nc", 2001, value=12)
    old = tmp_path / "combined/sim_US-AAA_2000_2001.nc"
    old.parent.mkdir()
    times = pd.date_range("2000", periods=2, freq="YS")
    xr.Dataset({"Q": ("time", [0, 0])}, coords={"time": times}).to_netcdf(old)
    frame, dropped = _scan(tmp_path)
    assert not dropped
    with xr.open_dataset(frame.loc[0, "sim_dir"]) as ds:
        assert list(ds.Q.values) == [10, 12]


def test_location_can_come_from_later_part(tmp_path):
    site = tmp_path / "raw/US-AAA/history"
    _write(site / "a.nc", 2000, None)
    _write(site / "b.nc", 2001, (22, 30))
    frame, dropped = _scan(tmp_path)
    assert not dropped and tuple(frame.loc[0, ["sim_lon", "sim_lat"]]) == (22, 30)
