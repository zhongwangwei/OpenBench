"""Persistent quick metadata must be interchangeable with a fresh probe."""

import netCDF4
import pytest

from openbench.cli._check_headers import header_cache, read_header
from openbench.config.user_settings import get_user_config_dir
from openbench.data.station_header_cache import _read_station_header, station_header
from openbench.util._nc_paths import netcdf_write_path
from tests.test_station_header_cache import _write


def test_station_and_check_reuse_calendar_bounds_but_deep_reopens(tmp_path, monkeypatch):
    path = tmp_path / "站点.nc"
    with netcdf_write_path(path) as safe:
        _write(safe, "H")
        with netCDF4.Dataset(safe, "a") as nc:
            nc["time"].calendar = "360_day"
            nc["time"][:] = [59, 60, 61]
            nc.createDimension("bnds", 2)
            nc.createVariable("time_bnds", "i4", ("time", "bnds"))[:] = [[58, 59], [59, 60], [60, 61]]

    original = netCDF4.Dataset
    opens = []

    def track(*args, **kwargs):
        opens.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", track)
    first = station_header(path)
    with header_cache():
        grid = read_header(path, "quick")
    assert first.bounds and first.endpoints[0].day == 30
    _read_station_header.cache_clear()
    assert station_header(path) == first
    with header_cache():
        assert read_header(path, "quick") == grid
        assert len(opens) == 2
        assert read_header(path, "deep").years == first.years
        assert len(opens) == 3


def test_cache_damage_and_unwritable_directory_fall_back(tmp_path):
    path = tmp_path / "test.nc"
    _write(path, "H")
    first = station_header(path)
    folder = get_user_config_dir() / "cache" / "headers"
    (entry,) = folder.glob("*.json")
    content = entry.read_bytes()
    assert b"point" in content
    entry.write_bytes(content.replace(b"point", b"total"))
    _read_station_header.cache_clear()
    assert station_header(path) == first
    entry.write_bytes(b"{")
    _read_station_header.cache_clear()
    assert station_header(path) == first
    entry.unlink()
    folder.rmdir()
    folder.touch()
    _read_station_header.cache_clear()
    assert station_header(path) == first


def test_changed_during_read_or_failed_probe_is_not_saved(tmp_path):
    from openbench.data._preview_cache import cached_preview
    from openbench.data._station_match_cache import file_stamp

    path = tmp_path / "data"
    path.write_text("first")

    def replace():
        path.write_text("longer")
        return {"old": True}

    stamp = file_stamp(path)
    cached_preview(path, stamp, "check", replace)
    assert not (get_user_config_dir() / "cache" / "headers").exists()

    def fail():
        raise OSError("unreadable input")

    with pytest.raises(OSError, match="unreadable input"):
        cached_preview(path, file_stamp(path), "check", fail)
