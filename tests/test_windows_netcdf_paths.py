"""Exercise the Windows ANSI backend boundary even on hosts with UTF-8 file APIs."""

import errno
from pathlib import Path

import netCDF4
import pytest
import xarray as xr

from openbench.util import _nc_paths as paths
from openbench.util.netcdf import write_netcdf_atomic


@pytest.fixture
def no_short_names(monkeypatch):
    monkeypatch.setattr(paths, "_WINDOWS", True)
    monkeypatch.setattr(paths, "_short_path", lambda path: None)


def test_ascii_and_non_file_sources_pass_through(no_short_names):
    def identity(path):
        return path

    for source in ("https://example.org/参考.nc", object(), b"abc"):
        assert paths.open_nc_dataset(identity, source) is source
    assert paths.open_nc_dataset(identity, "simple.nc") == "simple.nc"


def test_unicode_inputs_stay_available_until_lazy_datasets_close(tmp_path, no_short_names, monkeypatch):
    folder = tmp_path / "试验 1"
    folder.mkdir()
    monkeypatch.chdir(folder)
    sources = [Path(f"流量_{i}.nc") for i in range(2)]
    for i, path in enumerate(sources):
        write_netcdf_atomic(xr.Dataset({"q": ("time", [i])}, coords={"time": [i]}), path)
    with paths.open_nc_header(netCDF4.Dataset, sources[0], "r") as nc:
        assert nc.filepath().isascii()
        assert nc.variables["q"][0] == 0
    with paths.open_nc_dataset(xr.open_dataset, sources[0], chunks={}) as ds:
        assert ds.q.compute().item() == 0
    aliases = []

    def observe(files, **kwargs):
        aliases.extend(map(Path, files))
        return xr.open_mfdataset(files, **kwargs)

    with paths.open_nc_mfdataset(observe, "流量_*.nc", combine="by_coords") as ds:
        assert len(aliases) == 2
        assert all(str(a).isascii() and a.is_file() for a in aliases)
        assert ds.q.compute().values.tolist() == [0, 1]
    assert all(not a.exists() for a in aliases)
    assert sorted(folder.iterdir()) == [folder / path for path in sources]


def test_copy_fallback_and_failed_opens_leave_sources_untouched(tmp_path, no_short_names, monkeypatch):
    source = tmp_path / "气温.nc"
    source.write_bytes(b"original")
    aliases = []

    def cross_device(*args):
        raise OSError(errno.EXDEV, "cross-device link")

    def fail(path):
        aliases.append(Path(path))
        assert Path(path).read_bytes() == b"original"
        assert not Path(path).samefile(source)
        raise ValueError("bad header")

    monkeypatch.setattr(paths.os, "link", cross_device)
    with pytest.raises(ValueError, match="bad header"):
        paths.open_nc_dataset(fail, source)
    assert not aliases[0].exists()
    assert source.read_bytes() == b"original"
    monkeypatch.setattr(paths.os, "replace", cross_device)
    with paths.netcdf_write_path(source) as safe:
        safe.write_bytes(b"replacement")
    assert source.read_bytes() == b"replacement"
    assert not safe.exists()


def test_failed_unicode_output_preserves_existing_file(tmp_path, no_short_names, monkeypatch):
    folder = tmp_path / "输出"
    folder.mkdir()
    output = folder / "结果.nc"
    output.write_bytes(b"existing")
    staged = []

    def fail(self, path, **kwargs):
        assert str(path).isascii()
        staged.append(Path(path))
        Path(path).write_bytes(b"incomplete")
        raise OSError("write failed")

    monkeypatch.setattr(xr.Dataset, "to_netcdf", fail)
    with pytest.raises(OSError, match="write failed"):
        write_netcdf_atomic(xr.Dataset(), output)
    assert not staged[0].exists()
    assert output.read_bytes() == b"existing"
    assert list(folder.iterdir()) == [output]


def test_native_windows_or_posix_path_round_trip(tmp_path):
    # Retain the platform implementation, including GetShortPathNameW if available.
    path = tmp_path / "中文 目录" / "月平均.nc"
    path.parent.mkdir()
    write_netcdf_atomic(xr.Dataset({"q": ("time", [2, 5])}).chunk({"time": 1}), path)
    with paths.open_nc_dataset(xr.open_dataset, path) as ds:
        assert ds.q.values.tolist() == [2, 5]
    with paths.open_nc_header(netCDF4.Dataset, path) as nc:
        assert list(nc.variables["q"][:]) == [2, 5]
    assert list(path.parent.iterdir()) == [path]


def test_station_registry_and_reader_use_safe_store_paths(tmp_path, no_short_names, monkeypatch):
    from openbench.data._processing_station_core import _station_source
    from openbench.data.registry.scanner import _parse_merged_station_file

    source = tmp_path / "站点合并.nc"
    ds = xr.Dataset(
        {"q": (("station", "time"), [[5.0]]), "station_id": ("station", ["001"])},
        coords={"lat": ("station", [20.0]), "lon": ("station", [120.0]), "time": [0]},
    )
    write_netcdf_atomic(ds, source)
    opened = []
    original = xr.backends.NetCDF4DataStore.open

    def ascii_only(path, *args, **kwargs):
        assert str(path).isascii()
        opened.append(Path(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(xr.backends.NetCDF4DataStore, "open", ascii_only)
    with _station_source(source) as raw:
        assert raw.q.values.item() == 5.0
        assert raw.encoding["source"] == str(source)
    rows = _parse_merged_station_file(source, source.parent, strict=True)
    assert rows[0][0] == "001" and rows[0][-1] == str(source)
    assert len(opened) == 2 and all(not p.exists() for p in opened)


def test_lazy_time_fallback_survives_file_cache_eviction(tmp_path, no_short_names):
    from openbench.util.dataset_loader import open_dataset

    source = tmp_path / "月份.nc"
    dataset = xr.Dataset({"rain": ("time", [1, 2])}, coords={"time": [0, 1]})
    dataset.time.attrs["units"] = "calendar months since 2000-01-01"
    write_netcdf_atomic(dataset, source)
    other = tmp_path / "other.nc"
    write_netcdf_atomic(dataset, other)
    with xr.set_options(file_cache_maxsize=1), open_dataset(source) as daily:
        alias = Path(daily.rain.encoding["source"])
        with xr.open_dataset(other, decode_times=False):
            assert daily.rain.values.tolist() == [1, 2]
            assert daily.time.dt.month.values.tolist() == [1, 2]
    assert not alias.exists()


def test_invalid_time_fallback_closes_backend(monkeypatch):
    from openbench.util.dataset_loader import _open_dataset_with_fallback

    raw = xr.Dataset(coords={"time": [0.0, 1.5]})
    raw.time.attrs["units"] = "calendar months since 2000-01-01"
    closed = []
    raw.set_close(lambda: closed.append(True))

    def open_raw(path, **kwargs):
        if kwargs.get("decode_times", True):
            raise ValueError("not CF")
        return raw

    monkeypatch.setattr(xr, "open_dataset", open_raw)
    with pytest.raises(ValueError, match="Non-integer"):
        _open_dataset_with_fallback("input.nc")
    assert closed == [True]


def test_ascii_glob_can_match_unicode_filenames(tmp_path, no_short_names, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "月降雨.nc"
    write_netcdf_atomic(xr.Dataset({"rain": ("time", [1])}, coords={"time": [1]}), source)

    def ascii_only(files, **kwargs):
        assert isinstance(files, list) and all(str(f).isascii() for f in files)
        return xr.open_mfdataset(files, **kwargs)

    with paths.open_nc_mfdataset(ascii_only, "*.nc") as ds:
        assert ds.rain.values.tolist() == [1]
