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
