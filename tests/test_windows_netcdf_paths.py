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
    replace = paths.os.replace

    def replace_on_same_volume(src, dst):
        if Path(src).parent != Path(dst).parent:
            cross_device()
        assert Path(src).name.startswith(".ob-nc-") and Path(src).suffix == ".tmp"
        replace(src, dst)

    monkeypatch.setattr(paths.os, "replace", replace_on_same_volume)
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


def test_windows_path_brackets_are_literal_but_strings_remain_globs(tmp_path, no_short_names):
    literal = tmp_path / "run[1]" / "a.nc"
    pattern_match = tmp_path / "run1" / "a.nc"
    for path, value in ((literal, 1), (pattern_match, 2)):
        path.parent.mkdir()
        write_netcdf_atomic(xr.Dataset({"q": ("time", [value])}, coords={"time": [0]}), path)
    for path, expected in ((literal, 1), (str(literal), 2)):
        with paths.open_nc_mfdataset(xr.open_mfdataset, path) as ds:
            assert ds.q.compute().item() == expected


def test_windows_drive_with_double_slash_is_not_remote(no_short_names):
    assert paths._needs_alias("D://数据/file.nc")
    assert not paths._needs_alias("https://example.org/数据/file.nc")


def test_stage_prefers_same_drive_ancestor(no_short_names, monkeypatch):
    from pathlib import PureWindowsPath

    monkeypatch.setattr(paths, "Path", PureWindowsPath)
    monkeypatch.setattr(paths.tempfile, "gettempdir", lambda: "C:/Temp")
    monkeypatch.setattr(paths.tempfile, "TemporaryDirectory", lambda prefix, dir: dir)
    assert paths._ascii_folder(PureWindowsPath("D:/base/资料/source.nc")) == PureWindowsPath("D:/base")


def test_stale_aliases_do_not_look_like_netcdf_inputs(tmp_path, no_short_names):
    source = tmp_path / "参考.nc"
    source.touch()
    with paths._read_path(source) as alias, paths.netcdf_write_path(source) as staged:
        staged.touch()
        for path in (alias, staged):
            assert path.parent.name.startswith(".")
            assert path.suffix not in {".nc", ".nc4", ".cdf"}


def test_failed_cross_volume_copy_keeps_old_destination(tmp_path, no_short_names, monkeypatch):
    target = tmp_path / "旧.nc"
    target.write_bytes(b"existing")
    before = set(tmp_path.iterdir())

    def cross_device(*args):
        raise OSError(errno.EXDEV, "cross-device")

    def fail_copy(*args, **kwargs):
        raise OSError("out of space")

    monkeypatch.setattr(paths.os, "replace", cross_device)
    monkeypatch.setattr(paths.shutil, "copyfileobj", fail_copy)
    with pytest.raises(OSError, match="out of space"):
        with paths.netcdf_write_path(target) as safe:
            safe.write_bytes(b"changed")
    assert target.read_bytes() == b"existing"
    assert set(tmp_path.iterdir()) == before


def test_staging_permission_error_preserves_backend_error(tmp_path, no_short_names, monkeypatch):
    class BusyDirectory:
        name = str(tmp_path)

        def cleanup(self):
            raise PermissionError("still open")

    monkeypatch.setattr(paths, "_ascii_folder", lambda _: BusyDirectory())
    with pytest.raises(ValueError, match="bad data"):
        with paths.netcdf_write_path(tmp_path / "结果.nc"):
            raise ValueError("bad data")


def test_unicode_generator_aliases_last_until_closed(tmp_path, no_short_names):
    inputs = [tmp_path / f"观测{i}.nc" for i in range(2)]
    for i, path in enumerate(inputs):
        write_netcdf_atomic(xr.Dataset({"v": ("time", [i])}, coords={"time": [i]}), path)
    seen = []

    def open_many(items):
        seen.extend(map(Path, items))
        assert len(seen) == 2 and all(str(p).isascii() for p in seen)
        return xr.open_mfdataset(seen)

    with paths.open_nc_mfdataset(open_many, iter(inputs)) as ds:
        assert ds.v.values.tolist() == [0, 1]
        assert all(p.is_file() for p in seen)
    assert not any(p.exists() for p in seen)


def test_successful_write_survives_staging_cleanup_error(tmp_path, no_short_names, monkeypatch, caplog):
    class BusyDirectory:
        name = str(tmp_path)

        def cleanup(self):
            raise PermissionError("still open")

    monkeypatch.setattr(paths, "_ascii_folder", lambda _: BusyDirectory())
    target = tmp_path / "结果.nc"
    with paths.netcdf_write_path(target) as staged:
        staged.write_bytes(b"complete")
    assert target.read_bytes() == b"complete"
    assert "Could not remove" in caplog.text


def test_shared_windows_drive_prefers_private_temp(no_short_names, monkeypatch):
    from pathlib import PureWindowsPath

    monkeypatch.setattr(paths, "Path", PureWindowsPath)
    monkeypatch.setattr(paths.tempfile, "gettempdir", lambda: "C:/Temp")
    monkeypatch.setattr(paths.tempfile, "TemporaryDirectory", lambda prefix, dir: dir)
    assert paths._ascii_folder(PureWindowsPath("//server/data/base/资料/file.nc")) == PureWindowsPath("C:/Temp")


def test_single_letter_scheme_on_unmounted_drive(no_short_names, monkeypatch):
    monkeypatch.setattr(paths, "_mounted_drive", lambda letter: letter.upper() == "D")
    assert paths._is_url("x://example.org/资料.nc")
    assert not paths._is_url("D://数据/file.nc")
    assert not paths._is_url("d://base/数据.nc")


@pytest.mark.parametrize("format_name", ["NETCDF3_CLASSIC", "NETCDF4"])
def test_temporary_alias_opens_by_magic_without_nc_extension(tmp_path, no_short_names, format_name):
    path = tmp_path / "观测.nc"
    write_netcdf_atomic(xr.Dataset({"q": ("time", [7])}), path, format=format_name)
    with paths.open_nc_dataset(xr.open_dataset, path) as ds:
        assert Path(ds.encoding["source"]).suffix == ".tmp"
        assert ds.q.item() == 7
