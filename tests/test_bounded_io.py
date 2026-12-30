"""Keep disk writes atomic while separating source computation and batch sync."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from openbench.util import netcdf


def test_atomic_write_reuses_existing_directory_and_cleans_up_failed_replace(tmp_path, monkeypatch):
    target = tmp_path / "stations" / "one.nc"
    netcdf.write_file_atomic(target, lambda path: path.write_bytes(b"first"))
    with monkeypatch.context() as patch:
        patch.setattr(netcdf.Path, "mkdir", lambda *_a, **_kw: pytest.fail("redundant mkdir"))
        patch.setattr(netcdf.Path, "exists", lambda *_: pytest.fail("redundant lookup"))
        netcdf.write_file_atomic(target, lambda path: path.write_bytes(b"second"))

    def fail_replace(*_args):
        raise PermissionError("destination busy")

    monkeypatch.setattr(netcdf.os, "replace", fail_replace)
    with pytest.raises(PermissionError, match="destination busy"):
        netcdf.write_file_atomic(target, lambda path: path.write_bytes(b"incomplete"))
    assert list(target.parent.iterdir()) == [target]
    assert target.read_bytes() == b"second"


def test_batch_fsync_flushes_replacements_once_even_on_failure(tmp_path, monkeypatch):
    directories: list[Path] = []
    files: list[Path] = []
    monkeypatch.setattr(netcdf, "_fsync_directory", directories.append)
    monkeypatch.setattr(netcdf, "_fsync_file", files.append)
    with pytest.raises(RuntimeError):
        with netcdf.batch_directory_sync():
            for i in range(4):
                netcdf.write_file_atomic(tmp_path / str(i), lambda p: p.write_bytes(b"sample"))
            assert directories == []
            raise RuntimeError("batch was interrupted")
    assert directories == [tmp_path] and len(files) == 4
    netcdf.write_file_atomic(tmp_path / "standalone", lambda p: p.write_bytes(b"x"))
    assert directories == [tmp_path, tmp_path]


def test_large_batches_limit_unsynced_replacements_per_directory(tmp_path, monkeypatch):
    synced: list[Path] = []
    monkeypatch.setattr(netcdf, "_fsync_file", lambda _: None)
    monkeypatch.setattr(netcdf, "_fsync_directory", synced.append)
    with netcdf.batch_directory_sync():
        netcdf.write_file_atomic(tmp_path / "other" / "result", lambda p: p.write_bytes(b"x"))
        with netcdf.batch_directory_sync():
            for i in range(128):
                netcdf.write_file_atomic(tmp_path / "result", lambda p: p.write_bytes(b"x"))
                assert len(synced) == (i + 1) // 64
    assert synced == [tmp_path, tmp_path, tmp_path / "other"]


@pytest.mark.parametrize("existing", [True, False])
def test_station_marker_deletion_is_synced_before_new_outputs(tmp_path, monkeypatch, existing):
    from openbench.runner.preflight import station_preprocess_marker_path
    from tests.test_mixed_preprocessing_identity import _run

    marker = station_preprocess_marker_path(tmp_path, "Q", "Ref", "Sim")
    if existing:
        marker.parent.mkdir(parents=True)
        marker.write_text("old", encoding="utf-8")
    synced = []

    def record_sync(directory):
        if directory == marker.parent:
            synced.append((marker.exists(), len(list(directory.glob("*.nc")))))

    monkeypatch.setattr(netcdf, "_fsync_directory", record_sync)
    errors, _, _ = _run(tmp_path, monkeypatch, [("Ref", "Sim", "stn", "grid")])
    assert not errors
    assert synced == ([(False, 0)] if existing else []) + [(False, 1), (False, 2), (True, 2)]


def test_small_lazy_transforms_finish_under_lock_before_opening_store(tmp_path, monkeypatch):
    from openbench.util._nc_paths import NETCDF_IO_LOCK

    states = []

    def locked():
        with ThreadPoolExecutor(1) as pool:
            if not pool.submit(NETCDF_IO_LOCK.acquire, False).result():
                return True
            pool.submit(NETCDF_IO_LOCK.release).result()
            return False

    def transform(chunk):
        states.append(locked())
        return chunk + 1

    source = tmp_path / "input.nc"
    xr.Dataset({"flow": ("time", np.arange(48))}).to_netcdf(source)
    write = xr.DataArray.to_netcdf

    def store(*args, **kwargs):
        assert states and all(states) and locked()
        return write(*args, **kwargs)

    monkeypatch.setattr(xr.DataArray, "to_netcdf", store)
    path = tmp_path / "grid.nc"
    with xr.open_dataset(source, chunks={"time": 6}) as src:
        array = da.map_blocks(transform, src.flow.data, dtype=np.int64, meta=np.empty(0, dtype="int64"))
        data = xr.DataArray(array, dims="time", name="flow")
        netcdf.write_netcdf_atomic(data, path)
        assert data.chunks and not locked()
    with xr.open_dataset(path) as result:
        np.testing.assert_array_equal(result.flow.values, np.arange(1, 49))


@pytest.mark.parametrize("stage", ["period", "station", "grid", "split"])
def test_year_selection_uses_native_calendar(stage, tmp_path):
    from openbench.data.processing import DatasetProcessing

    proc = DatasetProcessing.__new__(DatasetProcessing)
    ds = xr.Dataset(
        {"q": ("time", [1.0, 2.0, 3.0])},
        coords={"time": xr.date_range("2001-12-29", periods=3, freq="D", calendar="360_day", use_cftime=True)},
    )
    path = tmp_path / "q.nc"
    if stage == "period":
        result = proc.select_timerange(ds, 2001, 2001)
    elif stage == "station":
        proc._is_climatology_mode = lambda: True
        result = proc.process_extracted_data(ds, 2001, 2001)
    else:
        if stage == "split":
            proc.num_cores = 1
            proc.get_optimal_cores = lambda _: 1
            path = tmp_path / "scratch/sim_2001.nc"
            proc.split_year(ds, str(tmp_path), "", "", 2001, 2001, "sim")
        else:
            proc._remap_scratch_file = lambda *_: str(path)
            proc.save_remapped_data(ds, "sim", 2001)
        result = xr.load_dataset(path)
    assert result.q.values.tolist() == [1.0, 2.0]
