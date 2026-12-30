"""Threaded NetCDF access must serialize C calls, including lazy reads and closes."""

import gc
import os
import pickle
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from threading import Event

import numpy as np
import pytest
import xarray as xr

from openbench.util import _nc_paths as paths


@pytest.mark.parametrize("direct", [False, True])
def test_lazy_reads_wait_for_writer_after_pickle(tmp_path, direct):
    from openbench.util.netcdf import netcdf_backend

    path = tmp_path / "input.nc"
    xr.Dataset({"x1": ("sample", np.arange(4))}).to_netcdf(path, engine="netcdf4")
    started = Event()

    def read(ds):
        started.set()
        return ds.x1.values

    if direct:
        source = xr.open_dataset(path, engine=netcdf_backend(), cache=False)
    else:
        source = paths.open_nc_dataset(xr.open_dataset, path, engine="netcdf4", cache=False)
    with source:
        with pickle.loads(pickle.dumps(source)) as ds, ThreadPoolExecutor(1) as pool:
            with paths.netcdf_write_path(tmp_path / "other.nc"):
                result = pool.submit(read, ds)
                assert started.wait(5)
                assert not wait([result], timeout=0.1).done
            np.testing.assert_array_equal(result.result(timeout=5), np.arange(4))


def test_file_manager_close_waits_for_concurrent_io(tmp_path):
    # Older xarray managers close under a per-file mutex instead of the backend lock.
    started = Event()
    closed = Event()

    def open_like_legacy_xarray(path):
        ds = xr.Dataset()
        ds.set_close(closed.set)
        return ds

    def close(ds):
        started.set()
        ds.close()

    ds = paths.open_nc_dataset(open_like_legacy_xarray, tmp_path / "input.nc")
    with ThreadPoolExecutor(1) as pool:
        with paths.NETCDF_IO_LOCK:
            done = pool.submit(close, ds)
            assert started.wait(5)
            assert not closed.wait(0.1)
        done.result(timeout=5)
    assert closed.is_set()


def test_unclosed_file_manager_gc_uses_shared_lock(tmp_path, monkeypatch):
    from xarray.backends import file_manager as fm
    from xarray.backends.file_manager import CachingFileManager

    from openbench.util.netcdf import netcdf_backend

    # 1. Legacy manager simulation (private lock + _use_default_lock=True).
    class FakeManager:
        def __init__(self):
            self._lock = threading.Lock()
            self._use_default_lock = True

    class FakeStore:
        def __init__(self):
            self._manager = FakeManager()

        def close(self):
            pass

    fake_store = FakeStore()

    def open_like_legacy_manager(path):
        ds = xr.Dataset()
        ds.set_close(fake_store.close)
        return ds

    fake_ds = paths.open_nc_dataset(open_like_legacy_manager, tmp_path / "legacy.nc")
    assert fake_store._manager._lock is paths.NETCDF_IO_LOCK
    assert fake_store._manager._use_default_lock is False
    fake_ds.close()

    # 2. Real CachingFileManager: shared lock before and after pickle, and during GC __del__.
    path = tmp_path / "gc.nc"
    xr.Dataset({"q": ("time", np.arange(4, dtype=np.float32))}).to_netcdf(path, engine="netcdf4")

    for ds in (
        paths.open_nc_dataset(xr.open_dataset, path, engine="netcdf4"),
        xr.open_dataset(path, engine=netcdf_backend()),
    ):
        manager = ds._close.args[0].__self__._manager
        assert manager._lock is paths.NETCDF_IO_LOCK
        assert manager._use_default_lock is False

        restored = pickle.loads(pickle.dumps(ds))
        restored_arr = restored["q"]._variable._data
        while hasattr(restored_arr, "array"):
            restored_arr = restored_arr.array
        restored_manager = restored_arr.datastore._manager
        assert restored_manager._lock is paths.NETCDF_IO_LOCK
        assert restored_manager._use_default_lock is False
        restored.close()
        ds.close()

    def lock_is_held_by_current_thread():
        with ThreadPoolExecutor(1) as probe:
            got = probe.submit(paths.NETCDF_IO_LOCK.acquire, False).result(timeout=5)
            if got:
                probe.submit(paths.NETCDF_IO_LOCK.release).result(timeout=5)
            return not got

    gc_events = []
    target_key = None
    # xarray >= 2026.12 closes cached files in __del__ via module helper `_close_cached_file`;
    # older xarray calls `CachingFileManager.close` directly.
    if hasattr(fm, "_close_cached_file"):
        orig_helper = fm._close_cached_file

        def spy_helper(cache, key):
            if key == target_key:
                gc_events.append(lock_is_held_by_current_thread())
            return orig_helper(cache, key)

        monkeypatch.setattr(fm, "_close_cached_file", spy_helper)
    else:
        orig_close = CachingFileManager.close

        def spy_close(self, *args, **kwargs):
            if self._key == target_key:
                gc_events.append(lock_is_held_by_current_thread())
            return orig_close(self, *args, **kwargs)

        monkeypatch.setattr(CachingFileManager, "close", spy_close)

    # First verify GC closes while holding NETCDF_IO_LOCK when uncontended.
    unclosed = paths.open_nc_dataset(xr.open_dataset, path, engine="netcdf4")
    target_key = unclosed._close.args[0].__self__._manager._key
    cache = unclosed._close.args[0].__self__._manager._cache
    del unclosed
    gc.collect()
    assert gc_events == [True]
    assert target_key not in cache

    # Then verify GC never closes while another thread holds NETCDF_IO_LOCK.
    gc_events.clear()
    unclosed = paths.open_nc_dataset(xr.open_dataset, path, engine="netcdf4")
    manager = unclosed._close.args[0].__self__._manager
    target_key = manager._key
    cache = manager._cache
    holder_ready = Event()
    release_holder = Event()

    def hold_lock():
        with paths.NETCDF_IO_LOCK:
            holder_ready.set()
            assert release_holder.wait(5)

    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(hold_lock)
        assert holder_ready.wait(5)
        try:
            del unclosed, manager
            gc.collect()
            assert gc_events == []
        finally:
            release_holder.set()
            fut.result(timeout=5)
    # Wait briefly if xarray >= 2026.12 delegated the close to `xarray-close-file`.
    for thread in threading.enumerate():
        if thread.name == "xarray-close-file":
            thread.join(timeout=5)
    # Any deferred GC close must have held NETCDF_IO_LOCK; otherwise clean up the handle here.
    assert gc_events in ([], [True])
    handle = cache.pop(target_key, None)
    if handle is not None:
        with paths.NETCDF_IO_LOCK:
            handle.close()


def test_non_gui_test_does_not_import_qt_or_remote_config():
    code = (
        "import sys, pytest\n"
        "rc = pytest.main([\n"
        "    '-q',\n"
        "    'tests/test_netcdf_thread_io.py',\n"
        "    '-k',\n"
        "    'test_file_manager_close_waits_for_concurrent_io',\n"
        "])\n"
        "assert rc == 0, rc\n"
        "assert 'openbench.gui.widgets.remote_config' not in sys.modules\n"
        "assert 'PySide6.QtWidgets' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60, cwd=Path(__file__).resolve().parent.parent)


def test_direct_xarray_respects_explicit_backend_and_shared_lock(tmp_path):
    from openbench.util.netcdf import NETCDF_IO_LOCK, netcdf_backend

    assert NETCDF_IO_LOCK is paths.NETCDF_IO_LOCK
    path = tmp_path / "time.nc"
    xr.DataArray([1, 2], name="hours", dims="step", attrs={"units": "hours"}).to_netcdf(path, engine="scipy")
    backend = netcdf_backend("scipy")
    with xr.open_dataarray(path, engine=backend, decode_cf=False) as src:
        np.testing.assert_array_equal(src.values, [1, 2])
    with pytest.raises(ValueError, match="lock"):
        xr.open_dataset(path, engine=backend, lock=False)


def test_threaded_netcdf_round_trip(tmp_path):
    # Isolate native crashes and put a hard limit on any deadlock.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable, __file__, str(tmp_path)], check=True, timeout=60, env=env)


if __name__ == "__main__":
    import netCDF4

    from openbench.util.netcdf import netcdf_backend, write_netcdf_atomic

    root = Path(sys.argv[1])

    backend = netcdf_backend()

    def round_trip(n):
        path = root / f"{n}.nc"
        values = np.arange(50, dtype=np.float32) + n * 100
        write_netcdf_atomic(xr.Dataset({"q": ("time", values)}), path, engine="netcdf4")
        with paths.open_nc_header(netCDF4.Dataset, path) as header:
            assert len(header.dimensions["time"]) == len(values)
        with xr.open_dataset(path, engine=backend) as data:
            np.testing.assert_array_equal(data.load().q, values)
        return path

    with ThreadPoolExecutor(4) as workers:
        files = list(workers.map(round_trip, range(24)))
    with paths.open_nc_mfdataset(
        xr.open_mfdataset, files, combine="nested", concat_dim="time", parallel=True, decode_cf=False
    ) as data:
        np.testing.assert_array_equal(
            data.q.compute(scheduler="threads"), (np.arange(50) + np.arange(24)[:, None] * 100).ravel()
        )
        write_netcdf_atomic(data, root / "all.nc")
    with xr.open_mfdataset(files, combine="nested", concat_dim="time", parallel=True, engine=backend) as data:
        with xr.open_dataset(root / "all.nc", engine=backend) as expected:
            xr.testing.assert_equal(data.compute(scheduler="threads"), expected)
