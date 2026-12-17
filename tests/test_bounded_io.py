"""Keep disk writes atomic while separating source computation and batch sync."""

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from openbench.util import netcdf


def test_batch_fsync_flushes_replacements_once_even_on_failure(tmp_path, monkeypatch):
    directories = []
    files = []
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


def test_small_lazy_transforms_run_outside_serial_store_lock(tmp_path):
    states = []

    def transform(chunk):
        states.append(netcdf._NETCDF_WRITE_LOCK.locked())
        return chunk + 1

    array = da.map_blocks(transform, da.arange(48, chunks=6), dtype=np.int64, meta=np.empty(0, dtype="int64"))
    data = xr.DataArray(array, dims="time", name="flow")
    path = tmp_path / "grid.nc"
    netcdf.write_netcdf_atomic(data, path)
    assert data.chunks and states and not any(states)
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
