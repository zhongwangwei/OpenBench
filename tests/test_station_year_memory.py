"""Monthly grids should reach the station scratch writer without loading a full year."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data import _processing_yearly as yearly
from openbench.data.processing import DatasetProcessing


def _processor(tmp_path, monkeypatch, *, station=True):
    (tmp_path / "scratch").mkdir()
    files = []
    for month in (2, 1):
        path = tmp_path / f"q_2001_{month:02}.nc"
        start = pd.Timestamp(2001, month, 1)
        ds = xr.Dataset(
            {"q": (("time", "lat", "lon"), np.full((2, 1, 1), month + 0.5, dtype=np.float64))},
            coords={"time": pd.date_range(start, periods=2), "lat": [1.0], "lon": [2.0]},
        )
        ds.to_netcdf(path)
        files.append(str(path))

    processor = object.__new__(DatasetProcessing)
    processor.item = "Streamflow"
    processor.ref_data_type = "stn" if station else "grid"
    processor.sim_data_type = "grid"
    processor.sim_source = "Sim"
    processor.sim_varunit = "m3 s-1"
    processor.coordinate_map = {}
    processor._find_data_files = lambda *args, **kwargs: files
    processor.apply_custom_filter = lambda source, ds, names: ds[names[0]]
    processor.select_timerange = lambda ds, *args: ds
    processor.process_units = lambda ds, unit, datasource: (ds * 2, unit)
    closed = []
    original = processor.select_var

    def select(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("return_source"):
            data, source = result
            close = source._close

            def record_close():
                closed.append(args[3])
                close()

            source.set_close(record_close)
        return result

    monkeypatch.setattr(processor, "select_var", select)

    def check(ds, *args, source_files, single):
        assert not single
        assert source_files == files
        assert ds.indexes["time"].is_monotonic_increasing
        return ds

    processor.check_dataset_time_integrity = check
    return processor, files, closed


def _preprocess(processor, directory):
    processor.preprocess_non_yearly_files(
        str(directory), 2001, 2001, "D", "m3 s-1", ["q"], str(directory), "", "q_", "sim"
    )


@pytest.mark.parametrize("station", [True, False])
def test_monthly_station_grid_stays_lazy_until_atomic_write(tmp_path, monkeypatch, station):
    processor, files, closed = _processor(tmp_path, monkeypatch, station=station)
    write = yearly._write_netcdf_atomic

    def check_write(ds, *args, **kwargs):
        assert not closed
        assert ds.chunks is not None
        assert max(ds.chunksizes["time"]) <= 2
        write(ds, *args, **kwargs)

    monkeypatch.setattr(yearly, "_write_netcdf_atomic", check_write)
    with xr.set_options(file_cache_maxsize=1):
        _preprocess(processor, tmp_path)
    assert sorted(closed) == sorted(files)
    with xr.open_dataset(tmp_path / "scratch" / "sim_q_2001.nc") as output:
        assert output.q.dtype == np.float32
        np.testing.assert_array_equal(output.q.values.ravel(), [3, 3, 5, 5])
        assert output.time.dt.month.values.tolist() == [1, 1, 2, 2]


@pytest.mark.parametrize("failure", ["select", "validate", "write"])
@pytest.mark.parametrize("station", [True, False])
def test_year_closes_all_open_sources_on_failure(tmp_path, monkeypatch, failure, station):
    processor, files, closed = _processor(tmp_path, monkeypatch, station=station)

    def fail(*args, **kwargs):
        raise RuntimeError("test error")

    if failure == "select":
        select = processor.select_var
        processor.select_var = lambda *a, **kw: fail() if a[3] == files[1] else select(*a, **kw)
    elif failure == "validate":
        processor.check_dataset_time_integrity = fail
    else:
        monkeypatch.setattr(yearly, "_write_netcdf_atomic", fail)
    with pytest.raises(RuntimeError, match="test error"):
        _preprocess(processor, tmp_path)
    assert sorted(closed) == sorted(files[:1] if failure == "select" else files)


def test_grid_month_does_not_open_a_second_copy_to_plan_chunks(tmp_path, monkeypatch):
    from openbench.data._processing_selection import open_field_dataset

    path = tmp_path / "many-fields.nc"
    xr.Dataset({"q": ("time", np.arange(10.0))}).to_netcdf(path)
    original = xr.open_dataset
    opened = []

    def counted(*args, **kwargs):
        opened.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(xr, "open_dataset", counted)
    with open_field_dataset(path, chunked=True, force_chunking=True) as ds:
        assert ds.q.chunks
        np.testing.assert_array_equal(ds.q.values, np.arange(10.0))
    assert len(opened) == 1


@pytest.mark.parametrize("fits", [True, False])
def test_monthly_fields_release_each_source_only_within_budget(tmp_path, monkeypatch, fits):
    processor, files, closed = _processor(tmp_path, monkeypatch, station=False)
    if not fits:
        monkeypatch.setattr(yearly, "_REDUCED_YEAR_MEMORY", 1)
    original = processor.select_var

    def select(*args, **kwargs):
        if args[3] == files[1]:
            assert closed == (files[:1] if fits else [])
        return original(*args, **kwargs)

    monkeypatch.setattr(processor, "select_var", select)
    with yearly.ExitStack() as stack:
        result = processor._combine_files(files, 2001, "Month", ["q"], "sim", stack)
        assert closed == (files if fits else [])
        assert bool(result.chunks) != fits
        np.testing.assert_array_equal(result.values.ravel(), [1.5, 1.5, 2.5, 2.5])
    assert sorted(closed) == sorted(files)


def test_small_monthly_shards_do_not_schedule_unrelated_fields(tmp_path, monkeypatch):
    processor, files, closed = _processor(tmp_path, monkeypatch, station=False)
    for path in files:
        xr.Dataset({f"unused_{i}": ("time", [1.0, 2.0]) for i in range(8)}).to_netcdf(path, mode="a")

    def select(source, ds, names):
        assert all(v.chunks is None for v in ds.data_vars.values())
        return ds[names[0]]

    monkeypatch.setattr(processor, "apply_custom_filter", select)
    with yearly.ExitStack() as stack:
        result = processor._combine_files(files, 2001, "1ME", ["q"], "sim", stack)
        np.testing.assert_array_equal(result.values.ravel(), [1.5, 1.5, 2.5, 2.5])
        assert closed == files
