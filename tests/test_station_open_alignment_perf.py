"""Keep the common station path free of redundant file and timestamp lookups."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data.station_missing import StationDataUnavailable
from openbench.data.time_utils import align_station_times
from openbench.util import dataset_loader


def _series(index):
    return xr.DataArray(np.arange(len(index)), dims="time", coords={"time": index})


def test_matching_station_axes_need_no_intersection(monkeypatch):
    times = pd.date_range("2001-01-01", periods=3)
    sim, ref = _series(times), _series(times.copy())
    monkeypatch.setattr(np, "intersect1d", lambda *args: pytest.fail("redundant intersection"))
    a, b = align_station_times(sim, ref, "A", "Day")
    xr.testing.assert_identical(a, sim)
    xr.testing.assert_identical(b, ref)


def test_normalized_station_axes_need_no_sort(monkeypatch):
    times = pd.date_range("2001-01-01", periods=3)
    sim, ref = _series(times), _series(times + pd.Timedelta(hours=6))
    monkeypatch.setattr(xr.DataArray, "sortby", lambda *args: pytest.fail("redundant sort"))
    a, b = align_station_times(sim, ref, "A", "Day")
    expected = _series(times + pd.Timedelta(hours=12))
    xr.testing.assert_identical(a, expected)
    xr.testing.assert_identical(b, expected)


def test_equal_axes_still_sort_and_drop_nat():
    data = _series(pd.to_datetime(["2001-01-02", None, "2001-01-01"]))
    a, b = align_station_times(data, data, "A")
    xr.testing.assert_identical(a, data.isel(time=[2, 0]))
    xr.testing.assert_identical(b, a)


def test_empty_and_duplicate_station_axes_still_fail():
    empty = _series(pd.DatetimeIndex([]))
    with pytest.raises(StationDataUnavailable):
        align_station_times(empty, empty, "A")
    repeated = _series(pd.to_datetime(["2001-01-01"] * 2))
    with pytest.raises(pd.errors.InvalidIndexError):
        align_station_times(repeated, repeated, "A")


def test_unchunked_open_avoids_file_size_probe(tmp_path, monkeypatch):
    path = tmp_path / "station.nc"
    with pytest.raises(FileNotFoundError, match="Dataset file not found"):
        dataset_loader.open_dataset(path, use_chunking=False)
    path.touch()
    monkeypatch.setattr(dataset_loader.os.path, "getsize", lambda _: pytest.fail("redundant size check"))
    monkeypatch.setattr(dataset_loader, "_open_dataset_with_fallback", lambda path, **kw: (path, kw))
    assert dataset_loader.open_dataset(path, use_chunking=False, decode_times=False) == (path, {"decode_times": False})
