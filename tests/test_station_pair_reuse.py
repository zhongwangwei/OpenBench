"""Reusing a station series must preserve the comparison's own sample and datum."""

import numpy as np
import xarray as xr

from openbench.core import _comparison_helpers as comparisons
from openbench.data import _station_match_cache as cache
from tests.test_station_vertical_datum_runtime import _enable, _evaluation


def _count_reads(monkeypatch):
    opened = []
    original = comparisons.open_nc_dataset

    def counted(opener, path, *args, **kwargs):
        opened.append(path)
        return original(opener, path, *args, **kwargs)

    monkeypatch.setattr(comparisons, "open_nc_dataset", counted)
    return opened


def test_station_comparison_reuses_raw_values_with_own_datum_and_window(tmp_path, monkeypatch):
    ev, rows, _ = _evaluation(tmp_path, monkeypatch)
    args = ev, tmp_path, ev.item, "Ref", "Sim", rows.iloc[0], "height", ["height"]
    opened = _count_reads(monkeypatch)
    with cache.station_match_session():
        _enable(ev, tmp_path)
        assert ev.make_evaluation_parallel(rows, 0)["bias"] == -4
        ev.ref_vertical_datum = None
        s, o = comparisons._load_station_pair(*args)
        np.testing.assert_equal(o.values, [1, 2, 3])
        s.values[:] = -1
        key = (ev.item, "Ref", "Sim", "0001")
        ev._common_station_selections = {key: (False, np.packbits([1, 0, 1]), None)}
        s, o = comparisons._load_station_pair(*args)
        for field in (s, o):
            np.testing.assert_equal(field.values, [1, np.nan, 3])
        assert not opened
    comparisons._load_station_pair(*args)
    assert len(opened) == 2


def test_changed_station_or_selector_falls_back_to_file(tmp_path, monkeypatch):
    ev, rows, directory = _evaluation(tmp_path, monkeypatch)
    opened = _count_reads(monkeypatch)
    args = ev, tmp_path, ev.item, "Ref", "Sim", rows.iloc[0]
    with cache.station_match_session():
        ev.make_evaluation_parallel(rows, 0)
        comparisons._load_station_pair(*args, "height", "other")
        assert opened == list(directory.glob("*_sim_*"))
        path = next(directory.glob("*_ref_*"))
        ds = xr.load_dataset(path)
        ds.height.values[:] = 8
        ds.to_netcdf(tmp_path / "replacement.nc")
        (tmp_path / "replacement.nc").replace(path)
        _, o = comparisons._load_station_pair(*args, "height", "height")
        np.testing.assert_equal(o.values, [8, 8, 8])
        assert opened[-1] == path and len(opened) == 2


def test_small_cache_budget_keeps_file_path(tmp_path, monkeypatch):
    ev, rows, _ = _evaluation(tmp_path, monkeypatch)
    opened = _count_reads(monkeypatch)
    monkeypatch.setattr(cache, "_MAX_CACHE_BYTES", 1)
    with cache.station_match_session():
        ev.make_evaluation_parallel(rows, 0)
        comparisons._load_station_pair(ev, tmp_path, ev.item, "Ref", "Sim", rows.iloc[0], "height", "height")
        assert len(opened) == 2


def test_disabled_comparison_does_not_store_station_arrays():
    with cache.station_match_session(reuse_fields=False):
        assert cache.station_field_key(__file__) is None
