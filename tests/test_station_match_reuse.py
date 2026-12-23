"""Runner phases may share intact consolidated station matches during a run."""

from types import SimpleNamespace

import pandas as pd
import pytest

from openbench.data import station_matcher as matcher
from openbench.runner import local
from tests.test_station_matcher import _uparea_info, _uparea_stations


@pytest.fixture
def match(tmp_path, monkeypatch):
    source = _uparea_stations(tmp_path, [500.0, 1000.0])
    read = matcher._station_time_flow_values
    calls = []

    def count(*args, **kwargs):
        calls.append(1)
        return read(*args, **kwargs)

    monkeypatch.setattr(matcher, "_station_time_flow_values", count)

    def run(**kwargs):
        info = _uparea_info(tmp_path, 0.05)
        matcher.run_station_matching(info, str(source), n_jobs=1, **kwargs)
        return info

    return run, calls, source


def test_match_shared_between_guard_preprocess_and_evaluation_only_within_one_run(match, monkeypatch):
    monkeypatch.setenv("OPENBENCH_DASK", "1")
    run, calls, _ = match

    def guard(cfg):
        first = run()
        first.stn_list.loc[0, "ID"] = "changed"
        return True

    def phases(*args, **kwargs):
        prep, evaluation = run(), run()
        pd.testing.assert_frame_equal(prep.stn_list, evaluation.stn_list)
        assert prep.stn_list.ID.tolist() == ["0", "1"]
        assert prep.ref_fulllist == evaluation.ref_fulllist
        assert (prep.use_syear, prep.use_eyear) == (2000, 2000)

    monkeypatch.setattr(local, "_config_uses_station_data", guard)
    monkeypatch.setattr(local, "_start_optional_dask_client", lambda *args, **kwargs: None)
    monkeypatch.setattr(local, "_run_evaluation_impl", phases)
    local.run_evaluation(SimpleNamespace())
    assert len(calls) == 1
    local.run_evaluation(SimpleNamespace())
    assert len(calls) == 2


@pytest.mark.parametrize("damage", ["missing", "truncated", "source"])
def test_matching_rechecks_artifacts_before_reuse(match, damage):
    from pathlib import Path

    from openbench.data._station_match_cache import station_match_session

    run, calls, source = match
    with station_match_session():
        info = run()
        target = Path(info.stn_list.ref_dir.iloc[-1])
        if damage == "source":
            _uparea_stations(source.parent, [100.0, 1000.0])
        elif damage == "missing":
            target.unlink()
        else:
            target.write_bytes(b"incomplete")
        restored = run()
        assert restored.stn_list.ID.tolist() == (["1"] if damage == "source" else ["0", "1"])
        assert target.stat().st_size > 10
        assert Path(restored.ref_fulllist).stat().st_size > 0
        run()
        assert len(calls) == 2


def test_changed_match_settings_cannot_reuse_overwritten_scratch_files(match):
    from openbench.data._station_match_cache import station_match_session

    run, calls, _ = match
    with station_match_session():
        assert len(run().stn_list) == 2
        assert len(run(max_uparea=700).stn_list) == 1
        assert len(run().stn_list) == 2
        with pytest.raises(ValueError, match="No stations passed"):
            run(max_uparea=50)
        run()
        # The failed attempt also discarded the previous result before writing.
        assert len(calls) == 4


def test_nested_matching_sessions_are_isolated(match):
    from openbench.data._station_match_cache import station_match_session

    run, calls, _ = match
    with station_match_session():
        run()
        with station_match_session():
            run()
            run()
            assert len(calls) == 2
        # The inner run replaced the outer files.
        run()
        run()
        assert len(calls) == 3
    run()
    assert len(calls) == 4


@pytest.mark.parametrize("replacement", [None, "", "ID,ref_dir\nchanged,bad.nc\n"])
def test_preprocessing_replaces_list_without_invalidating_station_files(match, replacement):
    from pathlib import Path

    from openbench.data._station_match_cache import station_match_session

    run, calls, _ = match
    with station_match_session():
        first = run()
        list_file = Path(first.ref_fulllist)
        original = list_file.read_bytes()
        # A later phase publishes its own canonical list. On case-insensitive
        # volumes its name can alias the list produced by the matcher.
        if replacement is None:
            list_file.unlink()
        else:
            temporary = list_file.with_suffix(".tmp")
            temporary.write_text(replacement, encoding="utf-8")
            temporary.replace(list_file)
        second = run()
        assert list_file.read_bytes() == original
        pd.testing.assert_frame_equal(first.stn_list, second.stn_list)
        assert len(calls) == 1


def test_small_matches_survive_sequential_revisits_above_eight_pairs(tmp_path):
    from openbench.data import _station_match_cache as cache

    path = tmp_path / "station.nc"
    path.touch()
    frame = pd.DataFrame({"ref_dir": [str(path)]})
    with cache.station_match_session():
        for i in range(12):
            cache.remember_match(str(i), (i,), frame)
        for i in range(12):
            assert cache.lookup_match(str(i), (i,)) is frame


def test_match_budget_preserves_hot_entries_when_new_frame_is_too_large(tmp_path, monkeypatch):
    from openbench.data import _station_match_cache as cache

    path = tmp_path / "station.nc"
    path.touch()
    frame = pd.DataFrame({"ref_dir": [str(path)]})
    monkeypatch.setattr(cache, "_MAX_CACHE_BYTES", 8 * 1024)
    with cache.station_match_session():
        cache.remember_match("first", (1,), frame)
        cache.remember_match("large", (2,), frame.assign(extra="X" * 9000))
        assert cache.lookup_match("large", (2,)) is None
        assert cache.lookup_match("first", (1,)) is frame
        for _ in range(50):
            assert cache.lookup_match("first", (3,)) is None
            cache.remember_match("first", (1,), frame)
            assert cache.lookup_match("first", (1,)) is frame


@pytest.mark.parametrize("method", ["direct", "cama_allocation"])
def test_station_scratch_uses_uncompressed_batched_writes(tmp_path, monkeypatch, method):
    import netCDF4

    from openbench.util import netcdf

    src = _uparea_stations(tmp_path, [1000.0] * 35)
    info = _uparea_info(tmp_path, 0.05)
    monkeypatch.setenv("OPENBENCH_NETCDF_COMPRESSION", "1")
    syncs = []
    monkeypatch.setattr(netcdf, "_fsync_directory", syncs.append)
    matcher.run_station_matching(info, src, method=method, n_jobs=2)
    assert len(info.stn_list) == 35
    assert info.stn_list.ref_dir.nunique() == 1
    with netCDF4.Dataset(info.stn_list.ref_dir.iloc[0]) as nc:
        assert not nc.variables["discharge"].filters()["zlib"]
    assert 1 < len(syncs) < 12


@pytest.mark.parametrize("request_count", [None, 0, -1])
def test_matcher_nonpositive_budget_stays_within_streamflow_limit(tmp_path, monkeypatch, request_count):
    src = _uparea_stations(tmp_path, [1000.0] * 5)
    info = _uparea_info(tmp_path, 0.05)
    info.item, info.num_cores, info.auto_num_cores = "Streamflow", request_count, True
    calls = []

    def capture(n_jobs, **kwargs):
        calls.append(n_jobs)
        return lambda jobs: [fn(*args, **kw) for fn, args, kw in jobs]

    monkeypatch.setattr(matcher, "Parallel", capture)
    from openbench.data import _system_resources as resources

    monkeypatch.setattr(resources, "streamflow_worker_limit", lambda: 2)
    monkeypatch.setattr(resources, "effective_cpu_count", lambda: 16)
    monkeypatch.setattr(matcher, "effective_cpu_count", lambda *_: 16)
    matcher.run_station_matching(info, src, method="direct")
    assert calls == [2]


@pytest.mark.parametrize("method", ["direct", "cama_allocation", "native_id"])
def test_matching_groups_sites_and_reads_in_station_list_order(tmp_path, monkeypatch, method):
    import numpy as np
    import xarray as xr
    from xarray.backends.netCDF4_ import NetCDF4ArrayWrapper

    from openbench.util.station_ids import read_station_csv
    from tests.test_station_gap_classification import _processor

    src = _uparea_stations(tmp_path, [1000.0] * 4)
    with xr.open_dataset(src) as dataset:
        data = dataset.load().assign_coords(station=["001", "004", "Λ", "NA"])
    data["flow"] = (("station", "time"), [[1, -999], [-999, -999], [3, 4], [5, 6]])
    data.to_netcdf(src)
    info = _uparea_info(tmp_path, 0.05)
    info.native_station_ids = {"ids": data.station.values}
    matcher.run_station_matching(info, src, method=method, varname="flow", n_jobs=1)
    assert info.stn_list.ID.tolist() == ["001", "Λ", "NA"]
    assert info.stn_list.ref_dir.nunique() == 1
    proc = _processor(tmp_path)
    proc.station_list = read_station_csv(info.ref_fulllist).iloc[::-1]
    saved, reads = [], []
    original = NetCDF4ArrayWrapper.__getitem__

    def track(self, key):
        values = original(self, key)
        if self.variable_name == "flow":
            reads.append(values.size)
        return values

    monkeypatch.setattr(NetCDF4ArrayWrapper, "__getitem__", track)
    proc.save_station_data = lambda field, *_: saved.append(field.values.tolist())
    proc.process_station_data({"datasource": "ref"})
    np.testing.assert_equal(saved, [[5, 6], [3, 4], [1, np.nan]])
    assert reads == [6]


def test_match_shards_bound_source_reads_and_keep_yyyymm_windows(tmp_path, monkeypatch):
    import xarray as xr

    src = _uparea_stations(tmp_path, [1000.0] * 5)
    with xr.open_dataset(src) as dataset:
        data = dataset.load().assign_coords(time=[200012, 200101])
    data.discharge.values[:] = [[1, 2], [-999, -999], [3, 4], [5, -999], [6, 7]]
    data.to_netcdf(src)
    info = _uparea_info(tmp_path, 0.05)
    info.sim_eyear = info.eyear = 2001
    info.min_year = 2
    monkeypatch.setattr(matcher, "_MATCH_VALUES", 4)
    read = matcher._station_time_flow_values
    sizes = []

    def track(*args, **kwargs):
        result = read(*args, **kwargs)
        sizes.append(result.size)
        return result

    monkeypatch.setattr(matcher, "_station_time_flow_values", track)
    matcher.run_station_matching(info, src, method="direct", time_format="YYYYMM", n_jobs=1)
    assert sizes == [4, 4, 2]
    assert info.stn_list.ID.tolist() == ["0", "2", "4"]
    assert info.stn_list.ref_dir.nunique() == 3
    for path, expected in zip(info.stn_list.ref_dir, [[1, 2], [3, 4], [6, 7]]):
        with xr.open_dataset(path) as ds:
            assert ds.discharge.values.tolist() == expected
            assert ds.time.dt.year.values.tolist() == [2000, 2001]


def test_zero_padded_distinct_ids_never_select_the_same_series(tmp_path):
    import xarray as xr

    src = _uparea_stations(tmp_path, [1000.0] * 2)
    with xr.open_dataset(src) as dataset:
        data = dataset.load().assign_coords(station=["001", "1"])
    data.discharge.values[:] = [[1, 2], [3, 4]]
    data.to_netcdf(src)
    info = _uparea_info(tmp_path, 0.05)
    matcher.run_station_matching(info, src, method="direct")
    assert info.stn_list.ID.tolist() == ["001", "1"]
    assert info.stn_list.ref_dir.nunique() == 2


def test_match_cache_stats_each_shared_shard_once(match, monkeypatch):
    from openbench.data import _station_match_cache as cache

    run, _, _ = match
    stamps = []
    stamp = cache.file_stamp
    monkeypatch.setattr(cache, "file_stamp", lambda path: stamps.append(path) or stamp(path))
    with cache.station_match_session():
        first = run()
        assert len(first.stn_list) == 2
        run()
    assert stamps == [first.stn_list.ref_dir.iloc[0]] * 2


def test_missing_id_cannot_produce_a_matched_file(tmp_path):
    import xarray as xr

    src = _uparea_stations(tmp_path, [1000.0] * 2)
    with xr.open_dataset(src) as dataset:
        data = dataset.load().assign_coords(station=[" ", "A"])
    data.to_netcdf(src)
    with pytest.raises(ValueError, match="Missing station ID"):
        matcher.run_station_matching(_uparea_info(tmp_path, 0.05), src, method="direct")
