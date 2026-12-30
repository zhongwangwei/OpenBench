"""Regression tests for station indexing and conversion read volume."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data._processing_station_core import _station_source
from openbench.data.processing import StationDatasetProcessing
from tests.test_station_gap_classification import _processor


def _merged(path, ids):
    xr.Dataset(
        {
            "flow": (("station", "time"), np.arange(len(ids), dtype="float32")[:, None]),
            "station_id": ("station", ids),
            "extra": (("station", "time"), np.ones((len(ids), 1))),
        },
        coords={"time": pd.date_range("2001-01-01", periods=1)},
    ).to_netcdf(path)


def test_merged_station_index_reused_and_invalidated(tmp_path, monkeypatch):
    path = tmp_path / "source.nc"
    _merged(path, ["001", "002", "003"])
    proc = _processor(tmp_path)
    original = xr.DataArray.values
    reads = []

    def track(self):
        if self.name == "station_id":
            reads.append(self.shape)
        return original.fget(self)

    monkeypatch.setattr(xr.DataArray, "values", property(track, original.fset))
    for key in ("3", "02", "0001"):
        with _station_source(path) as ds:
            assert proc._merged_station_index(ds, "station", key) == int(key) - 1
    assert reads == [(3,)]
    replacement = tmp_path / "replacement.nc"
    _merged(replacement, ["003", "002", "001"])
    replacement.replace(path)
    with _station_source(path) as ds:
        assert proc._merged_station_index(ds, "station", "003") == 0
    assert reads == [(3,), (3,)]


def test_char_station_id_preserves_station_dimension_order():
    ds = xr.Dataset(
        {"station_id": (("width", "station"), np.array([list("001"), list("002"), list("003")], dtype="S1").T)}
    )
    proc = StationDatasetProcessing.__new__(StationDatasetProcessing)
    assert proc._merged_station_index(ds, "station", "03") == 2
    ds["station_id"].values[2, 2] = b"9"
    assert proc._merged_station_index(ds, "station", "09") == 2


def test_merged_station_batch_uses_one_file_handle(tmp_path, monkeypatch):
    path = tmp_path / "sites.nc"
    ids = ["001", "002", "003"]
    _merged(path, ids)
    proc = _processor(tmp_path)
    proc.station_list = pd.DataFrame(dict(ID=ids, use_syear=2001, use_eyear=2001, ref_dir=str(path)))
    saved = []
    proc.save_station_data = lambda data, station, source: saved.append((station.ID, data.item()))
    opens = []
    original = xr.backends.NetCDF4DataStore.open

    def track(*args, **kwargs):
        opens.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(xr.backends.NetCDF4DataStore, "open", track)
    proc.process_station_data({"datasource": "ref"})
    assert saved == list(zip(ids, [0.0, 1.0, 2.0]))
    assert opens == [str(path)]


@pytest.mark.parametrize("count", [1, 2])
def test_spatial_match_uses_native_ids_in_merged_files(tmp_path, count):
    from openbench.config.runtime_info import GeneralInfoReader
    from openbench.util.station_ids import read_station_csv

    sim, ref = tmp_path / "sim.nc", tmp_path / "ref.nc"
    _merged(sim, ["RU-Fyo", "FR-Pue"])
    _merged(ref, ["NA", "RUS_FYO"])
    matched = GeneralInfoReader._match_station_lists(
        pd.DataFrame(dict(ID=["RU-Fyo", "FR-Pue"], sim_lat=[56, 43], sim_lon=[32, 3], sim_dir=str(sim))),
        pd.DataFrame(dict(ID=["NA", "RUS_FYO"], ref_lat=[43, 56], ref_lon=[3, 32], ref_dir=str(ref))),
    )
    path = tmp_path / "matched.csv"
    matched.assign(use_syear=2001, use_eyear=2001).to_csv(path, index=False)
    proc = _processor(tmp_path)
    proc.station_list = read_station_csv(path).iloc[:count]
    for side, expected in [("sim", [0, 1]), ("ref", [1, 0])]:
        saved = []
        proc.save_station_data = lambda data, station, source: saved.append((station.ID, data.item()))
        proc.process_station_data({"datasource": side})
        assert saved == list(zip(["RU-Fyo", "FR-Pue"], expected))[:count]


@pytest.mark.parametrize("mode", ["grid", "lazy", "station"])
def test_fallback_ignores_unrelated_arrays(tmp_path, monkeypatch, mode):
    proc = _processor(tmp_path)
    proc._fb_convert_sim = "np.sqrt((value - other)**2)"
    ds = xr.Dataset(
        {"flow": ("time", [5.0, 4.0]), "other": ("time", [2.0, 6.0]), "extra": ("time", [20.0, 20.0])},
        coords={"time": pd.date_range("2001-01-01", periods=2)},
    )
    path = tmp_path / "run.nc"
    ds.to_netcdf(path)
    from xarray.backends.netCDF4_ import NetCDF4ArrayWrapper

    original = NetCDF4ArrayWrapper.__getitem__

    def track(self, key):
        if self.variable_name == "extra":
            pytest.fail("Conversion read unrelated variable")
        return original(self, key)

    monkeypatch.setattr(NetCDF4ArrayWrapper, "__getitem__", track)
    if mode == "station":
        proc.save_station_data = lambda data, *args: np.testing.assert_allclose(data.values, [3.0, 2.0])
        stations = pd.DataFrame([dict(ID="a", use_syear=2001, use_eyear=2001, sim_dir=str(path))])
        assert proc._make_stn_parallel(stations, "sim", 0)["ok"]
    else:
        proc.apply_custom_filter = lambda *a: (_ for _ in ()).throw(KeyError("fallback"))
        data, source = proc.select_var(
            2001, 2001, "D", str(path), ["flow"], "sim", load=mode == "grid", return_source=True
        )
        try:
            np.testing.assert_allclose(data.values, [3.0, 2.0])
        finally:
            source.close()


def test_replacement_after_open_does_not_contaminate_new_station_index(tmp_path):
    path = tmp_path / "stations.nc"
    new = tmp_path / "changed.nc"
    _merged(path, ["xx", "yy"])
    _merged(new, ["yy", "xx"])
    proc = _processor(tmp_path)
    with _station_source(path) as old:
        try:
            new.replace(path)
        except PermissionError:
            pytest.skip("File system does not permit replacing an open file")
        assert proc._merged_station_index(old, "station", "xx") == 0
    with _station_source(path) as current:
        assert proc._merged_station_index(current, "station", "xx") == 1


def test_station_year_slice_accepts_360_day_end(tmp_path):
    import cftime

    proc = _processor(tmp_path)
    data = xr.Dataset(
        {"flow": ("time", [3.0, 4.0, 5.0])},
        coords={
            "time": [
                cftime.Datetime360Day(2000, 12, 30),
                cftime.Datetime360Day(2001, 12, 30),
                cftime.Datetime360Day(2002, 1, 1),
            ]
        },
    )
    result = proc.process_single_station_data(data, 2001, 2001, "sim")
    assert result.values.tolist() == [4.0]


def test_station_worker_batches_limit_table_serialization(tmp_path):
    proc = _processor(tmp_path)
    proc.num_cores = 3
    proc.station_list = pd.DataFrame(dict(ID=range(10)))
    workers = list(proc._station_workers())
    assert [len(worker.station_list) for worker in workers] == [4, 4, 2]
    assert [value for worker in workers for value in worker.station_list.ID] == list(range(10))
    assert len(proc.station_list) == 10
