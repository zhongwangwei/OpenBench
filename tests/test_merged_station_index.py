"""The merged reference index depends on observations, not the file-wide time range."""

import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data import merged_station_index as index


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path))
    return tmp_path / "flux.nc"


def write_source(path, *, reverse=False, id_name="station_id", first=1.0):
    ds = xr.Dataset(
        {
            "flux": (
                ("station", "time"),
                [[np.nan, first, -999, 2], [-9999, np.nan, np.inf, -333], [0, np.nan, np.nan, -333], [5, 5, 5, 5]],
                {"missing_value": -333.0},
            ),
            "qc": (("station", "time"), np.ones((4, 4))),
            "provenance": ("station", ["long text " * 100, "", "", ""]),
            id_name: ("station", ["001", "002", "A3", "004"]),
            "lat": ("station", [10.0, 20, 30, np.nan]),
            "lon": ("station", [115.0, 116, 117, 118]),
        },
        coords={"time": ("time", [0, 365, 730, 1095], {"units": "days since 2000-01-01", "calendar": "noleap"})},
    )
    if reverse:
        ds = ds.transpose("time", "station")
    ds.to_netcdf(path)


@pytest.mark.parametrize("reverse,id_name", [(False, "station_id"), (True, "source_station_id")])
def test_reads_only_physical_field_in_blocks(source, monkeypatch, reverse, id_name):
    write_source(source, reverse=reverse, id_name=id_name)
    monkeypatch.setattr(index, "_BLOCK_VALUES", 2)
    original = index.valid_station_mask

    def bounded(values, *args):
        assert values.size <= 2
        return original(values, *args)

    monkeypatch.setattr(index, "valid_station_mask", bounded)
    original_decode = index._decode_station_cf

    def selected(data):
        assert "qc" not in data and "provenance" not in data
        return original_decode(data)

    monkeypatch.setattr(index, "_decode_station_cf", selected)
    frame = index.merged_station_list(source, "FLUX")
    assert list(frame.columns) == ["ID", "SYEAR", "EYEAR", "LON", "LAT", "DIR"]
    assert frame.values.tolist() == [
        ["001", 2001, 2003, 115, 10, str(source)],
        ["A3", 2000, 2000, 117, 30, str(source)],
    ]


def test_cache_reused_invalidated_and_recovered(source, monkeypatch):
    write_source(source)
    first = index.merged_station_list(source, "flux")
    (cache,) = source.parent.rglob("*.npz")
    with monkeypatch.context() as patch:
        patch.setattr(index, "open_raw_station_dataset", lambda *_: pytest.fail("cache hit touched NetCDF"))
        pd.testing.assert_frame_equal(first, index.merged_station_list(source, "flux"))
    cache.write_bytes(b"broken")
    pd.testing.assert_frame_equal(first, index.merged_station_list(source, "flux"))
    with np.load(cache, allow_pickle=False) as saved:
        bad = dict(saved)
    bad["SYEAR"] = bad["SYEAR"][:1]
    np.savez(cache, **bad)
    pd.testing.assert_frame_equal(first, index.merged_station_list(source, "flux"))
    replacement = source.with_suffix(".new")
    write_source(replacement, first=np.nan)
    os.utime(replacement, ns=(source.stat().st_atime_ns, source.stat().st_mtime_ns))
    replacement.replace(source)
    assert index.merged_station_list(source, "flux").SYEAR.tolist() == [2003, 2000]
    assert index.merged_station_list(source, "qc").ID.tolist() == ["001", "002", "A3"]
    assert index.merged_station_list(source, "flux", position="end", tim_res="Day").SYEAR.tolist() == [2002, 1999]


def test_no_observations_and_read_only_cache(source, monkeypatch):
    xr.Dataset(
        {
            "flux": (("station", "time"), [[np.nan]]),
            "station_id": ("station", ["a"]),
            "lon": ("station", [7.0]),
            "lat": ("station", [5.0]),
        },
        coords={"time": [np.datetime64("2020-01-01")]},
    ).to_netcdf(source)
    monkeypatch.setattr(index, "get_user_config_dir", lambda: source)
    assert index.merged_station_list(source, "flux").empty


def test_ambiguous_labels_rejected(source):
    write_source(source)
    with xr.open_dataset(source, decode_cf=False) as ds:
        data = ds.load()
    data["station_id"] = ("station", ["001", "002", "1", "4"])
    data.to_netcdf(source)
    with pytest.raises(ValueError, match="duplicate"):
        index.merged_station_list(source, "flux")


def test_auto_uses_cf_interval_starts_and_preserves_byte_ids(source):
    ds = xr.Dataset(
        {
            "flux": (("time", "station"), [[1], [np.nan]]),
            "station_id": ("station", np.array([b"001"])),
            "longitude": ("station", [-1.0]),
            "latitude": ("station", [25.0]),
            "time_bounds": (("time", "bnds"), [[-1, 0], [0, 1]], {"units": "days since 2001-01-01"}),
        },
        coords={"time": ("time", [0, 1], {"bounds": "time_bounds", "units": "days since 2001-01-01"})},
    )
    ds.to_netcdf(source)
    result = index.merged_station_list(source, "flux", tim_res="Day")
    assert result.ID.tolist() == ["001"]
    assert result.SYEAR.tolist() == result.EYEAR.tolist() == [2000]


def test_session_reuses_axes_but_not_field_coverage(source, monkeypatch):
    from openbench.data._station_match_cache import station_match_session

    write_source(source)
    original = index._station_labels
    calls = []

    def labels(raw, dim):
        calls.append(dim)
        return original(raw, dim)

    monkeypatch.setattr(index, "_station_labels", labels)
    with station_match_session():
        first = index.merged_station_list(source, "flux")
        second = index.merged_station_list(source, "qc")
        assert first.ID.tolist() == ["001", "A3"]
        assert second.ID.tolist() == ["001", "002", "A3"]
        assert second.SYEAR.tolist() == [2000] * 3
        assert calls == ["station"]
        replacement = source.with_suffix(".new")
        write_source(replacement, first=np.nan)
        replacement.replace(source)
        assert index.merged_station_list(source, "flux").SYEAR.tolist() == [2003, 2000]
        assert calls == ["station", "station"]
    with station_match_session():
        index.merged_station_list(source, "qc")
        assert len(calls) == 3


def test_session_respects_instant_vs_interval(source):
    from openbench.data._station_match_cache import station_match_session

    xr.Dataset(
        {
            "instant": (("station", "time"), [[1.0]], {"cell_methods": "time: point"}),
            "average": (("station", "time"), [[2.0]], {"cell_methods": "time: mean"}),
            "station_id": ("station", ["A"]),
            "lon": ("station", [7.0]),
            "lat": ("station", [5.0]),
            "edges": (("time", "nv"), [[-1, 0]], {"units": "days since 2001-01-01"}),
        },
        coords={"time": ("time", [0], {"units": "days since 2001-01-01", "bounds": "edges"})},
    ).to_netcdf(source)
    with station_match_session():
        assert index.merged_station_list(source, "instant", tim_res="Day").SYEAR.item() == 2001
        assert index.merged_station_list(source, "average", tim_res="Day").SYEAR.item() == 2000
