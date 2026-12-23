"""The same field description must work before and after native station selection."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data.coordinates import grid_geometry
from openbench.data.field_metadata import FieldMetadata
from openbench.data.native_intervals import station_field
from openbench.data.station_missing import mask_station_missing


def test_paired_sampling_is_a_station_axis():
    assert grid_geometry(("_station_point",), ("_station_point",)) == "station"


def test_describe_lazy_field_does_not_read_spatial_values():
    import dask.array as da
    from dask import delayed

    @delayed
    def fail():
        raise AssertionError("metadata accessed the grid")

    block = da.from_delayed(fail(), shape=(2, 3), dtype="float32")
    field = xr.DataArray(
        block[None],
        dims=("time", "y", "x"),
        coords={
            "time": pd.date_range("2000", periods=1),
            "nav_lat": (("y", "x"), block),
            "nav_lon": (("y", "x"), block),
        },
        attrs={"units": "K", "missing_value": [-111, -222, np.nan]},
    )
    field.encoding["_FillValue"] = -555
    field.time.encoding.update(calendar="noleap", bounds="edges")
    meta = FieldMetadata(field)
    assert meta.time_index.equals(field.indexes["time"])
    assert meta.geometry == "curvilinear"
    assert meta.station_axes() == ("nav_lat", "nav_lon", "y", "x")
    assert meta.calendar == "noleap" and meta.bounds_name == "edges"
    assert meta.units == "K" and set(meta.missing_values) == {-111, -222, -555}


def test_grid_metadata_keeps_station_sentinels_separate():
    field = xr.DataArray([-999.0, -9999.0, -777.0, 0.0], dims="site", attrs={"_FillValue": -777.0})
    assert FieldMetadata(field).missing_values == (-777.0,)
    np.testing.assert_equal(mask_station_missing(field).values, [np.nan, np.nan, np.nan, 0.0])


@pytest.mark.parametrize("declaration", ["encoding", "implicit", "legacy"])
def test_native_bounds_checked_on_parent_dataset(declaration):
    ds = xr.Dataset({"q": ("time", [1.0], {"units": "m3/s"})}, coords={"time": [pd.Timestamp("2000-02-28 12:00")]})
    params = dict(varname=["q"], varunit="m3/s", tim_res="Day")
    if declaration == "legacy":
        assert FieldMetadata(ds).bounds_name is None
        xr.testing.assert_identical(station_field(ds, params, 2000, "q.nc", "test"), ds.q)
        return
    name = "edges" if declaration == "encoding" else "time_bnds"
    if declaration == "encoding":
        ds.time.encoding["bounds"] = name
    ds[name] = (("time", "nv"), np.array([["2000-02-28", "2000-03-01"]], dtype="datetime64[ns]"))
    assert FieldMetadata(ds).bounds_name == name
    with pytest.raises(ValueError, match="time bounds"):
        station_field(ds, params, 2000, "q.nc", "test")


@pytest.mark.parametrize("dim", ["n_station", "n_stations", "station", "site", "_station_point"])
def test_station_dimension_without_coordinates_can_use_external_table(dim):
    field = xr.DataArray([1.0, 2.0], dims=dim)
    assert FieldMetadata(field).geometry == "station"
    assert FieldMetadata(field).station_axes() is None


def test_curved_grid_with_dimension_names_matching_coordinates_still_rejects_river_allocation():
    from openbench.data.processing import DatasetProcessing

    coords = {"lat": (("lat", "lon"), [[1, 1], [2, 2]]), "lon": (("lat", "lon"), [[2, 3], [2.1, 3.1]])}
    grid = xr.Dataset(coords=coords)
    processor = object.__new__(DatasetProcessing)
    processor.station_matching_method = "cama_allocation"
    with pytest.raises(ValueError, match="regular geographic lattice"):
        processor._subset_grid_for_station_extraction(grid, "sim")


@pytest.mark.parametrize("source", ["case.nc", ["one.nc", "two.nc"]])
def test_fallback_closes_input_if_clock_decode_fails(monkeypatch, source):
    from openbench.data import _processing_selection as selection

    closed = []

    def read(path, **kwargs):
        if kwargs.get("decode_times", True):
            raise ValueError("unsupported clock")
        ds = xr.Dataset(coords={"time": [0]})
        ds.set_close(lambda: closed.append(path))
        return ds

    def fail(*args, **kwargs):
        raise ValueError("invalid dates")

    monkeypatch.setattr(selection, "open_nc_dataset", lambda opener, path, **kw: read(path, **kw))
    monkeypatch.setattr(selection, "open_mfdataset_chunked", read)
    monkeypatch.setattr(selection, "decode_nonstandard_time", fail)
    with pytest.raises(ValueError, match="invalid dates"):
        selection.open_field_dataset(source)
    assert closed == [source]


@pytest.mark.parametrize("mismatch", [False, True])
def test_collection_retry_resets_coverage_and_owns_source(monkeypatch, mismatch):
    from openbench.data import _processing_selection as selection
    from openbench.data.compute import ComputeIntegrityError

    closed = []
    files = ["rain.nc", "snow.nc"]

    def open_files(paths, *, preprocess, combine, decode_timedelta, decode_times=True, **kwargs):
        assert paths == files and combine == "by_coords" and not decode_timedelta
        if decode_times:
            preprocess(xr.Dataset({"rain": ("time", [1])}, coords={"time": [pd.Timestamp("2001-01-01")]}))
            raise ValueError("unsupported clock in second file")
        merged = xr.Dataset()
        for name, offset in [("rain", 0), ("snow", int(mismatch))]:
            ds = xr.Dataset(
                {name: ("time", [1])}, coords={"time": ("time", [offset], {"units": "months since 2001-01-01"})}
            )
            merged = xr.merge([merged, preprocess(ds)], join="outer")
        merged.set_close(lambda: closed.append(paths))
        return merged

    monkeypatch.setattr(selection, "open_mfdataset_chunked", open_files)
    options = dict(required={"rain", "snow"}, years=range(2001, 2002), item="Precipitation")
    if mismatch:
        with pytest.raises(ComputeIntegrityError, match="Precipitation .*different time coverage"):
            selection.open_field_dataset(files, **options)
    else:
        with selection.open_field_dataset(files, **options) as ds:
            assert not closed and ds.indexes["time"][0] == pd.Timestamp("2001-01-01")
            assert float((ds.rain + ds.snow).item()) == 2
    assert closed == [files]


@pytest.mark.parametrize("fail", [True, False])
def test_single_field_selection_closes_original_handle(monkeypatch, fail):
    from openbench.data import _processing_selection as selection

    closed = []
    raw = xr.Dataset({"q": ("time", [1]), "extra": ("time", [2])})
    raw.set_close(lambda: closed.append(True))
    monkeypatch.setattr(selection, "open_nc_dataset", lambda *a, **kw: raw)

    def pick(ds):
        if fail:
            raise ValueError("missing mapped ID")
        return ds[["q"]]

    if fail:
        with pytest.raises(ValueError, match="missing mapped ID"):
            selection.open_field_dataset("q.nc", native_selection=pick)
    else:
        with selection.open_field_dataset("q.nc", native_selection=pick) as ds:
            assert not closed and list(ds.data_vars) == ["q"]
    assert closed == [True]
