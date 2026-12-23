"""A declared outlet or lake ID takes precedence over site proximity and storage order."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.config import adapter, loader
from openbench.config.schema import SimulationEntry
from openbench.data.processing import DatasetProcessing


def _field(year, ids, dim="reach"):
    dates = pd.date_range(f"{year}-01-01", periods=12, freq="MS")
    return xr.Dataset(
        {"flow": (("time", dim), np.tile([1.0, 9.0], (12, 1)), {"units": "m3 s-1"}), "link": (dim, ids)},
        coords={"time": dates, "lat": (dim, [10.0, 11.0]), "lon": (dim, [20.0, 21.0])},
    )


def test_numbered_outlet_uses_distant_branch_and_survives_reordering(tmp_path):
    _field(2001, [102, 101]).to_netcdf(tmp_path / "flow_2001.nc")
    _field(2002, [102, 101]).isel(reach=[1, 0]).to_netcdf(tmp_path / "flow_2002.nc")
    table = tmp_path / "sites.csv"
    table.write_text("ID,ref_lat,ref_lon,use_syear,use_eyear\n001,10,20,2001,2002\n002,10,20,2001,2002\n")
    proc = DatasetProcessing(
        dict(
            item="Streamflow",
            casedir=str(tmp_path),
            ref_source="OBS",
            sim_source="run",
            ref_varname="q",
            sim_varname="flow",
            ref_data_type="stn",
            sim_data_type="grid",
            ref_fulllist=str(table),
            sim_dir=str(tmp_path),
            sim_prefix="flow_",
            sim_suffix="",
            sim_data_groupby="Year",
            sim_tim_res="Month",
            compare_tim_res="Month",
            sim_varunit="m3 s-1",
            sim_syear=2001,
            sim_eyear=2002,
            use_syear=2001,
            use_eyear=2002,
            num_cores=1,
            compare_grid_res=None,
            sim_grid_res=None,
            run_model="Test",
            min_lat=-90,
            max_lat=90,
            min_lon=-180,
            max_lon=180,
            sim_time_position="start",
            native_station_ids={"id_var": "link", "ids": {"001": "101", "002": "102"}},
        )
    )
    proc.prepare_source("sim")
    for station, target, value in [("001", "101", 9), ("002", "102", 1)]:
        with xr.open_dataset(next((tmp_path / "data").rglob(f"*_sim_{station}_*.nc"))) as result:
            assert result.sizes["time"] == 24
            assert result.attrs["native_id"] == target
            np.testing.assert_array_equal(result.flow.values, value)


def test_station_mapping_preserves_text_and_reference_scope(tmp_path):
    table = tmp_path / "sites.csv"
    table.write_text("reference,ID,native_id\nA,001,007\nB,001,108\n")
    fields = {"varname": "flow", "station_mapping": {"file": "sites.csv", "id_var": "link"}}
    variables = loader._validated_variables_mapping({"Lake_Water_Level": fields}, "simulation.test.variables")
    entry = SimulationEntry("test", str(tmp_path), variables=variables)
    layout = adapter.simulation_file_layout(entry, None, "Lake_Water_Level")
    refs = [
        SimpleNamespace(
            var_name="Lake_Water_Level",
            status="ok",
            resolved_name="A",
            source_name="A",
            ref_ds=SimpleNamespace(data_type="stn"),
        )
    ]

    def read():
        return adapter.station_mapping_for_references(SimpleNamespace(reference=None), refs, "Lake_Water_Level", layout)

    assert read() == {"id_var": "link", "by_reference": {"A": {"001": "007"}}}
    table.write_text("reference,ID,native_id\nA,001,007\nA,001,108\n")
    with pytest.raises(ValueError, match="duplicate"):
        read()
    table.write_text("reference,ID,native_id\nB,001,108\n")
    with pytest.raises(ValueError, match="A"):
        read()


@pytest.mark.parametrize(
    "ids,mask,reason",
    [
        ([101, 101], [1, 1], "duplicate"),
        ([102, 103], [1, 1], "missing"),
        ([101, 102], [0, 1], "invalid"),
        ([101.5, 102.0], [1, 1], "integer"),
    ],
)
def test_bad_native_ids_do_not_select_another_outlet(ids, mask, reason):
    from openbench.data.native_ids import target_indices

    ds = _field(2001, ids).assign(valid=("reach", mask))
    with pytest.raises(ValueError, match=reason):
        target_indices(ds.variables, ds.flow.dims, "link", ("101",))


def test_lake_labels_are_resolved_before_multifile_combine(tmp_path):
    paths = []
    for year in (2001, 2002):
        ds = _field(year, ["007", "7"], dim="lake")
        if year == 2002:
            ds = ds.isel(lake=[1, 0])
        path = tmp_path / f"h_{year}.nc"
        ds.to_netcdf(path)
        paths.append(str(path))
    proc = DatasetProcessing.__new__(DatasetProcessing)
    proc.__dict__.update(
        item="Lake_Water_Level",
        sim_source="lake",
        sim_data_type="grid",
        sim_varname=["flow"],
        native_station_ids={"id_var": "link", "ids": {"site": "007"}},
    )
    out = proc.select_var(2001, 2002, "Month", paths, ["flow"], "sim")
    assert out.sizes == {"time": 24, "_ob_target": 1}
    np.testing.assert_array_equal(out.sel(_ob_target="007"), 1.0)


def _reach_snapshot(hour):
    ids = [901, 902, 903]
    ds = xr.Dataset(
        {"streamflow": ("feature_id", [1.0 + hour, 4.0, 8.0], {"units": "m3 s-1"})},
        coords={
            "time": [pd.Timestamp("2012-02-29") + pd.Timedelta(hours=hour)],
            "reference_time": [pd.Timestamp("2008-01-01")],
            "feature_id": ("feature_id", ids, {"cf_role": "timeseries_id"}),
            "latitude": ("feature_id", [1.0, 2.0, 3.0]),
        },
    )
    return ds.isel(feature_id=[1, 0, 2]) if hour else ds


def test_native_reach_snapshot_lookup_and_shared_reader(tmp_path):
    from functools import partial

    from openbench.cli._check_headers import read_header
    from openbench.data._processing_selection import open_field_dataset
    from openbench.data.file_lookup import year_file_paths, year_matches
    from openbench.data.native_ids import select_targets
    from openbench.data.sim_scanner import _filename_time_values

    files = []
    for hour in (0, 1):
        path = tmp_path / f"20120229{hour:02d}00.CHRTOUT_DOMAIN1"
        _reach_snapshot(hour).to_netcdf(path)
        files.append(str(path))
    for other in ["201202290000.CHRTOUT_DOMAIN2", "201202290000.CHRTOUT_DOMAIN1.tmp", "._201202290000.CHRTOUT_DOMAIN1"]:
        (tmp_path / other).touch()
    assert year_file_paths(str(tmp_path), "", 2012, ".CHRTOUT_DOMAIN1") == files
    assert year_matches(str(tmp_path), "", ".CHRTOUT_DOMAIN1", [2012])[2012] == files
    dates = pd.date_range("2012-02-29", periods=2, freq="h")
    assert _filename_time_values([tmp_path / p for p in files]) == list(dates)
    mapping = {"id_var": "feature_id", "ids": {"station-A": "901"}}
    select = partial(select_targets, name="streamflow", mapping=mapping)
    for mode in ("quick", "deep"):
        header = read_header(files[0], mode, allocation=(("feature_id", ("901",)), "streamflow"))
        assert header is not None
        assert header.allocation_error is None
        assert "streamflow" in header.timed
    for path, count in [(files[0], 1), (files, 2)]:
        with open_field_dataset(path, native_selection=select) as series:
            assert series.sizes == {"time": count, "_ob_target": 1}
            np.testing.assert_array_equal(series.time, dates[:count])
            np.testing.assert_array_equal(series.streamflow.sel(_ob_target="901"), [1.0, 2.0][:count])


@pytest.mark.parametrize("problem", ["many_times", "no_role", "no_time"])
def test_native_reach_snapshot_cannot_guess_a_clock(problem):
    from openbench.data.native_ids import select_targets

    ds = _reach_snapshot(0)
    if problem == "many_times":
        ds = ds.assign_coords(time=pd.date_range("2012-02-29", periods=2, freq="h"))
    elif problem == "no_time":
        ds = ds.drop_vars("time")
    else:
        ds.feature_id.attrs.clear()
    with pytest.raises(ValueError, match="time series"):
        select_targets(ds, "streamflow", {"id_var": "feature_id", "ids": {"A": "901"}})


@pytest.mark.parametrize("dtype", ["i4", "i8", "u8"])
def test_sorted_integer_lookup_does_not_materialize_text_labels(monkeypatch, dtype):
    from openbench.data import native_ids

    def unexpected(*args):
        pytest.fail("sorted integer axis was converted to strings")

    monkeypatch.setattr(native_ids, "_labels", unexpected)
    last = np.iinfo(dtype).max
    ds = _field(2001, np.array([7, last], dtype=dtype))
    indices = native_ids.target_indices
    assert indices(ds.variables, ds.flow.dims, "link", [str(last), "7", "7"]) == ("reach", [1, 0, 0])
    for label in ("007", "8", str(last + 1), "missing"):
        with pytest.raises(ValueError, match="missing native ID"):
            indices(ds.variables, ds.flow.dims, "link", [label])


def test_reach_snapshot_static_metadata_cannot_be_scored_as_flow():
    from openbench.data.native_ids import select_targets

    ds = _reach_snapshot(0)
    ds["order"] = ("feature_id", [1, 2, 3])
    with pytest.raises(ValueError, match="time series"):
        select_targets(ds, "order", {"id_var": "feature_id", "ids": {"A": "901"}})


def test_mixed_references_use_outlets_only_for_station_pairs(tmp_path):
    table = tmp_path / "cells.csv"
    table.write_text("reference,ID,outlet_lon,outlet_lat\nGauges,001,41,32\n")
    spec = {"file": str(table)}
    fields = {"varname": "flow", "station_mapping": spec}
    entry = SimulationEntry("test", str(tmp_path), variables={"Streamflow": fields})
    refs = [
        SimpleNamespace(
            var_name="Streamflow",
            status="ok",
            resolved_name=name,
            source_name=name,
            ref_ds=SimpleNamespace(data_type=kind),
        )
        for name, kind in (("Gauges", "stn"), ("Gridded", "grid"))
    ]

    def bind():
        layout = adapter.simulation_file_layout(entry, None, "Streamflow")
        return adapter.station_mapping_for_references(SimpleNamespace(reference=None), refs, "Streamflow", layout)

    assert bind()["by_reference"] == {"Gauges": {"001": "41.0,32.0"}}
    spec["id_var"] = "link"
    with pytest.raises(ValueError, match="station references"):
        bind()


@pytest.mark.parametrize("grid_lon,target_lon", [(-1e-7, 0.0), (360.0 - 1e-7, 0.0), (0.0, 360.0 - 1e-7)])
def test_outlet_indices_wrap_across_prime_meridian(grid_lon, target_lon):
    from openbench.data.native_ids import outlet_indices

    ds = xr.Dataset(
        {"flow": (("time", "lat", "lon"), np.ones((1, 2, 2)))},
        coords={
            "time": pd.date_range("2001-01-01", periods=1),
            "lat": ("lat", [10.0, 11.0], {"units": "degrees_north"}),
            "lon": ("lon", [grid_lon, 180.0], {"units": "degrees_east"}),
        },
    )
    idx = outlet_indices(ds, "flow", [f"{target_lon},10.0"])
    assert idx["lat"].tolist() == [0]
    assert idx["lon"].tolist() == [0]
