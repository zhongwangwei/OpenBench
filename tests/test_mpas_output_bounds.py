"""Prepared atmospheric and discharge fields keep the exact aggregation windows."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data._processing_selection import open_field_dataset
from openbench.data.field_metadata import FieldMetadata
from openbench.data.mpas_mesh import MpasMesh
from openbench.data.mpas_output import write_fields
from openbench.data.mpas_river import prepare_river
from openbench.data.time_position import interval_starts


def _check(path, group, labels, edges):
    with xr.open_dataset(path, group=group) as ds:
        assert ds.indexes["time"].equals(labels)
        assert ds.time.attrs["bounds"] == "time_bnds"
        assert "time_bnds" in ds.coords
        np.testing.assert_array_equal(interval_starts(ds), edges[:-1].values)
        np.testing.assert_array_equal(ds.time_bnds.values[:, 1], edges[1:].values)


@pytest.mark.parametrize("freq,cadence", [("MS", "Month"), ("6h", "6Hour")])
def test_mixed_groups_share_bounds_across_blocks(tmp_path, freq, cadence):
    mesh = MpasMesh(np.array([1, 2]), np.array([True, True]), np.ones(2), np.zeros(2), np.array([1.0, 2.0]))
    grid = np.array([0.0]), np.array([2.0]), np.array([[1]])
    edges = pd.date_range("2000-01-01", "2001-01-01", freq=freq)
    labels = edges[:-1] + (pd.Timedelta(days=14) if freq == "MS" else pd.Timedelta(hours=3))
    blocks = [(part.to_pydatetime(), {"Sensible_Heat": np.ones((len(part), 2))}) for part in (labels[:2], labels[2:])]
    path = tmp_path / "mixed.nc"
    write_fields(path, 2000, mesh, grid, blocks, keep_native=True, tim_res=cadence)
    for group in (None, "native_points", "native_statistics"):
        _check(path, group, labels, edges)
        with open_field_dataset(path, group=group) as prepared:
            meta = FieldMetadata(prepared.Sensible_Heat)
            assert meta.bounds_name == "time_bnds"
            if group != "native_statistics":
                assert meta.geometry == ("unstructured" if group else "rectilinear")


def test_river_leap_february_bounds(tmp_path):
    path = tmp_path / "unitcat.nc"
    edges = pd.date_range("2000-01-01", "2001-01-01", freq="MS")
    xr.Dataset(
        {"f_discharge": (("time", "lat_ucat", "lon_ucat"), np.ones((12, 2, 2)), {"units": "m3/s"})},
        coords={"time": edges[:-1], "lat_ucat": [40, 41], "lon_ucat": [105, 106]},
    ).to_netcdf(path)
    prepare_river([path], 2000, 2000, tmp_path)
    _check(tmp_path / "riverlake_2000.nc", None, edges[:-1] + pd.Timedelta(days=14), edges)
