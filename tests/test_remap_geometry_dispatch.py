"""Reject unusable horizontal axes before invoking a remapping backend."""

import numpy as np
import pytest
import xarray as xr

from openbench.data._processing_grid_regrid import GridRegridMixin


@pytest.mark.parametrize(
    "lat_dims,lon_dims",
    [
        (("site",), ("site",)),
        (("_station_point",), ("_station_point",)),
        (("unclassified",), ("unclassified",)),
        (("y",), ("y", "x")),
        (("y", "x"), ("x", "y")),
        (("time", "nCells"), ("time", "nCells")),
        (("time", "y"), ("x",)),
    ],
)
def test_invalid_geometry_cannot_reach_backend(lat_dims, lon_dims):
    proc = GridRegridMixin()
    proc.create_target_grid = lambda: xr.Dataset(coords={"lat": [0.0], "lon": [0.0]})
    proc.regrid_backend = "xesmf_conservative"
    proc.remap_xesmf = lambda *_: pytest.fail("invalid coordinates reached the regridder")
    source = xr.Dataset(
        coords={
            "lat": (lat_dims, np.zeros((2,) * len(lat_dims))),
            "lon": (lon_dims, np.zeros((2,) * len(lon_dims))),
        }
    )
    with pytest.raises(ValueError, match="station|fixed|unsupported"):
        proc.remap_data(source)


def test_paired_target_does_not_match_rectilinear_source():
    source = xr.Dataset(coords={"lat": [1.0, 2.0], "lon": [3.0, 4.0]})
    paired = xr.Dataset(coords={"lat": ("site", [1.0, 2.0]), "lon": ("site", [3.0, 4.0])})
    assert not GridRegridMixin._grids_match(source, paired)
