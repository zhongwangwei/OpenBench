"""Regional grid-cell totals and footprints on either side of a longitude seam."""

import numpy as np
import pytest
import xarray as xr

from openbench.data._processing_grid_regrid import GridRegridMixin, _axis_coverage_fraction, _rectilinear_cell_area


@pytest.mark.parametrize("origin", [-180, 0])
def test_dateline_area_conservation_on_global_grid(origin):
    proc = GridRegridMixin()
    proc.item = "Inundation_Area"
    proc.min_lat, proc.max_lat = -1, 1
    proc.min_lon, proc.max_lon = origin, origin + 360
    proc.compare_grid_res = 1
    data = xr.Dataset(
        {"area": (("lat", "lon"), [[3.0, 1.0], [4.0, 2.0]])},
        coords={"lat": [-0.5, 0.5], "lon": [-179.75, 179.75]},
    )
    unwrapped = data.assign_coords(lon=[180.25, 179.75])
    np.testing.assert_allclose(_rectilinear_cell_area(data), _rectilinear_cell_area(unwrapped))

    result = proc.remap_data(data)
    signed = (result.lon + 180) % 360 - 180
    edge = abs(signed) == 179.5
    np.testing.assert_allclose(result.regrid_coverage_fraction, xr.where(edge, 0.5, 0).broadcast_like(result.area))
    assert result.area.where(~edge).isnull().all()
    np.testing.assert_allclose(result.area.sel(lon=[-179.5 if origin < 0 else 180.5, 179.5]), data.area)
    np.testing.assert_allclose(result.area.sum(), data.area.sum(), rtol=1e-12)


def test_global_source_covers_regional_target_across_greenwich():
    fractions = _axis_coverage_fraction(np.arange(0.5, 360), np.array([0.5, 359.5]), spherical_latitude=False)
    np.testing.assert_allclose(fractions, 1)


def test_basic_interpolation_does_not_cross_uncovered_longitudes():
    data = xr.Dataset(
        {"q": (("lat", "lon"), [[1, 2, 3, 4], [5, 6, 7, 8]])},
        coords={"lat": [-0.5, 0.5], "lon": [-179.5, -178.5, 178.5, 179.5]},
    )
    target = xr.Dataset(coords={"lat": [-0.5, 0.5], "lon": np.arange(-179.5, 180)})
    result = GridRegridMixin().remap_basic_interpolation(data, target)
    assert result.q.count() == 8
    np.testing.assert_allclose(result.q.sel(lon=data.lon), data.q)


def test_basic_interpolation_wraps_global_longitudes_and_uses_polar_means():
    data = xr.Dataset(
        {"q": (("lat", "lon"), [[1.0, 7.0, 3.0, 5.0], [2.0, 8.0, 4.0, 6.0]])},
        coords={"lat": [-60, 60], "lon": [45, 135, 225, 315]},
    )
    target = xr.Dataset(coords={"lat": [-90, -60, 60, 90], "lon": [0, 360]})
    result = GridRegridMixin().remap_basic_interpolation(data, target)
    np.testing.assert_allclose(result.q, [[4, 4], [3, 3], [4, 4], [5, 5]])


@pytest.mark.parametrize("stats", [False, True])
@pytest.mark.parametrize("backend", ["cdo", "xesmf"])
def test_external_backends_receive_aligned_contiguous_longitudes(monkeypatch, stats, backend):
    import subprocess
    import sys

    from openbench.core.statistics.Mod_Statistics import BasicProcessing
    from openbench.data.regrid import xesmf_cache

    proc = BasicProcessing({}) if stats else GridRegridMixin()
    data = xr.Dataset(
        {"q": (("lat", "lon"), [[3.0, 4.0, 1.0, 2.0]] * 2)},
        coords={"lat": [-0.5, 0.5], "lon": [-179.5, -178.5, 178.5, 179.5]},
    )
    target = data.assign_coords(lon=[178.5, 179.5, 180.5, 181.5])

    if backend == "cdo":

        def echo(command, **kwargs):
            xr.load_dataset(command[-2]).to_netcdf(command[-1])

        monkeypatch.setattr(proc, "create_target_grid_file", lambda *args: None)
        monkeypatch.setattr(subprocess, "run", echo)
        result = proc.remap_cdo(data, target)
    else:

        def regridder(module, source, *args, **kwargs):
            np.testing.assert_array_equal(source.lon, target.lon)
            return lambda field: field

        monkeypatch.setitem(sys.modules, "xesmf", object())
        monkeypatch.setattr(xesmf_cache, "cached_regridder", regridder)
        result = proc.remap_xesmf(data, target)
    np.testing.assert_array_equal(result.lon, target.lon)
    np.testing.assert_array_equal(result.q[0], [1, 2, 3, 4])
    np.testing.assert_array_equal(data.lon, [-179.5, -178.5, 178.5, 179.5])
