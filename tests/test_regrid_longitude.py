"""Longitude representation must not change regional coverage."""

import numpy as np
import pytest
import xarray as xr

import openbench.data.regrid  # noqa: F401


@pytest.mark.parametrize("missing", [0.5, 100.5, 179.5, 359.5])
@pytest.mark.parametrize("signed", [False, True])
def test_one_missing_global_column_is_interpolated_only_for_point_values(missing, signed):
    lon = np.arange(0.5, 360)
    # Local linear ramp through the missing column, including at the seam.
    values = (lon - missing + 180) % 360 - 180
    if signed:
        lon = (lon + 180) % 360 - 180
    data = xr.DataArray(values, coords={"lon": lon}).isel(lon=values != 0).sortby("lon", ascending=False)
    target = xr.Dataset(coords={"lon": np.arange(0.5, 360)})
    np.testing.assert_allclose(data.regrid.linear(target), values)
    assert data.regrid.nearest(target).sel(lon=missing).item() == -1


def test_missing_global_column_has_no_cell_area_or_votes():
    lon = np.arange(0.5, 360)
    target = xr.Dataset(coords={"lon": lon})
    data = xr.ones_like(target.lon, dtype=int).isel(lon=lon != 100.5)
    conservative = data.regrid.conservative(target)
    assert conservative.name == "lon"
    assert conservative.sel(lon=100.5).isnull()
    assert data.regrid.most_common(target, [1], fill_value=-1).sel(lon=100.5).item() == -1


@pytest.mark.parametrize("lon", [np.arange(2.5, 360), [0, 90, 180], np.r_[np.arange(1.5, 359), 359.25]])
def test_point_interpolation_does_not_bridge_regional_or_irregular_gaps(lon):
    data = xr.DataArray(np.ones(len(lon)), coords={"lon": lon})
    target = xr.Dataset(coords={"lon": [270 if len(lon) == 3 else 0.5]})
    assert data.regrid.linear(target).isnull().item()


@pytest.mark.parametrize("method", ["linear", "nearest", "conservative"])
@pytest.mark.parametrize("chunked", [False, True])
def test_regional_longitude_does_not_cover_the_globe(method, chunked):
    source = xr.DataArray([1.0, 2.0, 3.0, 4.0], coords={"lon": [178.5, 179.5, -179.5, -178.5]})
    if chunked:
        pytest.importorskip("dask.array")
        source = source.chunk({"lon": 2})
    target = xr.Dataset(coords={"lon": np.arange(179.5, -180, -1)})
    result = getattr(source.regrid, method)(target)
    if chunked:
        assert result.chunks is not None
    expected = np.full(360, np.nan)
    expected[:2], expected[-2:] = [2, 1], [4, 3]
    xr.testing.assert_equal(result.compute(), xr.DataArray(expected, coords=target.coords, dims="lon"))
    away = getattr(source.regrid, method)(xr.Dataset(coords={"lon": [-1, 0, 1]}))
    assert away.isnull().all().compute().item()


@pytest.mark.parametrize("start", [-180, 0])
def test_dateline_mode_uses_the_same_centre_coverage(start):
    data = xr.DataArray(np.arange(1, 9), coords={"longitude": np.arange(179.125, 181, 0.25)})
    target = xr.Dataset(coords={"longitude": np.arange(start, start + 360)})
    result = data.regrid.most_common(target, list(range(1, 9)), fill_value=-1)
    xr.testing.assert_equal(result, xr.where(target.longitude % 360 == 180, 3, -1))


def test_conservative_regional_overlap_at_dateline(monkeypatch):
    from openbench.data.regrid.methods import conservative

    source = xr.DataArray([1.0, 2.0, 3.0, 4.0], coords={"lon": [178.5, 179.5, 180.5, 181.5]})
    target = xr.Dataset(coords={"lon": [-179, 179]})
    monkeypatch.setattr(conservative, "_SPARSE_WEIGHT_ELEMENTS", 1)
    result = source.regrid.conservative(target)
    np.testing.assert_allclose(result.values, [3.5, 1.5])


@pytest.mark.parametrize("sparse", [True, False])
def test_coarse_longitude_cell_can_overlap_both_ends_of_a_region(monkeypatch, sparse):
    from openbench.data.regrid.methods import conservative

    monkeypatch.setattr(conservative, "_SPARSE_WEIGHT_ELEMENTS", 1 if sparse else 10**6)
    # A one-degree hole at 230 E lies inside the four-degree target centred on it.
    lon = np.arange(-129, 230)
    source = xr.DataArray(np.arange(1.0, 360), coords={"lon": lon})
    target = xr.Dataset(coords={"lon": np.arange(2, 360, 4)})
    result = source.regrid.conservative(target)
    assert result.sel(lon=230).item() == pytest.approx(180)


def test_mode_repeats_a_shared_seam_value_at_both_target_endpoints():
    source = xr.DataArray([2, 2, 1, 1], coords={"lon": [178.5, 179.5, 180.5, 181.5]})
    target = xr.Dataset(coords={"lon": [-180, 0, 180]})
    result = source.regrid.most_common(target, [1, 2], fill_value=-1)
    np.testing.assert_array_equal(result, [1, -1, 1])
    away = source.regrid.most_common(xr.Dataset(coords={"lon": [0, 360]}), [1, 2], fill_value=-1)
    np.testing.assert_array_equal(away, [-1, -1])
