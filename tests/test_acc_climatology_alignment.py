"""ACC must distinguish rounded labels from real sub-cell offsets."""

import numpy as np
import pytest
import xarray as xr

from openbench.core.evaluation import _load_climatology_for_acc


def test_acc_matching_grid_reads_only_requested_days(tmp_path, monkeypatch):
    path = tmp_path / "daily.nc"
    coords = {"dayofyear": np.arange(1, 366), "lat": [10.0, 9.0], "lon": [-1.5, -0.5, 0.5]}
    values = np.arange(365 * 6, dtype=np.float32).reshape(365, 2, 3)
    xr.DataArray(values, coords=coords, dims=tuple(coords), name="obs").to_netcdf(path)
    target = xr.DataArray(
        np.zeros((3, 2, 3)),
        coords={
            "time": np.array(["2020-12-31", "2021-01-01", "2022-01-01"], dtype="datetime64[ns]"),
            "lat": coords["lat"],
            "lon": coords["lon"],
        },
        dims=("time", "lat", "lon"),
    )
    loads = []
    load = xr.DataArray.load

    def track_load(data, *args, **kwargs):
        if data.name == "obs":
            loads.append(data.shape)
        return load(data, *args, **kwargs)

    monkeypatch.setattr(xr.DataArray, "load", track_load)
    actual = _load_climatology_for_acc(str(path), target, "obs")
    xr.testing.assert_equal(actual, target.copy(data=values[[364, 0, 0]]))
    assert loads and all(shape == target.shape for shape in loads)


def test_acc_matching_grid_still_deduplicates_seam(tmp_path):
    path = tmp_path / "seam.nc"
    grid = _field("lon", [0.0, 180.0, 360.0], [1.0, 2.0, 99.0])
    grid.to_netcdf(path)
    aligned = _load_climatology_for_acc(str(path), grid, grid.name)
    np.testing.assert_allclose(aligned.values[0], [1.0, 2.0, 1.0])


def _field(dim, points, values):
    other = "lon" if dim == "lat" else "lat"
    return xr.DataArray(
        np.tile(values, (2, 1)),
        dims=(other, dim),
        coords={other: [0.0, 1.0], dim: points},
        name="Precipitation",
    )


@pytest.mark.parametrize(
    "dim,origin,step,dtype",
    [
        ("lon", -0.003, 0.001, np.float32),
        ("lon", 0.001, 0.001, np.float32),
        ("lon", -0.001, 0.001, np.float32),
        ("lon", 300.0, 1e-5, np.float64),
        ("lat", 50.0, 1e-5, np.float64),
    ],
)
def test_acc_preserves_subcell_offsets_and_regional_bounds(tmp_path, dim, origin, step, dtype):
    points = origin + np.arange(3) * step
    path = tmp_path / "clim.nc"
    _field(dim, points.astype(dtype), [1.0, 2.0, 3.0]).to_netcdf(path)
    target = _field(dim, origin + np.array([-0.1, 0.1, 1.1, 2.1]) * step, np.ones(4))
    aligned = _load_climatology_for_acc(str(path), target, "Precipitation")
    xr.testing.assert_identical(aligned[dim], target[dim])
    np.testing.assert_allclose(aligned.values[0], [np.nan, 1.1, 2.1, np.nan], atol=1e-5)


def test_acc_tracks_original_longitude_precision_after_sorting(tmp_path):
    path = tmp_path / "clim.nc"
    points = np.array([-0.003, -0.002, -0.001, 300.001, 300.002], dtype=np.float32)
    _field("lon", points, [1.0, 2.0, 3.0, 4.0, np.nan]).to_netcdf(path)
    target = _field("lon", [-0.0029, -0.0019, -0.0009, -59.999], np.ones(4))
    aligned = _load_climatology_for_acc(str(path), target, "Precipitation")
    np.testing.assert_allclose(aligned.values[0], [1.1, 2.1, np.nan, 4.0], atol=1e-5)


def test_acc_climatology_promotes_yx_1d_lat_lon_coords(tmp_path):
    path = tmp_path / "clim_yx.nc"
    xr.Dataset(
        {"Precipitation": (("y", "x"), np.array([[1.0, 2.0], [3.0, 4.0]]))},
        coords={"y": [0, 1], "x": [0, 1], "lat": ("y", [10.0, 20.0]), "lon": ("x", [100.0, 110.0])},
    ).to_netcdf(path)
    target = xr.DataArray(
        np.ones((2, 2)),
        dims=("lat", "lon"),
        coords={"lat": [10.0, 20.0], "lon": [100.0, 110.0]},
        name="Precipitation",
    )
    aligned = _load_climatology_for_acc(str(path), target, "Precipitation")
    assert aligned.dims == ("lat", "lon")
    np.testing.assert_allclose(aligned.values, [[1.0, 2.0], [3.0, 4.0]])


def test_acc_single_point_climatology_avoids_runtime_warnings(tmp_path):
    import warnings

    path = tmp_path / "clim_1pt.nc"
    xr.DataArray(
        [[5.0]],
        dims=("lat", "lon"),
        coords={"lat": [10.0], "lon": [100.0]},
        name="Precipitation",
    ).to_netcdf(path)
    target = xr.DataArray(
        np.ones((2, 2)),
        dims=("lat", "lon"),
        coords={"lat": [10.0, 11.0], "lon": [100.0, 101.0]},
        name="Precipitation",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        aligned = _load_climatology_for_acc(str(path), target, "Precipitation")
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    np.testing.assert_allclose(aligned.values, [[5.0, np.nan], [np.nan, np.nan]])


def test_acc_evaluation_grid_preserves_target_float64_coords(tmp_path, monkeypatch):
    import pandas as pd

    from openbench.core.evaluation import Evaluation_grid

    monkeypatch.setattr("openbench.core.evaluation.make_plot_index_grid", lambda _: None)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    lon = 300.0 + np.arange(3) * 1e-5
    grid = xr.DataArray(
        np.tile([1.0, 2.0, 3.0], (2, 1)),
        dims=("lat", "lon"),
        coords={"lat": [0.0, 1.0], "lon": lon},
        name="Precipitation",
    )
    clim_path = tmp_path / "clim.nc"
    grid.to_netcdf(clim_path)
    for kind, val, varname in (("sim", 2.5, "sim"), ("ref", 1.5, "obs")):
        xr.full_like(grid, val).assign_coords(lon=lon + 1e-6).expand_dims(
            time=pd.date_range("2020-01-01", periods=3)
        ).rename(varname).to_netcdf(data_dir / f"Precipitation_{kind}_{kind.title()}_{varname}.nc")
    runner = Evaluation_grid(
        dict(
            casedir=str(tmp_path),
            item="Precipitation",
            sim_source="Sim",
            ref_source="Ref",
            ref_varname="obs",
            sim_varname="sim",
            metrics=["ACC"],
            scores=[],
            num_cores=1,
            climatology_file=str(clim_path),
            compare_tim_res="Day",
            syear=2020,
        ),
        {},
    )
    captured = []
    monkeypatch.setattr(
        runner,
        "_save_metric_array",
        lambda metric, pb_da, *a, **kw: captured.append((pb_da.load(), runner.climatology.load())),
    )
    runner.make_Evaluation()
    actual, clim = captured[0]
    np.testing.assert_allclose(clim.values[0], [1.1, 2.1, np.nan], atol=1e-5)
    np.testing.assert_allclose(actual.values[0], [1.0, -1.0, np.nan], atol=1e-5)


@pytest.mark.parametrize("case", ["same", "mixed", "partial", "arange"])
def test_evaluation_grid_rmse_snaps_equivalent_float_coords(tmp_path, monkeypatch, case):
    import pandas as pd

    from openbench.core.evaluation import Evaluation_grid

    monkeypatch.setattr("openbench.core.evaluation.make_plot_index_grid", lambda _: None)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for kind, offset, varname in (("sim", 1.0, "sim"), ("ref", 0.0, "obs")):
        lon = np.array([100.1, 100.2, 100.3])
        if case == "partial":
            lon[0] = 100.0
        if case in ("mixed", "partial") and kind == "sim":
            lon = lon.astype("float32")
        if case == "arange":
            lon = np.arange(-89.95, 90.0, 0.1)
            if kind == "ref":
                lon = lon.round(2)
        xr.DataArray(
            np.full((3, 2, len(lon)), offset + 1.5),
            dims=("time", "lat", "lon"),
            coords={"lat": [0.0, 1.0], "lon": lon, "time": pd.date_range("2019-01-01", periods=3)},
            name=varname,
        ).to_netcdf(data_dir / f"Precipitation_{kind}_{kind.title()}_{varname}.nc")
    runner = Evaluation_grid(
        dict(
            casedir=str(tmp_path),
            item="Precipitation",
            sim_source="Sim",
            ref_source="Ref",
            ref_varname="obs",
            sim_varname="sim",
            metrics=["RMSE"],
            scores=[],
            num_cores=1,
            compare_tim_res="Day",
            syear=2019,
        ),
        {},
    )
    out = []
    monkeypatch.setattr(runner, "_save_metric_array", lambda metric, pb_da, *a, **kw: out.append(pb_da.load()))
    runner.make_Evaluation()
    assert len(out) == 1
    assert out[0].shape == (2, len(lon))
    np.testing.assert_allclose(out[0].values, 1.0)


@pytest.mark.parametrize("layout", ["cf_dims", "indices_first", "indices_last"])
def test_acc_geographic_labels_take_priority_over_xy(tmp_path, layout):
    target = xr.DataArray([[1, 2], [3, 4]], coords={"lat": [30.0, 40.0], "lon": [100.0, 110.0]}, name="obs")
    if layout == "cf_dims":
        source = target.rename(lat="latitude", lon="longitude").assign_coords(
            y=("latitude", [0, 1]), x=("longitude", [0, 1])
        )
    else:
        source = target.assign_coords(lat=[0, 1], lon=[0, 1])
        indices = dict(y=("lat", [0, 1]), x=("lon", [0, 1]))
        geo = dict(latitude=target.lat.variable, longitude=target.lon.variable)
        source = source.assign_coords({**indices, **geo} if layout == "indices_first" else {**geo, **indices})
    path = tmp_path / "clim.nc"
    source.to_netcdf(path)
    aligned = _load_climatology_for_acc(path, target, "obs")
    xr.testing.assert_equal(aligned.reset_coords(drop=True), target)


@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("curvilinear", [False, True])
def test_acc_uses_geographic_mesh_over_cropped_indices(tmp_path, projected, curvilinear):
    dims = ("latitude", "longitude") if projected else ("south_north", "west_east")
    target = xr.DataArray([[1, 2], [3, 4]], coords={"lat": [30, 31], "lon": [100, 101]}, name="obs")
    source = xr.DataArray(target.values, dims=dims, coords={dims[0]: [10, 11], dims[1]: [20, 21]}, name="obs")
    if projected:
        source[dims[0]].attrs["standard_name"] = "projection_y_coordinate"
        source[dims[1]].attrs["standard_name"] = "projection_x_coordinate"
    lat, lon = np.meshgrid(target.lat, target.lon, indexing="ij")
    if curvilinear:
        lat[0, 1] += 1
    path = tmp_path / "clim.nc"
    source.assign_coords(XLAT=(dims, lat), XLONG=(dims, lon)).to_netcdf(path)
    if curvilinear:
        with pytest.raises(ValueError, match="curvilinear"):
            _load_climatology_for_acc(path, target, "obs")
    else:
        xr.testing.assert_equal(_load_climatology_for_acc(path, target, "obs"), target)


def test_acc_rejects_shared_geographic_axis_before_swapping_dimensions(tmp_path):
    path = tmp_path / "clim.nc"
    xr.DataArray(
        [[1.0, 2.0]],
        dims=("time", "nCells"),
        coords={"lat": ("nCells", [30.0, 31.0]), "lon": ("nCells", [100.0, 101.0])},
        name="obs",
    ).to_netcdf(path)
    target = xr.DataArray([[1, 2], [3, 4]], coords={"lat": [-40, 80], "lon": [100, 101]})
    with pytest.raises(ValueError, match="rectilinear"):
        _load_climatology_for_acc(path, target, "obs")
