"""Keep native geography through grid and station processing."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data.coordinates import COORDINATE_MAP_WITH_VERTICAL, grid_geometry
from openbench.data.processing import DatasetProcessing


def processor(**kwargs):
    obj = object.__new__(DatasetProcessing)
    obj.__dict__.update(
        coordinate_map=COORDINATE_MAP_WITH_VERTICAL,
        compare_grid_res=0.5,
        min_lat=10,
        max_lat=12,
        min_lon=100,
        max_lon=102,
        item="Surface_Air_Temperature",
        **kwargs,
    )
    return obj


def field(curved=True):
    dims = ("time", "south_north", "west_east")
    iy, ix = np.indices((3, 3))
    y = 10 + iy + (0.12 * ix if curved else 0)
    x = 100 + ix + (0.1 * iy if curved else 0)
    return xr.DataArray(
        np.stack([x + y, x + y + 1]),
        name="T2",
        dims=dims,
        coords={
            "time": pd.date_range("2001-01-01", periods=2),
            "XLAT": (dims, np.stack([y, y])),
            "XLONG": (dims, np.stack([x, x])),
            "south_north": [1000, 2000, 3000],
            "west_east": [4000, 5000, 6000],
        },
    )


def test_dimension_geometry_distinguishes_cells_sites_and_axes():
    assert grid_geometry(("Time", "y", "x"), ("Time", "y", "x")) == "curvilinear"
    assert grid_geometry(("y",), ("x",)) == "rectilinear"
    assert grid_geometry(("nCells",), ("nCells",)) == "unstructured"
    assert grid_geometry(("site",), ("site",)) == "station"
    assert grid_geometry(("y", "x"), ("x",)) == "unknown"


def test_separable_grid_uses_geography_not_projection_indices():
    data = processor().check_coordinate(field(False))
    assert data.dims == ("time", "lat", "lon")
    np.testing.assert_array_equal(data.lat, [10, 11, 12])
    np.testing.assert_array_equal(data.lon, [100, 101, 102])


def test_curved_grid_preserves_pairing_and_refuses_moving_domain():
    proc = processor()
    raw = field()
    data = proc.check_coordinate(raw.chunk({"time": 1}))
    assert data.lat.dims == data.lon.dims == data.dims[1:]
    np.testing.assert_array_equal(data.lat, raw.XLAT[0])
    xr.testing.assert_identical(proc.check_coordinate(data), data)
    raw.XLAT.values[1, 1, 1] += 1
    with pytest.raises(ValueError, match="moving|Moving"):
        proc.check_coordinate(raw)


def test_curved_station_selects_native_center_without_global_remap():
    table = pd.DataFrame({"ID": ["a", "b", "c"], "ref_lat": [11.12, np.nan, 48], "ref_lon": [101.1, 105, 108]})
    proc = processor(station_list=table)
    data = proc.check_coordinate(field()).to_dataset()
    points, axes = proc._subset_grid_for_station_extraction(data, "sim")
    assert axes == ("lat", "lon")
    assert points._station_point.values.tolist() == [0]
    np.testing.assert_allclose(points.T2[:, 0], [112.22, 113.22])
    point = points.isel(_station_point=0).expand_dims(list(axes), axis=[-2, -1])
    result = proc.extract_single_station_data(point, table.iloc[0], "sim")
    assert result.lat.item() == pytest.approx(11.12)
    assert result.lon.item() == pytest.approx(101.1)


def test_curved_linear_remap_goes_directly_to_target():
    proc = processor(regrid_backend="basic_interpolation")
    data = proc.check_coordinate(field()).to_dataset()
    out = proc.remap_data(data)
    expected = proc.create_target_grid()
    assert out.T2.dims == ("time", "lat", "lon")
    np.testing.assert_array_equal(out.lat, expected.lat)
    np.testing.assert_array_equal(out.lon, expected.lon)
    np.testing.assert_allclose(out.T2[0], (expected.lat + expected.lon))


@pytest.mark.parametrize("name", ["T2", None])
def test_curved_grid_remaps_dataarray_like_dataset(name):
    proc = processor(regrid_backend="basic_interpolation")
    data = proc.check_coordinate(field())
    expected = proc.remap_data(data.to_dataset()).T2.rename(name)
    result = proc.remap_data(data.rename(name))
    xr.testing.assert_allclose(result, expected)
    assert result.name == name
    assert result.attrs["openbench_regrid_backend"] == "basic_interpolation"


@pytest.mark.parametrize("use_xesmf", [True, False])
def test_statistics_curved_dataarray_preserves_field(tmp_path, monkeypatch, use_xesmf):
    from openbench.core.statistics.Mod_Statistics import StatisticsProcessing
    from openbench.data.regrid import regrid_wgs84

    calls = []

    def regrid(ds, resolution, *, cache_dir):
        if not use_xesmf:
            raise ImportError("xESMF unavailable")
        result = regrid_wgs84.convert_to_wgs84_scipy(ds, resolution)
        calls.append(ds)
        return result

    monkeypatch.setattr(regrid_wgs84, "convert_to_wgs84_xesmf", regrid)
    proc = StatisticsProcessing({"general": {"compare_grid_res": 0.5}}, {"general": {}}, tmp_path)
    data = field().assign_attrs(units="K")
    result = proc.preprocess_grid_data(data)
    assert len(calls) == int(use_xesmf)
    assert result.name == data.name and result.attrs["units"] == "K"
    assert result.dims == ("time", "lat", "lon")
    xr.testing.assert_identical(result.time, data.time)
    np.testing.assert_allclose(result.sel(lat=11, lon=101), [112, 113])


def test_statistics_xesmf_receives_curved_source_and_final_target(tmp_path, monkeypatch):
    from openbench.core.statistics.Mod_Statistics import StatisticsProcessing

    general = dict(min_lon=100, max_lon=102, min_lat=10, max_lat=12, compare_grid_res=0.5, compare_tim_res="Day")
    proc = StatisticsProcessing({"general": general}, {"general": {}}, tmp_path)
    calls = []

    def regrid(source, target):
        calls.append((source.lat.ndim, source.lon.ndim, target))
        return (target.lat + target.lon).expand_dims(time=source.time)

    monkeypatch.setattr(proc, "remap_xesmf", regrid)
    proc.remap_data([field()])
    ((lat_ndim, lon_ndim, target),) = calls
    assert lat_ndim == lon_ndim == 2
    xr.testing.assert_identical(target, proc.create_target_grid())


@pytest.mark.parametrize("as_array", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_statistics_curved_remap_keeps_all_covered_edge_cells(tmp_path, monkeypatch, as_array, chunked):
    import sys

    from openbench.core.statistics.Mod_Statistics import StatisticsProcessing

    monkeypatch.setitem(sys.modules, "xesmf", None)
    general = dict(min_lon=100, max_lon=102, min_lat=10, max_lat=12, compare_grid_res=0.5, compare_tim_res="Day")
    proc = StatisticsProcessing({"general": general}, {"general": {}}, tmp_path)
    data = field().assign_attrs(units="K")
    if chunked:
        pytest.importorskip("dask.array")
        data = data.chunk({"time": 1, "south_north": 2})
    (result,) = proc.remap_data([data if as_array else data.to_dataset()])
    assert isinstance(result, xr.DataArray if as_array else xr.Dataset)
    field_out = result if as_array else result.T2
    target = proc.create_target_grid()
    assert field_out.name == "T2" and field_out.attrs["units"] == "K"
    np.testing.assert_array_equal(field_out.lat, target.lat)
    np.testing.assert_array_equal(field_out.lon, target.lon)
    np.testing.assert_allclose(field_out, np.stack([target.lat + target.lon, target.lat + target.lon + 1]))


@pytest.mark.parametrize(("resolution", "size"), [(0.1, 10), (0.2, 5)])
def test_statistics_mixed_grids_keep_exact_spatial_alignment(tmp_path, monkeypatch, resolution, size):
    from openbench.core.statistics.Mod_Statistics import StatisticsProcessing

    general = dict(
        min_lon=100.5, max_lon=101.5, min_lat=10.5, max_lat=11.5, compare_grid_res=resolution, compare_tim_res="Day"
    )
    proc = StatisticsProcessing({"general": general}, {"general": {}}, tmp_path)

    def unavailable(*args):
        raise ImportError("optional backend unavailable")

    monkeypatch.setattr(proc, "remap_xesmf", unavailable)
    monkeypatch.setattr(proc, "remap_cdo", unavailable)
    curved, regular = proc.remap_data([field(), field(False)])
    result = proc.stat_correlation(curved, regular).Correlation
    assert result.shape == (size, size)
    np.testing.assert_allclose(result, 1, atol=1e-6)
    for name in ("lat", "lon"):
        np.testing.assert_array_equal(curved[name], regular[name])
    assert curved.dtype == regular.dtype == np.float32


def test_curve_fallback_is_named_and_does_not_fill_holes(caplog):
    proc = processor()
    data = proc.check_coordinate(field()).to_dataset()
    data.T2.values[0] = np.nan
    out = proc.remap_data(data.chunk({"time": 1})).compute()
    assert out.attrs["openbench_regrid_backend"] == "basic_interpolation"
    assert "non-conservative" in caplog.text
    assert out.T2[0].isnull().all() and out.T2[1].notnull().all()
    proc.item = "Inundation_Area"
    with pytest.raises(ValueError, match="cell areas"):
        proc.remap_data(data)


def test_native_grid_station_path_rejects_routing_and_handles_no_matches():
    proc = processor(station_list=pd.DataFrame({"ID": ["outside"], "ref_lat": [50], "ref_lon": [0]}))
    data = proc.check_coordinate(field()).to_dataset()
    subset, axes = proc._subset_grid_for_station_extraction(data, "sim")
    assert axes is None and not subset.data_vars
    from openbench.data.station_missing import StationDataUnavailable

    with pytest.raises(StationDataUnavailable, match="tolerance"):
        proc.extract_single_station_data(subset, proc.station_list.iloc[0], "sim")
    proc.station_matching_method = "cama_allocation"
    with pytest.raises(ValueError, match="allocation"):
        proc._subset_grid_for_station_extraction(data, "sim")


def cell_field():
    return xr.Dataset(
        {"T_2M": (("time", "ncells"), [[1.0, 2.0, np.nan, 4.0], [5.0, 6.0, 7.0, 8.0]])},
        coords={
            "time": pd.date_range("2001-01-01", periods=2),
            "clat": ("ncells", np.deg2rad([10.25, 11.25, 10.25, 11.25]), {"units": "radian"}),
            "clon": ("ncells", np.deg2rad([100.25, 101.25, 101.25, 100.25]), {"units": "radian"}),
        },
    )


def test_cell_station_lookup_uses_paired_coordinates_and_preserves_missing_data():
    table = pd.DataFrame({"ID": ["a", "b", "c"], "ref_lat": [11.25, np.nan, 10.25], "ref_lon": [101.25, 100, 101.25]})
    proc = processor(station_list=table)
    for order in ([0, 1, 2, 3], [3, 2, 1, 0]):
        data = proc.check_coordinate(cell_field().isel(ncells=order))
        xr.testing.assert_identical(proc.check_coordinate(data), data)
        points, axes = proc._subset_grid_for_station_extraction(data, "sim")
        assert axes == ("lat", "lon")
        assert points._station_point.values.tolist() == [0, 2]
        np.testing.assert_allclose(points.T_2M, [[2, np.nan], [6, 7]])
    proc.item = "Streamflow"
    with pytest.raises(ValueError, match="outlet"):
        proc._subset_grid_for_station_extraction(data, "sim")
    proc.station_matching_method = "cama_allocation"
    with pytest.raises(ValueError, match="allocation"):
        proc._subset_grid_for_station_extraction(data, "sim")


def test_cell_grid_remap_uses_nearest_with_mask_and_refuses_totals():
    proc = processor()
    data = proc.check_coordinate(cell_field())
    out = proc.remap_data(data)
    assert out.T_2M.dims == ("time", "lat", "lon")
    assert out.attrs["openbench_regrid_backend"] == "nearest_cell"
    np.testing.assert_allclose(out.T_2M[:, 0, 2], [np.nan, 7])
    np.testing.assert_allclose(out.T_2M[:, 2, 0], [4, 8])
    proc.item = "Inundation_Area"
    with pytest.raises(ValueError, match="totals"):
        proc.remap_data(data)


def test_cell_coordinates_must_keep_their_order_and_declare_units():
    raw = cell_field()
    steady = raw.assign_coords(clat=raw.clat.expand_dims(time=raw.time))
    xr.testing.assert_identical(processor().check_coordinate(steady), processor().check_coordinate(raw))
    moved = steady.copy(deep=True)
    moved.clat.values[1, 0] += 0.1
    with pytest.raises(ValueError, match="Moving"):
        processor().check_coordinate(moved)
    raw.clon.attrs.clear()
    with pytest.raises(ValueError, match="units"):
        processor().check_coordinate(raw)


def test_cell_station_snap_is_independent_of_comparison_resolution(tmp_path):
    table = pd.DataFrame({"ID": ["a"], "ref_lat": [11.15], "ref_lon": [101.25]})
    proc = processor(station_list=table, num_cores=1)
    proc.compare_grid_res = 0.01
    path = tmp_path / "native.nc"
    proc.check_coordinate(cell_field()).to_netcdf(path)
    proc.get_output_filename = lambda _: str(path)
    saved = []
    proc._save_station_point = lambda point, *_: saved.append(point.T_2M.values.ravel())
    proc._skip_station_point = lambda *args: pytest.fail(str(args[-1]))
    proc.extract_station_data({"datasource": "sim"}, source_files=[str(path)])
    np.testing.assert_allclose(saved, [[2, 6]])
    proc.station_snap_tolerance = 0.01
    points, _ = proc._subset_grid_for_station_extraction(proc.check_coordinate(cell_field()), "sim")
    assert not points.data_vars


@pytest.mark.parametrize("split", [False, True])
def test_native_cell_mask_and_ids_survive_field_selection(tmp_path, split):
    table = pd.DataFrame({"ID": ["masked", "keep"], "ref_lat": [11.25, 10.25], "ref_lon": [101.25, 101.25]})
    proc = processor(station_list=table, sim_source="run", run_model="ICON", sim_data_type="grid", sim_varname=["T_2M"])
    raw = cell_field().reset_coords(["clat", "clon"])
    raw["valid"] = ("ncells", [1, 0, 1, 1])
    raw["cellID"] = ("ncells", [8, 7, 6, 5])
    paths = []
    for i, part in enumerate([raw.isel(time=[0]), raw.isel(time=[1])] if split else [raw]):
        path = tmp_path / f"field{i}.nc"
        part.to_netcdf(path)
        paths.append(str(path))
    selected = proc.select_var(2001, 2001, "Day", paths if split else paths[0], ["T_2M"], "sim")
    data = proc.check_coordinate(selected).to_dataset()
    points, _ = proc._subset_grid_for_station_extraction(data, "sim")
    np.testing.assert_array_equal(points._station_point, [1])
    assert points.cellID.item() == 6
    np.testing.assert_allclose(points.T_2M[:, 0], [np.nan, 7])
    out = proc.remap_data(data)
    assert out.T_2M[:, 2, 2].isnull().all()
    assert out.T_2M[1, 0, 2].item() == 7
    assert "valid" not in out and "cellID" not in out


def test_invalid_cell_mask_cannot_be_used_as_truth_values():
    proc = processor(station_list=pd.DataFrame({"ref_lat": [10.25], "ref_lon": [100.25]}))
    data = proc.check_coordinate(cell_field().assign_coords(valid=("ncells", [2, 1, 1, 1])))
    with pytest.raises(ValueError, match="valid mask"):
        proc._subset_grid_for_station_extraction(data, "sim")
    with pytest.raises(ValueError, match="valid mask"):
        proc.remap_data(data)


@pytest.mark.parametrize("change", ["mask", "missing", "id"])
def test_cell_metadata_cannot_change_between_time_slices(tmp_path, change):
    proc = processor(sim_source="run", run_model="ICON", sim_data_type="grid", sim_varname=["T_2M"])
    paths = []
    for i in range(2):
        part = cell_field().isel(time=[i])
        if not (i and change == "missing"):
            part["valid"] = ("ncells", [1, int(i and change == "mask"), 1, 1])
        part["cellID"] = ("ncells", [1, 2, 3, 5 if i and change == "id" else 4])
        path = tmp_path / f"part{i}.nc"
        part.to_netcdf(path)
        paths.append(str(path))
    with pytest.raises(ValueError, match="cell (valid|cellID|metadata)"):
        proc.check_coordinate(proc.select_var(2001, 2001, "Day", paths, ["T_2M"], "sim"))


def test_station_extraction_rejects_time_dependent_cell_mask(tmp_path):
    proc = processor(station_list=pd.DataFrame({"ID": ["a"], "ref_lat": [11.25], "ref_lon": [101.25]}), num_cores=1)
    proc.get_output_filename = lambda _: str(tmp_path / "unused.nc")
    paths = []
    for i in range(2):
        part = proc.check_coordinate(cell_field().isel(time=[i])).assign_coords(valid=("ncells", [1, i, 1, 1]))
        path = tmp_path / f"year{i}.nc"
        part.to_netcdf(path)
        paths.append(str(path))
    with pytest.raises(ValueError, match="cell valid"):
        proc.extract_station_data({"datasource": "sim"}, source_files=paths)


@pytest.mark.parametrize(
    "lat_name,lon_name",
    [("lat", "longitude"), ("latitude", "lon"), ("XLAT", "XLONG")],
)
def test_separable_2d_grid_drops_mixed_and_stale_coords(lat_name, lon_name):
    iy, ix = np.indices((3, 3))
    lat_vals = 10.0 + iy
    lon_vals = 100.0 + ix
    data = xr.DataArray(
        np.ones((2, 3, 3)),
        name="T2",
        dims=("time", "y", "x"),
        coords={
            "time": pd.date_range("2001-01-01", periods=2),
            lat_name: (("y", "x"), lat_vals),
            lon_name: (("y", "x"), lon_vals),
        },
    )
    out = processor().check_coordinate(data)
    assert out.dims == ("time", "lat", "lon")
    assert {"time", "lat", "lon"} <= set(out.coords)
    assert out["lat"].dims == ("lat",)
    assert out["lon"].dims == ("lon",)
    np.testing.assert_array_equal(out.lat, [10.0, 11.0, 12.0])
    np.testing.assert_array_equal(out.lon, [100.0, 101.0, 102.0])


def test_unstructured_nearest_remap_preserves_nonspatial_time_bnds():
    raw = cell_field()
    raw["time_bnds"] = (("time", "nv"), [[0.0, 1.0], [1.0, 2.0]])
    data = processor().check_coordinate(raw)
    out = processor().remap_data(data)
    assert out["T_2M"].dims == ("time", "lat", "lon")
    assert out["time_bnds"].dims == ("time", "nv")
    np.testing.assert_array_equal(out["time_bnds"].values, [[0.0, 1.0], [1.0, 2.0]])


def test_unstructured_nearest_remap_drops_source_mesh_coords():
    raw = cell_field().assign_coords(
        areaCell=("ncells", np.array([1.0, 2.0, 3.0, 4.0])),
        xCell=("ncells", np.array([10.0, 20.0, 30.0, 40.0])),
    )
    raw["time_bnds"] = (("time", "nv"), [[0.0, 1.0], [1.0, 2.0]])
    data = processor().check_coordinate(raw)
    out = processor().remap_data(data)
    assert "ncells" not in out.dims
    assert "areaCell" not in out.coords
    assert "xCell" not in out.coords
    assert out["T_2M"].dims == ("time", "lat", "lon")
    assert out["time_bnds"].dims == ("time", "nv")

    da_out = processor().remap_data(data["T_2M"])
    assert "ncells" not in da_out.dims
    assert "areaCell" not in da_out.coords
    assert "xCell" not in da_out.coords
    assert da_out.dims == ("time", "lat", "lon")
