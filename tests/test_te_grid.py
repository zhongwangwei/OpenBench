"""JAXA YEE2 exports label the southwest corner of each grid cell."""

import numpy as np
import pytest
import xarray as xr

from tests.test_cama_native import _processor


def _export(path, step, *, centered=False, field="outflw"):
    offset = step / 2 if centered else 0
    lat = np.arange(-90, 90, step, dtype="f4") + offset
    lon = np.arange(0, 360, step, dtype="f4") + offset
    values = np.zeros((1, lat.size, lon.size), dtype="f4")
    values[0, 2, 3] = 19
    ds = xr.Dataset(
        {field: (("time", "lat", "lon"), values)},
        coords={"time": [np.datetime64("2000-01-01", "ns")], "lat": lat, "lon": lon},
        attrs={"id": path.name, "grid_interval": str(step)},
    )
    ds.lat.attrs["units"] = "degrees_north"
    ds.to_netcdf(path)
    return ds


@pytest.mark.parametrize("step,field", [(0.25, "outflw"), (0.5, "SENS")])
@pytest.mark.parametrize("centered", [False, True])
def test_native_te_centres_preserve_data_and_do_not_shift_twice(tmp_path, step, field, centered):
    path = tmp_path / f"YEE2_JRA-55_{field}_M2000_GLB{int(step * 100):03d}.nc"
    source = _export(path, step, centered=centered, field=field)
    proc = _processor(tmp_path, path, "grid")
    proc.flow_model = "TE"
    proc.flow_cama_format = None
    out = proc.select_var(2000, 2000, "Month", str(path), [field], "sim")
    assert out.lat[0] == -90 + step / 2
    assert out.lon[0] == step / 2
    assert out.lat.attrs["units"] == "degrees_north"
    np.testing.assert_array_equal(out.values, source[field].values)
    with xr.open_dataset(path) as original:
        xr.testing.assert_identical(source, original)


@pytest.mark.parametrize("centered", [False, True])
def test_te_rejects_generic_cama_outlets_even_when_grid_matches(tmp_path, centered):
    from openbench.cli.check import data_file_findings

    path = tmp_path / "YEE2_JRA-55_outflw_M2000_GLB025.nc"
    _export(path, 0.25, centered=centered)
    kwargs = dict(
        prefix="YEE2_JRA-55_outflw_M",
        suffix="_GLB025",
        years=[2000],
        data_groupby="Year",
        candidate_varnames=["outflw"],
        standard_varname="Streamflow",
    )
    for mode in ("quick", "deep"):
        errors, warnings = data_file_findings("Simulation", str(tmp_path), mode=mode, **kwargs)
        assert not errors and not any("TE-Global" in w for w in warnings)
        errors, warnings = data_file_findings("Simulation", str(tmp_path), mode=mode, allocation_res=0.25, **kwargs)
        assert any("TE-Global" in e and "station_mapping" in e and "outlet" in e for e in errors)
        wrong, _ = data_file_findings("Simulation", str(tmp_path), mode=mode, allocation_res=0.1, **kwargs)
        assert any("CaMA" in message for message in wrong)
    proc = _processor(tmp_path, path, "stn")
    proc.flow_model = "TE"
    proc.flow_cama_format = None
    proc.station_matching_method = "cama_allocation"
    with pytest.raises(ValueError, match="TE-Global.*station_mapping"):
        proc.select_var(2000, 2000, "Month", str(path), ["outflw"], "sim")
    proc.sim_grid_res = 0.1
    with pytest.raises(ValueError, match="CaMA"):
        proc.select_var(2000, 2000, "Month", str(path), ["outflw"], "sim")


def test_te_normalization_requires_both_complete_corner_axes_and_product_metadata(tmp_path):
    from openbench.data.coordinates import te_cell_centers

    path = tmp_path / "YEE2_JRA-55_SENS_M2000_GLB050.nc"
    ds = _export(path, 0.5, field="SENS")
    for other in (
        ds.assign_attrs(id="other.nc"),
        ds.assign_attrs(grid_interval="0.25"),
        ds.isel(lat=slice(0, 10)),
        ds.assign_coords(lon=ds.lon + 0.25),
        ds.isel(lon=slice(None, None, -1)),
    ):
        assert te_cell_centers(other) is other


def test_te_outlet_table_uses_paired_centres_before_combining_files(tmp_path):
    from openbench.cli.check import data_file_findings
    from openbench.config.loader import _validated_variables_mapping
    from openbench.data.native_ids import read_mapping, select_targets

    table = tmp_path / "outlets.csv"
    table.write_text("reference,ID,outlet_lon,outlet_lat\nR,001,0.875,-89.375\nR,002,-0.125,-89.875\n")
    spec = {"file": str(table)}
    _validated_variables_mapping({"Streamflow": {"station_mapping": spec}}, "simulation.run.variables")
    mapping = read_mapping(spec, ["R"])
    ids = mapping["by_reference"]["R"]
    paths = []
    for year in (2000, 2001):
        path = tmp_path / f"YEE2_JRA-55_outflw_M{year}_GLB025.nc"
        ds = _export(path, 0.25, centered=year == 2001)
        ds = ds.assign_coords(time=[np.datetime64(f"{year}-01-01", "ns")])
        ds["outflw"][0, 0, -1] = 23
        if year == 2001:
            ds = ds.isel(lat=slice(None, None, -1))
        ds["outflw"] = ds.outflw.expand_dims(zdepth=[1], axis=1)
        ds.to_netcdf(path)
        paths.append(str(path))
    for mode in ("quick", "deep"):

        def errors(labels):
            result = data_file_findings(
                "Simulation",
                str(tmp_path),
                mode=mode,
                allocation_res=(None, tuple(labels)),
                prefix="YEE2_JRA-55_outflw_M",
                suffix="_GLB025",
                years=[2000, 2001],
                data_groupby="Year",
                candidate_varnames=["outflw"],
                standard_varname="Streamflow",
            )
            assert not any("TE-Global" in warning for warning in result[1])
            return result[0]

        assert not errors(ids.values())
        assert any("centre" in err for err in errors(["0.75,-89.5"]))
    proc = _processor(tmp_path, path, "stn")
    proc.flow_model = "TE"
    proc.flow_cama_format = None
    proc.station_matching_method = "native_id"
    proc.native_station_ids = {"id_var": None, "ids": ids}
    out = proc.select_var(2000, 2001, "Month", paths, ["outflw"], "sim")
    assert out.sizes == {"time": 2, "_ob_target": 2}
    np.testing.assert_array_equal(out.sel(_ob_target=ids["001"]), [19, 19])
    np.testing.assert_array_equal(out.sel(_ob_target=ids["002"]), [23, 23])
    with pytest.raises(ValueError, match="centre"):
        select_targets(ds, "outflw", {"id_var": None, "ids": {"s": "0.75,-89.5"}})


@pytest.mark.parametrize("coords", ["0,nan", "181,91", "400,20", "0,unknown"])
def test_invalid_outlet_coordinates_do_not_select_a_cell(tmp_path, coords):
    from openbench.data.native_ids import read_mapping

    table = tmp_path / "outlets.csv"
    table.write_text(f"reference,ID,outlet_lon,outlet_lat\nR,001,{coords}\n")
    with pytest.raises(ValueError, match="outlet coordinates"):
        read_mapping({"file": str(table)}, ["R"])


def test_outlet_grid_requires_unique_geographic_axes_and_keeps_time_bounds():
    from openbench.data.native_ids import select_targets

    ds = xr.Dataset(
        {"q": (("time", "lat", "lon"), [[[1.0, np.nan]]]), "time_bnds": (("time", "bnds"), [[0, 1]])},
        coords={"lat": [0.25], "lon": [0.0, 0.5], "time": [1]},
    )
    ds.time.attrs["bounds"] = "time_bnds"
    mapping = {"id_var": None, "ids": {"A": "0.0,0.25"}}
    out = select_targets(ds, "q", mapping)
    xr.testing.assert_identical(out.time_bnds, ds.time_bnds)
    with pytest.raises(ValueError, match="centre"):
        select_targets(ds.assign_coords(lon=[0, 360]), "q", mapping)
    with pytest.raises(ValueError, match="rectilinear"):
        select_targets(ds.rename(lon="x", lat="y"), "q", mapping)
    with pytest.raises(ValueError, match="angular"):
        select_targets(ds.assign_coords(lon=ds.lon.assign_attrs(units="m")), "q", mapping)
    with pytest.raises(ValueError, match="rectilinear"):
        select_targets(ds.expand_dims(layer=[1, 2]), "q", mapping)


def test_te_allocation_cannot_hide_behind_first_file_attributes(tmp_path):
    first = tmp_path / "other.nc"
    _export(first, 0.25, centered=True)
    second = tmp_path / "renamed.nc"
    ds = _export(second, 0.25, centered=True)
    ds.attrs["id"] = "YEE2_JRA-55_outflw_M2001_GLB025.nc"
    ds.assign_coords(time=[np.datetime64("2001-01-01", "ns")]).to_netcdf(second)
    proc = _processor(tmp_path, first, "stn")
    proc.flow_model = "TE"
    proc.flow_cama_format = None
    proc.station_matching_method = "cama_allocation"
    with pytest.raises(ValueError, match="TE-Global.*station_mapping"):
        proc.select_var(2000, 2001, "Month", [str(first), str(second)], ["outflw"], "sim")


def test_te_annual_offsets_are_decoded_per_file_before_concatenation(tmp_path):
    from openbench.data._processing_selection import open_field_dataset

    paths = []
    for year in (2004, 2005):
        path = tmp_path / f"YEE2_JRA-55_outflw_M{year}_GLB025.nc"
        clock = ("time", np.arange(0, 36, 3), {"units": f"calendar months since {year}-01-01 00:00:00 ; "})
        ds = xr.Dataset({"outflw": ("time", np.arange(12) + year)}, coords={"time": clock})
        ds.to_netcdf(path)
        paths.append(str(path))
    with open_field_dataset(paths) as result:
        np.testing.assert_array_equal(result.time.values, np.arange("2004-01", "2006-01", dtype="datetime64[M]"))
        np.testing.assert_array_equal(result.outflw.values, np.r_[2004:2016, 2005:2017])
