"""CWRF runs may omit the geographical coordinate arrays in wrfout."""

import numpy as np
import pytest
import xarray as xr

from openbench.cli._check_headers import read_header
from openbench.data.processing import BaseDatasetProcessing
from openbench.data.wrf import with_mass_coordinates


def _snapshot(day=1):
    dims = ("Time", "south_north", "west_east")
    values = np.full((1, 4, 6), day, dtype="f4")
    return xr.Dataset(
        {
            "Times": ("Time", [f"2000-07-{day:02}_00:00:00".encode()]),
            "DT_DIAG_AVG": ("Time", [86400.0], {"units": "s"}),
            "T2M": (dims, values + 280),
            "Q2M": (dims, values / 100),
            "PRAVG": (dims, values / 86400),
            "AT2M": (dims, values + 279),
        },
        attrs=dict(
            MAP_PROJ=1,
            TRUELAT1=30.0,
            TRUELAT2=60.0,
            STAND_LON=110.0,
            CEN_LON=110.0,
            CEN_LAT=35.1778,
            DX=15000.0,
            DY=15000.0,
        ),
    )


def _select(path, name, position="instant"):
    proc = BaseDatasetProcessing.__new__(BaseDatasetProcessing)
    proc.__dict__.update(
        item="Demo",
        sim_source="case",
        case_model="CWRF",
        sim_varname=[name],
        sim_data_type="grid",
        case_time_position=position,
    )
    return proc.select_var(2000, 2000, "Day", path, [name], "sim")


def test_cwrf_lambert_matches_cwps_mass_grid():
    # Four corner cells of the 342 x 462 China domain from CWPS geo_em.d01.nc.
    ds = _snapshot().isel(south_north=slice(2), west_east=slice(2))
    ds.attrs.update(DX=461 * 15000, DY=341 * 15000)
    grid = with_mass_coordinates(ds)
    np.testing.assert_allclose(grid.XLAT, [[8.291496] * 2, [48.154800] * 2], atol=4e-5, rtol=0)
    np.testing.assert_allclose(grid.XLONG, [[82.579285, 137.420715], [58.251465, 161.748535]], atol=4e-5, rtol=0)
    ds.attrs["EARTH_RADIUS"] = 6370000
    assert with_mass_coordinates(ds).XLAT[0, 0].item() == pytest.approx(8.286312)


def test_projection_and_clock_single_and_collection(tmp_path):
    paths = []
    for day in (2, 1):
        path = tmp_path / f"wrfout_d01_2000-07-{day:02}_00.00.00"
        _snapshot(day).to_netcdf(path)
        paths.append(str(path))
        assert read_header(str(path), "quick").coordinate_error is None
        assert read_header(str(path), "deep").grid_key
    field = _select(paths, "T2M")
    assert field.dims == ("time", "south_north", "west_east")
    np.testing.assert_array_equal(field[:, 0, 0], [281.0, 282.0])
    np.testing.assert_array_equal(field.time.dt.day, [1, 2])
    np.testing.assert_allclose(field.XLONG[:, ::-1] + field.XLONG, 220.0, atol=1e-7)
    assert np.all(np.diff(field.XLAT, axis=0) > 0)
    assert field.XLAT[1, 2] < 35.1778 < field.XLAT[2, 2]
    assert "_ob_interval_start" not in field.coords
    rain = _select(paths[-1], "PRAVG", "end")
    assert rain._ob_interval_start.values[0] == np.datetime64("2000-06-30")
    np.testing.assert_allclose(rain * 86400, 1.0)


@pytest.mark.parametrize(
    "bad", [{"DX": 0}, {"MAP_PROJ": 3}, {"CEN_LAT": np.nan}, {"TRUELAT1": -60.0}, {"earth_radius": 6371}]
)
def test_no_guess_when_projection_is_incomplete(tmp_path, bad):
    path = tmp_path / "bad.nc"
    ds = _snapshot()
    ds.attrs.update(bad)
    ds.to_netcdf(path)
    assert "CWRF" in read_header(str(path), "quick").coordinate_error
    with pytest.raises(ValueError, match="CWRF"):
        _select(str(path), "T2M")


def test_native_coordinates_win_and_wrf_without_coordinates_stays_invalid(tmp_path):
    path = tmp_path / "wrf.nc"
    ds = _snapshot()
    ds["XLAT"] = ds.T2M * 0 + 27
    ds["XLONG"] = ds.T2M * 0 + 90
    ds.to_netcdf(path)
    np.testing.assert_array_equal(_select(str(path), "T2M").XLAT, 27)
    ds.drop_vars(["XLAT", "XLONG", "AT2M", "PRAVG", "DT_DIAG_AVG"]).rename(T2M="T2", Q2M="Q2").to_netcdf(path)
    assert "XLAT" in read_header(str(path), "deep").coordinate_error


def test_cwrf_previous_period_crosses_year_even_if_output_cadence_differs(tmp_path):
    from openbench.cli._check_time import positioned_years

    path = tmp_path / "interval.nc"
    ds = _snapshot()
    ds["Times"] = ("Time", [b"2001-01-01_06:00:00"])
    ds.to_netcdf(path)
    for mode in ["quick", "deep"]:
        header = read_header(str(path), mode)
        for variable, position, year in [("PRAVG", "end", 2000), ("T2M", "instant", 2001)]:
            assert positioned_years(
                header,
                path,
                position=position,
                tim_res="6Hour",
                model="CWRF",
                item="",
                native_name=variable,
                years=[2000, 2001],
            ) == (year, year)
    assert _select(str(path), "PRAVG", "end")._ob_interval_start.values[0] == np.datetime64("2000-12-31T06")


def test_cwrf_scan_needs_no_projection_arrays(tmp_path, monkeypatch):
    from openbench.data import wrf
    from openbench.data.sim_scanner import scan_simulation_roots

    _snapshot().to_netcdf(tmp_path / "wrfout_d01_2000-07-01_00.00.00")

    def fail(*args):
        raise AssertionError("Scanning constructed the full Lambert grid")

    monkeypatch.setattr(wrf, "_lambert_centres", fail)
    for mode in [{"quick": True}, {"sample_files": True}, {}]:
        assert scan_simulation_roots([tmp_path], **mode).cases[0].model == "CWRF"
