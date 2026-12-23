"""Native station allocations use arcminutes, independent of the output frequency."""

import pytest


def test_te_half_cell_offset_is_reported_without_moving_outlets():
    from openbench.data.routing import validate_allocation_axes

    with pytest.raises(ValueError, match=r"latitude.*half a cell.*0\.125"):
        validate_allocation_axes([-90, -89.75], [0, 0.25], "TE-routing")
    with pytest.raises(ValueError, match=r"longitude.*half a cell.*0\.125"):
        validate_allocation_axes([-89.875, -89.625], [0, 0.25], "TE-routing")


@pytest.mark.parametrize("minutes", [1, 3, 5, 6, 15])
def test_station_allocation_and_label_agree_at_exact_and_rounded_spacings(minutes):
    from openbench.data.routing import allocation_label
    from openbench.data.station_matcher import get_resolution_suffix

    degrees = minutes / 60
    for spacing in (degrees, round(degrees, 4)):
        assert get_resolution_suffix(spacing) == f"{minutes:02d}min"
        assert f" · {minutes}′" in allocation_label(f"{spacing:g}°")


@pytest.mark.parametrize("spacing", [None, float("nan"), float("inf"), 0.015, 0.085, 0.5])
def test_unallocated_grid_can_be_previewed_but_not_silently_snapped(spacing):
    from openbench.data.routing import allocation_label
    from openbench.data.station_matcher import get_resolution_suffix

    assert "′" not in allocation_label(str(spacing))
    with pytest.raises(ValueError, match="1, 3, 5, 6, 15 arcminutes"):
        get_resolution_suffix(spacing)


@pytest.mark.parametrize("minutes", [1, 3, 5, 6, 15])
def test_allocation_uses_actual_cell_centers(minutes):
    import numpy as np

    from openbench.data.routing import validate_allocation_axes

    step = minutes / 60
    lat = np.array([90 - (i + 0.5) * step for i in range(3)], dtype="f4")
    lon = np.array([300 + (i + 0.5) * step for i in range(4)], dtype="f4")
    validate_allocation_axes(lat, lon, "run", round(step, 4))
    validate_allocation_axes(lat[::-1], lon[::-1] - 360, "run")
    for y, x in [(lat, lon + step / 2), (lat, lon[[0, 1, 0]]), (lat, lon[::2]), (lat[:, None], lon)]:
        with pytest.raises(ValueError, match="CaMA"):
            validate_allocation_axes(y, x, "run")
    with pytest.raises(ValueError, match="CaMA"):
        validate_allocation_axes(lat, lon, "run", 0.25 if minutes != 15 else 0.1)


@pytest.mark.parametrize("mode", ["quick", "deep"])
def test_check_requires_aligned_centers_only_for_station_allocations(tmp_path, mode):
    import xarray as xr

    from openbench.cli.check import data_file_findings

    path = tmp_path / "case_hist_unitcat_2001.nc"
    ds = xr.Dataset(
        {"f_discharge": (("time", "lat_ucat", "lon_ucat"), [[[1, 2], [3, 4]]])},
        coords={"time": [0], "lat_ucat": [40.375, 40.125], "lon_ucat": [105, 105.25]},
    )
    ds.to_netcdf(path)
    kwargs = dict(
        prefix="case_hist_unitcat_",
        suffix="",
        years=[2001],
        data_groupby="Year",
        candidate_varnames=["f_discharge"],
        standard_varname="Streamflow",
        mode=mode,
    )
    assert not data_file_findings("Simulation", str(tmp_path), **kwargs)[0]
    errors, _ = data_file_findings("Simulation", str(tmp_path), **kwargs, allocation_res=0.25)
    assert any("CaMA" in error and path.name in error for error in errors)
    ds.assign_coords(lon_ucat=[105.125, 105.375]).to_netcdf(path)
    assert not data_file_findings("Simulation", str(tmp_path), **kwargs, allocation_res=0.25)[0]


def test_ordinary_colm_validates_selected_field_before_extraction(tmp_path):
    import xarray as xr

    from tests.test_cama_native import _processor

    path = tmp_path / "test_hist_unitcat_2000-01.nc"
    xr.Dataset(
        {"f_discharge": (("time", "lat_ucat", "lon_ucat"), [[[1, 2], [3, 4]]])},
        coords={
            "time": [0],
            "lat_ucat": [40.375, 40.125],
            "lon_ucat": [105, 105.25],
            "lat": [40.375, 40.125],
            "lon": [105.125, 105.375],
        },
    ).to_netcdf(path)
    proc = _processor(tmp_path, path, "stn")
    proc.flow_model = "CoLM"
    proc.flow_cama_format = None
    proc.sim_varname = ["f_discharge"]
    args = (2000, 2000, "Day", str(path), proc.sim_varname, "sim")
    proc.station_matching_method = "direct"
    assert proc.select_var(*args).size == 4
    proc.station_matching_method = "cama_allocation"
    with pytest.raises(ValueError, match="CaMA"):
        proc.select_var(*args)
