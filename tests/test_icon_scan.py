"""Native ICON centres are paired by cell, with no axis spacing."""

import netCDF4
import pytest

from openbench.data.sim_scanner import scan_simulation_roots


def write_cells(path, dim, source):
    with netCDF4.Dataset(path, "w") as ds:
        ds.source = source
        ds.createDimension("time", 4)
        ds.createDimension(dim, 3)
        time = ds.createVariable("time", "i4", ("time",))
        time.units = "hours since 2026-12-21"
        time[:] = [0, 1, 2, 3]
        ds.createVariable("clat", "f4", (dim,))[:] = [50, 51, 52]
        ds.createVariable("clon", "f4", (dim,))[:] = [10, 11, 12]
        ds["clat"].units = "degrees_north"
        ds["clon"].units = "degrees_east"
        ds.createVariable("T_2M", "f4", ("time", dim))[:] = 280


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
@pytest.mark.parametrize("prefix,source", [("icon_d2_", ""), ("weather_", "DWD ICON-D2")])
def test_icon_cell_scan(tmp_path, mode, prefix, source):
    write_cells(tmp_path / f"{prefix}20261221.nc", "ncells", source)
    (case,) = scan_simulation_roots([tmp_path], **mode).cases
    assert (case.model, case.data_type, case.tim_res, case.unresolved) == ("ICON", "grid", "Hour", [])
    assert case.provenance["geometry"] == "unstructured"
    assert case.variables == ["T_2M"]
    assert case.grid_res is None and case.lon_res is None


@pytest.mark.parametrize("dim", ["site", "gauges"])
def test_unrecognised_point_axis_is_not_icon(tmp_path, dim):
    from openbench.data.registry.scanner import detect_open_data_type

    path = tmp_path / "icon_d2_20261221.nc"
    write_cells(path, dim, "DWD ICON-D2")
    with netCDF4.Dataset(path) as ds:
        assert detect_open_data_type(ds) == "stn"


def test_sampled_cell_order_changes_layout_fingerprint(tmp_path):
    from openbench.data.sim_scanner import _read_stream_layout

    path = tmp_path / "weather.nc"
    write_cells(path, "ncells", "DWD ICON-D2")
    before, after = {}, {}
    with netCDF4.Dataset(path, "r+") as ds:
        _read_stream_layout(ds, path, before)
        ds["clat"][:] = ds["clat"][:][::-1]
        _read_stream_layout(ds, path, after)
    assert before["grid_axes"] != after["grid_axes"]
    assert after["detected_grid_res"] is None


def test_icon_deep_check_rejects_reordered_cells(tmp_path):
    from openbench.cli.check import data_file_findings

    for day in ("01", "02"):
        path = tmp_path / f"icon_202612{day}.nc"
        write_cells(path, "ncells", "DWD ICON-D2")
    with netCDF4.Dataset(path, "a") as ds:
        ds["clat"][:] = ds["clat"][:][::-1]
    errors, _ = data_file_findings(
        "Simulation",
        str(tmp_path),
        model="ICON",
        prefix="icon_",
        suffix="",
        data_groupby="Day",
        years=[2026],
        mode="deep",
        candidate_varnames=["T_2M"],
    )
    assert "cell" in str(errors)


@pytest.mark.parametrize("names", [("clat", "clon"), ("lat", "lon")])
def test_cell_mask_checked_only_on_deep_inspection(tmp_path, names):
    from openbench.cli._check_headers import read_header

    path = tmp_path / "native.nc"
    write_cells(path, "ncells", "ICON")
    with netCDF4.Dataset(path, "a") as ds:
        if names[0] == "lat":
            ds.renameVariable("clat", "lat")
            ds.renameVariable("clon", "lon")
        ds.createVariable("valid", "i1", ("ncells",))[:] = [1, 2, 0]
    assert not read_header(str(path), "quick").coordinate_error
    assert "valid mask" in str(read_header(str(path), "deep").coordinate_error)


@pytest.mark.parametrize("field", ["cellID", "valid"])
def test_deep_check_detects_changed_cell_metadata(tmp_path, field):
    from openbench.cli._check_headers import read_header

    keys = []
    for i in range(2):
        path = tmp_path / f"native{i}.nc"
        write_cells(path, "ncells", "ICON")
        with netCDF4.Dataset(path, "a") as ds:
            ds.createVariable(field, "i4", ("ncells",))[:] = [1, i, 0] if field == "valid" else [1, i + 2, 4]
        keys.append(read_header(str(path), "deep").grid_key)
    assert keys[0] != keys[1]
