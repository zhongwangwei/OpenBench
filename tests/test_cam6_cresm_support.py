"""Tests for CAM6, CWRF diagnostic startup, unstructured CWRF-CoLM, and forecast sub_dir/file_glob."""

from __future__ import annotations

from datetime import datetime

import cftime
import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.cli._check_headers import read_header
from openbench.config.loader import ConfigError, _validated_forecast
from openbench.data.cell_mesh import check_mesh
from openbench.data.colm_unstructured import (
    discover_coupled_cwrf_mesh,
    expand_elmindex_to_wrf_grid,
    is_elmindex_dataset,
)
from openbench.data.forecast import _as_naive_timestamp, discover_forecast_runs
from openbench.data.processing import BaseDatasetProcessing, DatasetProcessing
from openbench.data.registry import RegistryManager
from openbench.data.registry._filename_dates import _classify_filename_date, _filename_split_match
from openbench.data.sim_scanner import scan_simulation_roots
from openbench.data.time_position import read_time_bounds, variable_position
from openbench.data.wrf import DIAGNOSTIC_MEANS, diagnostic_durations, diagnostic_starts, diagnostic_valid_mask


def _write_cwrf_file(path, *, stamp="2022-03-01_00:00:00", dt_diag=(0.0, 21600.0, 21600.0, 21600.0)):
    ny, nx = 4, 5
    nt = len(dt_diag)
    base = datetime.strptime(stamp, "%Y-%m-%d_%H:%M:%S")
    times = [(base + pd.Timedelta(hours=6 * k)).strftime("%Y-%m-%d_%H:%M:%S").encode() for k in range(nt)]
    pravg = np.zeros((nt, ny, nx), dtype=np.float32)
    for k in range(nt):
        pravg[k] = float(k) * 1e-4
    ds = xr.Dataset(
        {
            "Times": ("Time", times),
            "DT_DIAG_AVG": ("Time", np.array(dt_diag, dtype=np.float32), {"units": "s"}),
            "T2M": (("Time", "south_north", "west_east"), np.full((nt, ny, nx), 285.0, dtype=np.float32)),
            "Q2M": (("Time", "south_north", "west_east"), np.full((nt, ny, nx), 0.008, dtype=np.float32)),
            "PRAVG": (("Time", "south_north", "west_east"), pravg),
            "AT2M": (("Time", "south_north", "west_east"), np.full((nt, ny, nx), 284.0, dtype=np.float32)),
            "AHFX": (("Time", "south_north", "west_east"), np.full((nt, ny, nx), 20.0, dtype=np.float32)),
            "XRSUR": (("Time", "south_north", "west_east"), np.full((nt, ny, nx), 1e-5, dtype=np.float32)),
            "XRBAS": (("Time", "south_north", "west_east"), np.full((nt, ny, nx), 2e-5, dtype=np.float32)),
        },
        attrs=dict(
            MAP_PROJ=1,
            TRUELAT1=20.0,
            TRUELAT2=35.0,
            STAND_LON=106.0,
            CEN_LON=106.0,
            CEN_LAT=26.0,
            DX=10000.0,
            DY=10000.0,
        ),
    )
    ds.to_netcdf(path)
    return ny, nx


def _write_cam6_h0(path, month: int = 3):
    lat = np.linspace(-89.0, 89.0, 8)
    lon = np.linspace(0.0, 355.0, 12)
    t_end = 31.0 if month == 3 else 61.0
    t_start = 0.0 if month == 3 else 31.0
    ds = xr.Dataset(
        {
            "time_bnds": (("time", "nbnd"), np.array([[t_start, t_end]])),
            "TREFHT": (
                ("time", "lat", "lon"),
                np.full((1, 8, 12), 288.0, dtype=np.float32),
                {"cell_methods": "time: mean", "units": "K"},
            ),
            "PRECC": (
                ("time", "lat", "lon"),
                np.full((1, 8, 12), 1e-8, dtype=np.float32),
                {"cell_methods": "time: mean", "units": "m/s"},
            ),
            "PRECL": (
                ("time", "lat", "lon"),
                np.full((1, 8, 12), 2e-8, dtype=np.float32),
                {"cell_methods": "time: mean", "units": "m/s"},
            ),
            "FSDS": (
                ("time", "lat", "lon"),
                np.full((1, 8, 12), 200.0, dtype=np.float32),
                {"cell_methods": "time: mean", "units": "W/m2"},
            ),
            "FSNS": (
                ("time", "lat", "lon"),
                np.full((1, 8, 12), 160.0, dtype=np.float32),
                {"cell_methods": "time: mean", "units": "W/m2"},
            ),
            "FLDS": (
                ("time", "lat", "lon"),
                np.full((1, 8, 12), 340.0, dtype=np.float32),
                {"cell_methods": "time: mean", "units": "W/m2"},
            ),
            "FLNS": (
                ("time", "lat", "lon"),
                np.full((1, 8, 12), 50.0, dtype=np.float32),
                {"cell_methods": "time: mean", "units": "W/m2"},
            ),
            "LHFLX": (
                ("time", "lat", "lon"),
                np.full((1, 8, 12), 45.0, dtype=np.float32),
                {"cell_methods": "time: mean", "units": "W/m2"},
            ),
            "SHFLX": (
                ("time", "lat", "lon"),
                np.full((1, 8, 12), 30.0, dtype=np.float32),
                {"cell_methods": "time: mean", "units": "W/m2"},
            ),
            "QFLX": (
                ("time", "lat", "lon"),
                np.full((1, 8, 12), 1.8e-5, dtype=np.float32),
                {"cell_methods": "time: mean", "units": "kg/m2/s"},
            ),
            "SNOWHLND": (
                ("time", "lat", "lon"),
                np.full((1, 8, 12), 0.05, dtype=np.float32),
                {"cell_methods": "time: mean", "units": "m"},
            ),
        },
        coords={
            "time": (
                "time",
                np.array([t_end]),
                {"units": "days since 2022-03-01 00:00:00", "calendar": "noleap", "bounds": "time_bnds"},
            ),
            "lat": ("lat", lat, {"units": "degrees_north"}),
            "lon": ("lon", lon, {"units": "degrees_east"}),
        },
        attrs={"source": "CAM", "Conventions": "CF-1.0"},
    )
    ds.to_netcdf(path)


def _write_cam6_h1(path):
    lat = np.linspace(-89.0, 89.0, 8)
    lon = np.linspace(0.0, 355.0, 12)
    t_vals = np.array([0.0, 0.25, 0.5, 0.75])
    bnds = np.array([[0.0, 0.0], [0.0, 0.25], [0.25, 0.5], [0.5, 0.75]])
    ds = xr.Dataset(
        {
            "time_bnds": (("time", "nbnd"), bnds),
            "TREFHT": (("time", "lat", "lon"), np.full((4, 8, 12), 287.0, dtype=np.float32), {"units": "K"}),
            "QREFHT": (("time", "lat", "lon"), np.full((4, 8, 12), 0.009, dtype=np.float32), {"units": "kg/kg"}),
            "UBOT": (("time", "lat", "lon"), np.full((4, 8, 12), 3.0, dtype=np.float32), {"units": "m/s"}),
            "VBOT": (("time", "lat", "lon"), np.full((4, 8, 12), 4.0, dtype=np.float32), {"units": "m/s"}),
        },
        coords={
            "time": (
                "time",
                t_vals,
                {"units": "days since 2022-03-01 00:00:00", "calendar": "noleap", "bounds": "time_bnds"},
            ),
            "lat": ("lat", lat, {"units": "degrees_north"}),
            "lon": ("lon", lon, {"units": "degrees_east"}),
        },
        attrs={"source": "CAM", "Conventions": "CF-1.0"},
    )
    ds.to_netcdf(path)


def _write_colm_elmindex(path, ny=4, nx=5, day=1):
    # Skip 2 cells to mimic ocean/outside mask; use 1-based Fortran order.
    elm = np.array([1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20], dtype=np.int32)
    t_vals = np.array([(day - 1) * 1440 + 720], dtype=np.int32)
    ds = xr.Dataset(
        {
            "elmindex": ("element", elm),
            "f_tref": (("time", "element"), (280.0 + elm[None, :]).astype(np.float32), {"units": "kelvin"}),
            "f_h2osoi": (
                ("time", "element", "soil"),
                np.full((1, len(elm), 3), 0.3, dtype=np.float32),
                {"units": "m3/m3"},
            ),
        },
        coords={
            "time": ("time", t_vals, {"units": "minutes since 2022-03-01 00:00:00"}),
            "soil": ("soil", np.arange(1, 4, dtype=np.int32)),
        },
    )
    ds.to_netcdf(path)
    return elm, ny, nx


def test_cam6_and_cwrf_registry_profiles():
    reg = RegistryManager()
    cam = reg.get_model("CAM6")
    assert cam is not None
    assert cam.tim_res == "Month"
    assert cam.variables["Precipitation"].varunit == "mm s-1"
    assert "1000.0" in (cam.variables["Precipitation"].compute or "")
    assert cam.variables["Surface_Net_LW_Radiation"].compute == "-ds['FLNS']"
    assert cam.variables["Surface_Net_SW_Radiation"].varname == "FSNS"
    assert cam.variables["Surface_Air_Temperature"].varname == "TREFHT"

    cwrf = reg.get_model("CWRF")
    assert cwrf is not None
    for key in (
        "Evapotranspiration",
        "Surface_Runoff",
        "Total_Runoff",
        "Snow_Water_Equivalent",
        "Diurnal_Max_Temperature",
        "Diurnal_Min_Temperature",
        "Water_Table_Depth",
        "Surface_Wind_Speed_U10",
        "Surface_Wind_Speed_V10",
    ):
        assert key in cwrf.variables
    assert "Surface_Soil_Moisture" not in cwrf.variables
    assert "Surface_Soil_Temperature" not in cwrf.variables


def test_cesm_hindcast_filename_date_parsing():
    h0 = "f.th2.20220301.6m.cam.h0.2022-03"
    h1 = "f.th2.20220301.6m.cam.h1.2022-03-01-00000"
    assert _filename_split_match(h0).group("token") == "2022-03"
    assert _classify_filename_date(h0) == "month"
    assert _filename_split_match(h1).group("token") == "2022-03-01"
    assert _classify_filename_date(h1) == "day"


def test_cam6_h1_zero_width_leading_bound_ignored_for_instant_vars(tmp_path):
    assert variable_position("auto", model="CAM6", cell_methods="") == "instant"
    assert variable_position("auto", model="CAM6", cell_methods="time: mean") == "auto"
    h1_path = tmp_path / "f.th2.20220301.6m.cam.h1.2022-03-01-00000.nc"
    _write_cam6_h1(h1_path)
    with xr.open_dataset(h1_path, decode_timedelta=False) as ds:
        assert read_time_bounds(ds, cell_methods="") is None
        with pytest.raises(ValueError, match="non-positive time bounds"):
            # Even with cell_methods set, zero-width leading bound is still flagged
            ds2 = ds.copy()
            ds2["time_bnds"] = (("time", "nbnd"), np.array([[0.0, 0.0], [0.25, 0.25], [0.25, 0.5], [0.5, 0.75]]))
            read_time_bounds(ds2, cell_methods="")

    h0_path = tmp_path / "f.th2.20220301.6m.cam.h0.2022-03.nc"
    _write_cam6_h0(h0_path, month=3)
    with xr.open_dataset(h0_path, decode_timedelta=False) as ds:
        starts, ends = read_time_bounds(ds, cell_methods="time: mean")
        assert starts[0].year == 2022 and starts[0].month == 3 and starts[0].day == 1
        assert ends[0].year == 2022 and ends[0].month == 4 and ends[0].day == 1


def test_cwrf_leading_zero_dt_diag_avg_handled(tmp_path):
    assert {"AHFX", "ALFX", "AT2M", "ASWDNS", "ALWDNS"} <= DIAGNOSTIC_MEANS
    wrf_path = tmp_path / "wrfout_d01_2022-03-01_00.00.00"
    _write_cwrf_file(wrf_path)

    header = read_header(str(wrf_path), "deep")
    assert header.coordinate_error is None
    assert header.diagnostic_error is None
    assert header.diagnostic_years == (2022, 2022)

    proc = BaseDatasetProcessing.__new__(BaseDatasetProcessing)
    proc.__dict__.update(
        item="Precipitation",
        sim_source="case",
        case_model="CWRF",
        sim_varname=["PRAVG"],
        sim_data_type="grid",
        case_time_position="end",
    )
    rain = proc.select_var(2022, 2022, "6Hour", str(wrf_path), ["PRAVG"], "sim")
    assert rain.sizes["time"] == 3
    assert np.all(rain.values > 0)
    assert rain._ob_interval_start.values[0] == np.datetime64("2022-03-01T00:00:00")

    # Reject all-zero or negative DT_DIAG_AVG
    bad_zero = tmp_path / "bad_zero.nc"
    _write_cwrf_file(bad_zero, dt_diag=(0.0, 0.0))
    with xr.open_dataset(bad_zero) as ds:
        with pytest.raises(ValueError, match="positive duration"):
            diagnostic_durations(ds)
    bad_neg = tmp_path / "bad_neg.nc"
    _write_cwrf_file(bad_neg, dt_diag=(-10.0, 21600.0))
    with xr.open_dataset(bad_neg) as ds:
        with pytest.raises(ValueError, match="positive duration"):
            diagnostic_valid_mask(ds)
    with xr.open_dataset(wrf_path) as ds:
        times = pd.date_range("2022-03-01", periods=4, freq="6h")
        starts = diagnostic_starts(ds, times)
        assert starts[0] == times[0]
        assert starts[1] == times[0]


def test_colm_elmindex_fortran_scatter_and_discovery(tmp_path):
    colm_dir = tmp_path / "CoLM"
    cwrf_dir = tmp_path / "CWRF"
    colm_dir.mkdir()
    cwrf_dir.mkdir()
    wrf_path = cwrf_dir / "wrfout_d01_2022-03-01_00.00.00"
    _write_cwrf_file(wrf_path)
    colm_path = colm_dir / "unstructured_cwrf_GZ_10km_B07_hist_2022-03-01.nc"
    elm, ny, nx = _write_colm_elmindex(colm_path)

    with netCDF4.Dataset(colm_path) as nc:
        assert is_elmindex_dataset(nc)
    discovered = discover_coupled_cwrf_mesh(colm_dir, colm_path)
    assert discovered is not None and discovered.resolve() == wrf_path.resolve()

    check_mesh(str(wrf_path), [str(colm_path)], deep=True)

    with xr.open_dataset(colm_path) as ds:
        expanded = expand_elmindex_to_wrf_grid(ds, wrf_path)
    assert "XLAT" in expanded.coords and "XLONG" in expanded.coords
    assert expanded["f_tref"].dims == ("time", "south_north", "west_east")
    assert expanded["f_h2osoi"].dims == ("time", "south_north", "west_east", "soil")
    # Verify 1-based Fortran-order mapping j = (idx-1)%ny, i = (idx-1)//ny
    for idx in elm:
        j, i = (idx - 1) % ny, (idx - 1) // ny
        assert expanded["f_tref"].values[0, j, i] == pytest.approx(280.0 + idx)
    # Missing cells remain NaN
    assert np.isnan(expanded["f_tref"].values[0, (4 - 1) % ny, (4 - 1) // ny])

    # Full sim scan detects CoLM as grid with discovered sibling mesh_file and CAM6 as CAM6
    cam_dir = tmp_path / "CAM6"
    cam_dir.mkdir()
    _write_cam6_h0(cam_dir / "f.th2.20220301.6m.cam.h0.2022-03.nc", month=3)
    _write_cam6_h1(cam_dir / "f.th2.20220301.6m.cam.h1.2022-03-01-00000.nc")

    for mode in ({"quick": False}, {"quick": True}, {"sample_files": True}):
        res = scan_simulation_roots([tmp_path], **mode)
        by_label = {c.label: c for c in res.cases}
        assert by_label["CoLM"].data_type == "grid"
        assert by_label["CoLM"].mesh_file == "../CWRF/wrfout_d01_2022-03-01_00.00.00"
        assert by_label["CAM6"].model == "CAM6"
        assert by_label["CAM6"].tim_res == "Month"
        assert by_label["CAM6"].data_groupby == "Month"
        assert by_label["CWRF"].model == "CWRF"


def test_colm_elmindex_select_var_and_remap(tmp_path):
    colm_path = tmp_path / "unstructured_cwrf_GZ_10km_B07_hist_2022-03-01.nc"
    wrf_path = tmp_path / "wrfout_d01_2022-03-01_00.00.00"
    _write_cwrf_file(wrf_path)
    _write_colm_elmindex(colm_path)

    # Missing mesh_file raises a clear error
    proc_no_mesh = BaseDatasetProcessing.__new__(BaseDatasetProcessing)
    proc_no_mesh.__dict__.update(
        item="Surface_Air_Temperature",
        sim_source="case",
        case_model="CoLM",
        sim_varname=["f_tref"],
        sim_data_type="grid",
        case_time_position="center",
    )
    with pytest.raises(ValueError, match="mesh_file"):
        proc_no_mesh.select_var(2022, 2022, "Day", str(colm_path), ["f_tref"], "sim")

    # With mesh_file: select_var expands elmindex for 2D and 3D fields and remaps cleanly
    proc = DatasetProcessing.__new__(DatasetProcessing)
    proc.__dict__.update(
        item="Surface_Air_Temperature",
        sim_source="case",
        case_model="CoLM",
        case_mesh_file=str(wrf_path),
        sim_varname=["f_tref"],
        sim_data_type="grid",
        case_time_position="center",
        min_lat=24.0,
        max_lat=28.0,
        min_lon=104.0,
        max_lon=108.0,
        compare_grid_res=0.5,
        regrid_backend="openbench_conservative",
        casedir=str(tmp_path),
    )
    tref = proc.select_var(2022, 2022, "Day", str(colm_path), ["f_tref"], "sim")
    assert tref.dims == ("time", "south_north", "west_east")
    assert "XLAT" in tref.coords and "XLONG" in tref.coords
    normalized = proc.check_coordinate(tref.to_dataset(name="f_tref"))
    remapped = proc.remap_data(normalized)
    assert "lat" in remapped.coords and "lon" in remapped.coords
    assert remapped["f_tref"].dims == ("time", "lat", "lon")

    h2o = proc.select_var(2022, 2022, "Day", str(colm_path), ["f_h2osoi"], "sim")
    assert h2o.dims == ("time", "south_north", "west_east", "soil")


def test_forecast_subdir_file_glob_and_noleap(tmp_path):
    init_dir = tmp_path / "20220301"
    (init_dir / "CAM6").mkdir(parents=True)
    (init_dir / "CWRF").mkdir(parents=True)
    _write_cam6_h0(init_dir / "CAM6" / "f.th2.20220301.6m.cam.h0.2022-03.nc", month=3)
    _write_cam6_h1(init_dir / "CAM6" / "f.th2.20220301.6m.cam.h1.2022-03-01-00000.nc")
    _write_cwrf_file(init_dir / "CWRF" / "wrfout_d01_2022-03-01_00.00.00")

    opts_cam = _validated_forecast(
        {"layout": "dir_per_init", "sub_dir": "CAM6", "file_glob": "*.cam.h1.*", "lead_window": [0, 24]},
        "simulation.cam.forecast",
    )
    layout, runs = discover_forecast_runs(tmp_path, opts_cam)
    assert layout == "dir_per_init"
    assert len(runs) == 1
    assert len(runs[0].files) == 1
    assert "cam.h1" in runs[0].files[0].name

    opts_cwrf = _validated_forecast(
        {"layout": "dir_per_init", "sub_dir": "CWRF", "lead_window": [0, 24]},
        "simulation.cwrf.forecast",
    )
    layout_w, runs_w = discover_forecast_runs(tmp_path, opts_cwrf)
    assert layout_w == "dir_per_init"
    assert len(runs_w) == 1
    assert runs_w[0].files[0].name.startswith("wrfout_")

    with pytest.raises(ConfigError):
        _validated_forecast({"layout": "dir_per_init", "sub_dir": "", "lead_window": [0, 24]}, "forecast")

    # cftime noleap converts safely
    cf_ts = cftime.DatetimeNoLeap(2022, 3, 1, 6, 0, 0)
    assert _as_naive_timestamp(cf_ts) == pd.Timestamp("2022-03-01 06:00:00")
