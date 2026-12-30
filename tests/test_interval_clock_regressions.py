"""Coverage, sample selection and written bounds must describe the same intervals."""

from datetime import datetime

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data.interval_aggregation import iter_snapshot_blocks
from openbench.data.mpas_mesh import MpasMesh
from openbench.data.mpas_output import write_fields
from openbench.data.native_intervals import station_field
from openbench.data.processing import DatasetProcessing
from tests.test_mpas_stations import _processor, _year


@pytest.mark.parametrize("hours,lo,hi", [(1, "00:30", "05:30"), (3, "01:00", "11:00"), (6, "03:00", "21:00")])
def test_strict_centered_hourly_window_preserves_edge_checks(hours, lo, hi):
    proc = object.__new__(DatasetProcessing)
    proc.time_alignment = "strict"
    proc.date_range = [f"2001-01-01 {lo}", f"2001-01-01 {hi}"]
    times = pd.date_range("2001-01-01", periods=24 // hours, freq=f"{hours}h") + pd.Timedelta(hours=hours / 2)
    data = xr.DataArray(np.ones(len(times)), coords={"time": times})
    proc._validate_strict_time_coverage(data, 2001, 2001, f"{hours}h")
    selected = data.sel(time=slice(*proc.date_range))
    for gap in (0, 1, -1):
        with pytest.raises(ValueError, match="missing="):
            proc._validate_strict_time_coverage(selected.drop_isel(time=gap), 2001, 2001, f"{hours}h")


@pytest.mark.parametrize("hours", [1, 6])
def test_prepared_mpas_strict_does_not_expect_an_extra_snapshot(tmp_path, hours):
    freq = f"{hours}Hour"
    proc = _processor(
        tmp_path, [("a", 0, 179.2, 2001, 2001)], sim_tim_res=freq, compare_tim_res=freq, time_alignment="strict"
    )
    proc.date_range = ["2001-01-01 00:00", "2001-01-01 18:00"]
    edges = pd.date_range(*proc.date_range, freq=f"{hours}h")[:-1]
    times = edges + pd.Timedelta(hours=hours / 2)
    _year(tmp_path, proc, times=times.to_pydatetime(), tim_res=freq)
    proc.prepare_source("sim")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as ds:
        assert ds.indexes["time"].equals(edges)
    _year(tmp_path, proc, times=times[:-1].to_pydatetime(), tim_res=freq)
    with pytest.raises(ValueError, match="missing="):
        proc.prepare_source("sim")


def test_prepared_mpas_clips_before_monthly_aggregation(tmp_path):
    proc = _processor(tmp_path, [("a", 0, 179.2, 2001, 2001)], sim_tim_res="6Hour")
    times = pd.date_range("2001-01-01 03:00", periods=365 * 4, freq="6h")
    _year(tmp_path, proc, times=times.to_pydatetime(), tim_res="6Hour")
    with netCDF4.Dataset(tmp_path / "native_diag_2001.nc", "a") as nc:
        nc[proc.item][:, 0] = np.arange(len(times))
    proc.date_range = ["2001-02-01", "2001-02-05"]
    proc.prepare_source("sim")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as ds:
        assert ds.indexes["time"].equals(pd.DatetimeIndex(["2001-02-28"]))
        assert ds[proc.item].item() == 133.5
    proc.date_range = ["2001-01-01 00:00", "2001-01-01 02:00"]
    with pytest.raises(ValueError, match="No .*samples.*date_range"):
        proc.prepare_source("sim")


def test_mpas_partial_month_bounds_survive_writing_and_validation(tmp_path):
    start, end = datetime(2001, 2, 20), datetime(2001, 3, 4)
    records = ((str(i), {"x": np.full(2, float(i))}) for i in range(13))
    blocks = iter_snapshot_blocks(
        records, 2001, 24, None, (2,), {"Sensible_Heat": ("x",)}, set(), None, bounds=(start, end)
    )
    mesh = MpasMesh(np.arange(2), np.ones(2, bool), np.ones(2), np.zeros(2), np.array([1.0, 2.0]))
    path = tmp_path / "mixed.nc"
    grid = np.array([0.0]), np.array([2.0]), np.array([[1]])
    write_fields(path, 2001, mesh, grid, blocks, tim_res="Month", keep_native=True)
    params = {"varname": ["Sensible_Heat"], "varunit": "W m-2", "tim_res": "Month"}
    edges = pd.DatetimeIndex([start, datetime(2001, 3, 1), end])
    for group in (None, "native_points", "native_statistics"):
        with xr.open_dataset(path, group=group) as ds:
            np.testing.assert_array_equal(ds.time_bnds, np.column_stack([edges[:-1], edges[1:]]))
            assert ds.indexes["time"].equals(edges[:-1] + (edges[1:] - edges[:-1]) / 2)
            field = station_field(ds, params, 2001, path, "MPAS")
            np.testing.assert_array_equal(field.values.reshape(2, -1)[:, 0], [4.5, 10.5])


@pytest.mark.parametrize("source,target", [(2, 8), (8, 8), (7, 8), (8, 2), (8, 7), (8, 1)])
def test_multi_day_resampling_guard_checks_actual_cadence(source, target):
    proc = object.__new__(DatasetProcessing)
    data = xr.DataArray(np.arange(5.0), coords={"time": pd.date_range("2000-12-28", periods=5, freq=f"{source}D")})
    if source > target:
        with pytest.raises(ValueError, match="upsample"):
            proc._guard_against_temporal_upsampling(data, f"{target}D", "sim")
    else:
        proc._guard_against_temporal_upsampling(data, f"{target}D", "sim")


def test_mpas_station_project_clock_crosses_cache_year_before_selection(tmp_path):
    proc = _processor(
        tmp_path, [("a", 0, 179.2, 2001, 2001)], sim_tim_res="Hour", compare_tim_res="Hour", time_alignment="strict"
    )
    proc.compare_tzone = 8
    proc.date_range = ["2001-01-01 00:00", "2001-01-01 12:00"]
    for year, start, count in [(2000, "2000-12-31 16:30", 8), (2001, "2001-01-01 00:30", 24)]:
        _year(tmp_path, proc, year, times=pd.date_range(start, periods=count, freq="h").to_pydatetime(), tim_res="Hour")
    proc.prepare_source("sim")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as ds:
        assert ds.indexes["time"].equals(pd.date_range("2001-01-01", periods=12, freq="h"))
        np.testing.assert_array_equal(ds[proc.item].values.ravel(), [0] * 8 + [1] * 4)


def test_mpas_snapshot_window_is_read_in_source_zone_and_written_in_project_zone(tmp_path):
    from types import SimpleNamespace

    from openbench.config.loader import _build_simulation
    from openbench.data.mpas import prepare_entry
    from tests.test_mpas_pipeline import _case

    root = _case(tmp_path / "experiment")
    entry = _build_simulation(
        {"experiment": {"model": "MPAS", "root_dir": str(root), "mpas": {"mesh_file": "china.init.nc"}}}
    )["experiment"]
    var = "Surface_Air_Temperature"
    project = SimpleNamespace(
        tim_res="6Hour",
        timezone=6,
        grid_res=1,
        years=[2001, 2001],
        date_range=["2001-01-01 06:00", "2001-01-01 18:00"],
        output_dir=tmp_path / "out",
    )
    for mode in ("quick", "deep", "run"):
        result = prepare_entry(entry, project, [var], mode=mode, station_vars={var: "native"})
    assert result.variables[var]["timezone"] == 6
    with xr.open_dataset(next(project.output_dir.rglob("native_diag_2001.nc"))) as ds:
        assert ds.indexes["time"].equals(pd.date_range("2001-01-01 09:00", periods=2, freq="6h"))


def test_mpas_hourly_river_clock_shifts_before_local_year_selection(tmp_path):
    from types import SimpleNamespace

    from openbench.config.schema import SimulationEntry
    from openbench.data.mpas import prepare_entry
    from tests.test_mpas_river import _unitcat

    prefix = "exp_hist_unitcat_"
    for year, start in ((2000, "2000-12-31 00:30"), (2001, "2001-01-01 00:30")):
        _unitcat(tmp_path / f"{prefix}{year}.nc", pd.date_range(start, periods=24, freq="h"))
    entry = SimulationEntry(
        "MPAS_CoLM",
        str(tmp_path),
        mpas={"mesh_file": "unused.nc"},
        streams={"riverlake": {"sub_dir": ".", "prefix": prefix}},
    )
    project = SimpleNamespace(
        tim_res="Day",
        timezone=8,
        grid_res=None,
        years=[2001, 2001],
        date_range=["2001-01-01", "2001-01-01"],
        output_dir=tmp_path / "out",
    )
    prepare_entry(entry, project, ["Streamflow"])
    with xr.open_dataset(next(project.output_dir.rglob("riverlake_2001.nc"))) as ds:
        assert ds.f_discharge.values[0, 0, 0] == pytest.approx((31 * 8 + 16) / 24)


@pytest.mark.parametrize("frequency", ["7h", "3MS", "2YS"])
def test_equal_calendar_or_hourly_cadence_is_not_upsampling(frequency):
    proc = object.__new__(DatasetProcessing)
    data = xr.DataArray(np.arange(6.0), coords={"time": pd.date_range("2000-01-01", periods=6, freq=frequency)})
    proc._guard_against_temporal_upsampling(data, frequency, "same cadence")
