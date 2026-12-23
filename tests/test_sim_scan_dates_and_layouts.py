"""Ensure bounded simulation scans respect runtime model clocks and case boundaries."""

from pathlib import Path

import netCDF4
import pytest
from click.testing import CliRunner

from openbench.cli.init_cmd import _coerce_year_span
from openbench.cli.main import cli
from openbench.data.sim_scanner import scan_simulation_roots
from tests.test_sim_scanner import _write_grid_nc, _write_static_grid_nc, _write_station_nc


@pytest.mark.parametrize("sample", [True, False])
@pytest.mark.parametrize(
    ("model", "prefix"),
    [("CLM5", "clm.h0."), ("CoLM2024", "run_hist_cama_"), ("CoLM2024", "run_hist_")],
)
def test_end_of_interval_grid_dates(tmp_path, sample, model, prefix):
    for month in (1, 2, 3):
        _write_grid_nc(tmp_path / f"{prefix}2000-{month:02}.nc", start=f"2000-{month + 1:02}-01", periods=1)
    (case,) = scan_simulation_roots([tmp_path], model_name=model, sample_files=sample).cases
    assert "time_coordinate_mismatch" not in case.unresolved
    assert case.time_start == "2000-01-01T00:00:00"
    assert case.sampled_timestamp == "2000-02-01T00:00:00"


@pytest.mark.parametrize("sample", [True, False])
def test_360_day_grid_dates(tmp_path, sample):
    for day in (28, 29, 30):
        path = tmp_path / f"daily_2000-02-{day}.nc"
        _write_grid_nc(path, periods=1)
        with netCDF4.Dataset(path, "r+") as ds:
            axis = ds["time"]
            axis.calendar = "360_day"
            axis.units = "days since 2000-02-01"
            axis[:] = day - 1
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM2024", sample_files=sample).cases
    assert not case.unresolved
    assert case.time_end == "2000-02-30T00:00:00"
    assert case.time_count == 3


@pytest.mark.parametrize("last", [2000, 2004])
def test_init_date_subdirectories_year_span(tmp_path, last):
    tmp_path = tmp_path / "model"
    for date in ("2000-01", "2000-02", f"{last}-03"):
        _write_grid_nc(tmp_path / date / "q.nc", start=date + "-01", periods=1)
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM2024", quick=True).cases
    assert _coerce_year_span(case.years) == (2000, last)


def test_legacy_relative_days(tmp_path):
    path = tmp_path / "h_2000.nc"
    _write_grid_nc(path, periods=12, freq="D")
    with netCDF4.Dataset(path, "r+") as ds:
        ds["time"].units = "days"
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM2024", quick=True).cases
    assert case.tim_res == "Day" and not case.unresolved


@pytest.mark.parametrize("aux", [True, False])
def test_quick_nested_station_probe_distributes_budget(tmp_path, aux):
    for site in ("US-AAA", "US-BBB", "US-CCC"):
        _write_station_nc(tmp_path / site / "history" / f"{site}.nc", site_id=site)
    if aux:
        for i in range(3):
            _write_static_grid_nc(tmp_path / f"A{i}" / "map.nc")
    else:
        _write_grid_nc(tmp_path / "ZZGrid" / "history" / "q.nc")
    cases = scan_simulation_roots([tmp_path], model_name="CoLM2024", quick=True).cases
    if aux:
        assert len(cases) == 1 and cases[0].station_layout == "nested_single"
    else:
        assert any(c.label == "ZZGrid" and c.data_type == "grid" for c in cases)


def test_station_output_refuses_working_directory_before_staging(tmp_path, monkeypatch):
    _write_station_nc(tmp_path / "inputs" / "US-AAA.nc")
    out = tmp_path / "empty"
    out.mkdir()
    monkeypatch.chdir(out)
    result = CliRunner().invoke(
        cli,
        [
            "sim",
            "scan",
            str(tmp_path / "inputs"),
            "--auto",
            "--model",
            "CoLM2024",
            "--station-output",
            ".",
            "--output",
            "../config.yaml",
            "--report",
            "../report.yaml",
        ],
    )
    assert result.exit_code and "working directory" in result.output
    assert not list(Path.cwd().iterdir())


@pytest.mark.parametrize("sample", [True, False])
def test_noleap_end_of_interval_crosses_gregorian_leap_day(tmp_path, sample):
    for day in (26, 27, 28):
        path = tmp_path / f"daily_2000-02-{day}.nc"
        _write_grid_nc(path, periods=1)
        with netCDF4.Dataset(path, "r+") as ds:
            ds["time"].calendar = "noleap"
            ds["time"].units = "days since 2000-02-01"
            ds["time"][:] = day
    (case,) = scan_simulation_roots([tmp_path], model_name="CLM5", sample_files=sample).cases
    assert not case.unresolved


def test_mixed_native_and_shifted_dates_are_inconsistent(tmp_path):
    for month in (1, 2, 3):
        _write_grid_nc(
            tmp_path / f"clm.h0.2000-{month:02}.nc", start=f"2000-{month + int(month == 2):02}-01", periods=1
        )
    (case,) = scan_simulation_roots([tmp_path], model_name="CLM5", sample_files=True).cases
    assert "time_coordinate_mismatch" in case.unresolved


@pytest.mark.parametrize("sample", [True, False])
@pytest.mark.parametrize(
    ("base", "middle", "conflict"),
    [
        ("gregorian", "360_day", True),
        ("gregorian", "noleap", True),
        ("noleap", "365_day", False),
        ("all_leap", "366_day", False),
        ("standard", "gregorian", False),
    ],
)
def test_grid_calendar_identity_survives_decoding(tmp_path, sample, base, middle, conflict):
    for month in (1, 2, 3):
        path = tmp_path / f"q_2000-{month:02}.nc"
        _write_grid_nc(path, periods=1, start=f"2000-{month:02}-01")
        with netCDF4.Dataset(path, "r+") as nc:
            nc["time"].calendar = middle if month == 2 else base
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM2024", sample_files=sample).cases
    assert ("time_coordinate_mismatch" in case.unresolved) == conflict


@pytest.mark.parametrize("calendar", ["noleap", "360_day"])
@pytest.mark.parametrize("strict", [True, False])
def test_clm_end_of_month_cf_dates_follow_runtime_clock(calendar, strict):
    import cftime
    import xarray as xr

    from openbench.data.processing import DatasetProcessing

    processor = object.__new__(DatasetProcessing)
    processor.sim_source = "CLM5"
    processor.time_alignment = "strict" if strict else "intersection"
    n = 12 if strict else 3
    stamps = [cftime.datetime(2000 + i // 12, i % 12 + 1, 1, calendar=calendar) for i in range(1, n + 1)]
    data = xr.DataArray(list(range(n)), dims="time", coords={"time": stamps}, name="TLAI")
    corrected = processor.check_dataset_time_integrity(
        data, 2000, 2000, "ME", "sim", source_files=["clm.h0.2000-01.nc"]
    )
    assert corrected.time.dt.month.values.tolist() == list(range(1, 13))
    assert corrected.values[:n].tolist() == list(range(n))
    assert corrected[n:].isnull().all()


@pytest.mark.parametrize(
    ("calendar", "res", "model", "day", "expected"),
    [
        ("noleap", "Day", "CLM5", 1, (2000, 2, 28)),
        ("360_day", "Month", "CLM5", 30, (2000, 2, 30)),
        ("360_day", "Year", "CoLM2024", 30, (1999, 3, 30)),
    ],
)
def test_offsets_use_native_cf_calendar(calendar, res, model, day, expected):
    from types import SimpleNamespace

    import cftime
    import xarray as xr

    from openbench.data._processing_time_adjustments import TimeAdjustmentMixin

    stamp = cftime.datetime(2000, 3, day, calendar=calendar)
    data = xr.DataArray([1], dims="time", coords={"time": [stamp]}, name="Q")
    shifted = TimeAdjustmentMixin.apply_model_specific_time_adjustment(
        SimpleNamespace(sim_source=model), data, "sim", 2000, 2000, res, source_files=["run_hist_cama_2000.nc"]
    )
    value = shifted.time.values[0]
    assert value.calendar == calendar
    assert (value.year, value.month, value.day) == expected


def test_unrepresentable_shifted_cf_date_rejected_by_integrity():
    import cftime
    import xarray as xr

    from openbench.data.processing import DatasetProcessing

    processor = object.__new__(DatasetProcessing)
    processor.sim_source = "CLM5"
    data = xr.DataArray([1], dims="time", coords={"time": [cftime.Datetime360Day(2000, 3, 30)]}, name="Q")
    with pytest.raises(ValueError, match="Cannot losslessly convert CF calendar"):
        processor.check_dataset_time_integrity(data, 2000, 2000, "ME", "sim", source_files=["clm.h0.2000-02.nc"])


def test_sampled_station_grouping_is_marked_in_preview_and_init(tmp_path, monkeypatch, capsys):
    from openbench.cli import init_cmd

    root = tmp_path / "sites"
    for i in range(5):
        site = f"US-A{i}"
        _write_station_nc(root / site / "history" / f"{site}.nc", site_id=site)
    args = ["sim", "scan", str(root), "--model", "CoLM2024", "--dry-run"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0 and "provisional" in result.output
    cases = scan_simulation_roots([root], model_name="CoLM2024", quick=True).cases
    monkeypatch.setattr(init_cmd, "_wizard_confirm", lambda *a, **kw: True)
    assert init_cmd._choose_simulation_cases(cases) == cases
    assert "provisional" in capsys.readouterr().out
    result = CliRunner().invoke(cli, [*args, "--deep"])
    assert result.exit_code == 0 and "provisional" not in result.output
