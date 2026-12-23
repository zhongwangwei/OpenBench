"""Bound simulation discovery reads without assuming the first file represents every stream."""

from pathlib import Path

import netCDF4
import pytest

from openbench.data import sim_scanner
from tests.test_sim_scanner import _write_grid_nc


@pytest.mark.parametrize("sample", [True, False])
def test_month_in_both_directory_and_filename_is_one_stream(tmp_path, monkeypatch, sample):
    root = tmp_path / "grid"
    files = []
    for index in range(15):
        month = f"{2000 + index // 12}-{index % 12 + 1:02d}"
        path = root / month / f"run_{month}.nc"
        _write_grid_nc(path, periods=1, start=month + "-12", freq="D")
        files.append(path)
    opened = set()
    original = netCDF4.Dataset

    class TrackedType(type):
        def __instancecheck__(cls, instance):
            return isinstance(instance, original)

    class Tracked(metaclass=TrackedType):
        def __new__(cls, path, *args, **kwargs):
            opened.add(Path(path))
            return original(path, *args, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", Tracked)
    (case,) = sim_scanner.scan_simulation_roots([root], model_name="CoLM2024", sample_files=sample).cases
    assert not case.unresolved and case.time_count == 15
    assert (case.time_start, case.time_end) == ("2000-01-12T00:00:00", "2001-03-12T00:00:00")
    if sample:
        assert opened == {files[0], files[7], files[14]}
    else:
        assert len(opened) <= 12


def test_conflicting_date_directory_and_filename_blocks_scan(tmp_path):
    root = tmp_path / "grid"
    for i in (1, 2, 3):
        date = f"2000-0{i}"
        name = "1990-02" if i == 2 else date
        _write_grid_nc(root / date / f"run_{name}.nc", periods=1, start=date + "-01")
    (case,) = sim_scanner.scan_simulation_roots([root], model_name="CoLM2024", sample_files=True).cases
    assert "time_coordinate_mismatch" in case.unresolved


@pytest.mark.parametrize("subdirs", [False, True])
def test_sample_grid_uses_three_dates_and_keeps_actual_time_bounds(tmp_path, monkeypatch, subdirs):
    root = tmp_path / "grid"
    files = []
    for month in (1, 2, 3, 5, 6, 7, 8):
        date = f"2000-{month:02}"
        path = root / date / "Q.nc" if subdirs else root / f"Q_{date}.nc"
        _write_grid_nc(path, start=f"{date}-17", freq="D", periods=1)
        files.append(path)

    opened = []
    dataset = netCDF4.Dataset

    class TrackingDataset:
        def __new__(cls, path, *args, **kwargs):
            opened.append(Path(path))
            return dataset(path, *args, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", TrackingDataset)
    case = sim_scanner.scan_simulation_roots([root], model_name="CoLM2024", sample_files=True).cases[0]
    assert opened == [files[0], files[3], files[-1]]
    assert case.time_count == 7 and case.tim_res == "Month"
    assert case.time_start == "2000-01-17T00:00:00"
    assert case.time_end == "2000-08-17T00:00:00"


@pytest.mark.parametrize("sample", [True, False])
@pytest.mark.parametrize("issue", ["grid_layout_inconsistent", "time_coordinate_mismatch", "unreadable_headers"])
def test_thirteen_month_stream_preserves_middle_sample_conflicts(tmp_path, sample, issue):
    for i in range(13):
        month = f"{2001 + i // 12}-{1 + i % 12:02d}"
        path = tmp_path / f"Q_{month}.nc"
        if i == 6 and issue == "unreadable_headers":
            path.touch()
            continue
        date = "1990-07" if i == 6 and issue == "time_coordinate_mismatch" else month
        _write_grid_nc(path, start=f"{date}-15", periods=1, freq="D")
        if i and issue == "grid_layout_inconsistent":
            with netCDF4.Dataset(path, "r+") as ds:
                ds.variables["lat"][:] = [10, 11, 12]
    (case,) = sim_scanner.scan_simulation_roots([tmp_path], model_name="CoLM2024", sample_files=sample).cases
    assert issue in case.unresolved
    if issue == "time_coordinate_mismatch":
        assert case.time_start == "1990-07-15T00:00:00"
        assert case.provenance["time_coverage"] != "nc"


@pytest.mark.parametrize("sample", [True, False])
@pytest.mark.parametrize("damaged", ["empty", "no_data_fields"])
def test_damaged_secondary_stream_is_reported_and_next_valid_file_supplies_mapping(tmp_path, sample, damaged):
    _write_grid_nc(tmp_path / "demo.clm2.h0.2001-01.nc", "TLAI", periods=1, start="2001-01-01")
    broken = tmp_path / "demo.clm2.h1.2001-01.nc"
    if damaged == "empty":
        broken.touch()
    else:
        with netCDF4.Dataset(broken, "w") as ds:
            ds.createDimension("time", 1)
            ds.createVariable("time", "f8", ("time",))[:] = [0]
    _write_grid_nc(tmp_path / "demo.clm2.h1.2001-02.nc", "QRUNOFF", periods=1, start="2001-02-01")
    (case,) = sim_scanner.scan_simulation_roots([tmp_path], model_name="CLM5", sample_files=sample).cases
    assert "unreadable_headers" in case.unresolved
    assert "QRUNOFF" in case.variables
    assert case.variable_overrides["Total_Runoff"]["prefix"] == "demo.clm2.h1."


@pytest.mark.parametrize("options", [["--auto"], ["--auto", "--deep"]])
def test_empty_file_cannot_be_published_as_a_verified_case(tmp_path, monkeypatch, options):
    from click.testing import CliRunner

    from openbench.cli.main import cli

    monkeypatch.chdir(tmp_path)
    (tmp_path / "broken.nc").touch()
    result = CliRunner().invoke(cli, ["sim", "scan", str(tmp_path), "--model", "CoLM2024", *options])
    assert result.exit_code != 0 and "unreadable" in result.output.lower()
    assert not list(tmp_path.glob("*.yaml"))


def test_wrong_date_in_month_directories_only_widens_to_bounded_sample(tmp_path, monkeypatch):
    root = tmp_path / "grid"
    for i in range(16):
        month = f"{2001 + i // 12}-{1 + i % 12:02d}"
        date = "1990-07" if i == 8 else month
        _write_grid_nc(root / month / "Q.nc", start=f"{date}-15", periods=1, freq="D")
    opened = []
    dataset = netCDF4.Dataset

    def trace(path, *args, **kwargs):
        opened.append(path)
        return dataset(path, *args, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", trace)
    (case,) = sim_scanner.scan_simulation_roots([root], model_name="CoLM2024", sample_files=True).cases
    assert "time_coordinate_mismatch" in case.unresolved
    assert case.time_start == "1990-07-15T00:00:00"
    assert len(opened) <= 12


@pytest.mark.parametrize("fallback", ["multiple_steps", "wrong_month", "deep"])
def test_grid_sampling_falls_back_to_detailed_time_checks(tmp_path, monkeypatch, fallback):
    for month in range(1, 6):
        path = tmp_path / f"Q_2000-{month:02}.nc"
        date = "1999-01" if month == 3 and fallback == "wrong_month" else f"2000-{month:02}"
        periods = 2 if month == 3 and fallback == "multiple_steps" else 1
        _write_grid_nc(path, start=f"{date}-01", freq="D", periods=periods)
    read = sim_scanner._time_info_from_file
    opened = set()

    def trace(path, **kwargs):
        opened.add(path)
        return read(path, **kwargs)

    monkeypatch.setattr(sim_scanner, "_time_info_from_file", trace)
    result = sim_scanner.scan_simulation_roots([tmp_path], model_name="CoLM2024", sample_files=fallback != "deep")
    case = result.cases[0]
    assert sorted(opened) == sorted(tmp_path.glob("*.nc"))
    assert case.time_count == (6 if fallback == "multiple_steps" else 5)
    if fallback == "wrong_month":
        assert case.time_start == "1999-01-01T00:00:00"


def test_sample_grid_keeps_other_streams_variable_overrides(tmp_path):
    for index, variable in enumerate(("TLAI", "QRUNOFF")):
        for month in range(1, 5):
            date = f"2001-{month:02}"
            _write_grid_nc(tmp_path / f"demo.clm2.h{index}.{date}.nc", variable, periods=1, start=f"{date}-01")
    (case,) = sim_scanner.scan_simulation_roots([tmp_path], model_name="CLM5", sample_files=True).cases
    assert case.time_count == 4
    assert set(case.variables) == {"TLAI", "QRUNOFF"}
    assert case.variable_overrides["Total_Runoff"]["prefix"] == "demo.clm2.h1."


def test_monthly_history_reuses_open_stream_headers_for_clock_and_mapping(tmp_path, monkeypatch):
    import xarray as xr

    for i, variable in enumerate(("TLAI", "QRUNOFF", "GPP", "FIRE")):
        for month in range(1, 7):
            date = f"2001-{month:02}"
            _write_grid_nc(tmp_path / f"case.clm2.h{i}.{date}.nc", variable, periods=1, start=f"{date}-01")
    opened = []
    original = netCDF4.Dataset

    def trace(path, *a, **kw):
        opened.append(Path(path))
        return original(path, *a, **kw)

    widths = set()
    match = sim_scanner._match_profile_variable_file

    def tracked(files, mapping):
        widths.add(len(files))
        return match(files, mapping)

    monkeypatch.setattr(sim_scanner, "_match_profile_variable_file", tracked)
    monkeypatch.setattr(netCDF4, "Dataset", trace)
    monkeypatch.setattr(xr, "open_dataset", lambda *a, **kw: pytest.fail("Regular grid should not need xarray"))
    monkeypatch.setattr(sim_scanner, "inspect_nc_file", lambda *a, **kw: pytest.fail("Do not re-list every file"))
    case = sim_scanner.scan_simulation_roots([tmp_path], model_name="CLM5", sample_files=True).cases[0]
    assert case.tim_res == "Month" and case.time_count == 6
    assert case.variable_overrides["Total_Runoff"]["prefix"] == "case.clm2.h1."
    # Every independent stream gets first/middle/last coverage. Metadata
    # mapping must reuse those probes, even when several variables share a file.
    assert len(opened) == len(set(opened)) == 12
    assert set(opened) == {tmp_path / f"case.clm2.h{i}.2001-{month:02}.nc" for i in range(4) for month in (1, 4, 6)}
    assert widths == {4}


@pytest.mark.parametrize("short_middle", [False, True])
def test_daily_monthly_files_reuse_confirmed_samples(tmp_path, monkeypatch, short_middle):
    from calendar import monthrange

    for i in range(24):
        year, month = 2000 + i // 12, i % 12 + 1
        date = f"{year}-{month:02d}"
        days = monthrange(year, month)[1] - int(short_middle and i == 12)
        _write_grid_nc(tmp_path / f"Q_{date}.nc", periods=days, start=f"{date}-01", freq="D")
    opened = []
    original = sim_scanner.open_nc_header

    def trace(opener, path, *args, **kwargs):
        opened.append(Path(path))
        return original(opener, path, *args, **kwargs)

    monkeypatch.setattr(sim_scanner, "open_nc_header", trace)
    (case,) = sim_scanner.scan_simulation_roots([tmp_path], model_name="CoLM", sample_files=True).cases
    assert len(opened) == (12 if short_middle else 3)
    assert case.time_count_kind == "estimated"
    if not short_middle:
        (deep,) = sim_scanner.scan_simulation_roots([tmp_path], model_name="CoLM").cases
        assert case.time_count == deep.time_count == 731
        assert (case.tim_res, case.time_start, case.time_end) == (deep.tim_res, deep.time_start, deep.time_end)
