"""Regression tests for filename inventories versus sampled simulation metadata."""

from pathlib import Path

import netCDF4
import pytest

from openbench.data.sim_scanner import filename_coverage, scan_simulation_roots
from tests.test_sim_scanner import _write_grid_nc


def test_month_gaps_and_optional_project_edges():
    files = [Path(f"run_2001-{month:02d}.nc") for month in (2, 3, 5, 9)]
    periods, gaps = filename_coverage(files, "Month", years=(2001, 2001))
    assert periods == ["2001-02..2001-03", "2001-05", "2001-09"]
    assert gaps == ["2001-01", "2001-04", "2001-06..2001-08", "2001-10..2001-12"]


@pytest.mark.parametrize("quick", [True, False])
@pytest.mark.parametrize("unique", ["field", "month", None])
def test_clm_merged_subset(tmp_path, quick, unique):
    for month in range(1, 5):
        if month == 2 and unique == "month":
            continue
        for stream, field in (("h0", "FSH"), ("h1", "QFLX_EVAP_TOT")):
            path = tmp_path / f"run.clm2.{stream}.2000-{month:02d}.nc"
            _write_grid_nc(path, field, periods=1, start=f"2000-{month + 1:02d}-01")
    archive = tmp_path / "mergetime2000.nc"
    _write_grid_nc(archive, "EXTRA" if unique == "field" else "FSH", periods=4, start="2000-02-01")
    (case,) = scan_simulation_roots([tmp_path], model_name="CLM5", quick=quick).cases
    assert case.excluded_files == ([] if unique else [archive.name])
    if not unique:
        assert case.data_groupby == "Month"
        assert case.coverage_periods == ["2000-01..2000-04"]
        assert "FSH" in case.variables and "QFLX_EVAP_TOT" in case.variables
    assert archive.exists()


def test_te_scaled_month_sampling(tmp_path):
    path = tmp_path / "YEE2_JRA-55_CDSTM_M2000_GLB050.nc"
    _write_grid_nc(path)
    with netCDF4.Dataset(path, "a") as nc:
        nc["time"].units = "calendar months since 2000-01-01 00:00:00 ; "
        nc["time"][:] = list(range(0, 36, 3))
        nc["lon"][:] = [100, 102, 104, 106]
    (case,) = scan_simulation_roots([tmp_path], quick=True).cases
    assert case.tim_res == "Month"
    assert (case.lon_res, case.grid_res) == (2, 0.5)
    assert case.time_count_kind == "measured"


@pytest.mark.parametrize("hours", [False, True])
def test_monthly_daily_file_estimate(tmp_path, hours):
    from calendar import monthrange

    for year in (2000, 2002):
        for month in range(1, 13):
            date = f"{year}-{month:02d}"
            _write_grid_nc(
                tmp_path / f"run_{date}.nc", periods=monthrange(year, month)[1], start=date + "-01", freq="D"
            )
            if hours:
                with netCDF4.Dataset(tmp_path / f"run_{date}.nc", "a") as nc:
                    nc["time"][:] = nc["time"][:] * 24
                    nc["time"].units = nc["time"].units.replace("days", "hours")
    (case,) = scan_simulation_roots([tmp_path]).cases
    assert case.coverage_gaps == ["2001-01..2001-12"]
    assert case.time_count_kind == "estimated"
    assert case.time_count == 731
    assert case.time_end.startswith("2002-12-31")


@pytest.mark.parametrize(
    "options",
    [{"quick": True}, {"quick": True, "quick_variables": ["Streamflow", "Sensible_Heat"]}, {"sample_files": True}],
)
def test_te_and_routing_discovery(tmp_path, options):
    for label, fields in (("TE", ["CDSTM", "SENS", "LTNT", "outflw", "fldare", "rivout"]), ("TE-routing", ["outflw"])):
        for field in fields:
            step = 0.25 if field.islower() else 0.5
            path = tmp_path / label / f"YEE2_JRA-55_{field}_M2000_GLB{int(step * 100):03d}.nc"
            _write_grid_nc(path, field)
            with netCDF4.Dataset(path, "a") as nc:
                nc["time"].units = "calendar months since 2000-01-01 00:00:00 ; "
                nc["time"][:] = list(range(0, 36, 3))
                nc["lat"][:] = [10 + step * i for i in range(3)]
                nc["lon"][:] = [100 + step * i for i in range(4)]
    mixed, routing = scan_simulation_roots([tmp_path], **options).cases
    for case in (mixed, routing):
        assert (case.model, case.tim_res, case.data_groupby) == ("Todays_Earth_Global", "Month", "Year")
        assert not case.unresolved
    assert routing.grid_res == mixed.variable_overrides["Streamflow"]["grid_res"] == 0.25
    assert mixed.grid_res == 0.5


def test_te_stream_selection_prefers_land_over_routing_case_insensitively(tmp_path, monkeypatch):
    from pathlib import PureWindowsPath

    from openbench.data import sim_scanner
    from openbench.data.routing import is_routing_prefix

    routing_path = PureWindowsPath(r"C:\data\TE\YEE2_JRA-55_outflw_M2000_GLB025.nc")
    land_path = PureWindowsPath(r"C:\data\TE\YEE2_JRA-55_SENS_M2000_GLB050.nc")
    # WindowsPath sorts case-insensitively (outflw < SENS), which would pick routing first.
    assert sorted([routing_path, land_path])[0] == routing_path
    assert sorted([routing_path, land_path], key=lambda p: (is_routing_prefix(p.name), p.as_posix()))[0] == land_path

    # Emulate Windows list_nc_directory (os.path.normcase sorting) on Linux/macOS too.
    real_list = sim_scanner.list_nc_directory

    def windows_order_list(directory):
        children, names = real_list(directory)
        return children, sorted(names, key=str.lower)

    monkeypatch.setattr(sim_scanner, "list_nc_directory", windows_order_list)

    for field, step in (("outflw", 0.25), ("SENS", 0.5)):
        path = tmp_path / "TE" / f"YEE2_JRA-55_{field}_M2000_GLB{int(step * 100):03d}.nc"
        _write_grid_nc(path, field)
        with netCDF4.Dataset(path, "a") as nc:
            nc["time"].units = "calendar months since 2000-01-01 00:00:00 ; "
            nc["time"][:] = list(range(0, 36, 3))
            nc["lat"][:] = [10 + step * i for i in range(3)]
            nc["lon"][:] = [100 + step * i for i in range(4)]
    (mixed,) = scan_simulation_roots([tmp_path], quick=True, quick_variables=["Streamflow", "Sensible_Heat"]).cases
    assert mixed.grid_res == 0.5
    assert mixed.variable_overrides["Streamflow"]["grid_res"] == 0.25


def test_te_display_title_directory(tmp_path):
    root = tmp_path / "Today's Earth - Global"
    _write_grid_nc(root / "YEE2_JRA-55_outflw_M2000_GLB025.nc", "outflw")
    (case,) = scan_simulation_roots([root], quick=True).cases
    assert case.model == "Todays_Earth_Global"


@pytest.mark.parametrize("position", ["auto", "end"])
def test_scan_respects_point_metadata_and_explicit_override(tmp_path, position):
    for month in (1, 2):
        path = tmp_path / f"run_2000-{month:02d}.nc"
        _write_grid_nc(path, "FSH", periods=1, start=f"2000-{month + 1:02d}-01")
        with netCDF4.Dataset(path, "a") as nc:
            nc["FSH"].cell_methods = "time: point"
    (case,) = scan_simulation_roots([tmp_path], model_name="CLM5", sample_files=True, time_position=position).cases
    assert ("time_coordinate_mismatch" in case.unresolved) == (position == "auto")
    assert case.time_start.startswith("2000-02" if position == "auto" else "2000-01")


def test_named_annual_streams_only_probe_registered_bindings_on_export(tmp_path, monkeypatch):
    from openbench.data import sim_scanner

    root = tmp_path / "TE"
    for field in ["SENS", "outflw", "fldare", "alb", *(f"unused{i}" for i in range(10))]:
        step = 0.25 if field in ("outflw", "fldare") else 0.5
        for year in (2000, 2001):
            path = root / f"YEE2_JRA-55_{field}_M{year}_GLB{int(step * 100):03d}.nc"
            _write_grid_nc(path, field)
            with netCDF4.Dataset(path, "a") as nc:
                nc["time"].units = f"calendar months since {year}-01-01 00:00:00 ; "
                nc["time"][:] = list(range(0, 36, 3))
                nc["lat"][:] = [10 + step * i for i in range(3)]
                nc["lon"][:] = [100 + step * i for i in range(4)]
    opened = set()
    original = sim_scanner.open_nc_header

    def trace(opener, path, *args, **kwargs):
        opened.add(str(path))
        return original(opener, path, *args, **kwargs)

    monkeypatch.setattr(sim_scanner, "open_nc_header", trace)
    (case,) = scan_simulation_roots([root], sample_files=True).cases
    assert not case.unresolved and case.time_count == 24
    assert case.variable_overrides["Inundation_Area"]["grid_res"] == 0.25
    assert case.variable_overrides["Albedo"]["varname"] == "alb"
    assert len(opened) <= 10
    assert case.provenance["variables"] == "sample"
    (deep,) = scan_simulation_roots([root]).cases
    assert deep.variable_overrides == case.variable_overrides
    assert len(opened) == 28
