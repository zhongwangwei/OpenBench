"""Bound file opens and read only short coordinate slices during quick discovery."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import netCDF4
import pytest
import xarray as xr

from openbench.data.sim_scanner import scan_simulation_roots
from tests.test_sim_scanner import _write_grid_nc, _write_station_nc


@pytest.fixture
def headers_only(monkeypatch):
    opened = []
    original = netCDF4.Dataset

    class HeaderVariable:
        def __init__(self, variable):
            self.variable = variable
            self.dimensions = variable.dimensions
            self.units = getattr(variable, "units", "")
            self.calendar = getattr(variable, "calendar", "standard")
            self.reads = 0

        def __getitem__(self, index):
            self.reads += 1
            assert self.reads == 1
            assert isinstance(index, slice)
            if self.variable.name == "time":
                assert self.dimensions == ("time",)
                assert 0 < index.stop - index.start <= 3
                assert index.stop - index.start < self.variable.size
            else:
                assert self.variable.name in {"lat", "lon"} and self.dimensions == (self.variable.name,)
                assert 0 < index.stop - index.start <= 9
            return self.variable[index]

    @contextmanager
    def open_header(path, mode):
        opened.append(Path(path))
        with original(path, mode) as nc:
            yield SimpleNamespace(
                dimensions=nc.dimensions,
                variables={k: HeaderVariable(v) for k, v in nc.variables.items()},
                station_id=getattr(nc, "station_id", None),
            )

    monkeypatch.setattr(netCDF4, "Dataset", open_header)
    monkeypatch.setattr(xr, "open_dataset", lambda *a, **k: pytest.fail("Unexpected xarray open"))
    return opened


def test_quick_annual_files(tmp_path, request):
    history = tmp_path / "CaseA" / "history"
    first = history / "QFLX_EVAP_TOT_1980.nc"
    _write_grid_nc(first)
    for year in range(1981, 2026):
        (history / f"QFLX_EVAP_TOT_{year}.nc").hardlink_to(first)
    opened = request.getfixturevalue("headers_only")
    (case,) = scan_simulation_roots([tmp_path], quick=True, model_name="CoLM2024").cases
    assert opened == [first]
    assert case.label == "CaseA"
    assert case.data_type == "grid"
    assert case.grid_res == 0.5
    assert case.data_groupby == "Year"
    assert case.tim_res == "Month"
    assert case.years == [1980, 2025]
    assert case.prefix == "QFLX_EVAP_TOT_"
    assert case.variables == ["QFLX_EVAP_TOT"]
    assert case.variable_metadata[0]["unit"] == "mm day-1"
    assert case.time_count is None


def test_quick_multi_stream_limits_override_probes(tmp_path, request):
    for name in ("QFLX_EVAP_TOT", "QSOIL", "TSA", "TSOI", "TV", "ZWT"):
        _write_grid_nc(tmp_path / f"{name}_2000.nc", var_name=name)
    opened = request.getfixturevalue("headers_only")
    (case,) = scan_simulation_roots([tmp_path], quick=True, model_name="CLM5").cases
    assert len(opened) == len(set(opened)) == 3
    assert case.variables == ["QFLX_EVAP_TOT", "QSOIL", "TSA"]
    assert case.provenance["variables"] == "sample"
    assert case.variable_overrides["Water_Table_Depth"]["prefix"] == "ZWT_"


def test_quick_date_folders(tmp_path, request):
    tmp_path = tmp_path / "CaseA"
    for year in range(2000, 2006):
        _write_grid_nc(tmp_path / str(year) / "history.nc")
    opened = request.getfixturevalue("headers_only")
    (case,) = scan_simulation_roots([tmp_path], quick=True).cases
    assert len(opened) == 1
    assert case.years == [2000, 2005]
    assert case.data_groupby == "Year"
    assert case.station_layout is None


def test_quick_nested_stations(tmp_path, request):
    for site in ("Loobos", "Hyytiala", "Tundra", "Forest", "Forest2"):
        _write_station_nc(tmp_path / site / "history" / f"{site}_2000.nc", site_id=site)
    opened = request.getfixturevalue("headers_only")
    (case,) = scan_simulation_roots([tmp_path], quick=True).cases
    assert len(opened) == len(set(opened)) <= 3
    assert case.station_layout == "nested_single"
    assert case.data_type == "stn"
    assert case.variables == ["QFLX_EVAP_TOT"]
    assert case.time_start is None
    assert case.provenance["variables"] == "sample"


def test_quick_separate_flat_stations(tmp_path, request):
    for case_name, site in (("CaseA", "US-AAA"), ("CaseB", "US-BBB")):
        _write_station_nc(tmp_path / case_name / f"{site}_2000.nc", site_id=site)
    opened = request.getfixturevalue("headers_only")
    cases = scan_simulation_roots([tmp_path], quick=True).cases
    assert [case.label for case in cases] == ["CaseA", "CaseB"]
    assert len(opened) == 2


@pytest.mark.parametrize("sample_first", [True, False])
def test_quick_header_cache_upgrades_spacing_on_demand(tmp_path, request, sample_first):
    from openbench.data.sim_scanner import _SCAN_CACHE, _quick_header

    path = tmp_path / "grid.nc"
    _write_grid_nc(path)
    opened = request.getfixturevalue("headers_only")
    token = _SCAN_CACHE.set({"quick": True})
    try:
        first = _quick_header(path, sample_spacing=sample_first)
        assert first.get("detected_grid_res") == (0.5 if sample_first else None)
        for sample in (True, False, True):
            assert _quick_header(path, sample_spacing=sample)["detected_grid_res"] == 0.5
        assert opened == [path] * (1 if sample_first else 2)
    finally:
        _SCAN_CACHE.reset(token)


@pytest.mark.parametrize("allow_partial", [False, True])
def test_dropped_stations_do_not_replace_a_valid_list_without_consent(tmp_path, monkeypatch, allow_partial):
    import pandas as pd

    from openbench.data.sim_scanner import SimulationCase, SimulationScanResult, materialize_station_cases

    case = SimulationCase(label="demo", root_dir=tmp_path, model="CoLM", depth=0, station_layout="flat")
    result = SimulationScanResult(roots=[tmp_path], cases=[case])
    csv = tmp_path / "demo" / "demo_stations.csv"
    csv.parent.mkdir()
    original = "ID\nsite_a\nsite_b\n"
    csv.write_text(original)
    monkeypatch.setattr(
        "openbench.data.station_scanner.scan_station_sim_dir",
        lambda *a, **kw: (pd.DataFrame({"ID": ["site_a"]}), ["site_b"]),
    )
    materialize_station_cases(result, tmp_path, allow_partial=allow_partial)
    assert case.station_dropped_sites == ["site_b"] and case.station_count == 1
    if allow_partial:
        assert csv.read_text() == "ID\nsite_a\n"
        assert case.fulllist == csv and not result.unresolved
    else:
        assert csv.read_text() == original
        assert case.fulllist is None and "fulllist" not in case.provenance
        assert result.unresolved == [case] and "station_partial" in case.unresolved


@pytest.mark.parametrize("bad_name", ["AAA_bad.nc", "QFLX_EVAP_TOT_1999.nc"])
def test_quick_falls_back_to_first_readable_file(tmp_path, request, bad_name):
    broken = tmp_path / bad_name
    broken.write_bytes(b"broken")
    usable = tmp_path / "QFLX_EVAP_TOT_2000.nc"
    _write_grid_nc(usable)
    _write_grid_nc(tmp_path / "QFLX_EVAP_TOT_2001.nc")
    opened = request.getfixturevalue("headers_only")

    (case,) = scan_simulation_roots([tmp_path], quick=True, model_name="CLM5").cases
    assert opened == [broken, usable]
    assert case.prefix == "QFLX_EVAP_TOT_"
    assert (case.data_type, case.grid_res, case.tim_res) == ("grid", 0.5, "Month")
    assert case.variables == ["QFLX_EVAP_TOT"]
    assert not case.unresolved


def test_quick_stops_after_three_broken_headers(tmp_path, request):
    for year in range(1995, 2000):
        (tmp_path / f"QFLX_EVAP_TOT_{year}.nc").write_bytes(b"broken")
    _write_grid_nc(tmp_path / "QFLX_EVAP_TOT_2000.nc")
    opened = request.getfixturevalue("headers_only")
    (case,) = scan_simulation_roots([tmp_path], quick=True, model_name="CLM5").cases
    assert len(opened) == len(set(opened)) == 3
    assert "unreadable_headers" in case.unresolved


@pytest.mark.parametrize(("evap", "lai"), [("QFLX_EVAP_TOT_", "TLAI_"), ("hist.h0.", "hist.h1.")])
def test_quick_infers_spatial_and_temporal_overrides_from_bounded_samples(tmp_path, request, evap, lai):
    first = tmp_path / f"{evap}2000.nc"
    other = tmp_path / f"{lai}2000.nc"
    _write_grid_nc(first)
    _write_grid_nc(other, var_name="TLAI", freq="D", periods=366)
    with netCDF4.Dataset(other, "r+") as nc:
        nc.variables["lat"][:] = [10.0, 10.25, 10.5]
    opened = request.getfixturevalue("headers_only")

    (case,) = scan_simulation_roots([tmp_path], quick=True, model_name="CLM5").cases
    assert opened == [first, other]
    assert (case.grid_res, case.tim_res) == (0.5, "Month")
    assert case.variable_overrides["Evapotranspiration"]["prefix"] == evap
    assert case.variable_overrides["Leaf_Area_Index"] == {"prefix": lai, "grid_res": 0.25, "tim_res": "Day"}
    assert "variable_stream_inconsistent" in case.unresolved


def test_quick_infers_each_stream_grouping_and_type(tmp_path, request):
    _write_grid_nc(tmp_path / "QFLX_EVAP_TOT_2000.nc")
    _write_station_nc(tmp_path / "TLAI_2000-01.nc", var_name="TLAI", freq="D", periods=31)
    opened = request.getfixturevalue("headers_only")
    (case,) = scan_simulation_roots([tmp_path], quick=True, model_name="CLM5").cases
    assert len(opened) == 2
    assert case.data_groupby == "Year" and case.tim_res == "Month"
    assert case.variable_overrides["Leaf_Area_Index"] == {
        "prefix": "TLAI_",
        "data_groupby": "Month",
        "tim_res": "Day",
        "data_type": "stn",
    }
    assert "variable_stream_inconsistent" in case.unresolved


@pytest.mark.parametrize("selected_count", [2, 4])
def test_quick_prefers_requested_streams_and_flags_unchecked_ones(tmp_path, request, selected_count):
    for name in ("QFLX_EVAP_TOT", "QSOIL", "TLAI", "ZWT"):
        _write_grid_nc(tmp_path / f"{name}_2000.nc", var_name=name)
    opened = request.getfixturevalue("headers_only")
    selected = ["Evapotranspiration", "Water_Table_Depth", "Leaf_Area_Index", "Ground_Evaporation"]
    (case,) = scan_simulation_roots(
        [tmp_path], quick=True, model_name="CLM5", quick_variables=selected[:selected_count]
    ).cases
    assert len(opened) == len(set(opened)) == 3
    if selected_count == 2:
        assert tmp_path / "ZWT_2000.nc" in opened
        assert not case.unresolved
    else:
        assert case.provenance["unsampled_streams"] == "ZWT_2000.nc"
        assert not case.unresolved


@pytest.mark.parametrize("unseen", [False, True])
def test_quick_never_guesses_ambiguous_or_unsampled_history_stream(tmp_path, request, unseen):
    names = ["QFLX_EVAP_TOT", "QSOIL", "ZWT", "TLAI"] if unseen else ["QFLX_EVAP_TOT", "TLAI", "TLAI"]
    for i, name in enumerate(names):
        _write_grid_nc(tmp_path / f"hist.h{i}.2000.nc", var_name=name)
    opened = request.getfixturevalue("headers_only")
    (case,) = scan_simulation_roots(
        [tmp_path], model_name="CLM5", quick=True, quick_variables=["Leaf_Area_Index"]
    ).cases
    assert len(opened) == len(set(opened)) == 3
    assert "Leaf_Area_Index" not in case.variable_overrides
    assert "unverified_streams" in case.unresolved


@pytest.mark.parametrize("quick", [True, False])
def test_stream_routing_uses_header_even_without_a_field_in_filename(tmp_path, quick):
    for i, name in enumerate(["QFLX_EVAP_TOT", "TLAI"]):
        _write_grid_nc(tmp_path / f"hist.h{i}.2000.nc", var_name=name)
    (case,) = scan_simulation_roots(
        [tmp_path], model_name="CLM5", quick=quick, quick_variables=["Leaf_Area_Index"]
    ).cases
    assert not case.unresolved
    assert case.variable_overrides["Evapotranspiration"]["prefix"] == "hist.h0."
    assert case.variable_overrides["Leaf_Area_Index"]["prefix"] == "hist.h1."


@pytest.mark.parametrize("frequency, expected", [("8D", "8Day"), ("D", "Day"), ("6h", "6Hour")])
def test_quick_distinguishes_same_length_time_coordinates(tmp_path, request, frequency, expected):
    _write_grid_nc(tmp_path / "hist.h0.2000.nc")
    _write_grid_nc(tmp_path / "hist.h1.2000.nc", var_name="TLAI", freq=frequency, periods=12)
    opened = request.getfixturevalue("headers_only")
    (case,) = scan_simulation_roots(
        [tmp_path], model_name="CLM5", quick=True, quick_variables=["Evapotranspiration", "Leaf_Area_Index"]
    ).cases
    assert len(opened) == len(set(opened)) == 2
    assert case.tim_res == "Month"
    assert case.variable_overrides["Leaf_Area_Index"]["tim_res"] == expected
    assert "variable_stream_inconsistent" in case.unresolved


@pytest.mark.parametrize("frequency", ["7D", "11D"])
def test_quick_does_not_guess_unsupported_cadence_from_equal_counts(tmp_path, request, frequency):
    _write_grid_nc(tmp_path / "hist.h0.2000.nc")
    _write_grid_nc(tmp_path / "hist.h1.2000.nc", var_name="TLAI", freq=frequency, periods=12)
    opened = request.getfixturevalue("headers_only")
    (case,) = scan_simulation_roots(
        [tmp_path], model_name="CLM5", quick=True, quick_variables=["Evapotranspiration", "Leaf_Area_Index"]
    ).cases
    assert len(opened) == len(set(opened)) == 2
    assert "unverified_streams" in case.unresolved


@pytest.mark.parametrize("last_frequency", ["MS", "8D"])
def test_quick_checks_only_selected_compute_dependencies(tmp_path, request, last_frequency):
    for i, (name, freq) in enumerate([("TLAI", "D"), ("FSR", "MS"), ("FSDS", last_frequency)]):
        _write_grid_nc(tmp_path / f"hist.h{i}.2000.nc", var_name=name, freq=freq, periods=12)
    opened = request.getfixturevalue("headers_only")
    (case,) = scan_simulation_roots([tmp_path], model_name="CLM5", quick=True, quick_variables=["Surface_Albedo"]).cases
    assert len(opened) == len(set(opened)) == 3
    assert case.tim_res == "Month"
    assert case.variable_overrides["Surface_Albedo"] == {"prefix": "", "suffix": ""}
    assert case.unresolved == ([] if last_frequency == "MS" else ["variable_stream_inconsistent"])


def test_quick_rebases_grouping_and_years_on_nonfirst_selected_stream(tmp_path, request):
    _write_grid_nc(tmp_path / "hist.h0.1998.nc")
    _write_grid_nc(tmp_path / "hist.h1.2000-01.nc", var_name="TLAI", freq="D", periods=31)
    opened = request.getfixturevalue("headers_only")
    (case,) = scan_simulation_roots(
        [tmp_path], model_name="CLM5", quick=True, quick_variables=["Leaf_Area_Index"]
    ).cases
    assert len(opened) == len(set(opened)) == 2
    assert case.tim_res == "Day" and case.data_groupby == "Month" and case.prefix == "hist.h1."
    assert case.years == [2000, 2000]
    assert not case.unresolved


@pytest.mark.parametrize("periods", [3, 12])
def test_quick_time_sample_respects_cf_units_calendar_and_never_reads_entire_axis(tmp_path, request, periods):
    import numpy as np

    path = tmp_path / "hist.h0.2000.nc"
    _write_grid_nc(path, periods=periods)
    with netCDF4.Dataset(path, "r+") as nc:
        time = nc.variables["time"]
        time.units = "hours since 2000-02-30"
        time.calendar = "360_day"
        time[:] = np.arange(periods) * 8 * 24

    opened = request.getfixturevalue("headers_only")
    (case,) = scan_simulation_roots([tmp_path], model_name="CLM5", quick=True).cases
    assert opened == [path]
    assert case.tim_res == "8Day"


@pytest.mark.parametrize("mismatch", [True, False])
def test_quick_compares_grids_within_each_selected_computation(tmp_path, request, mismatch):
    # TLAI is independent. Only FSR and FSDS must share the albedo grid.
    for i, (name, spacing) in enumerate([("TLAI", 0.5), ("FSR", 0.25), ("FSDS", 0.5 if mismatch else 0.25)]):
        path = tmp_path / f"hist.h{i}.2000.nc"
        _write_grid_nc(path, var_name=name)
        with netCDF4.Dataset(path, "r+") as nc:
            nc.variables["lat"][:] = [10.0, 10.0 + spacing, 10.0 + 2 * spacing]
    opened = request.getfixturevalue("headers_only")
    (case,) = scan_simulation_roots(
        [tmp_path], model_name="CLM5", quick=True, quick_variables=["Leaf_Area_Index", "Surface_Albedo"]
    ).cases
    assert len(opened) == len(set(opened)) == 3
    if mismatch:
        assert "variable_stream_inconsistent" in case.unresolved
    else:
        assert not case.unresolved
        assert case.grid_res == 0.5
        assert case.variable_overrides["Surface_Albedo"]["grid_res"] == 0.25


@pytest.mark.parametrize("kind", ["unsupported_step", "irregular", "unsupported_calendar", "no_units", "climatology"])
def test_quick_single_stream_never_defaults_unsupported_cf_cadence_to_model_month(tmp_path, request, kind):
    path = tmp_path / "TLAI_2000.nc"
    _write_grid_nc(path, var_name="TLAI", freq="7D" if kind in {"unsupported_step", "climatology"} else "MS")
    with netCDF4.Dataset(path, "r+") as nc:
        time = nc.variables["time"]
        if kind == "irregular":
            time[2] = time[1] + 8
        if kind == "unsupported_calendar":
            time.calendar = "unknown_calendar"
        if kind == "no_units":
            time.delncattr("units")

    opened = request.getfixturevalue("headers_only")
    (case,) = scan_simulation_roots(
        [tmp_path],
        model_name="CLM5",
        quick=True,
        quick_variables=["Leaf_Area_Index"],
        climatology="month" if kind == "climatology" else "off",
    ).cases
    assert opened == [path]
    if kind in {"climatology", "no_units"}:
        assert not case.unresolved
        assert case.tim_res == ("climatology-month" if kind == "climatology" else "Month")
    else:
        assert "unverified_streams" in case.unresolved


def test_quick_te_prefers_requested_streams_and_ignores_empty_placeholders(tmp_path, request):
    case_dir = tmp_path / "Todays_Earth_Global"
    for field, step in (("alb", 0.5), ("evap", 0.5), ("LTNT", 0.5), ("SENS", 0.5), ("outflw", 0.25)):
        path = case_dir / f"YEE2_JRA-55_{field}_M2004_GLB{int(step * 100):03d}.nc"
        _write_grid_nc(path, var_name=field, freq="MS", periods=12)
        with netCDF4.Dataset(path, "r+") as nc:
            nc["lat"][:] = [10 + step * i for i in range(3)]
            nc["lon"][:] = [100 + step * i for i in range(4)]

    opened = request.getfixturevalue("headers_only")
    (case,) = scan_simulation_roots(
        [tmp_path],
        quick=True,
        quick_variables=["Evapotranspiration", "Latent_Heat", "Sensible_Heat", "Gross_Primary_Productivity"],
    ).cases
    assert len(opened) == len(set(opened))
    assert len(opened) <= 4  # _station_collection_info may probe one extra non-selected file on Windows normcase order
    assert {
        "YEE2_JRA-55_LTNT_M2004_GLB050.nc",
        "YEE2_JRA-55_SENS_M2004_GLB050.nc",
        "YEE2_JRA-55_evap_M2004_GLB050.nc",
    } <= {path.name for path in opened}
    assert "unverified_streams" not in case.unresolved
    assert not case.provenance.get("unsampled_streams")
    assert case.grid_res == 0.5
    assert not case.unresolved
