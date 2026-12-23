"""Native MPAS stream layout and cadence, independent of file grouping."""

from datetime import datetime, timedelta

import netCDF4
import numpy as np
import pytest

from openbench.data import mpas_discovery as discovery
from openbench.util._nc_paths import netcdf_write_path


def _stream(root, name="diag", hours=6, count=3):
    for i in range(count):
        date = datetime(2001, 1, 1) + timedelta(hours=i * hours)
        path = root / f"{name}.{date:%Y-%m-%d_%H.%M.%S}.nc"
        with netcdf_write_path(path) as tmp, netCDF4.Dataset(tmp, "w") as nc:
            nc.createDimension("nCells", 5)
            nc.createDimension("Time", 1)
            nc.createDimension("StrLen", 64)
            xtime = nc.createVariable("xtime", "S1", ("Time", "StrLen"))
            xtime[0] = np.frombuffer(f"{date:%Y-%m-%d_%H:%M:%S}".ljust(64).encode(), dtype="S1")
            nc.createVariable("t2m", "f4", ("Time", "nCells"))


@pytest.mark.parametrize("field,wrong", [("tim_res", "Day"), ("data_groupby", "Month")])
def test_declared_stream_must_match_observed_layout(tmp_path, field, wrong):
    _stream(tmp_path)
    with pytest.raises(ValueError, match=f"diag.{field}"):
        discovery.discover_mpas(tmp_path, {"DIAG": {field: wrong}})
    actual = discovery.discover_mpas(tmp_path, {"diag": {"tim_res": "6Hour", "data_groupby": "day"}})
    assert actual["diag"]["tim_res"] == "6Hour"


def _river(root, date="2001-01", dates=(0, 24, 48), case="experiment_2001"):
    folder = root / "land-decade" / case / "history"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{case}_hist_unitcat_{date}.nc"
    with netcdf_write_path(path) as tmp, netCDF4.Dataset(tmp, "w") as nc:
        nc.createDimension("time", len(dates))
        t = nc.createVariable("time", "i4", ("time",))
        t.units = "hours since 2001-01-01 12:00:00"
        t[:] = dates
        nc.createVariable("f_discharge", "f4", ("time",))


def test_native_streams_have_independent_frequencies(tmp_path, monkeypatch):
    _stream(tmp_path, count=9)
    _stream(tmp_path, "history", 24, count=5)
    for month in range(1, 6):
        _river(
            tmp_path,
            f"2001-{month:02}",
            tuple((datetime(2001, month, 1) - datetime(2001, 1, 1)).days * 24 + i * 24 for i in range(3)),
        )
    (tmp_path / "restart.2001-01-01_00.00.00.nc").touch()
    opened = []
    original = discovery.open_nc_header

    def record(opener, path):
        opened.append(path)
        return original(opener, path)

    monkeypatch.setattr(discovery, "open_nc_header", record)
    streams = discovery.discover_mpas(tmp_path)
    assert len(opened) <= 9
    assert set(streams) == {"diag", "history", "riverlake"}
    assert streams["diag"]["tim_res"] == "6Hour"
    assert streams["diag"]["prefix"] == "diag."
    assert streams["diag"]["suffix"] == ""
    assert streams["diag"]["sub_dir"] == "."
    assert streams["diag"]["files"] == sorted(tmp_path.resolve().glob("diag.*.nc"))
    assert streams["history"]["tim_res"] == "Day"
    river = streams["riverlake"]
    assert river["sub_dir"] == "land-decade/experiment_2001/history"
    assert river["prefix"] == "experiment_2001_hist_unitcat_"
    assert "f_discharge" in river["variables"]
    assert (river["tim_res"], river["data_groupby"]) == ("Day", "Month")


@pytest.mark.parametrize(
    "date,dates,frequency,group",
    [
        ("2001", (0, 31 * 24, 59 * 24), "Month", "Year"),
        ("2001-02-03", (0, 1, 2), "Hour", "Day"),
        ("2001-01", (0, 3, 6), "3Hour", "Month"),
    ],
)
def test_river_group_independent_from_cadence(tmp_path, date, dates, frequency, group):
    _stream(tmp_path, hours=3)
    _river(tmp_path, date, dates)
    out = discovery.discover_mpas(tmp_path)
    assert out["diag"]["tim_res"] == "3Hour"
    assert (out["riverlake"]["tim_res"], out["riverlake"]["data_groupby"]) == (frequency, group)


def test_singleton_uses_namelist_only_as_hint(tmp_path):
    _stream(tmp_path)
    _river(tmp_path, dates=(0,))
    with pytest.raises(ValueError, match="riverlake"):
        discovery.discover_mpas(tmp_path)
    (tmp_path / "land-decade" / "colm.nml").write_text("&nl\n DEF_HIST_FREQ='MONTHLY'\n/\n")
    assert discovery.discover_mpas(tmp_path)["riverlake"]["tim_res"] == "Month"


def test_multiple_river_cases_are_ambiguous(tmp_path):
    _stream(tmp_path)
    _river(tmp_path)
    _river(tmp_path, case="competing")
    with pytest.raises(ValueError, match="riverlake"):
        discovery.discover_mpas(tmp_path)


def test_no_false_positives(tmp_path):
    _river(tmp_path)
    with netCDF4.Dataset(tmp_path / "history.2001-01-01_00.00.00.nc", "w") as nc:
        nc.createDimension("time", 1)
    assert discovery.discover_mpas(tmp_path) == {}


def test_unsupported_steps_are_not_guessed(tmp_path):
    _stream(tmp_path)
    _river(tmp_path, dates=(0, 2, 4))
    with pytest.raises(ValueError, match="riverlake"):
        discovery.discover_mpas(tmp_path)


def test_single_mpas_file_can_use_streams_interval(tmp_path):
    _stream(tmp_path, count=1)
    with pytest.raises(ValueError, match="diag"):
        discovery.discover_mpas(tmp_path)
    (tmp_path / "streams.atmosphere").write_text(
        '<streams><stream filename_template="diag.$Y-$M-$D_$h.$m.$s.nc" output_interval="03:00:00"/></streams>'
    )
    assert discovery.discover_mpas(tmp_path)["diag"]["tim_res"] == "3Hour"


def test_missing_river_time_units(tmp_path):
    _stream(tmp_path)
    _river(tmp_path)
    with netCDF4.Dataset(next(tmp_path.glob("land-*/*/history/*.nc")), "a") as nc:
        del nc["time"].units
    with pytest.raises(ValueError, match="riverlake"):
        discovery.discover_mpas(tmp_path)


def test_mpas_timestamp_mismatch(tmp_path):
    _stream(tmp_path)
    (tmp_path / "diag.2001-01-01_12.00.00.nc").rename(tmp_path / "diag.2001-01-01_18.00.00.nc")
    with pytest.raises(ValueError, match="xtime"):
        discovery.discover_mpas(tmp_path)


def _multi(path, start, count, step=6):
    path.parent.mkdir(parents=True, exist_ok=True)
    with netcdf_write_path(path) as tmp, netCDF4.Dataset(tmp, "w") as nc:
        nc.createDimension("nCells", 5)
        nc.createDimension("Time", count)
        xtime = nc.createVariable("xtime", str, ("Time",))
        for i in range(count):
            xtime[i] = (start + timedelta(hours=step * i)).strftime("%Y-%m-%d_%H:%M:%S")
        nc.createVariable("t2m", "f4", ("Time", "nCells"))


def test_multirecord_custom_xml_and_layout(tmp_path):
    path = tmp_path / "output" / "china_2001-01_diag.nc"
    _multi(path, datetime(2001, 1, 1), 4)
    (tmp_path / "streams.atmosphere").write_text(
        '<streams><stream name="diagnostics" filename_template="output/china_$Y-$M_diag.nc"/></streams>'
    )
    assert discovery.has_native_snapshots(tmp_path)
    stream = discovery.discover_mpas(tmp_path)["diag"]
    assert (stream["tim_res"], stream["data_groupby"]) == ("6Hour", "Month")
    assert stream["multi_record"]
    assert stream["first_time"] == discovery.filename_time(path, stream) == datetime(2001, 1, 1)
    assert stream["last_time"] == datetime(2001, 1, 1, 18)
    assert (stream["prefix"], stream["suffix"]) == ("china_", "_diag")
    (tmp_path / "streams.atmosphere").unlink()
    out = discovery.discover_mpas(tmp_path, {"diag": {"sub_dir": "output", "prefix": "china_", "suffix": "_diag"}})
    assert out["diag"] == stream


def test_mpas_colon_dates_and_nonmonotonic(tmp_path):
    _stream(tmp_path)
    import os

    if os.name != "nt":
        for f in tmp_path.glob("diag.*"):
            f.rename(f.with_name(f.name[:16] + f.name[16:-3].replace(".", ":") + ".nc"))
    info = discovery.discover_mpas(tmp_path)["diag"]
    assert not info["multi_record"]
    assert info["last_time"] == datetime(2001, 1, 1, 12)
    assert discovery.filename_time(info["files"][1], info) == datetime(2001, 1, 1, 6)
    _multi(tmp_path / "history.2001.nc", datetime(2001, 1, 1), 2, step=0)
    with pytest.raises(ValueError, match="xtime"):
        discovery.discover_mpas(tmp_path)


def test_custom_river_root_and_namelist(tmp_path):
    _stream(tmp_path)
    _river(tmp_path)
    d = tmp_path / "river" / "example" / "history"
    d.mkdir(parents=True)
    next(tmp_path.glob("land-*/*/history/*.nc")).rename(d / "case_hist_unitcat_2001-01.nc")
    (tmp_path / "land-decade" / "colm.nml").write_text("&nl\n DEF_dir_output='river', DEF_CASE_NAME='example'\n/\n")
    river = discovery.discover_mpas(tmp_path)["riverlake"]
    assert river["sub_dir"] == "river/example/history"
    (tmp_path / "land-decade" / "colm.nml").unlink()
    (d / "case_hist_unitcat_2001-01.nc").rename(d / "custom.2001-01.flow.nc")
    out = discovery.discover_mpas(
        tmp_path, {"riverlake": {"sub_dir": "river/example/history", "prefix": "custom.", "suffix": ".flow"}}
    )
    assert out["riverlake"]["data_groupby"] == "Month"
    assert out["riverlake"]["tim_res"] == "Day"


def test_multi_full_timestamp_monthly_container(tmp_path):
    for month, days in ((1, 31), (2, 28)):
        first = datetime(2001, month, 1)
        _multi(tmp_path / f"diag.{first:%Y-%m-%d_%H.%M.%S}.nc", first, days * 4)
    info = discovery.discover_mpas(tmp_path)["diag"]
    assert (info["data_groupby"], info["tim_res"]) == ("Month", "6Hour")
    assert info["last_time"] == datetime(2001, 2, 28, 18)


def test_undated_single_file_explicit_prefix(tmp_path):
    _multi(tmp_path / "atmos.nc", datetime(2001, 1, 1), 8)
    info = discovery.discover_mpas(tmp_path, {"diag": {"prefix": "atmos"}})["diag"]
    assert info["data_groupby"] == "Single"
    assert discovery.filename_time(info["files"][0], info) is None


def test_reject_ambiguous_group_alignment(tmp_path):
    _multi(tmp_path / "diag.2001-02.nc", datetime(2001, 1, 1), 4)
    with pytest.raises(ValueError, match="xtime"):
        discovery.discover_mpas(tmp_path)


@pytest.mark.parametrize("bad", ["2001-01-01", "wrong", "2001-01-01_00:00:00Z"])
def test_unsupported_xtime(tmp_path, bad):
    path = tmp_path / "diag.2001.nc"
    _multi(path, datetime(2001, 1, 1), 4)
    with netCDF4.Dataset(path, "a") as nc:
        nc["xtime"][1] = bad
        with pytest.raises(ValueError, match="xtime"):
            discovery.read_xtime(nc)


def test_inexact_subdaily_interval_is_not_rounded(tmp_path):
    _stream(tmp_path)
    _river(tmp_path)
    path = next(tmp_path.glob("land-*/*/history/*.nc"))
    with netCDF4.Dataset(path, "a") as nc:
        nc["time"].units = "minutes since 2001-01-01"
        nc["time"][:] = [0, 330, 660]
    with pytest.raises(ValueError, match="riverlake"):
        discovery.discover_mpas(tmp_path)


def test_configured_template_with_no_files_is_not_case(tmp_path):
    (tmp_path / "streams.atmosphere").write_text(
        '<streams><stream name="diagnostics" filename_template="nested/temp_$Y.nc"/></streams>'
    )
    assert not discovery.has_native_snapshots(tmp_path)


def test_nml_hint_does_not_override_observed_frequency(tmp_path):
    _stream(tmp_path)
    _river(tmp_path)
    (tmp_path / "land-decade" / "colm.nml").write_text("&nl\n DEF_HIST_FREQ='MONTHLY'\n/\n")
    assert discovery.discover_mpas(tmp_path)["riverlake"]["tim_res"] == "Day"


def test_cannot_escape_case_directory(tmp_path):
    root = tmp_path / "mpas"
    root.mkdir()
    _stream(root)
    with pytest.raises(ValueError, match="outside case root"):
        discovery.discover_mpas(root, {"riverlake": {"sub_dir": "../other"}})


def test_time_resolution_across_single_record_river_files(tmp_path):
    _stream(tmp_path)
    for month, offset in enumerate((0, 31 * 24, 59 * 24), start=1):
        _river(tmp_path, f"2001-{month:02}", (offset,))
    info = discovery.discover_mpas(tmp_path)["riverlake"]
    assert (info["tim_res"], info["data_groupby"]) == ("Month", "Month")


def test_explicit_river_stream_cannot_use_interpolated_main_history(tmp_path):
    _stream(tmp_path)
    _river(tmp_path)
    with pytest.raises(ValueError, match="main history"):
        discovery.discover_mpas(tmp_path, {"riverlake": {"prefix": "experiment_2001_hist_"}})


def test_selected_atmosphere_ignores_unrelated_streams(tmp_path, monkeypatch):
    _stream(tmp_path)
    (tmp_path / "history.2001.nc").write_bytes(b"not an atmospheric file")
    (tmp_path / "streams.atmosphere").write_text(
        '<streams><stream name="history" filename_template="history.$Y.nc"/>'
        '<stream name="history" filename_template="other.$Y.nc"/></streams>'
    )
    monkeypatch.setattr(discovery, "_river_folders", lambda *_: pytest.fail("unrequested river lookup"))
    assert set(discovery.discover_mpas(tmp_path, None, {"diag"})) == {"diag"}
    with pytest.raises(ValueError, match="Ambiguous MPAS history"):
        discovery.discover_mpas(tmp_path)


def test_selected_river_uses_only_explicit_folder(tmp_path, monkeypatch):
    _river(tmp_path)
    folder = "land-decade/experiment_2001/history"
    (tmp_path / "streams.atmosphere").write_text("broken")
    (tmp_path / "diag.2001.nc").write_bytes(b"broken")
    (tmp_path / folder / "._experiment_2001_hist_unitcat_2001-02.nc").touch()
    original = discovery.os.listdir

    def check_path(path):
        assert path == (tmp_path / folder).resolve()
        return original(path)

    monkeypatch.setattr(discovery.os, "listdir", check_path)
    monkeypatch.setattr(discovery, "_river_folders", lambda *_: pytest.fail("unrequested namelist lookup"))
    layouts = {"riverlake": {"sub_dir": folder}}
    assert discovery.discover_mpas(tmp_path, layouts, set()) == {}
    out = discovery.discover_mpas(tmp_path, layouts, {"riverlake"})
    assert set(out) == {"riverlake"}
    assert out["riverlake"]["tim_res"] == "Day"


def test_selected_river_preserves_singleton_fallback_and_path_checks(tmp_path):
    _river(tmp_path, dates=(0,))
    (tmp_path / "land-decade" / "colm.nml").write_text("&nl\n DEF_HIST_FREQ='MONTHLY'\n/\n")
    for layouts in (None, {"riverlake": {"sub_dir": "land-decade/experiment_2001/history"}}):
        out = discovery.discover_mpas(tmp_path, layouts, {"riverlake"})
        assert out["riverlake"]["tim_res"] == "Month"
    with pytest.raises(ValueError, match="outside case root"):
        discovery.discover_mpas(tmp_path, {"riverlake": {"sub_dir": "../other"}}, {"riverlake"})


def test_ambiguous_mpas_case_does_not_abort_sibling_scan(tmp_path):
    from openbench.data.sim_scanner import scan_simulation_roots

    bad = tmp_path / "broken_mpas"
    bad.mkdir()
    (bad / "streams.atmosphere").write_text("<streams/>")
    _multi(bad / "diag.2001-01-01_00.00.00.nc", datetime(2001, 1, 1), 2)
    (bad / "a.init.nc").touch()
    (bad / "b.init.nc").touch()
    good = tmp_path / "good_case"
    good.mkdir()
    _multi(good / "diag.2001-01-01_00.00.00.nc", datetime(2001, 1, 1), 1)
    result = scan_simulation_roots([tmp_path], quick=True)
    unresolved = {c.label: c.unresolved for c in result.unresolved}
    assert "broken_mpas" in unresolved
    assert any("init.nc" in msg for msg in unresolved["broken_mpas"])


def test_mpas_resolution_does_not_advertise_unsupported_8day():
    assert discovery._resolution(192 * 3600) is None


def test_corrupted_mpas_diag_and_streams_xml_do_not_abort_sibling_scan(tmp_path):
    from openbench.data.sim_scanner import scan_simulation_roots

    bad_nc = tmp_path / "bad_diag_mpas"
    bad_nc.mkdir()
    (bad_nc / "streams.atmosphere").write_text("<streams/>")
    (bad_nc / "diag.2001-01-01_00.00.00.nc").write_bytes(b"not a netcdf")

    bad_xml = tmp_path / "bad_xml_mpas"
    bad_xml.mkdir()
    (bad_xml / "streams.atmosphere").write_text("<streams><unclosed")

    good = tmp_path / "good_case"
    good.mkdir()
    _multi(good / "diag.2001-01-01_00.00.00.nc", datetime(2001, 1, 1), 1)

    result = scan_simulation_roots([tmp_path], quick=True)
    unresolved = {c.label: c for c in result.unresolved}
    assert "bad_diag_mpas" in unresolved
    assert "bad_xml_mpas" in unresolved
    assert unresolved["bad_diag_mpas"].provenance.get("unresolved_detail")
    assert unresolved["bad_xml_mpas"].provenance.get("unresolved_detail")


def test_mpas_ambiguous_riverlake_exposes_routing_choices_for_prefix_selection(tmp_path):
    from openbench.cli.sim import _select_routing_sources
    from openbench.data.sim_scanner import scan_simulation_roots

    case = tmp_path / "mpas_case"
    case.mkdir()
    (case / "streams.atmosphere").write_text("<streams/>")
    _multi(case / "diag.2001-01-01_00.00.00.nc", datetime(2001, 1, 1), 2)
    (case / "x1.init.nc").touch()
    hist = case / "land-decade" / "exp" / "history"
    hist.mkdir(parents=True)
    for prefix in ("exp_hist_unitcat_", "exp_hist_cama_"):
        path = hist / f"{prefix}2001-01.nc"
        with netCDF4.Dataset(path, "w") as nc:
            nc.createDimension("time", 2)
            nc.createDimension("lat", 1)
            nc.createDimension("lon", 1)
            t = nc.createVariable("time", "f8", ("time",))
            t.units = "days since 2001-01-01"
            t[:] = [0, 1]
            vname = "outflw" if "cama" in prefix else "f_discharge"
            nc.createVariable(vname, "f4", ("time", "lat", "lon"))[:] = [[[1.0]], [[2.0]]]

    result = scan_simulation_roots([tmp_path], quick=True)
    mpas_case = next(c for c in result.cases if c.label == "mpas_case")
    assert "ambiguous_routing" in mpas_case.unresolved
    assert set(mpas_case.routing_choices) == {"exp_hist_unitcat_", "exp_hist_cama_"}

    _select_routing_sources(result, {}, interactive=False, prefix="exp_hist_cama_")
    resolved = next(c for c in result.cases if c.label == "mpas_case")
    assert not resolved.unresolved
    assert resolved.streams["riverlake"]["prefix"] == "exp_hist_cama_"


def test_mpas_streamflow_binds_riverlake_case_insensitively(tmp_path):
    from openbench.config.adapter import simulation_file_layout
    from openbench.config.schema import SimulationEntry

    case = tmp_path / "mpas_ci"
    case.mkdir()
    entry = SimulationEntry(
        model="MPAS_CoLM",
        root_dir=str(case),
        mpas={"mesh_file": "x1.init.nc"},
        streams={"RiverLake": {"prefix": "r_", "time_position": "end", "tim_res": "Day", "data_groupby": "Month"}},
    )
    resolved = simulation_file_layout(entry, None, "Streamflow", inspect_files=False)
    assert resolved["stream"] == "RiverLake"
    assert resolved["prefix"] == "r_"
    assert resolved["time_position"] == "end"


def test_mpas_ambiguous_routing_works_with_symlink_and_relative_root(tmp_path, monkeypatch):
    from pathlib import Path

    from openbench.cli.sim import _select_routing_sources
    from openbench.data.sim_scanner import scan_simulation_roots

    real_root = tmp_path / "real_root"
    case = real_root / "mpas_case"
    case.mkdir(parents=True)
    (case / "streams.atmosphere").write_text("<streams/>")
    _multi(case / "diag.2001-01-01_00.00.00.nc", datetime(2001, 1, 1), 2)
    (case / "x1.init.nc").touch()
    hist = case / "land-decade" / "exp" / "history"
    hist.mkdir(parents=True)
    for prefix in ("exp_hist_unitcat_", "exp_hist_cama_"):
        path = hist / f"{prefix}2001-01.nc"
        with netCDF4.Dataset(path, "w") as nc:
            nc.createDimension("time", 2)
            nc.createDimension("lat", 1)
            nc.createDimension("lon", 1)
            t = nc.createVariable("time", "f8", ("time",))
            t.units = "days since 2001-01-01"
            t[:] = [0, 1]
            vname = "outflw" if "cama" in prefix else "f_discharge"
            nc.createVariable(vname, "f4", ("time", "lat", "lon"))[:] = [[[1.0]], [[2.0]]]

    link_root = tmp_path / "link_root"
    link_root.symlink_to(real_root)
    for scan_arg in (link_root, Path("link_root")):
        monkeypatch.chdir(tmp_path)
        result = scan_simulation_roots([scan_arg], quick=True)
        mpas_case = next(c for c in result.cases if c.label == "mpas_case")
        assert "ambiguous_routing" in mpas_case.unresolved
        assert set(mpas_case.routing_choices) == {"exp_hist_unitcat_", "exp_hist_cama_"}
        _select_routing_sources(result, {}, interactive=False, prefix="exp_hist_cama_")
        resolved = next(c for c in result.cases if c.label == "mpas_case")
        assert not resolved.unresolved


def test_mpas_same_prefix_year_and_month_riverlake_expose_both_choices(tmp_path):
    from openbench.data.sim_scanner import scan_simulation_roots

    case = tmp_path / "mpas_case"
    case.mkdir()
    (case / "streams.atmosphere").write_text("<streams/>")
    _multi(case / "diag.2001-01-01_00.00.00.nc", datetime(2001, 1, 1), 2)
    (case / "x1.init.nc").touch()
    hist = case / "land-decade" / "exp" / "history"
    hist.mkdir(parents=True)
    for name in ("exp_hist_unitcat_2001.nc", "exp_hist_unitcat_2001-01.nc"):
        with netCDF4.Dataset(hist / name, "w") as nc:
            nc.createDimension("time", 2)
            nc.createDimension("lat", 1)
            nc.createDimension("lon", 1)
            t = nc.createVariable("time", "f8", ("time",))
            t.units = "days since 2001-01-01"
            t[:] = [0, 1]
            nc.createVariable("f_discharge", "f4", ("time", "lat", "lon"))[:] = [[[1.0]], [[2.0]]]

    result = scan_simulation_roots([tmp_path], quick=True)
    mpas_case = next(c for c in result.cases if c.label == "mpas_case")
    assert "ambiguous_routing" in mpas_case.unresolved
    assert len(mpas_case.routing_choices) == 2
    assert any("Year" in k for k in mpas_case.routing_choices)
    assert any("Month" in k for k in mpas_case.routing_choices)


def test_mpas_riverlake_case_insensitive_in_comparison_only(tmp_path):
    from openbench.config.adapter import _restore_mpas_comparison_variables, build_legacy_namelists
    from openbench.config.schema import (
        EvaluationConfig,
        OpenBenchConfig,
        ProjectConfig,
        ReferenceConfig,
        SimulationEntry,
    )

    case = tmp_path / "mpas_ci"
    case.mkdir()
    entry = SimulationEntry(
        model="MPAS_CoLM",
        root_dir=str(case),
        mpas={"mesh_file": "x1.init.nc"},
        streams={"RiverLake": {"prefix": "exp_hist_cama_", "tim_res": "Day", "data_groupby": "Month"}},
        variables={"Streamflow": {"varname": "outflw", "varunit": "m3 s-1"}},
    )
    sim_nml = {"general": {"Streamflow_sim_source": ["flow"]}, "Streamflow": {"flow_varname": "outflw"}}
    cfg = OpenBenchConfig(
        ProjectConfig("region", str(tmp_path / "out"), [2001, 2001], tim_res="Day", grid_res=0.25),
        EvaluationConfig(["Streamflow"]),
        ReferenceConfig(sources={"Streamflow": "OpenBench_Streamflow_Daily"}),
        {"flow": entry},
    )
    _restore_mpas_comparison_variables(cfg, sim_nml)
    assert sim_nml["Streamflow"]["flow_varname"] == "f_discharge"

    _, _, built_sim = build_legacy_namelists(cfg, comparison_only=True)
    assert built_sim["Streamflow"]["flow_varname"] == "f_discharge"
