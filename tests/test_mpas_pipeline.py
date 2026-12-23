"""MPAS snapshots must preserve interval totals, masks and case identities."""

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from openbench.cli.sim import _simulation_yaml
from openbench.config.loader import _build_simulation
from openbench.data import mpas, mpas_monthly
from openbench.data.sim_scanner import scan_simulation_roots


def _dates(year, step=6):
    start = datetime(year, 1, 1)
    end = datetime(year + 1, 1, 1)
    return [start + i * timedelta(hours=step) for i in range((end - start).days * 24 // step + 1)]


def _names(dates):
    return [Path(f"diag.{stamp:%Y-%m-%d_%H.%M.%S}.nc") for stamp in dates]


@pytest.mark.parametrize("year", [2000, 2001])
def test_closed_endpoints_and_signed_fluxes(monkeypatch, year):
    dates = _dates(year)
    calls = []

    def snapshot(path, mesh, fields, **kwargs):
        stamp = dates[len(calls)]
        calls.append(stamp)
        i = (stamp - dates[0]).total_seconds() / 21600
        yield stamp, {"rainc": i, "rainnc": 2 * i, "sfcrunoff": i, "udrunoff": -0.25 * i, "t2m": i}

    monkeypatch.setattr(mpas_monthly, "_records", snapshot)
    cells = mpas_monthly.monthly_cells(
        _names(dates),
        SimpleNamespace(ids=[1, 2]),
        year,
        "6Hour",
        ["Precipitation", "Total_Runoff", "Surface_Air_Temperature"],
        True,
    )
    assert calls == dates
    np.testing.assert_allclose(cells["Precipitation"], 12)
    np.testing.assert_allclose(cells["Total_Runoff"], 3)
    np.testing.assert_allclose(cells["Surface_Air_Temperature"][-1], len(dates) - 1 - 62)


def test_gap_and_reset_fail_before_silent_bias():
    files = _names(_dates(2001))
    del files[100]
    with pytest.raises(ValueError, match="2001-01-26_00"):
        mpas._year_files(dict(prefix="diag.", tim_res="6Hour", files=files), 2001)
    for key in ("rainnc", "sfcrunoff", "udrunoff"):
        with pytest.raises(ValueError, match="restart"):
            mpas_monthly._increment(key, np.array([-5.0]), False, "bad")
    assert mpas_monthly._increment("rainc", np.array([-0.0001]), True, "noise")[0] == 0


def _case(root):
    root.mkdir()
    (root / "streams.atmosphere").write_text("<streams/>")
    (root / "namelist.atmosphere").write_text("&physics\n config_lsm_scheme='sf_noahmp'\n/\n")
    with netCDF4.Dataset(root / "china.init.nc", "w") as ds:
        ds.createDimension("nCells", 4)
        for key, values in {
            "indexToCellID": [1, 2, 3, 4],
            "latCell": np.radians([0.5, 0.5, 1.5, 1.5]),
            "lonCell": np.radians([0.5, 1.5, 0.5, 1.5]),
            "areaCell": [1, 1, 1, 1],
            "landmask": [1, 1, 1, 0],
            "bdyMaskCell": [0, 1, 0, 0],
        }.items():
            ds.createVariable(key, np.asarray(values).dtype, ("nCells",))[:] = values
    for i, name in enumerate(_names(_dates(2001))[:3]):
        with netCDF4.Dataset(root / name, "w") as ds:
            ds.createDimension("nCells", 4)
            ds.createDimension("Time", 1)
            ds.createDimension("StrLen", 19)
            ds.createVariable("xtime", "S1", ("Time", "StrLen"))[0] = np.frombuffer(
                f"2001-01-01_{6 * i:02d}:00:00".encode(), dtype="S1"
            )
            ds.createVariable("indexToCellID", "i4", ("nCells",))[:] = [2, 3, 4, 1]
            v = ds.createVariable("t2m", "f4", ("Time", "nCells"))
            v.units = "K"
            v[0] = [280, 281, 282, 283]
    return root


def test_scan_roundtrip_mask_and_time_checks(tmp_path):
    root = _case(tmp_path / "experiment")
    scanned = scan_simulation_roots([root], quick=True)
    assert len(scanned.cases) == 1
    entry = _build_simulation(_simulation_yaml(scanned)["simulation"])["experiment"]
    assert entry.mpas["signed_udrunoff"]
    assert entry.streams["diag"]["tim_res"] == "6Hour"
    var = "Surface_Air_Temperature"
    project = SimpleNamespace(tim_res="Month", grid_res=1, years=[2001, 2001], output_dir=tmp_path / "out")
    with pytest.raises(ValueError, match="2001-01-01_18"):
        mpas.prepare_entry(entry, project, [var], mode="quick")
    assert not project.output_dir.exists()
    mesh = mpas.MpasMesh.from_file(root / "china.init.nc")
    path = root / _names(_dates(2001))[0]
    snap = next(mpas_monthly._records(path, mesh, {"t2m"}))[1]
    np.testing.assert_allclose(snap["t2m"], [283, np.nan, 281, np.nan])
    with netCDF4.Dataset(path, "a") as ds:
        ds["t2m"].units = "degC"
    with pytest.raises(ValueError, match="units"):
        next(mpas_monthly._records(path, mesh, {"t2m"}, header_only=True))


def test_parent_scan_does_not_probe_native_cases_as_stations(tmp_path, monkeypatch):
    from openbench.data import sim_scanner

    root = _case(tmp_path / "a")
    for name in ("b", "c", "d"):
        (tmp_path / name).mkdir()
    children = sim_scanner._child_directories

    def guard(folder):
        assert folder != root, "should not walk files in a known MPAS case"
        return children(folder)

    monkeypatch.setattr(sim_scanner, "_child_directories", guard)
    scanned = scan_simulation_roots([tmp_path], sample_files=True)
    assert [case.root_dir for case in scanned.cases] == [root]


def test_daily_radiation_warns_and_cache_reuses_monthly_files(tmp_path, monkeypatch):
    root = _case(tmp_path / "experiment")
    var = "Surface_Net_SW_Radiation"
    entry = _build_simulation(
        {"experiment": {"model": "MPAS", "root_dir": str(root), "mpas": {"mesh_file": "china.init.nc"}}}
    )["experiment"]
    project = SimpleNamespace(tim_res="Month", grid_res=1, years=[2001, 2001], output_dir=tmp_path / "out")
    paths = sorted(root.glob("diag.*.nc"))
    info = dict(prefix="diag.", variables=["gsw"], files=paths, tim_res="Day")
    monkeypatch.setattr(mpas, "discover_mpas", lambda *_: {"diag": info})
    monkeypatch.setattr(mpas, "_year_files", lambda *args: paths)
    calls = []

    def monthly(*args, **kwargs):
        calls.append(1)
        yield [datetime(2001, m, 15) for m in range(1, 13)], {var: np.ones((12, 4))}

    monkeypatch.setattr(mpas, "iter_cells", monthly)
    messages = []
    mpas.prepare_entry(entry, project, [var], mode="quick", warnings=messages)
    assert any("daily snapshots" in m and var in m for m in messages)
    assert not project.output_dir.exists()
    first = mpas.prepare_entry(entry, project, [var])
    second = mpas.prepare_entry(entry, project, [var])
    assert first == second and len(calls) == 1
    # A new support decision on the same mesh must not reuse the previous grid.
    target = mpas.MpasMesh.target

    def mask_one_center(mesh, resolution):
        lat, lon, indices = target(mesh, resolution)
        indices[0, 0] = -1
        return lat, lon, indices

    with monkeypatch.context() as changed:
        changed.setattr(mpas.MpasMesh, "target", mask_one_center)
        updated = mpas.prepare_entry(entry, project, [var])
        assert updated.variables[var]["sub_dir"] != first.variables[var]["sub_dir"]
    mpas.prepare_entry(entry, project, [var], force=True)
    assert len(calls) == 3
    assert "native_cells" not in first.variables[var]
    native = mpas.prepare_entry(entry, project, [var], station_vars={var: "native"})
    assert native.variables[var]["native_cells"] == "native"
    with pytest.raises(ValueError, match="allocation"):
        mpas.prepare_entry(entry, project, [var], mode="quick", allocation_vars={var})


def test_deep_checks_shared_snapshot_stream_once_across_layouts(tmp_path, monkeypatch):
    root = _case(tmp_path / "experiment")
    entry = _build_simulation(
        {"experiment": {"model": "MPAS", "root_dir": str(root), "mpas": {"mesh_file": "china.init.nc"}}}
    )["experiment"]
    project = SimpleNamespace(tim_res="Month", grid_res=1, years=[2001, 2001], output_dir=tmp_path / "out")
    paths = sorted(root.glob("diag.*.nc"))
    info = dict(prefix="diag.", variables=["t2m", "q2", "hfx"], files=paths, tim_res="6Hour")
    monkeypatch.setattr(mpas, "discover_mpas", lambda *_: {"diag": info})
    monkeypatch.setattr(mpas, "_year_files", lambda *_: paths)
    calls = []
    monkeypatch.setattr(
        mpas_monthly, "validate_headers", lambda years, mesh, fields, step: calls.append((years, fields, step))
    )
    variables = ["Surface_Air_Temperature", "Surface_Specific_Humidity", "Sensible_Heat"]
    stations = {variables[0]: "native", variables[1]: "mixed"}
    mpas.prepare_entry(entry, project, variables, mode="deep", station_vars=stations)
    assert calls == [({2001: paths}, variables, "6Hour")]
    assert not project.output_dir.exists()


def test_invalid_cell_header_and_init_stream_preview(tmp_path, capsys, monkeypatch):
    from openbench.cli import init_cmd

    root = _case(tmp_path / "experiment")
    case = scan_simulation_roots([root], quick=True).cases[0]
    monkeypatch.setattr(init_cmd, "_wizard_confirm", lambda *args, **kwargs: True)
    assert init_cmd._choose_simulation_cases([case]) == [case]
    assert "diag: time=6Hour" in capsys.readouterr().out
    mesh = mpas.MpasMesh.from_file(root / "china.init.nc")
    path = root / _names(_dates(2001))[0]
    with netCDF4.Dataset(path, "a") as ds:
        ds.renameVariable("indexToCellID", "wrong")
    with pytest.raises(ValueError, match="indexToCellID"):
        next(mpas_monthly._records(path, mesh, {"t2m"}, header_only=True))


def test_native_station_requires_no_grid_and_refuses_upsampling(tmp_path, monkeypatch):
    root = _case(tmp_path / "experiment")
    var = "Surface_Air_Temperature"
    case = scan_simulation_roots([root], quick=True)
    entry = _build_simulation(_simulation_yaml(case)["simulation"])["experiment"]
    project = SimpleNamespace(tim_res="Hour", grid_res=None, years=[2001, 2001], output_dir=tmp_path / "out")
    with pytest.raises(ValueError, match="Cannot aggregate"):
        mpas.prepare_entry(entry, project, [var], mode="quick", station_vars={var: "native"})
    project.tim_res = "Day"
    monkeypatch.setattr(mpas, "_year_files", lambda *args: [])
    mpas.prepare_entry(entry, project, [var], mode="quick", station_vars={var: "native"})
    with pytest.raises(ValueError, match="grid_res"):
        mpas.prepare_entry(entry, project, [var], mode="quick", station_vars={var: "mixed"})
    assert not project.output_dir.exists()


def test_station_and_grid_routing_is_per_variable(monkeypatch):
    from openbench.config import adapter

    monkeypatch.setattr(adapter, "effective_reference_layout", lambda cfg, r: (r.ref_ds, None, None, None))
    refs = [
        SimpleNamespace(var_name=name, ref_ds=SimpleNamespace(data_type=kind))
        for name, kind in (("a", "stn"), ("b", "stn"), ("b", "grid"), ("c", "grid"))
    ]
    refs.append(
        SimpleNamespace(
            var_name="Streamflow",
            ref_ds=SimpleNamespace(data_type="stn", station_matching=SimpleNamespace(method="cama_allocation")),
        )
    )
    from openbench.data.routing import allocation_variables
    from openbench.data.simulation_inputs import station_variables

    assert station_variables(None, refs) == {"a": "native", "b": "mixed", "Streamflow": "native"}
    assert allocation_variables(None, refs) == {"Streamflow"}
    refs[-1].ref_ds.data_type = "grid"
    assert allocation_variables(None, refs) == set()
    refs[-1].ref_ds.data_type = "stn"
    refs[-1].ref_ds.station_matching.method = "direct"
    assert allocation_variables(None, refs) == set()


def test_station_only_init_and_snapshot_label(tmp_path, capsys):
    from openbench.cli.init_cmd import _infer_project_resolution_fields
    from openbench.cli.sim import _show_native_streams
    from openbench.runner.hashing import stable_hash_data

    case = scan_simulation_roots([_case(tmp_path / "native")], quick=True)
    _show_native_streams(case.cases[0])
    assert "6Hour one snapshot per file" in capsys.readouterr().out
    sim = _simulation_yaml(case)["simulation"]
    ref = SimpleNamespace(data_type="stn", variables={})
    assert _infer_project_resolution_fields({"Surface_Air_Temperature": ref}, sim)["_native_stations"]
    entry = _build_simulation(sim)["native"]
    assert stable_hash_data(entry)["mpas"] == entry.mpas
    assert stable_hash_data(entry)["streams"] == entry.streams


def test_raw_mpas_root_needs_mesh_binding(tmp_path):
    from openbench.cli._simulation_validation import simulation_root_errors

    entry = SimpleNamespace(model="MPAS_CoLM", root_dir=str(_case(tmp_path / "raw")), mpas=None)
    cfg = SimpleNamespace(simulation={"experiment": entry})
    assert "mesh_file" in simulation_root_errors(cfg)[0][1]
    entry.root_dir = str(tmp_path)
    assert not simulation_root_errors(cfg)


@pytest.mark.parametrize("step,kind", [(0.25, "unitcat"), (0.1, "unitcat"), (0.25, "unitcat_setgrid"), (0.25, "cama")])
def test_routing_grid_preview_is_independent_of_target(tmp_path, capsys, step, kind):
    from openbench.cli.sim import _show_native_streams
    from openbench.data.mpas_river import prepare_river

    root = _case(tmp_path / "coupled")
    folder = root / "land" / "coupled" / "history"
    folder.mkdir(parents=True)
    path = folder / f"coupled_hist_{kind}_2001.nc"
    (folder / "coupled_hist_2001.nc").touch()
    axis_kind = "ucat" if kind == "unitcat" else "cama"
    lat, lon = "lat_" + axis_kind, "lon_" + axis_kind
    field = "outflw" if kind == "cama" else "f_discharge"
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", 365)
        time = nc.createVariable("time", "i4", ("time",))
        time.units = "days since 2001-01-02 00:00:00" if kind == "cama" else "days since 2001-01-01 12:00:00"
        time[:] = np.arange(365)
        for axis, start, sign in [(lat, 40, -1), (lon, 105, 1)]:
            nc.createDimension(axis, 3)
            nc.createVariable(axis, "f8", (axis,))[:] = start + sign * step * np.arange(3)
        q = nc.createVariable(field, "f4", ("time", lat, lon))
        q.units = "m3/s"
        q[:] = np.arange(365)[:, None, None] + 1
    result = scan_simulation_roots([root], quick=True)
    case = result.cases[0]
    _show_native_streams(case)
    preview = capsys.readouterr().out
    assert f"River & Lake Routing (native grid {step:g}°)" in preview
    assert "time=Day groupby=Year" in preview
    assert case.grid_res is None
    entry = _build_simulation(_simulation_yaml(result)["simulation"])["coupled"]
    assert entry.variables["Streamflow"]["stream"] == "riverlake"
    assert entry.variables["Streamflow"]["varname"] == field
    assert prepare_river([path], 2001, 2001, None) == pytest.approx(step)
    for target in (None, 0.5):
        project = SimpleNamespace(tim_res="Month", grid_res=target, years=[2001, 2001], output_dir=tmp_path / "out")
        prepared = mpas.prepare_entry(entry, project, ["Streamflow"])
        assert prepared.variables["Streamflow"]["grid_res"] == pytest.approx(step)
        binding = prepared.variables["Streamflow"]
        with netCDF4.Dataset(Path(prepared.root_dir) / binding["sub_dir"] / "riverlake_2001.nc") as data:
            np.testing.assert_allclose(data[binding["varname"]][[0, 11], 0, 0], [16, 350])


def test_planned_diag_skips_bad_history_and_unselected_routing(tmp_path, monkeypatch):
    root = _case(tmp_path / "experiment")
    entry = _build_simulation(_simulation_yaml(scan_simulation_roots([root], quick=True))["simulation"])["experiment"]
    (root / "history.2001-01-01_00.00.00.nc").write_bytes(b"not a dataset")
    (root / "colm.nml").write_text("&broken")
    project = SimpleNamespace(tim_res="Day", grid_res=1, years=[2001, 2001], output_dir=tmp_path / "out")
    monkeypatch.setattr(mpas, "_year_files", lambda *_: [])
    var = "Surface_Air_Temperature"
    mpas.prepare_entry(entry, project, [var], mode="quick")
    assert not project.output_dir.exists()
    entry.variables[var]["stream"] = "history"
    with pytest.raises((ValueError, OSError), match="history"):
        mpas.prepare_entry(entry, project, [var], mode="quick")


@pytest.mark.parametrize("mode", ["quick", "deep", "run"])
def test_requested_river_needs_no_atmosphere_or_mesh(tmp_path, mode):
    from openbench.config.schema import SimulationEntry

    (tmp_path / "streams.atmosphere").write_text("<broken")
    path = tmp_path / "exp_hist_unitcat_2001.nc"
    with netCDF4.Dataset(path, "w") as ds:
        for axis, coords in (("lat_ucat", [31, 30]), ("lon_ucat", [115, 116]), ("time", np.arange(365))):
            ds.createDimension(axis, len(coords))
            ds.createVariable(axis, "f8", (axis,))[:] = coords
        ds["time"].units = "days since 2001-01-01 12:00:00"
        flow = ds.createVariable("f_discharge", "f4", ("time", "lat_ucat", "lon_ucat"))
        flow.units = "m3/s"
        flow[:] = 2
    entry = SimulationEntry(
        "MPAS_CoLM",
        str(tmp_path),
        mpas={"mesh_file": "unused.nc"},
        streams={"riverlake": {"sub_dir": ".", "prefix": "exp_hist_unitcat_"}},
    )
    project = SimpleNamespace(tim_res="Day", grid_res=None, years=[2001, 2001], output_dir=tmp_path / "out")
    result = mpas.prepare_entry(entry, project, ["Streamflow"], mode=mode)
    if mode == "run":
        assert result.variables["Streamflow"]["grid_res"] == 1
        assert len(list(project.output_dir.rglob("riverlake_2001.nc"))) == 1
    else:
        assert not project.output_dir.exists()


def test_one_pass_for_pending_outputs_per_stream_and_year(tmp_path, monkeypatch):
    root = _case(tmp_path / "experiment")
    entry = _build_simulation(
        {"experiment": {"model": "MPAS", "root_dir": str(root), "mpas": {"mesh_file": "china.init.nc"}}}
    )["experiment"]
    project = SimpleNamespace(tim_res="Month", grid_res=1, years=[2001, 2001], output_dir=tmp_path / "out")
    paths = sorted(root.glob("diag.*.nc"))
    info = dict(prefix="diag.", variables=["t2m", "q2", "hfx"], files=paths, tim_res="6Hour")
    monkeypatch.setattr(mpas, "discover_mpas", lambda *_: {"diag": info})
    monkeypatch.setattr(mpas, "_year_files", lambda *_: paths)
    variables = ["Surface_Air_Temperature", "Surface_Specific_Humidity", "Sensible_Heat"]
    stations = {variables[0]: "native", variables[1]: "mixed"}
    calls = []
    fail = False

    def blocks(files, mesh, year, source, selected, *args, **kwargs):
        calls.append(set(selected))
        for month in range(1, 13):
            if fail and month == 5:
                raise ValueError("bad snapshot")
            yield [datetime(year, month, 15)], {v: np.full((1, 4), month + variables.index(v)) for v in selected}

    monkeypatch.setattr(mpas, "iter_cells", blocks)

    def prepare(force=False):
        return mpas.prepare_entry(entry, project, variables, station_vars=stations, force=force)

    result = prepare()
    assert calls == [set(variables)]
    outputs = []
    for i, v in enumerate(variables):
        spec = result.variables[v]
        output = Path(result.root_dir) / spec["sub_dir"] / f"{spec['prefix']}2001.nc"
        outputs.append(output)
        with netCDF4.Dataset(output) as ds:
            assert set(variables).intersection(ds.variables) == {v}
            assert ("native_points" in ds.groups) == (i == 1)
            assert ("nCells" in ds.dimensions) == (i == 0)
            np.testing.assert_array_equal(ds["native_statistics"][v][:], np.arange(1, 13) + i)
            if i == 1:
                np.testing.assert_array_equal(ds["native_points"][v][:, 0], np.arange(1, 13) + i)
    assert prepare() == result and len(calls) == 1
    outputs[1].unlink()
    assert prepare() == result and calls == [set(variables), {variables[1]}]
    previous = [p.read_bytes() for p in outputs]
    fail = True
    with pytest.raises(ValueError, match="bad snapshot"):
        prepare(force=True)
    assert previous == [p.read_bytes() for p in outputs]
    assert set(p for p in project.output_dir.rglob("*") if p.is_file()) == set(outputs)
