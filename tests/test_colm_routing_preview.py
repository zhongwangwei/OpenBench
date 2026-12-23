"""Independent CoLM routing grids in init, sim scan and the GUI."""

from dataclasses import asdict
from types import SimpleNamespace

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.cli.init_cmd import _infer_project_resolution_fields
from openbench.cli.sim import _show_native_streams, _simulation_yaml
from openbench.config.adapter import simulation_file_layout
from openbench.config.loader import _build_simulation
from openbench.config.schema import SimulationEntry
from openbench.data.file_lookup import select_data_files
from openbench.data.registry.manager import get_registry
from openbench.data.sim_scanner import scan_simulation_roots
from tests.test_sim_scanner import _write_grid_nc


def _routing_case(root, kind, *, land=False):
    if land:
        _write_grid_nc(root / "run_hist_2000.nc", "f_fsena")
        with netCDF4.Dataset(root / "run_hist_2000.nc", "a") as nc:
            for name in ("outflw", "f_discharge", "qresv_in"):
                nc.createVariable(name, "f4", ("time", "lat", "lon"))[:] = 99
    path = root / f"run_hist_{kind}_2000-01.nc"
    lat, lon = ("lat_ucat", "lon_ucat") if kind == "unitcat" else ("lat_cama", "lon_cama")
    field = "outflw" if kind == "cama" else "f_discharge"
    ds = xr.Dataset(
        {field: (("time", lat, lon), np.ones((31, 3, 4)), {"units": "m3 s-1"})},
        coords={
            "time": pd.date_range("2000-01-01", periods=31),
            lat: [20.5, 20.25, 20],
            lon: [100, 100.25, 100.5, 100.75],
        },
    )
    ds.to_netcdf(path)


@pytest.mark.parametrize("kind,model", [("unitcat", "CoLM2024"), ("unitcat_setgrid", "CoLM"), ("cama", "CaMa")])
def test_standalone_routing_station_defaults(tmp_path, capsys, kind, model):
    _routing_case(tmp_path, kind)
    result = scan_simulation_roots([tmp_path], model_name=model, quick=True, quick_variables=["Streamflow"])
    (case,) = result.cases
    _show_native_streams(case)
    assert "River & Lake Routing (native grid 0.25°)" in capsys.readouterr().out
    sim = _simulation_yaml(result)["simulation"]
    assert _build_simulation(sim)[case.label].grid_res == 0.25
    ref = SimpleNamespace(data_type="stn", variables={})
    assert _infer_project_resolution_fields({"Streamflow": ref}, sim)["_native_stations"]


@pytest.mark.parametrize("mode", ["quick", "sample", "deep"])
def test_colm_land_and_routing_have_independent_layouts(tmp_path, capsys, mode):
    _routing_case(tmp_path, "unitcat", land=True)
    result = scan_simulation_roots(
        [tmp_path],
        model_name="CoLM2024",
        quick=mode == "quick",
        sample_files=mode == "sample",
        quick_variables=["Sensible_Heat", "Streamflow"] if mode == "quick" else [],
    )
    (case,) = result.cases
    _show_native_streams(case)
    preview = capsys.readouterr().out
    assert "River & Lake Routing (native grid 0.25°)" in preview
    assert "time=Day groupby=Month" in preview
    assert not case.unresolved
    entry = _build_simulation(_simulation_yaml(result)["simulation"])[case.label]
    assert entry.mpas is None
    assert entry.grid_res == 0.5 and entry.tim_res == "Month"
    assert entry.variables["Streamflow"]["prefix"] == "run_hist_unitcat_"
    assert entry.variables["Streamflow"]["varname"] == "f_discharge"
    assert entry.variables["Streamflow"]["grid_res"] == 0.25
    assert "outflw" not in case.variables
    assert entry.variables["Streamflow"]["tim_res"] == "Day"
    assert entry.variables["Streamflow"].get("data_groupby", entry.data_groupby) == "Month"
    assert entry.variables["Sensible_Heat"].get("data_groupby", entry.data_groupby) == "Year"


def test_ordinary_colm_does_not_show_routing(tmp_path, capsys):
    _write_grid_nc(tmp_path / "run_hist_2000.nc", "f_fsena")
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM2024", quick=True).cases
    _show_native_streams(case)
    assert "Routing" not in capsys.readouterr().out


@pytest.mark.parametrize("remote", [False, True])
def test_gui_routing_preview_and_yaml(tmp_path, request, monkeypatch, remote):
    pytest.importorskip("PySide6")
    request.getfixturevalue("qapp")
    import yaml

    from openbench.data import sim_scanner
    from openbench.gui.config_manager import ConfigManager
    from openbench.gui.controller import WizardController
    from openbench.gui.pages import page_sim_data as page

    _routing_case(tmp_path, "unitcat_setgrid", land=True)
    result = scan_simulation_roots([tmp_path], model_name="CoLM2024", quick=True)
    (case,) = result.cases
    if remote:
        cases, meta = page._rehydrate_simulation_cases({"cases": [asdict(case)]})
    else:
        monkeypatch.setattr(sim_scanner, "scan_simulation_roots", lambda *a, **kw: result)
        cases, meta = page._scan_local_cases(str(tmp_path))
    label = case.label
    expected = "River & Lake Routing (native grid 0.25°)"
    assert expected in page._scan_summary({label: case.model}, meta, [], None, "en")
    controller = WizardController()
    controller._config["evaluation_items"] = {"Streamflow": True, "Sensible_Heat": True}
    widget = page.PageSimData(controller)
    widget._add_case_row(
        *cases[0],
        checked=True,
        model_name=case.model,
        scan_metadata=meta[label],
        variable_overrides=case.variable_overrides,
    )
    manager = ConfigManager()
    for _ in range(2):
        assert any(expected in w.text() for w in widget.findChildren(page.QLabel))
        widget.save_to_config()
        cfg = yaml.safe_load(manager.generate_config_yaml(controller.config))
        entry = _build_simulation(cfg["simulation"])[label]
        assert entry.variables["Streamflow"]["grid_res"] == 0.25
        assert entry.grid_res == 0.5 and entry.mpas is None
        controller._config = manager.unified_to_gui_config(cfg)
        widget.load_from_config()


@pytest.mark.parametrize("prefix", ["run_hist_", ""])
def test_legacy_colm_uses_native_flow_without_land_fallback(tmp_path, prefix):
    _routing_case(tmp_path, "unitcat_setgrid", land=True)
    entry = SimulationEntry(model="CoLM2024", root_dir=str(tmp_path), prefix=prefix, grid_res=0.5, tim_res="Month")
    profile = get_registry().get_model(entry.model)
    layout = simulation_file_layout(entry, profile, "Streamflow")
    assert layout["prefix"] == "run_hist_unitcat_setgrid_"
    assert layout["inline_vars"]["grid_res"] == 0.25
    assert layout["inline_vars"]["tim_res"] == "Day"
    assert layout["data_groupby"] == "Month"
    assert not layout["prefix_fallback"]
    paths, _ = select_data_files(
        str(tmp_path), layout["prefix"], "", 2000, candidate_varnames=["outflw", "f_discharge"]
    )
    (path,) = paths
    with xr.open_dataset(path) as ds:
        assert (ds.f_discharge == 1).all()
    (tmp_path / "run_hist_unitcat_setgrid_2000-01.nc").unlink()
    layout = simulation_file_layout(entry, profile, "Streamflow")
    assert not select_data_files(str(tmp_path), layout["prefix"], "", 2000, dependencies=["f_discharge"])[0]
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM2024", quick=True, quick_variables=["Streamflow"]).cases
    assert "missing_routing" in case.unresolved
    assert "f_discharge" not in case.variables
    assert "f_fsena" in case.variables


def test_two_native_streams_require_a_choice(tmp_path):
    _routing_case(tmp_path, "unitcat", land=True)
    _routing_case(tmp_path, "cama")
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM2024", quick=True, quick_variables=["Streamflow"]).cases
    assert "ambiguous_routing" in case.unresolved
    assert "Streamflow" not in case.variable_overrides
    entry = SimulationEntry(model="CoLM2024", root_dir=str(tmp_path), prefix="run_hist_")
    model = get_registry().get_model(entry.model)
    assert simulation_file_layout(entry, model, "Streamflow")["routing_error"]
    entry.variables = {"Streamflow": {"prefix": "run_hist_cama_"}}
    layout = simulation_file_layout(entry, model, "Streamflow")
    assert not layout["routing_error"] and layout["prefix"] == "run_hist_cama_"


def test_gui_can_leave_station_target_unset(request):
    pytest.importorskip("PySide6")
    request.getfixturevalue("qapp")
    import yaml

    from openbench.gui.config_manager import ConfigManager
    from openbench.gui.controller import WizardController
    from openbench.gui.pages.page_general import PageGeneral

    controller = WizardController()
    manager = ConfigManager()
    page = PageGeneral(controller)
    page.grid_res_spin.setValue(0)
    assert page.grid_res_spin.text() == "Auto"
    page.save_to_config()
    cfg = yaml.safe_load(manager.generate_config_yaml(controller.config))
    assert "grid_res" not in cfg["project"]
    controller._config = manager.unified_to_gui_config(cfg)
    page.load_from_config()
    assert page.grid_res_spin.text() == "Auto"


@pytest.mark.parametrize("kind", ["unitcat_setgrid", "cama"])
def test_routing_gets_a_quick_probe_before_unrelated_streams(tmp_path, capsys, kind):
    _routing_case(tmp_path, kind, land=True)
    for name in ("a", "b", "c", "d"):
        _write_grid_nc(tmp_path / f"run_hist_{name}_2000.nc", f"other_{name}")
    (case,) = scan_simulation_roots([tmp_path], quick=True).cases
    assert case.model == "CoLM"
    assert case.variable_overrides["Streamflow"]["prefix"] == f"run_hist_{kind}_"
    assert case.variable_overrides["Sensible_Heat"]["prefix"] == "run_hist_"
    _show_native_streams(case)
    assert ("CaMa-Flood" in capsys.readouterr().out) == (kind == "cama")


def test_routing_year_cannot_be_supplied_by_main_history(tmp_path):
    from openbench.cli.check import _simulation_file_findings

    _routing_case(tmp_path, "cama", land=True)
    _write_grid_nc(tmp_path / "run_hist_2001.nc", "outflw", start="2001-01-01")
    entry = SimulationEntry(model="CoLM2024", root_dir=str(tmp_path), prefix="run_hist_")
    layout = simulation_file_layout(entry, get_registry().get_model(entry.model), "Streamflow")
    assert layout["prefix"] == "run_hist_cama_"
    for mode in ("quick", "deep"):
        errors, _ = _simulation_file_findings(layout, (2000, 2001), standard_varname="Streamflow", mode=mode)
        assert any("2001" in message for message in errors)
    assert select_data_files(str(tmp_path), layout["prefix"], "", 2001, dependencies=["outflw"]) == ([], False)


@pytest.mark.parametrize("sample", [True, False])
def test_more_routing_files_cannot_change_the_land_grid(tmp_path, sample):
    _routing_case(tmp_path, "unitcat", land=True)
    with xr.open_dataset(tmp_path / "run_hist_unitcat_2000-01.nc") as january:
        for month, size in [(2, 29), (3, 31)]:
            january.isel(time=slice(size)).assign_coords(
                time=pd.date_range(f"2000-{month:02d}-01", periods=size)
            ).to_netcdf(tmp_path / f"run_hist_unitcat_2000-{month:02d}.nc")
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM2024", sample_files=sample).cases
    assert case.grid_res == 0.5
    assert case.variable_overrides["Streamflow"]["grid_res"] == 0.25
