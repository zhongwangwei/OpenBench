"""The simulation station CSV used by check must be the one read at runtime."""

from pathlib import Path

import pytest
from click.testing import CliRunner

from openbench.cli.main import cli
from openbench.config.adapter import build_legacy_namelists
from openbench.config.loader import load_config
from openbench.data.registry.schema import ModelProfile, VariableMapping
from openbench.runner.hashing import input_file_signature
from openbench.util._nc_paths import netcdf_write_path
from openbench.util.station_ids import read_station_csv
from tests.test_cli_check_preflight import _base_config, _install_registry, _ref, _Registry, _write_config


@pytest.fixture
def station_case(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "simulation"
    root.mkdir()
    (root / "sites.csv").write_text("ID,SYEAR,EYEAR,LON,LAT,DIR\nS1,2001,2002,10,20,S1.nc\n")
    # A stale CSV next to the YAML must not take precedence over the station directory.
    (tmp_path / "sites.csv").write_text("ID\nWRONG\n")
    ref_root = tmp_path / "ref"
    ref_root.mkdir()
    (ref_root / "stations.csv").write_text("ID,SYEAR,EYEAR,LON,LAT,DIR\nS1,2001,2002,10,20,S1.nc\n")
    import netCDF4

    with netcdf_write_path(ref_root / "S1.nc") as path, netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", 1)
    names = ["Latent_Heat", "Sensible_Heat"]
    variables = {name: VariableMapping(name, varunit="W m-2") for name in names}
    ref = _ref("DemoRef", str(ref_root), data_type="stn", fulllist="stations.csv")
    ref.variables = variables
    model = ModelProfile("StationModel", "", tim_res="Day", data_type="stn", variables=variables)
    _install_registry(monkeypatch, _Registry({"DemoRef": ref}, {"StationModel": model}))
    entry = dict(model="StationModel", root_dir="simulation", data_type="stn", tim_res="Day", fulllist="sites.csv")
    return _base_config(tmp_path, simulation={"Sim": entry}, variables=names, reference=dict.fromkeys(names, "DemoRef"))


@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("absolute", [False, True])
def test_sim_fulllist_check_and_runtime_agree(tmp_path, station_case, inline, absolute):
    entry = station_case["simulation"]["Sim"]
    from shutil import copyfile

    copyfile(tmp_path / "ref/S1.nc", tmp_path / "simulation/S1.nc")
    expected = tmp_path / "simulation/sites.csv"
    value = str(expected) if absolute else "sites.csv"
    if inline:
        entry["fulllist"] = "unused.csv"
        entry["variables"] = {key: {"fulllist": value} for key in station_case["evaluation"]["variables"]}
    else:
        entry["fulllist"] = value
    path = _write_config(tmp_path, station_case)
    for args in (["check"], ["check", "--deep"], ["run", "--dry-run"]):
        result = CliRunner().invoke(cli, [*args, str(path)])
        assert result.exit_code == 0, result.output
    cfg = load_config(path)
    _, _, sim = build_legacy_namelists(cfg)
    for variable in cfg.evaluation.variables:
        csv_path = Path(sim[variable]["Sim_fulllist"])
        assert csv_path == expected
        signature = input_file_signature(sim[variable], "Sim")
        assert str(expected.resolve()) in {item["path"] for item in signature["files"]}
        assert read_station_csv(csv_path)["ID"].tolist() == ["S1"]


def test_missing_shared_list_reported_once_without_cwd_fallback(tmp_path, station_case):
    (tmp_path / "simulation/sites.csv").unlink()
    path = _write_config(tmp_path, station_case)
    for args in (["check"], ["check", "--deep"], ["run"]):
        result = CliRunner().invoke(cli, [*args, str(path)])
        assert result.exit_code == 1
        assert result.output.count("Station fulllist does not exist") == 1, result.output


@pytest.mark.parametrize("inline", [False, True])
def test_effective_grid_ignores_stale_station_list(tmp_path, station_case, inline):
    import pandas as pd
    import xarray as xr

    entry = station_case["simulation"]["Sim"]
    entry.update(fulllist="unused.csv", grid_res=1.0)
    names = station_case["evaluation"]["variables"]
    if inline:
        entry["variables"] = {name: {"data_type": "grid"} for name in names}
    else:
        entry["data_type"] = "grid"
    for year in (2001, 2002):
        ds = xr.Dataset(
            {name: ("time", [1.0], {"units": "W m-2"}) for name in names},
            coords={"time": [pd.Timestamp(year, 1, 1)]},
        )
        with netcdf_write_path(tmp_path / "simulation" / f"{year}.nc") as path:
            ds.to_netcdf(path)
    path = _write_config(tmp_path, station_case)
    for args in (["check"], ["check", "--deep"], ["run", "--dry-run"]):
        result = CliRunner().invoke(cli, [*args, str(path)])
        assert result.exit_code == 0, result.output
    _, _, sim = build_legacy_namelists(load_config(path))
    for name in names:
        assert not sim[name].get("Sim_fulllist")
        signature = input_file_signature(sim[name], "Sim")
        assert {Path(f["path"]).name for f in signature["files"]} == {"2001.nc", "2002.nc"}


@pytest.mark.parametrize("profile", [True, False])
def test_station_list_still_checked_for_profile_or_inline_station(tmp_path, station_case, profile):
    entry = station_case["simulation"]["Sim"]
    entry["fulllist"] = "missing.csv"
    if profile:
        del entry["data_type"]
    else:
        entry.update(data_type="grid", variables={"Latent_Heat": {"data_type": "stn"}})
    result = CliRunner().invoke(cli, ["run", str(_write_config(tmp_path, station_case))])
    assert result.exit_code == 1
    assert result.output.count("Station fulllist does not exist") == 1, result.output


def test_real_run_uses_case_station_years_and_invalidates_cache_after_csv_edit(station_case, tmp_path, monkeypatch):
    import pandas as pd
    import xarray as xr

    from openbench.config.reference_coverage import required_reference_years
    from openbench.data.registry.manager import get_registry

    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("openbench.core.evaluation.make_plot_index_stn", lambda *_: None)
    station_case["project"].update(
        generate_report=False, station_plots=False, num_cores=1, min_year_threshold=1, tim_res="Day"
    )
    station_case.update(metrics=["bias"], scores=[])
    simulation = tmp_path / "simulation"
    csv = simulation / "sites.csv"
    csv.write_text("ID,SYEAR,EYEAR,LON,LAT,DIR\nS1,2002,2002,10,20,S1.nc\n")
    for folder, offset in [(simulation, 2), (tmp_path / "ref", 0)]:
        ds = xr.Dataset(
            {
                v: ("time", [offset + 1.0, offset + 3.0], {"units": "W m-2"})
                for v in station_case["evaluation"]["variables"]
            },
            coords={"time": pd.date_range("2002-01-01", periods=2), "lat": 20.0, "lon": 10.0},
        )
        with netcdf_write_path(folder / "S1.nc") as path:
            ds.to_netcdf(path)
    path = _write_config(tmp_path, station_case)
    cfg = load_config(path)
    registry = get_registry()
    ref = registry.get_reference("DemoRef")
    name = "Latent_Heat"
    assert required_reference_years(cfg, registry, name, ref, ref.variables[name]) == [2002]
    _, _, sim = build_legacy_namelists(cfg)
    before = input_file_signature(sim[name], "Sim")
    result = CliRunner().invoke(cli, ["run", str(path)])
    assert result.exit_code == 0, result.output
    scores = pd.read_csv(next((tmp_path / "out/case/metrics").glob("Latent_Heat*evaluations.csv")))
    assert scores.ID.tolist() == ["S1"]
    assert scores.bias.tolist() == pytest.approx([2.0])
    csv.write_text("ID,SYEAR,EYEAR,LON,LAT,DIR\nS1,2001,2002,10,20,S1.nc\n\n")
    assert required_reference_years(cfg, registry, name, ref, ref.variables[name]) == [2001, 2002]
    assert input_file_signature(sim[name], "Sim") != before
