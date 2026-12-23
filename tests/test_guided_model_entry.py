"""Bare model registration reuses scan metadata and saves only confirmed mappings."""

import numpy as np
import xarray as xr
import yaml
from click.testing import CliRunner

from openbench.cli.main import cli
from openbench.data.registry.manager import RegistryManager, get_writable_model_catalog_path


def register(*answers):
    return CliRunner().invoke(cli, ["model", "register"], input="\n".join(answers) + "\n")


def test_sampled_profile_is_reviewed_before_save(tmp_path, monkeypatch):
    from openbench.data import sim_scanner

    folder = tmp_path / "Simulation"
    folder.mkdir()
    xr.Dataset(
        {"heat": (("time", "lat", "lon"), np.ones((4, 3, 3)), {"units": "W m-2"})},
        coords={
            "time": np.arange("2001-01-01", "2001-01-05", dtype="datetime64[D]"),
            "lat": [32, 33, 34],
            "lon": [101, 102, 103],
        },
    ).to_netcdf(folder / "test_2001.nc")
    calls = []
    scan = sim_scanner.scan_simulation_roots

    def preview(roots, **kwargs):
        calls.append(kwargs.get("quick"))
        return scan(roots, **kwargs)

    monkeypatch.setattr(sim_scanner, "scan_simulation_roots", preview)
    result = register("TowerTest", f'"{folder}"', "", "", "", "end", "1", "Sensible_Heat", "", "", "yes")
    assert result.exit_code == 0, result.output
    assert calls == [True]
    assert "heat" in result.output and "W m-2" in result.output
    model = RegistryManager().get_model("TowerTest")
    assert (model.data_type, model.grid_res, model.tim_res, model.time_position) == ("grid", 1, "Day", "end")
    assert list(model.variables) == ["Sensible_Heat"]
    field = model.variables["Sensible_Heat"]
    assert (field.varname, field.varunit) == ("heat", "W m-2")
    assert str(folder) not in get_writable_model_catalog_path().read_text()
    assert not list(tmp_path.rglob("*.csv"))


def test_manual_station_and_duplicate_source_name():
    result = register("CoLM", "NewStation", "", "stn", "Day", "", "q", "Runoff", "mm", "", "yes")
    assert result.exit_code == 0, result.output
    profile = yaml.safe_load(get_writable_model_catalog_path().read_text())
    assert list(profile) == ["NewStation"]
    assert profile["NewStation"].get("grid_res") is None
    assert profile["NewStation"]["variables"]["Total_Runoff"]["varname"] == "q"


def test_cancel_after_review_and_back_never_writes():
    result = register("NewModel", "", "grid", "none", "Day", "", "LE", "Latent_Heat", "W m-2", "", "back", "", "no")
    assert result.exit_code == 0, result.output
    assert "Latent_Heat" in result.output
    assert not get_writable_model_catalog_path().exists()


def test_missing_name_with_explicit_options_does_not_prompt():
    result = CliRunner().invoke(cli, ["model", "register", "--data-type", "stn"])
    assert result.exit_code == 2
    assert "Missing argument" in result.output


def test_back_changes_type_and_revises_mapping():
    result = register(
        "Revised",
        "",
        "grid",
        "1",
        "back",
        "back",
        "stn",
        "Day",
        "auto",
        "q",
        "Runoff",
        "mm",
        "back",
        "",
        "",
        "mm day-1",
        "",
        "yes",
    )
    assert result.exit_code == 0, result.output
    model = RegistryManager().get_model("Revised")
    assert model.grid_res is None and model.data_type == "stn"
    assert model.variables["Total_Runoff"].varunit == "mm day-1"


def test_guided_model_wizard_recovers_from_scan_error(tmp_path, monkeypatch):
    from openbench.data import sim_scanner

    folder = tmp_path / "bad_sim"
    folder.mkdir()

    def fail_scan(*args, **kwargs):
        raise ValueError("unreadable layout")

    monkeypatch.setattr(sim_scanner, "scan_simulation_roots", fail_scan)
    result = register(
        "FallbackModel", str(folder), "", "grid", "none", "Day", "", "T", "Surface_Air_Temperature", "K", "", "yes"
    )
    assert result.exit_code == 0, result.output
    assert "Cannot scan simulation directory" in result.output
    assert RegistryManager().get_model("FallbackModel") is not None


def test_mixed_quoted_simulation_roots_and_empty_quoted_ref_dir(tmp_path):
    from openbench.cli.init_cmd import _parse_simulation_roots

    dir_a = tmp_path / "alpha"
    dir_b = tmp_path / "beta, two"
    dir_a.mkdir()
    dir_b.mkdir()
    parsed = _parse_simulation_roots(f"{dir_a}, '{dir_b}'")
    assert parsed == [str(dir_a), str(dir_b)]
    parsed2 = _parse_simulation_roots(f"'{dir_a}', \"{dir_b}\"")
    assert parsed2 == [str(dir_a), str(dir_b)]


def test_model_register_named_reprompts_invalid_clock_before_variables():
    result = CliRunner().invoke(
        cli,
        ["model", "register", "ClockCheck"],
        input="\n".join(
            ["grid", "0.5", "Month", "desc", "badclock", "desc", "end", "Sensible_Heat", "H", "W m-2", "", "", "", ""]
        )
        + "\n",
    )
    assert result.exit_code == 0, result.output
    assert "Invalid time position" in result.output
    model = RegistryManager().get_model("ClockCheck")
    assert model.time_position == "end"
    assert model.variables["Sensible_Heat"].varname == "H"
