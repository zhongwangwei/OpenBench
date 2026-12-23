"""Timestamp overrides must survive scans without making the wizard longer."""

import yaml
from click.testing import CliRunner

from openbench.cli.main import cli
from openbench.data.registry.manager import _build_reference, get_writable_reference_catalog_path
from tests.test_cli_sim_scan import _write_case_nc
from tests.test_cli_stubs import _install_single_reference_registry
from tests.test_init_station_lists import _init
from tests.test_ref_scan_publication import _source
from tests.test_sim_scanner import _write_station_nc


def test_init_distinguishes_reference_and_simulation_labels(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    _install_single_reference_registry(monkeypatch)
    root = tmp_path / "CaseA"
    _write_station_nc(root / "US-AAA.nc", var_name="f_lfevpa")
    output = tmp_path / "station.yaml"
    result = _init(root, output, "--sim-time-position", "end", "--ref-time-position", "center")
    assert result.exit_code == 0, (result.output, result.exception)
    config = yaml.safe_load(output.read_bytes())
    assert config["simulation"]["CaseA"]["time_position"] == "end"
    assert config["reference"]["overrides"] == {"FLUXCOM_LowRes": {"time_position": "center"}}
    assert config["reference"]["Latent_Heat"] == "FLUXCOM_LowRes"


def test_sim_scan_shows_existing_sample_and_saves_explicit_position(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "sim"
    _write_case_nc(root)
    args = ["sim", "scan", str(root), "--model", "CoLM"]
    preview = CliRunner().invoke(cli, [*args, "--dry-run"])
    assert preview.exit_code == 0, (preview.output, preview.exception)
    assert "sample timestamp 2000-01-01T00:00:00" in preview.output
    assert "time_position=auto (profile default)" in preview.output
    assert "--time-position end" in preview.output
    result = CliRunner().invoke(cli, [*args, "--auto", "--time-position", "END", "--output", "sim.yaml"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert yaml.safe_load((tmp_path / "sim.yaml").read_bytes())["simulation"]["CaseA"]["time_position"] == "end"


def test_ref_rescan_keeps_position_until_explicitly_changed(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path))
    root = tmp_path / "Reference"
    _source(root / "Grid/LowRes/Water/Streamflow/Example/q_2001.nc", grid=True)
    args = ["ref", "scan", str(root), "--rescan", "--auto"]
    for extra, expected in [(["--time-position", "end"], "end"), ([], "end"), (["--time-position", "auto"], "auto")]:
        result = CliRunner().invoke(cli, [*args, *extra])
        assert result.exit_code == 0, (result.output, result.exception)
        catalog = yaml.safe_load(get_writable_reference_catalog_path().read_bytes())
        profile = _build_reference(catalog["Example_LowRes"])
        assert profile.to_dict()["time_position"] == expected


def test_model_registration_round_trips_default_and_variable_position(tmp_path, monkeypatch):
    from tests.test_cli_model_management import _load_model

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("OPENBENCH_HOME", raising=False)
    args = ["model", "register", "CoLM", "--time-position", "end", "--var-attr", "Latent_Heat:time_position=center"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, (result.output, result.exception)
    profile = _load_model(tmp_path, "CoLM")
    assert profile.time_position == "end"
    assert profile.variables["Latent_Heat"].time_position == "center"
    result = CliRunner().invoke(cli, [*args[:-1], "Latent_Heat:time_position=invalid"])
    assert result.exit_code != 0
    assert _load_model(tmp_path, "CoLM").variables["Latent_Heat"].time_position == "center"


def test_model_default_is_used_unless_scan_overrides_it(tmp_path, monkeypatch):
    from openbench.data import sim_scanner
    from openbench.data.registry.schema import ModelProfile
    from tests.test_sim_scanner import _write_grid_nc

    for month in (1, 2, 3):
        _write_grid_nc(tmp_path / f"run_hist_2000-{month:02}.nc", start=f"2000-{month + 1:02}-01", periods=1)
    profile = ModelProfile(name="CoLM", description="Test", time_position="start")
    monkeypatch.setattr(sim_scanner, "_model_profile", lambda model: profile)
    (case,) = sim_scanner.scan_simulation_roots([tmp_path], model_name="CoLM").cases
    assert "time_coordinate_mismatch" in case.unresolved
    from openbench.cli.sim import _show_time_position

    with CliRunner().isolation() as streams:
        _show_time_position(case)
        assert b"time_position=start (profile default)" in streams[0].getvalue()
    (case,) = sim_scanner.scan_simulation_roots([tmp_path], model_name="CoLM", time_position="end").cases
    assert "time_coordinate_mismatch" not in case.unresolved
    assert case.time_start == "2000-01-01T00:00:00"


def test_named_variable_timestamp_label(tmp_path, monkeypatch):
    from tests.test_cli_model_management import _load_model

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("OPENBENCH_HOME", raising=False)
    result = CliRunner().invoke(cli, ["model", "register", "CoLM", "-v", "TestClock name=q unit=1 time_position=end"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert _load_model(tmp_path, "CoLM").variables["TestClock"].time_position == "end"


def test_interactive_model_clock_registration(tmp_path, monkeypatch):
    from tests.test_cli_model_management import _load_model

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("OPENBENCH_HOME", raising=False)
    for name, clock in [("IntervalDemo", "End"), ("LegacyDemo", "Day=-1 days")]:
        result = CliRunner().invoke(
            cli, ["model", "register", name], input=f"grid\n0.25\nDay\nDemo\n{clock}\nLatent_Heat\nLE\nW/m2\n\n\n\n\n"
        )
        assert result.exit_code == 0, (result.output, result.exception)
        profile = _load_model(tmp_path, name)
        if name == "IntervalDemo":
            assert profile.time_position == "end"
        else:
            assert profile.time_offset["Day"] == "-1 days"
