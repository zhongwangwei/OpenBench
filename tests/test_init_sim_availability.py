from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner

from openbench.cli.init_cmd import _choose_simulation_cases, _scan_simulation_config
from openbench.data import sim_scanner
from openbench.data.registry.schema import FallbackVar, VariableMapping
from openbench.data.sim_scanner import SimulationCase, SimulationScanResult


def test_simulation_availability_uses_only_scanned_metadata():
    from openbench.data.sim_availability import simulation_availability

    profile = SimpleNamespace(
        variables={
            "Total_Runoff": VariableMapping("ro", "", fallbacks=[FallbackVar("runoff_total")]),
            "Latent_Heat": VariableMapping("le", ""),
            "Net_Radiation": VariableMapping("rn", "", compute="ds['sw'] - ds['lw']"),
            "Surface_Albedo": VariableMapping("alb", "", compute="ds[var]"),
            "Sensible_Heat": VariableMapping("sh", ""),
        }
    )
    requested = ["Runoff", "Latent_Heat", "Net_Radiation", "Surface_Albedo", "Sensible_Heat"]
    fields = ["RUNOFF_TOTAL", "sw", "lw", "LE_sim"]
    overrides = {"Latent_Heat": {"varname": "le_sim"}}
    assert simulation_availability(requested, fields, profile, overrides) == {
        "Runoff": "Direct",
        "Latent_Heat": "Direct",
        "Net_Radiation": "Computable",
        "Surface_Albedo": "Unknown",
        "Sensible_Heat": "Missing",
    }
    assert simulation_availability(["Net_Radiation"], ["sw"], profile) == {"Net_Radiation": "Missing"}
    assert simulation_availability(["Net_Radiation"], ["sw"], profile, sampled=True) == {"Net_Radiation": "Unknown"}
    assert simulation_availability(["Latent_Heat"], [], profile) == {"Latent_Heat": "Unknown"}


@pytest.mark.parametrize("answer", ["all", "yes", "no"])
def test_multiple_simulation_cases_support_previous_confirmation_answers(monkeypatch, tmp_path, answer):
    cases = [SimulationCase(name, tmp_path / name, "CoLM", 1) for name in ("A", "B")]
    monkeypatch.setattr(click, "prompt", lambda *args, **kwargs: answer)
    assert _choose_simulation_cases(cases) == ([] if answer == "no" else cases)


@pytest.mark.parametrize("selection", ["1", "control", "bad\n4\n1,Control"])
def test_select_simulation_before_station_materialization_and_model_retry(tmp_path, monkeypatch, selection):
    cases = [
        SimulationCase("Control", tmp_path / "control", "CoLM2024", 1, years=[2000, 2001], variables=["QRUNOFF"]),
        SimulationCase("Other", tmp_path / "other", "UNRESOLVED", 1, unresolved=["model"], station_layout="flat"),
    ]

    def scan(roots, **kwargs):
        assert kwargs["quick"] is True
        assert kwargs["model_name"] == "auto"
        return SimulationScanResult(roots, cases, [cases[1]])

    monkeypatch.setattr(sim_scanner, "scan_simulation_roots", scan)
    monkeypatch.setattr(sim_scanner, "materialize_station_cases", lambda *args, **kwargs: pytest.fail("full scan"))

    @click.command()
    def select():
        selected = _scan_simulation_config(
            [str(tmp_path)],
            model_name="auto",
            output_path=tmp_path / "openbench.yaml",
            variables=["Total_Runoff"],
            case_depth=5,
            case_pattern=None,
            exclude=(),
            climatology="auto",
        )
        assert list(selected) == ["Control"]

    result = CliRunner().invoke(select, input=selection + "\n")
    assert result.exit_code == 0, result.output
    assert "2000-2001" in result.output and str(cases[0].root_dir) in result.output
    assert "Total_Runoff" in result.output


def test_retry_scans_only_selected_unresolved_case_and_preserves_its_label(tmp_path, monkeypatch):
    unresolved = SimulationCase("Control", tmp_path / "history", "UNRESOLVED", 1, unresolved=["model"])
    resolved = SimulationCase("Known", tmp_path / "known", "CLM5", 1)
    other = SimulationCase("Other", tmp_path / "other", "UNRESOLVED", 1, unresolved=["model"])

    def scan(roots, **kwargs):
        if kwargs["model_name"] == "auto":
            return SimulationScanResult(roots, [unresolved, resolved, other], [unresolved, other])
        assert roots == [unresolved.root_dir]
        assert kwargs["case_depth"] == 0 and kwargs["case_pattern"] is None
        return SimulationScanResult(roots, [SimulationCase("History", unresolved.root_dir, "CoLM", 0)])

    monkeypatch.setattr(sim_scanner, "scan_simulation_roots", scan)
    answers = iter(["1,2", "CoLM"])
    monkeypatch.setattr(click, "prompt", lambda *args, **kwargs: next(answers))
    selected = _scan_simulation_config(
        [str(tmp_path)],
        model_name="auto",
        output_path=tmp_path / "openbench.yaml",
        case_depth=5,
        case_pattern="*",
        exclude=(),
        climatology="auto",
    )
    assert selected["Control"]["model"] == "CoLM"
    assert selected["Known"]["model"] == "CLM5"
    assert "Other" not in selected


@pytest.mark.parametrize(("evap", "lai"), [("QFLX_EVAP_TOT_", "TLAI_"), ("hist.h0.", "hist.h1.")])
def test_init_rejects_incompatible_simulation_streams(tmp_path, monkeypatch, evap, lai):
    from tests.test_sim_scanner import _write_grid_nc

    _write_grid_nc(tmp_path / f"{evap}2000.nc")
    _write_grid_nc(tmp_path / f"{lai}2000.nc", var_name="TLAI", freq="D", periods=366)
    monkeypatch.setattr("openbench.cli.init_cmd._wizard_confirm", lambda *a, **kw: True)

    with pytest.raises(click.ClickException, match="Ambiguous simulation files"):
        _scan_simulation_config(
            [str(tmp_path)],
            model_name="CLM5",
            output_path=tmp_path / "openbench.yaml",
            variables=["Evapotranspiration", "Leaf_Area_Index"],
            case_depth=5,
            case_pattern=None,
            exclude=(),
            climatology="auto",
        )


@pytest.mark.parametrize("periods", [12, 6])
def test_init_keeps_grid_override_and_rejects_unknown_cadence(tmp_path, monkeypatch, periods):
    import netCDF4

    from tests.test_sim_scanner import _write_grid_nc

    _write_grid_nc(tmp_path / "QFLX_EVAP_TOT_2000.nc")
    lai = tmp_path / "TLAI_2000.nc"
    _write_grid_nc(lai, var_name="TLAI", periods=periods)
    with netCDF4.Dataset(lai, "r+") as nc:
        nc.variables["lat"][:] = [10.0, 10.25, 10.5]
    monkeypatch.setattr("openbench.cli.init_cmd._wizard_confirm", lambda *a, **kw: True)

    def scan():
        return _scan_simulation_config(
            [str(tmp_path)],
            model_name="CLM5",
            output_path=tmp_path / "openbench.yaml",
            variables=["Evapotranspiration", "Leaf_Area_Index"],
            case_depth=5,
            case_pattern=None,
            exclude=(),
            climatology="auto",
        )

    if periods == 6:
        with pytest.raises(click.ClickException, match="could not verify"):
            scan()
    else:
        (case,) = scan().values()
        assert case["grid_res"] == 0.5
        assert case["variables"]["Leaf_Area_Index"]["grid_res"] == 0.25


@pytest.mark.parametrize("accept", [True, False])
def test_init_confirms_unsampled_streams_once_per_selection(tmp_path, monkeypatch, capsys, accept):
    from tests.test_sim_scanner import _write_grid_nc

    for label in ("Control", "Experiment"):
        for field in ("QFLX_EVAP_TOT", "QSOIL", "TLAI", "ZWT"):
            _write_grid_nc(tmp_path / label / f"{field}_2000.nc", var_name=field)
    prompts = []
    monkeypatch.setattr("openbench.cli.init_cmd._choose_simulation_cases", lambda cases: cases)

    def confirm(message, *, default):
        prompts.append((message, default))
        return accept

    monkeypatch.setattr("openbench.cli.init_cmd._wizard_confirm", confirm)
    selected = _scan_simulation_config(
        [str(tmp_path)],
        model_name="CLM5",
        output_path=tmp_path / "openbench.yaml",
        variables=["Evapotranspiration", "Water_Table_Depth", "Leaf_Area_Index", "Ground_Evaporation"],
        case_depth=5,
        case_pattern=None,
        exclude=(),
        climatology="auto",
    )
    assert len(prompts) == 1 and prompts[0][1] is False
    output = capsys.readouterr().out
    assert output.count("ZWT_2000.nc") == 2
    assert "Control" in output and "Experiment" in output
    assert "0.5°" in output and "Month" in output and "Year" in output
    if accept:
        assert "Control" in selected and "Experiment" in selected
    else:
        assert selected is None


@pytest.mark.parametrize(("evap", "lai"), [("QFLX_EVAP_TOT_", "TLAI_"), ("hist.h0.", "hist.h1.")])
@pytest.mark.parametrize("item", ["Evapotranspiration", "Leaf_Area_Index", "both"])
def test_init_matches_only_selected_streams_with_equal_time_counts(tmp_path, monkeypatch, evap, lai, item):
    import netCDF4

    from tests.test_sim_scanner import _write_grid_nc

    _write_grid_nc(tmp_path / f"{evap}2000.nc")
    second = tmp_path / f"{lai}2000.nc"
    _write_grid_nc(second, var_name="TLAI", freq="8D", periods=12)
    with netCDF4.Dataset(second, "r+") as nc:
        nc.variables["lat"][:] = [10.0, 10.25, 10.5]
    monkeypatch.setattr("openbench.cli.init_cmd._wizard_confirm", lambda *a, **kw: True)

    def scan():
        return _scan_simulation_config(
            [str(tmp_path)],
            model_name="CLM5",
            output_path=tmp_path / "openbench.yaml",
            variables=["Evapotranspiration", "Leaf_Area_Index"] if item == "both" else [item],
            case_depth=5,
            case_pattern=None,
            exclude=(),
            climatology="auto",
        )

    if item == "both":
        with pytest.raises(click.ClickException, match="Ambiguous simulation files"):
            scan()
        return
    (case,) = scan().values()
    expected = (evap, 0.5, "Month") if item == "Evapotranspiration" else (lai, 0.25, "8Day")
    assert (case["variables"][item]["prefix"], case["grid_res"], case["tim_res"]) == expected


def test_init_rejects_different_grids_in_selected_computation(tmp_path, monkeypatch):
    import netCDF4

    from tests.test_sim_scanner import _write_grid_nc

    _write_grid_nc(tmp_path / "FSR_2000.nc", var_name="FSR")
    incoming = tmp_path / "FSDS_2000.nc"
    _write_grid_nc(incoming, var_name="FSDS")
    with netCDF4.Dataset(incoming, "r+") as nc:
        nc.variables["lat"][:] = [10.0, 10.25, 10.5]

    monkeypatch.setattr("openbench.cli.init_cmd._wizard_confirm", lambda *a, **kw: True)
    with pytest.raises(click.ClickException, match="Ambiguous simulation files"):
        _scan_simulation_config(
            [str(tmp_path)],
            model_name="CLM5",
            output_path=tmp_path / "openbench.yaml",
            variables=["Surface_Albedo"],
            case_depth=5,
            case_pattern=None,
            exclude=(),
            climatology="auto",
        )
