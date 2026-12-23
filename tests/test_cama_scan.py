"""Discover native CaMa-Flood streams without using restart files as simulations."""

import io
import json
from contextlib import redirect_stdout
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest
import yaml
from click.testing import CliRunner

from openbench.cli.init_cmd import _infer_project_resolution_fields
from openbench.cli.sim import _show_native_streams, _simulation_yaml, sim
from openbench.data.cama import binding, open_native
from openbench.data.sim_scanner import scan_simulation_roots


def _write_output(directory, fmt, field="outflw", value=1.0):
    directory.mkdir(exist_ok=True)
    units = "m3" if field in {"totsto", "storge"} else "m3/s"
    (directory / "restart2001010100.nc").touch()
    if fmt == "bin":
        (directory / "input_cmf.nam").write_text(
            "&NOUTPUT\n CVARSOUT='outflw', IFRQ_OUT=24, LOUTCDF=.FALSE.\n/\n&NRUNVER\n LLEAPYR=.FALSE.\n/\n"
        )
        (directory / "mapdata.txt").write_text(" NX 4\n NY 2\n NLFP 10\n")
        np.full((365, 2, 4), value, dtype="<f4").tofile(directory / f"{field}2001.bin")
    else:
        with netCDF4.Dataset(directory / f"o_{field}2001.nc", "w") as nc:
            for dim, values in (("lat", [10.25, 10.0]), ("lon", [100.0, 100.25, 100.5, 100.75])):
                nc.createDimension(dim, len(values))
                nc.createVariable(dim, "f4", (dim,))[:] = values
            nc.createDimension("time", None)
            time = nc.createVariable("time", "f8", ("time",))
            time.units = "seconds since 2001-01-01 00:00"
            time[:] = np.arange(1, 366) * 86400
            out = nc.createVariable(field, "f4", ("time", "lat", "lon"), fill_value=1e20)
            out.units = units
            out.cell_method = "time: mean"
            out[:] = value


@pytest.mark.parametrize("mode", ["quick", "sample", "deep"])
@pytest.mark.parametrize("fmt", ["nc", "bin"])
def test_native_simulation_traversal(tmp_path, capsys, mode, fmt):
    directory = tmp_path / "experiment"
    _write_output(directory, fmt)
    result = scan_simulation_roots([tmp_path], quick=mode == "quick", sample_files=mode == "sample")
    (case,) = result.cases
    assert case.root_dir == directory
    assert not case.unresolved
    assert case.model == "CaMa-Flood"
    assert case.provenance["cama_format"] == fmt
    assert "outflw" in case.variables
    assert "Streamflow" in case.variable_overrides
    assert case.tim_res == "Day" and case.data_groupby == "Year"
    _show_native_streams(case)
    preview = capsys.readouterr().out
    assert "River & Lake Routing · CaMa-Flood" in preview
    assert "native grid" in preview and fmt in preview
    sim = _simulation_yaml(result)["simulation"]
    ref = SimpleNamespace(data_type="stn", variables={})
    assert _infer_project_resolution_fields({"Streamflow": ref}, sim)["_native_stations"]


def test_binary_only_and_restart_only(tmp_path):
    _write_output(tmp_path / "binary", "bin")
    (tmp_path / "binary" / "restart2001010100.nc").unlink()
    _write_output(tmp_path / "restart_only", "bin")
    (tmp_path / "restart_only" / "outflw2001.bin").unlink()
    (tmp_path / "unrelated").mkdir()
    (tmp_path / "unrelated" / "outflw2001.bin").touch()
    result = scan_simulation_roots([tmp_path], quick=True)
    assert [c.label for c in result.cases] == ["binary"]


def test_truncated_binary_scan_error(tmp_path):
    directory = tmp_path / "experiment"
    _write_output(directory, "bin")
    (directory / "outflw2001.bin").write_bytes(b"bad")
    result = CliRunner().invoke(sim, ["scan", str(directory), "--model", "CaMa-Flood", "--dry-run"])
    assert result.exit_code == 1
    assert "Error:" in result.output and "outflw2001.bin" in result.output


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("fmt", ["bin", "nc"])
def test_native_cama_gui_preview(tmp_path, request, remote, monkeypatch, fmt):
    pytest.importorskip("PySide6")
    request.getfixturevalue("qapp")
    from openbench.gui.config_manager import ConfigManager, is_builtin_model, model_definition_from_registry
    from openbench.gui.controller import WizardController
    from openbench.gui.pages import page_sim_data as page

    _write_output(tmp_path / "routing", fmt)
    if remote:

        def run_locally(ssh_manager, script, **kwargs):
            with redirect_stdout(io.StringIO()) as output:
                exec(compile(script, "<remote-scan-script>", "exec"), {})
            return json.loads(output.getvalue())

        monkeypatch.setattr("openbench.gui.remote_python.run_remote_python_json", run_locally)
        cases, meta = page.scan_simulation_cases_remote(None, str(tmp_path))
    else:
        cases, meta = page._scan_local_cases(str(tmp_path))
    info = meta["routing"]
    assert info["model"] == "CaMa-Flood"
    assert info["files"] == []
    expected = f"River & Lake Routing · CaMa-Flood ({fmt}, native grid"
    assert expected in page._scan_summary({"routing": "CaMa"}, meta, [], None, "en")
    controller = WizardController()
    controller._config["evaluation_items"] = {"Streamflow": True}
    widget = page.PageSimData(controller)
    assert "CaMa-Flood" in widget._model_names and "CaMa" not in widget._model_names
    assert "CaMaFlood" in widget._model_names
    assert is_builtin_model("CaMa-Flood")
    assert model_definition_from_registry("CaMa-Flood")["general"]["model"] == "CaMa-Flood"
    widget._add_case_row(
        *cases[0], model_name="CaMa", variable_overrides=info["variable_overrides"], scan_metadata=info
    )
    assert any(expected in label.text() for label in widget.findChildren(page.QLabel))
    assert "Streamflow" in widget._get_available_variables()
    manager = ConfigManager()
    widget.save_to_config()
    cfg = yaml.safe_load(manager.generate_config_yaml(controller.config))
    assert cfg["simulation"]["routing"]["model"] == "CaMa-Flood"
    assert "cama_format" not in cfg["simulation"]["routing"]
    controller._config = manager.unified_to_gui_config(cfg)
    widget.load_from_config()
    assert widget.get_selected_cases()[0]["cama_format"] == fmt
    notices = []
    monkeypatch.setattr(page.QMessageBox, "information", lambda _, title, text: notices.append(title))
    monkeypatch.setattr(page.QMessageBox, "warning", lambda _, title, text: pytest.fail(text))
    widget._validate_data()
    assert notices == ["Validation OK"]


@pytest.mark.parametrize("fmt", ["nc", "bin"])
@pytest.mark.parametrize(
    "variable,new,old,unit",
    [
        ("Streamflow", "totout", "outflw", "m3 s-1"),
        ("Surface_Water_Storage", "totsto", "storge", "m3"),
    ],
)
def test_native_alias_priority(tmp_path, fmt, variable, new, old, unit):
    root = tmp_path / "river"
    stem = "o_" if fmt == "nc" else ""
    for field, value in [(old, 1.0), (new, 2.0)]:
        _write_output(root, fmt, field, value)
        for quick in (True, False):
            result = scan_simulation_roots([root], quick=quick, quick_variables=[variable])
            entry = _simulation_yaml(result)["simulation"][result.cases[0].label]
            assert entry["variables"] == {variable: dict(prefix=stem + field, varname=field, varunit=unit)}
        automatic = binding(root, variable, "", {}, [2001], deep=True)
        assert automatic["varname"] == field
        with open_native(root / f"{automatic['prefix']}2001.{fmt}") as ds:
            assert ds[field][0, 0, 0].values == value
    assert binding(root, variable, stem + old, {})["varname"] == old
    assert binding(root, variable, "", {"varname": old})["varname"] == old


def test_native_netcdf_precedes_binary_alias(tmp_path):
    _write_output(tmp_path, "nc", "outflw")
    _write_output(tmp_path, "bin", "totout")
    (case,) = scan_simulation_roots([tmp_path], quick=True).cases
    assert case.variable_overrides["Streamflow"]["prefix"] == "o_outflw"
    assert binding(tmp_path, "Streamflow", "", {})["prefix"] == "o_outflw"


@pytest.mark.parametrize("name", ["auto", "CaMa", "CaMa-Flood", "CaMaFlood", "cama_flood"])
def test_standalone_cli_model_name_and_binding(tmp_path, name):
    from openbench.config.adapter import simulation_file_layout
    from openbench.config.loader import _build_simulation
    from openbench.data.registry.manager import get_registry

    directory = tmp_path / "run"
    _write_output(directory, "bin")
    output = tmp_path / "sim.yaml"
    report = tmp_path / "report.yaml"
    result = CliRunner().invoke(
        sim, ["scan", str(directory), "--auto", "--model", name, "--output", str(output), "--report", str(report)]
    )
    assert result.exit_code == 0, result.output
    assert "model=CaMa-Flood" in result.output
    assert yaml.safe_load(report.read_text())["cases"][0]["model"] == "CaMa-Flood"
    simulation = yaml.safe_load(output.read_text())["simulation"]
    assert simulation["run"]["model"] == "CaMa-Flood"
    registry = get_registry()
    for alias in ("CaMa", "CaMa-Flood", "CaMaFlood", "cama_flood"):
        simulation["run"]["model"] = alias
        entry = _build_simulation(simulation)["run"]
        profile = registry.get_model(entry.model)
        assert profile.name == ("CaMaFlood" if alias == "CaMaFlood" else "CaMa")
        layout = simulation_file_layout(entry, profile, "Streamflow")
        assert layout["inline_vars"]["cama_format"] == "bin"
        assert not layout["routing_error"]
