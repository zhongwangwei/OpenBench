"""Interval labels must survive YAML loading, resolution, and resume signatures."""

import pytest

from openbench.config.adapter import build_runner_bindings
from openbench.config.loader import ConfigError, load_config
from openbench.config.runtime_info import GeneralInfoReader
from openbench.data.registry.schema import ModelProfile, ReferenceDataset, VariableMapping
from openbench.runner.hashing import task_hash_payload
from tests.test_cli_check_preflight import _base_config, _install_registry, _Registry, _write_config


@pytest.fixture
def config(tmp_path, monkeypatch):
    names = ["Latent_Heat", "Sensible_Heat", "Net_Radiation"]
    variables = {name: VariableMapping(name, "W m-2") for name in names}
    ref = ReferenceDataset(
        name="DemoRef",
        description="",
        category="Energy",
        data_type="grid",
        tim_res="Day",
        data_groupby="Year",
        timezone=0,
        years=[2001, 2002],
        variables=variables,
        root_dir=str(tmp_path / "ref"),
    )
    model = ModelProfile(name="KnownModel", description="", variables=variables)
    _install_registry(monkeypatch, _Registry({"DemoRef": ref}, {"KnownModel": model}))
    return _base_config(tmp_path, variables=names, reference=dict.fromkeys(names, "DemoRef"))


def _payload(cfg, bindings):
    return task_hash_payload(
        cfg=cfg,
        bindings=bindings,
        var_name="Latent_Heat",
        sim_source="CaseA",
        ref_source="DemoRef",
        metric_vars=[],
        score_vars=[],
        comparison_vars=[],
        statistic_vars=[],
        input_file_signature_fn=lambda *_: {},
        regrid_backend_signature_fn=lambda: {},
    )


def test_label_precedence_and_task_identity(tmp_path, config):
    case = config["simulation"]["CaseA"]
    case.update(
        time_position="end",
        streams={"main": {"time_position": "Center"}},
        variables={
            "Latent_Heat": {"stream": "main", "time_position": "auto"},
            "Sensible_Heat": {"stream": "main"},
        },
    )
    config["reference"]["overrides"] = {
        "demoref": {"time_position": "START", "variables": {"Latent_Heat": {"time_position": "instant"}}}
    }
    cfg = load_config(_write_config(tmp_path, config))
    bindings = build_runner_bindings(cfg)
    nml = bindings.namelists
    for variable, sim, ref in [
        ("Latent_Heat", "auto", "instant"),
        ("Sensible_Heat", "center", "start"),
        ("Net_Radiation", "end", "start"),
    ]:
        info = GeneralInfoReader.__new__(GeneralInfoReader)
        info._set_source_attributes(nml.simulation, nml.reference, variable, "CaseA", "DemoRef")
        assert (info.sim_time_position, info.ref_time_position) == (sim, ref)
    payload = _payload(cfg, bindings)
    assert payload["reference"]["namelist"]["DemoRef_time_position"] == "instant"
    assert payload["simulation"]["namelist"]["CaseA_time_position"] == "auto"
    assert "openbench.data.time_position" in payload["openbench"]["source_modules"]


def test_default_label_is_auto(tmp_path, config):
    nml = build_runner_bindings(load_config(_write_config(tmp_path, config))).namelists
    assert nml.simulation["Latent_Heat"]["CaseA_time_position"] == "auto"
    assert nml.reference["Latent_Heat"]["DemoRef_time_position"] == "auto"


@pytest.mark.parametrize(
    "location",
    [
        "simulation.CaseA",
        "simulation.CaseA.streams.main",
        "simulation.CaseA.variables.Latent_Heat",
        "reference.overrides.DemoRef",
        "reference.overrides.DemoRef.variables.Latent_Heat",
    ],
)
def test_invalid_time_position_identifies_scope(tmp_path, config, location):
    node = config
    for key in location.split("."):
        node = node.setdefault(key, {})
    node["time_position"] = "tomorrow"
    with pytest.raises(ConfigError, match=location + ".time_position"):
        load_config(_write_config(tmp_path, config))


def test_auto_explicitly_replaces_reference_catalog_label(tmp_path, config):
    from openbench.data.registry.manager import get_registry

    dataset = get_registry().get_reference("DemoRef")
    dataset.time_position = "end"
    config["reference"]["overrides"] = {"DemoRef": {"variables": {"Latent_Heat": {"time_position": "auto"}}}}
    nml = build_runner_bindings(load_config(_write_config(tmp_path, config))).namelists
    assert nml.reference["Latent_Heat"]["DemoRef_time_position"] == "auto"
    assert nml.reference["Sensible_Heat"]["DemoRef_time_position"] == "end"
    assert dataset.time_position == "end"


def test_model_and_variable_profile_labels_are_defaults(tmp_path, config):
    from openbench.data.registry.manager import get_registry

    model = get_registry().get_model("KnownModel")
    model.time_position = "end"
    model.variables["Latent_Heat"].time_position = "center"
    case = config["simulation"]["CaseA"]
    nml = build_runner_bindings(load_config(_write_config(tmp_path, config))).namelists
    assert nml.simulation["Sensible_Heat"]["CaseA_time_position"] == "end"
    assert nml.simulation["Latent_Heat"]["CaseA_time_position"] == "center"
    case.update(
        time_position="auto",
        streams={"met": {"time_position": "instant"}},
        variables={"Sensible_Heat": {"stream": "met"}},
    )
    nml = build_runner_bindings(load_config(_write_config(tmp_path, config))).namelists
    assert nml.simulation["Latent_Heat"]["CaseA_time_position"] == "auto"
    assert nml.simulation["Sensible_Heat"]["CaseA_time_position"] == "instant"


def test_native_mpas_requires_auto_and_preserves_shared_defaults():
    from openbench.config.adapter import simulation_file_layout
    from openbench.config.loader import _build_simulation

    cases = {
        "_defaults": {
            "root_dir": ".",
            "streams": {"diag": {"time_position": "auto"}},
            "variables": {"T": {"stream": "diag"}},
        },
        "native": {"model": "MPAS", "mpas": {"mesh_file": "mesh.nc"}},
        "regular": {"model": "Other", "time_position": "end"},
    }
    entries = _build_simulation(cases)
    assert entries["native"].time_position == "auto"
    assert "time_position" not in entries["native"].variables["T"]
    assert entries["regular"].streams["diag"]["time_position"] == "auto"
    assert simulation_file_layout(entries["regular"], None, "T")["time_position"] == "auto"
    cases["native"]["variables"] = {"T": {"time_position": "start"}}
    with pytest.raises(ConfigError, match="native MPAS requires time_position: auto"):
        _build_simulation(cases)


def test_native_cama_rejects_double_adjustment(monkeypatch):
    from openbench.config.adapter import simulation_file_layout
    from openbench.config.schema import SimulationEntry

    monkeypatch.setattr(
        "openbench.data.cama.binding", lambda *args, **kwargs: {"prefix": "o_outflw", "cama_format": "nc"}
    )
    entry = SimulationEntry(model="CaMa-Flood", root_dir=".", time_position="end")
    assert "requires time_position: auto" in simulation_file_layout(entry, None, "Streamflow")["routing_error"]
    entry.time_position = "auto"
    assert not simulation_file_layout(entry, None, "Streamflow")["routing_error"]
