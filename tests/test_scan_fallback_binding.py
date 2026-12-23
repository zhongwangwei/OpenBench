"""Stream discovery must preserve each field's physical units and conversions."""

import pytest

from openbench.cli._check_headers import declared_units
from openbench.cli.sim import _simulation_yaml
from openbench.config.adapter import build_legacy_namelists
from openbench.config.loader import _build_simulation
from openbench.config.schema import EvaluationConfig, OpenBenchConfig, ProjectConfig, ReferenceConfig
from openbench.data.registry.manager import get_registry
from openbench.data.sim_scanner import scan_simulation_roots
from tests.test_sim_scanner import _write_grid_nc


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
@pytest.mark.parametrize(
    "raw,item,other,unit,convert",
    [
        ("Qle", "Evapotranspiration", "Latent_Heat", "W m-2", "value / 2.5e6"),
        ("Evap", "Latent_Heat", "Evapotranspiration", "kg m-2 s-1", "value * 2.5e6"),
    ],
)
def test_scan_preserves_converted_fallback_on_shared_stream(tmp_path, mode, raw, item, other, unit, convert):
    root = tmp_path / "case"
    _write_grid_nc(root / f"{raw}_2000.nc", raw)
    _write_grid_nc(root / "R_2000.nc", "R")
    result = scan_simulation_roots([root], model_name="ECLand", **mode)
    simulation = _build_simulation(_simulation_yaml(result)["simulation"])
    label, entry = next(iter(simulation.items()))
    profile = get_registry().get_model("ECLand")
    override = entry.variables[item]
    assert override["prefix"] == raw + "_"
    assert declared_units(profile.variables[item], override)[raw.lower()] == unit
    cfg = OpenBenchConfig(
        ProjectConfig("test", str(tmp_path), [2000, 2000]),
        EvaluationConfig([item, other]),
        ReferenceConfig(),
        simulation,
    )
    _, _, sim = build_legacy_namelists(cfg)
    assert sim[item][label + "_varname"] == raw
    assert sim[item][label + "_convert"] == convert
    assert sim[item][label + "_varunit"] == profile.variables[item].varunit
    assert sim[other][label + "_varname"] == raw
    assert label + "_convert" not in sim[other]
