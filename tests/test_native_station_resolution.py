"""Different native grids require a shared target only for spatial comparisons."""

import pytest

from openbench.config import ConfigError
from openbench.config.resolver import derive_target_resolution_context, resolve_all_references
from openbench.config.schema import EvaluationConfig, OpenBenchConfig, ProjectConfig, ReferenceConfig, SimulationEntry
from openbench.data.registry.manager import RegistryManager


@pytest.fixture
def native_case(tmp_path):
    cfg = OpenBenchConfig(
        project=ProjectConfig(name="native", output_dir=str(tmp_path), years=[2002, 2002], tim_res="Month"),
        evaluation=EvaluationConfig(variables=["Streamflow"]),
        reference=ReferenceConfig(sources={"Streamflow": "OpenBench_Streamflow_Monthly"}),
        simulation={
            label: SimulationEntry(model="CaMa", root_dir=str(tmp_path / label), tim_res="Day", grid_res=spacing)
            for label, spacing in [("fine", 0.1), ("coarse", 0.25)]
        },
    )
    return cfg, RegistryManager(user_dir=tmp_path / "registry")


def test_station_target_keeps_native_grids(native_case):
    cfg, registry = native_case
    assert derive_target_resolution_context(cfg, registry).grid_res is None
    (ref,) = resolve_all_references(cfg, registry)
    assert ref.status == "ok" and ref.ref_ds.data_type == "stn"


@pytest.mark.parametrize("other", ["ERA5LAND_LowRes", "ERA5LAND", "missing"])
def test_mixed_or_unresolved_targets_still_require_grid(native_case, other):
    cfg, registry = native_case
    cfg.reference.sources["Streamflow"] = ["OpenBench_Streamflow_Monthly", other]
    with pytest.raises(ConfigError, match="grid_res values differ"):
        derive_target_resolution_context(cfg, registry)


def test_station_time_conflict_still_requires_target(native_case):
    cfg, registry = native_case
    cfg.project.tim_res = None
    cfg.simulation["fine"].tim_res = "Month"
    with pytest.raises(ConfigError, match="tim_res values differ"):
        derive_target_resolution_context(cfg, registry)


def test_grid_override_disables_station_only_resolution_exemption(native_case):
    cfg, registry = native_case
    cfg.reference.overrides = {"openbench_streamflow_monthly": {"data_type": "grid"}}
    with pytest.raises(ConfigError, match="grid_res values differ"):
        derive_target_resolution_context(cfg, registry)


def test_missing_station_variable_does_not_exempt_conflicting_grids(native_case):
    cfg, registry = native_case
    cfg.evaluation.variables = ["Sensible_Heat"]
    cfg.reference.sources = {"Sensible_Heat": "OpenBench_Streamflow_Monthly"}
    with pytest.raises(ConfigError, match="grid_res values differ"):
        derive_target_resolution_context(cfg, registry)
