"""Catalog metadata must describe staged MPAS data without exposing raw cell fields."""

import pytest

from openbench.data.mpas_monthly import FIELDS
from openbench.data.registry.manager import RegistryManager


@pytest.mark.parametrize("model", ["MPAS", "MPAS_CoLM"])
def test_mpas_model_binds_normalized_fields(tmp_path, model):
    profile = RegistryManager(user_dir=tmp_path).get_model(model)
    assert profile is not None
    assert profile.tim_res == "Month" and profile.data_type == "grid"
    assert profile.grid_res is None
    expected = {name: (name, unit) for name, (unit, _) in FIELDS.items()}
    if model == "MPAS_CoLM":
        expected["Streamflow"] = ("f_discharge", "m3 s-1")
    assert {key: (value.varname, value.varunit) for key, value in profile.variables.items()} == expected
    for value in profile.variables.values():
        assert not (value.compute or value.fallbacks or value.accumulated)


def test_normalized_mpas_profiles_do_not_change_generic_model_inference(tmp_path, monkeypatch):
    from openbench.data.registry import manager
    from openbench.data.sim_scanner import _resolve_model

    registry = RegistryManager(user_dir=tmp_path)
    monkeypatch.setattr(manager, "get_registry", lambda: registry)
    variables = ["Surface_Albedo", "f_discharge"]
    assert _resolve_model("auto", tmp_path, tmp_path, "plain", variables)[0] == "CoLM"
    assert _resolve_model("MPAS_CoLM", tmp_path, tmp_path, "plain", variables)[0] == "MPAS_CoLM"
