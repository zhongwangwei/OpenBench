import pytest
import yaml

from openbench.data.registry.manager import (
    _build_model,
    _deep_merge_model,
    _merge_variable_mapping,
    model_snapshot_overlay,
)


def test_model_stream_defaults_round_trip_and_overlay():
    raw = {
        "name": "Mixed",
        "streams": {"Diag": {"prefix": "diag.", "tim_res": "Day"}},
        "variables": {"T": {"stream": "diag", "varname": "temp", "tim_res": "Hour", "data_groupby": "Year"}},
    }
    model = _build_model(raw)
    assert _build_model(yaml.safe_load(yaml.safe_dump(model.to_dict()))) == model
    changed = _deep_merge_model(model, {"streams": {"DIAG": {"prefix": ""}}, "variables": {"T": {"varunit": "K"}}})
    assert changed.streams == {"Diag": {"prefix": "", "tim_res": "Day"}}
    assert changed.variables["T"].stream.lower() == "diag"
    assert changed.variables["T"].tim_res == "Hour"
    assert changed.variables["T"].data_groupby == "Year"
    assert model.streams["Diag"]["prefix"] == "diag."
    cleared = _build_model({"name": "Mixed", "variables": {"T": {"varname": "temp"}}})
    assert "streams" not in cleared.to_dict()
    assert _deep_merge_model(model, model_snapshot_overlay(cleared, model)) == cleared


@pytest.mark.parametrize("bad", [{"stream": "missing"}, {"data_groupby": "bad"}, {"tim_res": "bad"}])
def test_invalid_model_stream_binding(bad):
    with pytest.raises(ValueError):
        _build_model({"name": "Mixed", "variables": {"T": bad}})


def test_reference_overlay_ignores_simulation_stream_fields():
    mapping = _merge_variable_mapping(
        None, {"stream": "diag", "tim_res": "Hour", "data_groupby": "Day"}, include_reference_fields=True
    )
    assert mapping.to_dict() == {"varname": "", "varunit": ""}


def test_duplicate_model_stream_overlay_rejected():
    with pytest.raises(ValueError, match="duplicate stream"):
        _deep_merge_model(_build_model({"name": "Mixed"}), {"streams": {"land": {}, "Land": {}}})
