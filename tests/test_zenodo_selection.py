"""Guard against verifying one input and evaluating a different cached release."""

from pathlib import Path

import pytest

from openbench.config import load_config
from openbench.config.adapter import effective_reference_layout
from openbench.config.resolver import resolve_all_references
from openbench.config.zenodo import _local_annual_inputs, prepare_zenodo
from openbench.data import zenodo_latest
from openbench.data.file_lookup import select_data_files
from openbench.data.registry.manager import get_registry
from openbench.data.registry.schema import VariableMapping


@pytest.mark.parametrize("native_count", [1, 11, 12])
@pytest.mark.parametrize("auto", [False, True])
def test_cache_planner_and_processing_agree_on_native_year(tmp_path, native_count, auto):
    mapping = VariableMapping(varname="rain", varunit="mm", prefix="p_", prefix_fallback=["_zenodo_"], suffix="_v1")
    native = [str(tmp_path / f"p_2020{month:02d}_v1.nc") for month in range(1, native_count + 1)]
    if native_count == 1:
        native = [str(tmp_path / "p_2020_v1.nc")]
    archive = [str(tmp_path / "p_zenodo_2020_v1.nc")]
    inventory = native + archive
    planned = _local_annual_inputs(str(tmp_path), mapping, [2020], "p_zenodo_" if auto else None, "year", inventory)
    selected, _ = select_data_files(
        str(tmp_path),
        mapping.prefix,
        mapping.suffix,
        2020,
        prefix_fallback=mapping.prefix_fallback,
        candidate_varnames=["rain"],
        inventory=inventory,
        read_names=lambda path: frozenset({"rain"}),
    )
    assert planned[2020] == selected == (archive if native_count == 11 else native)


@pytest.mark.parametrize("scope", ["variable", "dataset"])
def test_explicit_years_do_not_trigger_unnecessary_online_lookup(tmp_path, monkeypatch, scope):
    import yaml

    name, variable = "CLARA_3_LowRes", "Net_Radiation"
    config = tmp_path / "ob.yaml"
    data = yaml.safe_load((Path(__file__).parent / "test_config/fixtures/minimal.yaml").read_text())
    data["project"]["years"] = [2020, 2021]
    data["evaluation"]["variables"] = [variable]
    window = {"years": [2021, 2021]}
    override = {"variables": {variable: window}} if scope == "variable" else window
    data["reference"] = {"data_root": str(tmp_path), variable: name, "zenodo": "auto", "overrides": {name: override}}
    config.write_text(yaml.safe_dump(data))
    cfg = load_config(config)
    (ref,) = resolve_all_references(cfg, get_registry(), strict=True)
    directory = Path(effective_reference_layout(cfg, ref)[3])
    directory.mkdir(parents=True)
    (directory / "Rnmm2021.nc").touch()
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: pytest.fail(f"Unexpected lookup {doi}"))
    prepared = prepare_zenodo(cfg, resolved=[ref])
    assert not prepared.reference._zenodo_versions


def test_lowercase_logical_name_uses_published_variable(tmp_path, monkeypatch):
    import yaml

    name = "SMAPL3_LowRes"
    variable = "surface_soil_moisture"
    config = tmp_path / "example.yaml"
    data = yaml.safe_load((Path(__file__).parent / "test_config/fixtures/minimal.yaml").read_text())
    data["project"]["years"] = [2018, 2018]
    data["evaluation"]["variables"] = [variable]
    data["reference"] = {"data_root": str(tmp_path), variable: name, "zenodo": "auto"}
    config.write_text(yaml.safe_dump(data))
    cfg = load_config(config)
    (ref,) = resolve_all_references(cfg, get_registry(), strict=True)
    _, mapping, _, _ = effective_reference_layout(cfg, ref)
    file = {
        "filename": f"{mapping.prefix}{mapping.suffix or ''}.nc",
        "size": 2,
        "sha256": "b" * 64,
        "coverage": [2016, 2020],
    }
    manifest = {"dataset": name, "files": {"Surface_Soil_Moisture": file}}
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: (123, manifest))
    selected = prepare_zenodo(cfg, resolved=[ref])
    assert selected.reference._zenodo_versions[name][ref.var_name].record_id == 123


@pytest.mark.parametrize("grouping", ["year", "month", "day"])
def test_complete_date_folders_override_cached_archive(tmp_path, grouping):
    from datetime import date, timedelta

    stamps = {
        "year": ["2020"],
        "month": [f"2020-{i:02d}" for i in range(1, 13)],
        "day": [str(date(2020, 1, 1) + timedelta(days=i)) for i in range(366)],
    }[grouping]
    mapping = VariableMapping(varname="lw", varunit="W m-2", prefix="p_", prefix_fallback=["_zenodo_"])
    native = [str(tmp_path / stamp / "p_.nc") for stamp in stamps]
    archive = [str(tmp_path / "p_zenodo_2020.nc")]
    for inputs, expected in [(native, native), (native[:-1], archive)]:
        inventory = inputs + archive
        planned = _local_annual_inputs(str(tmp_path), mapping, [2020], "p_zenodo_", grouping, inventory)
        chosen, _ = select_data_files(
            str(tmp_path),
            "p_",
            "",
            2020,
            prefix_fallback=["_zenodo_"],
            candidate_varnames=["lw"],
            inventory=inventory,
            data_groupby=grouping,
        )
        assert planned[2020] == chosen == expected


def test_auto_resume_cannot_reuse_different_grid(tmp_path, monkeypatch):
    import json

    import yaml

    from openbench.config.zenodo import zenodo_run_metadata
    from openbench.util.exceptions import DataProcessingError

    dataset, variable = "ERA5LAND_LowRes", "Precipitation"
    path = tmp_path / "era.yaml"
    data = yaml.safe_load((Path(__file__).parent / "test_config/fixtures/minimal.yaml").read_text())
    data["project"].update(years=[2000, 2000], output_dir=str(tmp_path / "out"))
    data["evaluation"]["variables"] = [variable]
    data["reference"] = {"data_root": str(tmp_path / "root"), variable: dataset, "zenodo": "auto"}
    path.write_text(yaml.safe_dump(data))
    record = {"filename": "ERA5Land_2000_tp_1D_0p1.nc", "size": 1, "sha256": "a" * 64}
    manifest = {"dataset": dataset, "variable": variable, "years": {"2000": record}}
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: (24840957, manifest))
    saved = zenodo_run_metadata(prepare_zenodo(load_config(path)))
    target = tmp_path / "out/test-minimal/run_manifest.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps({"zenodo_references": saved}))
    data["reference"]["overrides"] = {dataset: {"grid_res": 0.5}}
    path.write_text(yaml.safe_dump(data))
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: pytest.fail("network"))
    with pytest.raises(DataProcessingError, match="grid resolution"):
        prepare_zenodo(load_config(path), resume=True)
