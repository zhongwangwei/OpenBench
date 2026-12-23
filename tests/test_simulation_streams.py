"""A single simulation can bind variables to independent file layouts."""

from pathlib import Path

import pytest
import yaml

from openbench.config.adapter import build_legacy_namelists, simulation_file_layout
from openbench.config.loader import ConfigError, _build_simulation, load_config


def test_streams_merge_defaults_and_resolve_in_variable_directory(tmp_path):
    import netCDF4

    river = tmp_path / "routing"
    river.mkdir()
    with netCDF4.Dataset(river / "flow_2001-01.nc", "w") as nc:
        nc.createVariable("f_discharge", "f4")
    config = {
        "project": {"name": "mixed", "output_dir": "./out", "years": [2001, 2001], "tim_res": "Month", "grid_res": 0.5},
        "evaluation": {"variables": ["Streamflow", "Sensible_Heat"]},
        "reference": {"Streamflow": "GRDC", "Sensible_Heat": "FLUXNET_PLUMBER2"},
        "simulation": {
            "_defaults": {
                "model": "CoLM2024",
                "prefix": "default_",
                "streams": {
                    "routing": {"prefix": "old_", "tim_res": "day", "data_groupby": "Month", "grid_res": 0.25},
                    "diag": {"prefix": "diag.", "tim_res": "6Hour", "data_groupby": "Day"},
                },
                "variables": {"Streamflow": {"stream": "routing"}},
            },
            "coupled": {
                "root_dir": str(tmp_path),
                "streams": {"routing": {"sub_dir": "routing", "prefix": "flow_"}},
                "variables": {"Sensible_Heat": {"stream": "DIAG", "prefix": "specific.", "varname": "hfx"}},
            },
        },
    }
    path = tmp_path / "mixed.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    cfg = load_config(path)
    entry = cfg.simulation["coupled"]
    assert entry.streams["diag"]["prefix"] == "diag."
    assert simulation_file_layout(entry, None, "Sensible_Heat")["prefix"] == "specific."
    _, _, sim = build_legacy_namelists(cfg)
    streamflow = sim["Streamflow"]
    assert Path(streamflow["coupled_dir"]) == river
    assert streamflow["coupled_varname"] == "f_discharge"
    assert streamflow["coupled_tim_res"] == "Day"
    assert streamflow["coupled_data_groupby"] == "Month"
    assert streamflow["coupled_grid_res"] == 0.25
    assert sim["Sensible_Heat"]["coupled_tim_res"] == "6Hour"
    assert sim["Sensible_Heat"]["coupled_data_groupby"] == "Day"


@pytest.mark.parametrize(
    "streams, binding, error",
    [
        ([], "diag", "streams must be a mapping"),
        ({"diag": "file"}, "diag", "streams.diag must be a mapping"),
        ({"diag": {}, "Diag": {}}, "diag", "duplicate"),
        ({"diag": {"tim_res": "Never"}}, "diag", "tim_res"),
        ({"diag": {"data_groupby": "Subday"}}, "diag", "data_groupby"),
        ({"diag": {"prefix": 1}}, "diag", "prefix"),
        ({"diag": {"grid_res": -1}}, "diag", "grid_res"),
        ({"diag": {"varname": "t2m"}}, "diag", "varname"),
        ({"diag": {}}, "unknown", "unknown"),
        ({}, None, "non-empty string"),
    ],
)
def test_invalid_streams_fail_during_load(streams, binding, error):
    case = {"model": "M", "root_dir": ".", "streams": streams, "variables": {"T": {"stream": binding}}}
    with pytest.raises(ConfigError, match=error):
        _build_simulation({"case": case})


def test_stream_names_ignore_case_without_variable_aliases():
    cfg = _build_simulation(
        {
            "_defaults": {
                "model": "M",
                "root_dir": ".",
                "streams": {"Runoff": {"prefix": "a"}, "Total_Runoff": {"prefix": "b"}},
            },
            "plain": {"streams": {"RUNOFF": {"suffix": "q"}}, "variables": {"T": {"stream": "runoff"}}},
        }
    )["plain"]
    assert simulation_file_layout(cfg, None, "T")["prefix"] == "a"
    assert cfg.streams == {"Runoff": {"prefix": "a", "suffix": "q"}, "Total_Runoff": {"prefix": "b"}}
    # Inherited fields must not become permanent inline overrides when saved.
    assert cfg.variables["T"] == {"stream": "Runoff"}
    cfg.streams["Runoff"]["prefix"] = "fresh_"
    assert simulation_file_layout(cfg, None, "T")["prefix"] == "fresh_"
    assert cfg.mpas is None


def test_mpas_is_explicit_and_keeps_relative_mesh_path():
    case = {"model": "MPAS", "root_dir": "/sim"}
    options = {"mesh_file": "geo/mesh.nc", "land_only": False, "signed_udrunoff": True}
    cases = _build_simulation(
        {
            "plain": case,
            "minimal": {**case, "mpas": {"mesh_file": "geo/mesh.nc"}},
            "custom": {**case, "mpas": options},
        }
    )
    assert cases["plain"].mpas is None
    assert cases["minimal"].mpas == {"mesh_file": "geo/mesh.nc", "land_only": True, "signed_udrunoff": False}
    assert cases["custom"].mpas == options


@pytest.mark.parametrize(
    "mpas",
    [
        False,
        None,
        {},
        {"mesh_file": " "},
        {"mesh_file": 5},
        {"mesh_file": "m.nc", "land_only": "false"},
        {"mesh_file": "m.nc", "signed_udrunoff": 1},
        {"mesh_file": "m.nc", "land_only": None},
        {"mesh_file": "m.nc", "other": True},
    ],
)
def test_invalid_mpas_settings(mpas):
    with pytest.raises(ConfigError, match="simulation.case.mpas"):
        _build_simulation({"case": {"model": "M", "root_dir": ".", "mpas": mpas}})


@pytest.mark.parametrize("inherited", [False, True])
def test_compute_cannot_search_across_streams(tmp_path, inherited):
    from click.testing import CliRunner

    from openbench.cli.main import cli

    variable = {"stream": "diag"}
    if not inherited:
        variable["compute"] = "ds['a'] / ds['b']"
    entry = {
        "model": "BCC_AVIM" if inherited else "custom",
        "root_dir": str(tmp_path),
        "streams": {"diag": {"prefix": "diag."}, "history": {"prefix": "diag.", "sub_dir": "./"}},
        "variables": {"Surface_Albedo": variable},
    }
    raw = {
        "project": {"name": "streams", "output_dir": "./out", "years": [2001, 2001]},
        "evaluation": {"variables": ["Surface_Albedo"]},
        "reference": {"Surface_Albedo": "CLARA"},
        "simulation": {"case": entry},
    }
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    result = CliRunner().invoke(cli, ["check", str(path)])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.output
    assert "Surface_Albedo" in result.output and "shares a directory" in result.output

    entry["streams"]["history"]["sub_dir"] = "daily"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert load_config(path).simulation["case"].variables["Surface_Albedo"]["stream"] == "diag"


def test_direct_stream_binding_matches_loaded_config_and_check(tmp_path):
    from openbench.cli.check import _effective_sim_values
    from openbench.config.resolver import _effective_entry_resolution
    from openbench.config.schema import SimulationEntry

    fields = dict(
        model="Demo",
        root_dir=str(tmp_path),
        prefix="main_",
        time_position="end",
        streams={
            "Land": dict(
                prefix="land_", suffix="_avg", tim_res="Day", grid_res=0.1, data_groupby="Month", sub_dir="land"
            )
        },
        variables={"T": dict(stream="LAND", suffix="", time_position="auto")},
    )
    for entry in (SimulationEntry(**fields), _build_simulation({"a": fields})["a"]):
        layout = simulation_file_layout(entry, None, "T")
        values = _effective_sim_values(entry, None, "T")
        assert layout["prefix"] == "land_"
        assert layout["stream"] == "Land"
        assert layout["suffix"] == ""
        assert layout["time_position"] == "auto"
        assert layout["data_groupby"] == "Month"
        assert layout["dir"] == str(tmp_path / "land")
        assert _effective_entry_resolution(entry, None, "T") == ("Day", 0.1)
        for key in ("stream", "prefix", "suffix", "data_groupby", "tim_res", "grid_res", "dir", "time_position"):
            assert values[key] == layout[key]


def test_model_stream_defaults_and_case_overrides(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from openbench.config.resolver import _effective_entry_resolution
    from openbench.data.registry import manager
    from openbench.data.registry.schema import ModelProfile, VariableMapping

    profile = ModelProfile(
        "Demo",
        "model",
        streams={"Land": {"prefix": "land_", "tim_res": "Day", "grid_res": 0.1, "sub_dir": "land"}},
        variables={"T": VariableMapping("T", "K", stream="Land", data_groupby="Month")},
    )
    registry = SimpleNamespace(get_model=lambda name: profile)
    monkeypatch.setattr(manager, "get_registry", lambda: registry)
    base = {"model": "Demo", "root_dir": str(tmp_path)}
    configs = _build_simulation(
        {
            "inherited": base,
            "explicit": {**base, "variables": {"T": {"stream": "LAND"}}},
            "custom": {
                **base,
                "streams": {"land": {"prefix": "override_", "grid_res": 0.5}},
                "variables": {"T": {"tim_res": "Hour"}},
            },
        }
    )
    for key, entry in configs.items():
        layout = simulation_file_layout(entry, profile, "T")
        assert layout["prefix"] == ("override_" if key == "custom" else "land_")
        assert layout["data_groupby"] == "Month"
        assert layout["dir"] == str(tmp_path / "land")
        assert _effective_entry_resolution(entry, registry, "T") == (("Hour", 0.5) if key == "custom" else ("Day", 0.1))
    assert profile.streams["Land"]["prefix"] == "land_"


def test_scan_exports_named_streams_without_native_mpas(tmp_path):
    from types import SimpleNamespace

    from openbench.cli.sim import _case_simulation_entry, _report_yaml
    from openbench.data.sim_scanner import SimulationCase

    case = SimulationCase(
        "run", tmp_path, "CoLM", 0, streams={"land": {"prefix": "land_"}}, variable_overrides={"T": {"stream": "land"}}
    )
    result = SimpleNamespace(cases=[case], roots=[tmp_path], unresolved=[])
    for entry in (_case_simulation_entry(case), _report_yaml(result, case_depth=0)["cases"][0]):
        assert entry["streams"] == case.streams
        assert "mpas" not in entry


@pytest.mark.parametrize("explicit", [True, False])
def test_model_stream_only_fills_missing_case_fields(tmp_path, monkeypatch, explicit):
    from types import SimpleNamespace

    from openbench.data.registry import manager
    from openbench.data.registry.schema import ModelProfile, VariableMapping

    profile = ModelProfile(
        "Demo",
        "demo",
        streams={"land": {"prefix": "model_", "tim_res": "Day", "time_position": "end", "suffix": "_land"}},
        variables={"T": VariableMapping("T", "K", stream="land")},
    )
    monkeypatch.setattr(manager, "get_registry", lambda: SimpleNamespace(get_model=lambda _: profile))
    raw = dict(model="Demo", root_dir=str(tmp_path), time_position="auto", tim_res="Hour", prefix="case_")
    if explicit:
        raw["variables"] = {"T": {"stream": "LAND"}}
    entry = _build_simulation({"a": raw})["a"]
    values = simulation_file_layout(entry, profile, "T")
    assert (values["prefix"], values["suffix"], values["time_position"], values["tim_res"]) == (
        "case_",
        "_land",
        "auto",
        "Hour",
    )


@pytest.mark.parametrize("mode", ["quick", "deep", None])
@pytest.mark.parametrize("group", ["Year", "Single"])
def test_named_compute_never_borrows_other_streams(tmp_path, mode, group):
    import pandas as pd
    import xarray as xr

    from openbench.cli.check import _effective_sim_values, _simulation_data_years, _simulation_file_findings
    from openbench.config.schema import EvaluationConfig, OpenBenchConfig, ProjectConfig, ReferenceConfig
    from openbench.data.processing import DatasetProcessing

    other = tmp_path / "daily"
    other.mkdir()
    tail = ".2001.nc" if group == "Year" else ".nc"
    prefix = "diag." if group == "Year" else "diag"

    def write(path, year, *fields):
        xr.Dataset(
            {k: ("time", [1.0, 2.0]) for k in fields}, coords={"time": pd.date_range(str(year), periods=2)}
        ).to_netcdf(path)

    expected = tmp_path / ("diag" + tail)
    write(expected, 2001, "c")
    write(other / ("history" + tail), 2002, "a", "b")
    write(other / "history.2002.nc", 2002, "a", "b")
    name = "Surface_Albedo"
    entry = _build_simulation(
        {
            "case": {
                "model": "custom",
                "root_dir": str(tmp_path),
                "data_groupby": group,
                "streams": {"diag": {"prefix": prefix}, "history": {"prefix": "history.", "sub_dir": "daily"}},
                "variables": {name: {"stream": "diag", "compute": "ds['a']/ds['b']"}},
            }
        }
    )["case"]
    cfg = OpenBenchConfig(
        ProjectConfig("case", str(tmp_path), [2001, 2001]), EvaluationConfig([name]), ReferenceConfig(), {"case": entry}
    )
    layout = _effective_sim_values(entry, None, name)
    errors, warnings = _simulation_file_findings(layout, (2001,), mode=mode, standard_varname=name)
    assert "compute inputs missing" in " ".join(errors + warnings)
    assert _simulation_data_years(entry, layout, mode=mode) == [2001, 2001]
    _, _, sim = build_legacy_namelists(cfg)
    proc = object.__new__(DatasetProcessing)
    proc.__dict__.update(sim[name], sim_source="case")
    files, fallback = proc._select_files(str(tmp_path), prefix, "", 2001 if group == "Year" else None, "sim", [name])
    assert files == [str(expected)] and not fallback


def test_compute_shared_directory_permits_distinct_streams(tmp_path):
    import xarray as xr

    from openbench.cli.check import _effective_sim_values, _simulation_data_years, _simulation_file_findings
    from openbench.data.file_lookup import select_data_files

    entry = _build_simulation(
        {
            "case": {
                "model": "custom",
                "root_dir": str(tmp_path),
                "streams": {
                    "diag": {"prefix": "diag."},
                    "history": {"prefix": "history."},
                    "nested": {"prefix": "diag.", "sub_dir": "daily"},
                },
                "variables": {"Surface_Albedo": {"stream": "diag", "compute": "ds['a']/ds['b']"}},
            }
        }
    )["case"]
    files = []
    for i, field in enumerate(["a", "b"], 1):
        path = tmp_path / f"diag.2001_{i:02d}.nc"
        xr.Dataset({field: ("time", [float(i)])}, coords={"time": [1]}).to_netcdf(path)
        files.append(str(path))
    data = xr.Dataset({"a": ("time", [10.0]), "b": ("time", [5.0])}, coords={"time": [1]})
    data.to_netcdf(tmp_path / "history.2001.nc")
    (tmp_path / "daily").mkdir()
    data.to_netcdf(tmp_path / "daily" / "diag.2002.nc")
    layout = _effective_sim_values(entry, None, "Surface_Albedo")
    assert _simulation_file_findings(layout, (2001,), mode="deep") == ([], [])
    assert _simulation_data_years(entry, layout, mode="quick") == [2001, 2001]
    errors, _ = _simulation_file_findings(layout, (2002,), mode="deep")
    assert errors
    for year, expected in ((2001, files), (2002, [])):
        selected, _ = select_data_files(str(tmp_path), "diag.", "", year, dependencies=["a", "b"], stream="diag")
        assert sorted(selected) == expected


def test_directory_only_stream_can_combine_its_own_inputs(tmp_path):
    import xarray as xr

    from openbench.data.file_lookup import select_data_files

    other = tmp_path / "history"
    other.mkdir()
    for directory, field in ((tmp_path, "a"), (other, "b")):
        xr.Dataset({field: ("time", [1.0])}).to_netcdf(directory / f"{field}_2001.nc")
    opts = dict(dependencies=["a", "b"], candidate_varnames=["a", "b"])
    assert select_data_files(str(tmp_path), "", "", 2001, stream="diag", **opts) == ([], False)
    assert len(select_data_files(str(tmp_path), "", "", 2001, **opts)[0]) == 2
    xr.Dataset({"b": ("time", [2.0])}).to_netcdf(tmp_path / "b_2001.nc")
    files, computed = select_data_files(str(tmp_path), "", "", 2001, stream="diag", **opts)
    assert computed and files == [str(tmp_path / f"{name}_2001.nc") for name in ("a", "b")]


def test_defaults_can_be_cleared_with_explicit_null():
    cases = _build_simulation(
        {
            "_defaults": {
                "model": "M",
                "root_dir": "/sim",
                "time_position": "end",
                "mesh_file": "mesh.nc",
                "streams": {"diag": {"prefix": "diag_"}},
            },
            "cleared_mpas": {"mesh_file": None, "time_position": None, "streams": None},
        }
    )
    entry = cases["cleared_mpas"]
    assert entry.mesh_file is None
    assert entry.time_position is None
    assert entry.streams is None

    mpas_cases = _build_simulation(
        {
            "_defaults": {
                "model": "M",
                "root_dir": "/sim",
                "mpas": {"mesh_file": "mesh.nc"},
            },
            "cleared": {"mpas": None},
        }
    )
    assert mpas_cases["cleared"].mpas is None


def test_suffix_separated_compute_streams_do_not_collide(tmp_path):
    from openbench.config.adapter import simulation_file_layout
    from openbench.config.schema import SimulationEntry

    entry = SimulationEntry(
        model="M",
        root_dir=str(tmp_path),
        streams={"land": {"suffix": "_land"}, "river": {"suffix": "_river"}},
        variables={"Sensible_Heat": {"stream": "land", "compute": "ds['a'] + ds['b']"}},
    )
    layout = simulation_file_layout(entry, None, "Sensible_Heat", inspect_files=False)
    assert layout["suffix"] == "_land"


def test_mpas_riverlake_outflw_in_output_only_modes(tmp_path):
    import json

    from openbench.config.adapter import build_legacy_namelists
    from openbench.config.schema import (
        EvaluationConfig,
        OpenBenchConfig,
        ProjectConfig,
        ReferenceConfig,
        SimulationEntry,
    )

    out_dir = tmp_path / "out" / "case"
    out_dir.mkdir(parents=True)
    manifest = {
        "schema_version": 1,
        "resolved_runtime": {
            "namelists": {
                "simulation": {
                    "Streamflow": {
                        "run_model": "MPAS_CoLM",
                        "run_data_type": "grid",
                        "run_syear": 2001,
                        "run_eyear": 2001,
                        "run_varname": "f_discharge",
                        "run_varunit": "m3 s-1",
                    }
                },
                "reference": {},
            }
        },
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    entry = SimulationEntry(
        model="MPAS_CoLM",
        root_dir=str(tmp_path / "missing_raw_sim"),
        mpas={"mesh_file": "mesh.init.nc", "land_only": True, "signed_udrunoff": False},
        streams={"riverlake": {"prefix": "hist_cama_", "tim_res": "Day"}},
        variables={"Streamflow": {"stream": "riverlake", "varname": "outflw", "varunit": "m3 s-1"}},
    )
    cfg_draw = OpenBenchConfig(
        ProjectConfig("case", str(tmp_path / "out"), [2001, 2001], tim_res="Day", grid_res=0.25, only_drawing=True),
        EvaluationConfig(["Streamflow"]),
        ReferenceConfig(sources={"Streamflow": "OpenBench_Streamflow_Daily"}),
        {"run": entry},
    )
    _, _, sim_draw = build_legacy_namelists(cfg_draw)
    assert sim_draw["Streamflow"]["run_varname"] == "f_discharge"

    cfg_cmp = OpenBenchConfig(
        ProjectConfig("case", str(tmp_path / "out"), [2001, 2001], tim_res="Day", grid_res=0.25, only_drawing=False),
        EvaluationConfig(["Streamflow"]),
        ReferenceConfig(sources={"Streamflow": "OpenBench_Streamflow_Daily"}),
        {"run": entry},
    )
    _, _, sim_cmp = build_legacy_namelists(cfg_cmp, comparison_only=True)
    assert sim_cmp["Streamflow"]["run_varname"] == "f_discharge"

    manifest["resolved_runtime"]["namelists"]["simulation"]["Streamflow"]["run_varname"] = "wrong_var"
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible with the current mapping"):
        build_legacy_namelists(cfg_draw)
