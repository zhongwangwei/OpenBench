from pathlib import Path

import pytest
import yaml

from openbench.gui.config_manager import ConfigManager
from tests.conftest import require_qt_widgets


def _config():
    return {
        "general": {
            "basename": "demo",
            "basedir": "/tmp/openbench-out",
            "statistics": True,
        },
        "statistics": {
            "Mean": True,
            "Median": False,
            "Hellinger_Distance": True,
        },
        "evaluation_items": {"Runoff": True},
        "metrics": {"bias": True},
        "scores": {},
        "comparisons": {},
    }


def test_generate_main_nml_references_case_local_support_namelists_for_wheel_layout(tmp_path):
    site_packages = tmp_path / "venv" / "site-packages"
    package = site_packages / "openbench"
    (package / "cli").mkdir(parents=True)
    (package / "cli" / "main.py").write_text("# marker\n")
    (package / "data" / "registry").mkdir(parents=True)

    output_dir = tmp_path / "case-output" / "demo"
    cm = ConfigManager()
    main = yaml.safe_load(cm.generate_main_nml(_config(), str(site_packages), str(output_dir)))

    assert main["general"]["statistics_nml"] == str(output_dir / "nml" / "stats-demo.yaml")
    assert main["general"]["figure_nml"] == str(output_dir / "nml" / "fig-demo.yaml")
    assert "site-packages/nml/nml-yaml" not in main["general"]["statistics_nml"]
    assert "site-packages/nml/nml-yaml" not in main["general"]["figure_nml"]


def test_write_legacy_support_namelists_creates_files_referenced_by_main(tmp_path):
    output_dir = tmp_path / "case-output" / "demo"
    nml_dir = output_dir / "nml"
    cm = ConfigManager()

    main = yaml.safe_load(cm.generate_main_nml(_config(), str(tmp_path), str(output_dir)))
    written = cm.write_legacy_support_namelists(_config(), str(nml_dir))

    stats_path = Path(main["general"]["statistics_nml"])
    figure_path = Path(main["general"]["figure_nml"])

    assert stats_path.exists()
    assert figure_path.exists()
    assert written == {"statistics": str(stats_path), "figure": str(figure_path)}

    stats = yaml.safe_load(stats_path.read_text(encoding="utf-8"))
    assert sorted(k for k in stats if k != "general") == ["Hellinger_Distance", "Mean"]
    assert "Median" not in stats

    figure = yaml.safe_load(figure_path.read_text(encoding="utf-8"))
    assert "Comparison" in figure
    assert "Statistic" in figure


def _runnable_config(tmp_path):
    sim_root = tmp_path / "sim"
    sim_root.mkdir(exist_ok=True)
    return {
        "general": {
            "basename": "demo",
            "basedir": str(tmp_path / "out"),
            "syear": 2001,
            "eyear": 2002,
            "compare_tim_res": "Month",
            "compare_grid_res": 0.5,
            "comparison": False,
            "statistics": False,
            "IGBP_groupby": False,
            "PFT_groupby": False,
            "Climate_zone_groupby": False,
        },
        "evaluation_items": {"Evapotranspiration": True},
        "ref_data": {
            "general": {
                "Evapotranspiration_ref_source": "ET_Xu_etal_2025_LowRes",
            },
            "_scan_root": "Reference",
        },
        "sim_data": {
            "general": {"Evapotranspiration_sim_source": ["CaseA"]},
            "source_configs": {
                "CaseA": {
                    "general": {
                        "model_namelist": "CoLM2024",
                        "root_dir": "Simulation/CaseA",
                        "data_type": "grid",
                        "tim_res": "Month",
                        "grid_res": 0.5,
                    }
                }
            },
        },
        "metrics": {"bias": True},
        "scores": {},
        "comparisons": {},
        "statistics": {},
    }


@pytest.mark.parametrize("mode", ["multi", "single", "SINGLE"])
def test_cama_allocation_mode_survives_gui_roundtrip(tmp_path, mode):
    manager = ConfigManager()
    config = yaml.safe_load(manager.generate_config_yaml(_runnable_config(tmp_path)))
    config["project"]["cama_allocation_mode"] = mode
    gui = manager.unified_to_gui_config(config)
    assert gui["general"]["cama_allocation_mode"] == mode.lower()
    legacy = yaml.safe_load(manager.generate_main_nml(gui, str(tmp_path), str(tmp_path / "case")))
    assert legacy["general"]["cama_allocation_mode"] == mode.lower()
    second_export = yaml.safe_load(manager.generate_config_yaml(gui))
    assert second_export["project"]["cama_allocation_mode"] == mode.lower()


def test_invalid_cama_allocation_mode_rejected_on_gui_import():
    from openbench.config.loader import ConfigError

    with pytest.raises(ConfigError, match="project.cama_allocation_mode"):
        ConfigManager().unified_to_gui_config({"project": {"cama_allocation_mode": "both"}})


@pytest.mark.parametrize("threshold", [None, 0.0, 2.35, 10.0])
def test_streamflow_hii_threshold_survives_gui_and_export_roundtrip(tmp_path, threshold):
    manager = ConfigManager()
    config = _runnable_config(tmp_path)
    config["general"]["streamflow_max_hii"] = threshold

    exported = yaml.safe_load(manager.generate_config_yaml(config))
    assert exported["project"].get("streamflow_max_hii") == threshold
    if threshold is None:
        assert "streamflow_max_hii" not in exported["project"]
    gui = manager.unified_to_gui_config(exported)
    assert gui["general"]["streamflow_max_hii"] == threshold
    legacy = yaml.safe_load(manager.generate_main_nml(gui, str(tmp_path), str(tmp_path / "case")))
    assert legacy["general"]["streamflow_max_hii"] == threshold
    second_export = yaml.safe_load(manager.generate_config_yaml(gui))
    assert second_export["project"].get("streamflow_max_hii") == threshold


def test_generate_config_yaml_preserves_exact_reference_source_names(tmp_path):
    data = yaml.safe_load(ConfigManager().generate_config_yaml(_runnable_config(tmp_path)))

    assert data["reference"]["Evapotranspiration"] == "ET_Xu_etal_2025_LowRes"
    assert "data_root" not in data["reference"]


def test_generate_config_yaml_preserves_gui_default_min_year_and_none_weight(tmp_path):
    config = _runnable_config(tmp_path)
    for key in (
        "compare_tim_res",
        "compare_grid_res",
        "compare_tzone",
        "min_year",
        "num_cores",
        "weight",
        "IGBP_groupby",
        "PFT_groupby",
        "Climate_zone_groupby",
    ):
        config["general"].pop(key, None)

    data = yaml.safe_load(ConfigManager().generate_config_yaml(config))

    assert "min_year_threshold" not in data["project"]
    assert data["project"]["weight"] == "none"
    assert data["project"]["tim_res"] == "month"
    assert data["project"]["grid_res"] == 2.0
    assert data["project"]["timezone"] == 0.0
    assert data["project"]["num_cores"] == 6
    assert data["project"]["IGBP_groupby"] is True
    assert data["project"]["PFT_groupby"] is True
    assert data["project"]["climate_zone_groupby"] is True


def test_generate_main_nml_accepts_null_weight(tmp_path):
    config = _runnable_config(tmp_path)
    config["general"]["weight"] = None

    data = yaml.safe_load(ConfigManager().generate_main_nml(config, str(tmp_path), str(tmp_path / "out" / "demo")))

    assert data["general"]["weight"] == "None"


def test_legacy_gui_streamflow_without_cores_uses_auto(tmp_path):
    config = _runnable_config(tmp_path)
    config["evaluation_items"]["Streamflow"] = True
    config["ref_data"]["general"]["Streamflow_ref_source"] = "GRDC_Monthly"
    config["sim_data"]["general"]["Streamflow_sim_source"] = ["CaseA"]
    manager = ConfigManager()
    assert "num_cores" not in yaml.safe_load(manager.generate_config_yaml(config))["project"]
    config["general"]["num_cores"] = 6
    assert yaml.safe_load(manager.generate_config_yaml(config))["project"]["num_cores"] == 6


def test_generated_gui_config_loads_with_gui_default_min_year_and_none_weight(tmp_path):
    from openbench.config.loader import load_config

    config_path = tmp_path / "openbench.yaml"
    config_path.write_text(ConfigManager().generate_config_yaml(_runnable_config(tmp_path)), encoding="utf-8")

    loaded = load_config(config_path)

    assert loaded.project.min_year_threshold == 0
    assert loaded.project.weight == "none"

    explicit = _runnable_config(tmp_path)
    explicit["general"]["min_year"] = 5.0
    explicit_path = tmp_path / "explicit.yaml"
    explicit_path.write_text(ConfigManager().generate_config_yaml(explicit), encoding="utf-8")
    assert load_config(explicit_path).project.min_year_threshold == 5.0


def test_export_all_uses_actual_case_output_dir_for_project_output_dir(tmp_path):
    from openbench.config.loader import load_config

    config = _runnable_config(tmp_path)
    config["general"]["basedir"] = "./output"
    case_dir = tmp_path / "OpenBench" / "output" / "demo"

    files = ConfigManager().export_all(config, str(case_dir), openbench_root=str(tmp_path / "OpenBench"))

    exported = yaml.safe_load(Path(files["config"]).read_text(encoding="utf-8"))
    assert exported["project"]["output_dir"] == str(case_dir.parent)
    assert load_config(files["config"]).project.output_dir == str(case_dir.parent)


def test_preview_export_load_and_runner_output_dir_stay_aligned(tmp_path):
    from openbench.config.loader import load_config

    config = _runnable_config(tmp_path)
    config["general"]["basedir"] = "./output"
    case_dir = tmp_path / "OpenBench" / "output" / "demo"
    manager = ConfigManager()

    preview_yaml = yaml.safe_load(manager.generate_config_yaml(config, case_output_dir=str(case_dir)))
    files = manager.export_all(config, str(case_dir), openbench_root=str(tmp_path / "OpenBench"))
    exported_yaml = yaml.safe_load(Path(files["config"]).read_text(encoding="utf-8"))
    loaded = load_config(files["config"])

    assert preview_yaml["project"]["output_dir"] == str(case_dir.parent)
    assert exported_yaml["project"]["output_dir"] == preview_yaml["project"]["output_dir"]
    assert loaded.project.output_dir == str(case_dir.parent)
    assert Path(loaded.project.output_dir) / loaded.project.name == case_dir


def test_validate_rejects_missing_simulation_mapping_and_config(tmp_path):
    config = _runnable_config(tmp_path)
    config["sim_data"] = {"general": {}, "source_configs": {}}

    errors = ConfigManager().validate(config)

    assert "Simulation data source required for Evapotranspiration" in errors

    config = _runnable_config(tmp_path)
    config["sim_data"]["source_configs"] = {}

    errors = ConfigManager().validate(config)

    assert "Simulation source 'CaseA' is missing configuration" in errors


def test_validate_requires_selected_items_when_comparison_or_statistics_enabled(tmp_path):
    config = _runnable_config(tmp_path)
    config["general"]["comparison"] = True
    config["general"]["statistics"] = True

    errors = ConfigManager().validate(config)

    assert "At least one comparison item must be selected when comparison is enabled" in errors
    assert "At least one statistics item must be selected when statistics is enabled" in errors


def test_validate_accepts_scores_without_metrics(tmp_path):
    config = _runnable_config(tmp_path)
    config["metrics"] = {}
    config["scores"] = {"Overall_Score": True}

    assert ConfigManager().validate(config) == []


def test_generate_config_yaml_does_not_enable_empty_comparison_or_statistics(tmp_path):
    config = _runnable_config(tmp_path)
    config["general"]["comparison"] = True
    config["general"]["statistics"] = True

    data = yaml.safe_load(ConfigManager().generate_config_yaml(config))

    assert "comparison" not in data
    assert "statistics" not in data


def test_groupby_only_export_is_loadable_without_comparison_items(tmp_path):
    from openbench.config.loader import load_config

    config = _runnable_config(tmp_path)
    config["general"]["comparison"] = True
    config["general"]["IGBP_groupby"] = True

    assert ConfigManager().validate(config) == []

    path = tmp_path / "openbench.yaml"
    path.write_text(ConfigManager().generate_config_yaml(config), encoding="utf-8")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    loaded = load_config(path)

    assert "comparison" not in data
    assert loaded.comparison.enabled is False
    assert loaded.project.IGBP_groupby is True


def test_generate_config_yaml_remote_case_dir_overrides_output_and_transforms_paths(tmp_path):
    config = _runnable_config(tmp_path)

    def to_remote(path: str) -> str:
        if path.startswith("/remote/"):
            return path
        return f"/remote/project/{path.strip('/')}"

    data = yaml.safe_load(
        ConfigManager().generate_config_yaml(
            config,
            case_output_dir="/remote/output/demo",
            path_transform=to_remote,
        )
    )

    assert data["project"]["output_dir"] == "/remote/output"
    assert "data_root" not in data["reference"]
    assert data["simulation"]["CaseA"]["root_dir"] == "/remote/project/Simulation/CaseA"


def test_generate_config_yaml_preserves_explicit_reference_root_override(tmp_path):
    config = _runnable_config(tmp_path)
    config["ref_data"]["general"]["data_root"] = "Reference/Grid/MidRes"
    config["ref_data"]["_data_root_explicit"] = True

    data = yaml.safe_load(
        ConfigManager().generate_config_yaml(
            config,
            path_transform=lambda path: f"/remote/project/{path.strip('/')}",
        )
    )

    assert data["reference"]["data_root"] == "/remote/project/Reference/Grid/MidRes"


def test_generate_config_yaml_ignores_unmarked_legacy_scan_root(tmp_path):
    config = _runnable_config(tmp_path)
    config["ref_data"]["general"]["data_root"] = "Reference"

    data = yaml.safe_load(ConfigManager().generate_config_yaml(config))

    assert "data_root" not in data["reference"]


def test_gui_era5land_scan_root_does_not_hide_registered_resolution_root(tmp_path, monkeypatch):
    from openbench.cli.check import _reference_data_findings
    from openbench.config.loader import _build_config
    from openbench.config.resolver import resolve_all_references
    from openbench.data.registry import RegistryManager
    from openbench.data.registry.manager import clear_registry_cache

    reference_root = tmp_path / "Reference"
    data_dir = reference_root / "Grid" / "MidRes" / "Heat" / "Latent_Heat" / "ERA5LAND"
    data_dir.mkdir(parents=True)
    (data_dir / "ERA5LAND_2003.nc").touch()
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(reference_root))

    config = _runnable_config(tmp_path)
    config["general"]["compare_tim_res"] = "Day"
    config["general"]["compare_grid_res"] = 0.25
    config["evaluation_items"] = {"Latent_Heat": True}
    config["ref_data"] = {
        "general": {"Latent_Heat_ref_source": "ERA5LAND_MidRes"},
        "_scan_root": str(reference_root),
    }
    config["sim_data"]["general"] = {"Latent_Heat_sim_source": ["CaseA"]}
    config["sim_data"]["source_configs"]["CaseA"]["general"].update({"tim_res": "Day", "grid_res": 0.25})

    exported = yaml.safe_load(ConfigManager().generate_config_yaml(config))
    assert "data_root" not in exported["reference"]

    clear_registry_cache()
    try:
        cfg = _build_config(exported)
        (resolved,) = resolve_all_references(cfg, RegistryManager())
        errors, _, info = _reference_data_findings(cfg, resolved)
    finally:
        clear_registry_cache()

    assert errors == []
    assert info == [f"effective root: {reference_root / 'Grid' / 'MidRes'}"]


def test_unified_config_converts_to_gui_internal_shape():
    unified = {
        "project": {
            "name": "demo",
            "output_dir": "/out",
            "years": [2001, 2002],
            "tim_res": "Month",
            "grid_res": 0.5,
            "timezone": 8,
            "weight": None,
            "IGBP_groupby": True,
            "climate_zone_groupby": True,
        },
        "evaluation": {"variables": ["Evapotranspiration"]},
        "reference": {
            "data_root": "/ref",
            "Evapotranspiration": ["GLEAM", "ERA5LAND"],
        },
        "simulation": {
            "_defaults": {"data_type": "grid", "tim_res": "Month"},
            "CaseA": {"model": "CoLM2024", "root_dir": "/sim/CaseA", "grid_res": 0.5},
        },
        "metrics": ["bias"],
        "scores": ["Overall_Score"],
        "comparison": {"enabled": True, "items": ["Taylor_Diagram"]},
        "statistics": {"enabled": True, "items": ["ANOVA"]},
    }

    gui_config = ConfigManager().unified_to_gui_config(unified)

    assert gui_config["general"]["basename"] == "demo"
    assert gui_config["general"]["basedir"] == "/out"
    assert gui_config["general"]["syear"] == 2001
    assert gui_config["general"]["eyear"] == 2002
    assert gui_config["general"]["weight"] == "none"
    assert gui_config["general"]["Climate_zone_groupby"] is True
    assert gui_config["evaluation_items"] == {"Evapotranspiration": True}
    assert gui_config["ref_data"]["general"]["data_root"] == "/ref"
    assert gui_config["ref_data"]["_data_root_explicit"] is True
    assert gui_config["ref_data"]["general"]["Evapotranspiration_ref_source"] == ["GLEAM", "ERA5LAND"]
    assert gui_config["sim_data"]["general"]["Evapotranspiration_sim_source"] == ["CaseA"]
    assert gui_config["sim_data"]["source_configs"]["CaseA"]["general"]["model"] == "CoLM"
    assert gui_config["metrics"] == {"bias": True}
    assert gui_config["scores"] == {"Overall_Score": True}
    assert gui_config["comparisons"] == {"Taylor_Diagram": True}
    assert gui_config["statistics"] == {"ANOVA": True}

    round_tripped = yaml.safe_load(ConfigManager().generate_config_yaml(gui_config))
    assert round_tripped["reference"]["data_root"] == "/ref"
    assert round_tripped["reference"]["Evapotranspiration"] == ["GLEAM", "ERA5LAND"]


def test_unified_config_round_trips_strict_reference_and_uncertainty():
    unified = {
        "project": {"name": "demo", "output_dir": "/out", "years": [2000, 2001], "strict_reference": True},
        "evaluation": {"variables": ["Runoff"]},
        "reference": {"Runoff": ["RefA", "RefB"]},
        "simulation": {"CaseA": {"model": "CoLM2024", "root_dir": "/sim"}},
        "metrics": ["RMSE"],
        "uncertainty": {"enabled": True, "metrics": ["RMSE"], "n_resamples": 25, "seed": 9},
    }

    gui_config = ConfigManager().unified_to_gui_config(unified)
    exported = yaml.safe_load(ConfigManager().generate_config_yaml(gui_config))

    assert gui_config["general"]["strict_reference"] is True
    assert gui_config["uncertainty"] == unified["uncertainty"]
    assert exported["project"]["strict_reference"] is True
    assert exported["reference"]["Total_Runoff"] == ["RefA", "RefB"]
    assert exported["uncertainty"] == unified["uncertainty"]


@pytest.mark.parametrize("annual", [False, True], ids=["single-file", "by-year"])
def test_unified_config_round_trips_zenodo_reference_manifest(annual):
    unified = {
        "project": {"name": "demo", "output_dir": "/out", "years": [2016, 2020]},
        "evaluation": {"variables": ["Surface_Soil_Moisture"]},
        "reference": {
            "data_root": "/ref",
            "Surface_Soil_Moisture": "SMAPL3_LowRes",
            "zenodo": {
                "SMAPL3_LowRes": {
                    "record_id": 12345,
                    "filename": "SMAPL3_05deg_monthly_2016_2020.nc",
                    "size": 10545919,
                    "sha256": "a" * 64,
                },
            },
        },
        "simulation": {"CaseA": {"model": "CoLM2024", "root_dir": "/sim"}},
    }
    if annual:
        reference = unified["reference"]
        reference["zenodo"]["SMAPL3_LowRes"] = {
            "record_id": 12345,
            "years": {2016: {"filename": "SMAPL3_05deg_monthly_2016.nc", "size": 1989749, "sha256": "a" * 64}},
        }
        reference["overrides"] = {
            "SMAPL3_LowRes": {
                "data_groupby": "Year",
                "variables": {"Surface_Soil_Moisture": {"prefix": "SMAPL3_05deg_monthly_"}},
            }
        }
    manager = ConfigManager()

    gui_config = manager.unified_to_gui_config(unified)
    exported = yaml.safe_load(manager.generate_config_yaml(gui_config, path_transform=lambda path: "/remote" + path))

    assert gui_config["evaluation_items"] == {"Surface_Soil_Moisture": True}
    assert gui_config["ref_data"]["general"] == {
        "data_root": "/ref",
        "Surface_Soil_Moisture_ref_source": "SMAPL3_LowRes",
    }
    assert exported["reference"] == {**unified["reference"], "data_root": "/remote/ref"}


def test_generate_config_yaml_exports_reference_overrides_for_runtime(tmp_path):
    config = _config()
    config["evaluation_items"] = {"Runoff": True}
    config["ref_data"] = {
        "general": {"Runoff_ref_source": ["RefA", "RefB"]},
        "source_configs": {
            "Runoff::RefA": {
                "general": {
                    "root_dir": "ref/a",
                    "data_type": "grid",
                    "tim_res": "Month",
                    "data_groupby": "Single",
                    "timezone": 0,
                    "grid_res": 0.5,
                    "syear": 2000,
                    "eyear": 2002,
                },
                "varname": "manual_q_a",
                "prefix": "a_",
                "suffix": "",
                "_explicit_override": True,
            },
            "Runoff::RefB": {
                "general": {"root_dir": "ref/b", "data_type": "grid", "data_groupby": "Year"},
                "varname": "manual_q_b",
                "_explicit_override": True,
            },
        },
    }

    data = yaml.safe_load(ConfigManager().generate_config_yaml(config, path_transform=lambda p: f"/remote/{p}"))

    assert data["reference"]["Total_Runoff"] == ["RefA", "RefB"]
    assert data["reference"]["overrides"]["RefA"]["root_dir"] == "/remote/ref/a"
    assert data["reference"]["overrides"]["RefA"]["years"] == [2000, 2002]
    assert data["reference"]["overrides"]["RefA"]["variables"]["Total_Runoff"]["varname"] == "manual_q_a"
    assert data["reference"]["overrides"]["RefB"]["root_dir"] == "/remote/ref/b"
    assert data["reference"]["overrides"]["RefB"]["variables"]["Total_Runoff"]["varname"] == "manual_q_b"


def test_unified_config_imports_reference_overrides_into_gui_source_configs():
    unified = {
        "project": {"name": "demo", "output_dir": "/out", "years": [2000, 2002]},
        "evaluation": {"variables": ["Runoff"]},
        "reference": {
            "Runoff": ["RefA", "RefB"],
            "overrides": {
                "RefA": {
                    "variables": {"Runoff": {"varname": "manual_q_a", "prefix": "a_"}},
                }
            },
        },
        "simulation": {"CaseA": {"model": "CoLM2024", "root_dir": "/sim"}},
    }

    gui_config = ConfigManager().unified_to_gui_config(unified)

    ref_a = gui_config["ref_data"]["source_configs"]["Total_Runoff::RefA"]
    assert ref_a["general"] == {}
    assert ref_a["varname"] == "manual_q_a"
    assert ref_a["_explicit_override"] is True
    assert "Total_Runoff::RefB" not in gui_config["ref_data"]["source_configs"]


def test_generate_config_yaml_preserves_simulation_variables_and_fulllist(tmp_path):
    config = _runnable_config(tmp_path)
    config["evaluation_items"] = {"Runoff": True}
    config["sim_data"]["general"] = {"Runoff_sim_source": ["CaseA"]}
    config["sim_data"]["source_configs"]["CaseA"] = {
        "general": {
            "model_namelist": "CoLM2024",
            "root_dir": "/sim",
            "data_type": "stn",
            "fulllist": "/sim/list.csv",
            "tim_res": "Day",
        },
        "variables": {"Runoff": {"varname": "q", "varunit": "m3 s-1"}},
    }

    data = yaml.safe_load(ConfigManager().generate_config_yaml(config))

    assert data["simulation"]["CaseA"]["fulllist"] == "/sim/list.csv"
    assert data["simulation"]["CaseA"]["variables"] == {"Total_Runoff": {"varname": "q", "varunit": "m3 s-1"}}


def test_generate_and_load_config_yaml_preserves_project_dask(tmp_path):
    from openbench.config.loader import load_config

    config = _runnable_config(tmp_path)
    config["general"]["dask"] = {
        "enabled": True,
        "n_workers": 3,
        "threads_per_worker": 2,
        "processes": False,
        "memory_limit": "2GB",
        "dashboard_address": ":0",
        "local_directory": str(tmp_path / "dask"),
    }

    config_path = tmp_path / "openbench.yaml"
    config_path.write_text(ConfigManager().generate_config_yaml(config), encoding="utf-8")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    loaded = load_config(config_path)

    assert data["project"]["dask"]["enabled"] is True
    assert data["project"]["dask"]["n_workers"] == 3
    assert loaded.project.dask.enabled is True
    assert loaded.project.dask.n_workers == 3
    assert loaded.project.dask.threads_per_worker == 2
    assert loaded.project.dask.processes is False
    assert loaded.project.dask.local_directory == str(tmp_path / "dask")


def test_generate_and_load_config_yaml_preserves_project_io(tmp_path):
    from openbench.config.loader import load_config

    config = _runnable_config(tmp_path)
    config["general"]["io"] = {
        "netcdf_compression": True,
        "netcdf_compression_level": 1,
        "mfdataset_batch_size": 25,
        "mfdataset_auto_batch_min_files": 100,
        "mfdataset_auto_batch_min_size_mb": 512,
        "mfdataset_auto_batch_min_size": 5,
        "mfdataset_auto_batch_max_size": 80,
        "mfdataset_auto_batch_memory_fraction": 0.5,
    }

    config_path = tmp_path / "openbench.yaml"
    config_path.write_text(ConfigManager().generate_config_yaml(config), encoding="utf-8")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    loaded = load_config(config_path)

    assert data["project"]["io"]["netcdf_compression"] is True
    assert data["project"]["io"]["mfdataset_batch_size"] == 25
    assert loaded.project.io.netcdf_compression is True
    assert loaded.project.io.netcdf_compression_level == 1
    assert loaded.project.io.mfdataset_auto_batch_max_size == 80


def test_unified_to_gui_config_preserves_project_dask():
    gui = ConfigManager().unified_to_gui_config(
        {
            "project": {
                "name": "case",
                "output_dir": "./output",
                "years": [2000, 2001],
                "dask": {"enabled": True, "n_workers": 2},
            },
            "evaluation": {"variables": []},
            "reference": {},
            "simulation": {},
        }
    )

    assert gui["general"]["dask"] == {"enabled": True, "n_workers": 2}


def test_unified_to_gui_config_preserves_project_io():
    gui = ConfigManager().unified_to_gui_config(
        {
            "project": {
                "name": "case",
                "output_dir": "./output",
                "years": [2000, 2001],
                "io": {"netcdf_compression": True, "mfdataset_batch_size": 25},
            },
            "evaluation": {"variables": []},
            "reference": {},
            "simulation": {},
        }
    )

    assert gui["general"]["io"] == {"netcdf_compression": True, "mfdataset_batch_size": 25}


def test_generate_config_yaml_can_export_groupby_without_comparison(tmp_path):
    config = _runnable_config(tmp_path)
    config["general"]["comparison"] = False
    config["general"]["IGBP_groupby"] = True
    config["general"]["PFT_groupby"] = False
    config["general"]["Climate_zone_groupby"] = False

    data = yaml.safe_load(ConfigManager().generate_config_yaml(config))

    assert "comparison" not in data
    assert data["project"]["IGBP_groupby"] is True
    assert "PFT_groupby" not in data["project"]
    assert "climate_zone_groupby" not in data["project"]


def test_unified_to_gui_deep_merges_simulation_variable_defaults():
    unified = {
        "project": {"name": "demo"},
        "evaluation": {"variables": ["Runoff"]},
        "reference": {"Runoff": "RefA"},
        "simulation": {
            "_defaults": {
                "model": "CoLM2024",
                "variables": {"Runoff": {"varunit": "mm day-1", "prefix": "hist_"}},
            },
            "CaseA": {"root_dir": "/sim/a", "variables": {"Runoff": {"varname": "q"}}},
        },
    }

    gui_config = ConfigManager().unified_to_gui_config(unified)

    assert gui_config["sim_data"]["source_configs"]["CaseA"]["variables"]["Total_Runoff"] == {
        "varname": "q",
        "varunit": "mm day-1",
        "prefix": "hist_",
    }


def test_generate_config_yaml_preserves_explicit_simulation_source_labels(tmp_path: Path):
    config = _runnable_config(tmp_path)
    config["evaluation_items"] = {"Runoff": True}
    config["sim_data"] = {
        "general": {"Runoff_sim_source": ["RunA", "RunB"]},
        "source_configs": {
            "RunA": {"general": {"model_namelist": "CoLM2024", "root_dir": "/x/Case01/a"}},
            "RunB": {"general": {"model_namelist": "CoLM2024", "root_dir": "/x/Case01/b"}},
        },
    }

    data = yaml.safe_load(ConfigManager().generate_config_yaml(config))

    assert {k for k in data["simulation"] if k != "_defaults"} == {"RunA", "RunB"}


def test_unified_to_gui_omitted_metrics_scores_show_defaults_but_explicit_empty_stays_empty():
    base = {
        "project": {"name": "demo", "output_dir": "/out", "years": [2001, 2002]},
        "evaluation": {"variables": ["Runoff"]},
        "reference": {"Runoff": "Ref"},
        "simulation": {"CaseA": {"model": "CoLM2024", "root_dir": "/sim"}},
    }

    omitted = ConfigManager().unified_to_gui_config(dict(base))
    explicit = ConfigManager().unified_to_gui_config({**base, "metrics": [], "scores": []})

    assert omitted["metrics"] == {"bias": True, "RMSE": True, "correlation": True}
    assert omitted["scores"] == {"Overall_Score": True}
    assert explicit["metrics"] == {}
    assert explicit["scores"] == {}
    exported = yaml.safe_load(ConfigManager().generate_config_yaml(explicit))
    assert exported["metrics"] == []
    assert exported["scores"] == []


def test_generate_config_yaml_transforms_project_output_parent_for_remote_preview():
    config = {"general": {"basename": "demo", "basedir": "./output", "syear": 2000, "eyear": 2001}}
    transformed = []

    def to_remote(path):
        transformed.append(path)
        return path.replace("/remote", "/checked/remote")

    data = yaml.safe_load(
        ConfigManager().generate_config_yaml(
            config,
            case_output_dir="/remote/output/demo",
            path_transform=to_remote,
        )
    )

    assert transformed[0] == "/remote/output"
    assert data["project"]["output_dir"] == "/checked/remote/output"


@pytest.mark.parametrize("cores", [-1, "-1", -2, "0", 0, None, 3, "4"])
def test_export_legacy_auto_cores_roundtrips_through_loader(tmp_path, cores):
    from openbench.config.loader import load_config

    config = _runnable_config(tmp_path)
    config["general"]["num_cores"] = cores
    path = tmp_path / "openbench.yaml"
    path.write_text(ConfigManager().generate_config_yaml(config), encoding="utf-8")
    expected = int(cores) if cores and int(cores) > 0 else None
    assert load_config(path).project.num_cores == expected
    assert ("num_cores" in yaml.safe_load(path.read_text(encoding="utf-8"))["project"]) == (expected is not None)


def test_gui_legacy_export_and_migrate_omit_unset_grid_res(tmp_path):
    from openbench.config.loader import load_config
    from openbench.config.migration import migrate_config
    from openbench.gui.config_manager import ConfigManager

    manager = ConfigManager()
    gui_cfg = manager.unified_to_gui_config(
        {
            "project": {"name": "stn_only", "output_dir": str(tmp_path / "out"), "years": [2001, 2002]},
            "evaluation": {"variables": ["Streamflow"]},
            "reference": {"sources": {"Streamflow": ["GRDC_Daily"]}},
            "simulation": {"run": {"model": "CoLM", "root_dir": str(tmp_path / "sim")}},
        }
    )
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    main_yaml = legacy_dir / "main-stn_only.yaml"
    main_yaml.write_text(manager.generate_main_nml(gui_cfg, str(legacy_dir)), encoding="utf-8")
    manager.write_legacy_support_namelists(gui_cfg, str(legacy_dir))
    import yaml

    main_data = yaml.safe_load(main_yaml.read_text(encoding="utf-8"))
    assert "compare_grid_res" not in main_data["general"]
    migrated = tmp_path / "migrated.yaml"
    migrate_config(main_yaml, migrated)
    migrated_data = yaml.safe_load(migrated.read_text(encoding="utf-8"))
    assert "grid_res" not in migrated_data["project"]
    if not migrated_data.get("reference"):
        migrated_data["reference"] = {"Streamflow": "GRDC_Daily"}
    if not migrated_data.get("simulation"):
        migrated_data["simulation"] = {"run": {"model": "CoLM", "root_dir": str(tmp_path / "sim")}}
    migrated.write_text(yaml.safe_dump(migrated_data, sort_keys=False), encoding="utf-8")
    cfg = load_config(migrated)
    assert cfg.project.grid_res is None


def test_gui_unified_to_gui_preserves_explicit_streams_clear():
    from openbench.gui.config_manager import ConfigManager

    manager = ConfigManager()
    gui_cfg = manager.unified_to_gui_config(
        {
            "project": {"name": "case"},
            "evaluation": {"variables": ["Sensible_Heat"]},
            "simulation": {
                "_defaults": {"model": "CoLM", "root_dir": "/sim", "streams": {"land": {"prefix": "land_"}}},
                "cleared_none": {"streams": None},
                "cleared_empty": {"streams": {}},
            },
        }
    )
    assert gui_cfg["sim_data"]["source_configs"]["cleared_none"]["streams"] == {}
    assert gui_cfg["sim_data"]["source_configs"]["cleared_empty"]["streams"] == {}


def test_gui_scan_coverage_preserves_unresolved_detail():
    require_qt_widgets()
    from openbench.gui.pages.page_sim_data import _scan_coverage

    coverage = _scan_coverage({"provenance": {"unresolved_detail": "bad xml"}})
    assert coverage["unresolved_detail"] == "bad xml"
