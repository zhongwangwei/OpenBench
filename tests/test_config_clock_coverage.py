"""Configuration, file probes and signatures must use the same project window."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import xarray as xr

from openbench.cli.check import _simulation_findings
from openbench.config.adapter import _apply_reference_override
from openbench.config.loader import (
    ConfigError,
    _build_project,
    _validate_reference_overrides,
    _validated_forecast,
    _validated_variables_mapping,
)
from openbench.config.reference_coverage import required_reference_years, simulation_probe_years
from openbench.config.schema import (
    EvaluationConfig,
    OpenBenchConfig,
    ProjectConfig,
    ReferenceConfig,
    SimulationEntry,
    ZenodoFile,
    evaluation_years,
)
from openbench.config.zenodo import _catalog_probe_years, reference_download_plan
from openbench.data.registry.schema import ReferenceDataset, VariableMapping
from openbench.data.time_position import to_project_time
from openbench.runner import local

ITEM = "Total_Runoff"


@pytest.mark.parametrize(
    "dates, years",
    [
        (["2019-12-31T16:00Z", "2020-12-31T16:00Z"], [2020, 2020]),
        (["2020-01-01", "2021-01-01"], [2020, 2021]),
        (["2021-01-01 00:00", "2021-01-01 00:00"], [2021, 2021]),
        (["2020-12-31", "2021-01-01 00:00:01"], [2020, 2021]),
    ],
)
def test_configured_and_inferred_years_agree_with_runtime(dates, years):
    config = dict(name="test", output_dir=".", date_range=dates, timezone=8)
    for options in ({}, {"years": years}):
        project = _build_project({**config, **options})
        assert project.years == evaluation_years(project) == years
    if years[1] > years[0]:
        with pytest.raises(ConfigError, match="outside project.years"):
            _build_project({**config, "years": [years[0], years[0]]})


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_invalid_clocks_raise_config_error(bad):
    with pytest.raises(ConfigError, match="timezone"):
        _build_project(dict(name="test", output_dir=".", years=[2020, 2020], timezone=bad))
    with pytest.raises(ConfigError, match="timezone"):
        _validate_reference_overrides({"obs": {"timezone": bad}})
    with pytest.raises(ConfigError, match="timezone"):
        _validated_variables_mapping({ITEM: {"timezone": bad}}, "simulation.case.variables")
    with pytest.raises(ConfigError, match="timezone"):
        _validate_reference_overrides({"obs": {"variables": {ITEM: {"timezone": bad}}}})
    for options in ({"lead_hours": bad}, {"lead_hours": [0, bad]}, {"lead_windows": {"edges": [0, bad]}}):
        with pytest.raises(ConfigError, match="forecast"):
            _validated_forecast(options, "forecast")


def _inputs(window, timezone=8, cadence="Hour", position="auto"):
    project = ProjectConfig("test", ".", [2018, 2022], timezone=timezone, date_range=window)
    mapping = VariableMapping("q", "mm", time_position=position)
    reference = ReferenceDataset("obs", "test", "Water", "grid", cadence, "Year", 0, [1990, 2030], {ITEM: mapping})
    sim = SimulationEntry(
        "custom",
        ".",
        data_type="grid",
        tim_res=cadence,
        prefix="q_",
        time_position=position,
        variables={ITEM: {"varname": "q", "varunit": "mm"}},
    )
    cfg = OpenBenchConfig(project, EvaluationConfig([ITEM]), ReferenceConfig(), {"utc": sim})
    return cfg, reference, mapping


@pytest.mark.parametrize(
    "dates, offset, cadence, position, years",
    [
        (["2020-01-01 00:00", "2020-01-01 06:00"], 8, "Hour", "auto", [2019, 2020]),
        (["2020-12-31", "2020-12-31"], -5.5, "6hr", "end", [2020, 2021]),
        (["2020-07-01", "2020-07-02"], 8, "Hour", "auto", [2020]),
        (["2020-01-01", "2020-01-01"], 8, "Day", "center", [2020]),
        (["2020-01-01", "2020-01-01"], 8, "Day", "instant", [2019, 2020]),
        (["2020-01-01", "2020-01-01"], 8, "Month", "auto", [2020]),
    ],
)
def test_probe_and_download_keep_project_and_shifted_years(dates, offset, cadence, position, years):
    cfg, ref, mapping = _inputs(dates, offset, cadence, position)
    resolved = SimpleNamespace(source_name="obs", resolved_name="obs", var_name=ITEM)
    assert required_reference_years(cfg, None, ITEM, ref, mapping) == years
    assert simulation_probe_years(cfg, ITEM, []) == years
    assert _catalog_probe_years(cfg, resolved, None, ref, mapping) == years


def test_reference_variable_timezone_wins_without_changing_catalog():
    cfg, original, mapping = _inputs(["2020-01-01 03:00", "2020-01-01 06:00"])
    options = _validate_reference_overrides({"obs": {"timezone": 1, "variables": {ITEM: {"timezone": 5.5}}}})
    ref, selected = _apply_reference_override(original, mapping, ITEM, options["obs"])
    assert (original.timezone, ref.timezone) == (0, 5.5)
    assert required_reference_years(cfg, None, ITEM, ref, selected) == [2020]
    data = xr.DataArray([1], coords={"time": pd.to_datetime(["2020-01-01 00:30"])})
    handler = SimpleNamespace(ref_timezone=ref.timezone, compare_tzone=cfg.project.timezone)
    assert to_project_time(handler, data, "ref", "Hour").indexes["time"][0] == pd.Timestamp("2020-01-01 03:00")


def test_download_plan_only_adds_the_adjacent_input(tmp_path):
    cfg, ref, mapping = _inputs(["2020-01-01 00:00", "2020-01-01 06:00"])
    cfg.reference.zenodo = {"obs": {year: ZenodoFile(1, f"q_{year}.nc", 1, "a" * 64) for year in range(2018, 2023)}}
    resolved = SimpleNamespace(resolved_name="obs", var_name=ITEM, status="ok")
    layout = (ref, replace(mapping, prefix="q_"), str(tmp_path), str(tmp_path))
    targets, errors = reference_download_plan(cfg, resolved, layout, None)
    assert not errors
    assert [path.name for _, path in targets] == ["q_2019.nc", "q_2020.nc"]


def test_whole_file_extension_uses_evaluation_years(tmp_path, monkeypatch):
    from openbench.config import zenodo

    cfg, ref, mapping = _inputs(["2020-07-01", "2020-07-31"])
    ref = replace(ref, years=[2020, 2020], data_groupby="single")
    layout = ref, mapping, str(tmp_path), str(tmp_path)
    monkeypatch.setattr(zenodo, "effective_reference_layout", lambda *_: layout)
    monkeypatch.setattr(zenodo, "single_file_paths", lambda *_: pytest.fail("out-of-window extension probe"))
    zenodo._check_native_extension(cfg, SimpleNamespace(ref_ds=ref), {"concept_doi": "10.5281/zenodo.1"}, "obs", {})


def test_simulation_checks_only_its_own_neighbour(tmp_path):
    cfg, _, _ = _inputs(["2020-01-01 00:00", "2020-01-01 06:00"])
    (tmp_path / "q_2020.nc").touch()
    utc = replace(cfg.simulation["utc"], root_dir=str(tmp_path))
    local_var = {**utc.variables[ITEM], "timezone": 8}
    cfg.simulation = {"utc": utc, "local": replace(utc, variables={ITEM: local_var})}
    result = _simulation_findings(cfg, object(), comparison_only=False, resolved_refs=[])
    assert "2019" in str(result["utc"]["errors"])
    assert not result["local"]["errors"]


def test_task_signatures_narrow_to_window_and_keep_adjacent_years(tmp_path, monkeypatch):
    cfg, _, _ = _inputs(["2020-07-01", "2020-07-02"])
    for year in range(2017, 2024):
        (tmp_path / f"q_{year}.nc").touch()
    section = {
        "s_dir": str(tmp_path),
        "s_prefix": "q_",
        "s_data_type": "grid",
        "s_data_groupby": "year",
        "s_varname": "q",
    }
    monkeypatch.setattr(local, "_task_hash_payload", lambda input_file_signature_fn: input_file_signature_fn)
    monkeypatch.setattr(
        local._runner_task_planning,
        "build_evaluation_tasks",
        lambda task_hash_payload_fn, **kw: task_hash_payload_fn()(section, "s")["files"],
    )
    files = local._build_evaluation_tasks(
        cfg=cfg,
        bindings=None,
        output_dir=tmp_path,
        metric_vars=[],
        score_vars=[],
        comparison_vars=[],
        statistic_vars=[],
        use_cache=True,
        only_drawing=False,
    )
    assert [Path(item["path"]).stem for item in files] == ["q_2019", "q_2020", "q_2021"]


@pytest.mark.parametrize("offset,neighbour", [(8, 2019), (-5.5, 2021)])
def test_reference_timezone_neighbour_stays_inside_published_coverage(tmp_path, offset, neighbour):
    cfg, ref, mapping = _inputs(None, offset)
    cfg.project.years = [2020, 2020]
    mapping = replace(mapping, years=[2020, 2020], prefix="q_")
    resolved = SimpleNamespace(source_name="obs", resolved_name="obs", var_name=ITEM, status="ok")
    assert required_reference_years(cfg, None, ITEM, ref, mapping) == [2020]
    assert _catalog_probe_years(cfg, resolved, None, ref, mapping) == [2020]
    cfg.reference.zenodo = {"obs": {2020: ZenodoFile(1, "q_2020.nc", 1, "a" * 64)}}
    targets, errors = reference_download_plan(cfg, resolved, (ref, mapping, str(tmp_path), str(tmp_path)), None)
    assert not errors
    assert [path.name for _, path in targets] == ["q_2020.nc"]
    cfg.project.time_alignment = "strict"
    assert required_reference_years(cfg, None, ITEM, ref, mapping) == sorted([neighbour, 2020])


@pytest.mark.parametrize("mode", ["quick", "deep"])
@pytest.mark.parametrize("offset,edge", [(8, 201912), (-5.5, 202101)])
def test_shifted_month_checks_require_only_the_source_edge(tmp_path, offset, edge, mode):
    cfg, _, _ = _inputs(None, offset)
    cfg.project.years = [2020, 2020]
    cfg.project.time_alignment = "strict"
    cfg.simulation["utc"] = replace(cfg.simulation["utc"], root_dir=str(tmp_path), data_groupby="Month")
    for ym in [edge, *range(202001, 202013)]:
        time = pd.date_range(f"{ym // 100}-{ym % 100:02d}-01", periods=3, freq="h")
        xr.Dataset({"q": ("time", [1, 2, 3], {"units": "mm"})}, coords={"time": time}).to_netcdf(
            tmp_path / f"q_{ym}.nc"
        )

    def check():
        return _simulation_findings(cfg, object(), comparison_only=False, resolved_refs=[], mode=mode)["utc"]

    assert not check()["errors"]
    cfg.project.date_range = ["2020-01-01", "2020-01-02"] if offset > 0 else ["2020-12-30", "2020-12-31"]
    assert not check()["errors"]
    (tmp_path / f"q_{edge}.nc").rename(tmp_path / f"q_{edge // 100}09.nc")
    missing = f"{edge // 100}-{edge % 100:02d}"
    assert any("monthly files missing" in err and missing in err for err in check()["errors"])
    cfg.project.time_alignment = "intersection"
    assert any("monthly files missing" in warning and missing in warning for warning in check()["warnings"])


@pytest.mark.parametrize("fmt", ["bin", "nc"])
def test_cama_checks_and_adapter_follow_shifted_station_window(tmp_path, fmt):
    from openbench.config.adapter import build_legacy_namelists
    from openbench.data.registry.manager import get_registry
    from tests.test_cama_native import _output

    path = _output(tmp_path / "sim", fmt, True, hours=1)
    cfg = OpenBenchConfig(
        ProjectConfig("case", str(tmp_path), [2000, 2000], timezone=8, tim_res="Hour", grid_res=0.25),
        EvaluationConfig(["Streamflow"]),
        ReferenceConfig(sources={"Streamflow": "OpenBench_Streamflow_Daily"}),
        {"flow": SimulationEntry("CaMa-Flood", str(path.parent))},
    )

    def check():
        return _simulation_findings(cfg, get_registry(), comparison_only=False, mode="deep")["flow"]["errors"]

    cfg.project.date_range = ["2000-01-01 00:00", "2000-01-01 06:00"]
    assert "1999" in str(check())
    with pytest.raises(ConfigError, match="1999"):
        build_legacy_namelists(cfg)
    cfg.project.date_range[1] = "2000-01-01 12:00"
    assert not check()
    assert build_legacy_namelists(cfg)[2]["Streamflow"]["flow_cama_format"] == fmt
    cfg.project.time_alignment = "strict"
    assert "1999" in str(check())
    cfg.project.date_range[0] = "2000-01-01 08:00"
    assert not check()
    cfg.project.years = [2001, 2001]
    cfg.project.date_range = ["2001-01-01 00:00", "2001-01-01 06:00"]
    assert not check()
    assert build_legacy_namelists(cfg)[2]["Streamflow"]["flow_cama_format"] == fmt


@pytest.mark.parametrize("offset,missing", [(2, None), (3, "1999"), (-3, None), (-3.5, "2001")])
def test_strict_cama_checks_the_shifted_midpoint_at_each_year_edge(tmp_path, offset, missing):
    from openbench.data.cama import binding
    from tests.test_cama_native import _output

    path = _output(tmp_path / "sim", "nc", True, hours=6)
    project = ProjectConfig("case", str(tmp_path), [2000, 2000], timezone=offset, time_alignment="strict")
    if missing:
        with pytest.raises(FileNotFoundError, match=missing):
            binding(path.parent, "Streamflow", "", {}, [2000], project=project)
    else:
        assert binding(path.parent, "Streamflow", "", {}, [2000], project=project)["tim_res"] == "6Hour"


@pytest.mark.parametrize("years", [[1985, 1986], [2031, 2032]])
def test_catalog_still_probes_new_publications_outside_known_years(years):
    cfg, ref, mapping = _inputs(None, timezone=0)
    cfg.project.years = years
    resolved = SimpleNamespace(source_name="obs", resolved_name="obs", var_name=ITEM)
    assert _catalog_probe_years(cfg, resolved, None, ref, mapping) == years
