"""Adapter to convert new OpenBenchConfig to legacy dict format.

The evaluation engine expects config as nested dicts with specific key
patterns. This adapter translates the new dataclass-based config.
"""

from __future__ import annotations

import json
import logging
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from typing import Any

from openbench.config.resolver import resolve_time_position
from openbench.config.schema import OpenBenchConfig, SimulationEntry, evaluation_years, is_simple_project_name
from openbench.data._system_resources import effective_cpu_count
from openbench.data.registry.schema import reference_years
from openbench.util._nc_paths import open_nc_dataset
from openbench.util.names import (
    canonical_variable_name,
    get_mapping_key_case_insensitive,
    get_mapping_value_case_insensitive,
)

logger = logging.getLogger(__name__)

UNRESOLVED_ENV_RE = re.compile(r"(\$\{?[A-Za-z_][A-Za-z0-9_]*\}?|%[A-Za-z_][A-Za-z0-9_]*%)")


def _normalize_path(path_value: object | None) -> str:
    """Expand and normalize a configured path without turning an empty value into ``.``."""
    if path_value is None or str(path_value) == "":
        return ""
    from openbench.config.user_settings import _REF_ROOT_TOKEN_RE, expand_path_with_ref_root

    expanded = expand_path_with_ref_root(path_value)
    if _REF_ROOT_TOKEN_RE.search(expanded):
        return expanded.replace("\\", "/")
    normalized = os.path.normpath(expanded)
    return normalized.replace("\\", "/")


def _resolve_root_relative_path(path_value: str, root_dir: str | None) -> str:
    """Resolve relative catalog paths against their dataset root_dir."""
    from openbench.config.user_settings import _REF_ROOT_TOKEN_RE, expand_path_with_ref_root

    expanded = expand_path_with_ref_root(path_value)
    if _REF_ROOT_TOKEN_RE.search(expanded):
        return expanded.replace("\\", "/")
    if os.path.isabs(expanded) or not root_dir:
        return _normalize_path(expanded)
    return _normalize_path(os.path.join(root_dir, expanded))


def simulation_mesh_file(entry: SimulationEntry) -> str | None:
    """Resolve the shared mesh against the case root, independent of stream directories."""
    mesh = getattr(entry, "mesh_file", None)
    return os.path.abspath(_resolve_root_relative_path(mesh, entry.root_dir)) if mesh else None


def _resolved_vertical_datum(value, root_dir):
    from openbench.data.vertical_datum import normalize_vertical_datum_spec

    spec = normalize_vertical_datum_spec(value)
    if spec is not None:
        for key in ("source_geoid", "target_geoid"):
            if key in spec:
                spec[key] = os.path.abspath(_resolve_root_relative_path(spec[key], root_dir))
    return spec


LEGACY_GENERAL_KEYS = {
    "basename",
    "basedir",
    "syear",
    "eyear",
    "date_range",
    "min_year",
    "min_lat",
    "max_lat",
    "min_lon",
    "max_lon",
    "basin_mask",
    "streamflow_max_hii",
    "cama_allocation_mode",
    "forecast_threshold",
    "fss_window",
    "num_cores",
    "auto_num_cores",
    "evaluation",
    "comparison",
    "statistics",
    "debug_mode",
    "only_drawing",
    "IGBP_groupby",
    "PFT_groupby",
    "Climate_zone_groupby",
    "unified_mask",
    "time_alignment",
    "regrid_backend",
    "generate_report",
    "standalone_report",
    "station_plots",
    "weight",
    "compare_tim_res",
    "compare_tzone",
    "compare_grid_res",
}

LEGACY_ROOT_SECTION_KEYS = {
    "general",
    "evaluation_items",
    "metrics",
    "scores",
    "comparisons",
    "statistics",
}


@dataclass(frozen=True)
class RunnerConfig:
    """Runner-facing config derived from OpenBenchConfig."""

    basename: str
    basedir: str
    evaluation_items: dict[str, bool]
    metrics: list[str]
    scores: list[str]
    comparisons: list[str]
    statistics: list[str]
    general: dict[str, Any]

    @property
    def compare_tim_res(self) -> str:
        return self.general["compare_tim_res"]

    @property
    def compare_tzone(self) -> float:
        return self.general["compare_tzone"]

    @property
    def compare_grid_res(self) -> float:
        return self.general["compare_grid_res"]


@dataclass(frozen=True)
class RunnerBindings:
    """Adapter-produced bindings for the local runner."""

    runner_cfg: RunnerConfig
    namelists: "LegacyNamelists"
    figures: "LegacyFigureConfig"

    def iter_task_sources(self, variables: list[str]) -> list["EvaluationSource"]:
        """Return evaluation task sources."""
        tasks: list[EvaluationSource] = []
        ref_general = self.namelists.reference.get("general", {})
        sim_general = self.namelists.simulation.get("general", {})

        for var_name in variables:
            ref_source = ref_general.get(f"{var_name}_ref_source")
            sim_sources = sim_general.get(f"{var_name}_sim_source", [])

            if not ref_source:
                logger.warning("Skipping %s: no reference source", var_name)
                continue

            # Both ref_source and sim_source can be str or list[str] (v2.x compat)
            ref_sources_list = [ref_source] if isinstance(ref_source, str) else list(ref_source)
            ref_sources_list = list(dict.fromkeys(ref_sources_list))
            if isinstance(sim_sources, str):
                sim_sources = [sim_sources]
            sim_sources = list(dict.fromkeys(sim_sources))

            # Cartesian product: every (sim, ref) pair becomes a task
            for ref_s in ref_sources_list:
                for sim_source in sim_sources:
                    tasks.append(
                        EvaluationSource(
                            var_name=var_name,
                            sim_source=sim_source,
                            ref_source=ref_s,
                        )
                    )

        return tasks

    def has_grid_evaluation(self, variables: list[str]) -> "GridEvaluationEvidence":
        """Return whether any evaluation produces grid-grid statistics input."""
        ref_general = self.namelists.reference.get("general", {})
        sim_general = self.namelists.simulation.get("general", {})

        for var_name in variables:
            ref_source = ref_general.get(f"{var_name}_ref_source")
            if not ref_source:
                continue

            ref_sources_list = [ref_source] if isinstance(ref_source, str) else list(ref_source)
            ref_sources_list = list(dict.fromkeys(ref_sources_list))
            sim_sources = sim_general.get(f"{var_name}_sim_source", [])
            if isinstance(sim_sources, str):
                sim_sources = [sim_sources]
            sim_sources = list(dict.fromkeys(sim_sources))

            for ref_s in ref_sources_list:
                ref_dtype = self.namelists.reference.get(var_name, {}).get(f"{ref_s}_data_type")
                for sim_s in sim_sources:
                    sim_dtype = self.namelists.simulation.get(var_name, {}).get(f"{sim_s}_data_type")
                    if ref_dtype != "stn" and sim_dtype != "stn":
                        return GridEvaluationEvidence(has_grid=True)

        return GridEvaluationEvidence(has_grid=False)

    def build_report_config(self) -> "ReportContext":
        """Build the report-generator config payload."""
        return ReportContext(
            runner_cfg=self.runner_cfg,
            namelists=self.namelists,
        )

    def build_statistics_context(
        self,
        statistic_vars: list[str],
        evaluation_items: list[str] | None = None,
    ) -> "StatisticsContext":
        """Build the statistics-phase payload.

        Each statistic method needs per-variable data source entries that point
        to the preprocessed NC files produced by the evaluation phase.  The
        file naming convention is:
            data/{Variable}_sim_{SimSource}_{varname}.nc
            data/{Variable}_ref_{RefSource}_{varname}.nc

        For two-source methods (Hellinger_Distance, Correlation, …) we emit
        ``{source}1`` (sim) and ``{source}2`` (ref) sub-entries.  For
        single-source methods (Basic / Mean / …) we emit one entry per
        sim source.
        """
        main_nl = self.namelists.main
        basedir = os.path.join(main_nl["general"]["basedir"], main_nl["general"]["basename"])
        data_dir = os.path.join(basedir, "data")
        stats_dir = os.path.join(basedir, "statistics")

        ref_general = self.namelists.reference.get("general", {})
        sim_general = self.namelists.simulation.get("general", {})
        eval_vars = (
            list(evaluation_items) if evaluation_items is not None else list(self.runner_cfg.evaluation_items.keys())
        )

        tim_res = main_nl["general"].get("compare_tim_res", "Month")
        grid_res = main_nl["general"].get("compare_grid_res", 0.5)
        syear = main_nl["general"]["syear"]
        eyear = main_nl["general"]["eyear"]
        time_alignment = main_nl["general"].get("time_alignment", "intersection")
        # Per-pair ref FILES are only emitted by the runner when
        # unified_mask is also enabled (see runner/local.py: the per-pair
        # `{var}_ref_{ref}_{sim}_{varname}.nc` copy is created inside the
        # `if unified_mask:` block). Without unified_mask, all sims share
        # the same `{var}_ref_{ref}_{varname}.nc` file. Statistics paths
        # must reflect what actually exists on disk.
        unified_mask_active = bool(main_nl["general"].get("unified_mask", True))
        per_pair_files_exist = (time_alignment == "per_pair") and unified_mask_active

        TWO_SOURCE_METHODS = {
            "Hellinger_Distance",
            "Correlation",
            "Functional_Response",
            "False_Discovery_Rate",
            "ANOVA",
            "Partial_Least_Squares_Regression",
        }
        THREE_SOURCE_METHODS = {"Three_Cornered_Hat"}

        def _base_entry(prefix_val: str, varname: str, varunit: str, data_type: str = "grid") -> dict[str, Any]:
            """Build a single data-source entry dict."""
            return {
                "dir": data_dir,
                "data_type": data_type,
                "data_groupby": "single",
                "tim_res": tim_res,
                "grid_res": grid_res,
                "syear": syear,
                "eyear": eyear,
                "timezone": 0,
                "varname": varname,
                "varunit": varunit,
                "prefix": prefix_val,
                "suffix": "",
                "fulllist": "",
            }

        stats_nml: dict[str, Any] = {"general": {}}

        for stat in statistic_vars:
            stat_section: dict[str, Any] = {}
            source_names: list[str] = []

            for var_name in eval_vars:
                ref_source_raw = ref_general.get(f"{var_name}_ref_source")
                sim_sources = sim_general.get(f"{var_name}_sim_source", [])
                if isinstance(sim_sources, str):
                    sim_sources = [sim_sources]
                if not ref_source_raw or not sim_sources:
                    continue

                ref_sources_list = [ref_source_raw] if isinstance(ref_source_raw, str) else list(ref_source_raw)

                ref_nml_var = self.namelists.reference.get(var_name, {})
                sim_nml_var = self.namelists.simulation.get(var_name, {})

                for ref_source in ref_sources_list:
                    ref_varname = ref_nml_var.get(f"{ref_source}_varname", var_name)
                    ref_varunit = ref_nml_var.get(f"{ref_source}_varunit", "")
                    ref_dtype = ref_nml_var.get(f"{ref_source}_data_type", "grid")
                    if ref_dtype == "stn":
                        continue

                    ref_file_prefix = f"{var_name}_ref_{ref_source}_{ref_varname}"

                    if stat in THREE_SOURCE_METHODS:
                        group_label = f"{var_name}_{ref_source}"
                        nx = 0
                        first_grid_sim = None
                        for sim_source in sim_sources:
                            sim_varname = sim_nml_var.get(f"{sim_source}_varname", var_name)
                            sim_varunit = sim_nml_var.get(f"{sim_source}_varunit", "")
                            sim_dtype = sim_nml_var.get(f"{sim_source}_data_type", "grid")
                            if sim_dtype == "stn":
                                continue
                            if first_grid_sim is None:
                                first_grid_sim = sim_source
                            nx += 1
                            sim_file_prefix = f"{var_name}_sim_{sim_source}_{sim_varname}"
                            for key, val in _base_entry(sim_file_prefix, sim_varname, sim_varunit, sim_dtype).items():
                                stat_section[f"{group_label}{nx}_{key}"] = val
                        if nx:
                            source_names.append(group_label)
                            nx += 1
                            tch_ref_prefix = ref_file_prefix
                            if per_pair_files_exist and first_grid_sim is not None:
                                tch_ref_prefix = f"{var_name}_ref_{ref_source}_{first_grid_sim}_{ref_varname}"
                            for key, val in _base_entry(tch_ref_prefix, ref_varname, ref_varunit, ref_dtype).items():
                                stat_section[f"{group_label}{nx}_{key}"] = val
                            stat_section[f"{group_label}_nX"] = nx
                        continue

                    for sim_source in sim_sources:
                        sim_varname = sim_nml_var.get(f"{sim_source}_varname", var_name)
                        sim_varunit = sim_nml_var.get(f"{sim_source}_varunit", "")
                        sim_dtype = sim_nml_var.get(f"{sim_source}_data_type", "grid")
                        if sim_dtype == "stn":
                            continue

                        # File prefixes match evaluation output naming.
                        # Use the per-pair format ONLY when those files
                        # actually get written (per_pair + unified_mask).
                        # Otherwise statistics would point at non-existent
                        # files and silently fail to find ref data.
                        sim_file_prefix = f"{var_name}_sim_{sim_source}_{sim_varname}"
                        pair_ref_prefix = ref_file_prefix
                        if per_pair_files_exist:
                            pair_ref_prefix = f"{var_name}_ref_{ref_source}_{sim_source}_{ref_varname}"

                        # Sanitised label for this var+sim+ref triple (multi-ref:
                        # include ref to keep entries distinct across ref sources)
                        pair_label = (
                            f"{var_name}_{sim_source}"
                            if len(ref_sources_list) == 1
                            else f"{var_name}_{sim_source}_{ref_source}"
                        )

                        if stat == "ANOVA":
                            source_names.append(pair_label)
                            for key, val in _base_entry(pair_ref_prefix, ref_varname, ref_varunit, ref_dtype).items():
                                stat_section[f"{pair_label}_Y_{key}"] = val
                            for key, val in _base_entry(sim_file_prefix, sim_varname, sim_varunit, sim_dtype).items():
                                stat_section[f"{pair_label}_X_{key}"] = val
                        elif stat == "Partial_Least_Squares_Regression":
                            source_names.append(pair_label)
                            stat_section[f"{pair_label}_nX"] = 1
                            for key, val in _base_entry(pair_ref_prefix, ref_varname, ref_varunit, ref_dtype).items():
                                stat_section[f"{pair_label}_Y_{key}"] = val
                            for key, val in _base_entry(sim_file_prefix, sim_varname, sim_varunit, sim_dtype).items():
                                stat_section[f"{pair_label}_X1_{key}"] = val
                        elif stat in TWO_SOURCE_METHODS:
                            source_names.append(pair_label)
                            for key, val in _base_entry(sim_file_prefix, sim_varname, sim_varunit, sim_dtype).items():
                                stat_section[f"{pair_label}1_{key}"] = val
                            for key, val in _base_entry(pair_ref_prefix, ref_varname, ref_varunit, ref_dtype).items():
                                stat_section[f"{pair_label}2_{key}"] = val
                        else:
                            source_names.append(pair_label)
                            for key, val in _base_entry(sim_file_prefix, sim_varname, sim_varunit, sim_dtype).items():
                                stat_section[f"{pair_label}_{key}"] = val

            _STAT_DEFAULTS: dict[str, dict[str, Any]] = {
                "Hellinger_Distance": {"nbins": 25},
                "Functional_Response": {"nbins": 25},
                "Mann_Kendall_Trend_Test": {"significance_level": 0.05, "max_sen_pairs": 2_000_000},
                "ANOVA": {"n_jobs": -1, "analysis_type": "oneway"},
                "Partial_Least_Squares_Regression": {
                    "max_components": 10,
                    "n_splits": 5,
                    "n_jobs": -1,
                },
            }
            if stat in _STAT_DEFAULTS:
                stat_section.update(_STAT_DEFAULTS[stat])

            stats_nml["general"][f"{stat}_data_source"] = ",".join(source_names)
            stats_nml[stat] = stat_section

        return StatisticsContext(
            namelists=self.namelists,
            stats_dir=stats_dir,
            stats_nml=stats_nml,
            num_cores=main_nl["general"].get("num_cores", 1),
            statistic_fig=self.figures.statistics,
        )

    def build_comparison_context(self) -> "ComparisonContext":
        """Build the comparison-phase payload."""
        return ComparisonContext(
            namelists=self.namelists,
            evaluation_items=list(self.runner_cfg.evaluation_items.keys()),
            score_vars=list(self.runner_cfg.scores),
            metric_vars=list(self.runner_cfg.metrics),
            comparison_fig=self.figures.comparison,
        )

    def build_groupby_context(self) -> "GroupbyContext":
        """Build the groupby-phase payload."""
        validation_fig = self.figures.igbp_groupby
        return GroupbyContext(
            namelists=self.namelists,
            evaluation_items=list(self.runner_cfg.evaluation_items.keys()),
            score_vars=list(self.runner_cfg.scores),
            metric_vars=list(self.runner_cfg.metrics),
            validation_fig=validation_fig,
            climate_zone_fig=self.figures.climate_zone_groupby,
        )

    def build_evaluation_fig_nml(self) -> "EvaluationFigureContext":
        """Build evaluator figure config payload."""
        return EvaluationFigureContext(figures=self.figures)

    def build_runtime_info_for(self, var_name: str, sim_source: str, ref_source: str) -> "BridgeRuntimeInfo":
        """Build bridge-provided runtime info for one evaluation task."""
        from openbench.config.runtime_info import GeneralInfoReader

        info_reader = GeneralInfoReader(
            main_nl=self.namelists.main,
            sim_nml=self.namelists.simulation,
            ref_nml=self.namelists.reference,
            metric_vars=list(self.runner_cfg.metrics),
            score_vars=list(self.runner_cfg.scores),
            comparison_vars=list(self.runner_cfg.comparisons),
            statistic_vars=list(self.runner_cfg.statistics),
            item=var_name,
            sim_source=sim_source,
            ref_source=ref_source,
        )
        return BridgeRuntimeInfo.from_reader(info_reader)


@dataclass(frozen=True)
class ComparisonContext:
    """Typed payload for the comparison phase."""

    namelists: "LegacyNamelists"
    evaluation_items: list[str]
    score_vars: list[str]
    metric_vars: list[str]
    comparison_fig: dict[str, Any]


@dataclass(frozen=True)
class LegacyNamelists:
    """Typed container for the remaining legacy namelist payloads."""

    main: dict[str, Any]
    reference: dict[str, Any]
    simulation: dict[str, Any]


@dataclass(frozen=True)
class LegacyFigureConfig:
    """Typed container for the remaining legacy figure config payload."""

    raw: dict[str, Any]

    @property
    def comparison(self) -> dict[str, Any]:
        return self.raw.get("Comparison", {})

    @property
    def validation(self) -> dict[str, Any]:
        return self.raw.get("Validation", {})

    @property
    def igbp_groupby(self) -> dict[str, Any]:
        return self.raw.get("IGBP_groupby", self.validation)

    @property
    def climate_zone_groupby(self) -> dict[str, Any]:
        return self.raw.get("Climate_zone_groupby", self.igbp_groupby)

    @property
    def statistics(self) -> dict[str, Any]:
        return self.raw.get("Statistic", {})


@dataclass(frozen=True)
class EvaluationSource:
    """Typed evaluation task source entry."""

    var_name: str
    sim_source: str
    ref_source: str


@dataclass(frozen=True)
class GridEvaluationEvidence:
    """Typed evidence for whether statistics can run on gridded outputs."""

    has_grid: bool


@dataclass(frozen=True)
class ReportContext:
    """Typed payload for report generation."""

    runner_cfg: RunnerConfig
    namelists: "LegacyNamelists"

    @property
    def evaluation_items(self) -> list[str]:
        return list(self.runner_cfg.evaluation_items.keys())

    def to_report_config(self) -> dict[str, Any]:
        """Convert to the legacy-shaped dict expected by ReportGenerator."""
        return {
            "evaluation_items": list(self.runner_cfg.evaluation_items.keys()),
            "metrics": {metric: True for metric in self.runner_cfg.metrics},
            "scores": {score: True for score in self.runner_cfg.scores},
            "comparisons": {item: True for item in self.runner_cfg.comparisons},
            "statistics": {item: True for item in self.runner_cfg.statistics},
            "general": dict(self.runner_cfg.general),
            "ref_nml": dict(self.namelists.reference) if self.namelists.reference else {},
            "sim_nml": dict(self.namelists.simulation) if self.namelists.simulation else {},
        }


@dataclass(frozen=True)
class EvaluationFigureContext:
    """Typed payload for evaluator figure config."""

    figures: "LegacyFigureConfig"

    def to_fig_nml(self) -> dict[str, Any]:
        """Convert to the legacy-shaped figure config expected by evaluators."""
        return dict(self.figures.raw)


@dataclass(frozen=True)
class BridgeRuntimeInfo:
    """Typed payload for bridge-provided runtime info."""

    payload: dict[str, Any]

    @classmethod
    def from_reader(cls, reader: Any) -> "BridgeRuntimeInfo":
        """Snapshot public reader attributes without depending on a legacy to_dict() helper."""
        return cls(payload={k: v for k, v in vars(reader).items() if not k.startswith("_")})

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", dict(self.payload))

    def to_info(self) -> dict[str, Any]:
        """Convert to the legacy-shaped runtime info expected by runner/evaluator code."""
        return dict(self.payload)


@dataclass(frozen=True)
class GroupbyContext:
    """Typed payload for the groupby phase."""

    namelists: "LegacyNamelists"
    evaluation_items: list[str]
    score_vars: list[str]
    metric_vars: list[str]
    validation_fig: dict[str, Any]
    climate_zone_fig: dict[str, Any]


@dataclass(frozen=True)
class StatisticsContext:
    """Typed payload for the statistics phase."""

    namelists: "LegacyNamelists"
    stats_dir: str
    stats_nml: dict[str, Any]
    num_cores: int
    statistic_fig: dict[str, Any]


_UNSAFE_SOURCE_CHARS = set('<>:"/\\|?*')
_WINDOWS_RESERVED_SOURCE_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def _assert_path_safe_label(label: object, kind: str) -> None:
    text = str(label)
    stripped = text.strip()
    if (
        text != stripped
        or any(ch in _UNSAFE_SOURCE_CHARS or ord(ch) < 32 for ch in text)
        or text.endswith(".")
        or text.split(".", 1)[0].upper() in _WINDOWS_RESERVED_SOURCE_NAMES
    ):
        from openbench.config.loader import ConfigError

        raise ConfigError(f"{kind} must be path-safe for generated output filenames: {text!r}")


def _iter_reference_source_names(cfg: OpenBenchConfig):
    for value in cfg.reference.sources.values():
        if isinstance(value, str):
            yield value
        else:
            yield from value


def _source_override(cfg: OpenBenchConfig, source_name: str) -> dict[str, Any]:
    overrides = getattr(cfg.reference, "overrides", {}) or {}
    for key, value in overrides.items():
        if str(key).lower() == str(source_name).lower():
            return value if isinstance(value, dict) else {}
    return {}


def _apply_reference_override(ref_ds, var_map, var_name: str, override: dict[str, Any]):
    """Apply reference.overrides without mutating registry objects."""
    if not override:
        return ref_ds, var_map
    ds_fields = {k: v for k, v in override.items() if k != "variables" and hasattr(ref_ds, k)}
    for key in ("root_dir", "fulllist"):
        if ds_fields.get(key):
            ds_fields[key] = _resolve_root_relative_path(ds_fields[key], None)
    if ds_fields:
        ref_ds = replace(ref_ds, **ds_fields)
    var_overrides = override.get("variables")
    if not isinstance(var_overrides, dict):
        var_overrides = {}
    var_override = {}
    for key, value in var_overrides.items():
        if str(key).lower() == str(var_name).lower() and isinstance(value, dict):
            var_override = value
            break
    # An explicit dataset window overrides catalog binding coverage. A more
    # specific variable override below can still replace it. Never mutate the registry.
    if "years" in ds_fields and var_map is not None:
        var_map = replace(var_map, years=None)
    if ds_fields.get("time_position") and var_map is not None:
        # An explicit source clock outranks a variable's catalog default.
        var_map = replace(var_map, time_position=None)
    if var_override.get("timezone") is not None:
        # Each resolved binding carries its own copy of the dataset clock.
        ref_ds = replace(ref_ds, timezone=var_override["timezone"])
    if var_override and var_map is not None:
        var_fields = {k: v for k, v in var_override.items() if hasattr(var_map, k)}
        if var_fields.get("fulllist"):
            var_fields["fulllist"] = _resolve_root_relative_path(var_fields["fulllist"], None)
        if var_fields:
            var_map = replace(var_map, **var_fields)
    return ref_ds, var_map


def _fallbacks_to_dicts(var_map) -> list[dict[str, Any]]:
    fallbacks = getattr(var_map, "fallbacks", None) or []
    result = []
    for fb in fallbacks:
        item = {"varname": fb.varname}
        if getattr(fb, "varunit", ""):
            item["varunit"] = fb.varunit
        if getattr(fb, "convert", ""):
            item["convert"] = fb.convert
        result.append(item)
    return result


def _resolve_varname(
    profile_var,
    root_dir: str | None = None,
    *,
    prefix: str | None = None,
    suffix: str | None = None,
    field_cache: dict | None = None,
) -> tuple[str, str, str]:
    """Resolve a variable name from profile, handling fallbacks.

    Checks the data files to determine which variable actually exists.
    Uses the primary varname and any normalized fallback descriptors.

    Args:
        profile_var: A VariableMapping object or raw varname.
        root_dir: Path to the data directory to inspect. ``None`` skips inspection.
        prefix: Optional filename prefix used to select the actual input files.
        suffix: Optional filename suffix used to select the actual input files.
        field_cache: Closed-file field names shared within one binding pass.

    Returns:
        (resolved_varname, resolved_varunit, convert_expr) tuple.
        convert_expr is a Python expression string (e.g. "value * 12.011")
        to apply after reading the data, or "" if no conversion needed.
    """
    if hasattr(profile_var, "varname"):
        primary = profile_var.varname
        primary_unit = profile_var.varunit
        fallbacks = profile_var.fallbacks or []
    elif isinstance(profile_var, str):
        return profile_var, "", ""
    else:
        return str(profile_var), "", ""

    # A formula's output need not exist in the source file. Check its inputs at preflight.
    if not root_dir or (getattr(profile_var, "compute", None) and not fallbacks):
        return primary, primary_unit, ""

    all_names = [primary] + [fb.varname for fb in fallbacks]
    from openbench.data.coordinates import glob_nc, nc_stem

    nc_files = glob_nc(root_dir)
    if prefix or suffix:
        filename_prefix = str(prefix or "")
        filename_suffix = str(suffix or "")
        nc_files = [
            path
            for path in nc_files
            if (stem := nc_stem(path)).startswith(filename_prefix) and stem.endswith(filename_suffix)
        ]
    if not nc_files:
        return primary, primary_unit, ""

    try:
        import xarray as xr

        from openbench.data._station_match_cache import file_stamp

        path = nc_files[0]
        key = (path, file_stamp(path)) if field_cache is not None else None
        available = field_cache.get(key) if field_cache is not None else None
        if available is None:
            with open_nc_dataset(xr.open_dataset, path, decode_timedelta=False) as ds:
                available = {str(name): str(name) for name in ds.data_vars}
            if field_cache is not None:
                field_cache[key] = available

        actual_primary = get_mapping_value_case_insensitive(available, primary)
        if actual_primary is not None:
            return actual_primary, primary_unit, ""

        for fb in fallbacks:
            actual_fallback = get_mapping_value_case_insensitive(available, fb.varname)
            if actual_fallback is not None:
                convert_expr = fb.convert or ""
                if convert_expr:
                    logger.info(
                        "Varname fallback: %s not found → using %s (convert: %s)",
                        primary,
                        actual_fallback,
                        convert_expr,
                    )
                else:
                    logger.info(
                        "Varname fallback: %s not found → using %s (%s)",
                        primary,
                        actual_fallback,
                        fb.varunit or "no unit",
                    )
                # When convert is present, the expression transforms data to
                # the primary variable's unit, so report primary_unit.
                # When no convert, use the fallback's own unit.
                effective_unit = primary_unit if convert_expr else (fb.varunit or primary_unit)
                return actual_fallback, effective_unit, convert_expr

        logger.warning("None of %s found in data, using primary: %s", all_names, primary)
    except Exception as exc:
        logger.debug("Data file inspection failed, using primary varname %s: %s", primary, exc)

    return primary, primary_unit, ""


def _find_nc_dir(ref_dir: str, data_root: str, sub_dir: str | None, data_groupby: str | None = None) -> str:
    """Find directory containing NC files, with two fallback strategies.

    If ref_dir has no NC files, check one level of non-temporal subdirectories.
    Year/date directories that hold NetCDF files belong to the data layout and
    keep the lookup at ref_dir, so later years below it are found too.

    Returns the best directory found, or the original ref_dir if nothing better.
    """
    from openbench.data.file_lookup import has_netcdf, is_dated_directory

    if os.path.isdir(ref_dir) and has_netcdf(ref_dir):
        return ref_dir

    if os.path.isdir(ref_dir):
        children = [child for child in sorted(os.listdir(ref_dir)) if os.path.isdir(os.path.join(ref_dir, child))]
        # A single-file dataset is read from exactly one directory, so a dated folder
        # holding that file is where the lookup must go, not a layout to stay above.
        single = str(data_groupby or "").strip().lower() == "single"
        dated = [] if single else [child for child in children if is_dated_directory(child)]
        if any(has_netcdf(os.path.join(ref_dir, child), recursive=True) for child in dated):
            return ref_dir
        candidate = None
        for child in children:
            child_path = os.path.join(ref_dir, child)
            if child not in dated and has_netcdf(child_path):
                if candidate is not None:
                    # The annual selector needs all sibling streams to resolve prefixes
                    # and diagnose duplicate files. Never choose by directory sort order.
                    return ref_dir
                candidate = child_path
                if single:
                    break
        if candidate is not None:
            logger.info("NC files found in subdirectory: %s", candidate)
            return candidate

    # Do not silently substitute a different requested resolution.

    return ref_dir


def reference_data_dir(
    cfg: OpenBenchConfig | None, ref_ds, var_map, source_override: dict[str, Any] | None
) -> tuple[str, str]:
    """Return ``(data_root, data_dir)`` preprocessing reads a reference variable from."""
    # Station data uses its own root_dir; grid data prefers data_root (shared
    # grid directory) over registry root_dir.
    data_type = getattr(ref_ds, "data_type", None)
    root_dir = _normalize_path(getattr(ref_ds, "root_dir", None))
    configured_data_root = _normalize_path(getattr(cfg.reference, "data_root", None)) if cfg else ""
    sub_dir = getattr(var_map, "sub_dir", None)
    if data_type == "stn":
        data_root = root_dir or configured_data_root
    else:
        data_root = (
            (root_dir if source_override and source_override.get("root_dir") else None)
            or configured_data_root
            or root_dir
            or ""
        )
    ref_dir = data_root
    if sub_dir:
        ref_dir = os.path.join(ref_dir, str(sub_dir)) if ref_dir else str(sub_dir)
        ref_dir = _normalize_path(ref_dir)

    # If ref_dir has no NC files, search one level deeper (e.g., 0p25deg-daily/)
    if ref_dir and data_type != "stn":
        ref_dir = _find_nc_dir(ref_dir, data_root, sub_dir, getattr(ref_ds, "data_groupby", None))
    if ref_dir:
        ref_dir = _normalize_path(ref_dir)
    return data_root, ref_dir


def has_reference_year_override(override, variable: str) -> bool:
    """Only user-supplied coverage limits take precedence over a new publication."""
    variables = override.get("variables") or {}
    key = get_mapping_key_case_insensitive(variables, variable)
    return "years" in override or "years" in variables.get(key, {})


def _effective_reference_metadata(cfg, resolved_ref, override):
    ref_ds, var_map = _apply_reference_override(
        resolved_ref.ref_ds, resolved_ref.var_map, resolved_ref.var_name, override
    )
    from openbench.config.zenodo import zenodo_version

    version = zenodo_version(cfg, resolved_ref.resolved_name, resolved_ref.var_name)
    if version is not None and var_map is not None and not has_reference_year_override(override, resolved_ref.var_name):
        # Published coverage can extend the catalog's default reference window.
        coverage = version.coverage or (min(version.years), max(version.years))
        entry = cfg.reference.zenodo.get(resolved_ref.resolved_name)
        if version.file is None and getattr(entry, "fallback", False):
            local_years = reference_years(ref_ds, var_map)
            if local_years:
                coverage = min(coverage[0], local_years[0]), max(coverage[1], local_years[1])
        var_map = replace(var_map, years=list(coverage))
    return ref_ds, var_map


def reference_time_position(cfg: OpenBenchConfig, resolved_ref) -> str:
    """Resolve an explicit variable or dataset label before the catalog default."""
    override = _source_override(cfg, resolved_ref.source_name) or _source_override(cfg, resolved_ref.resolved_name)
    fields = get_mapping_value_case_insensitive(override.get("variables") or {}, resolved_ref.var_name) or {}
    return resolve_time_position(fields, override.get("time_position"), resolved_ref.var_map, resolved_ref.ref_ds)


def effective_reference_layout(cfg: OpenBenchConfig, resolved_ref):
    """Apply source overrides before locating a resolved reference's inputs."""
    override = _source_override(cfg, resolved_ref.source_name) or _source_override(cfg, resolved_ref.resolved_name)
    ref_ds, var_map = _effective_reference_metadata(cfg, resolved_ref, override)
    root, directory = reference_data_dir(cfg, ref_ds, var_map, override)
    return ref_ds, var_map, root, directory


def station_mapping_for_references(cfg, resolved_refs, var_name, layout, *, info=None, planned_downloads=()):
    """Bind a labelled crosswalk to this simulation, including its contents in the task identity."""
    from openbench.config.resolver import reference_data_type
    from openbench.data.native_ids import read_mapping

    spec = layout["inline_vars"].get("station_mapping")
    if not spec:
        return None
    if layout["data_type"] != "grid" or layout["compute"] or layout["inline_vars"].get("cama_format"):
        raise ValueError("station_mapping requires a direct NetCDF field on native IDs or a rectilinear grid")
    name = layout["inline_vars"].get("varname")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("station_mapping requires an explicit variable varname")
    references = {}
    for ref in resolved_refs:
        if ref.var_name != var_name:
            continue
        if ref.status != "ok":
            raise ValueError(f"station_mapping requires station references for {var_name}")
        if reference_data_type(cfg, ref.ref_ds, ref.source_name, ref.resolved_name) != "stn":
            # An outlet CSV selects points on a grid that can also be remapped in full.
            if not spec.get("id_var"):
                continue
            raise ValueError(f"station_mapping requires station references for {var_name}")
        references[ref.resolved_name] = ref

    def pending(source, directory, matching):
        if not planned_downloads:
            return False
        from pathlib import Path

        from openbench.config.zenodo import _download_identity
        from openbench.data.station_matcher import resolve_station_dataset

        if _download_identity(Path(directory) / matching.dataset_file) not in planned_downloads:
            return False
        if resolve_station_dataset(directory, matching.dataset_file) is not None:
            return False
        if info is not None:
            info.append(f"{var_name} / {source}: station IDs will be matched after download")
        return True

    if "file" in spec:
        mapping = read_mapping(spec, references)
        if str(spec["file"]).lower().endswith(".nc"):
            from openbench.data.native_ids import read_reference_pairs

            if var_name != "Streamflow":
                raise ValueError("RouteLink requires Streamflow")
            source, ref = next(iter(references.items()))
            if getattr(ref.ref_ds, "station_matching", None):
                dataset, _, _, directory = effective_reference_layout(cfg, ref)
                if dataset.station_matching.dataset_file:
                    pairs = mapping["by_reference"]
                    if pending(source, directory, dataset.station_matching):
                        pairs[source] = {}
                        return mapping
                    pairs[source] = read_reference_pairs(
                        source, directory, dataset.station_matching, None, pairs[source], var_name, info, spec["id_var"]
                    )
        return mapping

    from openbench.config.reference_coverage import simulation_probe_years
    from openbench.data.native_ids import match_netcdf_ids
    from openbench.data.routing import is_station_matched_item

    if not references or not is_station_matched_item(var_name):
        raise ValueError(f"{var_name}: reference_id_var requires a consolidated routing station reference")
    sources = {}
    for key, ref in references.items():
        dataset, _, _, directory = effective_reference_layout(cfg, ref)
        matching = getattr(dataset, "station_matching", None)
        if not matching or not matching.dataset_file:
            raise ValueError(f"{key}: reference_id_var requires a station_matching dataset_file")
        # Even with no local references, match_netcdf_ids still validates the simulation ID axis.
        if not pending(key, directory, matching):
            sources[key] = (directory, matching)
    years = layout.get("required_years") or simulation_probe_years(cfg, var_name, resolved_refs, layout=layout)
    return match_netcdf_ids({**layout, "dir": _normalize_path(layout["dir"])}, years, var_name, sources, info)


def simulation_file_layout(
    sim_entry,
    model_profile,
    var_name: str,
    *,
    native_years=(),
    native_project=None,
    native_station=False,
    deep=False,
    allocation=False,
    inspect_files=True,
    year_window=None,
    allow_partial=False,
) -> dict[str, Any]:
    """Where preprocessing reads one simulation variable and how its files are named.

    Inline ``simulation.<label>.variables`` settings win over entry-level ones,
    which win over the model profile.
    """
    from openbench.data.registry.manager import _canonical_variable_overlays

    # Programmatic configs can bypass the loader's logical-name normalization.
    var_name = canonical_variable_name(var_name)
    inline_variables = _canonical_variable_overlays(sim_entry.variables)
    inline_key = get_mapping_key_case_insensitive(inline_variables, var_name)
    inline_vars = inline_variables.get(inline_key, {}) if inline_key is not None else {}
    profile_variables = _canonical_variable_overlays(getattr(model_profile, "variables", None))
    profile_key = get_mapping_key_case_insensitive(profile_variables, var_name) if model_profile else None
    profile_var = profile_variables[profile_key] if profile_key is not None else None

    stream = inline_vars.get("stream", getattr(profile_var, "stream", None))
    if stream is None and getattr(sim_entry, "mpas", None) and var_name == "Streamflow":
        river_key = get_mapping_key_case_insensitive(getattr(sim_entry, "streams", None) or {}, "riverlake")
        if river_key is not None:
            stream = river_key
    if stream is not None:
        from openbench.config.loader import _bind_stream, _merge_variable_defaults

        defaults = {
            name: {k: v for k, v in fields.items() if getattr(sim_entry, k, None) is None}
            for name, fields in (getattr(model_profile, "streams", None) or {}).items()
        }
        streams = _merge_variable_defaults(defaults, getattr(sim_entry, "streams", None))
        inline_vars = _bind_stream(inline_vars, streams, stream, f"{var_name}.stream")
        stream = inline_vars["stream"]

    entry_prefix = sim_entry.prefix or ""
    entry_suffix = sim_entry.suffix or ""
    # Resolve once against the case root, not the variable subdirectory.
    # The cache also resolves relative list paths, so pass an absolute path.
    fulllist = inline_vars.get("fulllist", getattr(sim_entry, "fulllist", None))
    if fulllist:
        fulllist = os.path.abspath(_resolve_root_relative_path(str(fulllist), sim_entry.root_dir))
    sim_dir = sim_entry.root_dir
    if (spec := inline_vars.get("station_mapping")) and "file" in spec:
        spec = {**spec, "file": _resolve_root_relative_path(spec["file"], sim_dir)}
        inline_vars = {**inline_vars, "station_mapping": spec}
    sub_dir = inline_vars.get("sub_dir")
    if sub_dir is None and profile_var is not None:
        sub_dir = getattr(profile_var, "sub_dir", None)
    if sub_dir:
        sim_dir = os.path.join(sim_dir, str(sub_dir))

    compute_expr = inline_vars.get("compute")
    if compute_expr is None and profile_var is not None:
        compute_expr = getattr(profile_var, "compute", None)
    # Named compute inputs must identify a separate directory or filename pattern.
    from openbench.data.routing import CAMA_MODELS, is_routing_prefix, legacy_routing_layout, routing_variable

    prefix = inline_vars.get("prefix", entry_prefix or getattr(profile_var, "prefix", "")) or ""
    suffix = inline_vars.get("suffix", entry_suffix or getattr(profile_var, "suffix", "")) or ""
    if (
        compute_expr
        and stream
        and len(streams) > 1
        and not getattr(sim_entry, "mpas", None)
        and not is_routing_prefix(prefix)
    ):
        from openbench.config.loader import ConfigError

        directory = os.path.normcase(os.path.realpath(_normalize_path(sim_dir)))
        for name, fields in streams.items():
            if name == stream:
                continue
            other = os.path.join(sim_entry.root_dir, fields.get("sub_dir") or "")
            other_prefix = fields.get("prefix", entry_prefix) or ""
            other_suffix = fields.get("suffix", entry_suffix) or ""
            if prefix and other_prefix and prefix.casefold() != other_prefix.casefold():
                continue
            if suffix and other_suffix and suffix.casefold() != other_suffix.casefold():
                continue
            if os.path.normcase(os.path.realpath(_normalize_path(other))) == directory:
                raise ConfigError(
                    f"{var_name}: compute stream {stream!r} shares a directory with {name!r}. "
                    "Use distinct prefixes, suffixes, or separate stream subdirectories to prevent mixing input files."
                )
    data_type = inline_vars.get("data_type") or sim_entry.data_type or getattr(model_profile, "data_type", "grid")
    routing_error = None
    if inspect_files and data_type != "stn" and str(sim_entry.model).casefold() in CAMA_MODELS:
        from openbench.data.cama import binding

        try:
            native = binding(
                _normalize_path(sim_dir),
                var_name,
                prefix,
                inline_vars,
                native_years,
                project=native_project,
                station_only=native_station,
                deep=deep,
                allocation=allocation,
                year_window=year_window,
                allow_partial=allow_partial,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            routing_error = str(exc)
        else:
            if native:
                inline_vars = {**inline_vars, **native}
                prefix = native["prefix"]
    if (
        inspect_files
        and not routing_error
        and data_type != "stn"
        and routing_variable(sim_entry.model, profile_var)
        and not is_routing_prefix(prefix)
    ):
        native = legacy_routing_layout(_normalize_path(sim_dir), prefix)
        routing_error = native.pop("routing_error", None)
        if native:
            inline_vars = {**inline_vars, **native}
            prefix = native["prefix"]
    time_position = resolve_time_position(
        inline_vars, getattr(sim_entry, "time_position", None), profile_var, model_profile
    )
    if inline_vars.get("cama_format") and time_position != "auto":
        routing_error = "Native CaMa-Flood output requires time_position: auto"
    suffix = inline_vars.get("suffix", entry_suffix or getattr(profile_var, "suffix", ""))
    if inline_vars.get("station_mapping") and "varname" not in inline_vars and not compute_expr:
        primary = getattr(profile_var, "varname", None)
        if isinstance(primary, str) and not (inline_vars.get("fallbacks") or getattr(profile_var, "fallbacks", None)):
            inline_vars = {**inline_vars, "varname": primary}
    if inspect_files and str(suffix).startswith(".CHRTOUT_DOMAIN") and not inline_vars.get("station_mapping"):
        routing_error = f"Set variables.{var_name}.station_mapping with id_var: feature_id and a verified reach mapping"
    prefix_fallback = inline_vars.get("prefix_fallback")
    if prefix_fallback is None and profile_var is not None and not (compute_expr and stream):
        prefix_fallback = getattr(profile_var, "prefix_fallback", None)
    return {
        "stream": stream,
        "sub_dir": sub_dir,
        "tim_res": inline_vars.get("tim_res")
        or sim_entry.tim_res
        or getattr(profile_var, "tim_res", None)
        or getattr(model_profile, "tim_res", None),
        "grid_res": inline_vars.get("grid_res") or sim_entry.grid_res or getattr(model_profile, "grid_res", None),
        "inline_vars": inline_vars,
        "time_position": time_position,
        "fulllist": fulllist,
        "profile_var": profile_var,
        "dir": sim_dir,
        "prefix": prefix,
        "suffix": suffix,
        "data_type": data_type,
        "routing_error": routing_error,
        "data_groupby": inline_vars.get(
            "data_groupby", sim_entry.data_groupby or getattr(profile_var, "data_groupby", None) or "Year"
        ),
        "compute": compute_expr,
        "prefix_fallback": None if is_routing_prefix(prefix) or routing_error else prefix_fallback,
    }


def build_runner_config(cfg: OpenBenchConfig) -> RunnerConfig:
    """Build runner-facing config from OpenBenchConfig."""
    from openbench.config.loader import ConfigError
    from openbench.config.resolver import derive_target_resolution_context
    from openbench.data.registry.manager import get_registry

    basename = str(cfg.project.name)
    if not is_simple_project_name(basename):
        raise ConfigError("project.name must be a simple directory name, not a path.")
    for label in cfg.simulation:
        _assert_path_safe_label(label, "simulation label")
    for source_name in _iter_reference_source_names(cfg):
        _assert_path_safe_label(source_name, "reference source")

    try:
        registry = get_registry()
    except Exception as exc:  # pragma: no cover - keep config conversion usable without registry
        logger.debug("Could not load registry while deriving runner target resolution: %s", exc)
        registry = None

    target_ctx = derive_target_resolution_context(cfg, registry)
    available_cores = effective_cpu_count(os.cpu_count() or 1)
    start_year, end_year = evaluation_years(cfg.project)

    general = {
        "basename": basename,
        "basedir": cfg.project.output_dir,
        "syear": start_year,
        "eyear": end_year,
        "min_year": cfg.project.min_year_threshold,
        "min_lat": cfg.project.lat_range[0],
        "max_lat": cfg.project.lat_range[1],
        "min_lon": cfg.project.lon_range[0],
        "max_lon": cfg.project.lon_range[1],
        "basin_mask": cfg.project.basin_mask,
        "streamflow_max_hii": cfg.project.streamflow_max_hii,
        "cama_allocation_mode": cfg.project.cama_allocation_mode,
        "num_cores": min(available_cores, cfg.project.num_cores or available_cores),
        "auto_num_cores": not cfg.project.num_cores,
        "evaluation": True,
        "comparison": cfg.comparison.enabled,
        "statistics": cfg.statistics.enabled,
        "debug_mode": cfg.project.debug_mode,
        "only_drawing": cfg.project.only_drawing,
        "IGBP_groupby": cfg.project.IGBP_groupby,
        "PFT_groupby": cfg.project.PFT_groupby,
        "Climate_zone_groupby": cfg.project.climate_zone_groupby,
        "unified_mask": cfg.project.unified_mask,
        "time_alignment": cfg.project.time_alignment,
        "regrid_backend": cfg.project.regrid_backend,
        "generate_report": cfg.project.generate_report,
        "standalone_report": cfg.project.standalone_report,
        "station_plots": cfg.project.station_plots,
        "weight": cfg.project.weight or "area",
        "compare_tim_res": target_ctx.tim_res or "Month",
        "compare_tzone": cfg.project.timezone or 0,
        "compare_grid_res": target_ctx.grid_res if target_ctx.grid_res is not None else 0.5,
    }
    if cfg.project.date_range is not None:
        general["date_range"] = list(cfg.project.date_range)
    if cfg.project.forecast_threshold is not None:
        general["forecast_threshold"] = cfg.project.forecast_threshold
    if cfg.project.fss_window is not None:
        general["fss_window"] = cfg.project.fss_window

    evaluation_items = {var: True for var in cfg.evaluation.variables}

    if cfg.metrics is not None:
        metrics_dict = {m: True for m in cfg.metrics}
    else:
        metrics_dict = {"bias": True, "RMSE": True, "correlation": True}

    if cfg.scores is not None:
        scores_dict = {s: True for s in cfg.scores}
    else:
        scores_dict = {"Overall_Score": True}

    if cfg.comparison.items:
        comparisons_dict = {c: True for c in cfg.comparison.items}
    else:
        comparisons_dict = {"Taylor_Diagram": True, "HeatMap": True}

    if cfg.statistics.items:
        statistics_dict = {s: True for s in cfg.statistics.items}
    else:
        statistics_dict = {}

    return RunnerConfig(
        basename=general["basename"],
        basedir=general["basedir"],
        evaluation_items=evaluation_items,
        metrics=list(metrics_dict.keys()),
        scores=list(scores_dict.keys()),
        comparisons=list(comparisons_dict.keys()),
        statistics=list(statistics_dict.keys()),
        general=general,
    )


_COMPARISON_ONLY_CONTEXT: ContextVar[bool] = ContextVar("openbench_comparison_only", default=False)


@contextmanager
def comparison_only_binding_context(enabled: bool):
    """Propagate comparison_only into build_runner_bindings(cfg) without altering its signature."""
    token = _COMPARISON_ONLY_CONTEXT.set(bool(enabled))
    try:
        yield
    finally:
        _COMPARISON_ONLY_CONTEXT.reset(token)


def _restore_mpas_comparison_variables(cfg: OpenBenchConfig, sim_nml: dict) -> None:
    """Map unprepared MPAS hist_cama_ outflw bindings to f_discharge in comparison_only mode."""
    for sim_label, sim_entry in (getattr(cfg, "simulation", None) or {}).items():
        if not getattr(sim_entry, "mpas", None):
            continue
        streams = getattr(sim_entry, "streams", None) or {}
        variables = getattr(sim_entry, "variables", None) or {}
        for var_name, section in sim_nml.items():
            if var_name == "general" or not isinstance(section, dict):
                continue
            key = f"{sim_label}_varname"
            value = section.get(key)
            if not isinstance(value, str) or value.casefold() != "outflw":
                continue
            binding = variables.get(var_name) or {}
            stream = binding.get("stream", "")
            if str(stream).casefold() == "riverlake" or (
                not stream
                and get_mapping_key_case_insensitive(streams, "riverlake") is not None
                and var_name == "Streamflow"
            ):
                section[key] = "f_discharge"


def build_runner_bindings(cfg: OpenBenchConfig) -> RunnerBindings:
    """Build the runner-facing config plus legacy-shaped bindings still needed downstream."""
    runner_cfg = build_runner_config(cfg)
    main_nl, ref_nml, sim_nml = build_legacy_namelists(cfg)
    fig_nml = build_fig_nml()
    return RunnerBindings(
        runner_cfg=runner_cfg,
        namelists=LegacyNamelists(
            main=main_nl,
            reference=ref_nml,
            simulation=sim_nml,
        ),
        figures=LegacyFigureConfig(raw=fig_nml),
    )


def to_legacy_config(cfg: OpenBenchConfig) -> dict[str, Any]:
    """Convert OpenBenchConfig to the legacy dict format."""
    runner_cfg = build_runner_config(cfg)

    return {
        "general": runner_cfg.general,
        "evaluation_items": runner_cfg.evaluation_items,
        "metrics": {m: True for m in runner_cfg.metrics},
        "scores": {s: True for s in runner_cfg.scores},
        "comparisons": {c: True for c in runner_cfg.comparisons},
        "statistics": {s: True for s in runner_cfg.statistics},
    }


def build_fig_nml() -> dict[str, Any]:
    """Build the figure namelist from bundled figure config files.

    Reads all figure config YAML files from the package's data/fignml/ directory
    and organizes them into the structure expected by the evaluation code:
        fig_nml["make_geo_plot_index"] = {...}   (validation configs, flattened)
        fig_nml["Comparison"]["Taylor_Diagram"] = {...}
        fig_nml["Statistic"]["Basic"] = {...}

    Returns:
        Processed fig_nml dict.
    """
    from importlib.resources import files
    from pathlib import Path

    import yaml

    # Use Traversable objects directly so this works when OpenBench is
    # imported from a zipped wheel on PYTHONPATH. Converting these to
    # pathlib.Path would point inside the zip and make .exists()/open()
    # fail even though the resource is present.
    fignml_dir = files("openbench.data.fignml")
    figlib_path = fignml_dir / "figlib.yaml"

    if not figlib_path.is_file():
        logger.warning("figlib.yaml not found at %s, visualization will be skipped", figlib_path)
        return {}

    with figlib_path.open("r", encoding="utf-8") as f:
        figlib = yaml.safe_load(f)

    fig_nml: dict[str, Any] = {}

    for key, rel_path in figlib.get("validation_nml", {}).items():
        config_name = key.replace("_source", "")
        filename = Path(rel_path).name
        config_path = fignml_dir / filename
        if config_path.is_file():
            with config_path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            fig_nml[config_name] = data.get("general", data)
        else:
            logger.debug("Figure config not found: %s", config_path)

    comparison = {}
    for key, rel_path in figlib.get("comparison_nml", {}).items():
        config_name = key.replace("_source", "")
        filename = Path(rel_path).name
        config_path = fignml_dir / filename
        if config_path.is_file():
            with config_path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            comparison[config_name] = data.get("general", data)
    fig_nml["Comparison"] = comparison

    statistic = {}
    for key, rel_path in figlib.get("statistic_nml", {}).items():
        config_name = key.replace("_source", "")
        filename = Path(rel_path).name
        config_path = fignml_dir / filename
        if config_path.is_file():
            with config_path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            statistic[config_name] = data.get("general", data)
    fig_nml["Statistic"] = statistic

    # Every map-capable figure receives the common map defaults. A setting in
    # an individual figure YAML wins because it is merged last.
    map_features = fig_nml.get("map_features", {})
    if map_features:
        for name, options in list(fig_nml.items()):
            if name != "map_features" and isinstance(options, dict):
                fig_nml[name] = {**map_features, **options}
        fig_nml["Comparison"] = {name: {**map_features, **options} for name, options in comparison.items()}
        fig_nml["Statistic"] = {name: {**map_features, **options} for name, options in statistic.items()}

    # Keep raw registry sections for legacy figure-updater compatibility
    fig_nml["validation_nml"] = figlib.get("validation_nml", {})
    fig_nml["comparison_nml"] = figlib.get("comparison_nml", {})
    fig_nml["statistic_nml"] = figlib.get("statistic_nml", {})

    return fig_nml


def _restore_drawing_variables(
    main_nl: dict,
    ref_nml: dict,
    sim_nml: dict,
    *,
    prepared_aliases: dict[tuple[str, str, str], set[str]] | None = None,
) -> None:
    """Reuse resolved names without consulting raw inputs in drawing-only mode."""
    from pathlib import Path

    general = main_nl["general"]
    output = Path(general["basedir"]) / general["basename"]
    manifest_path = output / "run_manifest.json"
    saved = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["schema_version"] != 1:
                raise ValueError("unsupported schema version")
            saved = manifest["resolved_runtime"]["namelists"]
            if not isinstance(saved, dict) or any(
                not isinstance(sections, dict) or any(not isinstance(section, dict) for section in sections.values())
                for sections in saved.values()
            ):
                raise ValueError("namelists must contain source-section objects")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Cannot restore drawing variables from {manifest_path}: {exc}") from exc

    for role, nml in (("reference", ref_nml), ("simulation", sim_nml)):
        short_role = "ref" if role == "reference" else "sim"
        for item, section in nml.items():
            if item == "general":
                continue
            for key in list(section):
                if not key.endswith("_varname"):
                    continue
                source = key.removesuffix("_varname")
                primary = section[key]
                fallbacks = section.get(f"{source}_fallbacks", [])
                candidates = [primary, *(fb["varname"] for fb in fallbacks)]
                extra = (prepared_aliases or {}).get((role, item, source), set())
                candidates.extend(sorted(extra))
                previous = saved.get(role, {}).get(item, {})
                actual = previous.get(key)
                if actual is not None:
                    for field in ("model", "data_type", "syear", "eyear"):
                        field_key = f"{source}_{field}"
                        if field_key in previous and section.get(field_key) != previous[field_key]:
                            raise ValueError(
                                f"Saved {field} for {item}/{source} differs from the current configuration"
                            )
                    if not isinstance(actual, str) or actual.casefold() not in {n.casefold() for n in candidates}:
                        raise ValueError(
                            f"Saved variable for {item}/{source} is incompatible with the current mapping: {actual!r}"
                        )
                    for field in ("varname", "varunit", "convert"):
                        field_key = f"{source}_{field}"
                        section.pop(field_key, None)
                        if field_key in previous:
                            section[field_key] = previous[field_key]
                    continue

                if not fallbacks:
                    continue
                # Old runs may lack a manifest; accept only unambiguous, task-local cache names.
                matches = []
                for name in candidates:
                    stem = f"{item}_{short_role}_{source}_{name}"
                    stems = [stem]
                    if role == "reference":
                        stems.extend(
                            f"{item}_ref_{source}_sim_{sim_key.removesuffix('_varname')}_{name}"
                            for sim_key in sim_nml.get(item, {})
                            if sim_key.endswith("_varname")
                        )
                    paths = [output / "data" / f"{value}.nc" for value in stems]
                    for method in ("Standard_Deviation", "Mann_Kendall_Trend_Test"):
                        paths.extend(output / "comparisons" / method / f"{method}_{value}.nc" for value in stems)
                    for method in ("mean", "min", "max", "sum", "median"):
                        paths.extend(output / "comparisons" / method / f"{value}_{method}.nc" for value in stems)
                    if any(path.is_file() for path in paths):
                        matches.append(name)
                if len(matches) > 1:
                    raise ValueError(f"Ambiguous cached variables for {item}/{source}: {matches}")
                if matches:
                    section[key] = matches[0]
                    for fb in fallbacks:
                        if fb["varname"] == matches[0]:
                            section[f"{source}_varunit"] = (
                                section.get(f"{source}_varunit", "")
                                if fb.get("convert")
                                else (fb.get("varunit") or section.get(f"{source}_varunit", ""))
                            )
                            section.pop(f"{source}_convert", None)
                            if fb.get("convert"):
                                section[f"{source}_convert"] = fb["convert"]
                            break


def build_legacy_namelists(cfg: OpenBenchConfig, *, comparison_only: bool = False) -> tuple[dict, dict, dict]:
    """Build legacy ref_nml, sim_nml, and main_nl from new config.

    Uses the registry to resolve reference dataset variable mappings
    and model profiles to resolve simulation variable mappings.

    Returns:
        (main_nl, ref_nml, sim_nml) tuple of legacy-format dicts.
    """
    from openbench.config.zenodo import zenodo_version
    from openbench.data.registry.manager import get_registry, warn_unresolved_path

    registry = get_registry()
    field_cache = {}
    legacy = to_legacy_config(cfg)
    start_year, end_year = legacy["general"]["syear"], legacy["general"]["eyear"]

    # --- main_nl: general settings + evaluation_items ---
    main_nl = {
        "general": legacy["general"],
        "evaluation_items": legacy["evaluation_items"],
        "metrics": legacy["metrics"],
        "scores": legacy["scores"],
        "comparisons": legacy["comparisons"],
        "statistics": legacy["statistics"],
    }

    # --- ref_nml ---
    from openbench.config.resolver import resolve_all_references

    ref_general: dict[str, Any] = {}
    ref_sections: dict[str, dict[str, Any]] = {}

    # strict mode: unresolved references raise ConfigError here
    resolved_refs = resolve_all_references(cfg, registry, strict=cfg.project.strict_reference)

    # Track which variables have already had a section initialized so we
    # can append additional refs from the same variable without overwriting.
    # When a variable has multiple resolved refs, ref_general[<var>_ref_source]
    # becomes a list; sections accumulate per-source keys.
    _ref_source_lists: dict[str, list[str]] = {}
    _ref_original_lists: dict[str, list[str]] = {}

    for r in resolved_refs:
        var_name = r.var_name

        if r.status == "not_found" and not r.source_name:
            logger.warning("No reference source configured for variable %s, skipping", var_name)
            continue

        resolved_name = r.resolved_name
        if resolved_name:
            _assert_path_safe_label(resolved_name, "resolved reference source")
        # Accumulate ref source names per variable (str when single, list when multi)
        _ref_source_lists.setdefault(var_name, []).append(resolved_name)
        if resolved_name != r.source_name:
            _ref_original_lists.setdefault(var_name, []).append(r.source_name)
        section: dict[str, Any] = ref_sections.get(var_name, {})
        prefix = resolved_name
        section[f"{prefix}_time_position"] = reference_time_position(cfg, r)

        if r.status == "ok":
            source_override = _source_override(cfg, r.source_name) or _source_override(cfg, resolved_name)
            ref_ds, var_map = _effective_reference_metadata(cfg, r, source_override)
            data_root, ref_dir = reference_data_dir(cfg, ref_ds, var_map, source_override)
            if not data_root:
                logger.warning(
                    "No data_root or root_dir for reference %s variable %s. "
                    "Set reference.data_root in config or register with --root-dir.",
                    resolved_name,
                    var_name,
                )

            corrected_wse_from = getattr(ref_ds, "_corrected_wse_from", None)
            # A station file's available fallback can differ from its neighbors.
            inspect_dir = (
                None if cfg.project.only_drawing or (corrected_wse_from and ref_ds.data_type == "stn") else ref_dir
            )
            ref_varname, ref_varunit, ref_convert = _resolve_varname(
                var_map,
                inspect_dir,
                prefix=var_map.prefix,
                suffix=var_map.suffix,
                field_cache=field_cache,
            )
            section[f"{prefix}_data_type"] = ref_ds.data_type
            section[f"{prefix}_varname"] = ref_varname
            section[f"{prefix}_varunit"] = ref_varunit
            if getattr(var_map, "compute", None):
                section[f"{prefix}_compute"] = var_map.compute
            if getattr(var_map, "accumulated", None):
                section[f"{prefix}_accumulated"] = var_map.accumulated
            ref_pressure_level = (
                source_override.get("pressure_level")
                if source_override and "pressure_level" in source_override
                else getattr(var_map, "pressure_level", None)
            )
            if ref_pressure_level is not None:
                section[f"{prefix}_pressure_level"] = float(ref_pressure_level)
            ref_filter_keys = (
                source_override.get("filter_by_keys")
                if source_override and "filter_by_keys" in source_override
                else getattr(var_map, "filter_by_keys", None)
            )
            if isinstance(ref_filter_keys, dict) and ref_filter_keys:
                section[f"{prefix}_filter_by_keys"] = dict(ref_filter_keys)
            if ref_convert:
                section[f"{prefix}_convert"] = ref_convert
                setattr(r, "convert_expr", ref_convert)
            fallback_dicts = _fallbacks_to_dicts(var_map)
            if fallback_dicts:
                section[f"{prefix}_fallbacks"] = fallback_dicts
            if getattr(var_map, "prefix_fallback", None):
                section[f"{prefix}_prefix_fallback"] = var_map.prefix_fallback
            section[f"{prefix}_data_groupby"] = ref_ds.data_groupby
            section[f"{prefix}_tim_res"] = ref_ds.tim_res
            section[f"{prefix}_grid_res"] = ref_ds.grid_res
            # Unregistered coverage falls back to the project window.
            ref_years = reference_years(ref_ds, var_map) or []
            section[f"{prefix}_syear"] = ref_years[0] if ref_years else start_year
            section[f"{prefix}_eyear"] = ref_years[1] if len(ref_years) > 1 else end_year
            version = zenodo_version(cfg, resolved_name, var_name)
            if version is not None:
                if len(version.dois) == 1:
                    section[f"{prefix}_zenodo_doi"] = version.dois[0]
                else:
                    section[f"{prefix}_zenodo_dois"] = list(version.dois)
            section[f"{prefix}_dir"] = ref_dir
            section[f"{prefix}_prefix"] = var_map.prefix
            section[f"{prefix}_suffix"] = var_map.suffix
            section[f"{prefix}_timezone"] = ref_ds.timezone

            if corrected_wse_from:
                section[f"{prefix}_corrected_wse_from"] = corrected_wse_from
            if getattr(var_map, "vertical_datum", None) is not None:
                section[f"{prefix}_vertical_datum"] = json.dumps(
                    _resolved_vertical_datum(var_map.vertical_datum, ref_ds.root_dir or data_root)
                )
            # Optional station-related fields
            if ref_ds.data_type == "stn" and getattr(ref_ds, "station_matching", None):
                # Cache and resume keys must track the matcher used by runtime_info.
                matching = asdict(ref_ds.station_matching)
                if matching["max_uparea"] == float("inf"):
                    matching.pop("max_uparea")  # Unbounded default is not a JSON number.
                section[f"{prefix}_station_matching"] = matching
            fulllist = var_map.fulllist or ref_ds.fulllist
            if fulllist:
                section[f"{prefix}_fulllist"] = _resolve_root_relative_path(fulllist, ref_ds.root_dir or data_root)
            if not cfg.project.only_drawing:
                warn_unresolved_path(ref_dir, f"{prefix}.root_dir")
                warn_unresolved_path(section.get(f"{prefix}_fulllist"), f"{prefix}.fulllist")
            if var_map.max_uparea is not None:
                section[f"{prefix}_max_uparea"] = var_map.max_uparea
            if var_map.min_uparea is not None:
                section[f"{prefix}_min_uparea"] = var_map.min_uparea
        else:
            if r.message:
                logger.warning("Reference resolution: %s", r.message)
            else:
                logger.warning(
                    "Reference %s not found; variable %s using minimal defaults.",
                    r.source_name,
                    var_name,
                )
            # Provide minimal defaults so processing doesn't crash on missing keys
            section[f"{prefix}_data_type"] = "grid"
            section[f"{prefix}_varname"] = var_name
            section[f"{prefix}_varunit"] = ""
            section[f"{prefix}_data_groupby"] = "Year"
            section[f"{prefix}_tim_res"] = "Month"
            section[f"{prefix}_grid_res"] = None
            section[f"{prefix}_syear"] = start_year
            section[f"{prefix}_eyear"] = end_year
            section[f"{prefix}_dir"] = cfg.reference.data_root or ""
            section[f"{prefix}_prefix"] = ""
            section[f"{prefix}_suffix"] = ""
            section[f"{prefix}_timezone"] = 0

        if cfg.evaluation.climatology:
            clim_path = get_mapping_value_case_insensitive(cfg.evaluation.climatology, var_name)
            if clim_path:
                section["climatology_file"] = os.path.abspath(str(clim_path))
        ref_sections[var_name] = section

    # Collapse single-source lists to plain strings; keep lists when multi-source.
    # Matches v2.x convention: evaluator wraps str -> [str] internally so either
    # form is acceptable, but storing single-string is more idiomatic for the
    # 99% case and easier on diff inspection.
    for var_name, names in _ref_source_lists.items():
        ref_general[f"{var_name}_ref_source"] = names[0] if len(names) == 1 else names
    for var_name, originals in _ref_original_lists.items():
        if originals:
            ref_general[f"{var_name}_ref_source_original"] = originals[0] if len(originals) == 1 else originals

    ref_nml = {"general": ref_general, **ref_sections}

    # --- sim_nml ---
    from openbench.config.reference_coverage import simulation_evaluation_years
    from openbench.data.routing import CAMA_MODELS
    from openbench.data.simulation_inputs import reference_targets

    targets = reference_targets(cfg, resolved_refs) if not cfg.project.only_drawing else None
    sim_general: dict[str, Any] = {}
    sim_sections: dict[str, dict[str, Any]] = {}

    comparison_only = bool(comparison_only or _COMPARISON_ONLY_CONTEXT.get())
    output_only = bool(cfg.project.only_drawing or comparison_only)
    prepared_aliases: dict[tuple[str, str, str], set[str]] = {}
    for var_name in cfg.evaluation.variables:
        sim_sources: list[str] = []
        native_years = None
        var_section: dict[str, Any] = {}

        for sim_label, sim_entry in cfg.simulation.items():
            model_name = sim_entry.model
            sim_sources.append(sim_label)

            model_profile = registry.get_model(model_name)

            # Determine variable mapping: inline overrides > model profile > fallback
            if native_years is None and not output_only and model_name.casefold() in CAMA_MODELS:
                native_years = simulation_evaluation_years(cfg, var_name, resolved_refs)
            layout = simulation_file_layout(
                sim_entry,
                model_profile,
                var_name,
                native_years=native_years or (),
                native_project=cfg.project,
                native_station=targets is not None and targets.stations.get(var_name) == "native",
                allocation=targets is not None and var_name in targets.allocations,
                inspect_files=not output_only,
                allow_partial=bool(getattr(cfg.project, "date_range", None)),
            )
            if layout["routing_error"] and not output_only:
                from openbench.config.loader import ConfigError

                raise ConfigError(f"{sim_label} / {var_name}: {layout['routing_error']}")
            inline_vars = layout["inline_vars"]
            profile_var = layout["profile_var"]
            if profile_var is not None:
                if "varname" in inline_vars:
                    # Inline override — no fallback resolution
                    varname = inline_vars["varname"]
                    varunit = inline_vars.get("varunit", profile_var.varunit)
                    convert_expr = inline_vars.get("convert", "")
                else:
                    # Resolve from profile with fallback chain
                    inspect_dir = None if cfg.project.only_drawing else layout["dir"]
                    varname, varunit, convert_expr = _resolve_varname(
                        profile_var,
                        inspect_dir,
                        prefix=layout["prefix"],
                        suffix=layout["suffix"],
                        field_cache=field_cache,
                    )
                    varunit = inline_vars.get("varunit", varunit)
                    convert_expr = inline_vars.get("convert", convert_expr)
            elif inline_vars:
                varname = inline_vars.get("varname", var_name)
                varunit = inline_vars.get("varunit", "")
                convert_expr = inline_vars.get("convert", "")
            else:
                logger.warning(
                    "No variable mapping for %s in model %s (label %s); using variable name as varname",
                    var_name,
                    model_name,
                    sim_label,
                )
                varname = var_name
                varunit = ""
                convert_expr = ""
            var_prefix = layout["prefix"]
            var_suffix = layout["suffix"]

            data_type = layout["data_type"]
            grid_res = layout["grid_res"]
            tim_res = layout["tim_res"] or "Month"
            sim_dir = layout["dir"]

            prefix = sim_label
            var_section[f"{prefix}_model"] = model_name
            if data_type == "grid" and (mesh_file := simulation_mesh_file(sim_entry)):
                var_section[f"{prefix}_mesh_file"] = mesh_file
            if inline_vars.get("station_mapping") and not cfg.project.only_drawing:
                try:
                    var_section[f"{prefix}_station_mapping"] = station_mapping_for_references(
                        cfg, resolved_refs, var_name, layout
                    )
                except ValueError as exc:
                    from openbench.config.loader import ConfigError

                    raise ConfigError(f"{sim_label} / {var_name}: {exc}") from exc
            for key in ("cama_format", "native_cells"):
                if inline_vars.get(key):
                    var_section[f"{prefix}_{key}"] = inline_vars[key]
            var_section[f"{prefix}_data_type"] = data_type
            if (
                output_only
                and getattr(sim_entry, "mpas", None)
                and str(layout.get("stream") or "").casefold() == "riverlake"
                and isinstance(varname, str)
                and varname.casefold() == "outflw"
            ):
                # prepare_entry() materializes MPAS hist_cama_ outflw as f_discharge.
                prepared_aliases.setdefault(("simulation", var_name, prefix), set()).add("f_discharge")
                if comparison_only and not cfg.project.only_drawing:
                    varname = "f_discharge"
            if output_only and getattr(sim_entry, "forecast", None):
                # forecast.prepare_entry() materializes prepared variables under the logical item name.
                prepared_aliases.setdefault(("simulation", var_name, prefix), set()).add(var_name)
                if comparison_only and not cfg.project.only_drawing:
                    varname = var_name
            var_section[f"{prefix}_varname"] = varname
            var_section[f"{prefix}_varunit"] = varunit
            if convert_expr:
                var_section[f"{prefix}_convert"] = convert_expr
            var_section[f"{prefix}_data_groupby"] = layout["data_groupby"]
            var_section[f"{prefix}_tim_res"] = tim_res
            var_section[f"{prefix}_time_position"] = layout["time_position"]
            var_section[f"{prefix}_grid_res"] = grid_res
            var_section[f"{prefix}_syear"] = start_year
            var_section[f"{prefix}_eyear"] = end_year
            var_section[f"{prefix}_dir"] = sim_dir
            var_section[f"{prefix}_prefix"] = var_prefix
            var_section[f"{prefix}_suffix"] = var_suffix

            datum = inline_vars.get("vertical_datum", getattr(profile_var, "vertical_datum", None))
            if datum is not None:
                var_section[f"{prefix}_vertical_datum"] = json.dumps(
                    _resolved_vertical_datum(datum, sim_entry.root_dir)
                )
            # Pass inline/profile compute and fallbacks through to runtime.
            compute_expr = layout["compute"]
            if compute_expr:
                var_section[f"{prefix}_compute"] = compute_expr
            if layout.get("stream"):
                var_section[f"{prefix}_stream"] = layout["stream"]
            if "accumulated" in inline_vars:
                accumulated = inline_vars["accumulated"] or "none"
            elif profile_var is not None:
                accumulated = getattr(profile_var, "accumulated", None)
            else:
                accumulated = None
            if accumulated:
                var_section[f"{prefix}_accumulated"] = accumulated
            sim_pressure_level = (
                inline_vars.get("pressure_level")
                if "pressure_level" in inline_vars
                else getattr(profile_var, "pressure_level", None)
            )
            if sim_pressure_level is not None:
                var_section[f"{prefix}_pressure_level"] = float(sim_pressure_level)
            sim_filter_keys = (
                inline_vars.get("filter_by_keys")
                if "filter_by_keys" in inline_vars
                else getattr(profile_var, "filter_by_keys", None)
            )
            if isinstance(sim_filter_keys, dict) and sim_filter_keys:
                var_section[f"{prefix}_filter_by_keys"] = dict(sim_filter_keys)

            fallback_dicts = inline_vars.get("fallbacks")
            if fallback_dicts is None and profile_var is not None:
                fallback_dicts = _fallbacks_to_dicts(profile_var)
            if fallback_dicts:
                var_section[f"{prefix}_fallbacks"] = fallback_dicts

            pf = layout["prefix_fallback"]
            if pf:
                var_section[f"{prefix}_prefix_fallback"] = pf
            var_section[f"{prefix}_timezone"] = inline_vars.get("timezone", 0)

            # Optional station-related fields: inline config > entry-level > model profile
            if str(data_type).lower() == "stn" and (layout["fulllist"] or "fulllist" in inline_vars):
                var_section[f"{prefix}_fulllist"] = layout["fulllist"]
            if "max_uparea" in inline_vars:
                var_section[f"{prefix}_max_uparea"] = inline_vars["max_uparea"]
            if "min_uparea" in inline_vars:
                var_section[f"{prefix}_min_uparea"] = inline_vars["min_uparea"]

        sim_general[f"{var_name}_sim_source"] = sim_sources
        sim_sections[var_name] = var_section

    sim_nml = {"general": sim_general, **sim_sections}

    if comparison_only and not cfg.project.only_drawing:
        _restore_mpas_comparison_variables(cfg, sim_nml)
    if cfg.project.only_drawing:
        _restore_drawing_variables(main_nl, ref_nml, sim_nml, prepared_aliases=prepared_aliases)

    return main_nl, ref_nml, sim_nml
