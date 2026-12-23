"""Resolve variable targets before I/O and choose source access for each evaluation pair."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Literal


def needs_preparation(entry):
    """Ordinary NetCDF and directly readable binaries use simulation_file_layout."""
    return bool(getattr(entry, "mpas", None) or getattr(entry, "forecast", None))


@dataclass(frozen=True)
class ReferenceTargets:
    stations: dict[str, str]
    allocations: set[str]


def reference_targets(cfg, references) -> ReferenceTargets:
    """Plan all targets in one pass without searching reference directories."""
    from openbench.config.resolver import reference_data_type
    from openbench.data.routing import is_station_matched_item

    stations, grids, allocations = set(), set(), set()
    for ref in references:
        status = getattr(ref, "status", "ok")
        source = getattr(ref, "source_name", "")
        if status == "not_found" and not source:
            continue
        # The adapter emits a grid placeholder for an unresolved named source.
        dataset = getattr(ref, "ref_ds", None)
        name = ref.var_name
        if status != "ok" or dataset is None:
            grids.add(name)
            continue
        if reference_data_type(cfg, dataset, source, getattr(ref, "resolved_name", source)) != "stn":
            grids.add(name)
            continue
        stations.add(name)
        matching = getattr(dataset, "station_matching", None)
        if is_station_matched_item(name) and getattr(matching, "method", None) == "cama_allocation":
            allocations.add(name)
    return ReferenceTargets({var: "mixed" if var in grids else "native" for var in stations}, allocations)


def station_variables(cfg, references):
    return reference_targets(cfg, references).stations


@dataclass(frozen=True)
class SourcePlan:
    """One side of one evaluation pair. Geometry is checked on the selected field."""

    action: Literal["station_series", "remap", "sample_grid", "sample_indexed_grid", "sample_cells", "sample_ids"]
    cama_format: str | None = None
    native_cells: str | None = None


def station_pair(ref_type, sim_type):
    return ref_type == "stn" or sim_type == "stn"


def source_plan(processor, params) -> SourcePlan:
    """Resolve access from the actual pair and the binding, independent of model name."""
    if "plan" in params:
        return params["plan"]
    role = params.get("datasource")
    sim = getattr(processor, "sim_data_type", "grid")
    ref = getattr(processor, "ref_data_type", "grid")
    if params.get("data_type", sim if role == "sim" else ref) == "stn":
        return SourcePlan("station_series")
    if not station_pair(ref, sim):
        return SourcePlan("remap")
    if role == "sim":
        source = getattr(processor, "sim_source", "")
        fmt = getattr(processor, f"{source}_cama_format", None)
        cells = getattr(processor, f"{source}_native_cells", None)
        if getattr(processor, "native_station_ids", None):
            if fmt or cells:
                raise ValueError("Native ID matching requires a direct NetCDF field")
            return SourcePlan("sample_ids")
        if cells and (fmt or cells not in ("native", "mixed") or params.get("data_groupby") != "year"):
            raise ValueError(f"Invalid or conflicting native cell layout for {source}")
        if fmt:
            return SourcePlan("sample_indexed_grid", cama_format=fmt)
        # Legacy prefixes are hints only. The reader verifies the file header.
        if params.get("data_groupby") == "year" and (
            cells or params.get("prefix") in ("native_diag_", "native_history_", "mixed_diag_", "mixed_history_")
        ):
            return SourcePlan("sample_cells", native_cells=cells)
    return SourcePlan("sample_grid")


def native_input_plans(cfg, references=None, *, targets=None):
    """Bind only requested variables. No source data or cache is opened here."""
    entries = {
        label: entry for label, entry in (getattr(cfg, "simulation", None) or {}).items() if needs_preparation(entry)
    }
    if not entries:
        return {}
    from openbench.data.mpas import prepare_entry

    if targets is None and references is None:
        from openbench.config.resolver import resolve_all_references
        from openbench.data.registry.manager import get_registry

        references = resolve_all_references(cfg, get_registry())
    if targets is None:
        targets = reference_targets(cfg, references)
    plans = {}
    for label, entry in entries.items():
        if getattr(entry, "forecast", None):
            from openbench.data.forecast import prepare_entry as prepare_forecast_entry

            plans[label] = partial(
                prepare_forecast_entry,
                entry,
                cfg.project,
                cfg.evaluation.variables,
                label=label,
                station_vars=targets.stations,
                allocation_vars=targets.allocations,
            )
        else:
            plans[label] = partial(
                prepare_entry,
                entry,
                cfg.project,
                cfg.evaluation.variables,
                station_vars=targets.stations,
                allocation_vars=targets.allocations,
            )
    return plans


def prepare_simulations(cfg, *, force=False):
    """Leave original entries available for rescans, retries and output-only runs."""
    plans = native_input_plans(cfg)
    if not plans:
        return cfg
    cases = dict(cfg.simulation)
    for label, prepare in plans.items():
        cases[label] = prepare(mode="run", force=force or cfg.project.force)
    return replace(cfg, simulation=cases)
