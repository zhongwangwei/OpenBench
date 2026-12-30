"""Unified reference resolution — single source of truth.

All entry points (check, adapter, GUI) call these functions instead of
implementing their own resolution logic. This eliminates the "check passes
but runtime binds differently" class of bugs.

Two modes:
  - strict (strict_reference=True):  unresolved references are hard errors.
  - lenient (default):               unresolved references produce warnings
                                      and fall back to minimal defaults.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence, TypeVar

from openbench.config.provenance import PROVENANCE_FIELDS
from openbench.config.schema import OpenBenchConfig, evaluation_years
from openbench.data.registry.schema import ReferenceDataset, VariableMapping
from openbench.util.names import (
    canonical_variable_name,
    get_mapping_key_case_insensitive,
)

logger = logging.getLogger(__name__)


@dataclass
class ResolvedReference:
    """Result of resolving a reference for one variable."""

    var_name: str
    source_name: str  # user-specified name (may be base name)
    resolved_name: str  # actual registry entry name after auto-resolve
    ref_ds: Optional[ReferenceDataset]
    var_map: Optional[VariableMapping]
    status: str  # "ok", "not_found", "no_variable", "ambiguous"
    provenance: str = ""  # "registry" = from registry, "fallback" = minimal defaults
    message: str = ""  # human-readable explanation


@dataclass
class TargetResolutionContext:
    """Effective target resolution used for reference auto-resolution."""

    tim_res: Optional[str]
    grid_res: Optional[float]
    source: str
    message: str = ""


def resolve_time_position(variable_override, source_override, variable_profile, source_profile) -> str:
    """Explicit auto resets an inherited rule. Missing labels inherit from the next scope."""
    return (
        variable_override.get("time_position")
        or source_override
        or getattr(variable_profile, "time_position", None)
        or getattr(source_profile, "time_position", None)
        or "auto"
    )


_Resolution = TypeVar("_Resolution")


def _consistent_value(values: Sequence[_Resolution | None]) -> _Resolution | None:
    """Return the shared non-None value if all populated values agree."""
    populated = [v for v in values if v is not None]
    if not populated:
        return None
    first = populated[0]
    if all(v == first for v in populated[1:]):
        return first
    return None


def _has_conflicting_values(values: Sequence[object]) -> bool:
    populated = [v for v in values if v is not None]
    return bool(populated) and _consistent_value(values) is None


def _model_profile_for_entry(entry, registry) -> Any | None:
    if registry is None or not hasattr(registry, "get_model"):
        return None
    return registry.get_model(entry.model)


def _effective_entry_resolution(
    entry, registry, var_name: str | None, *, years=None, inspect_files: bool = True, allow_partial: bool = False
) -> tuple[str | None, float | None]:
    model_profile = _model_profile_for_entry(entry, registry)
    if var_name:
        from openbench.config.adapter import simulation_file_layout

        layout = simulation_file_layout(
            entry, model_profile, var_name, year_window=years, inspect_files=inspect_files, allow_partial=allow_partial
        )
        return layout["tim_res"], layout["grid_res"]
    return (
        entry.tim_res or getattr(model_profile, "tim_res", None),
        entry.grid_res if entry.grid_res is not None else getattr(model_profile, "grid_res", None),
    )


def reference_data_type(cfg, dataset, source, resolved):
    """Apply the same type override as the adapter without resolving any paths."""
    from openbench.config.adapter import _source_override

    if cfg is not None and getattr(cfg.reference, "overrides", None):
        override = _source_override(cfg, source) or _source_override(cfg, resolved)
        if "data_type" in override:
            return override["data_type"]
    return getattr(dataset, "data_type", None)


def _station_targets_only(cfg, registry, variables):
    from openbench.data.registry.manager import _canonical_variable_overlays

    if not hasattr(registry, "get_reference"):
        return False
    sources = _canonical_variable_overlays(cfg.reference.sources)
    for variable in variables:
        selected = sources.get(canonical_variable_name(variable)) if variable else None
        if not selected:
            return False
        for name in [selected] if isinstance(selected, str) else selected:
            # Without resolution hints only explicit registry matches can qualify.
            dataset = registry.get_reference(name)
            if dataset is None or reference_data_type(cfg, dataset, name, getattr(dataset, "name", name)) != "stn":
                return False
            mappings = _canonical_variable_overlays(getattr(dataset, "variables", None))
            if get_mapping_key_case_insensitive(mappings, canonical_variable_name(variable)) is None:
                return False
    return True


def derive_target_resolution_context(
    cfg: OpenBenchConfig,
    registry=None,
    var_name: str | None = None,
) -> TargetResolutionContext:
    """Derive the effective target resolution for reference auto-resolve.

    Priority:
      1. User-specified comparison resolution
      2. Shared effective simulation resolution if all simulations agree
         (inline variable override > simulation entry > model profile)
      3. Otherwise: raise a configuration error because the target is ambiguous
    """
    proj_tim_res = cfg.project.tim_res
    proj_grid_res = cfg.project.grid_res
    if proj_tim_res is not None and proj_grid_res is not None:
        return TargetResolutionContext(tim_res=proj_tim_res, grid_res=proj_grid_res, source="project")
    sim_entries = list(cfg.simulation.values())

    if var_name is not None:
        context_vars: list[str | None] = [var_name]
    elif registry is not None:
        context_vars = list(cfg.evaluation.variables) or [None]
    else:
        context_vars = [None]

    sim_tim_values: list[str | None] = []
    sim_grid_values: list[float | None] = []
    inspect_files = not bool(getattr(cfg.project, "only_drawing", False))
    years = evaluation_years(cfg.project)
    for entry in sim_entries:
        for context_var in context_vars:
            tim_res, grid_res = _effective_entry_resolution(
                entry,
                registry,
                context_var,
                years=years,
                inspect_files=inspect_files,
                allow_partial=bool(getattr(cfg.project, "date_range", None)),
            )
            sim_tim_values.append(tim_res)
            sim_grid_values.append(grid_res)

    sim_tim_res = _consistent_value(sim_tim_values)
    sim_grid_res = _consistent_value(sim_grid_values)

    target_tim_res = proj_tim_res if proj_tim_res is not None else sim_tim_res
    target_grid_res = proj_grid_res if proj_grid_res is not None else sim_grid_res

    conflicting_tim = proj_tim_res is None and _has_conflicting_values(sim_tim_values)
    conflicting_grid = proj_grid_res is None and _has_conflicting_values(sim_grid_values)

    # Each station comparison samples its own simulation grid.
    if conflicting_grid and _station_targets_only(cfg, registry, context_vars):
        conflicting_grid = False

    if conflicting_tim or conflicting_grid:
        from openbench.config import ConfigError

        subject = f" for variable '{var_name}'" if var_name else ""
        details = []
        if conflicting_tim:
            details.append(f"simulation tim_res values differ{subject}; set project.tim_res explicitly")
        if conflicting_grid:
            details.append(f"simulation grid_res values differ{subject}; set project.grid_res explicitly")
        raise ConfigError("Reference resolution is ambiguous across simulations: " + "; ".join(details))

    source = "project" if proj_tim_res is not None or proj_grid_res is not None else "simulation"
    return TargetResolutionContext(
        tim_res=target_tim_res,
        grid_res=target_grid_res,
        source=source,
    )


def resolve_reference(
    var_name: str,
    source_name: str,
    registry,
    target_tim_res: Optional[str] = None,
    target_grid_res: Optional[float] = None,
) -> ResolvedReference:
    """Resolve a single variable's reference binding.

    This is the ONE place that decides: given a user-specified source name
    and simulation context, what ReferenceDataset and VariableMapping to use.
    """
    variable_context = (
        {"var_name": var_name} if getattr(registry, "supports_variable_grid_resolution", False) is True else {}
    )
    ref_ds = registry.get_reference(
        source_name, sim_tim_res=target_tim_res, sim_grid_res=target_grid_res, **variable_context
    )

    if ref_ds is None:
        variants = registry.get_resolution_variants(source_name)
        if variants:
            if len(variants) == 1:
                ref_ds = next(iter(variants.values()))
            else:
                variant_names = [v.name for v in variants.values()]
                return ResolvedReference(
                    var_name=var_name,
                    source_name=source_name,
                    resolved_name=source_name,
                    ref_ds=None,
                    var_map=None,
                    status="ambiguous",
                    provenance="",
                    message=f"'{source_name}' has multiple resolutions: {variant_names}. "
                    f"Specify one explicitly or provide simulation context for auto-resolve.",
                )
        else:
            return ResolvedReference(
                var_name=var_name,
                source_name=source_name,
                resolved_name=source_name,
                ref_ds=None,
                var_map=None,
                status="not_found",
                provenance="",
                message=f"'{source_name}' not found in registry.",
            )

    resolved_name = ref_ds.name
    resolve_reason = getattr(registry, "last_resolve_reason", "") or ""
    if resolved_name != source_name:
        logger.info(
            "Reference auto-resolved: %s → %s (tim_res=%s, grid_res=%s) — %s",
            source_name,
            resolved_name,
            target_tim_res,
            target_grid_res,
            resolve_reason,
        )

    var_map = None
    if hasattr(ref_ds, "variables"):
        from openbench.data.registry.manager import _canonical_variable_overlays

        variables = _canonical_variable_overlays(ref_ds.variables)
        var_key = get_mapping_key_case_insensitive(variables, canonical_variable_name(var_name))
        var_map = variables.get(var_key) if var_key is not None else None
    if var_map is None:
        available = list(ref_ds.variables.keys())[:10] if hasattr(ref_ds, "variables") else []
        return ResolvedReference(
            var_name=var_name,
            source_name=source_name,
            resolved_name=resolved_name,
            ref_ds=ref_ds,
            var_map=None,
            status="no_variable",
            provenance="registry",
            message=f"Variable '{var_name}' not in {resolved_name}. Available: {available}",
        )

    if isinstance(ref_ds, ReferenceDataset) and isinstance(var_map, VariableMapping) and var_map.grid_res is not None:
        ref_ds = replace(ref_ds, grid_res=var_map.grid_res)

    # Warn if key metadata fields are from low-confidence sources
    ds_prov = getattr(ref_ds, "_provenance", None)
    if ds_prov is None and hasattr(ref_ds, "__dict__"):
        # _provenance may be stored as a plain dict attribute from YAML loading
        ds_prov = ref_ds.__dict__.get("_provenance")
    prov_warnings = _check_provenance_confidence(resolved_name, ds_prov)

    # Combine auto-resolve reason and provenance warnings into message
    message_parts = []
    if resolve_reason:
        message_parts.append(resolve_reason)
    if prov_warnings:
        message_parts.extend(prov_warnings)

    return ResolvedReference(
        var_name=var_name,
        source_name=source_name,
        resolved_name=resolved_name,
        ref_ds=ref_ds,
        var_map=var_map,
        status="ok",
        provenance="registry",
        message="; ".join(message_parts) if message_parts else "",
    )


# ---------------------------------------------------------------------------
# Provenance confidence tiers
# ---------------------------------------------------------------------------
#
# Each source has a confidence level that determines downstream behaviour:
#   HIGH:   profile, existing, nc  — authoritative, no warnings
#   MEDIUM: scan                   — usable but inferred from directory structure
#   LOW:    default                — fallback only, strict mode treats as error
#
# Fields checked: match the CLI preflight strict-reference contract.

PROVENANCE_HIGH = frozenset({"profile", "existing", "nc"})
PROVENANCE_MEDIUM = frozenset({"scan"})
PROVENANCE_LOW = frozenset({"default"})

# Fields whose provenance matters for binding correctness


def _check_provenance_confidence(resolved_name: str, ds_prov: dict | None) -> list[str]:
    """Check provenance of key fields and return warning messages.

    Returns a list of human-readable warning strings (empty if all high-confidence).
    """
    if not isinstance(ds_prov, dict):
        return []

    warnings = []
    for fld in PROVENANCE_FIELDS:
        source = ds_prov.get(fld)
        if not source:
            continue
        if source in PROVENANCE_LOW:
            warnings.append(f"{fld}: unconfirmed default (register a profile to confirm)")
            logger.debug(
                "Reference %s: %s=%s from '%s' (low confidence)",
                resolved_name,
                fld,
                source,
                source,
            )
        elif source in PROVENANCE_MEDIUM:
            logger.debug(
                "Reference %s: %s inferred from directory structure (medium confidence)",
                resolved_name,
                fld,
            )
    return warnings


def _strict_provenance_errors(resolved_name: str, ds_prov: dict | None) -> list[str]:
    """Return strict-mode errors for low-confidence provenance fields."""
    warnings = _check_provenance_confidence(resolved_name, ds_prov)
    return [f"{resolved_name}: {warning}" for warning in warnings if "unconfirmed default" in warning]


def resolve_all_references(
    cfg: OpenBenchConfig,
    registry,
    strict: Optional[bool] = None,
) -> list[ResolvedReference]:
    """Resolve all reference bindings for a config.

    Args:
        cfg: The configuration.
        registry: RegistryManager instance.
        strict: If True, unresolved references raise ConfigError.
                If None, reads from cfg.project.strict_reference.
    """
    if strict is None:
        strict = getattr(cfg.project, "strict_reference", False)

    from openbench.config import ConfigError
    from openbench.data.registry.manager import _canonical_variable_overlays

    # Derive the target once with registry-backed model profiles. Exact
    # reference names still need a coherent comparison context because the
    # runner uses the same target resolution for downstream processing.
    base_ctx = derive_target_resolution_context(cfg, registry)

    results = []
    errors = []
    ctx_cache: dict[str, TargetResolutionContext] = {}
    reference_sources = _canonical_variable_overlays(cfg.reference.sources)

    for var_name in cfg.evaluation.variables:
        source_value = reference_sources.get(canonical_variable_name(var_name))
        if not source_value:
            r = ResolvedReference(
                var_name=var_name,
                source_name="",
                resolved_name="",
                ref_ds=None,
                var_map=None,
                status="not_found",
                provenance="",
                message=f"No reference source configured for variable '{var_name}'.",
            )
            results.append(r)
            if strict:
                errors.append(r.message)
            continue

        # Normalize to list — single string and list both produce one or more
        # ResolvedReference entries (one per source). v2.x compatibility.
        if isinstance(source_value, str):
            source_names = [source_value]
        else:
            source_names = list(source_value)
        seen_sources: set[str] = set()
        for source_name in source_names:
            ctx: TargetResolutionContext | None = base_ctx
            variants = registry.get_resolution_variants(source_name)
            if variants:
                try:
                    if var_name not in ctx_cache:
                        ctx_cache[var_name] = derive_target_resolution_context(cfg, registry, var_name=var_name)
                    ctx = ctx_cache[var_name]
                except ConfigError:
                    if strict:
                        raise
                    ctx = None
            r = resolve_reference(
                var_name,
                source_name,
                registry,
                target_tim_res=ctx.tim_res if ctx else None,
                target_grid_res=ctx.grid_res if ctx else None,
            )

            norm_source = (r.resolved_name or source_name).casefold()
            if norm_source in seen_sources:
                message = f"Variable '{var_name}' contains duplicate reference source '{source_name}'."
                if strict:
                    errors.append(message)
                    continue
                raise ConfigError(message)
            seen_sources.add(norm_source)

            # In strict mode, non-ok results are hard errors
            if strict and r.status != "ok":
                errors.append(r.message)
            elif strict and r.status == "ok":
                ds_prov = getattr(r.ref_ds, "_provenance", None)
                if ds_prov is None and hasattr(r.ref_ds, "__dict__"):
                    ds_prov = r.ref_ds.__dict__.get("_provenance")
                errors.extend(_strict_provenance_errors(r.resolved_name, ds_prov))

            results.append(r)

    if errors:
        from openbench.config import ConfigError

        msg = "Reference resolution errors (strict_reference=true):\n" + "\n".join(f"  - {e}" for e in errors)
        raise ConfigError(msg)

    return results
