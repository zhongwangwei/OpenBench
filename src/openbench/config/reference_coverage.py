"""Year windows shared by reference preflight and download planning."""

from __future__ import annotations

import csv
from typing import Any

from openbench.config.adapter import _resolve_root_relative_path, effective_reference_layout, simulation_file_layout
from openbench.config.schema import evaluation_years
from openbench.data.registry.schema import reference_years
from openbench.data.time_position import source_years, timezone_shift


def probe_years(project_years: list[int], data_years: Any) -> list[int]:
    """Check every required year, clipped when runtime uses an intersection."""
    start, end = project_years[0], project_years[1]
    if isinstance(data_years, list) and len(data_years) >= 2:
        start, end = max(start, data_years[0]), min(end, data_years[1])
    return list(range(start, end + 1)) if start <= end else []


def station_year_span(fulllist, root, default, *, side):
    """Use the station list's coverage when it narrows catalog/project years."""
    if not fulllist:
        return default
    try:
        starts, ends = [], []
        with open(_resolve_root_relative_path(fulllist, root), newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                fields = {key.casefold(): value for key, value in row.items() if key is not None}
                try:
                    start = next(fields[key] for key in (f"{side}_syear", "syear", "use_syear") if key in fields)
                    end = next(fields[key] for key in (f"{side}_eyear", "eyear", "use_eyear") if key in fields)
                    start, end = int(float(start)), int(float(end))
                except (StopIteration, TypeError, ValueError, OverflowError):
                    continue
                if start <= end:
                    starts.append(start)
                    ends.append(end)
        return [min(starts), max(ends)] if starts else default
    except (OSError, csv.Error, UnicodeError):
        return default  # The existing fulllist check reports unreadable paths.


def simulation_evaluation_years(cfg, variable, resolved_refs, *, resolve_layout=effective_reference_layout):
    """Grid-only preprocessing reads project years; station pairs read overlaps."""
    project_years = evaluation_years(cfg.project)
    required = set()
    references = [ref for ref in resolved_refs if ref.var_name == variable and ref.status == "ok"]
    if not references:
        return probe_years(project_years, None)
    for resolved in references:
        ref, mapping, root, _directory = resolve_layout(cfg, resolved)
        if str(getattr(ref, "data_type", "grid")).lower() != "stn":
            return probe_years(project_years, None)
        span = station_year_span(
            getattr(mapping, "fulllist", None) or getattr(ref, "fulllist", None),
            root,
            reference_years(ref, mapping),
            side="ref",
        )
        required.update(probe_years(project_years, span))
    return sorted(required)


def _file_years(project, years, tim_res, position, zone):
    """Yearly processing opens the project file first, then borrows shifted samples."""
    shift = timezone_shift(tim_res, position, zone, getattr(project, "timezone", None))
    if not shift:
        return list(years)
    required = set(years)
    window = getattr(project, "date_range", None)
    neighbour = -1 if shift > 0 else 1
    for year in years:
        # Only the outer edge of each continuous run can add another calendar year.
        if year + neighbour not in required:
            required.update(source_years(year, year, window, shift))
    return sorted(required)


def simulation_file_years(project, years, layout):
    return _file_years(
        project, years, layout["tim_res"], layout["time_position"], layout["inline_vars"].get("timezone")
    )


def simulation_probe_years(cfg, variable, resolved_refs, *, resolve_layout=effective_reference_layout, layout=None):
    """Plan one simulation layout, or the union if no particular source was specified."""
    years = simulation_evaluation_years(cfg, variable, resolved_refs, resolve_layout=resolve_layout)
    if layout is not None:
        return simulation_file_years(cfg.project, years, layout)
    from openbench.data.registry.manager import get_registry

    registry = get_registry()
    required = set(years)
    for entry in cfg.simulation.values():
        profile = registry.get_model(entry.model)
        layout = simulation_file_layout(entry, profile, variable, inspect_files=False)
        required.update(simulation_file_years(cfg.project, years, layout))
    return sorted(required)


def required_reference_years(cfg, registry, variable, ref_ds, var_map) -> list[int]:
    """Match the years reference file checks require for the resolved binding."""
    project_years = evaluation_years(cfg.project)
    available_years = reference_years(ref_ds, var_map)
    station_years = set()
    station_only = bool(cfg.simulation)
    for entry in cfg.simulation.values():
        profile = registry.get_model(entry.model) if hasattr(registry, "get_model") else None
        layout = simulation_file_layout(entry, profile, variable, inspect_files=False)
        if str(layout["data_type"]).lower() != "stn":
            station_only = False
            break
        span = station_year_span(layout["fulllist"], None, project_years, side="sim")
        station_years.update(probe_years(project_years, span))
    if not station_only and getattr(cfg.project, "time_alignment", "intersection") == "strict":
        available_years = None
    years = probe_years(project_years, available_years)
    if station_only:
        years = sorted(station_years.intersection(years))
    position = getattr(var_map, "time_position", None) or getattr(ref_ds, "time_position", None)
    required = _file_years(
        cfg.project, years, getattr(ref_ds, "tim_res", None), position, getattr(ref_ds, "timezone", None)
    )
    # A shifted sample can be borrowed only from within the binding's coverage.
    if available_years and len(available_years) >= 2:
        return [year for year in required if available_years[0] <= year <= available_years[1]]
    return required
