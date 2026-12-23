"""Year windows shared by reference preflight and download planning."""

from __future__ import annotations

import csv
from typing import Any

from openbench.config.adapter import _resolve_root_relative_path, effective_reference_layout, simulation_file_layout
from openbench.data.registry.schema import reference_years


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


def simulation_probe_years(cfg, variable, resolved_refs, *, resolve_layout=effective_reference_layout):
    """Grid-only preprocessing reads project years; station pairs read overlaps."""
    required = set()
    references = [ref for ref in resolved_refs if ref.var_name == variable and ref.status == "ok"]
    if not references:
        return probe_years(cfg.project.years, None)
    for resolved in references:
        ref, mapping, root, _directory = resolve_layout(cfg, resolved)
        if str(getattr(ref, "data_type", "grid")).lower() != "stn":
            return probe_years(cfg.project.years, None)
        span = station_year_span(
            getattr(mapping, "fulllist", None) or getattr(ref, "fulllist", None),
            root,
            reference_years(ref, mapping),
            side="ref",
        )
        required.update(probe_years(cfg.project.years, span))
    return sorted(required)


def required_reference_years(cfg, registry, variable, ref_ds, var_map) -> list[int]:
    """Match the years reference file checks require for the resolved binding."""
    project_years = cfg.project.years
    available_years = reference_years(ref_ds, var_map)
    station_years = set()
    for entry in cfg.simulation.values():
        profile = registry.get_model(entry.model) if hasattr(registry, "get_model") else None
        layout = simulation_file_layout(entry, profile, variable, inspect_files=False)
        if str(layout["data_type"]).lower() != "stn":
            break
        span = station_year_span(layout["fulllist"], None, project_years, side="sim")
        station_years.update(probe_years(project_years, span))
    else:
        if cfg.simulation:
            return sorted(station_years.intersection(probe_years(project_years, available_years)))

    if getattr(cfg.project, "time_alignment", "intersection") == "strict":
        available_years = None
    return probe_years(project_years, available_years)
