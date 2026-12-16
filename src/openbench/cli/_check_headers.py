"""Metadata-only probes shared by the time, field and unit checks."""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable


@dataclass(frozen=True)
class Header:
    units: dict[str, str]
    years: tuple[int, int] | None


def _read_header(path: str, mode: str) -> Header | None:
    import netCDF4

    from openbench.cli._check_time import time_years

    try:
        with netCDF4.Dataset(path, "r") as nc:
            units = {
                name.lower(): str(getattr(field, "units", "") or getattr(field, "unit", "") or "")
                for name, field in nc.variables.items()
            }
            return Header(units, time_years(nc, deep=mode == "deep"))
    except (OSError, RuntimeError, ValueError, TypeError, OverflowError):
        return None


_reader: ContextVar[Callable[[str, str], Header | None]] = ContextVar("check_header_reader", default=_read_header)


@contextmanager
def header_cache():
    """Share closed-file metadata only for the lifetime of one command."""
    token = _reader.set(lru_cache(maxsize=1024)(_read_header))
    try:
        yield
    finally:
        _reader.reset(token)


def read_header(path: str, mode: str) -> Header | None:
    return _reader.get()(path, mode)


def sample_paths(paths: list) -> list:
    """A deterministic sample including both ends of a sorted listing."""
    if len(paths) <= 3:
        return paths
    return [paths[0], paths[len(paths) // 2], paths[-1]]


def declared_units(mapping, inline=None) -> dict[str, str]:
    """Expected units by native field, before any fallback conversion."""
    inline = inline or {}
    primary = inline.get("varname", getattr(mapping, "varname", ""))
    unit = inline.get("varunit", getattr(mapping, "varunit", ""))
    names = [primary] if isinstance(primary, str) else primary or ()
    units = {name.lower(): unit for name in names if name}
    for fallback in [*(inline.get("fallbacks") or ()), *(getattr(mapping, "fallbacks", None) or ())]:
        fields = fallback if isinstance(fallback, dict) else vars(fallback)
        if name := fields.get("varname"):
            units.setdefault(name.lower(), fields.get("varunit") or ("" if fields.get("convert") else unit))
    return units


def _display_path(path: str, data_dir: str) -> str:
    try:
        return os.path.relpath(path, data_dir)
    except ValueError:  # Windows paths on different drives have no relative form.
        return str(path)


def check_fields(
    kind, data_dir, grouping, selected, *, mode, compute, dependencies, fallback_order, standard, units, pending
):
    """Check whole-year input unions or per-file inputs according to preprocessing."""
    from openbench.data.compute import compute_inputs_known, compute_required_inputs
    from openbench.data.file_lookup import variable_names
    from openbench.data.unit import file_unit_differs

    per_file = str(grouping).strip().lower() not in {"single", "year"}
    if mode is None and not (compute and per_file):
        return [], []
    ordered = list(dict.fromkeys(path for files in selected.values() for path in files if path not in pending))
    if mode is None:
        # Preserve the run-time preflight's first/last check.
        ordered = list(dict.fromkeys(ordered[:1] + ordered[-1:]))
    elif mode == "quick" and not dependencies:
        ordered = sample_paths(ordered)

    errors: list[str] = []
    warnings: list[str] = []
    names_by_file = {}
    targets = list(dict.fromkeys(name.lower() for name in fallback_order if name))
    inputs = {name.lower() for name in dependencies}
    relevant = inputs.union(targets)
    seen_units = set()
    unreadable = []
    for path in ordered:
        if mode is None:
            names = variable_names(path)
            if names is not None:
                names_by_file[path] = names
            continue

        header = read_header(path, mode)
        if header is None:
            unreadable.append(_display_path(path, data_dir))
            continue
        names_by_file[path] = relevant.intersection(header.units)
        # A computed result's unit cannot be compared with its operands.
        target = next((name for name in targets if name in header.units), None)
        if not target or target in inputs or (compute and inputs and inputs <= header.units.keys()):
            continue
        actual, declared = header.units[target], units.get(target)
        key = (actual, declared)
        if actual and declared and key not in seen_units:
            seen_units.add(key)
            if file_unit_differs(actual, declared, standard):
                warnings.append(f"{kind} {path}: {target} units '{actual}' differ from varunit '{declared}'")

    if unreadable:
        message = f"{kind} could not read NetCDF headers in {data_dir}: {_examples(unreadable)}"
        (errors if mode == "deep" else warnings).append(message)

    if not compute:
        if targets:
            missing = [_display_path(p, data_dir) for p, fields in names_by_file.items() if not fields]
            if missing:
                message = f"{kind} expected one of {', '.join(targets)} in {data_dir}: {_examples(missing)}"
                (errors if mode == "deep" else warnings).append(message)
        return errors, warnings

    required_names, sum_groups = compute_required_inputs(compute)
    required = {name.lower() for name in required_names}
    sums = [{name.lower() for name in group} for group in sum_groups]
    failures = []
    if per_file:
        groups = ((_display_path(path, data_dir), fields) for path, fields in names_by_file.items())
    else:
        # Multiple files in a yearly or single binding may supply complementary fields.
        groups = (
            (str(year or "Single"), set().union(*(names_by_file[path] for path in paths)))
            for year, paths in selected.items()
            if paths and all(path in names_by_file for path in paths)
        )
    for label, fields in groups:
        missing_names = required - fields
        target = next((name for name in targets if name in fields), None)
        partial = any(group & fields and not group <= fields for group in sums)
        if missing_names and (partial or not (compute_inputs_known(compute) and target and target not in inputs)):
            failures.append(f"{label}: missing {', '.join(sorted(missing_names))}")
    if failures:
        if per_file:
            errors.append(
                f"{kind} {grouping} compute runs on each file before combining time; "
                f"inputs in separate files cannot satisfy it ({_examples(failures)})"
            )
        else:
            message = f"{kind} compute inputs missing in {data_dir} ({_examples(failures)})"
            (errors if mode == "deep" else warnings).append(message)
    return errors, warnings


def _examples(messages: list[str]) -> str:
    details = "; ".join(messages[:3])
    if len(messages) > 3:
        details += f"; and {len(messages) - 3} more files"
    return details
