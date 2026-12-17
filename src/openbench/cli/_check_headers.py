"""Metadata-only probes shared by the time, field and unit checks."""

from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from openbench.util._nc_paths import open_nc_header


@dataclass(frozen=True)
class Header:
    units: dict[str, str]
    years: tuple[int, int] | None
    timed: frozenset[str] = frozenset()
    endpoints: tuple = ()
    fields: tuple[str, ...] = ()
    time_encoding: str | None = None


def _read_header(path: str, mode: str) -> Header | None:
    import netCDF4

    from openbench.cli._check_time import time_years
    from openbench.data.time_coverage import time_encoding

    try:
        with open_nc_header(netCDF4.Dataset, path, "r") as nc:
            units = {
                name.lower(): str(getattr(field, "units", "") or getattr(field, "unit", "") or "")
                for name, field in nc.variables.items()
            }
            timed = frozenset(name for name, field in nc.variables.items() if "time" in field.dimensions)
            endpoints: list = []
            axis = nc.variables.get("time")
            raw_units = str(getattr(axis, "units", ""))
            cf_time = "since" in raw_units.lower().split()
            years = time_years(nc, deep=mode == "deep", endpoints=endpoints if mode == "quick" or cf_time else None)
            encoding = None
            if axis is not None and axis.dimensions == ("time",):
                encoding = time_encoding(
                    raw_units,
                    getattr(axis, "calendar", "standard"),
                    axis.dtype,
                    decoded=cf_time,
                )
            return Header(units, years, timed, tuple(endpoints), tuple(nc.variables), encoding)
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


def _time_axis_key(path):
    """Compare only ambiguous Year files, including interior timestamps, in bounded memory."""
    import netCDF4
    import numpy as np

    try:
        with open_nc_header(netCDF4.Dataset, path, "r") as dataset:
            axis = dataset.variables.get("time")
            if axis is None:
                # xarray aligns dimensions without coordinates by position.
                dimension = dataset.dimensions.get("time")
                return ("unlabelled", len(dimension)) if dimension is not None else ("static",)
            if axis.ndim != 1 or not axis.size:
                return None
            units = str(getattr(axis, "units", ""))
            calendar = str(getattr(axis, "calendar", "standard"))
            cf_time = "since" in units.lower().split()
            epoch = "microseconds since 1970-01-01"
            digest = hashlib.sha256()
            for start in range(0, axis.size, 65536):
                block = axis[start : start + 65536]
                if np.ma.is_masked(block) or not np.isfinite(block).all():
                    return None
                if cf_time:
                    # Compare decoded instants, independent of the CF unit and reference date.
                    dates = netCDF4.num2date(block, units=units, calendar=calendar)
                    calendar = dates[0].calendar  # cftime canonicalizes aliases such as gregorian.
                    block = netCDF4.date2num(dates, units=epoch, calendar=calendar)
                digest.update(np.asarray(block, dtype="i8" if cf_time else "f8").tobytes())
            return (epoch if cf_time else units, calendar, digest.digest())
    except (OSError, RuntimeError, ValueError, TypeError, OverflowError):
        return None


def _missing_year_fields(selected, names_by_file):
    """A complementary field can coexist with the target, but cannot fill a gap in time."""
    for files in selected.values():
        missing = [path for path in files if path in names_by_file and not names_by_file[path]]
        if not missing:
            continue
        available = [path for path in files if names_by_file.get(path)]
        if not available:
            yield from missing
            continue
        covered = {_time_axis_key(path) for path in available}
        for path in missing:
            key = _time_axis_key(path)
            if key is None or (key != ("static",) and key not in covered):
                yield path


def _compute_time_issue(paths, headers, required, years, mode):
    """Only split operands need a second pass over their coordinates in deep mode."""
    from openbench.data.compute import ComputeIntegrityError
    from openbench.data.time_coverage import ComputeTimeCoverage

    if len(paths) < 2 or not required:
        return None
    coverage = ComputeTimeCoverage(required, years)
    for path in paths:
        try:
            header = headers[path]
            coverage.check_encoding(header.time_encoding, earliest=min(header.endpoints, default=None))
        except ComputeIntegrityError as exc:
            return f"{exc} (file {path})"
    targets = {key.lower() for key in required}
    groups = [{name for name in headers[path].timed if name.lower() in targets} for path in paths]
    if all(names == groups[0] for names in groups):
        return None
    import netCDF4
    import xarray as xr

    for path in paths:
        header = headers[path]
        try:
            if not header.timed or mode == "quick":
                index = xr.IndexVariable("time", list(header.endpoints)).to_index() if header.endpoints else None
                if header.time_encoding and index is None:
                    return f"cannot check compute time coordinate in {path}"
                coverage.add(header.fields, header.timed, index)
                continue
            with open_nc_header(netCDF4.Dataset, path) as nc:
                time = nc.variables.get("time")
                if time is None or time.ndim != 1:
                    coverage.add(header.fields, header.timed, None)
                    continue
                units = str(getattr(time, "units", ""))
                for start in range(0, time.size, 65536):
                    raw = time[start : start + 65536]
                    if "since" in units.lower().split():
                        raw = xr.coding.times.decode_cf_datetime(raw, units, getattr(time, "calendar", "standard"))
                    index = xr.IndexVariable("time", raw).to_index()
                    coverage.add(header.fields, header.timed, index)
        except (OSError, RuntimeError, TypeError, ValueError, OverflowError, IndexError) as exc:
            return f"cannot check compute time coordinate in {path}: {exc}"
    return coverage.mismatch(bounds_only=mode == "quick")


def check_fields(
    kind,
    data_dir,
    grouping,
    selected,
    *,
    mode,
    compute,
    dependencies,
    fallback_order,
    standard,
    units,
    pending,
    years=None,
):
    """Check whole-year input unions or per-file inputs according to preprocessing."""
    from openbench.data.compute import compute_inputs_known, compute_required_inputs
    from openbench.data.file_lookup import variable_names
    from openbench.data.unit import file_unit_differs

    per_file = str(grouping).strip().lower() not in {"single", "year"}
    if mode is None and not compute:
        return [], []
    if mode is None and not per_file:
        # Runtime preflight only samples multi-file compute bindings. The
        # preprocess callback validates every selected axis before merging.
        required = compute_required_inputs(compute)[0]
        if not required:
            return [], []
        groups = [(year, paths) for year, paths in selected.items() if len(paths) > 1]
        for year, paths in sample_paths(groups):
            sample = sample_paths([path for path in paths if path not in pending])
            if len(sample) < 2:
                continue
            probes = {path: read_header(path, "quick") for path in sample}
            if None in probes.values():
                continue
            issue = _compute_time_issue(sample, probes, required, [year] if year is not None else years, "quick")
            if issue:
                return [], [f"{kind} {year or 'Single'} in {data_dir}: {issue} in the sample. Use --deep to verify."]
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
    headers = {}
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
        if compute and not per_file:
            headers[path] = header
        names_by_file[path] = relevant.intersection(header.units)
        # A computed result's unit cannot be compared with its operands.
        target = next((name for name in targets if name in header.units), None)
        if not target or target in inputs or (compute and inputs and inputs <= header.units.keys()):
            continue
        actual, declared = header.units[target], units.get(target)
        if declared is None and target == standard.lower():
            declared = units.get(targets[0])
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
            if mode == "deep" and str(grouping).strip().lower() == "year":
                missing = [_display_path(p, data_dir) for p in _missing_year_fields(selected, names_by_file)]
            else:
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
        groups = []
        for year, paths in selected.items():
            if not paths or not all(path in names_by_file for path in paths):
                continue
            label = str(year or "Single")
            fields = set().union(*(names_by_file[path] for path in paths))
            groups.append((label, fields))
            if required <= fields:
                issue = _compute_time_issue(paths, headers, required_names, [year] if year is not None else years, mode)
                if issue:
                    message = f"{kind} {label} in {data_dir}: {issue}"
                    if mode == "deep":
                        errors.append(message)
                    else:
                        warnings.append(f"{message} in the sample. Use --deep to verify.")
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
