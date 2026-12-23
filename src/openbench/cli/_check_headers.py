"""Metadata-only probes shared by the time, field and unit checks."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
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
    bounds: tuple = ()
    cell_methods: dict[str, str] = field(default_factory=dict)
    allocation_error: str | None = None
    coordinate_error: str | None = None
    grid_key: bytes | None = None
    diagnostic_years: tuple[int, int] | None = None
    diagnostic_error: str | None = None
    mesh_locations: dict[str, str] = field(default_factory=dict)
    edge_issues: dict[str, str] = field(default_factory=dict)


def _wrf_dates(nc, *, sample=False):
    if "Time" not in nc.dimensions or "south_north" not in nc.dimensions:
        return None
    from openbench.data.wrf import read_wrf_time

    count = len(nc.dimensions["Time"])
    dates = read_wrf_time(nc, [0, count - 1] if sample and count > 1 else None)
    if dates is None and "Time" not in nc.variables:
        raise ValueError("WRF requires Times or CF XTIME")
    return dates


def _wrf_grid(nc, deep):
    """Compare native mass coordinates one time plane at a time, retaining only a digest."""
    import numpy as np

    lat, lon = nc.variables.get("XLAT"), nc.variables.get("XLONG")
    if lat is None and lon is None:
        from openbench.data.wrf import is_cwrf, lambert_parameters

        if is_cwrf(nc.variables):
            params = lambert_parameters(nc)
            return hashlib.sha256(repr(params).encode()).digest() if deep else None
    if lat is None or lon is None:
        raise ValueError("WRF requires both XLAT and XLONG")
    plane = ("south_north", "west_east")
    if lat.dimensions != lon.dimensions or lat.dimensions not in (plane, ("Time", *plane)):
        raise ValueError("WRF XLAT and XLONG must share the mass grid")
    if not deep:
        return None
    key = None
    for i in range(lat.shape[0] if lat.ndim == 3 else 1):
        digest = hashlib.sha256()
        for var, limit in ((lat, 90), (lon, 360)):
            values = var[i] if var.ndim == 3 else var[:]
            if np.ma.is_masked(values) or not np.isfinite(values).all() or (np.abs(values) > limit).any():
                raise ValueError(f"Invalid WRF {var.name} coordinates")
            digest.update(np.asarray(values.shape, dtype="i8").tobytes())
            values = np.asarray(values, dtype="f8")
            values[values == 0] = 0  # Signed zero does not move a cell.
            digest.update(values.tobytes())
        if key is not None and digest.digest() != key:
            raise ValueError("WRF moving grids are unsupported")
        key = digest.digest()
    return key


def _cell_grid(nc, deep, locations, edge_issues):
    import numpy as np

    from openbench.data.coordinates import (
        MESH_BOUNDARY,
        MESH_IDS,
        cell_degrees,
        cell_validity,
        check_mesh_location,
        edge_scalar_issue,
        mesh_location,
        mesh_pairs,
    )

    pairs = mesh_pairs(nc.variables)
    if not pairs:
        return None
    digest = hashlib.sha256()
    for axis, pair in sorted(pairs.items()):
        location = mesh_location(axis)
        assert location is not None
        digest.update(location.encode())
        for key, direction, limit in [(pair[0], "north", 90), (pair[1], "east", 360)]:
            var = nc.variables[key]
            # Quick checks validate units without reading a coordinate vector.
            values = cell_degrees(var.name, var[:] if deep else np.array([]), getattr(var, "units", ""), direction)
            if np.ma.is_masked(values) or not np.all(np.abs(values) <= limit):
                raise ValueError(f"Invalid {location} coordinates in {var.name}")
            digest.update(np.asarray(values, dtype="f8").tobytes())
        mask = nc.variables.get("valid")
        if deep and mask is not None and mask.dimensions == axis:
            digest.update(b"valid")
            digest.update(cell_validity(mask[:]).tobytes())
        boundary = nc.variables.get(MESH_BOUNDARY.get(location, ""))
        if deep and boundary is not None and boundary.dimensions == axis:
            digest.update(boundary.name.encode())
            digest.update(np.ma.filled(boundary[:] == 0, False).tobytes())
        for key in MESH_IDS[location]:
            ids = nc.variables.get(key)
            if deep and ids is not None and ids.dimensions == axis:
                digest.update(key.encode())
                values = np.asarray(ids[:])
                digest.update((values.astype("U") if values.dtype.hasobject else values).tobytes())
        for name, var in nc.variables.items():
            if axis[0] in var.dimensions:
                locations[name.lower()] = location
                if location == "edge" and (issue := edge_scalar_issue(var, axis[0])):
                    edge_issues[name.lower()] = issue
                if "location" in var.ncattrs():
                    check_mesh_location(axis, var.location)
    return digest.digest() if deep else None


def _read_header(path: str, mode: str, allocation=None) -> Header | None:
    import netCDF4

    from openbench.cli._check_time import time_years
    from openbench.data.time_coverage import endpoint_bounds, time_encoding

    try:
        with open_nc_header(netCDF4.Dataset, path, "r") as nc:
            units = {
                name.lower(): str(getattr(field, "units", "") or getattr(field, "unit", "") or "")
                for name, field in nc.variables.items()
            }
            coordinate_error = grid_key = dates = None
            locations: dict[str, str] = {}
            edge_issues: dict[str, str] = {}
            diagnostic_years = diagnostic_error = None
            by_id = allocation is not None and isinstance(allocation[0], tuple)
            try:
                dates = _wrf_dates(nc, sample=mode == "quick")
                if dates is not None:
                    grid_key = _wrf_grid(nc, mode == "deep")
                    if "DT_DIAG_AVG" in nc.variables:
                        from openbench.data.wrf import diagnostic_durations, diagnostic_starts

                        try:
                            lengths = diagnostic_durations(nc, sample=mode == "quick")
                            if lengths is not None:
                                valid = lengths > 0
                                if not valid.all():
                                    sel_dates = dates[[0, -1]] if mode == "quick" and len(dates) > 1 else dates
                                    sel_dates = sel_dates[valid]
                                    sel_lengths = lengths[valid]
                                    import pandas as pd

                                    starts = sel_dates - pd.to_timedelta(sel_lengths, unit="s")
                                else:
                                    starts = diagnostic_starts(nc, dates, sample=mode == "quick")
                                diagnostic_years = (starts.min().year, starts.max().year)
                        except (ValueError, OverflowError) as exc:
                            diagnostic_error = str(exc)
                # ID assignments are resolved afresh in each file and allow cell reordering.
                elif not by_id:
                    grid_key = _cell_grid(nc, mode == "deep", locations, edge_issues)
            except (ValueError, IndexError) as exc:
                coordinate_error = str(exc)
            clock = "Time" if dates is not None else "time"
            timed = frozenset(name for name, field in nc.variables.items() if clock in field.dimensions)
            endpoints: list = []
            axis = nc.variables.get("time")
            raw_units = str(getattr(axis, "units", ""))
            cf_time = "since" in raw_units.lower().split()
            if dates is not None:
                endpoints = [stamp.astype("datetime64[us]").item() for stamp in (dates.min(), dates.max())]
                years = (endpoints[0].year, endpoints[1].year)
                encoding = time_encoding("", "standard", dates.dtype, decoded=True)
            else:
                years = time_years(nc, deep=mode == "deep", endpoints=endpoints if mode == "quick" or cf_time else None)
                encoding = None
            if dates is None and axis is not None and axis.dimensions == ("time",):
                encoding = time_encoding(
                    raw_units,
                    getattr(axis, "calendar", "standard"),
                    axis.dtype,
                    decoded=cf_time,
                )
            bounds = endpoint_bounds(nc, axis, endpoints) if dates is None and years and len(endpoints) == 2 else ()
            methods = {
                name.lower(): str(var.cell_methods)
                for name, var in nc.variables.items()
                if "cell_methods" in var.ncattrs()
            }
            allocation_error = None
            if by_id:
                from openbench.data.coordinates import native_field_dims
                from openbench.data.native_ids import outlet_indices, target_indices
                from openbench.util.names import get_mapping_key_case_insensitive

                (id_var, ids), requested = allocation
                try:
                    name = get_mapping_key_case_insensitive(nc.variables, requested)
                    if name is None:
                        raise ValueError(f"missing mapped field {requested}")
                    if id_var is None:
                        outlet_indices(nc, name, ids)
                    else:
                        target_indices(nc.variables, native_field_dims(nc.variables, name), id_var, ids)
                        timed = timed.union((name,))
                except ValueError as exc:
                    allocation_error = f"{path}: {exc}"
            elif allocation:
                from openbench.data.routing import validate_allocation_grid, validate_allocation_product

                resolution, targets = allocation
                fields = {name.lower(): v for name, v in nc.variables.items()}
                native = next((fields[name] for name in targets if name in fields), None)
                if native is not None:
                    try:
                        validate_allocation_product(getattr(nc, "id", None), path)
                        validate_allocation_grid(nc.variables, native.dimensions, path, resolution)
                    except ValueError as exc:
                        allocation_error = str(exc)
            return Header(
                units,
                years,
                timed,
                tuple(endpoints),
                tuple(nc.variables),
                encoding,
                bounds,
                methods,
                allocation_error,
                coordinate_error,
                grid_key,
                diagnostic_years,
                diagnostic_error,
                locations,
                edge_issues,
            )
    except (OSError, RuntimeError, ValueError, TypeError, OverflowError):
        return None


_reader: ContextVar[Callable[..., Header | None]] = ContextVar("check_header_reader", default=_read_header)


@contextmanager
def header_cache():
    """Share probes in one command and reuse file-local quick previews across commands."""
    from openbench.data._station_match_cache import file_stamp

    @lru_cache(maxsize=1024)
    def cached(path, mode, allocation, stamp):
        if mode != "quick" or allocation is not None:
            return _read_header(path, mode, allocation)
        from openbench.data._preview_cache import cached_preview

        def probe():
            header = _read_header(path, mode)
            return vars(header) if header is not None else None

        data = cached_preview(path, stamp, "check", probe)
        return Header(**data) if data is not None else None

    def read(path, mode, allocation=None):
        try:
            stamp = file_stamp(path)
        except OSError:
            return None
        return cached(path, mode, allocation, stamp)

    token = _reader.set(read)
    try:
        yield
    finally:
        _reader.reset(token)


def read_header(path: str, mode: str, *, allocation=None) -> Header | None:
    if allocation is not None:
        return _reader.get()(path, mode, allocation)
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
    if inline.get("accumulated", getattr(mapping, "accumulated", None)) == "run" and unit == "mm hr-1":
        # The file stores water depth. The hourly rate exists only after differencing.
        unit = "mm"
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
            dates = _wrf_dates(dataset)
            if dates is not None:
                return (
                    "microseconds since 1970-01-01",
                    "standard",
                    hashlib.sha256(dates.astype("datetime64[us]").tobytes()).digest(),
                )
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
                dates = _wrf_dates(nc)
                if dates is not None:
                    coverage.add(header.fields, header.timed, xr.IndexVariable("time", dates).to_index())
                    continue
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
    time_position="auto",
    tim_res=None,
    model=None,
    allocation_res=None,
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
        multi_file_groups = [(year, paths) for year, paths in selected.items() if len(paths) > 1]
        for year, paths in sample_paths(multi_file_groups):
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
    extra_problems = []
    if mode is None:
        # Preserve the run-time preflight's first/last check.
        ordered = list(dict.fromkeys(ordered[:1] + ordered[-1:]))
    elif mode == "quick" and not dependencies:
        from openbench.data._nc_integrity import file_problems

        sampled = sample_paths(ordered)
        extra_problems = file_problems((path for path in ordered if path not in sampled), sample=True, root=data_dir)
        ordered = sampled

    errors: list[str] = []
    warnings: list[str] = []
    names_by_file = {}
    headers = {}
    targets = list(dict.fromkeys(name.lower() for name in fallback_order if name))
    inputs = {name.lower() for name in dependencies}
    relevant = inputs.union(targets)
    seen_units = set()
    unreadable = extra_problems
    grid_key = None
    checked_time = False
    locations: dict[str, str] = {}
    for path in ordered:
        if mode is None:
            names = variable_names(path)
            if names is not None:
                names_by_file[path] = names
            continue

        if allocation_res is not None:
            requested = fallback_order[0] if isinstance(allocation_res, tuple) else tuple(targets)
            header = read_header(path, mode, allocation=(allocation_res, requested))
            if header and header.allocation_error:
                errors.append(f"{kind}: {header.allocation_error}")
        else:
            header = read_header(path, mode)
        if header is None:
            from openbench.data._nc_integrity import file_problem

            reason = file_problem(path) or "unreadable NetCDF"
            unreadable.append(f"{_display_path(path, data_dir)} ({reason})")
            continue
        if header.coordinate_error:
            (errors if mode == "deep" else warnings).append(f"{kind} {path}: {header.coordinate_error}")
        if header.grid_key is not None:
            if grid_key is not None and grid_key != header.grid_key:
                errors.append(f"{kind} {path}: moving grids, reordered cells, nodes or edges, or changing masks or IDs")
            grid_key = header.grid_key
        if not checked_time and tim_res and years and header.years and str(grouping).lower() == "single":
            from openbench.cli._check_time import single_time_warning

            checked_time = True
            native = next((name for name in targets if name in header.units), "")
            try:
                warning = single_time_warning(
                    header,
                    path,
                    position=time_position,
                    tim_res=tim_res,
                    model=model,
                    item=standard,
                    native_name=native,
                    years=years,
                )
            except (ValueError, OverflowError) as exc:
                errors.append(f"{kind} {path}: {exc}")
            else:
                if warning:
                    warnings.append(f"{kind} {path}: {warning}")
        if compute:
            locations.update(header.mesh_locations)
            if not per_file:
                headers[path] = header
        names_by_file[path] = relevant.intersection(header.units)
        # A computed result's unit cannot be compared with its operands.
        target = next((name for name in targets if name in header.units), None)
        if target and not compute and target in header.edge_issues:
            (errors if mode == "deep" else warnings).append(f"{kind} {path}: {target}: {header.edge_issues[target]}")
        if target and not compute and str(model).casefold() in {"icon", "wrf", "cwrf"}:
            if time_position == "end" and header.diagnostic_error:
                from openbench.data.wrf import DIAGNOSTIC_MEANS

                if target.upper() in DIAGNOSTIC_MEANS:
                    errors.append(f"{kind} {path}: {header.diagnostic_error}")
            if not any(name.lower() == target for name in header.timed):
                errors.append(f"{kind} {path}: {target} has no time dimension")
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
    required_locations = {locations[name] for name in required if name in locations}
    if len(required_locations) > 1:
        from openbench.data.coordinates import mixed_location_message

        (errors if mode == "deep" else warnings).append(f"{kind}: {mixed_location_message(required_locations)}")
    sums = [{name.lower() for name in group} for group in sum_groups]
    failures = []
    groups: Iterable[tuple[str, set[str]]]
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
