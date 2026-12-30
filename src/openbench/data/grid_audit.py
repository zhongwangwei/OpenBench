"""Read-only diagnostics on decoded native fields, before evaluation or resampling."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import product

import numpy as np

from openbench.data.coordinates import COORDINATE_MAP
from openbench.data.time_coverage import canonical_calendar
from openbench.data.time_utils import _parse_time_res, decode_nonstandard_time
from openbench.data.unit import file_unit_differs

_BLOCK_CELLS = 2_000_000


def _blocks(shape, chunks, window):
    # Fill trailing axes first, splitting even a single large spatial plane.
    budget = _BLOCK_CELLS
    steps = []
    for i in reversed(range(len(shape))):
        n = min(shape[i], budget)
        if isinstance(chunks, (tuple, list)) and chunks[i] <= n < shape[i]:
            n -= n % chunks[i]
        steps.append(n)
        budget //= n
    steps.reverse()
    starts = [range(lo, hi, n) for (lo, hi), n in zip(window, steps)]
    for start in product(*starts):
        yield tuple(slice(j, min(j + n, hi)) for j, n, (_, hi) in zip(start, steps, window))


def _bounds(item, unit):
    # Screening thresholds only. A negative net flux can be physically valid.
    unit = (unit or "").strip().casefold()
    if unit in {"fraction", "m3 m-3", "m**3 m**-3", "kg kg-1"}:
        return -1e-6, 1.000001
    if unit in {"%", "percent", "percentage"}:
        return -1e-5, 100.00001
    if unit in {"k", "kelvin"}:
        return 150, 360
    if unit in {"degree_celsius", "degrees_celsius", "degrees celsius", "degc", "deg c", "degrees c"}:
        return -123, 87
    if item in {
        "Precipitation",
        "Snow_Depth",
        "Snow_Water_Equivalent",
        "Leaf_Area_Index",
        "Surface_Wind_Speed",
        "Total_Runoff",
        "Biomass",
        "Burned_Area",
    }:
        return -1e-6, np.inf
    return -np.inf, np.inf


def _axis_name(name, coord):
    standard = getattr(coord, "standard_name", "") or name
    if standard == "forecast_reference_time":
        return standard
    if name.casefold() == "day" or getattr(coord, "axis", "") == "T":
        return "time"
    # Some geographic rasters retain projected standard names after conversion.
    if standard in {"projection_x_coordinate", "projection_y_coordinate"}:
        units = str(getattr(coord, "units", "")).strip().lower()
        if name.casefold() == "lon" and units == "degrees_east":
            return "lon"
        if name.casefold() == "lat" and units == "degrees_north":
            return "lat"
    return COORDINATE_MAP.get(standard, standard)


def _time_coordinate(ds, field, axis):
    # An explicitly associated valid time can differ from the dimension's index or issue date.
    coordinates = getattr(field, "coordinates", "").split()
    linked = set(coordinates).difference(field.dimensions)
    clocks = {name for name in linked if _axis_name(name, ds.variables.get(name)) == "time"}
    if not clocks:
        # Spatial-only coordinates do not rule out an unclaimed file clock.
        dim = field.dimensions[axis] if axis is not None else None
        dims = (dim,) if dim is not None else ()
        index = ds.variables.get(dim) if dim is not None else None
        if index is None or (
            index.dimensions == dims
            and getattr(index, "units", "") in ("", "1")
            and np.array_equal(index[:], np.arange(index.size))
        ):
            clocks = {
                name
                for name, var in ds.variables.items()
                if name not in (field.name, dim)
                and var.dimensions == dims
                and (dims or name in ("time", "valid_time"))
                and _axis_name(name, var) == "time"
            }
            if clocks:
                for var in ds.variables.values():
                    clocks.difference_update(getattr(var, "coordinates", "").split())
    if len(clocks) > 1:
        raise ValueError(f"ambiguous time coordinates for {field.name}: {', '.join(sorted(clocks))}")
    if clocks:
        name = clocks.pop()
        coord = ds.variables.get(name)
        if coord is None or coord.ndim > 1 or not set(coord.dimensions).issubset(field.dimensions):
            raise ValueError(f"invalid time coordinate {name} for {field.name}")
        linked_axis = field.dimensions.index(coord.dimensions[0]) if coord.ndim else None
        if axis is not None and linked_axis != axis:
            raise ValueError(f"ambiguous time axes for {field.name}")
        return linked_axis, coord
    if axis is not None:
        dim = field.dimensions[axis]
        coord = ds.variables.get(dim)
        return axis, coord if coord is not None and coord.dimensions == (dim,) else None
    return None, None


def _dates(coord):
    from netCDF4 import num2date

    raw = np.ma.asarray(coord[...]).reshape(-1)
    if np.ma.is_masked(raw) or not np.isfinite(raw).all():
        raise ValueError("missing or invalid time coordinate")
    units = str(getattr(coord, "units", "")).strip()
    calendar = canonical_calendar(getattr(coord, "calendar", None))
    try:
        return num2date(raw.data, units, calendar)
    except (ValueError, OverflowError):
        # The fallback decoder constructs Gregorian dates. It cannot infer
        # calendar years for an unknown calendar or a perpetual experiment.
        if calendar not in {"standard", "proleptic_gregorian"}:
            raise ValueError(f"cannot decode time units {units!r} with calendar {calendar!r}") from None
        import xarray as xr

        ds = xr.Dataset(coords={"time": ("time", raw.data, {"units": units, "calendar": calendar})})
        decoded = decode_nonstandard_time(ds)
        if not np.issubdtype(decoded.time.dtype, np.datetime64) or np.isnat(decoded.time.values).any():
            raise ValueError(f"undecodable time units {units!r}") from None
        return decoded.indexes["time"]


def _check_clock(dates, tim_res, warnings, cadence_years=None):
    resolution = _parse_time_res(tim_res)
    # The boundary with the preceding file may already have raised either warning.
    gap = any(w.startswith("time gap") for w in warnings)
    unordered = any(w.startswith("duplicate or reversed time") for w in warnings)
    for left, right in zip(dates, dates[1:]):
        if gap and unordered:
            break
        if right <= left:
            if not unordered:
                warnings.append(f"duplicate or reversed time at {right.isoformat()}")
                unordered = True
            continue
        if (
            gap
            or resolution is None
            or (cadence_years and (left.year < cadence_years[0] or right.year > cadence_years[1]))
        ):
            continue
        step, unit = resolution
        if unit in {"ME", "YE"}:
            distance = right.year - left.year
            if unit == "ME":
                distance = distance * 12 + right.month - left.month
        elif unit in {"D", "h", "W"}:
            distance = (right - left).total_seconds() / {"D": 86400, "h": 3600, "W": 604800}[unit]
        else:
            continue
        if distance > step + 1e-6:
            warnings.append(f"time gap from {left.isoformat()} to {right.isoformat()} ({tim_res})")
            gap = True


def _zero_planes(field, axis, window):
    """A single nonzero or masked cell disproves a fully populated zero plane."""
    start, stop = (0, 1) if axis is None else window[axis]
    if field.size == (1 if axis is None else field.shape[axis]):
        return np.zeros(stop - start, dtype=bool)
    candidates = np.ones(stop - start, dtype=bool)
    spatial = tuple(i for i in range(field.ndim) if i != axis)
    probe = [bounds if i == axis else (0, 1) for i, bounds in enumerate(window)]
    for region in (probe, window):
        shape = tuple(hi - lo for lo, hi in region)
        for key in _blocks(shape, field.chunking(), region):
            section = slice(None) if axis is None else slice(key[axis].start - start, key[axis].stop - start)
            if candidates[section].any():
                block = np.ma.asarray(field[key])
                candidates[section] &= np.all(np.ma.filled(block == 0, False), axis=spatial)
        if not candidates.any():
            break
    return candidates


def compare_masks(rows):
    """Compare one variable across files, keeping only per-slice signatures and report rows."""
    rows = list(rows)
    votes = Counter(mask for row in rows for _, mask in row.get("_masks", ()))
    total = sum(votes.values())
    issue = None
    if total < 2:
        issue = "not enough nonempty slices to compare masks"
    else:
        reference, frequency = votes.most_common(1)[0]
        if frequency * 2 <= total:
            issue = "no majority mask among nonempty slices"
    for row in rows:
        if "error" in row:
            continue
        masks = row.pop("_masks")
        if issue:
            row.update(mask_reference_cells=None, mask_mismatch_times=None)
            row["warnings"].append(issue)
        else:
            changed = [label for label, mask in masks if mask != reference]
            row.update(mask_reference_cells=reference[0], mask_mismatch_times=changed)
            if changed:
                row["warnings"].append(f"{len(changed)} mask mismatches: {', '.join(changed[:5])}")
    return rows


def audit_field(
    ds,
    field,
    item,
    declared_unit,
    grid_res,
    tim_res,
    *,
    year=None,
    file_year=None,
    time_tail=None,
    cadence_years=None,
    zeros_only=False,
    fixed_mask=False,
):
    """Inspect one numeric field. Only a 1-D time index and tile statistics persist."""
    if fixed_mask and zeros_only:
        raise ValueError("fixed_mask requires a full value scan")
    if not field.size or np.dtype(field.dtype).kind not in "iuf":
        raise ValueError(f"empty or nonnumeric field {field.name}")
    warnings = []
    unit = str(getattr(field, "units", None) or getattr(field, "unit", "")).strip()
    if not unit:
        warnings.append(f"missing units (registry: {declared_unit})")
    elif file_unit_differs(unit, declared_unit, item):
        warnings.append(f"file units {unit} differ from registry {declared_unit}")
    text_bounds = [
        name
        for name in ("valid_min", "valid_max", "valid_range")
        if np.asarray(getattr(field, name, None)).dtype.kind in "SU"
    ]
    if text_bounds:
        warnings.append(
            f"{', '.join(text_bounds)} stored as text for {field.dtype} data, readers may ignore these bounds"
        )

    axes = {}
    for i, dim in enumerate(field.dimensions):
        name = _axis_name(dim, ds.variables.get(dim))
        if name == "time" and name in axes:
            raise ValueError(f"ambiguous time axes for {field.name}")
        axes[name] = i
    for axis in ("lat", "lon"):
        if axis not in axes:
            warnings.append(f"no 1-D {axis} coordinate identified")
            continue
        coord = ds.variables.get(field.dimensions[axes[axis]])
        if coord is None or coord.ndim != 1:
            warnings.append(f"missing 1-D {axis} coordinate")
            continue
        values = np.ma.asarray(coord[:], dtype=float).filled(np.nan)
        delta = np.diff(values)
        if not np.isfinite(values).all() or not ((delta > 0).all() or (delta < 0).all()):
            warnings.append(f"invalid or non-monotonic {axis} coordinate")
        elif grid_res and not np.allclose(abs(delta), grid_res, atol=1e-4, rtol=0):
            warnings.append(f"{axis} spacing differs from {grid_res} degrees")

    axis, coord = _time_coordinate(ds, field, axes.get("time"))
    window = [(0, n) for n in field.shape]
    start, stop = (0, 1) if axis is None else window[axis]
    dates = None
    if coord is not None:
        try:
            dates = _dates(coord)
        except (ValueError, OverflowError, TypeError) as exc:
            if year is not None:
                raise ValueError(f"cannot select {year} without decoded dates: {exc}") from exc
            warnings.append(f"time labels unavailable: {exc}")
    elif year is not None and year == file_year and field.ndim == 2 and set(axes) == {"lat", "lon"}:
        warnings.append(f"undated grid, using file year {file_year}")
        year = None
    else:
        warnings.append("no time labels identified")
    if year is not None:
        if dates is None:
            raise ValueError(f"cannot select {year} without decoded dates")
        selected = [i for i, date in enumerate(dates) if date.year == year]
        if not selected:
            raise ValueError(f"no dates in {year}")
        start, stop = selected[0], selected[-1] + 1
        if stop - start != len(selected):
            raise ValueError(f"non-contiguous time selection for {year}")
        if axis is not None:
            window[axis] = start, stop
    if time_tail is not None:
        if time_tail and dates is not None:
            try:
                _check_clock([time_tail[0], dates[start]], tim_res, warnings, cadence_years)
            except (TypeError, ValueError):
                warnings.append("incompatible time axes across files")
        time_tail[:] = [] if dates is None else [dates[stop - 1]]
    if dates is not None:
        _check_clock(dates[start:stop], tim_res, warnings, cadence_years)

    def labels(mask):
        return [dates[i].isoformat() if dates is not None else f"index {i}" for i in np.flatnonzero(mask) + start]

    if zeros_only:
        zeros = labels(_zero_planes(field, axis, window))
        if zeros:
            warnings.append(f"{len(zeros)} all-zero slices: {', '.join(zeros[:5])}")
        return dict(
            mode="zeros-only", field=field.name, slices_checked=stop - start, all_zero_times=zeros, warnings=warnings
        )

    lo, hi = _bounds(item, unit or declared_unit)
    counts = np.zeros(stop - start, dtype=np.int64)
    all_zero = np.ones(stop - start, dtype=bool)
    minimum, maximum = np.inf, -np.inf
    out = infinities = 0
    reduce_axes = tuple(i for i in range(field.ndim) if i != axis)
    if fixed_mask:
        shape = tuple(field.shape[i] for i in reduce_axes)
        signatures = [sha256() for _ in counts]
    for key in _blocks(field.shape, field.chunking(), window):
        # netCDF4 decodes packed values and applies the source missing-value mask.
        block = np.ma.asarray(field[key])
        unmasked = ~np.ma.getmaskarray(block)
        valid = unmasked & np.isfinite(block.data)
        infinities += int(np.count_nonzero(unmasked & np.isinf(block.data)))
        section = slice(None) if axis is None else slice(key[axis].start - start, key[axis].stop - start)
        counts[section] += valid.sum(axis=reduce_axes)
        if fixed_mask:
            # _blocks visits each plane in row-major order. Hash bytes without tile padding.
            planes = valid[None] if axis is None else np.moveaxis(valid, axis, 0)
            for digest, plane in zip(signatures[section], planes):
                digest.update(np.ascontiguousarray(plane))
        all_zero[section] &= ~np.any(block.data != 0, axis=reduce_axes)
        values = block.data[valid]
        if values.size:
            minimum = min(minimum, float(values.min()))
            maximum = max(maximum, float(values.max()))
            out += int(np.count_nonzero((values < lo) | (values > hi)))

    empty = labels(counts == 0)
    # A fully populated plane of zeros can indicate a failed remap. Keep zeros valid.
    cells = field.size // (field.shape[axis] if axis is not None else 1)
    zeros = labels(all_zero & (counts == cells)) if cells > 1 else []
    if empty:
        warnings.append(f"{len(empty)} empty slices: {', '.join(empty[:5])}")
    if zeros:
        warnings.append(f"{len(zeros)} all-zero slices: {', '.join(zeros[:5])}")
    if infinities:
        warnings.append(f"{infinities} infinite values")
    if out:
        warnings.append(f"{out} values outside screening range [{lo}, {hi}]")
    result = dict(
        field=field.name,
        unit=unit,
        first_time=dates[start].isoformat() if dates is not None else None,
        last_time=dates[stop - 1].isoformat() if dates is not None else None,
        valid=int(counts.sum()),
        minimum=minimum if counts.any() else None,
        maximum=maximum if counts.any() else None,
        empty_times=empty,
        all_zero_times=zeros,
        out_of_range=out,
        infinities=infinities,
        warnings=warnings,
    )
    if fixed_mask:
        result["_masks"] = [
            (label, (int(counts[i]), shape, signatures[i].digest()))
            for label, i in zip(labels(counts > 0), np.flatnonzero(counts))
        ]
    return result
