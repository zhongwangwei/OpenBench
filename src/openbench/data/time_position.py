"""Interpret native interval labels before clipping, resampling or matching observations."""

from __future__ import annotations

TIME_POSITIONS = ("auto", "start", "center", "end", "instant")


def timezone_shift(tim_res, position, source_zone, project_zone):
    """Use the same native-to-project offset for file planning and sample selection."""
    if (source_zone or 0) == (project_zone or 0):
        return 0.0
    from openbench.data.time_utils import _parse_time_res

    # Calendar averages cannot be redivided into another time zone's days.
    cadence = _parse_time_res(tim_res)
    if not cadence or (cadence[1] != "h" and not (cadence == (1, "D") and position == "instant")):
        return 0.0
    return float(project_zone or 0) - float(source_zone or 0)


def project_time_shift(handler, datasource, tim_res, data=None):
    """Fixed UTC offset of the project minus that of the native clock, in hours."""
    source = getattr(handler, f"{datasource}_source", datasource)
    zone = getattr(handler, f"{datasource}_timezone", getattr(handler, f"{source}_timezone", 0))
    position = get_time_position(handler, datasource, data, tim_res)
    return timezone_shift(tim_res, position, zone, getattr(handler, "compare_tzone", 0))


def source_years(first, last, date_range, shift):
    """Determine which native calendar years can supply the project window."""
    from datetime import timedelta

    from openbench.data._processing_transforms import effective_date_bounds

    start, end = effective_date_bounds(first, last, date_range)
    if start is None or end is None:
        return range(0)
    offset = timedelta(hours=shift)
    return range((start - offset).year, (end - offset).year + 1)


def to_project_time(handler, ds, datasource, tim_res):
    """Translate positioned native samples before clipping or grouping them."""
    from datetime import timedelta

    hours = project_time_shift(handler, datasource, tim_res, data=ds)
    if not hours:
        return ds
    return ds.assign_coords(time=ds.indexes["time"] + timedelta(hours=hours))


def hourly_midpoints(times, step, position, data=None):
    """Convert positioned interval starts to native midpoints before changing clocks."""
    from datetime import timedelta

    if data is not None and "_ob_interval_midpoint" in data.coords:
        return data["_ob_interval_midpoint"].to_index()
    if not step or step[1] != "h" or not 0 < step[0] <= 24 or position in {"instant", "center"} or not len(times):
        return times
    if position == "auto" and not _boundary(times[0], *step):
        return times
    if position == "end":
        # position_labels keeps inclusive last ticks in their original interval.
        inclusive = times.minute == 59
        if inclusive.any():
            starts = times.ceil("h") - timedelta(hours=step[0])
            times = type(times)(times.where(~inclusive, starts))
    return times + timedelta(hours=step[0] / 2)


def variable_position(position, *, model=None, native_name="", tim_res=None, cell_methods=""):
    """Resolve variable-specific clocks before considering shared time bounds."""
    import re

    from openbench.data.time_utils import _parse_time_res

    if position != "auto":
        return position
    if re.search(r"\btime\s*:\s*point\b", str(cell_methods), re.I):
        return "instant"
    model_name = str(getattr(model, "name", model)).upper()
    if model_name == "CAM6" and not str(cell_methods or "").strip():
        return "instant"
    if model_name in ("GLDAS", "GLDAS2") and _parse_time_res(tim_res) == (3, "h"):
        name = str(native_name).lower()
        if name.endswith("_inst"):
            return "instant"
        if name.endswith(("_acc", "_tavg")):
            return "end"
    return "auto"


def get_time_position(handler, datasource, data=None, tim_res=None):
    source = getattr(handler, f"{datasource}_source", datasource)
    # Native CaMa-Flood readers return interval centres for both NC and BIN.
    # Coupled NetCDF streams without this format marker still use their own clocks.
    if datasource == "sim" and getattr(handler, f"{source}_cama_format", None):
        return "center"
    position = (
        getattr(handler, f"{source}_time_position", None)
        or getattr(handler, f"{datasource}_time_position", None)
        or "auto"
    )
    if data is None:
        return position
    return variable_position(
        position,
        model=getattr(handler, f"{source}_model", source) if datasource == "sim" else None,
        native_name=getattr(data, "name", ""),
        tim_res=tim_res,
        cell_methods=data.attrs.get("cell_methods"),
    )


def _boundary(t, n, unit):
    if t.minute or t.second or t.microsecond or getattr(t, "nanosecond", 0):
        return False
    if unit == "h":
        return t.hour % n == 0
    if t.hour:
        return False
    if unit == "ME":
        return t.day == 1 and (t.month - 1) % n == 0
    if unit == "YE":
        return t.month == 1 and t.day == 1
    return True


def _step(t, n, unit):
    from openbench.data._processing_time_adjustments import shift_calendar_time

    if unit == "W":
        n, unit = n * 7, "D"
    return shift_calendar_time(t, {"h": "hour", "D": "day", "ME": "month", "YE": "year"}[unit], n)


def _file_edge(path, stamp, *, right=False):
    from pathlib import Path

    from openbench.data.registry._filename_dates import _filename_split_match

    match = _filename_split_match(Path(path).stem)
    if not match:
        return None
    year, month, day = match.group("year", "month", "day")
    try:
        edge = stamp.replace(
            year=int(year), month=int(month or 1), day=int(day or 1), hour=0, minute=0, second=0, microsecond=0
        )
    except ValueError:
        return None
    return _step(edge, 1, "D" if day else "ME" if month else "YE") if right else edge


def _starts_after_file_period(first, source_files):
    from pathlib import Path

    if not source_files:
        return False
    if not hasattr(first, "year"):
        import pandas as pd

        first = pd.Timestamp(first)
    path = source_files if isinstance(source_files, (str, Path)) else source_files[0]
    right = _file_edge(path, first, right=True)
    return right is not None and first >= right


def infer_time_position(times, tim_res, *, source_files=None, years=None):
    """Require both ends of a file period to agree before inferring a boundary."""
    from pathlib import Path

    from openbench.data.time_utils import _parse_time_res

    parsed = _parse_time_res(tim_res)
    if not parsed or parsed[0] <= 0 or not len(times):
        return "auto"
    n, unit = parsed
    first, last = times[0], times[-1]
    if not hasattr(first, "year"):
        import pandas as pd

        first, last = pd.Timestamp(first), pd.Timestamp(last)
    files = [source_files] if isinstance(source_files, (str, Path)) else source_files
    left = _file_edge(files[0], first) if files else None
    right = _file_edge(files[-1], last, right=True) if files else None
    if years and (left is None or right is None):
        left = first.replace(year=years[0], month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
        right = left.replace(year=years[-1] + 1)
    if left is not None and right is not None:
        if first == _step(left, n, unit) and last == right:
            return "end"
        if first == left and _step(last, n, unit) == right:
            return "start"
    if not _boundary(first, n, unit) and not _boundary(last, n, unit):
        # Interior labels already belong to their own period. A file whose
        # date contradicts its labels still needs the registered clock rule.
        if left is None or right is None or left <= first < right:
            return "center"
    return "auto"


def _catalog_labels(times, step, model, native_name, item, source_files, inferred):
    """Resolve model corrections after checking the clock implied by the file period."""
    from openbench.data._processing_time_adjustments import resolve_variable_time_offset, shift_calendar_time
    from openbench.data._processing_utils import parse_time_offset
    from openbench.data.registry.manager import get_registry

    profile = model if hasattr(model, "time_offset") else get_registry().get_model(model)
    if not profile or not getattr(profile, "time_offset", None):
        return None
    n, unit = step
    resolution = {"h": "Hour", "D": "Day", "ME": "Month", "YE": "Year", "W": "Week"}[unit]
    group = profile.time_offset.get(resolution)
    if inferred not in {"auto", "start"} and not isinstance(group, dict):
        return None
    offset, rule = resolve_variable_time_offset(profile, resolution, native_name, item, source_files)
    generic = isinstance(group, dict) and group.get("default") == offset
    # A complete CoLM-CaMa file grouped by end label looks start-labelled:
    # its January midnight closes December of the preceding year.
    filed_by_end = inferred == "start" and rule == "_hist_cama_"
    if inferred != "auto" and not filed_by_end and (rule != "variable" or generic):
        return None
    if offset.strip() in ("0", "+0", "-0"):
        return times
    key, amount = next(iter(parse_time_offset(offset).kwds.items()))
    if amount == -1 and key.rstrip("s") == resolution.lower():
        # A generic rule must not hide a gap at the start of a partial file.
        generic = generic or (rule == "default" and getattr(profile, "name", "") == "CaMa")
        if generic and not _starts_after_file_period(times[0], source_files):
            return times
        if generic or rule == "_hist_cama_":
            amount = -n
    return [shift_calendar_time(t, key.rstrip("s"), amount) for t in times]


def position_labels(
    times,
    tim_res,
    *,
    position="auto",
    source_files=None,
    years=None,
    model=None,
    item="",
    native_name="",
    cell_methods="",
):
    """Map exclusive right edges back one native step, retaining inclusive last ticks."""
    from openbench.data.time_utils import _parse_time_res

    position = variable_position(
        position, model=model, native_name=native_name, tim_res=tim_res, cell_methods=cell_methods
    )
    if position not in TIME_POSITIONS:
        raise ValueError(f"Invalid time_position {position!r}. Choose from {TIME_POSITIONS}")
    if not len(times) or position in ("start", "center", "instant"):
        return times
    parsed = _parse_time_res(tim_res)
    if not parsed or parsed[0] <= 0:
        if position == "end":
            raise ValueError(f"time_position=end requires a native time resolution, got {tim_res!r}")
        return times
    n, unit = parsed
    if position == "auto":
        position = infer_time_position(times, tim_res, source_files=source_files, years=years)
        if model:
            labels = _catalog_labels(times, parsed, model, native_name, item, source_files, position)
            if labels is not None:
                return labels
    if position != "end":
        return times
    import pandas as pd

    if unit == "h":
        # Right edges need not be anchored at midnight or divide a day evenly.
        if isinstance(times, pd.DatetimeIndex):
            return times.where(times.minute == 59, times - pd.Timedelta(hours=n))
        return [t if t.minute == 59 else _step(t, -n, unit) for t in times]
    if isinstance(times, pd.DatetimeIndex):
        mask = (times.minute == 0) & (times.second == 0) & (times.microsecond == 0) & (times.nanosecond == 0)
        mask &= times.hour == 0
        if unit == "ME":
            mask &= (times.day == 1) & ((times.month - 1) % n == 0)
        elif unit == "YE":
            mask &= (times.day == 1) & (times.month == 1)
        delta = (
            pd.DateOffset(months=n)
            if unit == "ME"
            else pd.DateOffset(years=n)
            if unit == "YE"
            else pd.Timedelta(n, unit=unit)
        )
        return times.where(~mask, times - delta)
    return [_step(t, -n, unit) if _boundary(t, n, unit) else t for t in times]


def read_time_bounds(ds, *, cell_methods: str = ""):
    """Read just the small time metadata, before selection drops auxiliary fields."""
    import numpy as np
    import xarray as xr

    if "time" not in ds.coords or not isinstance(ds, xr.Dataset):
        return None
    from openbench.data.field_metadata import FieldMetadata

    time = ds.time
    metadata = FieldMetadata(ds)
    name = metadata.bounds_name
    if name and name in ds:
        bounds = ds[name]
        if bounds.ndim != 2 or "time" not in bounds.dims or bounds.transpose("time", ...).shape[1] != 2:
            raise ValueError(f"Expected two time bounds per sample in {name}")
        values = bounds.transpose("time", ...).values
        if values.dtype.kind in "iuf":
            units = bounds.attrs.get("units") or time.encoding.get("units") or time.attrs.get("units")
            calendar = bounds.attrs.get("calendar") or metadata.calendar or "standard"
            if not units:
                raise ValueError(f"Missing units for numeric time bounds {name}")
            values = xr.coding.times.decode_cf_datetime(values, units, calendar)
        starts, ends = values[:, 0], values[:, 1]
        if np.any(ends < starts) or np.all(ends <= starts):
            raise ValueError(f"Invalid or non-positive time bounds in {name}")
        if not np.all(ends > starts):
            # CAM6 instantaneous history tapes (e.g. cam.h1) emit a leading
            # zero-width bound [t0, t0] followed by positive intervals.
            if len(starts) > 1 and starts[0] == ends[0] and np.all(ends[1:] > starts[1:]):
                if starts[0] == starts[1] and not str(cell_methods or "").strip():
                    return None
            else:
                raise ValueError(f"Invalid or non-positive time bounds in {name}")
        if hasattr(time, "dt") and not np.all((starts <= time.values) & (time.values <= ends)):
            raise ValueError(f"Timestamp outside its interval in {name}")
        return starts, ends
    if "history_window_end_minutes" in ds and "history_window_seconds" in ds:
        from datetime import timedelta

        if any(ds[key].dims != ("time",) for key in ("history_window_end_minutes", "history_window_seconds")):
            raise ValueError("Expected one CoLM history window per time step")
        ends = ds.history_window_end_minutes.values
        lengths = ds.history_window_seconds.values
        if ends.dtype.kind in "iuf":
            ends = xr.coding.times.decode_cf_datetime(
                ends,
                ds.history_window_end_minutes.attrs.get("units", "minutes since 1900-01-01"),
                time.encoding.get("calendar", "standard"),
            )
        if lengths.dtype.kind == "m":
            lengths = lengths / np.timedelta64(1, "s")
        if not np.all(np.isfinite(lengths) & (lengths > 0)):
            raise ValueError("Invalid history_window_seconds")
        if ends.dtype.kind == "M":
            import pandas as pd

            starts = ends - pd.to_timedelta(lengths, unit="s")
        else:
            starts = [t - timedelta(seconds=float(length)) for t, length in zip(ends, lengths, strict=True)]
        return starts, ends
    return None


def interval_starts(ds, *, cell_methods: str = ""):
    bounds = read_time_bounds(ds, cell_methods=cell_methods)
    return bounds[0] if bounds is not None else None


def with_hourly_midpoints(data, bounds, tim_res):
    """Keep the CF sampling clock separately from raw labels used to difference totals."""
    from openbench.data.time_utils import _parse_time_res

    step = _parse_time_res(tim_res)
    if step and step[1] == "h" and 0 < step[0] <= 24:
        import numpy as np

        starts, ends = map(np.asarray, bounds)
        return data.assign_coords(_ob_interval_midpoint=("time", starts + (ends - starts) / 2))
    return data


def apply_time_position(
    ds,
    *,
    position="auto",
    tim_res,
    source_files=None,
    model=None,
    item="",
    native_name="",
    years=None,
    keep_midpoints=False,
):
    if "time" not in ds.indexes:
        return ds
    times = ds.indexes["time"]
    variable = ds.get(native_name, ds) if hasattr(ds, "data_vars") else ds
    cell_methods = variable.attrs.get("cell_methods", "")
    position = variable_position(
        position, model=model, native_name=native_name, tim_res=tim_res, cell_methods=cell_methods
    )
    bounds = read_time_bounds(ds, cell_methods=cell_methods) if position == "auto" else None
    if bounds is not None:
        starts = bounds[0]
        if keep_midpoints:
            ds = with_hourly_midpoints(ds, bounds, tim_res)
    else:
        starts = position_labels(
            times,
            tim_res,
            position=position,
            source_files=source_files,
            model=model,
            item=item,
            native_name=native_name,
            years=years,
            cell_methods=cell_methods,
        )
    return ds if starts is times else ds.assign_coords(time=starts)
