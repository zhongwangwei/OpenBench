"""Decode NetCDF time coverage for validation without loading data fields."""

_CALENDAR_ALIASES = {"gregorian": "standard", "365_day": "noleap", "366_day": "all_leap"}
_GREGORIAN_DATES = {"standard dates", "proleptic_gregorian dates"}


def canonical_calendar(calendar):
    name = str(calendar or "standard").strip().lower()
    return _CALENDAR_ALIASES.get(name, name)


def time_encoding(units, calendar, dtype, *, decoded):
    """Only decoded dates can be compared across different units and epochs."""
    import numpy as np

    calendar = canonical_calendar(calendar)
    if decoded:
        return f"{calendar} dates"
    # A numeric axis without a CF origin has no dates to interpret in a calendar.
    kind = "numeric" if np.dtype(dtype).kind in "iuf" else f"{calendar} text"
    # Normalize spelled-out units only. Abbreviations (e.g. m and M)
    # and custom date formats can be case sensitive.
    unit = str(units).strip()
    if unit.lower().removesuffix("s") in {
        "day",
        "hour",
        "minute",
        "second",
        "millisecond",
        "microsecond",
        "nanosecond",
        "month",
        "year",
        "week",
    }:
        unit = unit.lower().removesuffix("s")
    return f"{kind} offsets ({unit or 'no units'})"


def time_years(
    nc, *, deep: bool, observed: set[int] | None = None, endpoints: list | None = None
) -> tuple[int, int] | None:
    """Decode CF time bounds in an already open Dataset, respecting its calendar."""
    import netCDF4
    import numpy as np

    time = nc.variables.get("time")
    if time is None or not getattr(time, "size", 0) or time.ndim > 1:
        return None
    units = str(getattr(time, "units", ""))
    try:
        if "since" not in units.lower().split():
            # A raw coordinate can establish relative coverage, but not a year.
            if endpoints is not None and time.ndim == 1:
                first = time[0]
                last = time[-1] if time.size > 1 else first
                if not (np.ma.is_masked(first) or np.ma.is_masked(last)):
                    endpoints.extend((first, last))
            return None
        if deep or time.ndim == 0:
            # Read only the 1-D CF axis, with bounded memory even for sub-hourly files.
            low = high = None
            block = 65536
            for start in range(0, time.size, block):
                raw = time[start : start + block] if time.ndim else time[()]
                values = np.ma.asarray(raw).compressed()
                values = values[np.isfinite(values)]
                if values.size:
                    if observed is not None:
                        dates = netCDF4.num2date(values, units=units, calendar=getattr(time, "calendar", "standard"))
                        observed.update(date.year for date in dates)
                    low = values.min() if low is None else min(low, values.min())
                    high = values.max() if high is None else max(high, values.max())
            if low is None:
                return None
            bounds = [low, high]
        else:
            first = time[0]
            last = time[-1] if time.size > 1 else first
            if np.ma.is_masked(first) or np.ma.is_masked(last) or not (np.isfinite(first) and np.isfinite(last)):
                return None
            bounds = [first, last]
        dates = netCDF4.num2date(bounds, units=units, calendar=getattr(time, "calendar", "standard"))
        if endpoints is not None:
            endpoints.extend(dates)
        return min(d.year for d in dates), max(d.year for d in dates)
    except (OSError, ValueError, TypeError, RuntimeError, IndexError, OverflowError):
        return None  # An unsupported time axis gives no evidence of a coverage error.


class ComputeTimeCoverage:
    """Track the original coordinates of required operands before xarray aligns files."""

    def __init__(self, required, years):
        self.required = set(required)
        self.years = tuple(years or ())
        self.shards = []
        self.fields = set()
        self.unlabelled = set()
        self.encodings = set()
        self.post_reform = True

    def check_encoding(self, encoding, *, earliest=None):
        """Guard before xarray can align incompatible calendars or raw offsets."""
        from openbench.data.compute import ComputeIntegrityError

        if encoding is None:
            return
        self.encodings.add(encoding)
        if encoding in _GREGORIAN_DATES:
            # Standard uses Julian dates before the cutover. Check every shard,
            # including those with the same label as an earlier modern shard.
            if earliest is None or not (earliest.year, earliest.month, earliest.day) >= (1582, 10, 15):
                self.post_reform = False
        if len(self.encodings) == 1 or (self.post_reform and self.encodings == _GREGORIAN_DATES):
            return
        raise ComputeIntegrityError(
            f"compute inputs have incompatible time coordinates: {' and '.join(sorted(self.encodings))}. "
            "Use compatible calendars and time units before combining files."
        )

    def add(self, fields, timed, index):
        """Keep native spellings. xarray aligns even files that supply only auxiliary fields."""
        self.fields.update(fields)
        if index is None:
            self.unlabelled.update(timed)
        else:
            self.shards.append((timed, index))

    def observe(self, dataset):
        """xarray preprocess callback. Keep only coordinate indexes, never model data."""
        timed = {name for name, var in dataset.variables.items() if "time" in var.dims}
        index = dataset.indexes.get("time")
        if index is not None:
            axis = dataset["time"]
            calendar = getattr(index, "calendar", None) or axis.encoding.get("calendar") or axis.attrs.get("calendar")
            decoded = axis.dtype.kind == "M" or hasattr(index, "calendar")
            encoding = time_encoding(axis.attrs.get("units", ""), calendar, axis.dtype, decoded=decoded)
            earliest = index.min() if encoding in _GREGORIAN_DATES and len(index) else None
            self.check_encoding(encoding, earliest=earliest)
        self.add(dataset.variables, timed, index)
        return dataset

    def _dates(self, axes, bounds_only):
        import numpy as np

        selected = []
        for index in axes:
            # Apply the window before appending. Pandas can drop CFTimeIndex.year on concat.
            if self.years and hasattr(index, "year"):
                inside = np.isin(index.year, self.years)
                if bounds_only and not inside.all():
                    # Two endpoints cannot establish the extent inside a shorter request.
                    return None
                index = index[inside]
            selected.append(index)
        first, *rest = selected
        index = first.append(rest) if rest else first
        if bounds_only:
            return index.take([index.argmin(), index.argmax()])
        return index.unique().sort_values()

    def mismatch(self, *, bounds_only=False):
        """Every timed input must cover the merge, irrespective of how the files are split."""
        from openbench.util.names import AmbiguousNameError, find_name_case_insensitive

        if len(self.shards) < 2:
            return None
        try:
            names = [find_name_case_insensitive(key, self.fields) for key in sorted(self.required)]
        except AmbiguousNameError as exc:
            return str(exc)
        if None in names:
            return None  # A fully absent input can trigger the independent raw fallback.
        baseline = None
        for name in names:
            axes = [index for timed, index in self.shards if name in timed]
            if not axes or name in self.unlabelled or len(axes) == len(self.shards):
                # Static fields broadcast. Unlabelled inputs align by position.
                continue
            try:
                if baseline is None:
                    baseline = self._dates([index for _, index in self.shards], bounds_only)
                    if baseline is None:
                        return None
                dates = self._dates(axes, bounds_only)
            except (TypeError, ValueError, IndexError, OverflowError) as exc:
                return f"cannot compare compute time coordinates for {name}: {exc}"
            if dates is not None and not baseline.equals(dates):
                return f"compute inputs {', '.join(names)} have different time coverage ({name} does not cover all merged dates)"
        return None


def endpoint_bounds(nc, axis, endpoints=None):
    """Read only the two endpoint intervals while the header is open."""
    import netCDF4
    import numpy as np

    names = (getattr(axis, "bounds", ""), "time_bnds", "time_bounds")
    field = next((nc.variables[name] for name in names if name in nc.variables), None)
    try:
        if field is None:
            from datetime import timedelta

            end = nc.variables.get("history_window_end_minutes")
            length = nc.variables.get("history_window_seconds")
            if end is None or length is None or end.dimensions != ("time",) or length.dimensions != ("time",):
                return ()
            seconds = length[[0, -1]]
            if np.ma.is_masked(seconds) or not np.all(np.isfinite(seconds) & (seconds > 0)):
                return ()
            ends = netCDF4.num2date(
                end[[0, -1]],
                units=getattr(end, "units", "minutes since 1900-01-01"),
                calendar=getattr(axis, "calendar", "standard"),
            )
            return tuple((t - timedelta(seconds=float(n)), t) for t, n in zip(ends, seconds, strict=True))
        if field.ndim != 2 or "time" not in field.dimensions:
            return ()
        dim = field.dimensions.index("time")
        if field.shape[1 - dim] != 2:
            return ()
        raw = field[[0, -1], :] if dim == 0 else field[:, [0, -1]].T
        if np.ma.is_masked(raw) or not np.isfinite(raw).all():
            return ()
        rows = netCDF4.num2date(
            raw,
            units=getattr(field, "units", axis.units),
            calendar=getattr(field, "calendar", getattr(axis, "calendar", "standard")),
        )
        if endpoints is None:
            return tuple(map(tuple, rows)) if all(a < b for a, b in rows) else ()
        # Deep checks can have interior extrema. Never pair extrema with
        # unrelated endpoint intervals, including on a reversed axis.
        for bounds in (rows, rows[::-1]):
            if all(a < b and a <= stamp <= b for stamp, (a, b) in zip(endpoints, bounds)):
                return tuple(tuple(pair) for pair in bounds)
    except (OSError, RuntimeError, TypeError, ValueError, IndexError, OverflowError):
        pass
    return ()
