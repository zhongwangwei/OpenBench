"""Decode NetCDF time coverage for validation without loading data fields."""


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
    if "since" not in units.lower().split():
        return None
    try:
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
        self.axes = {name: [] for name in self.required}
        self.static = set()
        self.unlabelled = set()
        self.split = False

    def add(self, fields, timed, index):
        """A static operand broadcasts, even if its file also has time-dependent fields."""
        self.static.update((self.required & fields) - timed)
        inputs = self.required & timed
        if inputs and inputs != self.required:
            self.split = True
        for name in inputs:
            if index is None:
                self.unlabelled.add(name)
            else:
                self.axes[name].append(index)

    def observe(self, dataset):
        """xarray preprocess callback. Keep only coordinate indexes, never model data."""
        fields = {str(name).lower() for name in dataset.variables}
        timed = {str(name).lower() for name, var in dataset.variables.items() if "time" in var.dims}
        self.add(fields, timed, dataset.indexes.get("time"))
        return dataset

    def mismatch(self, *, bounds_only=False):
        """Compare unions per input, allowing different file boundaries for the same dates."""
        import numpy as np

        names = sorted(self.required - self.static - self.unlabelled)
        # Leave a completely absent input to the existing raw-variable fallback.
        if not self.split or len(names) < 2 or any(not self.axes[name] for name in names):
            return None
        baseline = None
        for name in names:
            first, *rest = self.axes[name]
            index = first.append(rest) if rest else first
            if self.years and hasattr(index, "year"):
                inside = np.isin(index.year, self.years)
                if bounds_only and not inside.all():
                    # Two endpoints cannot establish the extent inside a shorter request.
                    return None
                index = index[inside]
            if bounds_only:
                index = index.take([index.argmin(), index.argmax()])
            else:
                index = index.unique().sort_values()
            if baseline is None:
                baseline = index
            elif not baseline.equals(index):
                return f"compute inputs {names[0]} and {name} have different time coverage"
        return None
