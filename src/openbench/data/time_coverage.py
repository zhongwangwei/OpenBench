"""Decode NetCDF time coverage for validation without loading data fields."""


def time_years(nc, *, deep: bool, observed: set[int] | None = None) -> tuple[int, int] | None:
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
        return min(d.year for d in dates), max(d.year for d in dates)
    except (OSError, ValueError, TypeError, RuntimeError, IndexError, OverflowError):
        return None  # An unsupported time axis gives no evidence of a coverage error.
