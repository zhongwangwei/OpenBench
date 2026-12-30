"""Annual regular-grid files from CaMa-Flood's CREATE_OUTCDF / CREATE_OUTBIN."""

import calendar
import re
from dataclasses import dataclass
from pathlib import Path

from openbench.config._legacy_text import read_legacy_text
from openbench.data.routing import CAMA_MODELS

# For each quantity the current CaMa-Flood name precedes its legacy alias.
_FIELDS = {
    "totout": ("Streamflow", "m3 s-1"),
    "outflw": ("Streamflow", "m3 s-1"),
    "totsto": ("Surface_Water_Storage", "m3"),
    "storge": ("Surface_Water_Storage", "m3"),
    "daminf": ("Dam_Inflow", "m3 s-1"),
    "damsto": ("Dam_Water_Storage", "m3"),
    "flddph": ("Depth_Of_Surface_Water", "m"),
    "fldfrc": ("Inundation_Fraction", "fraction"),
    "fldare": ("Inundation_Area", "m2"),
    "sfcelv": ("Water_Surface_Elevation", "m"),
}
_NAME = re.compile(r"(o_)?(" + "|".join(_FIELDS) + r")([0-9]{4})\.(nc|bin)")


def is_cama_filename(name):
    match = _NAME.fullmatch(name)
    return bool(match and bool(match[1]) == (match[4] == "nc"))


def _field(path):
    return path.stem[:-4].removeprefix("o_")


def _native_paths(root):
    paths = (p for p in root.iterdir() if is_cama_filename(p.name) and p.is_file())
    return sorted(paths, key=lambda p: (p.suffix != ".nc", tuple(_FIELDS).index(_field(p)), p.name))


def _namelist(root):
    import f90nml

    path = root / "input_cmf.nam"
    if not path.is_file():
        return {}
    return f90nml.reads(read_legacy_text(path))


def map_file(root, namelist):
    name = namelist.get("ndimtime", {}).get("cdiminfo")
    paths = []
    if name:
        path = Path(name)
        paths.extend([root / path, root.parent.parent / "map" / path.parent.name / path.name])
    paths.extend([root / "params.txt", root / "diminfo.txt"])
    return next((p for p in paths if p.is_file()), None)


def metadata_files(root):
    yield root / "input_cmf.nam"
    yield root / "mapdata.txt"
    params = map_file(root, _namelist(root))
    if params:
        yield params


def _binary_grid(root, namelist):
    import numpy as np

    path = root / "mapdata.txt"
    size = {}
    if path.is_file():
        size = dict(re.findall(r"(?im)^\s*(NX|NY)\s+([0-9]+)", read_legacy_text(path).upper()))
    params = map_file(root, namelist)
    if params:
        values = [
            line.split()[0]
            for line in read_legacy_text(params).splitlines()
            if line.strip() and not line.lstrip().startswith("!")
        ]
        if len(values) < 8:
            raise ValueError(f"{params}: missing CaMa-Flood grid bounds")
        nx, ny = int(values[0]), int(values[1])
        if len(values) >= 11 and params.name.startswith("diminfo"):
            west, east, a, b = map(float, values[7:11])
            step = (east - west) / max(nx, 1)
        else:
            step, west, east, a, b = map(float, values[3:8])
        south, north = sorted((a, b))
        if not (np.isclose(east - west, nx * step) and np.isclose(north - south, ny * step)):
            raise ValueError(f"{params}: inconsistent CaMa-Flood grid bounds")
    else:
        nx, ny = int(size.get("NX", 0)), int(size.get("NY", 0))
        if not ny or nx != 2 * ny:
            raise ValueError(
                f"{root}: CaMa-Flood binary needs grid dimensions and regional bounds (CDIMINFO or params.txt)"
            )
        step, west, north = 360 / nx, -180, 90
    if nx <= 0 or ny <= 0 or step <= 0 or nx != int(size.get("NX", nx)) or ny != int(size.get("NY", ny)):
        raise ValueError(f"{root}: inconsistent CaMa-Flood grid dimensions")
    return north - (np.arange(ny) + 0.5) * step, west + (np.arange(nx) + 0.5) * step, step


@dataclass
class Layout:
    lat: object
    lon: object
    step: float
    hours: int
    count: int
    year: int
    start: object = None
    leap: bool | None = None

    @property
    def resolution(self):
        return "Day" if self.hours == 24 else ("Hour" if self.hours == 1 else f"{self.hours}Hour")

    def check_compatible(self, other, path):
        import numpy as np

        if (
            self.hours != other.hours
            or not np.array_equal(self.lat, other.lat)
            or not np.array_equal(self.lon, other.lon)
        ):
            raise ValueError(f"{path}: CaMa-Flood grid or output interval changed")

    def time(self):
        import pandas as pd

        jan1 = pd.Timestamp(self.year, 1, 1)
        start = pd.Timestamp(self.start) if self.start is not None else jan1
        # A 365-day file can also be a partial Gregorian leap year.
        infer_noleap = self.leap is None and start == jan1 and self.count * self.hours == 365 * 24
        skip_leap_day = calendar.isleap(self.year) and (self.leap is False or infer_noleap)
        periods = self.count + (24 // self.hours if skip_leap_day else 0)
        dates = pd.date_range(start, periods=periods, freq=f"{self.hours}h")
        if skip_leap_day:
            dates = dates[~((dates.month == 2) & (dates.day == 29))][: self.count]
        # Native files label the right edge. Centre once.
        return dates + pd.Timedelta(hours=self.hours / 2)


def _namelist_window(namelist, year):
    """Extract an optional sub-year (start, end_exclusive) window from CaMa-Flood NSIMTIME."""
    from datetime import datetime

    sec = namelist.get("nsimtime")
    if not isinstance(sec, dict):
        return None
    try:
        sy = int(sec["syear"])
        sm = int(sec.get("smon", 1))
        sd = int(sec.get("sday", 1))
        sh = int(sec.get("shour", 0))
        ey = int(sec["eyear"])
        em = int(sec.get("emon", 12))
        ed = int(sec.get("eday", 31))
        eh = int(sec.get("ehour", 0))
        win_start = datetime(sy, sm, sd, sh)
        win_end = datetime(ey, em, ed, eh)
    except (KeyError, TypeError, ValueError):
        return None
    if win_end <= win_start:
        return None
    yr_start = datetime(year, 1, 1)
    yr_end = datetime(year + 1, 1, 1)
    eff_start = max(win_start, yr_start)
    eff_end = min(win_end, yr_end)
    if eff_end <= eff_start:
        return None
    if eff_start == yr_start and eff_end == yr_end:
        return None
    return eff_start, eff_end


def inspect_file(path, *, sample=False, allow_partial: bool = False):
    from datetime import datetime
    import numpy as np

    name = _NAME.fullmatch(path.name)
    if not name or not is_cama_filename(path.name):
        raise ValueError(f"Unexpected CaMa-Flood filename {path}")
    field, year = name[2], int(name[3])
    namelist = _namelist(path.parent)
    leap = namelist.get("nrunver", {}).get("lleapyr")
    hours = namelist.get("noutput", {}).get("ifrq_out")
    if hours is not None and (type(hours) is not int or hours <= 0 or 24 % hours):
        raise ValueError(f"{path}: invalid IFRQ_OUT {hours}")
    nml_window = _namelist_window(namelist, year)
    start_dt = datetime(year, 1, 1)
    explicit_subyear = False
    if path.suffix == ".bin":
        lat, lon, step = _binary_grid(path.parent, namelist)
        count, extra = divmod(path.stat().st_size, len(lat) * len(lon) * 4)
        if extra or namelist.get("noutput", {}).get("loutvec"):
            raise ValueError(f"{path}: expected complete float32 CaMa-Flood grid records")
        if hours is None:
            raise ValueError(f"{path}: provide input_cmf.nam with IFRQ_OUT for binary data")
        if nml_window is not None:
            start_dt = nml_window[0]
    else:
        import netCDF4
        from openbench.util._nc_paths import open_nc_header

        with open_nc_header(netCDF4.Dataset, str(path), "r") as nc:
            if field not in nc.variables or nc[field].dimensions != ("time", "lat", "lon"):
                raise ValueError(f"{path}: expected {field}(time, lat, lon)")
            unit = _FIELDS[field][1]
            if getattr(nc[field], "units", "").strip() not in (
                unit,
                {"m3 s-1": "m3/s", "fraction": "0-1"}.get(unit, unit),
            ):
                raise ValueError(f"{path}: unexpected units for {field}, expected {unit}")
            for key in ("time", "lat", "lon"):
                if key not in nc.variables or nc[key].dimensions != (key,) or not len(nc[key]):
                    raise ValueError(f"{path}: missing CaMa-Flood coordinate {key}")
            lat, lon = nc["lat"][:], nc["lon"][:]
            if any(np.ma.is_masked(a) or not np.all(np.isfinite(a)) for a in (lat, lon)):
                raise ValueError(f"{path}: invalid CaMa-Flood coordinates")
            step = (
                float((lon[-1] - lon[0]) / (len(lon) - 1))
                if len(lon) > 1
                else float(lat[0] - lat[1])
                if len(lat) > 1
                else 0
            )
            if (
                step <= 0
                or not np.allclose(np.diff(lat), -step, atol=3e-5)
                or not np.allclose(np.diff(lon), step, atol=3e-5)
            ):
                raise ValueError(f"{path}: expected a regular north-to-south CaMa-Flood grid")
            time = nc["time"]
            count = len(time)
            positions = np.unique([0, count // 2, count - 1]) if sample else np.arange(count)
            raw_times = time[positions] if sample else time[:]
            if np.ma.is_masked(raw_times) or not np.all(np.isfinite(raw_times)):
                raise ValueError(f"{path}: invalid CaMa-Flood time values")
            units_str = getattr(time, "units", "").strip()
            match = re.fullmatch(
                r"(seconds|hours|days)\s+since\s+(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2}(?::\d{2})?))?",
                units_str,
                re.IGNORECASE,
            )
            if not count or not match:
                raise ValueError(f"{path}: expected seconds/hours/days since a valid reference date")
            scale_hours = {"seconds": 1.0 / 3600.0, "hours": 1.0, "days": 24.0}[match[1].lower()]
            origin_str = f"{match[2]} {match[3]}" if match[3] else f"{match[2]} 00:00:00"
            origin_fmt = "%Y-%m-%d %H:%M:%S" if origin_str.count(":") == 2 else "%Y-%m-%d %H:%M"
            origin = datetime.strptime(origin_str, origin_fmt)
            if origin.year > year:
                raise ValueError(f"{path}: time origin {origin} is after file year {year}")
            time_hours = np.asarray(raw_times, dtype=float) * scale_hours
            if hours is None:
                if count > 1:
                    diffs = np.diff(time_hours) / np.diff(positions)
                    hours_f = float(np.median(diffs))
                else:
                    hours_f = float(time_hours[0])
                hours = int(round(hours_f)) if abs(hours_f - round(hours_f)) < 1e-6 else -1
            if not isinstance(hours, int) or hours <= 0 or 24 % hours:
                raise ValueError(f"{path}: invalid IFRQ_OUT {hours}")
            cal = "noleap" if leap is False else "standard"
            if hasattr(time, "calendar"):
                cal = time.calendar.strip().lower()
                if cal not in ("standard", "gregorian", "proleptic_gregorian", "noleap", "365_day"):
                    raise ValueError(f"{path}: unsupported CaMa-Flood calendar {cal}")
                leap = cal not in ("noleap", "365_day")
            first_offset = float(time_hours[0])
            if np.isclose(first_offset, hours, rtol=0, atol=1e-6):
                first_offset = hours
            elif np.isclose(first_offset, 0.0, atol=1e-6):
                first_offset = 0.0
            # A distant epoch must not relax the tolerance on interval spacing.
            if not np.allclose(time_hours, first_offset + positions * hours, rtol=0, atol=1e-6):
                raise ValueError(f"{path}: invalid CaMa-Flood end-of-interval times")
            start_hours = first_offset - hours if first_offset else 0.0
            # The epoch can precede both leap days and the Gregorian transition.
            start = np.asarray(netCDF4.num2date([start_hours], f"hours since {origin}", calendar=cal)).item()
            start_dt = datetime.fromisoformat(start.isoformat())
            explicit_subyear = origin != datetime(year, 1, 1) or first_offset != hours
    if not isinstance(hours, int) or hours <= 0 or 24 % hours:
        raise ValueError(f"{path}: invalid IFRQ_OUT {hours}")
    days = {365, 366} if calendar.isleap(year) and leap is None else {365 + int(bool(leap) and calendar.isleap(year))}
    full_year_ok = count * hours in {d * 24 for d in days}
    window_ok = False
    if nml_window is not None:
        win_hours = (nml_window[1] - nml_window[0]).total_seconds() / 3600.0
        if leap is False and calendar.isleap(year):
            feb29 = datetime(year, 2, 29)
            if nml_window[0] <= feb29 < nml_window[1]:
                win_hours -= 24.0
        window_ok = abs(count * hours - win_hours) < 1e-6
    partial_ok = (allow_partial or explicit_subyear) and 1 <= count * hours <= max(days) * 24
    if not (full_year_ok or window_ok or partial_ok):
        raise ValueError(f"{path}: {count} records do not cover the year at {hours} h intervals")
    return Layout(lat, lon, step, hours, count, year, start=start_dt, leap=leap)


def native_case(root, case_dir, label, depth, model_name):
    from openbench.data.sim_scanner import SimulationCase

    if (model_name or "auto").casefold() not in {"auto", *CAMA_MODELS}:
        return None
    paths = _native_paths(Path(case_dir))
    if not paths:
        return None
    if all(p.suffix == ".bin" for p in paths) and not (Path(case_dir) / "input_cmf.nam").is_file():
        return None
    first = paths[0]
    layout = inspect_file(first, sample=True)
    overrides: dict[str, dict[str, str]] = {}
    years = set()
    for path in paths:
        if path.suffix != first.suffix:
            continue
        field = _field(path)
        variable, unit = _FIELDS[field]
        overrides.setdefault(variable, dict(prefix=path.stem[:-4], varname=field, varunit=unit))
        if overrides[variable]["varname"] == field:
            years.add(int(path.stem[-4:]))
    return SimulationCase(
        label=label,
        root_dir=case_dir,
        source_root=root,
        model="CaMa-Flood",
        depth=depth,
        data_type="grid",
        tim_res=layout.resolution,
        data_groupby="Year",
        grid_res=round(layout.step, 8),
        prefix=first.stem[:-4],
        suffix="",
        years=[min(years), max(years)],
        variables=[v["varname"] for v in overrides.values()],
        variable_overrides=overrides,
        provenance={"cama_format": first.suffix[1:], "model": "routing", "variables": "sample"},
    )


def binding(
    directory,
    variable,
    prefix,
    inline,
    years=(),
    *,
    project=None,
    station_only=False,
    deep=False,
    allocation=False,
    year_window=None,
    allow_partial: bool = False,
):
    """Resolve a native stream without changing translated or coupled CaMa-Flood inputs."""
    from datetime import datetime, timedelta

    from openbench.data.time_position import source_years, timezone_shift

    root = Path(directory)
    if not directory or not root.is_dir():
        return None
    paths = _native_paths(root)
    if not paths or (prefix and not any(prefix in (f, "o_" + f) for f in _FIELDS)):
        return None
    requested = inline.get("varname")
    candidates = [
        p
        for p in paths
        if _FIELDS[_field(p)][0] == variable
        and (year_window is None or year_window[0] <= int(p.stem[-4:]) <= year_window[1])
        and (not prefix or p.stem[:-4] == prefix)
        and (not requested or _field(p) == requested)
    ]
    # Subdaily streams can cross a file boundary. Inspect the header to find
    # the actual cadence before requiring any adjacent files.
    shift = 0.0
    if years and project is not None:
        shift = timezone_shift("Hour", "auto", inline.get("timezone"), getattr(project, "timezone", None))
    window = getattr(project, "date_range", None)
    matches = [p for p in candidates if not years or int(p.stem[-4:]) in years]
    if not matches and years and station_only and shift:
        source = {y for year in years for y in source_years(year, year, window, shift)}
        matches = [p for p in candidates if int(p.stem[-4:]) in source]
    if not matches:
        raise ValueError(f"{root}: no native CaMa-Flood output for {variable} (prefix {prefix!r})")
    first = matches[0]
    prefix = first.stem[:-4]
    field = _field(first)
    unit = _FIELDS[field][1]
    if inline.get("varunit") and inline["varunit"] != unit:
        raise ValueError(f"{variable}: expected CaMa-Flood varunit {unit}, got {inline['varunit']}")
    if inline.get("compute") or inline.get("accumulated") or inline.get("convert"):
        raise ValueError(f"{variable}: native CaMa-Flood outputs require direct variable bindings")
    layout = inspect_file(first, sample=not deep, allow_partial=allow_partial)
    required_years = set(years)
    if shift and layout.hours < 24:
        from openbench.data._processing_transforms import effective_date_bounds

        strict = getattr(project, "time_alignment", "intersection") == "strict"
        offset = timedelta(hours=shift)
        half_step = timedelta(hours=layout.hours / 2)
        for year in years:
            start, end = effective_date_bounds(year, year, window)
            if start is None or end is None:
                continue
            start, end = start - offset, end - offset
            if start.year == end.year == year:
                continue
            other = start.year if start.year < year else end.year
            # Stations open only the source years. Grids open the nominal year first.
            wholly_shifted = start.year == end.year
            if station_only and wholly_shifted:
                required_years.discard(year)
            # An absent fringe is optional in intersection mode. In strict
            # mode the neighbouring file must supply any midpoints in range.
            boundary_sample = datetime(year, 1, 1) - half_step if other < year else datetime(year + 1, 1, 1) + half_step
            if (
                wholly_shifted
                or (strict and start <= boundary_sample <= end)
                or (root / f"{prefix}{other}{first.suffix}").is_file()
            ):
                required_years.add(other)
    required = [root / f"{prefix}{year}{first.suffix}" for year in sorted(required_years)]
    if allocation:
        from openbench.data.routing import validate_allocation_axes

        validate_allocation_axes(layout.lat, layout.lon, first, layout.step)
    for i, path in enumerate(required):
        if path == first:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Missing CaMa-Flood file {path}")
        if deep or path.suffix == ".bin" or i in (0, len(required) // 2, len(required) - 1):
            layout.check_compatible(inspect_file(path, sample=not deep, allow_partial=allow_partial), path)
    return dict(
        prefix=prefix,
        suffix="",
        varname=field,
        varunit=unit,
        data_groupby="Year",
        tim_res=layout.resolution,
        grid_res=round(layout.step, 8),
        cama_format=first.suffix[1:],
    )


class _BinaryGrid:
    """Map just the requested block. Passing a memmap to Dask directly copies it."""

    ndim = 3

    def __init__(self, path, shape):
        import numpy as np

        self.path = path
        self.shape = shape
        self.dtype = np.dtype("<f4")

    def __getitem__(self, key):
        import numpy as np

        raw = np.memmap(self.path, dtype=self.dtype, mode="r", shape=self.shape)
        block = np.array(raw[key], copy=True)
        block[block == np.float32(1e20)] = np.nan
        return block


def open_native(path, *, processor=None, points=None, allow_partial: bool | None = None):
    path = Path(path)
    if points is not None:
        layout, indexers = points
        if processor is not None or not path.stem.endswith(str(layout.year)):
            raise ValueError(f"Conflicting CaMa-Flood station layout for {path}")
        return _read(path, layout, indexers)
    if allow_partial is None:
        allow_partial = bool(processor is not None and getattr(processor, "date_range", None))
    layout = inspect_file(path, allow_partial=allow_partial)
    if processor is None:
        return _read(path, layout)
    from openbench.data.native_intervals import regular_station_grid

    grid = regular_station_grid(processor, layout, path)
    indexers = processor._station_grid_indexers(grid, "sim", "lat", "lon", "lat", "lon")
    from openbench.data.cama_pairs import combine, expand

    indexers, plan = expand(processor, grid, indexers)
    return combine(_read(path, layout, indexers), plan)


def _read(path, layout, indexers=None):
    """Read a lazy grid or just the selected paired rows and columns."""
    import numpy as np
    import xarray as xr
    from openbench.data.native_intervals import interval_bounds
    from openbench.util._nc_paths import open_nc_dataset

    if indexers is not None and not indexers:
        return xr.Dataset()
    field = _field(path)
    dates = layout.time()
    chunks = dict(time=32, lat=128, lon=128)
    source = None
    if path.suffix == ".nc":
        source = open_nc_dataset(
            xr.open_dataset,
            path,
            decode_times=False,
            decode_timedelta=False,
            cache=False,
            chunks=None if indexers is not None else chunks,
        )
    else:
        shape = (layout.count, len(layout.lat), len(layout.lon))
        if indexers is not None:
            raw = np.memmap(path, dtype="<f4", mode="r", shape=shape)
        else:
            import dask.array as da

            raw = da.from_array(
                _BinaryGrid(path, shape),
                chunks=tuple(chunks.values()),
                name=False,
                asarray=False,
                meta=np.empty((0, 0, 0), dtype="f4"),
            )
        ds = xr.Dataset(
            {field: (("time", "lat", "lon"), raw)}, coords={"time": dates, "lat": layout.lat, "lon": layout.lon}
        )
    try:
        if source is not None:
            ds = source[[field]].assign_coords(time=dates)
        ds = ds.assign_coords(time_bnds=(("time", "bnds"), interval_bounds(dates, layout.resolution)))
        ds.time.attrs["bounds"] = "time_bnds"
        if indexers is not None:
            ds = ds.isel(indexers).load()
            if source is None:
                ds[field] = ds[field].where(ds[field] != np.float32(1e20))
        ds[field].attrs["units"] = _FIELDS[field][1]
        if source is not None and indexers is None:
            ds.set_close(source.close)
            source = None
        return ds
    finally:
        if source is not None:
            source.close()


def extract_stations(processor, params, fmt):
    """Read paired native cells before temporal aggregation, with bounded station batches."""
    from functools import partial

    from openbench.data._processing_selection import open_field_dataset
    from openbench.data.native_intervals import extract_regular_stations
    from openbench.data.time_position import project_time_shift, source_years
    from openbench.data.time_utils import comparison_time_freq

    years = range(processor.minyear, processor.maxyear + 1)
    if not years:
        raise ValueError("No native CaMa-Flood years selected")
    # Validate all years before writing a station. Reuse the checked headers across batches.
    files = {}
    first = None
    allow_partial = bool(getattr(processor, "date_range", None))
    shift = project_time_shift(processor, "sim", params["tim_res"])
    inputs = source_years(processor.minyear, processor.maxyear, getattr(processor, "date_range", None), shift)
    if not inputs:
        raise ValueError(f"No native CaMa-Flood years in date_range {processor.date_range}")
    for year in inputs:
        path = Path(params["data_dir"]) / f"{params['prefix']}{year}.{fmt}"
        if year not in years and not path.is_file():
            continue
        layout = inspect_file(path, allow_partial=allow_partial)
        if first is None:
            first = layout
            if comparison_time_freq(layout.resolution) != comparison_time_freq(params["tim_res"]):
                raise ValueError(f"{path}: expected {params['tim_res']}, got {layout.resolution}")
        else:
            first.check_compatible(layout, path)
        files[year] = path, layout
    if not files:
        raise FileNotFoundError(
            f"No CaMa-Flood files for source years {inputs[0]}-{inputs[-1]} in {params['data_dir']}"
        )
    extract_regular_stations(
        processor,
        params,
        files,
        partial(open_field_dataset, cama_format=fmt),
        "CaMa-Flood",
    )
