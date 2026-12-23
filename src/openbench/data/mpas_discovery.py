"""Inspect native MPAS and companion CoLM streams without reading data fields."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import os
import re

from openbench.data.coordinates import is_metadata_name, is_metadata_path, sample_grid_spacing
from openbench.data.routing import is_colm_history, is_routing_prefix
from openbench.util._nc_paths import open_nc_header

_STAMP = r"\d{4}(?:-?\d\d(?:-?\d\d(?:[_T]\d\d[:.]?\d\d[:.]?\d\d)?)?)?"
_ATMOS = re.compile(rf"(?:diag|history)\.{_STAMP}\.nc")
_RIVER = r"(?:.+_)?hist_(?:unitcat(?:_setgrid)?|cama)_"


def is_native_filename(name: str) -> bool:
    return bool(_ATMOS.fullmatch(name))


def filename_time(path, info) -> datetime | None:
    """Return a filename's calendar anchor, or None for an undated aggregate."""
    prefix, suffix = info["prefix"], info.get("suffix", "") + ".nc"
    if not path.name.startswith(prefix) or not path.name.endswith(suffix):
        raise ValueError(f"Unexpected MPAS filename {path}")
    stamp = path.name[len(prefix) : -len(suffix)]
    if not stamp:
        return None
    digits = re.sub(r"[-_.:T]", "", stamp)
    if not re.fullmatch(_STAMP, stamp):
        raise ValueError(f"Invalid MPAS timestamp in {path}")
    return datetime(
        int(digits[:4]),
        int(digits[4:6] or 1),
        int(digits[6:8] or 1),
        int(digits[8:10] or 0),
        int(digits[10:12] or 0),
        int(digits[12:14] or 0),
    )


def _clock(row, path):
    try:
        text = row if isinstance(row, str) else row.tobytes().decode("ascii")
        text = text.strip(" \0")
        if len(text) != 19:
            raise ValueError("Expected full date and time")
        return datetime.fromisoformat(text.replace(".", ":"))
    except (AttributeError, ValueError) as exc:
        raise ValueError(f"Invalid MPAS xtime in {path}") from exc


def read_xtime(nc, path=None, *, limit=None) -> list[datetime]:
    """Decode MPAS character rows or vlen strings in file order."""
    if "xtime" not in nc.variables:
        raise ValueError(f"Missing MPAS xtime in {path}")
    var = nc["xtime"]
    if not var.ndim or len(var) == 0:
        raise ValueError(f"Empty MPAS xtime in {path}")
    rows = [var[0]] if len(var) == 1 else var[:limit]
    dates: list[datetime] = []
    for row in rows:
        date = _clock(row, path)
        if date.tzinfo or (dates and date <= dates[-1]):
            raise ValueError(f"Invalid or non-increasing MPAS xtime in {path}")
        dates.append(date)
    return dates


def _templates(root, selected=None):
    from xml.etree import ElementTree

    path = root / "streams.atmosphere"
    if not path.is_file():
        return {}
    try:
        streams = ElementTree.parse(path).getroot()
    except ElementTree.ParseError as exc:
        raise ValueError(f"Corrupted MPAS streams XML {path}: {exc}") from exc
    layouts = {}
    for stream in streams:
        template = Path(stream.get("filename_template", ""))
        name = stream.get("name", template.name.split(".", 1)[0])
        name = {"diagnostics": "diag", "output": "history"}.get(name, name)
        if selected is not None and name not in selected:
            continue
        if name not in {"diag", "history"} or template.suffix != ".nc":
            continue
        folder = template.parent
        if folder.is_absolute():
            if not folder.resolve().is_relative_to(root):
                continue
            folder = folder.relative_to(root)
        if ".." in folder.parts or "$" in str(folder):
            continue
        prefix, _, rest = template.stem.partition("$Y")
        suffix = rest.rsplit("$", 1)[-1][1:] if "$" in rest else rest
        if name in layouts:
            raise ValueError(f"Ambiguous MPAS {name} templates in {path}")
        layouts[name] = dict(prefix=prefix, suffix=suffix, sub_dir=str(folder), interval=stream.get("output_interval"))
    return layouts


def has_native_snapshots(root: Path) -> bool:
    """Avoid stat calls per file for large remote MPAS directories."""
    if not (root / "streams.atmosphere").is_file():
        return False
    try:
        names = os.listdir(root)
        if any(is_native_filename(name) for name in names):
            return True
        for layout in _templates(root).values():
            directory = root / layout["sub_dir"]
            if directory.is_dir():
                pattern = _pattern(layout["prefix"], layout["suffix"])
                if any(pattern.fullmatch(name) for name in (names if directory == root else os.listdir(directory))):
                    return True
    except (ValueError, OSError):
        # Let _build_case handle malformed streams.atmosphere or unreadable dirs per case.
        return True
    return False


class AmbiguousRiverlakeError(ValueError):
    """Raised when multiple MPAS riverlake stream candidates match in a case directory."""

    def __init__(self, message: str, candidates: dict):
        super().__init__(message)
        self.candidates = candidates


def _pattern(prefix, suffix):
    start = re.escape(prefix) if prefix is not None else _RIVER
    return re.compile(rf"({start})({_STAMP}|){re.escape(suffix)}\.nc")


def _nml(path):
    import f90nml
    from openbench.config._legacy_text import read_legacy_text

    return {k: v for group in f90nml.reads(read_legacy_text(path)).values() for k, v in group.items()}


def _river_folders(root, names):
    lands = [root / name for name in names if name == "land" or name.startswith("land-")]
    folders: dict[Path, str | None] = {folder: None for land in lands for folder in land.glob("*/history")}
    nmls = [land / "colm.nml" for land in lands] + [root / "colm.nml"]
    if (root / "namelist.atmosphere").is_file():
        configured = _nml(root / "namelist.atmosphere").get("config_colm_namelist")
        if configured:
            nmls.append(root / configured)
    for nml in dict.fromkeys(nmls):
        if not nml.resolve().is_relative_to(root) or not nml.is_file():
            continue
        settings = _nml(nml)
        freq = str(settings.get("def_hist_freq", "")).strip().upper()
        hint = {"HOURLY": "Hour", "DAILY": "Day", "MONTHLY": "Month", "YEARLY": "Year"}.get(freq)
        for folder in nml.parent.glob("*/history"):
            folders[folder] = hint
        history = settings.get("def_dir_history")
        if not history and settings.get("def_dir_output") and settings.get("def_case_name"):
            history = Path(settings["def_dir_output"]) / settings["def_case_name"] / "history"
        if history:
            folder = (root / history).resolve()
            if folder.is_relative_to(root) and folder.is_dir():
                folders[folder] = hint
    return folders


def _resolution(seconds):
    days = seconds / 86400
    if 28 <= days <= 32:
        return "Month"
    if 360 <= days <= 366:
        return "Year"
    return {1: "Hour", 3: "3Hour", 6: "6Hour", 24: "Day"}.get(seconds / 3600)


def _inspect(root, name, files, prefix, suffix, grouping, hint, *, fallback=None):
    import netCDF4
    import numpy as np

    info = dict(
        sub_dir=files[0].parent.relative_to(root).as_posix(),
        prefix=prefix,
        suffix=suffix,
        data_groupby=grouping,
        files=files,
    )
    variables = None
    intervals: list[timedelta] = []
    single_times = []
    for i in dict.fromkeys((0, min(1, len(files) - 1), len(files) - 1)):
        path = files[i]
        with open_nc_header(netCDF4.Dataset, path) as nc:
            if name != "riverlake":
                if "nCells" not in nc.dimensions or "xtime" not in nc.variables:
                    if variables is None:
                        return None
                    raise ValueError(f"Inconsistent MPAS header in {path}")
                dates = read_xtime(nc, path, limit=3)
                count = len(nc["xtime"])
                start = filename_time(path, info)
                first = dates[0]
                if count > 1 and grouping in {"Year", "Month"}:
                    first = datetime(first.year, first.month if grouping == "Month" else 1, 1)
                elif count > 1 and len(path.stem) - len(prefix) - len(suffix) in {8, 10}:
                    first = datetime(first.year, first.month, first.day)
                if start != first and (count == 1 or start is not None):
                    raise ValueError(f"MPAS xtime disagrees with filename in {path}")
                if not i:
                    info.update(first_time=dates[0], multi_record=False)
                    if count > 1 and grouping == "Day":
                        span_end = first + count * (dates[1] - dates[0])
                        if first.day == 1 and span_end.day == 1:
                            months = (span_end.year - first.year) * 12 + span_end.month - first.month
                            info["data_groupby"] = {1: "Month", 12: "Year"}.get(months, grouping)
                info["multi_record"] |= count > 1
                if i == len(files) - 1:
                    info["last_time"] = dates[-1] if count <= 3 else _clock(nc["xtime"][-1], path)
                    if count > 3 and info["last_time"] <= dates[-1]:
                        raise ValueError(f"Invalid final MPAS xtime in {path}")
            else:
                if "time" not in nc.variables or nc["time"].ndim != 1 or not len(nc["time"]):
                    raise ValueError(f"Missing riverlake time in {path}")
                if i == 0:
                    lat_step = sample_grid_spacing(nc, ("lat_ucat", "lat_cama"))
                    lon_step = sample_grid_spacing(nc, ("lon_ucat", "lon_cama"))
                    if lat_step and lat_step == lon_step:
                        info["native_spacing"] = lat_step
                time = nc["time"]
                values = time[:3]
                if np.ma.is_masked(values) or not getattr(time, "units", None):
                    raise ValueError(f"Invalid riverlake time in {path}")
                dates = netCDF4.num2date(values, time.units, calendar=getattr(time, "calendar", "standard"))
                # Unequal windows can have irregular labels. Only estimate the nominal
                # cadence here. Preparation checks every window and its actual duration.
                steps = {_resolution((b - a).total_seconds()) for a, b in zip(dates, dates[1:])}
                if len(steps) != 1 or None in steps:
                    from openbench.data.time_coverage import endpoint_bounds

                    bounds = endpoint_bounds(nc, time)
                    if bounds:
                        intervals.append((bounds[-1][1] - bounds[0][0]) / len(time))
                        dates = []
            if len(dates) == 1 and i < 3:
                single_times.append(dates[0])
            intervals.extend(b - a for a, b in zip(dates, dates[1:]))
            variables = set(nc.variables) if variables is None else variables.intersection(nc.variables)
    if not intervals:
        intervals = [b - a for a, b in zip(single_times, single_times[1:])]
    resolutions = {_resolution(delta.total_seconds()) for delta in intervals}
    cadence = resolutions.pop() if len(resolutions) == 1 else None
    if not intervals:
        cadence = hint or (fallback(files[0].parent) if fallback else None)
    if not cadence:
        raise ValueError(f"Ambiguous or unsupported {name} frequency in {files[0].parent}")
    return dict(info, tim_res=cadence, variables=sorted(variables or ()))


def discover_mpas(root: Path, layouts=None, selected=None) -> dict:
    """Sample up to three headers per stream. Only automatic scans require an atmospheric stream."""
    root = root.resolve()
    layouts = {k.lower(): v for k, v in (layouts or {}).items()}
    templates = _templates(root, selected) if selected is None or {"diag", "history"}.intersection(selected) else {}
    folders = {}

    def filenames(folder):
        if folder not in folders:
            folders[folder] = sorted(name for name in os.listdir(folder) if not is_metadata_name(name))
        return folders[folder]

    def river_hint(folder):
        return _river_folders(root, filenames(root)).get(folder)

    streams: dict[str, dict] = {}
    for name in ("diag", "history", "riverlake"):
        if selected is not None and name not in selected:
            continue
        fallback = None
        locations: dict[Path, str | None]
        opts = {**templates.get(name, {}), **layouts.get(name, {})}
        if name == "riverlake":
            if selected is None and not streams:
                return {}
            if "sub_dir" in opts:
                folder = (root / opts["sub_dir"]).resolve()
                locations = {folder: None}
                # Only a singleton lacking a configured cadence needs the namelist.
                fallback = river_hint
            else:
                locations = _river_folders(root, filenames(root))
            default = None
        else:
            hint = {"01:00:00": "Hour", "03:00:00": "3Hour", "06:00:00": "6Hour", "1_00:00:00": "Day"}.get(
                opts.get("interval") or ""
            )
            locations = {(root / opts.get("sub_dir", ".")).resolve(): hint}
            default = name + "."
        prefix = opts.get("prefix", default)
        if name == "riverlake" and prefix and is_colm_history(prefix) and not is_routing_prefix(prefix):
            raise ValueError("Select a dedicated River & Lake Routing stream. CoLM main history may be interpolated.")
        suffix = opts.get("suffix", "")
        pattern = _pattern(prefix, suffix)
        candidates: dict[tuple[Path, str, str, str | None], list[Path]] = {}
        for folder, hint in locations.items():
            if is_metadata_path(folder):
                continue
            if not folder.resolve().is_relative_to(root):
                raise ValueError(f"MPAS {name} sub_dir outside case root: {folder}")
            if folder != root and not folder.is_dir():
                continue
            for filename in filenames(folder):
                match = pattern.fullmatch(filename)
                if match:
                    n = len(re.sub(r"\D", "", match[2]))
                    group = {0: "Single", 4: "Year", 6: "Month", 8: "Day", 14: "Day"}[n]
                    candidates.setdefault((folder, match[1], group, hint), []).append(folder / filename)
        if len(candidates) > 1 and opts.get("data_groupby"):
            wanted_group = str(opts["data_groupby"]).casefold()
            filtered = {k: v for k, v in candidates.items() if k[2].casefold() == wanted_group}
            if filtered:
                candidates = filtered
        if len(candidates) > 1:
            hint = " Set streams.riverlake.prefix to the desired routing output." if name == "riverlake" else ""
            message = f"Ambiguous {name} streams in {root}: {list(candidates)}.{hint}"
            if name == "riverlake":
                raise AmbiguousRiverlakeError(message, candidates)
            raise ValueError(message)
        if candidates:
            (_, prefix, group, hint), files = candidates.popitem()
            info = _inspect(root, name, files, prefix, suffix, group, opts.get("tim_res") or hint, fallback=fallback)
            if info:
                if name == "riverlake":
                    info["time_position"] = opts.get("time_position", "auto")
                for key in ("tim_res", "data_groupby"):
                    declared = opts.get(key)
                    if declared and declared.casefold() != info[key].casefold():
                        raise ValueError(f"MPAS {name}.{key}={declared} conflicts with {info[key]} in {files[0]}")
                streams[name] = info
    return streams
