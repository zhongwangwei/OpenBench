"""Data-file naming rules shared by preprocessing and the pre-run checks.

Preprocessing finds grid data files from a source's ``prefix``, ``suffix`` and
``data_groupby``. ``openbench check`` and ``openbench init`` use the same
functions, so a file name that preprocessing would not find is reported before
an evaluation starts instead of failing in the middle of it.
"""

from __future__ import annotations

import fnmatch
import glob
import logging
import os
import re
from calendar import isleap, monthrange
from collections.abc import Callable, Iterable
from functools import lru_cache
from typing import TypeVar

from openbench.data.routing import is_routing_prefix
from openbench.data.coordinates import (
    NC_SUFFIXES,
    glob_nc_pattern,
    is_metadata_name,
    is_metadata_path,
    is_nc_name,
    is_native_nc_name,
)

from openbench.util._nc_paths import open_nc_dataset

_DATED_DIRECTORY = re.compile(r"(\d{4})(?:[-_]\d{2}){0,2}")


def file_candidate_names(varname, fallbacks=()) -> list[str]:
    names = [varname] if isinstance(varname, str) else list(varname or [])
    names.extend(
        fallback.get("varname", "") if isinstance(fallback, dict) else getattr(fallback, "varname", "")
        for fallback in fallbacks or []
    )
    return [name for name in dict.fromkeys(names) if name]


def is_dated_directory(name: str) -> bool:
    """``YYYY``, ``YYYY-MM`` or ``YYYY_MM_DD`` with a plausible year (not e.g. ``1000`` or ``5000``)."""
    match = _DATED_DIRECTORY.fullmatch(name)
    return match is not None and 1800 <= int(match.group(1)) <= 2300


def _has_configured_name(path: str, names: set[str]) -> bool:
    """Whether ``path`` is one of ``names`` under the filesystem's own case rules.

    The names were once probed with ``lexists``, so a case-insensitive
    filesystem (macOS, SMB mounts) matched ``rain.nc`` for ``RAIN`` and a
    case-sensitive one did not. ``normcase`` folds case only on Windows.
    """
    basename = os.path.basename(path)
    if basename in names:
        return True
    folded = basename.casefold()
    directory = os.path.dirname(path)
    for name in names:
        if name.casefold() == folded:
            try:
                return os.path.samefile(path, os.path.join(directory, name))
            except OSError:
                return False
    return False


def prefix_candidates(prefix: str, prefix_fallback: Iterable[str] | None) -> list[str]:
    """Return the primary prefix followed by its ``prefix_fallback`` variants."""
    prefixes = [prefix]
    if is_routing_prefix(prefix):
        return prefixes
    if isinstance(prefix_fallback, str):  # a single fallback written without a list
        prefix_fallback = [prefix_fallback]
    for fallback in prefix_fallback or []:
        if prefix.endswith("_"):
            prefixes.append(prefix[:-1] + fallback)
        else:
            prefixes.append(prefix + fallback)
    return prefixes


def single_file_paths(dirx: str, prefix: str, suffix: str) -> list[str]:
    """Existing ``{prefix}{suffix}`` files for ``data_groupby: Single``, in extension order."""
    paths = []
    extensions = (*NC_SUFFIXES, "") if is_native_nc_name(f"{prefix}{suffix}") else NC_SUFFIXES
    for ext in extensions:
        path = os.path.join(dirx, f"{prefix}{suffix}{ext}")
        if not is_metadata_path(path) and os.path.exists(path):
            paths.append(path)
    return paths


def iter_netcdf_paths(dirx: str):
    """Walk supported files, following directory links without ancestor cycles.

    Hidden entries are skipped. Each directory is identified by ``(device,
    inode)`` once (one stat), and a link back to a directory on the current
    path is not entered; resolving every ancestor per directory instead cost
    hundreds of thousands of ``lstat`` calls on deep ``YYYY/MM/DD`` trees.
    """
    if is_metadata_path(dirx):
        return
    try:
        top = os.stat(dirx)
    except OSError:
        return
    stack = [(dirx, frozenset({(top.st_dev, top.st_ino)}))]
    while stack:
        current, ancestors = stack.pop()
        try:
            with os.scandir(current) as scanned:
                entries = list(scanned)
        except OSError:
            continue
        subdirectories = []
        for entry in entries:
            if entry.name.startswith(".") or is_metadata_name(entry.name):
                continue
            try:
                identity = entry.stat() if entry.is_dir() else None
                if identity is not None and not identity.st_ino:
                    # Windows DirEntry.stat() leaves st_ino/st_dev at 0; os.stat() fills them.
                    identity = os.stat(entry.path)
            except OSError:
                continue
            if identity is not None:
                key = (identity.st_dev, identity.st_ino)
                if key not in ancestors:
                    subdirectories.append((entry.path, ancestors | {key}))
            elif is_nc_name(entry.name):
                yield entry.path
        stack.extend(reversed(subdirectories))


def has_netcdf(directory, *, recursive: bool = False) -> bool:
    """True at the first NetCDF file; no full listing, sort or per-file stat."""
    if recursive:
        return next(iter_netcdf_paths(str(directory)), None) is not None
    if is_metadata_path(directory):
        return False
    try:
        with os.scandir(directory) as entries:
            return any(
                is_nc_name(entry.name) and not is_metadata_name(entry.name) and entry.is_file() for entry in entries
            )
    except OSError:
        return False


def netcdf_inventory(dirx: str) -> list[str]:
    """Read a tree once; callers may share this snapshot within one preflight.

    When ``dirx`` holds year folders with NetCDF files, the files directly in
    ``dirx`` and in those folders form the dataset. A sibling folder (such as
    another resolution) is a different branch: reading a year missing from the
    year folders out of it would mix branches, so it is left out.
    """
    return inventory_branches(dirx, sorted(iter_netcdf_paths(dirx)))


def inventory_branches(dirx: str, paths: list[str], *, stream: str | None = None) -> list[str]:
    # A named stream owns its directory and date partitions, not sibling streams below it.
    prefix = os.path.join(dirx, "")  # walked paths start with it; relpath per file was slow
    tops = []
    for path in paths:
        rest = path[len(prefix) :] if path.startswith(prefix) else os.path.relpath(path, dirx)
        head, sep, _tail = rest.partition(os.sep)
        tops.append(head if sep else None)
    dated = {top: is_dated_directory(top) for top in set(tops) if top is not None}
    if not stream and not any(dated.values()):
        return paths
    return [path for path, top in zip(paths, tops) if top is None or dated[top]]


def unread_folders(dirx: str) -> list[str]:
    """Folders of ``dirx`` holding NetCDF files that its year-folder layout leaves unread."""
    try:
        with os.scandir(dirx) as entries:
            children = sorted(
                entry.name
                for entry in entries
                if entry.is_dir() and not entry.name.startswith(".") and not is_metadata_name(entry.name)
            )
    except OSError:
        return []
    dated = [child for child in children if is_dated_directory(child)]
    if not any(has_netcdf(os.path.join(dirx, child), recursive=True) for child in dated):
        return []
    return [child for child in children if child not in dated and has_netcdf(os.path.join(dirx, child), recursive=True)]


def year_file_paths(
    dirx: str,
    prefix: str,
    year: int,
    suffix: str,
    *,
    inventory: list[str] | None = None,
    stream: str | None = None,
    direct_only: bool = False,
) -> list[str]:
    """Find yearly files in runtime priority order, then nested date directories.

    Keep the cheap direct-directory lookup for runtime reads. Recursive misses
    use one inventory instead of repeating a tree walk for every extension.
    """
    from fnmatch import fnmatch

    name_pattern = f"{glob.escape(prefix)}{year}*{glob.escape(suffix)}"

    def matches(path):
        name = os.path.basename(path)
        if not is_nc_name(name):
            return False
        stem = os.path.splitext(name)[0] if name.endswith(NC_SUFFIXES) else name
        return fnmatch(stem, name_pattern)

    var_files = []
    for directory in (dirx, os.path.join(dirx, str(year))):
        if inventory is None:
            var_files = glob_nc_pattern(os.path.join(directory, name_pattern + ".nc"))
        else:
            var_files = [
                path
                for path in inventory
                if os.path.normcase(os.path.normpath(os.path.dirname(path)))
                == os.path.normcase(os.path.normpath(directory))
                and matches(path)
            ]
        if var_files:
            break
    if not var_files and not direct_only:
        if inventory is None:
            inventory = netcdf_inventory(dirx)
        var_files = [path for path in inventory if matches(path)]
        if stream:
            var_files = inventory_branches(dirx, var_files, stream=stream)
    if var_files:
        pattern = re.compile(rf"^{re.escape(prefix)}{year}[^a-zA-Z]*{re.escape(suffix)}(?:\.nc4?)?$", re.IGNORECASE)
        var_files = [path for path in var_files if pattern.match(os.path.basename(path))]
    if not var_files and (prefix or suffix) and not direct_only:
        if inventory is None:
            inventory = netcdf_inventory(dirx)
        year_dir = re.compile(rf"^{year}(?:[-_](?:0[1-9]|1[0-2]))?(?:[-_](?:0[1-9]|[12]\d|3[01]))?$")
        names = {f"{prefix}{suffix}{ext}" for ext in NC_SUFFIXES}
        var_files = [
            path
            for path in inventory
            if any(year_dir.fullmatch(part) for part in os.path.relpath(path, dirx).split(os.sep)[:-1])
            and _has_configured_name(path, names)
        ]
        if stream:
            var_files = inventory_branches(dirx, var_files, stream=stream)
    return var_files


@lru_cache(maxsize=4096)
def _variable_names(path: str, _mtime_ns: int, _size: int) -> frozenset[str] | None:
    import xarray as xr

    try:
        with open_nc_dataset(xr.open_dataset, path, decode_times=False) as ds:
            return frozenset(str(name).lower() for name in ds.variables)
    except Exception as exc:
        # Cached too: an unreadable file is otherwise reopened for every year and variable.
        logging.debug("Could not read the variables of %s: %s", path, exc)
        return None


def variable_names(path: str) -> frozenset[str] | None:
    """Lower-cased variable names in a NetCDF header, or ``None`` when it cannot be read.

    Cached per file version (path, modification time and size).
    """
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return _variable_names(path, stat.st_mtime_ns, stat.st_size)


def compute_input_files(
    dirx: str,
    year: int | None,
    dependencies: Iterable[str],
    *,
    inventory: list[str] | None = None,
    read_names: Callable[[str], frozenset[str] | None] | None = None,
) -> list[str]:
    """Files holding the inputs of a compute expression, as preprocessing selects them.

    Candidates are the NetCDF files of the lookup's branch whose name contains
    ``year`` (any file for Single data). Returns ``[]`` unless every input is
    found in one of them.
    """
    dependencies = list(dict.fromkeys(dependencies))
    if not dependencies:
        return []
    if inventory is None:
        inventory = netcdf_inventory(dirx)
    selected, found = [], set()
    for path in inventory:
        if year is not None and not fnmatch.fnmatchcase(os.path.basename(path), f"*{year}*"):
            continue
        names = (read_names or variable_names)(path)
        if names is None:
            continue
        hits = [name for name in dependencies if name.lower() in names]
        if hits:
            selected.append(path)
            found.update(hits)
    return selected if set(dependencies) <= found else []


def annual_cache_prefix(variants: list[str]) -> str | None:
    """Recognize the reserved fallback for an annual archive, not model routing prefixes."""
    if len(variants) != 2:
        return None
    marker = variants[1][len(variants[0].removesuffix("_")) :]
    return variants[1] if re.fullmatch(r"_zenodo_(?:[a-z][a-z0-9]*_)*", marker) else None


def complete_native_year(
    paths: list[str], prefix: str, suffix: str, year: int, grouping: str, *, last_month: int = 12
) -> bool:
    """A native annual file or every distinct dated input for a calendar year."""
    if not paths:
        return False

    def dated_name(path):
        # year_file_paths also recognizes YYYY[-MM[-DD]]/prefix+suffix.nc.
        name = os.path.basename(path)
        stem, ext = os.path.splitext(name)
        if os.path.normcase(stem) == os.path.normcase(prefix + suffix):
            for part in reversed(os.path.normpath(os.path.dirname(path)).split(os.sep)):
                if part.startswith(str(year)) and _DATED_DIRECTORY.fullmatch(part):
                    return f"{prefix}{part}{suffix}{ext}"
        return name

    if len(paths) == 1 and dated_name(paths[0]) in {f"{prefix}{year}{suffix}{ext}" for ext in NC_SUFFIXES}:
        return True
    daily = grouping.lower() == "day" or (grouping.lower() not in {"month", "day"} and len(paths) > 12)
    if len(paths) != (365 + isleap(year) if daily else last_month):
        return False
    expected: set[tuple[str, ...]]
    if daily:
        date_part = r"(\d{2})[-_]?(\d{2})"
        expected = {
            (f"{month:02d}", f"{day:02d}") for month in range(1, 13) for day in range(1, monthrange(year, month)[1] + 1)
        }
    else:
        date_part = r"(\d{2})"
        expected = {(f"{month:02d}",) for month in range(1, last_month + 1)}
    pattern = re.compile(rf"{re.escape(prefix)}{year}[-_]?{date_part}{re.escape(suffix)}\.nc4?$", re.IGNORECASE)
    return {m.groups() for path in paths if (m := pattern.fullmatch(dated_name(path)))} == expected


def select_data_files(
    dirx: str,
    prefix: str,
    suffix: str,
    year: int | None,
    *,
    prefix_fallback: Iterable[str] | None = None,
    data_groupby: str = "year",
    candidate_varnames: Iterable[str] = (),
    dependencies: Iterable[str] = (),
    inventory: list[str] | None = None,
    named_matches: dict[str, list[str]] | None = None,
    stream: str | None = None,
    read_names: Callable[[str], frozenset[str] | None] | None = None,
) -> tuple[list[str], bool]:
    """Select named files or compute inputs using preprocessing's lookup order.

    ``named_matches`` optionally supplies the preflight's already indexed
    matches for this year, keyed by prefix. The boolean marks compute inputs.
    Unreadable headers remain permissive, leaving data errors to preprocessing.
    """
    candidates = {str(name).lower() for name in candidate_varnames if name}
    dependencies = list(dependencies)
    if stream and named_matches:
        named_matches = {name: inventory_branches(dirx, paths, stream=stream) for name, paths in named_matches.items()}
    if stream and dependencies and not prefix and not suffix:
        # A directory-only stream may supply its operands in separately named files.
        inventory = inventory_branches(dirx, netcdf_inventory(dirx) if inventory is None else inventory, stream=stream)
        stream = None
    prefixes = prefix_candidates(prefix, prefix_fallback)

    def groups_of(candidate: str) -> list[list[str]]:
        if year is None:
            return [[path] for path in single_file_paths(dirx, candidate, suffix)]
        if named_matches is not None and candidate in named_matches:
            return [named_matches[candidate]]
        return [year_file_paths(dirx, candidate, year, suffix, inventory=inventory, stream=stream)]

    if year is not None and not dependencies and annual_cache_prefix(prefixes) is not None:
        # The annual archive replaces an incomplete year, never a complete native one.
        # Use filenames only, even when checking the entire project offline.
        native = groups_of(prefix)[0]
        if complete_native_year(native, prefix, suffix, year, data_groupby):
            return native, False
        return groups_of(prefixes[1])[0] or native, False

    if candidates and len(prefixes) > 1:
        prefixes = [*prefixes[1:], prefixes[0]]
    if stream or not dependencies or is_routing_prefix(prefix):
        groups = [files for candidate in prefixes for files in groups_of(candidate) if files]
        if len(groups) <= 1:
            # One candidate group is used whatever its variables (there is no
            # compute input to prefer), so its headers need not be opened.
            return (groups[0] if groups else []), False
        grouped: Iterable[list[list[str]]] = [groups]
    else:
        grouped = (groups_of(candidate) for candidate in prefixes)
    first_matches: list[str] = []
    for groups in grouped:
        for files in groups:
            if not files:
                continue
            if not first_matches:
                first_matches = files
            if not candidates:
                return files, False
            inspected = False
            for path in files[:3]:
                names = (read_names or variable_names)(path)
                if names is None:
                    continue
                inspected = True
                if candidates & names:
                    return files, False
            if not inspected:
                return files, False
    if stream:
        return first_matches, False
    compute_files = compute_input_files(dirx, year, dependencies, inventory=inventory, read_names=read_names)
    return (compute_files, True) if compute_files else (first_matches, False)


def year_matches(
    dirx: str,
    prefix: str,
    suffix: str,
    years: Iterable[int],
    prefix_fallback: Iterable[str] | None = None,
    *,
    inventory: list[str] | None = None,
) -> dict[int, list[str]]:
    """The files preprocessing reads for each year: those of the first prefix that matches, or ``[]``."""
    prefix = prefix or ""
    suffix = suffix or ""
    prefixes = prefix_candidates(prefix, prefix_fallback)
    if inventory is None:
        inventory = netcdf_inventory(dirx)
    requested_years = list(dict.fromkeys(years))
    # Index the relevant filenames once. Rechecking a large inventory for each
    # missing year was expensive even after the filesystem walk was shared.
    year_texts = {str(year): year for year in requested_years}
    dated_directory = re.compile(r"^(\d+)(?:[-_](?:0[1-9]|1[0-2]))?(?:[-_](?:0[1-9]|[12]\d|3[01]))?$")
    inventories = {}
    for candidate in prefixes:
        normalized_prefix = os.path.normcase(candidate)
        normalized_suffix = os.path.normcase(suffix)
        exact_names = {f"{candidate}{suffix}{ext}" for ext in NC_SUFFIXES}
        exact_folded = {name.casefold() for name in exact_names}
        by_year: dict[int, list[str]] = {year: [] for year in requested_years}
        for path in inventory:
            basename = os.path.basename(path)
            stem = os.path.normcase(os.path.splitext(basename)[0] if basename.endswith(NC_SUFFIXES) else basename)
            matches = set()
            if stem.startswith(normalized_prefix) and stem.endswith(normalized_suffix):
                tail = stem[len(normalized_prefix) :]
                matches = {year for text, year in year_texts.items() if tail.startswith(text)}
            if (
                (candidate or suffix)
                and basename.casefold() in exact_folded
                and _has_configured_name(path, exact_names)
            ):
                for part in os.path.relpath(path, dirx).split(os.sep)[:-1]:
                    match = dated_directory.fullmatch(part)
                    if match and match.group(1) in year_texts:
                        matches.add(year_texts[match.group(1)])
            for year in matches:
                by_year[year].append(path)
        inventories[candidate] = by_year
    found: dict[int, list[str]] = {}
    for year in requested_years:
        found[year] = []
        for candidate in prefixes:
            files = year_file_paths(dirx, candidate, year, suffix, inventory=inventories[candidate][year])
            if files:
                found[year] = files
                break
    return found


def missing_data_files(
    dirx: str,
    prefix: str,
    suffix: str,
    data_groupby: str,
    years: Iterable[int],
    prefix_fallback: Iterable[str] | None = None,
    *,
    inventory: list[str] | None = None,
    matches: dict[int, list[str]] | None = None,
) -> list[str]:
    """Describe each file preprocessing would look for and not find.

    ``years`` are the years to probe for groupings other than Single; Single
    needs its one file regardless. Returns an empty list when every probe
    finds a file under the primary prefix or one of its fallbacks.
    ``matches`` reuses an earlier :func:`year_matches` result.
    """
    prefix = prefix or ""
    suffix = suffix or ""
    if str(data_groupby or "").strip().lower() == "single":
        if any(single_file_paths(dirx, candidate, suffix) for candidate in prefix_candidates(prefix, prefix_fallback)):
            return []
        return [os.path.join(dirx, f"{prefix}{suffix}.nc")]
    if matches is None:
        matches = year_matches(dirx, prefix, suffix, years, prefix_fallback, inventory=inventory)
    return [os.path.join(dirx, f"{prefix}{year}*{suffix}.nc") for year, files in matches.items() if not files]


_YearKey = TypeVar("_YearKey", bound=int | None)  # None represents a Single binding.


def mixed_branches(
    dirx: str,
    matches: dict[_YearKey, list[str]],
    *,
    dependencies: Iterable[str] | None = None,
    read_names: Callable[[str], frozenset[str] | None] | None = None,
) -> dict[_YearKey, tuple[tuple[str, ...], bool]]:
    """Years whose files come from several folders of ``dirx``, and whether a file name repeats.

    Files directly in ``dirx`` and year folders form one layout; any other
    top-level folder, such as another resolution, is a branch of its own. The
    recursive lookup reads the files of all branches of a year together.
    For compute inputs, only branches providing an overlapping dependency
    conflict; complementary inputs may legitimately use the same filename.
    """
    prefix = os.path.join(dirx, "")
    dated: dict[str, bool] = {}

    def branch_of(path: str) -> str:
        rest = path[len(prefix) :] if path.startswith(prefix) else os.path.relpath(path, dirx)
        head, sep, _tail = rest.partition(os.sep)
        if not sep:
            return "."
        if head not in dated:
            dated[head] = is_dated_directory(head)
        return "." if dated[head] else head

    dependency_names = None if dependencies is None else {str(name).lower() for name in dependencies}
    mixed = {}
    for year, files in matches.items():
        file_branches = [branch_of(path) for path in files]
        if len(set(file_branches)) < 2:
            continue
        branches: dict[str, dict[str, set[str]]] = {}
        for path, branch in zip(files, file_branches):
            inputs = {"*"}
            if dependency_names is not None:
                names = (read_names or variable_names)(path)
                # An unreadable header may hold any input, so it may overlap.
                inputs = dependency_names if names is None else dependency_names & names
            for name in inputs:
                branches.setdefault(branch, {}).setdefault(name, set()).add(os.path.normcase(os.path.basename(path)))
        conflicting: set[str] = set()
        repeated = False
        items = list(branches.items())
        for index, (left, left_inputs) in enumerate(items):
            for right, right_inputs in items[index + 1 :]:
                overlap = left_inputs.keys() & right_inputs.keys()
                if overlap:
                    conflicting.update((left, right))
                    repeated = repeated or any(left_inputs[name] & right_inputs[name] for name in overlap)
        if conflicting:
            mixed[year] = (tuple(sorted(conflicting)), repeated)
    return mixed


def filter_files_by_date_range(paths: list[str], date_range, *, data_groupby: str | None = None) -> list[str]:
    """Conservatively prune filename-dated NetCDF lists to a padded ``date_range``.

    Adds ±1 day padding for day/hour-named files and ±1 month padding for
    month-named files to cover interval boundaries and UTC offsets. For
    ``Day`` files, including timestamped WRF files, keep the nearest earlier file date
    if there is no file labelled with the preceding day. When ``data_groupby`` is
    ``Month`` or ``Year``, a day-labelled filename (such as a month-start
    ``20120101``) is interpreted as covering the full month or year. Year-named
    files, range-named files (multiple date tokens), and undated files are
    always kept. Falls back to the original list if pruning would leave no
    files.
    """
    if not date_range or len(date_range) != 2 or len(paths) <= 1:
        return paths
    groupby = str(data_groupby or "").strip().lower()
    if groupby == "single":
        return paths

    import calendar
    from datetime import date

    import pandas as pd

    from openbench.data.registry._filename_dates import _date_granularity, _iter_date_tokens

    try:
        start_ts = pd.Timestamp(str(date_range[0]).strip())
        end_ts = pd.Timestamp(str(date_range[1]).strip())
    except (ValueError, TypeError):
        return paths
    if pd.isna(start_ts) or pd.isna(end_ts):
        return paths
    if start_ts.tzinfo is not None:
        start_ts = start_ts.tz_convert("UTC").tz_localize(None)
    if end_ts.tzinfo is not None:
        end_ts = end_ts.tz_convert("UTC").tz_localize(None)
    if end_ts < start_ts:
        return paths

    day_start = (start_ts - pd.Timedelta(days=1)).date()
    day_end = (end_ts + pd.Timedelta(days=1)).date()
    month_start = (start_ts.replace(day=1) - pd.DateOffset(months=1)).date()
    month_end = (end_ts.replace(day=1) + pd.DateOffset(months=2) - pd.Timedelta(days=1)).date()

    filtered: list[str] = []
    previous_day = None
    previous_files: list[str] = []
    for path in paths:
        name = os.path.basename(path)
        matches = list(_iter_date_tokens(name))
        if len(matches) != 1:
            filtered.append(path)
            continue
        match = matches[0]
        gran = _date_granularity(match)
        try:
            year = int(match.group("year"))
            if gran == "day":
                if groupby == "month":
                    month = int(match.group("month"))
                    m_start = date(year, month, 1)
                    m_end = date(year, month, calendar.monthrange(year, month)[1])
                    if m_end >= month_start and m_start <= month_end:
                        filtered.append(path)
                elif groupby == "year":
                    if date(year, 12, 31) >= day_start and date(year, 1, 1) <= day_end:
                        filtered.append(path)
                else:
                    file_day = date(year, int(match.group("month")), int(match.group("day")))
                    # A day-labelled file can span several days, including the last total before the window.
                    if groupby == "day" and file_day <= day_start:
                        if previous_day is None or file_day > previous_day:
                            previous_day = file_day
                            previous_files.clear()
                        if file_day == previous_day:
                            previous_files.append(path)
                    if day_start <= file_day <= day_end:
                        filtered.append(path)
            elif gran == "month":
                if groupby == "year":
                    if date(year, 12, 31) >= month_start and date(year, 1, 1) <= month_end:
                        filtered.append(path)
                else:
                    month = int(match.group("month"))
                    m_start = date(year, month, 1)
                    m_end = date(year, month, calendar.monthrange(year, month)[1])
                    if m_end >= month_start and m_start <= month_end:
                        filtered.append(path)
            else:
                filtered.append(path)
        except (TypeError, ValueError):
            filtered.append(path)
    if filtered and previous_day is not None and previous_day < day_start:
        keep = set(filtered).union(previous_files)
        return [path for path in paths if path in keep]
    return filtered or paths
