"""Auto-scan station simulation directories to generate station lists.

Supports three directory layouts:

1. Flat (one NC per site):  root_dir/{any_name}.nc  — each file is one station
2. Nested single:           root_dir/{site_id}/{single_file}.nc
3. Nested multi (raw):      root_dir/{site_id}/*.nc or root_dir/{site_id}/history/*.nc
                            — multiple time-step files per site, needs merging

Detection logic:
  - Root has NC files directly → flat
  - Root has subdirectories, each with exactly 1 NC → nested single (no merge)
  - Root has subdirectories, each with >1 NC → nested multi (merge needed)
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from openbench.data._station_header import MixedStationLayout, StationMetadata as StationMetadata
from openbench.data.coordinates import glob_nc as _glob_nc, is_metadata_name, valid_station_location
from openbench.util.netcdf import write_netcdf_atomic as _write_netcdf_atomic
from openbench.util.station_ids import read_station_csv, station_id_key

from openbench.util._nc_paths import open_nc_dataset

if TYPE_CHECKING:
    import xarray as xr

logger = logging.getLogger(__name__)


def _open_mfdataset_chunked(*args, **kwargs):
    from openbench.util.dataset_loader import open_mfdataset

    return open_mfdataset(*args, **kwargs)


def _same_location(a: tuple[float, float], b: tuple[float, float]) -> bool:
    # Allow equivalent longitude conventions and float32 rounding.
    return abs((a[0] - b[0] + 180) % 360 - 180) <= 1e-4 and abs(a[1] - b[1]) <= 1e-4


def _coords_from_dataset(ds: xr.Dataset) -> tuple[float, float]:
    lon = _extract_scalar(ds, ["lon", "longitude", "LON", "LONGITUDE", "x"])
    lat = _extract_scalar(ds, ["lat", "latitude", "LAT", "LATITUDE", "y"])
    if lon is None or lat is None or not valid_station_location(lon, lat):
        raise ValueError("Cannot find lon/lat in station dataset")
    return lon, lat


def station_metadata(ds: xr.Dataset) -> StationMetadata:
    """Read site coordinates and validate the decoded time axis independently."""
    try:
        coords = _coords_from_dataset(ds)
    except (ValueError, TypeError, IndexError, OSError, RuntimeError):
        coords = None
    try:
        years = _dataset_year_range(ds)
    except (ValueError, TypeError, IndexError, OverflowError, OSError, RuntimeError):
        # Legacy files without dates can use the filename or a site table.
        # Neither can repair holes in a declared CF clock.
        if "time" in ds.variables and (
            np.issubdtype(ds["time"].dtype, np.datetime64)
            or "since" in str(ds["time"].encoding.get("units", "")).lower()
        ):
            raise
        years = None
    return StationMetadata(coords, years)


def station_clock_kinds(axis, variables):
    """A station list covers every field, including point samples sharing interval bounds."""
    from openbench.data.time_position import variable_position

    exclude = {
        axis.name,
        getattr(axis, "bounds", ""),
        "time_bnds",
        "time_bounds",
        "history_window_seconds",
        "history_window_end_minutes",
    }
    kinds = set()
    for name, var in variables.items():
        if name in exclude or axis.name not in (var.dims if hasattr(var, "dims") else var.dimensions):
            continue
        kinds.add(variable_position("auto", cell_methods=getattr(var, "cell_methods", "")))
        if len(kinds) == 2:
            break
    return kinds


def station_clock(ds: xr.Dataset, *, position="auto", tim_res=None, kinds=None) -> xr.Dataset:
    """Measure the represented dates without rewriting the native station file."""
    from openbench.data.time_position import apply_time_position

    if "time" not in ds.coords or not hasattr(ds.time, "dt") or ds.time.isnull().any():
        return ds
    try:
        if position == "auto":
            kinds = station_clock_kinds(ds.time, ds.data_vars) if kinds is None else kinds
            if kinds == {"instant"}:
                return ds
        result = apply_time_position(ds, position=position, tim_res=tim_res)
        if position == "auto" and "instant" in kinds and result is not ds:
            result = result.assign_coords(_ob_point_time=("time", ds.time.values))
        return result
    except ValueError as exc:
        if position != "auto":
            raise
        logger.debug("Using native station dates for preview: %s", exc)
        return ds


def _read_metadata(path: Path, **clock) -> StationMetadata:
    import xarray as xr

    from openbench.data.registry.scanner import detect_open_data_type

    with open_nc_dataset(xr.open_dataset, path, decode_timedelta=False) as ds:
        if detect_open_data_type(ds, xarray=True) == "grid":
            raise MixedStationLayout(f"Found a grid among station files: {path}")
        return station_metadata(station_clock(ds, **clock))


def scan_station_sim_dir(
    root_dir: str,
    output_dir: str | None = None,
    num_workers: int = 4,
    return_dropped: bool = False,
    *,
    metadata_by_path: dict[Path, StationMetadata] | None = None,
    read_single: Callable[[Path], StationMetadata | None] | None = None,
    is_excluded: Callable[[Path], bool] | None = None,
    progress: Callable[[str], None] | None = None,
    clock: dict | None = None,
):
    """Scan a station simulation directory and return a station list DataFrame.

    Auto-detects the directory layout and generates a station list with
    columns: ID, sim_lon, sim_lat, use_syear, use_eyear, sim_dir.

    Args:
        root_dir: Path to station simulation data directory.
        output_dir: Where to write merged files (only for multi-file sites).
                    If None, merges into root_dir itself.
        num_workers: Parallel workers for merging.
        return_dropped: If True, return ``(df, dropped_site_ids)`` so callers
            can decide whether to fail on partial results.
        metadata_by_path: Validated metadata from the same discovery pass.
        read_single: Optional lookup for single-file sites missing from the discovery sample.
        is_excluded: Apply discovery exclusions before inspecting or deduplicating sites.
        progress: Optional progress callback executed by the parent process.
        clock: Native position and cadence for station year selection.

    Returns:
        DataFrame with station metadata, or a tuple of ``(df, dropped)`` when
        ``return_dropped`` is set.
    """
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Station sim directory not found: {root_dir}")

    metadata = _load_station_metadata(root)
    files = _glob_nc(root)
    if clock and not read_single:
        from functools import partial

        read_single = partial(_read_metadata, **clock)
    if files:
        df, dropped = _scan_flat(files, metadata, metadata_by_path or {}, progress, read_single)
    else:
        df, dropped = _scan_nested(
            root,
            merge_dir=Path(output_dir) if output_dir else root,
            num_workers=num_workers,
            metadata=metadata,
            metadata_by_path=metadata_by_path or {},
            progress=progress,
            read_single=read_single,
            is_excluded=is_excluded,
            clock=clock or {},
        )

    if return_dropped:
        return df, dropped
    return df


# ---------------------------------------------------------------------------
# Flat: root_dir/*.nc
# ---------------------------------------------------------------------------

# Common station file patterns:
#   sim_{site_id}_{syear}_{eyear}.nc
#   {prefix}_{site_id}_{syear}_{eyear}.nc
#   {site_id}_{syear}_{eyear}.nc
#   {site_id}.nc  (no year in name — read from file)
_PATTERN_WITH_YEARS = re.compile(
    r"^(?:.+_)?([A-Za-z]{2}[-_][A-Za-z0-9]+)_(\d{4})(?:[-_]?)(\d{4})\.nc4?$", re.IGNORECASE
)
_PATTERN_ID_ONLY = re.compile(r"^(?:sim_)?([A-Za-z]{2}[-_][A-Za-z0-9]+)\.nc4?$", re.IGNORECASE)


def _scan_flat(
    nc_files: list[Path],
    metadata: pd.DataFrame | None,
    metadata_by_path: dict[Path, StationMetadata],
    progress: Callable[[str], None] | None,
    read_single: Callable[[Path], StationMetadata | None] | None,
) -> tuple[pd.DataFrame, list[str]]:
    """Scan flat directory of station NC files."""
    logger.info("Scanning %d station files in flat directory", len(nc_files))

    records = []
    dropped: list[str] = []
    for i, nc_path in enumerate(nc_files, 1):
        cached = metadata_by_path.get(nc_path)
        if cached is None and read_single:
            cached = read_single(nc_path)
        record = _parse_station_file(nc_path, metadata=metadata, cached=cached)
        if progress:
            progress(f"Scanning stations {i}/{len(nc_files)}")
        if record:
            records.append(record)
        else:
            dropped.append(nc_path.stem)

    if not records:
        raise FileNotFoundError(f"No valid station NC files found in {nc_files[0].parent}")

    df = pd.DataFrame(records)
    logger.info("Found %d stations (%d dropped)", len(df), len(dropped))
    return df, dropped


def _station_filename(path: Path) -> tuple[str, tuple[int, int] | None]:
    m = _PATTERN_WITH_YEARS.match(path.name)
    if m:
        return m.group(1), (int(m.group(2)), int(m.group(3)))
    m = _PATTERN_ID_ONLY.match(path.name)
    return m.group(1) if m else path.stem, None


def _parse_station_file(
    nc_path: Path,
    *,
    metadata: pd.DataFrame | None = None,
    cached: StationMetadata | None = None,
    nested_id: str | None = None,
) -> dict[str, Any] | None:
    """Parse a single station NC file to extract metadata."""
    name = nc_path.name
    file_id, years = _station_filename(nc_path)
    site_id = nested_id or file_id
    if cached is None:
        try:
            cached = _read_metadata(nc_path)
        except MixedStationLayout:
            raise
        except Exception as exc:
            logger.warning("Cannot read station metadata from %s: %s", name, exc)
            return None
    return _station_record(site_id, [nc_path], cached, metadata, years)


def _station_record(
    site_id: str,
    sources: list[Path],
    cached: StationMetadata,
    metadata: pd.DataFrame | None,
    years: tuple[int, int] | None = None,
) -> dict[str, Any] | None:
    """Resolve metadata against source files even when the output is a merged copy."""
    nc_path = sources[0]
    name = nc_path.name
    meta_row = _station_metadata_row(metadata, site_id, nc_path)
    coord_row = meta_row
    if cached.coords is None and coord_row is None:
        coord_row = _relocated_coordinates_row(metadata, site_id, nc_path)
    lon, lat = _site_coords(cached, coord_row, name)
    table_coords = _metadata_coords(meta_row)
    if cached.years and meta_row is not None:
        # A stale table can locate a site but cannot override its measured years.
        if cached.coords and table_coords and not _same_location(cached.coords, table_coords):
            meta_row = None
        elif metadata is not None and "mtime_ns" in metadata.attrs:
            if any(path.stat().st_mtime_ns > metadata.attrs["mtime_ns"] for path in sources):
                meta_row = None
    ranges = [span for span in (cached.years, years, _metadata_years(meta_row)) if span]
    if not ranges:
        logger.warning("Skipping %s: cannot determine year range", name)
        return None
    syear = max(start for start, _ in ranges)
    eyear = min(end for _, end in ranges)
    if eyear < syear:
        logger.warning("Skipping %s: non-overlapping station years %s", name, ranges)
        return None

    return {
        "ID": site_id,
        "sim_lon": lon,
        "sim_lat": lat,
        "use_syear": syear,
        "use_eyear": eyear,
        "sim_dir": str(nc_path),
    }


# ---------------------------------------------------------------------------
# Nested: root_dir/{site_id}/...
# ---------------------------------------------------------------------------


def _scan_nested(
    root: Path,
    *,
    merge_dir: Path,
    num_workers: int,
    metadata: pd.DataFrame | None,
    metadata_by_path: dict[Path, StationMetadata],
    progress: Callable[[str], None] | None,
    read_single: Callable[[Path], StationMetadata | None] | None,
    is_excluded: Callable[[Path], bool] | None,
    clock: dict,
) -> tuple[pd.DataFrame, list[str]]:
    """Discover sites once, retaining the first-file probe for the station list."""
    sites: list[tuple[str, list[Path]]] = []
    dropped: list[str] = []
    known = metadata_by_path.copy()
    for subdir in _iter_station_child_dirs(root, is_excluded):
        if is_excluded and is_excluded(subdir / "history") and (subdir / "history").is_dir():
            continue
        nc_files = _station_nc_files(subdir, dropped=dropped, known=known, read_single=read_single, clock=clock)
        if nc_files:
            sites.append((subdir.name, nc_files))

    if not sites:
        raise ValueError(
            f"Unrecognized station sim directory layout in {root}. "
            "Expected NC files directly in root, or subdirectories with NC files inside."
        )

    records: list[dict[str, Any]] = []
    completed = 0

    def collect(site_id: str, record: dict[str, Any] | None) -> None:
        nonlocal completed
        completed += 1
        if record:
            record["ID"] = site_id
            records.append(record)
        else:
            dropped.append(site_id)
        if progress:
            progress(f"Preparing stations {completed}/{len(sites)}")

    # Any multi-file site requires the merge path for the whole collection.
    if all(len(files) == 1 for _, files in sites):
        for site_id, files in sites:
            collect(
                site_id, _parse_station_file(files[0], metadata=metadata, cached=known[files[0]], nested_id=site_id)
            )
    else:
        merge_dir.mkdir(parents=True, exist_ok=True)
        args_list = [
            (site_id, files, merge_dir, metadata, {f: known[f] for f in files if f in known}, clock)
            for site_id, files in sites
        ]
        if num_workers > 1 and len(sites) > 1:
            # Forking can inherit locks from active Dask/HDF5 threads. Use the
            # same fresh process context as the parallel grid header reader.
            with ProcessPoolExecutor(
                max_workers=min(num_workers, len(sites)), mp_context=get_context("spawn")
            ) as executor:
                futures = {executor.submit(_merge_site, *a): a[0] for a in args_list}
                for future in as_completed(futures):
                    site_id = futures[future]
                    try:
                        result = future.result()
                    except Exception as exc:
                        logger.warning("Failed to merge site %s: %s", site_id, exc)
                        result = None
                    collect(site_id, result)
        else:
            for args in args_list:
                collect(args[0], _merge_site(*args))

    if not records:
        raise FileNotFoundError(f"No stations successfully processed from {root}")

    df = pd.DataFrame(records)
    logger.info("Scanned %d stations (%d dropped)", len(df), len(dropped))
    return df, dropped


def _iter_station_child_dirs(root: Path, is_excluded: Callable[[Path], bool] | None = None) -> list[Path]:
    """Return unique child directories without following symlink cycles.

    Station scanning is intentionally shallow, but a child symlink pointing
    back to ``root`` (or two child links to the same real directory) can still
    duplicate work and confuse layout detection. Keep the first occurrence of
    each real directory and skip links that resolve to the root itself.
    """
    try:
        root_real = root.resolve(strict=False)
    except OSError:
        root_real = root.absolute()

    seen = {root_real}
    children: list[Path] = []
    try:
        candidates = sorted(root.iterdir())
    except OSError:
        return children

    for child in candidates:
        if is_metadata_name(child.name) or not child.is_dir() or (is_excluded and is_excluded(child)):
            continue
        try:
            child_real = child.resolve(strict=False)
        except OSError:
            child_real = child.absolute()
        if child_real in seen:
            logger.debug("Skipping duplicate or cyclic station directory: %s", child)
            continue
        seen.add(child_real)
        children.append(child)
    return children


def _station_nc_files(
    site_dir: Path,
    *,
    dropped: list[str],
    known: dict[Path, StationMetadata],
    read_single: Callable[[Path], StationMetadata | None] | None = None,
    clock: dict,
) -> list[Path]:
    """Return station time-series NC files for a child directory.

    CoLM-style case directories often contain siblings such as ``history/``,
    ``landdata/`` and ``restart/``.  Only the history stream is a station time
    series; static auxiliary NetCDF files must not be counted as sites.
    """

    history = site_dir / "history"
    has_history = history.is_dir()
    nc_files = _glob_nc(history if has_history else site_dir)
    if not nc_files:
        return []

    try:
        first = nc_files[0]
        if first not in known and read_single and len(nc_files) == 1:
            # Nested cases must verify time-series membership, even with a sidecar.
            info = read_single(first)
            if info is not None:
                known[first] = info
        if first not in known:
            known[first] = _read_metadata(first, **clock)
        if known[first].years is None:
            raise ValueError("No valid time coordinate")
    except MixedStationLayout:
        # Nested station roots can also contain static grids, e.g. domain/grid.nc.
        if not has_history and all(_is_static_nc(path) for path in nc_files):
            return []
        raise
    except Exception as exc:
        # A failed probe does not prove a directory is static. In particular,
        # never silently skip a station whose earliest history file is corrupt.
        auxiliary = site_dir.name.casefold() in {"landdata", "restart", "restarts", "rest"}
        if not has_history and (auxiliary or all(_is_static_nc(path) for path in nc_files)):
            return []
        logger.warning("Skipping station %s: invalid time series %s: %s", site_dir.name, nc_files[0], exc)
        dropped.append(site_dir.name)
        return []
    return nc_files


def _is_static_nc(nc_path: Path) -> bool:
    """Only a readable header without a time axis establishes a static file."""
    import xarray as xr

    try:
        with open_nc_dataset(xr.open_dataset, str(nc_path), decode_times=False) as ds:
            return "time" not in ds.dims and "time" not in ds.coords
    except Exception:
        return False


def _merge_site(
    site_id: str,
    nc_files: list[Path],
    output_dir: Path,
    metadata: pd.DataFrame | None,
    known: dict[Path, StationMetadata],
    clock: dict,
) -> dict[str, Any] | None:
    """Merge multiple NC files for one site into a single file."""
    try:
        signature = _source_signature(nc_files)
        summary = _combined_station_metadata(nc_files, known, clock)
        record = _station_record(site_id, nc_files, summary, metadata)
        if record is None or summary.years is None:
            return None
        source_syear, source_eyear = summary.years
        merged_path = output_dir / f"sim_{site_id}_{source_syear}_{source_eyear}.nc"
        if _merged_file_is_current(merged_path, signature, summary.years, clock):
            return dict(record, sim_dir=str(merged_path))

        # Load before writing. ``open_mfdataset`` returns dask-backed arrays;
        # passing that dataset directly to ``to_netcdf`` makes the write path
        # read source NetCDF files while the target HDF5 write is active.  On
        # some CI runners that can hang in netCDF4/HDF5.  Eager loading keeps
        # the source-file read phase and target-file write phase separate.
        with _open_mfdataset_chunked(
            [str(f) for f in nc_files],
            combine="by_coords",
            data_vars="minimal",
            compat="override",
            coords="minimal",
            parallel=False,
        ) as ds:
            if _dataset_year_range(station_clock(ds, **clock)) != summary.years:
                raise ValueError("Merged coverage differs from the station source files")
            loaded = ds.load()

        try:
            if signature != _source_signature(nc_files):
                raise ValueError("Station inputs changed during the merge. Please rescan.")
            loaded.attrs[_SOURCE_SIGNATURE] = signature
            _write_netcdf_atomic(loaded, merged_path)
        finally:
            loaded.close()

        return dict(record, sim_dir=str(merged_path))
    except Exception as e:
        logger.warning("Error merging site %s: %s", site_id, e)
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _site_coords(info: StationMetadata, row: pd.Series | None, name: str) -> tuple[float, float]:
    coords = info.coords or _metadata_coords(row)
    if coords:
        return coords
    logger.warning("Using blank coordinates for %s", name)
    return float("nan"), float("nan")


def _dataset_year_range(ds: xr.Dataset) -> tuple[int, int]:
    if "time" not in ds.dims and "time" not in ds.coords:
        raise ValueError("No time coordinate")
    first, last = _year_bounds(ds["time"].values)
    if "_ob_point_time" in ds.coords:
        point_first, point_last = _year_bounds(ds["_ob_point_time"].values)
        return min(first, point_first), max(last, point_last)
    return first, last


def _year_bounds(values) -> tuple[int, int]:
    values = np.asarray(values)
    if values.ndim != 1 or np.issubdtype(values.dtype, np.number):
        raise ValueError("Expected a one-dimensional coordinate of decoded station dates")
    if np.issubdtype(values.dtype, np.datetime64):
        # A station needs a complete axis even though coverage can skip missing dates.
        if not values.size or np.isnat(values).any():
            raise ValueError("Incomplete station time coordinate")
        bounds = np.array([values.min(), values.max()]).astype("datetime64[Y]").astype(int) + 1970
        return int(bounds[0]), int(bounds[1])
    years = []
    for value in values:
        year = getattr(value, "year", None)
        years.append(int(year if year is not None else pd.Timestamp(value).year))
    if not years:
        raise ValueError("Empty time coordinate")
    return min(years), max(years)


def _combined_station_metadata(
    nc_files: list[Path], known: dict[Path, StationMetadata], clock: dict
) -> StationMetadata:
    coords = None
    ranges = []
    for path in nc_files:
        info = known.get(path) or _read_metadata(path, **clock)
        if info.years is None:
            raise ValueError(f"No valid year range in {path}")
        if info.coords is not None:
            if coords is None:
                coords = info.coords
            elif not _same_location(coords, info.coords):
                raise ValueError(f"Conflicting station coordinates in {path}: {info.coords} vs {coords}")
        ranges.append(info.years)
    years = min(start for start, _ in ranges), max(end for _, end in ranges)
    return StationMetadata(coords, years)


_SOURCE_SIGNATURE = "openbench_station_sources_sha256"


def _source_signature(paths: list[Path]) -> str:
    """Track source membership and file changes without reading the data arrays."""
    digest = hashlib.sha256()
    for path in paths:
        stat = path.stat()
        identity = (path.name, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        digest.update(ascii(identity).encode("ascii"))
    return digest.hexdigest()


def _merged_file_is_current(merged_file: Path, signature: str, years: tuple[int, int], clock: dict) -> bool:
    """Unsigned legacy merges cannot establish which source files were included."""
    import xarray as xr

    if not merged_file.is_file():
        return False
    try:
        with open_nc_dataset(xr.open_dataset, merged_file, decode_timedelta=False) as ds:
            return (
                ds.attrs.get(_SOURCE_SIGNATURE) == signature
                and _dataset_year_range(station_clock(ds, **clock)) == years
            )
    except Exception as exc:
        logger.debug("Ignoring unreadable merged station file %s: %s", merged_file, exc)
        return False


def _extract_scalar(ds: xr.Dataset, names: list[str]) -> float | None:
    """Extract a scalar value by trying multiple variable/coordinate names."""
    for name in names:
        if name in ds.variables:
            var = ds.variables[name]
            return float(var[(0,) * var.ndim].values.item())
    return None


def station_metadata_paths(root: Path) -> list[Path]:
    """List possible sidecar tables in the same order as station discovery."""
    names = ("station_case.csv", "stations.csv", "station_list.csv", "station_list.txt")
    candidates = [*(root / name for name in names), *(root.parent / name for name in names)]
    candidates.extend(sorted(root.glob("*_stations.csv")))
    candidates.extend(sorted(root.glob("*_list.csv")))
    candidates.extend(sorted(root.glob("*_list.txt")))
    return [path for path in candidates if not is_metadata_name(path.name)]


def _load_station_metadata(root: Path) -> pd.DataFrame | None:
    """Load sidecar station metadata near a station simulation directory."""
    for path in station_metadata_paths(root):
        if not path.exists():
            continue
        try:
            modified = path.stat().st_mtime_ns
            data = read_station_csv(path)
        except Exception as exc:
            logger.warning("Could not read station metadata %s: %s", path, exc)
            continue
        id_col = _metadata_column(data, ["ID", "id", "site_id", "site"])
        if id_col is not None:
            data.index = data[id_col].map(station_id_key)
            data.attrs["source"] = path
            data.attrs["mtime_ns"] = modified
            return data
    return None


def _metadata_column(data: pd.DataFrame, names: list[str]) -> str | None:
    columns = {str(column).lower(): column for column in data.columns}
    for name in names:
        column = columns.get(name.lower())
        if column is not None:
            return column
    return None


class _StationPathIndex(dict):
    """Read-only after construction. Pandas deep-copies attrs on every row lookup."""

    def __deepcopy__(self, memo):
        return self


def _station_metadata_row(
    data: pd.DataFrame | None,
    site_id: str,
    nc_path: Path,
) -> pd.Series | None:
    if data is None or data.empty:
        return None

    source = data.attrs.get("source")
    key = station_id_key(site_id)
    if key in data.index:
        matches = data.loc[key]
        if isinstance(matches, pd.DataFrame):
            # Ambiguous aliases must be disambiguated by exact source path.
            column = _metadata_column(matches, ["sim_dir", "DIR", "path"])
            if not source or not column:
                return None
            exact = []
            for _, candidate in matches.iterrows():
                try:
                    if (source.parent / Path(str(candidate[column])).expanduser()).resolve() == nc_path.resolve():
                        exact.append(candidate)
                except (OSError, ValueError, RuntimeError):
                    continue
            return exact[0] if len(exact) == 1 else None
        row = matches
    else:
        paths = data.attrs.get("_station_paths")
        if paths is None:
            paths = _StationPathIndex()
            dir_col = _metadata_column(data, ["sim_dir", "DIR", "path"])
            if dir_col is not None:
                for i, value in enumerate(data[dir_col]):
                    if pd.isna(value):
                        continue
                    try:
                        path = Path(str(value)).expanduser()
                        target = (source.parent / path).resolve() if source else Path(path.name)
                        paths[target] = None if target in paths else i
                    except (OSError, ValueError, RuntimeError):
                        continue
            data.attrs["_station_paths"] = paths
        try:
            position = paths.get(nc_path.resolve() if source else Path(nc_path.name))
        except (OSError, ValueError, RuntimeError):
            return None
        if position is None:
            return None
        row = data.iloc[position]
    directory = _row_key(row, ["sim_dir", "DIR", "path"])
    if source and directory and pd.notna(row[directory]):
        try:
            target = source.parent / Path(str(row[directory])).expanduser()
            if target.resolve() != nc_path.resolve():
                return None
        except (OSError, ValueError, RuntimeError):
            return None
    return row


def _relocated_coordinates_row(data, site_id, path):
    """A moved table can supply coordinates only, never override measured years."""
    key = station_id_key(site_id)
    if data is None or key not in data.index:
        return None
    row = data.loc[key]
    if isinstance(row, pd.DataFrame):
        return None
    column = _row_key(row, ["sim_dir", "DIR", "path"])
    if not column or pd.isna(row[column]):
        return None
    original = Path(str(row[column]).replace("\\", "/"))
    source = data.attrs.get("source")
    if source:
        target = source.parent / original
        if target.is_dir():
            # Nested lists often point at the site's directory or its history folder.
            parents = {path.parent.resolve()}
            if path.parent.name.lower() == "history":
                parents.add(path.parent.parent.resolve())
            return row if target.resolve() in parents else None
        if target.exists():
            return None
    return row if original.name == path.name else None


def _metadata_coords(row: pd.Series | None) -> tuple[float, float] | None:
    if row is None:
        return None
    lon_col = _row_key(row, ["LON", "lon", "sim_lon", "longitude"])
    lat_col = _row_key(row, ["LAT", "lat", "sim_lat", "latitude"])
    if lon_col is None or lat_col is None:
        return None
    if pd.isna(row[lon_col]) or pd.isna(row[lat_col]):
        return None
    try:
        coords = float(row[lon_col]), float(row[lat_col])
    except (TypeError, ValueError):
        return None
    return coords if valid_station_location(*coords) else None


def _metadata_years(row: pd.Series | None) -> tuple[int, int] | None:
    if row is None:
        return None
    start_col = _row_key(row, ["SYEAR", "syear", "use_syear", "start_year"])
    end_col = _row_key(row, ["EYEAR", "eyear", "use_eyear", "end_year"])
    if start_col is None or end_col is None:
        return None
    if pd.isna(row[start_col]) or pd.isna(row[end_col]):
        return None
    return int(row[start_col]), int(row[end_col])


def _row_key(row: pd.Series, names: list[str]) -> str | None:
    keys = {str(key).lower(): key for key in row.index}
    for name in names:
        key = keys.get(name.lower())
        if key is not None:
            return key
    return None
