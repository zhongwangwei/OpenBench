"""NetCDF IO helpers shared by runner, processing, and output modules."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import numpy as np

from openbench.util._nc_paths import netcdf_write_path, open_nc_dataset, open_nc_header

logger = logging.getLogger(__name__)

# HDF5 (the default netCDF4 backend) is not thread-safe unless built with
# --enable-threadsafe. OpenBench writes scratch NetCDF files from joblib
# ``prefer="threads"`` workers (e.g. station matching), so concurrent
# ``to_netcdf`` calls can segfault the interpreter. Serialize the actual HDF5
# write with a process-wide lock; per-site compute still runs in parallel.
_NETCDF_WRITE_LOCK = threading.Lock()
_BATCH_DIRECTORIES: ContextVar[dict[Path, int] | None] = ContextVar("netcdf_batch_directories", default=None)
_DIRECTORY_SYNC_INTERVAL = 64


_TRUTHY = {"1", "true", "yes", "y", "on"}
_NETCDF_COMPRESSION_ENV = "OPENBENCH_NETCDF_COMPRESSION"
_NETCDF_COMPRESSION_LEVEL_ENV = "OPENBENCH_NETCDF_COMP_LEVEL"
_DEFAULT_COMPRESSION_LEVEL = 1


@contextmanager
def open_raw_station_dataset(path):
    """Select station variables before expanding variable-length CF strings."""
    import xarray as xr

    opener = getattr(getattr(xr.backends, "NetCDF4DataStore", None), "open", None)
    load_store = getattr(xr.Dataset, "load_store", None)
    if opener is None or load_store is None:
        with open_nc_dataset(xr.open_dataset, path, engine="netcdf4", decode_cf=False, cache=False) as raw:
            yield raw
    else:
        with open_nc_header(opener, path) as store:
            yield load_store(store)


def dataset_to_dataarray(dataset):
    """Stack data variables using the API available in the installed xarray."""
    convert = getattr(dataset, "to_dataarray", None)
    if callable(convert):
        return convert()
    # Older supported xarray releases predate the method rename.
    return dataset.to_array()


def _distributed_client_active() -> bool:
    try:
        from distributed import get_client

        get_client()
        return True
    except (ImportError, ValueError):
        return False


def _needs_local_dask_netcdf_write(data: Any) -> bool:
    """Keep Dask worker threads out of the HDF5 store phase."""
    import xarray as xr

    if not isinstance(data, (xr.Dataset, xr.DataArray)):
        return False

    try:
        from dask.base import is_dask_collection
    except ImportError:
        return False

    arrays = data.variables.values() if isinstance(data, xr.Dataset) else (data.variable,)
    return any(is_dask_collection(variable.data) for variable in arrays)


def _has_distributed_futures(data: Any) -> bool:
    try:
        from distributed import futures_of
    except ImportError:
        return False
    return bool(futures_of(data))


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def _netcdf_compression_level() -> int:
    raw = os.environ.get(_NETCDF_COMPRESSION_LEVEL_ENV)
    if raw is None or raw.strip() == "":
        return _DEFAULT_COMPRESSION_LEVEL
    try:
        return max(0, min(9, int(raw)))
    except ValueError:
        logger.warning(
            "Invalid %s=%r; using compression level %s",
            _NETCDF_COMPRESSION_LEVEL_ENV,
            raw,
            _DEFAULT_COMPRESSION_LEVEL,
        )
        return _DEFAULT_COMPRESSION_LEVEL


def _supports_netcdf_compression(kwargs: dict[str, Any]) -> bool:
    engine = str(kwargs.get("engine", "")).lower()
    if engine == "scipy":
        return False

    fmt = str(kwargs.get("format", "")).upper()
    if fmt.startswith("NETCDF3"):
        return False

    return True


def _compressible_variables(data: Any) -> list[str]:
    import xarray as xr

    if isinstance(data, xr.DataArray):
        if data.name is None:
            return []
        return [str(data.name)] if _is_compressible_dtype(data.dtype) else []

    if isinstance(data, xr.Dataset):
        return [name for name, da in data.data_vars.items() if _is_compressible_dtype(da.dtype)]

    return []


def _is_compressible_dtype(dtype: Any) -> bool:
    resolved = np.dtype(dtype)
    # Keep object/string variables uncompressed; zlib can be backend-sensitive
    # for variable-length strings, while numeric grids are the high-ROI target.
    return resolved.kind in {"b", "i", "u", "f", "c"}


def _compression_enabled(compression: bool | None) -> bool:
    if compression is None:
        return _env_truthy(_NETCDF_COMPRESSION_ENV)
    return bool(compression)


def _compression_encoding(
    data: Any,
    kwargs: dict[str, Any],
    *,
    compression: bool | None = None,
) -> dict[str, dict[str, Any]]:
    if not _compression_enabled(compression) or not _supports_netcdf_compression(kwargs):
        return dict(kwargs.get("encoding") or {})

    encoding: dict[str, dict[str, Any]] = {
        str(name): dict(value) for name, value in (kwargs.get("encoding") or {}).items()
    }
    defaults = {"zlib": True, "complevel": _netcdf_compression_level(), "shuffle": True}
    for name in _compressible_variables(data):
        variable_encoding = encoding.setdefault(name, {})
        for key, value in defaults.items():
            variable_encoding.setdefault(key, value)
    return encoding


_INHERITED_COMPRESSION_KEYS = ("zlib", "compression", "complevel", "shuffle", "szip_coding", "szip_pixels_per_block")


def _without_inherited_compression(data: Any) -> Any:
    """Drop compression settings a variable carried over from its source file.

    xarray writes with each variable's ``encoding``, so data read from a zlib
    file was silently recompressed even where the compression policy is off;
    for yearly scratch files that doubled the preprocessing time. The copy is
    shallow, so the caller's object and its encodings are untouched.
    """
    import xarray as xr

    if not isinstance(data, (xr.Dataset, xr.DataArray)):
        return data

    def _variables(obj):
        if isinstance(obj, xr.Dataset):
            return list(obj.variables.values())
        return [obj.variable, *obj.coords.variables.values()]

    if not any(key in variable.encoding for variable in _variables(data) for key in _INHERITED_COMPRESSION_KEYS):
        return data
    stripped = data.copy(deep=False)
    for variable in _variables(stripped):
        for key in _INHERITED_COMPRESSION_KEYS:
            variable.encoding.pop(key, None)
    return stripped


def _netcdf_kwargs_with_default_compression(
    data: Any,
    kwargs: dict[str, Any],
    *,
    compression: bool | None = None,
) -> dict[str, Any]:
    encoding = _compression_encoding(data, kwargs, compression=compression)
    if not encoding:
        return dict(kwargs)

    out = dict(kwargs)
    out["encoding"] = encoding
    return out


def _fsync_file(path: Path) -> None:
    """Best-effort fsync for a fully written temporary file."""
    try:
        with path.open("rb") as handle:
            os.fsync(handle.fileno())
    except OSError:
        logger.debug("Could not fsync temporary output file: %s", path)


def _fsync_directory(path: Path) -> None:
    """Best-effort fsync for the directory entry updated by os.replace."""
    if not hasattr(os, "O_DIRECTORY"):
        return
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        logger.debug("Could not fsync output directory: %s", path)
    finally:
        os.close(fd)


def unlink_and_sync(path: Path) -> None:
    """Persist removal of a completion marker before replacing its outputs."""
    try:
        path.unlink()
    except FileNotFoundError:
        return
    _fsync_directory(path.parent)


@contextmanager
def batch_directory_sync():
    """Bound pending renames per directory and flush the rest even on failure.

    Files are individually flushed before rename. Only the directory barrier
    is shared, and every worker finishes that barrier before returning.
    """
    if _BATCH_DIRECTORIES.get() is not None:
        yield
        return
    directories: dict[Path, int] = {}
    token = _BATCH_DIRECTORIES.set(directories)
    try:
        yield
    finally:
        _BATCH_DIRECTORIES.reset(token)
        for directory in directories:
            _fsync_directory(directory)


def write_file_atomic(
    output_path: str | os.PathLike[str],
    writer: Any,
    *,
    suffix: str = ".tmp",
) -> None:
    """Run ``writer(temp_path)`` then atomically replace ``output_path``."""
    with atomic_output_path(output_path, suffix=suffix) as tmp_path:
        writer(tmp_path)


@contextmanager
def atomic_output_path(output_path: str | os.PathLike[str], *, suffix: str = ".tmp"):
    """Publish a same-directory temporary file only after its writer closes successfully."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=suffix, dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        yield tmp_path
        _fsync_file(tmp_path)
        os.replace(tmp_path, target)
        directories = _BATCH_DIRECTORIES.get()
        if directories is None:
            _fsync_directory(target.parent)
        else:
            count = directories.get(target.parent, 0) + 1
            if count >= _DIRECTORY_SYNC_INTERVAL:
                _fsync_directory(target.parent)
                directories.pop(target.parent, None)
            else:
                directories[target.parent] = count
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            logger.debug("Could not remove temporary output file: %s", tmp_path)


def write_netcdf_atomic(
    data: Any,
    output_path: str | os.PathLike[str],
    *,
    compression: bool | None = None,
    **kwargs: Any,
) -> None:
    """Write a NetCDF file via same-directory temp file then atomic replace.

    Direct ``to_netcdf(target)`` can leave ``target`` truncated or otherwise
    unreadable if the write fails. Writing in the target directory first keeps
    ``os.replace`` atomic on the same filesystem and preserves any existing
    file until the new NetCDF is complete.

    When ``OPENBENCH_NETCDF_COMPRESSION=1`` is set, numeric data variables are
    written with zlib compression. ``OPENBENCH_NETCDF_COMP_LEVEL`` controls the
    zlib level and defaults to 1 to reduce IO without spending much extra CPU.
    Explicit per-variable ``encoding`` entries are preserved. Otherwise data
    are written uncompressed, even when their variables carry zlib settings
    inherited from the file they were read from.

    ``compression=False`` is for scratch/intermediate files that are written
    only to be reopened by the same run. It bypasses the env default so a
    final-output compression run does not spend CPU compressing temporary flat
    files or mfdataset batch shards.
    """
    nc_kwargs = _netcdf_kwargs_with_default_compression(data, kwargs, compression=compression)
    if not _compression_enabled(compression):
        data = _without_inherited_compression(data)

    lazy = _needs_local_dask_netcdf_write(data)
    precompute = False
    if lazy:
        if _has_distributed_futures(data):
            raise ValueError(
                "Cannot write xarray data backed by distributed Futures; "
                "pass the unpersisted lazy Dataset or DataArray instead."
            )
        # Finish bounded local reductions before opening the destination.
        # Keep large outputs streaming and avoid materializing unbounded strings.
        variables = data.variables.values() if hasattr(data, "variables") else (data.variable,)
        precompute = (
            data.nbytes <= 16 * 1024**2
            and all(v.dtype.kind != "O" for v in variables)
            and not _distributed_client_active()
        )

    def _locked_write(tmp_path: Path) -> None:
        # Serialize HDF5 writes across threads (netCDF4/HDF5 is not thread-safe).
        with netcdf_write_path(tmp_path) as safe_path, _NETCDF_WRITE_LOCK:
            if lazy:
                from dask import config

                # Even a scalar reduction may still read HDF5 source chunks.
                payload = data.persist(scheduler="synchronous") if precompute else data
                logger.info("Writing lazy xarray data with a single-threaded NetCDF scheduler")
                # With compute=True xarray closes the store in its finally
                # block, including when a chunk fails before the final write.
                with config.set(scheduler="synchronous"):
                    payload.to_netcdf(safe_path, compute=True, **nc_kwargs)
            else:
                data.to_netcdf(safe_path, **nc_kwargs)

    write_file_atomic(output_path, _locked_write, suffix=".tmp.nc")
