"""Keep Windows paths lossless when a NetCDF backend uses ANSI file APIs."""

from __future__ import annotations

from collections.abc import Iterator
import errno
import glob
import logging
import os
import shutil
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

_WINDOWS = os.name == "nt"


def _mounted_drive(letter: str) -> bool:
    if sys.platform != "win32":
        return False
    import ctypes

    return bool(ctypes.windll.kernel32.GetLogicalDrives() & (1 << (ord(letter.upper()) - ord("A"))))


def _is_url(name: str) -> bool:
    scheme, marker, rest = name.partition("://")
    if not marker:
        return False
    if len(scheme) == 1 and scheme.isascii() and scheme.isalpha():
        # Prefer a mounted drive for ambiguous x:// paths. A non-ASCII
        # initial directory is also a common drive spelling (D://数据).
        return rest.partition("/")[0].isascii() and not _mounted_drive(scheme)
    return True


def _needs_alias(path):
    if not _WINDOWS or not isinstance(path, (str, os.PathLike)):
        return False
    name = os.fspath(path)
    return isinstance(name, str) and not _is_url(name) and not os.path.abspath(name).isascii()


def _short_path(path):
    """An existing NTFS short name can point directly to the file, at no IO cost."""
    if sys.platform != "win32":
        return None
    import ctypes

    buf = ctypes.create_unicode_buffer(32768)
    length = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, len(buf))
    if 0 < length < len(buf) and buf.value.isascii():
        return Path(buf.value)
    return None


def _shared_drive(path):
    if path.drive.startswith("\\\\"):
        return True
    if sys.platform != "win32":
        return False
    import ctypes

    return ctypes.windll.kernel32.GetDriveTypeW(str(path.anchor)) == 4  # DRIVE_REMOTE


def _ascii_folder(path):
    # Short names may be disabled and TEMP itself can contain a Chinese username.
    temp = Path(tempfile.gettempdir())
    parent = path.parent
    # Prefer the input volume for hard links and single-volume renames.
    # Do not climb a remote share or use a volume root as scratch space.
    if _shared_drive(parent):
        roots = (temp, parent)
    elif temp.drive.lower() == parent.drive.lower():
        roots = (temp, parent, *parent.parents)
    else:
        roots = (parent, *parent.parents, temp)
    for base in dict.fromkeys(roots):
        if base == base.parent:
            continue
        folder = base if str(base).isascii() else _short_path(base)
        if folder is not None:
            try:
                return tempfile.TemporaryDirectory(prefix=".ob-nc-", dir=folder)
            except OSError:
                continue
    raise OSError(f"Cannot stage {path}. Set TEMP to a writable directory with an ASCII path.")


@contextmanager
def _staging_folder(path):
    folder = _ascii_folder(path)
    try:
        yield Path(folder.name)
    finally:
        # A busy Windows handle must not hide the I/O error or turn a
        # completed replacement into a reported failure.
        try:
            folder.cleanup()
        except OSError:
            logging.getLogger(__name__).warning("Could not remove NetCDF staging directory %s", folder.name)


@contextmanager
def _read_path(path):
    if not _needs_alias(path):
        yield path
        return
    source = Path(path).absolute()
    if not source.is_file():
        raise FileNotFoundError(source)
    short = _short_path(source)
    if short is not None:
        yield short
        return
    with _staging_folder(source) as folder:
        # Interrupted processes must not leave files matching a *.nc scan.
        alias = folder / "input.tmp"
        try:
            # A read-only Windows hard link cannot be removed without changing
            # the attributes of the original file.
            if not os.access(source, os.W_OK):
                raise PermissionError(source)
            os.link(source, alias)
        except OSError:
            logging.getLogger(__name__).warning("Using a temporary copy to read NetCDF file %s", source)
            shutil.copyfile(source, alias)
        yield alias


@contextmanager
def netcdf_write_path(path):
    """Stage an ANSI-safe file, then hand it to the same-directory atomic writer."""
    if not _needs_alias(path):
        yield path
        return
    with _staging_folder(Path(path).absolute()) as folder:
        staged = folder / "output.tmp"
        yield staged
        try:
            os.replace(staged, path)
        except OSError as error:
            if error.errno != errno.EXDEV and getattr(error, "winerror", None) != 17:
                raise
            # Copy into a new file on the destination volume, then replace
            # the directory entry without following a destination symlink.
            local = tempfile.NamedTemporaryFile(dir=Path(path).parent, prefix=".ob-nc-", suffix=".tmp", delete=False)
            try:
                with local, staged.open("rb") as source:
                    shutil.copyfileobj(source, local)
                os.replace(local.name, path)
            except BaseException:
                try:
                    Path(local.name).unlink(missing_ok=True)
                except OSError:
                    logging.getLogger(__name__).warning("Could not remove NetCDF staging file %s", local.name)
                raise


@contextmanager
def open_nc_header(opener, path, *args, **kwargs):
    with _read_path(path) as safe, opener(safe, *args, **kwargs) as nc:
        yield nc


def _keep_aliases(dataset, stack):
    # Lazy xarray reads can reopen files after the first handle was evicted.
    # Close the backend before removing any aliases, including on Windows.
    if dataset._close is not None:
        stack.callback(dataset._close)
    dataset.set_close(stack.pop_all().close)
    return dataset


def open_nc_dataset(opener, path, *args, **kwargs):
    from xarray import open_dataset

    # A physical field measured in days or hours must stay numeric through
    # preprocessing, evaluation and comparison. CF dates still decode normally.
    if opener is open_dataset:
        kwargs.setdefault("decode_timedelta", False)
    if not _needs_alias(path):
        return opener(path, *args, **kwargs)
    with ExitStack() as stack:
        safe = stack.enter_context(_read_path(path))
        return _keep_aliases(opener(safe, *args, **kwargs), stack)


def open_nc_mfdataset(opener, paths, *args, **kwargs):
    from xarray import open_mfdataset

    if opener is open_mfdataset:
        kwargs.setdefault("decode_timedelta", False)
    if not _WINDOWS:
        return opener(paths, *args, **kwargs)
    if isinstance(paths, Iterator):
        paths = list(paths)
    if isinstance(paths, (str, os.PathLike)):
        # An ASCII glob may match a non-ASCII filename.
        name = os.fspath(paths)
        if not isinstance(name, str) or _is_url(name):
            return opener(paths, *args, **kwargs)
        if isinstance(paths, str) and glob.has_magic(name):
            paths = sorted(glob.glob(name))
        elif _needs_alias(paths) or not isinstance(paths, str):
            paths = [paths]
        else:
            return opener(paths, *args, **kwargs)
    if not isinstance(paths, (list, tuple)) or not any(_needs_alias(p) for p in paths):
        return opener(paths, *args, **kwargs)
    with ExitStack() as stack:
        safe = [stack.enter_context(_read_path(p)) for p in paths]
        return _keep_aliases(opener(safe, *args, **kwargs), stack)
