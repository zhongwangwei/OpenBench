"""Retrieve a pinned file from a public Zenodo record."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import tempfile
import time
import zipfile
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from functools import partial
from http.client import HTTPException, IncompleteRead
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from openbench.util.exceptions import DataProcessingError

if TYPE_CHECKING:
    from openbench.config.schema import ZenodoFile

_CHUNK_SIZE = 1024 * 1024
_RANGE_SIZE = 4 * _CHUNK_SIZE
_PART_RANGE_SIZE = 16 * _CHUNK_SIZE
_RANGE_WORKERS = 6
_RETRY_BUDGET_SECONDS = 300
_DOWNLOAD_TIMEOUTS = (45, 60, 120)
_RANGE_THRESHOLD = 32 * _CHUNK_SIZE
_USER_AGENT = "OpenBench (+https://github.com/CoLM-SYSU/OpenBench)"
progress = logging.getLogger("openbench.zenodo")


def _wait_to_retry(delay: float, reason: str) -> None:
    progress.info("%s, retrying in %g s", reason, delay)
    time.sleep(delay)


def _report_transfer(received: int, total: int, last_update: float) -> float:
    now = time.monotonic()
    if now - last_update < 5 or received >= total:
        return last_update
    progress.info("  %d%% (%s of %s bytes)", 100 * received // total, f"{received:,}", f"{total:,}")
    return now


class _ZenodoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != "https" or target.netloc.lower() not in {"zenodo.org", "zenodo.org:443"}:
            raise URLError("Zenodo download redirected outside HTTPS zenodo.org")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _retry_deadline() -> float:
    return time.monotonic() + _RETRY_BUDGET_SECONDS


def _retry_delay(delay: float, deadline: float | None) -> float:
    remaining = _RETRY_BUDGET_SECONDS if deadline is None else deadline - time.monotonic()
    if not math.isfinite(delay):
        raise DataProcessingError("Zenodo returned an invalid retry time. Retry later.")
    if delay >= remaining:
        raise DataProcessingError(
            f"Zenodo wait exceeds the {_RETRY_BUDGET_SECONDS}-second retry budget. "
            f"Retry in at least {math.ceil(delay)} seconds."
        )
    return delay


def _rate_limit_delay(error: HTTPError, *, deadline: float | None = None) -> float:
    headers = error.headers
    if not headers:
        return _retry_delay(60, deadline)
    now = time.time()
    delays: list[float] = []
    retry_after = headers.get("Retry-After", "").strip()
    if retry_after:
        try:
            if retry_after.isascii() and retry_after.isdecimal():
                delays.append(float(retry_after))
            else:
                delays.append(parsedate_to_datetime(retry_after).timestamp() - now)
        except (ValueError, OverflowError, OSError, TypeError):
            pass
    reset = headers.get("X-RateLimit-Reset", "").strip()
    if reset.isascii() and reset.isdecimal():
        delays.append(float(reset) - now)
    # At a stale or missing reset, wait out Zenodo's guest request window.
    delay = max(1, max((delay for delay in delays if delay > 0), default=60))
    return _retry_delay(delay, deadline)


def _open_rate_limited(opener, request: Request, *, timeout: int, deadline: float):
    for attempt in range(3):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise DataProcessingError("Zenodo retry budget exhausted. Retry later.")
        try:
            return opener.open(request, timeout=min(timeout, remaining))
        except HTTPError as exc:
            if exc.code != 429:
                raise
            exc.close()
            if attempt == 2:
                raise
            _wait_to_retry(_rate_limit_delay(exc, deadline=deadline), "HTTP 429")


def _local_file_exists(destination: Path) -> bool:
    if destination.is_file():
        return True
    if os.path.lexists(destination):
        raise DataProcessingError(f"Zenodo download destination is not a regular file: {destination}")
    return False


def verify_local_file(source: ZenodoFile, path: Path) -> None:
    """Confirm a pre-existing annual input belongs to the selected release."""
    try:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            if os.fstat(stream.fileno()).st_size == source.size:
                while chunk := stream.read(_CHUNK_SIZE):
                    digest.update(chunk)
                if digest.hexdigest() == source.sha256:
                    return
    except OSError as exc:
        raise DataProcessingError(f"Cannot verify local Zenodo input {path}", original_error=exc) from exc
    raise DataProcessingError(
        f"Local input {path} differs from Zenodo record {source.record_id}; "
        "use a separate reference directory for the new version"
    )


def _retry_download(error: OSError | HTTPException, attempt: int, deadline: float) -> bool:
    """Wait for a transient transfer failure. Rate limiting has its own retry budget."""
    delay: float = attempt + 1
    if isinstance(error, HTTPError):
        error.close()
        if error.code != 408 and not 500 <= error.code < 600:
            return False
    if attempt + 1 >= len(_DOWNLOAD_TIMEOUTS):
        return False
    if (
        isinstance(error, HTTPError)
        and error.headers
        and (error.headers.get("Retry-After") or error.headers.get("X-RateLimit-Reset"))
    ):
        delay = _rate_limit_delay(error, deadline=deadline)
    else:
        delay = _retry_delay(delay, deadline)
    reason = f"HTTP {error.code}" if isinstance(error, HTTPError) else type(error).__name__
    _wait_to_retry(delay, reason)
    return True


def _download_range(url: str, total: int, start: int, *, range_size: int) -> bytes | None:
    end = min(start + range_size, total) - 1
    expected = end - start + 1
    data = bytearray()
    opener = build_opener(_ZenodoRedirect())
    deadline = _retry_deadline()
    attempt = 0
    while True:
        offset = start + len(data)
        request = Request(url, headers={"User-Agent": _USER_AGENT, "Range": f"bytes={offset}-{end}"})
        try:
            with _open_rate_limited(
                opener, request, timeout=_DOWNLOAD_TIMEOUTS[attempt], deadline=deadline
            ) as response:
                if response.status == 200:
                    return None  # The server ignored Range, so fall back to a whole-file request.
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {offset}-{end}/{total}":
                    raise DataProcessingError(f"Zenodo sent an unexpected byte range for {url}")
                while len(data) < expected:
                    chunk = response.read1(min(_CHUNK_SIZE, expected - len(data)))
                    if not chunk:
                        break
                    data.extend(chunk)
            if len(data) != expected:
                raise HTTPException(f"Zenodo byte range {start}-{end} returned {len(data)} of {expected} bytes")
            return bytes(data)
        except (OSError, HTTPException) as exc:
            if not _retry_download(exc, attempt, deadline):
                raise
            attempt += 1


def _download_ranges(url: str, staged: Path, total: int, *, range_size: int) -> str | None:
    """Limit each HTTP transfer and verify the assembled file in byte order."""
    digest = hashlib.sha256()
    read_range = partial(_download_range, url, total, range_size=range_size)
    batch_size = range_size * _RANGE_WORKERS
    last_update = time.monotonic()
    with staged.open("wb") as stream, ThreadPoolExecutor(max_workers=_RANGE_WORKERS) as pool:
        for batch in range(0, total, batch_size):
            starts = range(batch, min(batch + batch_size, total), range_size)
            for data in pool.map(read_range, starts):
                if data is None:
                    return None
                digest.update(data)
                stream.write(data)
                last_update = _report_transfer(stream.tell(), total, last_update)
    return digest.hexdigest()


def _download_whole(url: str, staged: Path, expected_size: int) -> str:
    request = Request(url, headers={"User-Agent": _USER_AGENT})
    opener = build_opener(_ZenodoRedirect())
    deadline = _retry_deadline()
    for attempt, timeout in enumerate(_DOWNLOAD_TIMEOUTS):
        digest = hashlib.sha256()
        size = 0
        last_update = time.monotonic()
        try:
            with (
                _open_rate_limited(opener, request, timeout=timeout, deadline=deadline) as response,
                staged.open("wb") as stream,
            ):
                while chunk := response.read(min(_CHUNK_SIZE, expected_size - size + 1)):
                    size += len(chunk)
                    if size > expected_size:
                        raise DataProcessingError(
                            f"Zenodo file exceeds its configured size of {expected_size} bytes: {url}"
                        )
                    digest.update(chunk)
                    stream.write(chunk)
                    last_update = _report_transfer(size, expected_size, last_update)
        except IncompleteRead as exc:
            size += len(exc.partial)
        except (URLError, TimeoutError, ConnectionError, HTTPException) as exc:
            if not _retry_download(exc, attempt, deadline):
                raise
            continue
        else:
            if size == expected_size:
                return digest.hexdigest()
        if attempt + 1 < len(_DOWNLOAD_TIMEOUTS):
            _wait_to_retry(_retry_delay(attempt + 1, deadline), "Incomplete response")
    raise DataProcessingError(f"Zenodo file size mismatch at {url}: expected {expected_size}, received {size}")


def _validate_download_source(source: ZenodoFile) -> None:
    from openbench.config.loader import ConfigError, _validate_path_safe_source_name

    # Check the complete transfer before contacting Zenodo, including directly
    # constructed part names that did not go through the manifest loader.
    objects = (source, *source.parts)
    if source.archive:
        archive = source.archive
        if source.parts or archive.parts or archive.archive or archive.record_id != source.record_id:
            raise DataProcessingError("Invalid Zenodo ZIP source")
        objects += (archive,)
    for item in objects:
        name = item.filename
        pattern = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
        if item is source:
            pattern += r"\.(?i:nc4?)"
        elif item is source.archive:
            pattern += r"\.(?i:zip)"
        if not isinstance(name, str) or not re.fullmatch(pattern, name):
            raise DataProcessingError("Zenodo download requires a plain filename")
        try:
            _validate_path_safe_source_name(name, "Zenodo filename")
        except ConfigError as exc:
            raise DataProcessingError("Zenodo download requires a plain filename", original_error=exc) from exc
        if item.size < 0:
            raise DataProcessingError("Zenodo download requires a non-negative file size")


def _download_content(source: ZenodoFile, staged: Path, *, range_size: int) -> None:
    filename = quote(source.filename, safe="")
    url = f"https://zenodo.org/api/records/{source.record_id:d}/files/{filename}/content"
    progress.info("Connecting to %s", url)
    checksum = (
        _download_ranges(url, staged, source.size, range_size=range_size) if source.size > _RANGE_THRESHOLD else None
    )
    if checksum is None:
        checksum = _download_whole(url, staged, source.size)
    if checksum != source.sha256.lower():
        raise DataProcessingError(f"Zenodo file SHA-256 mismatch: {url}")


def _assemble_parts(source: ZenodoFile, staged: Path) -> None:
    if sum(part.size for part in source.parts) != source.size:
        raise DataProcessingError("Zenodo part sizes do not match the size of the NetCDF input")

    part_path = staged.with_name("object.part")
    digest = hashlib.sha256()
    with staged.open("wb") as target:
        for index, part in enumerate(source.parts, 1):
            progress.info("  Part %d/%d  %s (%s bytes)", index, len(source.parts), part.filename, f"{part.size:,}")
            _download_content(part, part_path, range_size=_PART_RANGE_SIZE)
            with part_path.open("rb") as stream:
                while chunk := stream.read(_CHUNK_SIZE):
                    target.write(chunk)
                    digest.update(chunk)
    if digest.hexdigest() != source.sha256.lower():
        raise DataProcessingError(f"Zenodo assembled file SHA-256 mismatch: {source.filename}")


def _download_zip_member(source: ZenodoFile, staged: Path) -> None:
    archive = staged.with_name("archive.zip")
    _download_content(source.archive, archive, range_size=_RANGE_SIZE)
    progress.info("Extracting %s", source.filename)
    digest = hashlib.sha256()
    try:
        with zipfile.ZipFile(archive) as bundle:
            # Only stream the declared root member to our own staging path.
            matches = [info for info in bundle.infolist() if info.orig_filename == source.filename]
            if len(matches) != 1 or matches[0].file_size != source.size:
                raise DataProcessingError(f"Missing, duplicate or wrong-sized ZIP member: {source.filename}")
            with bundle.open(matches[0]) as stream, staged.open("wb") as target:
                while chunk := stream.read(_CHUNK_SIZE):
                    target.write(chunk)
                    digest.update(chunk)
    except (zipfile.BadZipFile, RuntimeError, EOFError, zlib.error) as exc:
        raise DataProcessingError(f"Cannot read Zenodo ZIP member {source.filename}", original_error=exc) from exc
    if staged.stat().st_size != source.size or digest.hexdigest() != source.sha256.lower():
        raise DataProcessingError(f"Zenodo ZIP member SHA-256 mismatch: {source.filename}")


def download_missing_file(
    source: ZenodoFile, destination: Path, *, validate_staged: Callable[[Path], None] | None = None
) -> bool:
    """Check the verified download before installation.

    The optional validator must only read the staged file and raise on failure.
    A False result leaves validation of an existing or concurrent file to the caller.
    """
    _validate_download_source(source)
    try:
        if _local_file_exists(destination):
            return False

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".openbench-zenodo-") as staging_dir:
            staged = Path(staging_dir) / "download.part"
            if source.archive:
                _download_zip_member(source, staged)
            elif source.parts:
                _assemble_parts(source, staged)
            else:
                _download_content(source, staged, range_size=_RANGE_SIZE)
            if validate_staged is not None:
                validate_staged(staged)

            # A hard link installs the validated file without overwriting a concurrent writer.
            try:
                os.link(staged, destination)
            except FileExistsError:
                if _local_file_exists(destination):
                    return False
                raise
        return True
    except (OSError, HTTPException) as exc:
        raise DataProcessingError(
            f"Could not download Zenodo record {source.record_id} to {destination}", original_error=exc
        ) from exc
