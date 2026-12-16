"""Retrieve a pinned file from a public Zenodo record."""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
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
_RANGE_THRESHOLD = 32 * _CHUNK_SIZE
_USER_AGENT = "OpenBench (+https://github.com/CoLM-SYSU/OpenBench)"


class _ZenodoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != "https" or target.netloc.lower() not in {"zenodo.org", "zenodo.org:443"}:
            raise URLError("Zenodo download redirected outside HTTPS zenodo.org")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _rate_limit_delay(error: HTTPError) -> float:
    headers = error.headers
    if not headers:
        return 60
    now = time.time()
    delays: list[float] = []
    retry_after = headers.get("Retry-After", "").strip()
    if retry_after:
        try:
            if retry_after.isascii() and retry_after.isdecimal():
                delays.append(int(retry_after))
            else:
                delays.append(parsedate_to_datetime(retry_after).timestamp() - now)
        except (ValueError, OverflowError, OSError):
            pass
    try:
        delays.append(int(headers.get("X-RateLimit-Reset", "")) - now)
    except (KeyError, ValueError, OverflowError):
        pass
    # At a stale or missing reset, wait out Zenodo's guest request window.
    return max(1, max((delay for delay in delays if delay > 0), default=60))


def _open_rate_limited(opener, request: Request, *, timeout: int):
    for attempt in range(3):
        try:
            return opener.open(request, timeout=timeout)
        except HTTPError as exc:
            if exc.code != 429:
                raise
            exc.close()
            if attempt == 2:
                raise
            time.sleep(_rate_limit_delay(exc))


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


def _retry_download(error: OSError | HTTPException, attempt: int) -> bool:
    """Wait for a transient transfer failure. Rate limiting has its own retry budget."""
    delay: float = attempt + 1
    if isinstance(error, HTTPError):
        error.close()
        if error.code != 408 and not 500 <= error.code < 600:
            return False
        if error.headers and error.headers.get("Retry-After"):
            delay = _rate_limit_delay(error)
    if attempt >= 2:
        return False
    time.sleep(delay)
    return True


def _download_range(url: str, total: int, start: int, *, range_size: int) -> bytes | None:
    end = min(start + range_size, total) - 1
    expected = end - start + 1
    data = bytearray()
    opener = build_opener(_ZenodoRedirect())
    attempt = 0
    while True:
        offset = start + len(data)
        request = Request(url, headers={"User-Agent": _USER_AGENT, "Range": f"bytes={offset}-{end}"})
        try:
            with _open_rate_limited(opener, request, timeout=30) as response:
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
            if not _retry_download(exc, attempt):
                raise
            attempt += 1


def _download_ranges(url: str, staged: Path, total: int, *, range_size: int) -> str | None:
    """Limit each HTTP transfer and verify the assembled file in byte order."""
    digest = hashlib.sha256()
    read_range = partial(_download_range, url, total, range_size=range_size)
    batch_size = range_size * _RANGE_WORKERS
    with staged.open("wb") as stream, ThreadPoolExecutor(max_workers=_RANGE_WORKERS) as pool:
        for batch in range(0, total, batch_size):
            starts = range(batch, min(batch + batch_size, total), range_size)
            for data in pool.map(read_range, starts):
                if data is None:
                    return None
                digest.update(data)
                stream.write(data)
    return digest.hexdigest()


def _download_whole(url: str, staged: Path, expected_size: int) -> str:
    request = Request(url, headers={"User-Agent": _USER_AGENT})
    opener = build_opener(_ZenodoRedirect())
    for attempt in range(3):
        digest = hashlib.sha256()
        size = 0
        try:
            with _open_rate_limited(opener, request, timeout=30 * 2**attempt) as response, staged.open("wb") as stream:
                while chunk := response.read(min(_CHUNK_SIZE, expected_size - size + 1)):
                    size += len(chunk)
                    if size > expected_size:
                        raise DataProcessingError(
                            f"Zenodo file exceeds its configured size of {expected_size} bytes: {url}"
                        )
                    digest.update(chunk)
                    stream.write(chunk)
        except IncompleteRead as exc:
            size += len(exc.partial)
        except (URLError, TimeoutError, ConnectionError, HTTPException) as exc:
            if not _retry_download(exc, attempt):
                raise
            continue
        else:
            if size == expected_size:
                return digest.hexdigest()
        if attempt < 2:
            time.sleep(attempt + 1)
    raise DataProcessingError(f"Zenodo file size mismatch at {url}: expected {expected_size}, received {size}")


def _validate_download_source(source: ZenodoFile) -> None:
    if source.filename in {"", ".", ".."} or any(char in source.filename for char in ("/", "\\", "\0")):
        raise DataProcessingError("Zenodo download requires a plain filename")
    if source.size < 0:
        raise DataProcessingError("Zenodo download requires a non-negative file size")


def _download_content(source: ZenodoFile, staged: Path, *, range_size: int) -> None:
    _validate_download_source(source)
    filename = quote(source.filename, safe="")
    url = f"https://zenodo.org/api/records/{source.record_id:d}/files/{filename}/content"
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
        for part in source.parts:
            _download_content(part, part_path, range_size=_PART_RANGE_SIZE)
            with part_path.open("rb") as stream:
                while chunk := stream.read(_CHUNK_SIZE):
                    target.write(chunk)
                    digest.update(chunk)
    if digest.hexdigest() != source.sha256.lower():
        raise DataProcessingError(f"Zenodo assembled file SHA-256 mismatch: {source.filename}")


def download_missing_file(source: ZenodoFile, destination: Path) -> bool:
    """Install a verified file and return whether this call created it."""
    try:
        if _local_file_exists(destination):
            return False

        _validate_download_source(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".openbench-zenodo-") as staging_dir:
            staged = Path(staging_dir) / "download.part"
            if source.parts:
                _assemble_parts(source, staged)
            else:
                _download_content(source, staged, range_size=_RANGE_SIZE)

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
