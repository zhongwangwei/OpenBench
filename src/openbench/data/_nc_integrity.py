"""Lightweight evidence of incomplete NetCDF transfers."""

from __future__ import annotations

from pathlib import Path


def _probe(path: Path, size: int) -> str | None:
    # HDF5 file format, superblock versions 0–3. Other formats and files
    # with a user block are left to the NetCDF reader.
    with path.open("rb", buffering=0) as stream:
        header = stream.read(96)
    if not header.startswith(b"\x89HDF\r\n\x1a\n"):
        return None
    if len(header) < 16:
        return "truncated HDF5 superblock"
    version = header[8]
    if version not in (0, 1, 2, 3):
        return None
    width = header[13 if version < 2 else 9]
    if width not in (2, 4, 8, 16):
        return None
    base = (24, 28, 12, 12)[version]
    eof = base + 2 * width
    if len(header) < eof + width:
        return "truncated HDF5 superblock"
    expected = int.from_bytes(header[eof : eof + width], "little") - int.from_bytes(
        header[base : base + width], "little"
    )
    if expected > size:
        return f"truncated HDF5, {size} of {expected} bytes"
    return None


def file_problem(path, *, probe=True) -> str | None:
    """Explain definite physical damage. A clean result doesn't validate the contents."""
    path = Path(path)
    try:
        size = path.stat().st_size
        if not size:
            return "empty file"
        return _probe(path, size) if probe else None
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"unreadable file, {exc}"


def file_problems(paths, *, sample: bool, root=None, failed=()) -> list[str]:
    """Bound preview I/O, prioritising suspicious block-aligned transfer lengths."""
    paths = list(paths)
    if sample and len(paths) > 256:
        paths = [paths[i * (len(paths) - 1) // 255] for i in range(256)]
    if sample and failed:
        paths = list(dict.fromkeys([*failed, *paths]))[:256]
    problems = []
    probes = 0
    for path in paths:
        path = Path(path)
        if sample:
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            if size:
                if probes >= 3 or (size % 4096 and path not in failed):
                    continue
                probes += 1
        reason = file_problem(path)
        if reason:
            name = path.relative_to(root) if root and path.is_relative_to(root) else path
            problems.append(f"{name} ({reason})")
    return problems
