"""Coordinate Cartopy's lazy Natural Earth downloads between plotting processes."""

from __future__ import annotations

import os
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import cartopy
from cartopy.feature import NaturalEarthFeature
from cartopy.io import Downloader
from cartopy.io.shapereader import NEShpDownloader


def _complete(path: Path) -> bool:
    """Detect interrupted extractions, including files cut off after the header."""
    try:
        for suffix in (".dbf", ".shx", ".shp"):
            with path.with_suffix(suffix).open("rb") as part:
                size = os.fstat(part.fileno()).st_size
                header = part.read(28)
            if len(header) < 28:
                return False
            if suffix == ".dbf":
                records, offset, width = struct.unpack_from("<IHH", header, 4)
                if offset < 32 or not width or size < offset + records * width:
                    return False
            # Shape and index headers give the file length in 16-bit words.
            elif size < 100 or size != 2 * int.from_bytes(header[24:28], "big"):
                return False
    except FileNotFoundError:
        return False
    return True


def _ensure_layer(resolution: str, category: str, name: str) -> None:
    downloader = Downloader.from_config(("shapefiles", "natural_earth", resolution, category, name))
    if type(downloader) is not NEShpDownloader:
        return  # Custom downloaders own their file layout and caching policy.

    params = dict(config=cartopy.config, resolution=resolution, category=category, name=name)
    target = Path(downloader.target_path(params))
    shared = downloader.pre_downloaded_path(params)
    if shared and Path(shared).exists() and Path(shared).resolve() != target.resolve():
        if not _complete(Path(shared)):
            raise OSError(f"Incomplete pre-installed Natural Earth layer: {shared}")
        return
    if _complete(target):
        return

    from openbench.runner.cache import _file_lock

    with _file_lock(target.with_suffix(".shp.lock")):
        if _complete(target):
            return
        with TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / target.name
            downloader.acquire_resource(staged, params)
            if not _complete(staged):
                raise OSError(f"Incomplete Natural Earth download for {target}")
            # Cartopy treats .shp alone as a cache hit. Publish it last, even on repair.
            if target.exists():
                target.replace(Path(tmp) / "old.shp")
            for part in staged.parent.glob(f"{staged.stem}.*"):
                if part != staged:
                    part.replace(target.with_suffix(part.suffix))
            staged.replace(target)


class MapFeature(NaturalEarthFeature):
    def with_scale(self, new_scale):
        return type(self)(self.category, self.name, new_scale, **self.kwargs)

    def geometries(self):
        # Cartopy selects the adaptive land/lake resolution at draw time.
        _ensure_layer(self.scale, self.category, self.name)
        return super().geometries()
