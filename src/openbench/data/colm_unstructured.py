"""Support for unstructured CWRF-coupled CoLM outputs using 1-based Fortran ``elmindex``.

CRESM (CAM6-CWRF-CoLM) writes daily CoLM history files on a 1-D ``element`` axis
without embedded ``lat``/``lon`` coordinates. Each entry in ``elmindex`` is a
1-based column-major (Fortran-order) flat index into the coupled CWRF mass grid
``(south_north, west_east)``: ``j = (idx - 1) % ny``, ``i = (idx - 1) // ny``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import xarray as xr

from openbench.data.coordinates import horizontal_pair, is_wrfout_name
from openbench.data.wrf import is_cwrf, is_wrf_grid, with_mass_coordinates
from openbench.util._nc_paths import open_nc_dataset, open_nc_header

_COUPLED_DIR_HINTS = ("CWRF", "cwrf", "WRF", "wrf")


def is_elmindex_dataset(ds) -> bool:
    """Return True for a NetCDF/xarray dataset on a 1-D ``element`` axis with ``elmindex``."""
    variables = getattr(ds, "variables", None)
    if variables is None:
        return False
    dims = ds.sizes if hasattr(ds, "sizes") else getattr(ds, "dimensions", {})
    if "element" not in dims or "elmindex" not in variables:
        return False
    if horizontal_pair(variables) is not None:
        return False
    var = variables["elmindex"]
    vdims = getattr(var, "dims", None) or getattr(var, "dimensions", ())
    return tuple(vdims) == ("element",)


def _read_elmindex_array(var) -> np.ndarray:
    arr = np.ma.asarray(var[:])
    if np.ma.is_masked(arr):
        raise ValueError("CoLM elmindex contains masked/missing values")
    data = np.asarray(arr)
    if data.ndim != 1 or data.size == 0:
        raise ValueError("CoLM elmindex must be a non-empty 1-D array")
    if data.dtype.kind in "iu":
        idx = data.astype(np.int64, copy=False)
    elif data.dtype.kind == "f" and np.isfinite(data).all() and np.all(data == np.floor(data)):
        idx = data.astype(np.int64)
    else:
        raise ValueError(f"CoLM elmindex must contain integer values, got dtype={data.dtype}")
    if np.unique(idx).size != idx.size:
        raise ValueError("CoLM elmindex contains duplicate element indices")
    return idx


def _wrf_header_shape(path: Path) -> tuple[int, int, bool] | None:
    import netCDF4

    try:
        with open_nc_header(netCDF4.Dataset, str(path), "r") as nc:
            if not is_wrf_grid(nc):
                return None
            ny = len(nc.dimensions["south_north"])
            nx = len(nc.dimensions["west_east"])
            return ny, nx, is_cwrf(nc.variables)
    except (OSError, RuntimeError, KeyError, ValueError):
        return None


def _candidate_wrf_dirs(directory: Path) -> list[Path]:
    seen: set[Path] = set()
    ordered: list[Path] = []

    def add(path: Path) -> None:
        if path.is_dir() and path not in seen:
            seen.add(path)
            ordered.append(path)

    add(directory)
    parent = directory.parent
    if parent.is_dir():
        for name in _COUPLED_DIR_HINTS:
            add(parent / name)
        try:
            for child in sorted(parent.iterdir()):
                if child.is_dir() and child != directory:
                    add(child)
        except OSError:
            pass
    return ordered


def discover_coupled_cwrf_mesh(directory: Path, sample_path: Path | None = None) -> Path | None:
    """Locate a coupled CWRF/WRF ``wrfout_*`` file matching the ``elmindex`` grid."""
    import netCDF4

    directory = Path(directory)
    if sample_path is None:
        candidates = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in {".nc", ".nc4"})
        sample_path = candidates[0] if candidates else None
    if sample_path is None or not Path(sample_path).is_file():
        return None

    try:
        with open_nc_header(netCDF4.Dataset, str(sample_path), "r") as nc:
            if not is_elmindex_dataset(nc):
                return None
            idx = _read_elmindex_array(nc.variables["elmindex"])
            max_elm = int(idx.max())
            if idx.min() < 1:
                return None
    except (OSError, RuntimeError, KeyError, ValueError):
        return None

    scored: list[tuple[tuple[int, int, int, str], Path]] = []
    for cand_dir in _candidate_wrf_dirs(directory):
        try:
            files = sorted(p for p in cand_dir.iterdir() if p.is_file() and is_wrfout_name(p.name))
        except OSError:
            continue
        if not files:
            continue
        # Only inspect the first wrfout file in each directory — all snapshots share the grid.
        probe = files[0]
        info = _wrf_header_shape(probe)
        if info is None:
            continue
        ny, nx, cwrf = info
        total = ny * nx
        if total < max_elm:
            continue
        exact_rank = 0 if total == max_elm else 1
        cwrf_rank = 0 if cwrf else 1
        hint_rank = 0 if cand_dir.name in _COUPLED_DIR_HINTS else 1
        scored.append(((cwrf_rank, exact_rank, hint_rank, str(probe)), probe))
        # Fast path: exact CWRF match in the preferred sibling directory.
        if cwrf_rank == 0 and exact_rank == 0 and hint_rank == 0:
            return probe

    if not scored:
        return None
    scored.sort(key=lambda item: item[0])
    return scored[0][1]


@lru_cache(maxsize=8)
def _load_wrf_geometry_cached(resolved_path: str, mtime_ns: int, size: int) -> tuple[int, int, np.ndarray, np.ndarray]:
    import xarray as xr

    del mtime_ns, size
    with open_nc_dataset(xr.open_dataset, resolved_path, decode_times=False, decode_timedelta=False) as ds:
        if not is_wrf_grid(ds):
            raise ValueError(f"Coupled mesh_file {resolved_path} is not a valid WRF/CWRF grid file")
        ds_geo = with_mass_coordinates(ds)
        lat = np.asarray(ds_geo["XLAT"].values, dtype=np.float64)
        lon = np.asarray(ds_geo["XLONG"].values, dtype=np.float64)
        if lat.ndim == 3:
            lat = lat[0]
        if lon.ndim == 3:
            lon = lon[0]
        if lat.ndim != 2 or lon.ndim != 2 or lat.shape != lon.shape:
            raise ValueError(f"Expected 2-D XLAT/XLONG in coupled mesh_file {resolved_path}")
        if not (np.isfinite(lat).all() and np.isfinite(lon).all()):
            raise ValueError(f"Non-finite XLAT/XLONG coordinates in coupled mesh_file {resolved_path}")
        lat = lat.copy()
        lon = lon.copy()
        lat.flags.writeable = False
        lon.flags.writeable = False
        return int(lat.shape[0]), int(lat.shape[1]), lat, lon


def load_wrf_grid_geometry(mesh_path: str | Path) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Load and cache ``(ny, nx, lat_2d, lon_2d)`` from a coupled WRF/CWRF ``wrfout`` file."""
    path = Path(mesh_path).expanduser().resolve()
    stat = path.stat()
    return _load_wrf_geometry_cached(str(path), stat.st_mtime_ns, stat.st_size)


def validate_elmindex_mesh(mesh_path: str | Path, sample_paths: Sequence[str | Path], *, deep: bool = False) -> None:
    """Validate that ``mesh_path`` matches the ``elmindex`` range across sampled CoLM files."""
    import xarray as xr

    ny, nx, _, _ = load_wrf_grid_geometry(mesh_path)
    total = ny * nx
    reference_idx: np.ndarray | None = None
    for src in sample_paths:
        with open_nc_dataset(xr.open_dataset, str(src), decode_times=False, decode_timedelta=False) as ds:
            if not is_elmindex_dataset(ds):
                continue
            idx = _read_elmindex_array(ds["elmindex"])
            if idx.min() < 1 or idx.max() > total:
                raise ValueError(
                    f"CoLM elmindex in {src} ranges [{int(idx.min())}, {int(idx.max())}], "
                    f"outside coupled WRF/CWRF grid bounds [1, {total}] ({ny}x{nx})"
                )
            if deep:
                if reference_idx is None:
                    reference_idx = idx
                elif not np.array_equal(idx, reference_idx):
                    raise ValueError(f"CoLM elmindex layout differs in {src}")


def expand_elmindex_to_wrf_grid(
    ds: xr.Dataset,
    mesh_path: str | Path,
    *,
    variables: Iterable[str] | None = None,
) -> xr.Dataset:
    """Scatter 1-D ``element`` variables onto the coupled CWRF ``(south_north, west_east)`` grid.

    When ``variables`` is provided and matches at least one ``element``-dimensioned
    variable in ``ds``, only matching variables are expanded (avoiding unnecessary
    I/O and scatter work for unrelated diagnostics in wide history files).
    """
    if not is_elmindex_dataset(ds):
        return ds
    import xarray as xr

    close_fn = getattr(ds, "close", None)
    ny, nx, lat_2d, lon_2d = load_wrf_grid_geometry(mesh_path)
    total = ny * nx
    idx = _read_elmindex_array(ds["elmindex"])
    if idx.min() < 1 or idx.max() > total:
        raise ValueError(
            f"CoLM elmindex ranges [{int(idx.min())}, {int(idx.max())}], "
            f"outside coupled WRF/CWRF grid bounds [1, {total}] ({ny}x{nx})"
        )
    idx0 = idx - 1
    row_idx = idx0 % ny
    col_idx = idx0 // ny

    selected_names: set[str] | None = None
    if variables is not None:
        wanted = {str(v).casefold() for v in variables if v}
        if wanted:
            matched = {
                name
                for name, var in ds.data_vars.items()
                if name != "elmindex" and "element" in var.dims and name.casefold() in wanted
            }
            if matched:
                selected_names = matched

    data_vars: dict[str, xr.DataArray | tuple] = {}
    for name, var in ds.data_vars.items():
        if name == "elmindex":
            continue
        if "element" not in var.dims:
            data_vars[name] = var
            continue
        if selected_names is not None and name not in selected_names:
            continue
        axis = var.dims.index("element")
        arr = np.asarray(var.values)
        out_dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float64
        out_shape = (*arr.shape[:axis], ny, nx, *arr.shape[axis + 1 :])
        grid = np.full(out_shape, np.nan, dtype=out_dtype)
        # Move element axis to 0 for clean vectorized scatter across arbitrary extra dims.
        moved = np.moveaxis(arr, axis, 0)
        target = np.moveaxis(grid, (axis, axis + 1), (0, 1))
        target[row_idx, col_idx, ...] = moved
        new_dims = (*var.dims[:axis], "south_north", "west_east", *var.dims[axis + 1 :])
        data_vars[name] = (new_dims, grid, dict(var.attrs))

    coords = {k: v for k, v in ds.coords.items() if k not in {"elmindex", "element"} and "element" not in v.dims}
    coords["XLAT"] = (("south_north", "west_east"), lat_2d.copy(), {"units": "degrees_north", "long_name": "latitude"})
    coords["XLONG"] = (("south_north", "west_east"), lon_2d.copy(), {"units": "degrees_east", "long_name": "longitude"})
    out = xr.Dataset(data_vars=data_vars, coords=coords, attrs=dict(ds.attrs))
    out.encoding = dict(ds.encoding)
    if callable(close_fn) and hasattr(out, "set_close"):
        out.set_close(close_fn)
    return out
