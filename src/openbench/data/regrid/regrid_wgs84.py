from collections import OrderedDict
from hashlib import sha256
import logging
from pathlib import Path
import threading
from zipfile import BadZipFile

import numpy as np
import xarray as xr

from openbench.util.netcdf import write_file_atomic

logger = logging.getLogger(__name__)

CURVILINEAR_WEIGHT_VERSION = "curvilinear-delaunay-v1"
_CURVILINEAR_CACHE_MAXSIZE = 16
_CURVILINEAR_CACHE_LOCK = threading.Lock()
_CURVILINEAR_WEIGHT_CACHE: OrderedDict[str, tuple[object, np.ndarray, tuple[int, int]]] = OrderedDict()


def clear_curvilinear_weight_cache() -> None:
    """Clear the in-memory LRU cache of curvilinear Delaunay weight matrices."""
    with _CURVILINEAR_CACHE_LOCK:
        _CURVILINEAR_WEIGHT_CACHE.clear()


def _curvilinear_digest(*arrays: np.ndarray) -> str:
    stamp = sha256(CURVILINEAR_WEIGHT_VERSION.encode())
    for arr in arrays:
        contiguous = np.ascontiguousarray(arr)
        stamp.update(repr((contiguous.shape, contiguous.dtype.str)).encode())
        stamp.update(contiguous)
    return stamp.hexdigest()


def _curvilinear_weight_key(lat: np.ndarray, lon: np.ndarray, target_lat: np.ndarray, target_lon: np.ndarray) -> str:
    return _curvilinear_digest(
        np.asarray(lat, dtype=np.float64),
        np.asarray(lon, dtype=np.float64),
        np.asarray(target_lat, dtype=np.float64),
        np.asarray(target_lon, dtype=np.float64),
    )


def _curvilinear_weights(
    lat: np.ndarray,
    lon: np.ndarray,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    *,
    cache_dir: str | Path | None = None,
):
    from scipy.sparse import csr_matrix
    from scipy.spatial import Delaunay

    key = _curvilinear_weight_key(lat, lon, target_lat, target_lon)
    with _CURVILINEAR_CACHE_LOCK:
        cached = _CURVILINEAR_WEIGHT_CACHE.get(key)
        if cached is not None:
            _CURVILINEAR_WEIGHT_CACHE.move_to_end(key)
            return cached

    cache_path = Path(cache_dir) / f"curvilinear-{key}.npz" if cache_dir is not None else None
    if cache_path is not None:
        try:
            with np.load(cache_path, allow_pickle=False) as saved:
                shape = tuple(int(v) for v in saved["shape"])
                components = (saved["data"], saved["indices"], saved["indptr"])
                empty = np.asarray(saved["empty"], dtype=bool)
                checksum = _curvilinear_digest(saved["shape"], *components, empty)
                if saved["key"].item() == key and saved["checksum"].item() == checksum:
                    matrix = csr_matrix(components, shape=(shape[0] * shape[1], lat.size))
                    matrix.check_format(full_check=True)
                    entry = (matrix, empty, shape)
                    with _CURVILINEAR_CACHE_LOCK:
                        _CURVILINEAR_WEIGHT_CACHE[key] = entry
                        _CURVILINEAR_WEIGHT_CACHE.move_to_end(key)
                        while len(_CURVILINEAR_WEIGHT_CACHE) > _CURVILINEAR_CACHE_MAXSIZE:
                            _CURVILINEAR_WEIGHT_CACHE.popitem(last=False)
                    return entry
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass  # Absent or corrupt cache; rebuild from coordinates below.

    x, y = np.meshgrid(target_lon, target_lat)
    samples = np.column_stack((x.ravel(), y.ravel()))
    tri = Delaunay(np.column_stack((lon.ravel(), lat.ravel())))
    simplex = tri.find_simplex(samples)
    rows = np.flatnonzero(simplex >= 0)
    cells = tri.simplices[simplex[rows]]
    # Reject triangles that bridge the concave edges of a projected domain.
    iy, ix = np.unravel_index(cells, lat.shape)
    inside = (np.ptp(iy, axis=1) <= 1) & (np.ptp(ix, axis=1) <= 1)
    rows, cells = rows[inside], cells[inside]
    transform = tri.transform[simplex[rows]]
    pair = np.einsum("ijk,ik->ij", transform[:, :2], samples[rows] - transform[:, 2])
    weights = np.column_stack((pair, 1 - pair.sum(axis=1)))
    matrix = csr_matrix((weights.ravel(), (np.repeat(rows, 3), cells.ravel())), shape=(x.size, lat.size))
    matrix.eliminate_zeros()
    empty = np.diff(matrix.indptr) == 0
    shape = (int(x.shape[0]), int(x.shape[1]))

    if cache_path is not None:
        shape_arr = np.asarray(shape, dtype=np.int64)
        arrays = {
            "shape": shape_arr,
            "data": matrix.data,
            "indices": matrix.indices,
            "indptr": matrix.indptr,
            "empty": empty,
        }
        checksum = _curvilinear_digest(*arrays.values())
        write_file_atomic(
            cache_path,
            lambda tmp: np.savez(tmp, key=key, checksum=checksum, **arrays),
            suffix=".npz",
        )

    entry = (matrix, empty, shape)
    with _CURVILINEAR_CACHE_LOCK:
        _CURVILINEAR_WEIGHT_CACHE[key] = entry
        _CURVILINEAR_WEIGHT_CACHE.move_to_end(key)
        while len(_CURVILINEAR_WEIGHT_CACHE) > _CURVILINEAR_CACHE_MAXSIZE:
            _CURVILINEAR_WEIGHT_CACHE.popitem(last=False)
    return entry


def convert_to_wgs84_scipy(
    ds: xr.Dataset,
    resolution=0.1,
    *,
    target=None,
    cache_dir: str | Path | None = None,
) -> xr.Dataset:
    """Linear interpolation on a static regional mesh with cached weights and batched CSR matmul."""
    lat, lon = ds.lat.values, ds.lon.values
    if lat.ndim != 2 or ds.lat.dims != ds.lon.dims:
        raise ValueError("Expected paired 2-D lat/lon coordinates")
    center = float(lon.flat[0])

    def local(values):
        return (values.astype(float) - center + 180) % 360 - 180 + center

    lon = local(lon)
    if np.ptp(lon) >= 180:
        raise ValueError("Linear curvilinear interpolation requires a regional domain narrower than 180 degrees")
    if target is None:
        target = xr.Dataset(
            coords={
                "lat": np.arange(lat.min(), lat.max(), resolution),
                "lon": np.arange(lon.min(), lon.max(), resolution),
            }
        )
    target_lon_local = local(target.lon.values)
    matrix, empty, target_shape = _curvilinear_weights(
        lat, lon, target.lat.values, target_lon_local, cache_dir=cache_dir
    )
    src_size = lat.size
    ny_tgt, nx_tgt = target_shape
    has_empty = bool(empty.any())

    def interpolate_batch(values: np.ndarray) -> np.ndarray:
        lead_shape = values.shape[:-2]
        flat = np.asarray(values, dtype=np.float64).reshape(-1, src_size)
        if flat.shape[0] == 1:
            out = matrix @ flat[0]
            if has_empty:
                out[empty] = np.nan
            return out.reshape(*lead_shape, ny_tgt, nx_tgt)
        out = (matrix @ flat.T).T
        if has_empty:
            out[:, empty] = np.nan
        return out.reshape(*lead_shape, ny_tgt, nx_tgt)

    result = xr.Dataset(coords={"lat": target.lat, "lon": target.lon}, attrs=ds.attrs)
    for name, data in ds.data_vars.items():
        if not set(ds.lat.dims).issubset(data.dims):
            continue
        result[name] = xr.apply_ufunc(
            interpolate_batch,
            data,
            input_core_dims=[list(ds.lat.dims)],
            output_core_dims=[["lat", "lon"]],
            exclude_dims=set(ds.lat.dims),
            vectorize=False,
            dask="parallelized",
            output_dtypes=[float],
            dask_gufunc_kwargs={"output_sizes": {"lat": ny_tgt, "lon": nx_tgt}, "allow_rechunk": True},
            keep_attrs=True,
        )
    result.lat.attrs.update(standard_name="latitude", units="degrees_north", axis="Y")
    result.lon.attrs.update(standard_name="longitude", units="degrees_east", axis="X")
    return result


def convert_to_wgs84_xesmf(
    ds: xr.Dataset,
    resolution=0.1,
    method: str = "conservative",
    *,
    cache_dir: str | None = None,
) -> xr.Dataset:
    import xesmf as xe

    min_lon, max_lon = ds.lon.min().item(), ds.lon.max().item()
    min_lat, max_lat = ds.lat.min().item(), ds.lat.max().item()

    new_lon = np.arange(min_lon, max_lon, resolution)
    new_lat = np.arange(min_lat, max_lat, resolution)

    target_grid = xr.Dataset(
        {
            "lat": (["lat"], new_lat),
            "lon": (["lon"], new_lon),
        }
    )

    from openbench.data.regrid.xesmf_cache import cached_regridder, default_weight_cache_dir

    regridder = cached_regridder(
        xe,
        ds,
        target_grid,
        method,
        cache_dir=cache_dir or default_weight_cache_dir(),
        periodic=False,
    )

    # Step 3: Perform the regridding
    new_data_vars = {}
    for var_name, data in ds.data_vars.items():
        logger.info("Regridding %s", var_name)
        regridded_data = regridder(data)
        new_data_vars[var_name] = regridded_data

    # Build coords explicitly — putting None as a coord value silently
    # creates a None-valued coordinate that breaks downstream sortby /
    # alignment ops. Only include time when ds actually has it.
    coords = {"lat": new_lat, "lon": new_lon}
    if "time" in ds.coords:
        coords["time"] = ds.time.values
    new_ds = xr.Dataset(new_data_vars, coords=coords)

    new_ds.lat.attrs.update(
        {"standard_name": "latitude", "long_name": "latitude", "units": "degrees_north", "axis": "Y"}
    )

    new_ds.lon.attrs.update(
        {"standard_name": "longitude", "long_name": "longitude", "units": "degrees_east", "axis": "X"}
    )

    return new_ds
