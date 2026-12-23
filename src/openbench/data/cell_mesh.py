"""External fixed-cell geometry for conservative grid comparisons."""

from pathlib import Path

import numpy as np
import xarray as xr

from openbench.data.coordinates import cell_degrees, cell_validity, horizontal_pair, is_cell_axis, mesh_pairs
from openbench.data.unstructured import _polygon, _sphere, conservative_target
from openbench.util._nc_paths import open_nc_dataset


def _degrees(coord, direction, fallback=""):
    units = coord.attrs.get("units", fallback)
    values = cell_degrees(coord.name, coord.values.astype(float), units, direction)
    limit = 90 if direction == "north" else 360
    if not np.all(np.abs(values) <= limit):
        raise ValueError(f"Invalid mesh coordinates in {coord.name}")
    return values if direction == "north" else (values + 180) % 360 - 180


def _verify_unlabelled_area(y, x, area):
    """Some triangular meshes omit units. Check the spherical excess before accepting m²."""
    if x.shape[1] != 3:
        raise ValueError("mesh_file cell_area must declare square metres")
    a, b, c = (_sphere(y[:, i], x[:, i]) for i in range(3))
    numerator = np.abs((a * np.cross(b, c)).sum(axis=1))
    denominator = 1 + (a * b + b * c + a * c).sum(axis=1)
    expected = 2 * np.arctan2(numerator, denominator) * 6_371_000**2
    if not np.allclose(area, expected, rtol=0.01, atol=0):
        raise ValueError("Unlabelled cell_area does not match spherical triangle areas in square metres")


def _geometry(mesh, *, sample=False):
    pair = horizontal_pair(mesh.variables)
    if not pair or "cell_area" not in mesh:
        raise ValueError("mesh_file requires cell centres, polygon bounds and cell_area in m2")
    area = mesh["cell_area"]
    if not is_cell_axis(area.dims) or not area.size:
        raise ValueError("Expected cell_area on one cell axis")
    units = str(area.attrs.get("units", "")).lower().replace(" ", "")
    if units and units not in {"m2", "m^2", "m**2", "m²"}:
        raise ValueError("mesh_file cell_area must use square metres")
    dim = area.dims[0]
    if sample:
        mesh = mesh.isel({dim: [0, area.size // 2, area.size - 1]})
    areas = mesh.cell_area.values.astype(float)
    if not (np.isfinite(areas) & (areas > 0)).all():
        raise ValueError("Expected positive finite cell_area")
    centres, bounds = [], []
    for name, direction in zip(pair, ("north", "east"), strict=True):
        coord = mesh[name]
        key = coord.attrs.get("bounds", f"{name}_vertices")
        if coord.dims != (dim,) or key not in mesh:
            raise ValueError(f"Missing fixed cell centres or bounds for {name}")
        vertices = mesh[key]
        if vertices.ndim != 2 or dim not in vertices.dims:
            raise ValueError(f"Expected polygon vertices for {name} on {dim}")
        centres.append(_degrees(coord, direction))
        bounds.append(_degrees(vertices.transpose(dim, ...), direction, coord.attrs.get("units", "")))
    y, x = bounds
    if x.shape != y.shape or x.shape[1] < 3:
        raise ValueError("Expected matching polygon bounds")
    if not units:
        _verify_unlabelled_area(y, x, areas)
    # Keep seam cells narrow for both centre checks and the regional prefilter.
    seam = np.ptp(x, axis=1) >= 180
    x[seam] = np.unwrap(x[seam], period=360)
    west, east = x.min(axis=1), x.max(axis=1)
    south, north = y.min(axis=1), y.max(axis=1)
    for i in np.flatnonzero((east - west >= 180) | (np.abs(y) == 90).any(axis=1)):
        west[i], low, east[i], high = _polygon(np.column_stack((x[i], y[i]))).bounds
        south[i], north[i] = np.rad2deg(np.arcsin([low, high]))
    lat, lon = centres
    delta = (lon - (east + west) / 2 + 180) % 360 - 180
    if ((np.abs(delta) > (east - west) / 2 + 1e-7) | (lat < south - 1e-7) | (lat > north + 1e-7)).any():
        raise ValueError("Cell centres do not match polygon bounds")
    return area.size, centres, areas, y, x


def _check_centres(geometry, lat, lon):
    _, (expected_y, expected_x), area, _, _ = geometry
    # GRIB centre coordinates can be quantised. Never allow a substantial fraction of a cell.
    limit = np.minimum(0.0003, np.sqrt(area) / 1_110_000)
    dx = (lon - expected_x + 180) % 360 - 180
    if not ((np.abs(lat - expected_y) <= limit) & (np.abs(dx) <= limit)).all():
        raise ValueError("mesh_file cell centres or cell order differ from the simulation")


def check_mesh(path, files, *, deep, candidates=()):
    """Read the mesh once per selection. A quick check only compares three cells."""
    from openbench.data.colm_unstructured import is_elmindex_dataset, validate_elmindex_mesh

    geometry = None
    requested = {name.lower() for name in candidates}
    for idx, source in enumerate(files):
        with open_nc_dataset(xr.open_dataset, source, decode_times=False, decode_timedelta=False) as ds:
            if idx == 0 and is_elmindex_dataset(ds):
                validate_elmindex_mesh(path, files, deep=deep)
                return
            pairs = mesh_pairs(ds.variables)
            dimensions = {dim for name, var in ds.data_vars.items() if name.lower() in requested for dim in var.dims}
            pair = next(
                (
                    pair
                    for axis, pair in pairs.items()
                    if is_cell_axis(axis) and (not dimensions or axis[0] in dimensions)
                ),
                None,
            )
            if not pair:
                continue
            if geometry is None:
                with open_nc_dataset(xr.open_dataset, path, decode_times=False) as mesh:
                    geometry = _geometry(mesh, sample=not deep)
            size = ds[pair[0]].size
            if size != geometry[0]:
                raise ValueError(f"mesh_file cell count differs from {source}")
            if not deep:
                ds = ds.isel({ds[pair[0]].dims[0]: [0, size // 2, size - 1]})
            _check_centres(geometry, _degrees(ds[pair[0]], "north"), _degrees(ds[pair[1]], "east"))


def remap_cells(data, grid, resolution, path, casedir, *, totals=False):
    """Map intensive values over finite support, or distribute extensive per-cell totals."""
    with open_nc_dataset(xr.open_dataset, path, decode_times=False) as mesh:
        geometry = _geometry(mesh)
    size, _, areas, y, x = geometry
    if size != data.lat.size:
        raise ValueError("mesh_file cell count differs from the simulation")
    _check_centres(geometry, data.lat.values, data.lon.values)
    dim = data.lat.dims[0]
    lat, lon = grid.lat.values, grid.lon.values
    if not len(lat) or not len(lon):
        raise ValueError("Empty target grid for mesh_file")
    # Great-circle edges can bow beyond vertex latitudes. Retain a full edge-length margin.
    west, east = x.min(axis=1), x.max(axis=1)
    margin = east - west + np.ptp(y, axis=1)
    offset = (west + east - lon[0] - lon[-1]) / 2
    half_span = (east - west + lon[-1] - lon[0] + resolution) / 2
    polar = (east - west >= 180) | (np.abs(y) == 90).any(axis=1)
    keep = (
        ((np.abs((offset + 180) % 360 - 180) <= half_span) | polar)
        & (y.max(axis=1) + margin >= lat[0] - resolution / 2)
        & (y.min(axis=1) - margin <= lat[-1] + resolution / 2)
    )
    if "valid" in data and data.valid.dims == (dim,):
        keep &= cell_validity(data.valid.values)
    indices = np.flatnonzero(keep)
    if not indices.size:
        raise ValueError("No valid mesh cells overlap the target grid")
    vertices = np.stack((x[indices], y[indices]), axis=-1).reshape(-1, 2)
    links = np.arange(len(vertices)).reshape(len(indices), -1)
    area = areas[indices]
    cache = Path(casedir) / "scratch" / "cell_weights" if casedir else None
    _, _, weights = conservative_target(
        vertices, links, area, np.ones(len(indices), bool), resolution, cache, target=(lat, lon)
    )
    if not weights.matrix.nnz:
        raise ValueError("No valid mesh cells overlap the target grid")

    def apply(block):
        values = block.reshape(-1, len(indices))
        if totals:
            density = np.where(np.isfinite(values), values / area, 0)
            mapped = (weights.matrix @ density.T).T.reshape(len(values), *weights.shape)
            mapped[weights.coverage(values) == 0] = np.nan
        else:
            mapped = weights.apply(values)
        return mapped.reshape(*block.shape[:-1], *weights.shape)

    result = grid.copy()
    for name, field in data.data_vars.items():
        if dim not in field.dims or name in ("valid", "cellID", "cell_area"):
            continue
        selected = field.isel({dim: indices})
        if (
            selected.chunks
            or selected.nbytes > 32 * 1024**2
            or selected.sizes.get("time", 1) * lat.size * lon.size > 2**22
        ):
            chunks = {dim: -1}
            if "time" in field.dims:
                chunks["time"] = max(1, 2**22 // max(len(indices), len(lat) * len(lon)))
            selected = selected.chunk(chunks)
        result[name] = xr.apply_ufunc(
            apply,
            selected,
            input_core_dims=[[dim]],
            output_core_dims=[["lat", "lon"]],
            dask="parallelized",
            output_dtypes=[float],
            keep_attrs=True,
            dask_gufunc_kwargs={"output_sizes": {"lat": len(lat), "lon": len(lon)}},
        )
    return result
