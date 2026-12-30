"""Canonical coordinate name definitions — single source of truth.

All modules that need to identify or rename lat/lon/time coordinates
should import from here instead of maintaining their own mapping.
"""

import os
import re
from pathlib import Path

# Maps non-standard coordinate names → canonical names.
# Used by processing, evaluation, visualization, scanner, etc.
COORDINATE_MAP: dict[str, str] = {
    # Longitude variants → "lon"
    "longitude": "lon",
    "Longitude": "lon",
    "LONGITUDE": "lon",
    "LON": "lon",
    "long": "lon",
    "Long": "lon",
    "LONG": "lon",
    "lon_cama": "lon",
    "lon_ucat": "lon",
    "lon0": "lon",
    "x": "lon",
    "X": "lon",
    "XLONG": "lon",
    "nav_lon": "lon",
    # Latitude variants → "lat"
    "latitude": "lat",
    "Latitude": "lat",
    "LATITUDE": "lat",
    "LAT": "lat",
    "lat_cama": "lat",
    "lat_ucat": "lat",
    "lat0": "lat",
    "y": "lat",
    "Y": "lat",
    "XLAT": "lat",
    "nav_lat": "lat",
    # Time variants → "time"
    "Time": "time",
    "TIME": "time",
    "t": "time",
    "T": "time",
    "XTIME": "time",
    "valid_time": "time",
    # WRF dimension names → standard
    "south_north": "lat",
    "west_east": "lon",
    "bottom_top": "level",
    "soil_layers_stag": "soil",
}

VERTICAL_COORDINATE_MAP: dict[str, str] = {
    "elevation": "elev",
    "Elevation": "elev",
    "ELEV": "elev",
    "height": "elev",
    "HEIGHT": "elev",
    "z": "elev",
    "Z": "elev",
    "h": "elev",
    "H": "elev",
    "alt": "elev",
    "altitude": "elev",
}

COORDINATE_MAP_WITH_VERTICAL: dict[str, str] = {
    **COORDINATE_MAP,
    **VERTICAL_COORDINATE_MAP,
}

# Ordered lists for probing — first match wins.
# Use these when searching for a coordinate in an unknown dataset.
LAT_NAMES: tuple[str, ...] = (
    "lat",
    "latitude",
    "Latitude",
    "LAT",
    "LATITUDE",
    "lat_cama",
    "lat_ucat",
    "lat0",
    "nav_lat",
    "XLAT",
    "clat",
    "vlat",
    "latVertex",
    "elat",
    "latEdge",
    "y",
    "Y",
)

LON_NAMES: tuple[str, ...] = (
    "lon",
    "longitude",
    "Longitude",
    "LON",
    "LONGITUDE",
    "long",
    "Long",
    "LONG",
    "lon_cama",
    "lon_ucat",
    "lon0",
    "nav_lon",
    "XLONG",
    "clon",
    "vlon",
    "lonVertex",
    "elon",
    "lonEdge",
    "x",
    "X",
)

# Station/site dimension names (lowercase for case-insensitive matching)
STN_DIM_NAMES: frozenset[str] = frozenset(
    {
        "station",
        "site",
        "sites",
        "stations",
        "n_stations",
        "n_station",
        "nstations",
        "nstation",
        "location",
        "locations",
        "point",
        "points",
        "stid",
        "_station_point",
    }
)


# Lake records use a feature axis. Keep generic simulation grid inference unchanged.
MERGED_STATION_DIM_NAMES = STN_DIM_NAMES | {"lake"}


def valid_station_location(lon: float | None, lat: float | None) -> bool:
    """Accept signed and unsigned longitudes, excluding finite sentinels such as -9999."""
    return lon is not None and lat is not None and -360 <= lon <= 360 and -90 <= lat <= 90


def find_lat_name(names) -> str | None:
    """Find the latitude coordinate name in a collection of names."""
    name_set = set(names)
    for candidate in LAT_NAMES:
        if candidate in name_set:
            return candidate
    return None


def find_lon_name(names) -> str | None:
    """Find the longitude coordinate name in a collection of names."""
    name_set = set(names)
    for candidate in LON_NAMES:
        if candidate in name_set:
            return candidate
    return None


def with_cdo_grid_attrs(data):
    """Let CDO identify geographic axes without modifying the caller's coordinates."""
    prepared = data.copy(deep=False)
    for name, standard, units in (("lon", "longitude", "degrees_east"), ("lat", "latitude", "degrees_north")):
        if name in prepared.coords:
            attrs = prepared.coords[name].attrs
            attrs.setdefault("standard_name", standard)
            attrs.setdefault("units", units)
    return prepared


# Raw extension strings for use in regex and os.path patterns.
NC_SUFFIXES: tuple[str, ...] = (".nc", ".nc4", ".NC", ".NC4")
NC_EXTENSIONS: tuple[str, ...] = tuple(f"*{suffix}" for suffix in NC_SUFFIXES)
GRIB_SUFFIXES: tuple[str, ...] = (".grib", ".grib2", ".grb", ".grb2")


_PROJECTION_AXES = {"projection_y_coordinate": "lat", "projection_x_coordinate": "lon"}


def _spatial_standard_name(coord):
    return str(coord.attrs.get("standard_name", "")).strip().lower()


def spatial_axis(coord):
    """Resolve geographic CF metadata before conventional dimension names."""
    standard = _spatial_standard_name(coord)
    if standard in ("latitude", "longitude"):
        return COORDINATE_MAP[standard]
    if standard in _PROJECTION_AXES:
        return _PROJECTION_AXES[standard]
    return COORDINATE_MAP.get(coord.name, coord.name)


def is_spatial_index(coord):
    """Distinguish model indices and projected axes from geographic labels."""
    standard = _spatial_standard_name(coord)
    if standard in ("latitude", "longitude"):
        return False
    return standard in _PROJECTION_AXES or str(coord.name).lower() in {"x", "y", "south_north", "west_east"}


def physical_spatial_coord(data, axis):
    """Prefer geographic labels over model indices and projected coordinates."""
    candidates = [c for c in data.coords.values() if spatial_axis(c) == axis]
    geographic = [c for c in candidates if not is_spatial_index(c)]
    if geographic:
        candidates = geographic
    elif any(
        str(c.name).lower() not in {"x", "y"} or _spatial_standard_name(c) in _PROJECTION_AXES for c in candidates
    ):
        # Legacy files may store degrees on bare x/y, unlike WRF indices or projected axes.
        raise ValueError(f"Missing geographic {axis} coordinate for grid indices or projected axes")
    aux = [c for c in candidates if c.name not in data.dims]
    if aux:
        if any(not c.variable.equals(aux[0].variable) for c in aux[1:]):
            raise ValueError(f"Ambiguous spatial coordinates for {axis}")
        return aux[0]
    return candidates[0] if candidates else None


def coordinate_roundoff(values):
    """Per-label uncertainty in degrees, before any longitude wrapping or dtype conversion."""
    import numpy as np

    values = np.asarray(values)
    # Allow for accumulated float64 error on regularly stepped grids. Add half
    # a storage unit per label, rather than scaling by the largest grid value.
    if values.dtype.kind == "f":
        half_ulp = 0.5 * np.abs(np.spacing(values).astype(np.float64))
        per_label = 5e-11 + half_ulp
        if values.dtype.itemsize >= 8 and values.ndim == 1 and values.size > 1:
            finite = values[np.isfinite(values)]
            if finite.size > 1:
                max_abs = float(np.max(np.abs(finite)))
                drift = min(1e-7, float(values.size) * float(np.spacing(max_abs)))
                return np.maximum(per_label, drift + half_ulp)
        return per_label
    return np.full(values.shape, 5e-11)


def snap_spatial_coords(s, o, *, dims: tuple[str, ...] = ("lat", "lon")):
    """Snap equivalent 1-D spatial coordinate labels of ``s`` onto ``o`` within roundoff."""
    import numpy as np

    for d in dims:
        if d not in s.dims or d not in o.dims or d not in s.coords or d not in o.coords:
            continue
        s_coord = s.coords[d]
        o_coord = o.coords[d]
        if s_coord.dtype.kind not in "fiu" or o_coord.dtype.kind not in "fiu":
            continue
        s_vals = np.asarray(s_coord.values, dtype=np.float64)
        o_vals = np.asarray(o_coord.values, dtype=np.float64)
        if not (s_vals.size and o_vals.size):
            continue
        if s_coord.dtype == o_coord.dtype and s_vals.shape == o_vals.shape and np.array_equal(s_vals, o_vals):
            continue
        o_order = np.argsort(o_vals)
        o_sorted = o_vals[o_order]
        idx = np.searchsorted(o_sorted, s_vals)
        hi = np.clip(idx, 0, o_sorted.size - 1)
        lo = np.clip(idx - 1, 0, o_sorted.size - 1)
        d_hi = np.abs(o_sorted[hi] - s_vals)
        d_lo = np.abs(o_sorted[lo] - s_vals)
        use_lo = d_lo <= d_hi
        nearest = o_order[np.where(use_lo, lo, hi)]
        best_dist = np.minimum(d_lo, d_hi)
        tol = coordinate_roundoff(s_coord.values) + coordinate_roundoff(o_coord.values)[nearest]
        # Avoid collapsing nearby but distinct grid cells onto the same label.
        for gaps in (np.diff(o_sorted), np.diff(np.sort(s_vals))):
            tol = np.minimum(tol, 0.25 * np.min(gaps[gaps > 0], initial=np.inf))
        snap = np.isfinite(best_dist) & (best_dist <= tol)
        if snap.any():
            if snap.all():
                s = s.assign_coords({d: o_coord.values[nearest]})
            else:
                new_vals = np.where(snap, o_vals[nearest], s_vals)
                if o_coord.dtype.kind == "f" and s_coord.dtype.kind == "f":
                    common = np.result_type(o_coord.dtype, s_coord.dtype)
                    if o_coord.dtype != common:
                        o = o.assign_coords({d: o_coord.values.astype(common)})
                    new_vals = new_vals.astype(common)
                s = s.assign_coords({d: new_vals})
    return s, o


def is_grib_name(name: str) -> bool:
    """Return True when a filename uses a supported GRIB/GRIB2 extension."""
    return str(name).lower().endswith(GRIB_SUFFIXES)


_PRESSURE_DIM_CANDIDATES: tuple[str, ...] = ("isobaricInhPa", "pressure_level", "plev", "level", "lev")


def select_pressure_level(data, level_hpa: float):
    """Select one isobaric level (specified in hPa) from a Dataset or DataArray."""
    import numpy as np

    level_hpa = float(level_hpa)
    if not np.isfinite(level_hpa) or level_hpa <= 0:
        raise ValueError(f"pressure_level must be a positive finite number in hPa, got {level_hpa!r}")
    dims = set(data.dims)
    pdim = next((name for name in _PRESSURE_DIM_CANDIDATES if name in dims), None)
    if pdim is None:
        raise ValueError(
            f"Requested pressure_level={level_hpa:g} hPa, but no pressure dimension found in {list(data.dims)}"
        )
    if pdim not in data.coords:
        raise ValueError(f"Pressure dimension {pdim!r} has no coordinate values for level selection")
    coord = data.coords[pdim]
    vals = np.asarray(coord.values, dtype=float)
    units = str(coord.attrs.get("units", "")).strip().lower()
    in_pa = units in {"pa", "pascal", "pascals"} or (vals.size > 0 and float(np.nanmax(np.abs(vals))) > 2000.0)
    target = level_hpa * 100.0 if in_pa else level_hpa
    idx = int(np.nanargmin(np.abs(vals - target)))
    found = float(vals[idx])
    tol_atol = 5.0 if in_pa else 0.05
    if not np.isclose(found, target, rtol=1e-4, atol=tol_atol):
        display_vals = vals / 100.0 if in_pa else vals
        raise ValueError(
            f"Requested pressure_level={level_hpa:g} hPa not found in {pdim!r} "
            f"(available hPa: {[round(float(v), 2) for v in display_vals[:20]]})"
        )
    return data.isel({pdim: idx}, drop=True)


def native_field_dims(variables, name):
    """Treat a reach vector as one record only when a single valid time is declared."""
    field = variables[name]
    dims = field.dims if hasattr(field, "dims") else field.dimensions
    if dims != ("feature_id",) or name.lower() in {
        "order",
        "elevation",
        "latitude",
        "longitude",
        "feature_id",
        "valid",
    }:
        return dims
    ids = variables.get("feature_id")
    clock = variables.get("time")
    if ids is None or clock is None or clock.shape != (1,):
        return dims
    role = ids.attrs.get("cf_role") if hasattr(ids, "attrs") else getattr(ids, "cf_role", None)
    clock_dims = clock.dims if hasattr(clock, "dims") else clock.dimensions
    if role == "timeseries_id" and clock_dims == ("time",):
        return ("time", "feature_id")
    return dims


def is_cell_axis(dims) -> bool:
    return len(dims) == 1 and dims[0].lower() in {
        "ncells",
        "ncell",
        "cell",
        "cells",
        "ncol",
        "grid_cell",
        "grid_index",
        "values",
        "rgrid",
    }


def mesh_location(dims) -> str | None:
    """The mesh geometry and the location of values on it are independent."""
    if is_cell_axis(dims):
        return "cell"
    if len(dims) == 1 and dims[0].lower() in {"node", "nodes", "nnode", "nnodes", "vertex", "vertices", "nvertices"}:
        return "node"
    if len(dims) == 1 and dims[0].lower() in {"edge", "edges", "nedge", "nedges"}:
        return "edge"
    return None


MESH_IDS = {"cell": ("cellID",), "node": ("nodeID", "indexToVertexID"), "edge": ("edgeID", "edge_id", "indexToEdgeID")}
MESH_BOUNDARY = {"node": "bdyMaskVertex", "edge": "bdyMaskEdge"}


def mixed_location_message(locations):
    names = " and ".join(name for name in ("node", "edge", "cell") if name in locations)
    return f"Cannot combine {names} values without explicit spatial alignment"


def check_mesh_location(axis, declared):
    location = mesh_location(axis)
    label = str(declared).strip().lower()
    if label == "face":
        label = "cell"
    if location and label in {"node", "edge", "cell"} and label != location:
        raise ValueError(f"Field location {label!r} conflicts with the {location} axis {axis[0]!r}")


def edge_scalar_issue(field, axis, *, operand=False):
    """Reject vector components before arithmetic can discard their attributes."""
    if hasattr(field, "attrs"):
        labels = (field.attrs.get(k, "") for k in ("standard_name", "long_name"))
        dims = field.dims
    else:
        labels = (getattr(field, k, "") for k in ("standard_name", "long_name"))
        dims = field.dimensions
    text = " ".join(map(str, labels)).replace("_", " ")
    # MPAS u is still edge-normal after selecting a vertical level or losing its attributes.
    mpas_wind = axis == "nEdges" and getattr(field, "name", None) == "u"
    if mpas_wind or re.search(r"\bnormal (velocity|wind|component|flux)\b", text, re.I):
        return "Reconstruct directional edge components before scalar sampling"
    if not operand and any(d != axis and d.lower() != "time" and n > 1 for d, n in zip(dims, field.shape)):
        return "Select a scalar level before sampling edge values"
    return None


def field_mesh_location(data, axis):
    """Validate the selected field before lookup, including computed xarray broadcasts."""
    location = mesh_location(axis)
    if location:
        locations = {mesh_location((dim,)) for dim in data.dims} - {None}
        if len(locations) > 1:
            raise ValueError(mixed_location_message(locations))
        fields = data.data_vars.values() if hasattr(data, "data_vars") else (data,)
        for field in fields:
            if axis[0] in field.dims:
                check_mesh_location(axis, field.attrs.get("location", ""))
                if location == "edge" and (issue := edge_scalar_issue(field, axis[0])):
                    raise ValueError(issue)
    return location


def mesh_pairs(variables):
    """Pair auxiliary coordinates by dimension, even in mixed mesh files."""
    axes: dict[tuple[str, ...], list[str]] = {}
    for key in (*LAT_NAMES, *LON_NAMES):
        if key in variables:
            var = variables[key]
            dims = var.dims if hasattr(var, "dims") else var.dimensions
            if mesh_location(dims):
                axes.setdefault(dims, []).append(key)
    pairs = {dims: pair for dims, names in axes.items() if (pair := horizontal_pair(names))}
    for axis in pairs:
        boundary = MESH_BOUNDARY.get(mesh_location(axis) or "")
        if boundary and boundary in variables:
            mask = variables[boundary]
            dims = mask.dims if hasattr(mask, "dims") else mask.dimensions
            if dims != axis or getattr(mask.dtype, "kind", None) not in {"b", "i", "u", "f"}:
                raise ValueError(f"Expected a fixed numeric {boundary} mask on {axis}")
    return pairs


_HEALPIX_JRLL = (2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4)
_HEALPIX_JPLL = (1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7)


def _deinterleave_morton(value):
    """Extract even (x) and odd (y) bits of a HEALPix face-local NESTED pixel index."""
    import numpy as np

    def _compact(bits):
        b = bits & 0x5555555555555555
        b = (b | (b >> 1)) & 0x3333333333333333
        b = (b | (b >> 2)) & 0x0F0F0F0F0F0F0F0F
        b = (b | (b >> 4)) & 0x00FF00FF00FF00FF
        b = (b | (b >> 8)) & 0x0000FFFF0000FFFF
        return (b | (b >> 16)) & 0x00000000FFFFFFFF

    v = np.asarray(value, dtype=np.int64)
    return _compact(v), _compact(v >> 1)


def _healpix_nest2ring(nside: int, ipix):
    import numpy as np

    if nside & (nside - 1) != 0:
        raise ValueError(f"HEALPix NESTED ordering requires power-of-two nside, got {nside}")
    npix = 12 * nside * nside
    ncap = 2 * nside * (nside - 1)
    p = np.asarray(ipix, dtype=np.int64)
    face_size = nside * nside
    face = p // face_size
    in_face = p % face_size
    ix, iy = _deinterleave_morton(in_face)

    jrll = np.asarray(_HEALPIX_JRLL, dtype=np.int64)
    jpll = np.asarray(_HEALPIX_JPLL, dtype=np.int64)
    jr = jrll[face] * nside - ix - iy - 1

    north = jr < nside
    south = jr > 3 * nside
    eq = ~(north | south)

    nr = np.empty_like(jr)
    n_before = np.empty_like(jr)
    kshift = np.zeros_like(jr)

    if np.any(north):
        jn = jr[north]
        nr[north] = jn
        n_before[north] = 2 * jn * (jn - 1)
    if np.any(south):
        js = 4 * nside - jr[south]
        nr[south] = js
        n_before[south] = npix - 2 * js * (js + 1)
    if np.any(eq):
        nr[eq] = nside
        n_before[eq] = ncap + (jr[eq] - nside) * 4 * nside
        kshift[eq] = (jr[eq] - nside) & 1

    jp = (jpll[face] * nr + ix - iy + 1 + kshift) >> 1
    jp = np.where(jp > 4 * nr, jp - 4 * nr, jp)
    jp = np.where(jp < 1, jp + 4 * nr, jp)
    return n_before + jp - 1


def healpix_pix2ang(nside: int, ipix, *, nest: bool = False):
    """Return HEALPix cell-center ``(lat_deg, lon_deg)`` in pure NumPy (Górski et al., 2005).

    Latitudes lie in ``[-90, 90]`` and longitudes in ``[-180, 180)``.
    """
    import numpy as np

    nside = int(nside)
    if nside < 1:
        raise ValueError(f"HEALPix nside must be a positive integer, got {nside}")
    npix = 12 * nside * nside
    p = np.asarray(ipix, dtype=np.int64)
    if p.size and (int(p.min()) < 0 or int(p.max()) >= npix):
        raise ValueError(f"HEALPix pixel index out of range [0, {npix - 1}]")
    if nest:
        p = _healpix_nest2ring(nside, p)

    ncap = 2 * nside * (nside - 1)
    fact1 = 1.5 * nside
    fact2 = 3.0 * nside * nside
    z = np.empty(p.shape, dtype=np.float64)
    phi = np.empty(p.shape, dtype=np.float64)

    north = p < ncap
    south = p >= (npix - ncap)
    eq = ~(north | south)

    if np.any(north):
        pn = p[north]
        iring = ((np.sqrt(1.0 + 2.0 * pn) - 1.0) // 2.0).astype(np.int64) + 1
        iphi = (pn + 1) - 2 * iring * (iring - 1)
        z[north] = 1.0 - (iring * iring) / fact2
        phi[north] = (iphi - 0.5) * (np.pi / (2.0 * iring))

    if np.any(eq):
        pe = p[eq] - ncap
        iring = pe // (4 * nside) + nside
        iphi = (pe % (4 * nside)) + 1
        fodd = np.where(((iring - nside) & 1) == 0, 0.5, 1.0)
        z[eq] = (2.0 * nside - iring) / fact1
        phi[eq] = (iphi - fodd) * (np.pi / (2.0 * nside))

    if np.any(south):
        ps = npix - p[south]
        iring = ((np.sqrt(2.0 * ps - 1.0) - 1.0) // 2.0).astype(np.int64) + 1
        iphi = 4 * iring + 1 - (ps - 2 * iring * (iring - 1))
        z[south] = -1.0 + (iring * iring) / fact2
        phi[south] = (iphi - 0.5) * (np.pi / (2.0 * iring))

    lat_deg = np.rad2deg(np.arcsin(np.clip(z, -1.0, 1.0)))
    lon_deg = (np.rad2deg(phi) + 180.0) % 360.0 - 180.0
    return lat_deg, lon_deg


def _healpix_grid_mapping(variables):
    for var in variables.values():
        attrs = getattr(var, "attrs", None)
        if attrs is None:
            gname = getattr(var, "grid_mapping_name", None)
            if str(gname).strip().lower() == "healpix":
                nside = getattr(var, "healpix_nside", None)
                order = getattr(var, "healpix_order", getattr(var, "healpix_indexing_scheme", "ring"))
                return nside, str(order or "ring").strip().lower()
        elif str(attrs.get("grid_mapping_name", "")).strip().lower() == "healpix":
            nside = attrs.get("healpix_nside")
            order = attrs.get("healpix_order", attrs.get("healpix_indexing_scheme", "ring"))
            return nside, str(order or "ring").strip().lower()
    return None


def attach_healpix_coordinates(dataset):
    """Attach CF HEALPix cell-center ``lat``/``lon`` coordinates when absent."""
    import numpy as np

    if mesh_pairs(dataset.variables) or horizontal_pair(dataset.variables) is not None:
        return dataset
    mapping = _healpix_grid_mapping(dataset.variables)
    if mapping is None:
        return dataset
    nside, order = mapping
    if nside is None:
        return dataset
    cell_dim = next((dim for dim in dataset.dims if is_cell_axis((dim,))), None)
    if cell_dim is None:
        return dataset
    nside_int = int(nside)
    npix = 12 * nside_int * nside_int
    if cell_dim in dataset.coords and getattr(dataset.coords[cell_dim].dtype, "kind", "") in "iu":
        ipix = np.asarray(dataset.coords[cell_dim].values, dtype=np.int64)
        if ipix.size and (int(ipix.min()) < 0 or int(ipix.max()) >= npix):
            ipix = np.arange(dataset.sizes[cell_dim], dtype=np.int64)
    else:
        ipix = np.arange(dataset.sizes[cell_dim], dtype=np.int64)
    nest = order.startswith("nest")
    lat_deg, lon_deg = healpix_pix2ang(nside_int, ipix, nest=nest)
    return dataset.assign_coords(
        {
            "lat": ((cell_dim,), lat_deg, {"standard_name": "latitude", "units": "degrees_north"}),
            "lon": ((cell_dim,), lon_deg, {"standard_name": "longitude", "units": "degrees_east"}),
        }
    )


def with_cell_coordinates(dataset, *, layouts=None):
    """Keep fixed mesh metadata attached when selecting fields or concatenating time slices."""
    dataset = attach_healpix_coordinates(dataset)
    pairs = mesh_pairs(dataset.variables)
    if not pairs:
        return dataset
    names = tuple(
        sorted(
            key
            for axis in pairs
            if (location := mesh_location(axis))
            for key in ("valid", *MESH_IDS[location], MESH_BOUNDARY.get(location))
            if key and key in dataset and dataset[key].dims == axis
        )
    )
    if layouts is not None:
        # xarray can silently reuse a coordinate when it is absent from another file.
        layouts.add(names)
        if len(layouts) > 1:
            raise ValueError("Inconsistent cell metadata across files (valid mask, cellID, nodeID or edge IDs)")
    coords = [name for pair in pairs.values() for name in pair]
    return dataset.set_coords([*coords, *names])


def cell_validity(values):
    """A missing mask entry has no usable cell, even when the field value is finite."""
    import numpy as np

    values = np.ma.asarray(values).filled(0)
    if values.dtype.kind not in "biuf" or not ((values == 0) | (values == 1) | np.isnan(values)).all():
        raise ValueError("Expected 0 or 1 in the cell valid mask")
    return values == 1


def grid_geometry(lat_dims, lon_dims) -> str:
    """Classify the spatial axes, leaving separability of 2-D arrays to the reader."""
    lat, lon = (tuple(d for d in dims if d.lower() != "time") for dims in (lat_dims, lon_dims))
    if len(lat) == len(lon) == 1:
        if lat == lon:
            return "station" if lat[0].lower() in STN_DIM_NAMES else "unstructured"
        return "rectilinear"
    if len(lat) == 2 and lat == lon:
        return "curvilinear"
    return "unknown"


def spatial_geometry(nc, *, xarray=False):
    """Classify header dimensions without reading any coordinate values."""
    if xarray:
        variables = getattr(nc, "variables", nc.coords)
        dimensions = nc.dims
    else:
        variables, dimensions = nc.variables, nc.dimensions

    def dims(names):
        return next(
            (getattr(variables[k], "dims" if xarray else "dimensions", ()) for k in names if k in variables), ()
        )

    lat, lon = dims(LAT_NAMES), dims(LON_NAMES)
    geometry = grid_geometry(lat, lon)
    if geometry == "unknown" and "south_north" in dimensions and "west_east" in dimensions:
        from openbench.data.wrf import is_cwrf

        if is_cwrf(variables):
            return "curvilinear"
    if geometry == "unknown" and _healpix_grid_mapping(variables) is not None:
        if any(is_cell_axis((dim,)) for dim in dimensions):
            return "unstructured"
    if geometry == "unknown" and any(d.lower() in STN_DIM_NAMES for d in dimensions):
        return "station"
    if geometry == "unstructured" and not mesh_location(tuple(d for d in lat if d.lower() != "time")):
        return "unknown"
    return geometry


def horizontal_pair(names):
    """Prefer geographic coordinates over projected x/y indexes."""
    lat, lon = find_lat_name(names), find_lon_name(names)
    if lat and lon and lat.lower() != "y" and lon.lower() != "x":
        return lat, lon
    return None


def cell_degrees(name, values, units, direction):
    """Use declared angular units even in small domains near the equator."""
    import numpy as np

    units = str(units).lower().strip().replace(" ", "_")
    if units in {"radian", "radians", "rad"}:
        return np.rad2deg(values)
    if (
        units
        or name in {"clat", "clon", "vlat", "vlon", "latVertex", "lonVertex", "elat", "elon", "latEdge", "lonEdge"}
    ) and not re.fullmatch(f"degrees?(_?({direction}|{direction[0]}))?", units):
        raise ValueError(f"Missing or unsupported angular units for {name}: {units!r}")
    return values


def te_grid_step(product_id):
    """Recognize JAXA's annual JRA-55 product identifier, independent of local filenames."""
    if not isinstance(product_id, str) or not product_id.startswith("YEE2_JRA-55_"):
        return None
    match = re.fullmatch(r"YEE2_JRA-55_\w+_M\d{4}_GLB(025|050)\.nc", product_id)
    return int(match[1]) / 100 if match else None


def te_center_offset(product_id, interval, lat, lon):
    """Both axes must match the legacy layout (TE-Global manual, table 1)."""
    import numpy as np

    step = te_grid_step(product_id)
    if step is None or str(interval) != str(step):
        return 0
    if np.array_equal(lat, np.arange(-90, 90, step)) and np.array_equal(lon, np.arange(0, 360, step)):
        return step / 2
    return 0


def te_cell_centers(dataset):
    product_id = dataset.attrs.get("id")
    if not te_grid_step(product_id) or any(
        name not in dataset.coords or dataset[name].dims != (name,) for name in ("lat", "lon")
    ):
        return dataset
    offset = te_center_offset(product_id, dataset.attrs.get("grid_interval"), dataset.lat.values, dataset.lon.values)
    if not offset:
        return dataset
    return dataset.assign_coords(
        {name: dataset[name].copy(data=dataset[name].values + offset) for name in ("lat", "lon")}
    )


def normalize_horizontal(data):
    """Keep paired coordinates until the full grid proves that axes are separable."""
    import numpy as np

    pair = horizontal_pair(data.coords)
    if not pair:
        return data
    lat, lon = (data.coords[name] for name in pair)

    geometry = grid_geometry(lat.dims, lon.dims)
    if geometry not in {"curvilinear", "unstructured"}:
        return data

    def static(coord):
        for dim in coord.dims:
            if dim.lower() == "time":
                first = coord.isel({dim: 0}, drop=True).load()
                if coord.sizes[dim] > 1 and bool((coord != first).any().compute(scheduler="synchronous")):
                    raise ValueError("Moving horizontal grids require a separate grid for each time step")
                return first
        return coord

    lat, lon = static(lat), static(lon)
    if lat.dims == lon.dims and (location := field_mesh_location(data, lat.dims)):
        for key in ("valid", *MESH_IDS[location], MESH_BOUNDARY.get(location)):
            if key and key in data.coords and data[key].ndim > 1 and lat.dims[0] in data[key].dims:
                raise ValueError(f"Changing {location} {key} across time is unsupported on a fixed grid")
        coords: dict[str, tuple] = {}
        boundary = MESH_BOUNDARY.get(location)
        if boundary and boundary in data.coords and data[boundary].dims == lat.dims:
            # MPAS marks interior points with zero. A separate valid mask can only exclude more points.
            keep = data[boundary].values == 0
            if "valid" in data.coords:
                keep &= cell_validity(data["valid"].values)
            coords["valid"] = (lat.dims, keep)
            data = data.drop_vars(boundary)
        for name, coord, canonical, direction in zip(pair, (lat, lon), ("lat", "lon"), ("north", "east")):
            values = cell_degrees(name, coord.data, coord.attrs.get("units", ""), direction)
            coords[canonical] = (coord.dims, values, {**coord.attrs, "units": f"degrees_{direction}"})
        return data.drop_vars(list(pair)).assign_coords(coords)
    if geometry != "curvilinear":
        return data
    y, x = lat.dims
    a, b = lat.values, lon.values
    if not (np.all(np.abs(a) <= 90) and np.all(np.abs(b) <= 360)):
        raise ValueError("Invalid latitude or longitude in two-dimensional grid")
    if np.all(a == a[:, :1]) and np.all(b == b[:1, :]):
        # A projected index may be in metres even when the geography is separable.
        # Drop any 2D coordinate that would collide with the canonical 1D lat/lon
        # names or carries an extra (e.g. time) dimension, while preserving
        # non-conflicting auxiliary 2D coordinates such as CABLE's latitude/longitude.
        to_drop = [k for k in pair if k in data.coords and (k in ("lat", "lon") or data[k].ndim > 2)]
        if to_drop:
            data = data.drop_vars(to_drop)
        data = data.assign_coords({y: (y, a[:, 0], lat.attrs), x: (x, b[0], lon.attrs)})
        return data.rename({dim: new for dim, new in ((y, "lat"), (x, "lon")) if dim != new})
    if pair != ("lat", "lon") or lat.ndim != data[pair[0]].ndim or lon.ndim != data[pair[1]].ndim:
        data = data.drop_vars(list(pair)).assign_coords(lat=(lat.dims, a, lat.attrs), lon=(lon.dims, b, lon.attrs))
    return data


def is_wrfout_name(name: str) -> bool:
    """WRF's native NetCDF output may have no file extension."""
    return (
        name.startswith("wrfout_")
        and re.fullmatch(r"wrfout_d[0-9]+_[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}[:.][0-9]{2}[:.][0-9]{2}", name)
        is not None
    )


def is_native_nc_name(name: str) -> bool:
    return is_wrfout_name(name) or (
        ".CHRTOUT_DOMAIN" in name and re.fullmatch(r"[0-9]{12}\.CHRTOUT_DOMAIN[0-9]+", name) is not None
    )


def nc_stem(path: Path) -> str:
    """Retain the domain or fractional clock in native names without a .nc suffix."""
    return path.name if is_native_nc_name(path.name) else path.stem


def is_nc_name(name: str) -> bool:
    lower = name.lower()
    return (lower.endswith((".nc", ".nc4")) and lower not in (".nc", ".nc4")) or is_native_nc_name(name)


def is_metadata_name(name: str) -> bool:
    """Finder sidecars and archive metadata can mirror real input filenames."""
    return name.startswith("._") or name in {".AppleDouble", ".DS_Store", "__MACOSX"}


def is_metadata_path(path: str | Path) -> bool:
    """Check parent directories too when using recursive globs."""
    parts = path.parts if isinstance(path, Path) else Path(path).parts
    return any(is_metadata_name(part) for part in parts)


def list_nc_directory(directory: Path) -> tuple[list[Path], list[str]]:
    """List subdirectories and NetCDF names once, without stat-ing each regular file."""
    if is_metadata_path(directory):
        return [], []
    children, names = [], []
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if is_metadata_name(entry.name):
                    continue
                if entry.is_dir():
                    children.append(directory / entry.name)
                elif is_nc_name(entry.name) and entry.is_file():
                    names.append(entry.name)
    except (FileNotFoundError, NotADirectoryError):
        return [], []
    return sorted(children), sorted(names, key=os.path.normcase if os.name == "nt" else None)


def glob_nc(directory, recursive: bool = False) -> list:
    """Glob for NetCDF files (both .nc and .nc4) in a directory.

    Args:
        directory: Path or str to search.
        recursive: If True, search subdirectories too.

    Returns:
        Sorted list of Path objects.
    """
    d = Path(directory)
    if is_metadata_path(d) or not d.is_dir():
        return []
    try:
        paths = d.rglob("*") if recursive else d.iterdir()
        return sorted(
            path
            for path in paths
            if is_nc_name(path.name)
            and not (is_metadata_path(path) if recursive else is_metadata_name(path.name))
            and path.is_file()
        )
    except FileNotFoundError:
        return []


def glob_nc_pattern(pattern: str) -> list[str]:
    """Glob with a pattern, trying both .nc and .nc4 extensions.

    The *pattern* must end with ``.nc``; this function automatically
    also tries the same pattern with ``.nc4``.

    Returns:
        Sorted list of matched file path strings.
    """
    import glob as _glob

    results = _glob.glob(pattern)
    name = os.path.basename(pattern)
    if pattern.lower().endswith(".nc") and (name.startswith("wrfout_") or ".CHRTOUT_DOMAIN" in name):
        results += [path for path in _glob.glob(pattern[:-3]) if is_native_nc_name(os.path.basename(path))]
    if pattern.endswith(".nc"):
        results += _glob.glob(pattern + "4")
        results += _glob.glob(pattern[:-3] + ".NC")
        results += _glob.glob(pattern[:-3] + ".NC4")
    elif pattern.endswith(".NC"):
        results += _glob.glob(pattern + "4")
        results += _glob.glob(pattern[:-3] + ".nc")
        results += _glob.glob(pattern[:-3] + ".nc4")
    return sorted(path for path in set(results) if not is_metadata_path(path))


def nc_exists(path: str) -> str | None:
    """Check if a file exists with .nc or .nc4 extension.

    Args:
        path: File path ending in .nc

    Returns:
        The actual path that exists (.nc or .nc4), or None.
    """
    import os
    from pathlib import Path

    if is_metadata_path(path):
        return None
    if os.path.exists(path):
        return path
    candidate = Path(path)
    if candidate.suffix.lower() in {".nc", ".nc4"} and candidate.parent.exists():
        stem_lower = candidate.stem.lower()
        for sibling in candidate.parent.iterdir():
            if sibling.is_file() and sibling.stem.lower() == stem_lower and sibling.suffix in NC_SUFFIXES:
                return str(sibling)
    for suffix in NC_SUFFIXES:
        if path.endswith(suffix):
            stem = path[: -len(suffix)]
            for alt_suffix in NC_SUFFIXES:
                alt = stem + alt_suffix
                if os.path.exists(alt):
                    return alt
            break
    return None


def sample_grid_spacing(nc, names: tuple[str, ...] = LAT_NAMES) -> float | None:
    """Estimate spacing from at most nine adjoining coordinates in the open sample."""
    import numpy as np

    for name in names:
        coord = nc.variables.get(name)
        if coord is None or coord.dimensions != (name,):
            continue
        size = nc.dimensions[name].size
        if size < 2:
            continue
        start = max(0, size // 2 - 4)
        try:
            values = np.ma.asarray(coord[start : min(size, start + 9)], dtype=float).filled(np.nan)
        except (OSError, RuntimeError, ValueError, TypeError, IndexError):
            return None
        diffs = np.diff(values)
        spacing = np.median(diffs)
        if 0.001 < abs(spacing) < 10 and np.allclose(diffs, spacing, rtol=1e-3, atol=1e-5):
            return round(abs(float(spacing)), 4)
    return None


def _expver_sort_key(value):
    text = (
        value.decode("utf-8", errors="ignore").strip() if isinstance(value, (bytes, bytearray)) else str(value).strip()
    )
    if text in {"0001", "1"}:
        return (0, text)
    if text in {"0005", "5"}:
        return (1, text)
    return (2, text)


def normalize_ecmwf_cds_coords(ds, *, drop_scalar_number: bool = True):
    """Normalize 2024+ ECMWF CDS NetCDF coordinates without losing close callbacks.

    - Renames ``valid_time`` -> ``time`` when ``time`` is absent.
    - Coalesces ``expver`` dimension (prioritizing ERA5 ``0001`` over ERA5T ``0005``)
      or drops non-dimension ``expver`` coordinate metadata.
    - Squeezes/drops scalar ``number`` when ``drop_scalar_number=True`` while
      leaving multi-member ensemble ``number`` dimensions untouched.
    """
    import xarray as xr

    if not isinstance(ds, (xr.Dataset, xr.DataArray)):
        return ds
    close_fn = getattr(ds, "close", None)
    out = ds
    changed = False

    existing = set(out.dims) | set(out.coords)
    if "valid_time" in existing and "time" not in existing:
        out = out.rename({"valid_time": "time"})
        # A renamed valid time must not be mistaken for a scalar GRIB initialization.
        if "time" in out.coords:
            out["time"].attrs.setdefault("standard_name", "time")
        changed = True

    if "expver" in out.dims:
        orig_attrs = dict(out.attrs)
        var_meta = (
            {name: (dict(out[name].attrs), dict(out[name].encoding)) for name in out.data_vars}
            if isinstance(out, xr.Dataset)
            else None
        )
        expver_vals = list(out["expver"].values)
        order = sorted(range(len(expver_vals)), key=lambda idx: _expver_sort_key(expver_vals[idx]))
        merged = out.isel(expver=order[0], drop=True)
        for idx in order[1:]:
            merged = merged.combine_first(out.isel(expver=idx, drop=True))
        merged.attrs = orig_attrs
        if var_meta is not None:
            for name, (attrs, encoding) in var_meta.items():
                if name in merged.data_vars:
                    merged[name].attrs = attrs
                    merged[name].encoding = encoding
        else:
            merged.attrs = orig_attrs
            merged.encoding = dict(out.encoding)
        out = merged
        changed = True
    elif "expver" in out.coords and (not isinstance(out, xr.Dataset) or "expver" not in out.data_vars):
        out = out.drop_vars("expver", errors="ignore")
        changed = True

    if drop_scalar_number:
        if "number" in out.dims and out.sizes["number"] == 1:
            out = out.isel(number=0, drop=True)
            changed = True
        elif (
            "number" in out.coords
            and "number" not in out.dims
            and (not isinstance(out, xr.Dataset) or "number" not in out.data_vars)
        ):
            out = out.drop_vars("number", errors="ignore")
            changed = True

    if changed and callable(close_fn) and hasattr(out, "set_close"):
        out.set_close(close_fn)
    return out
