from collections.abc import Callable, Hashable
from dataclasses import dataclass
from functools import partial
from typing import Any, TypedDict, overload

import numpy as np
import pandas as pd
import xarray as xr


class InvalidBoundsError(Exception): ...


# Fraction of the outer latitude spacing within which an extrapolated cell edge
# counts as reaching the pole.
_POLE_EDGE_TOLERANCE = 1e-3


class CoordHandler(TypedDict):
    names: list[str]
    func: Callable


@dataclass
class Grid:
    """Object storing grid information."""

    north: float
    east: float
    south: float
    west: float
    resolution_lat: float
    resolution_lon: float

    def __post_init__(self) -> None:
        """Validate the initialized SpatialBounds class."""
        msg = None
        if self.south > self.north:
            msg = "Value of south bound is greater than north bound.\nPlease check the bounds input."
        if self.west > self.east:
            msg = "Value of west bound is greater than east bound.\nPlease check the bounds input."
        if msg is not None:
            raise InvalidBoundsError(msg)

    def create_regridding_dataset(self, lat_name: str = "lat", lon_name: str = "lon") -> xr.Dataset:
        """Create a dataset to use for regridding.

        Args:
            grid: Grid object containing the bounds and resolution of the
                cartesian grid.
            lat_name: Name for the latitudinal coordinate and dimension.
                Defaults to "latitude".
            lon_name: Name for the longitudinal coordinate and dimension.
                Defaults to "longitude".

        Returns:
            A dataset with the latitude and longitude coordinates corresponding to the
                specified grid. Contains no data variables.
        """
        return create_regridding_dataset(self, lat_name, lon_name)


def create_lat_lon_coords(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Create latitude and longitude coordinates based on the provided grid parameters.

    Args:
        grid: Grid object.

    Returns:
        Latititude coordinates, longitude coordinates.
    """

    return (
        _axis_coords(grid.south, grid.north, grid.resolution_lat),
        _axis_coords(grid.west, grid.east, grid.resolution_lon),
    )


def _axis_coords(start: float, stop: float, resolution: float) -> np.ndarray:
    if resolution <= 0:
        raise InvalidBoundsError("Grid resolution must be positive.")

    steps = (stop - start) / resolution
    rounded_steps = int(round(steps))
    if np.isclose(steps, rounded_steps, rtol=0.0, atol=1e-9):
        count = rounded_steps + 1
    else:
        count = int(np.floor(steps)) + 1
    return start + np.arange(max(count, 0), dtype=float) * resolution


def create_regridding_dataset(grid: Grid, lat_name: str = "lat", lon_name: str = "lon") -> xr.Dataset:
    """Create a dataset to use for regridding.

    Args:
        grid: Grid object containing the bounds and resolution of the cartesian grid.
        lat_name: Name for the latitudinal coordinate and dimension.
            Defaults to "latitude".
        lon_name: Name for the longitudinal coordinate and dimension.
            Defaults to "longitude".

    Returns:
        A dataset with the latitude and longitude coordinates corresponding to the
            specified grid. Contains no data variables.
    """
    lat_coords, lon_coords = create_lat_lon_coords(grid)
    return xr.Dataset(
        {
            lat_name: ([lat_name], lat_coords, {"units": "degrees_north"}),
            lon_name: ([lon_name], lon_coords, {"units": "degrees_east"}),
        }
    )


def to_intervalindex(coords: np.ndarray) -> pd.IntervalIndex:
    """Convert a 1-d coordinate array to a pandas IntervalIndex. Take
    the midpoints between the coordinates as the interval boundaries.

    Args:
        coords: 1-d array containing the coordinate values.

    Returns:
        A pandas IntervalIndex containing the intervals corresponding to the input
            coordinates.
    """
    if len(coords) > 1:
        midpoints = (coords[:-1] + coords[1:]) / 2

        # Extrapolate outer bounds beyond the first and last coordinates
        left_bound = 2 * coords[0] - midpoints[0]
        right_bound = 2 * coords[-1] - midpoints[-1]

        breaks = np.concatenate([[left_bound], midpoints, [right_bound]])
        intervals = pd.IntervalIndex.from_breaks(breaks)

    else:
        raise ValueError("Conservative regridding cannot infer cell bounds from a singleton coordinate")

    return intervals


def overlap(a: pd.IntervalIndex, b: pd.IntervalIndex) -> np.ndarray:
    """Calculate the overlap between two sets of intervals.

    Args:
        a: Pandas IntervalIndex containing the first set of intervals.
        b: Pandas IntervalIndex containing the second set of intervals.

    Returns:
        2D numpy array containing overlap (as a fraction) between the intervals of a
            and b. If there is no overlap, the value will be 0.
    """
    a_left = a.left.to_numpy()
    a_right = a.right.to_numpy()
    b_left = b.left.to_numpy()
    b_right = b.right.to_numpy()
    result = np.zeros((len(a), len(b)), dtype=np.result_type(a_left, b_left, float))
    if (
        a.is_non_overlapping_monotonic
        and b.is_non_overlapping_monotonic
        and a.is_monotonic_increasing
        and b.is_monotonic_increasing
    ):
        source = target = 0
        while source < len(a) and target < len(b):
            left = max(a_left[source], b_left[target])
            source_right = a_right[source]
            target_right = b_right[target]
            right = min(source_right, target_right)
            if right > left:
                result[source, target] = right - left
            if source_right <= target_right:
                source += 1
            if target_right <= source_right:
                target += 1
        return result

    for column, (left, right) in enumerate(zip(b_left, b_right)):
        values = result[:, column]
        np.minimum(a_right, right, out=values)
        values -= np.maximum(a_left, left)
        np.maximum(values, 0, out=values)
    return result


def normalize_overlap(overlap: np.ndarray) -> np.ndarray:
    """Normalize overlap values so they sum up to 1.0 along the first axis.

    Target cells with no source overlap keep an all-zero weight column.  The
    conservative regridder masks those targets to NaN explicitly; keeping the
    weight column zero avoids manufacturing tiny denominators that can hide the
    no-support state from downstream coverage checks.
    """
    overlap_sum: np.ndarray = overlap.sum(axis=0)
    normalized = np.zeros_like(overlap, dtype=np.result_type(overlap, float))
    np.divide(overlap, overlap_sum, out=normalized, where=overlap_sum != 0)
    return normalized


def create_dot_dataarray(
    weights: np.ndarray,
    coord: str,
    target_coords: np.ndarray,
    source_coords: np.ndarray,
) -> xr.DataArray:
    """Create a DataArray to be used at dot product compatible with xr.dot."""
    return xr.DataArray(
        data=weights,
        dims=[coord, f"target_{coord}"],
        coords={
            coord: source_coords,
            f"target_{coord}": target_coords,
        },
    )


def common_coords(
    data1: xr.DataArray | xr.Dataset,
    data2: xr.DataArray | xr.Dataset,
    remove_coord: str | None = None,
) -> list[Hashable]:
    """Return a set of coords which two dataset/arrays have in common."""
    coords = set(data1.coords).intersection(set(data2.coords))
    if remove_coord in coords:
        coords.remove(remove_coord)
    return list(coords)


@overload
def call_on_dataset(func: Callable[..., xr.Dataset], obj: xr.DataArray, *args: Any, **kwargs: Any) -> xr.DataArray: ...


@overload
def call_on_dataset(func: Callable[..., xr.Dataset], obj: xr.Dataset, *args: Any, **kwargs: Any) -> xr.Dataset: ...


def call_on_dataset(
    func: Callable[..., xr.Dataset],
    obj: xr.DataArray | xr.Dataset,
    *args: Any,
    **kwargs: Any,
) -> xr.DataArray | xr.Dataset:
    """Use to call a function that expects a Dataset on either a Dataset or
    DataArray, round-tripping to a temporary dataset."""
    if isinstance(obj, xr.DataArray):
        tmp_name = obj.name
        if tmp_name is None or tmp_name in obj.coords:
            tmp_name = "_UNNAMED_ARRAY"
            while tmp_name in obj.coords:
                tmp_name += "_"
        ds = obj.to_dataset(name=tmp_name)
    else:
        ds = obj

    result = func(ds, *args, **kwargs)

    if isinstance(obj, xr.DataArray):
        if len(result.data_vars) != 1:
            raise TypeError("Expected exactly one data variable when converting a Dataset back to a DataArray")
        return next(iter(result.data_vars.values())).rename(obj.name)

    return result


@overload
def format_for_regrid(
    obj: xr.Dataset,
    target: xr.Dataset,
    stats: bool = False,
    cell_bounds: bool = False,
) -> xr.Dataset: ...


@overload
def format_for_regrid(
    obj: xr.DataArray,
    target: xr.Dataset,
    stats: bool = False,
    cell_bounds: bool = False,
) -> xr.DataArray: ...


def format_for_regrid(
    obj: xr.DataArray | xr.Dataset,
    target: xr.Dataset,
    stats: bool = False,
    cell_bounds: bool = False,
) -> xr.DataArray | xr.Dataset:
    """Apply any pre-formatting to the input dataset to prepare for regridding.
    Currently handles padding of spherical geometry if lat/lon coordinates can
    be inferred and the domain size requires boundary padding. ``cell_bounds``
    selects pole padding for cell-overlap (conservative) regridding.
    """
    orig_chunksizes = obj.chunksizes

    # Special-cased coordinates with accepted names and formatting function
    coord_handlers: dict[str, CoordHandler] = {
        "lat": {"names": ["lat", "latitude"], "func": partial(format_lat, cell_bounds=cell_bounds)},
        "lon": {
            "names": ["lon", "longitude"],
            "func": partial(format_lon, interpolate=not (stats or cell_bounds)),
        },
    }

    # Identify coordinates that need to be formatted
    formatted_coords = {}
    for coord_type, handler in coord_handlers.items():
        for coord in obj.coords.keys():
            if str(coord).lower() in handler["names"]:
                formatted_coords[coord_type] = str(coord)

    for coord_type, coord in formatted_coords.items():
        if coord not in target.coords:
            continue
        # Make sure formatted coords are sorted
        obj = ensure_monotonic(obj, coord)
        target = ensure_monotonic(target, coord)
        # Statistical reductions need sorted latitudes, but padding would add votes.
        if not (stats and coord_type == "lat"):
            obj = coord_handlers[coord_type]["func"](obj, target, formatted_coords)
        # Coerce back to a single chunk if that's what was passed
        if len(orig_chunksizes.get(coord, [])) == 1:
            obj = obj.chunk({coord: -1})
    return obj


def _pole_pad_centre(outer: float, inner: float, pole: float, cell_bounds: bool) -> float | None:
    """Latitude of the padded pole row, or ``None`` when no padding is needed.

    Point interpolation needs a value on the pole itself. Cell-overlap
    (conservative) regridding extrapolates the outer cell half a spacing beyond
    its centre; when that edge already reaches the pole, a pad would shrink the
    real polar cell and blend its values with the zonal mean. Otherwise the pad
    centre sits one spacing beyond the outer centre, so the outer cell keeps its
    edges and the pad covers only the missing polar cap.
    """
    if not cell_bounds:
        return pole
    spacing = outer - inner  # signed, pointing towards the pole
    # The tolerance absorbs float32 round-off in stored coordinates.
    if abs(outer + spacing / 2) >= abs(pole) - _POLE_EDGE_TOLERANCE * abs(spacing):
        return None
    return outer + spacing


def format_lat(
    obj: xr.DataArray | xr.Dataset,
    target: xr.Dataset,  # noqa ARG001
    formatted_coords: dict[str, str],
    *,
    cell_bounds: bool = False,
) -> xr.DataArray | xr.Dataset:
    """If the latitude coordinate is inferred to be global, defined as having
    a value within one grid spacing of the poles, and the grid does not natively
    have values at -90 and 90, add a single value at each pole computed as the
    mean of the first and last latitude bands. This should be roughly equivalent
    to the `Pole="all"` option in `ESMF`.

    For example, with a grid spacing of 1 degree, and a source grid ranging from
    -89.5 to 89.5, the poles would be padded with values at -90 and 90. A grid ranging
    from -88 to 88 would not be padded because coverage does not extend all the way
    to the poles. A grid ranging from -90 to 90 would also not be padded because the
    poles will already be covered in the regridding weights.

    With ``cell_bounds`` (conservative regridding) the -89.5 to 89.5 grid above is
    not padded, because its cells already end at the poles; a grid from -89 to 89
    gets pad rows at -90 and 90 covering only the polar caps beyond +-89.5.
    """
    lat_coord = formatted_coords["lat"]
    lon_coord = formatted_coords.get("lon")

    # Concat a padded value representing the mean of the first/last lat bands
    # This should match the Pole="all" option of ESMF
    # TODO: with cos(90) = 0 weighting, these weights might be 0?

    polar_lat = 90
    if obj.sizes.get(lat_coord, 0) < 2:
        return obj
    dy = obj.coords[lat_coord].diff(lat_coord).max().values.item()

    # Only pad if global but don't have edge values directly at poles
    # NOTE: could use xr.pad here instead of xr.concat, but none of the
    # modes are an exact fit for this scheme
    source_lat = obj.coords[lat_coord].values.astype(float)
    lat_vals = obj.coords[lat_coord].values
    # South pole
    if dy - polar_lat >= source_lat[0] > -polar_lat:
        pad = _pole_pad_centre(source_lat[0], source_lat[1], -polar_lat, cell_bounds)
        if pad is not None:
            south_pole = obj.isel({lat_coord: 0})
            if lon_coord is not None:
                south_pole = south_pole.mean(lon_coord, keep_attrs=True)
            obj = xr.concat([south_pole, obj], dim=lat_coord)  # type: ignore
            lat_vals = np.concatenate([[pad], lat_vals])

    # North pole
    if polar_lat - dy <= source_lat[-1] < polar_lat:
        pad = _pole_pad_centre(source_lat[-1], source_lat[-2], polar_lat, cell_bounds)
        if pad is not None:
            north_pole = obj.isel({lat_coord: -1})
            if lon_coord is not None:
                north_pole = north_pole.mean(lon_coord, keep_attrs=True)
            obj = xr.concat([obj, north_pole], dim=lat_coord)  # type: ignore
            lat_vals = np.concatenate([lat_vals, [pad]])

    obj = update_coord(obj, lat_coord, lat_vals)

    return obj


def continuous_longitudes(values: np.ndarray) -> np.ndarray:
    """Put the cut in the largest circular gap, preserving coordinate order."""
    values = np.asarray(values)
    if values.size < 2:
        return values
    axis = np.sort(values.astype(float))
    steps = np.diff(axis)
    gap = steps.argmax()
    # A global grid has no preferred cut. Allow for stored float32 centres.
    if steps[gap] <= max(360 - np.ptp(axis), np.median(steps) if len(steps) > 1 else 0) + 1e-4:
        return values
    return np.where(values <= axis[gap], values + 360.0, values)


def continuous_longitude_source(obj, lon_coord=None):
    """Unwrap a split rectilinear longitude axis without moving other grids."""
    if lon_coord is None:
        lon_coord = "lon" if "lon" in obj.coords else "longitude"
    if lon_coord not in obj.coords or obj[lon_coord].dims != (lon_coord,):
        return obj
    values = obj[lon_coord].values
    axis = continuous_longitudes(values)
    if axis is values:
        return obj
    return ensure_monotonic(update_coord(obj, lon_coord, axis), lon_coord)


def longitude_intervals(coords: np.ndarray) -> pd.IntervalIndex:
    """Infer true cell edges before returning them to the source longitude frame."""
    axis = continuous_longitudes(coords)
    if axis is coords:
        return to_intervalindex(coords)
    order = np.argsort(axis)
    bounds = to_intervalindex(axis[order])
    offsets = axis - coords
    inverse = np.argsort(order)
    return pd.IntervalIndex.from_arrays(
        bounds.left.to_numpy()[inverse] - offsets, bounds.right.to_numpy()[inverse] - offsets
    )


def align_longitude_target(data, target):
    """Query each target on the same continuous arc as the source."""
    for name in ("lon", "longitude"):
        if name not in target.coords or name not in data.coords or not data[name].size:
            continue
        values = target[name].values
        axis = data[name].values
        if np.ptp(axis) >= 360:
            shifted = continuous_longitudes(values)
        else:
            centre = (float(axis[0]) + float(axis[-1])) / 2
            shifted = values - 360 * np.floor((values - centre + 180) / 360)
        if not np.array_equal(shifted, values):
            return update_coord(target, name, shifted), {name: target[name]}
    return target, {}


def format_lon(
    obj: xr.DataArray | xr.Dataset,
    target: xr.Dataset,
    formatted_coords: dict[str, str],
    *,
    interpolate: bool = True,
) -> xr.DataArray | xr.Dataset:
    """Format the longitude coordinate by shifting the source grid to line up with
    the target anywhere in the range of -360 to 360, and then add a single wraparound
    padding column if the domain is inferred to be global and the east or west edges
    of the target lie outside the source grid centers.

    For example, with a source grid ranging from 0.5 to 359.5 and a target grid ranging
    from -180 to 180, the source grid would be shifted to -179.5 to 179.5 and then
    padded on both the left and right with wraparound values at -180.5 and 180.5 to
    provide full coverage for the target edge cells at -180 and 180.
    """
    lon_coord = formatted_coords["lon"]

    obj = continuous_longitude_source(obj, lon_coord)
    source_lon = obj[lon_coord].values
    target_lon = np.sort(continuous_longitudes(target[lon_coord].values))
    if source_lon.size < 2 or not target_lon.size:
        return obj

    steps = np.diff(source_lon)
    dx_s = np.median(steps)
    gap = 360 - np.ptp(source_lon)
    if gap > dx_s + 1e-4:
        # The largest gap is now at the seam. Only point interpolation can
        # bridge one absent column on an otherwise regular, >=99% complete grid.
        if not (
            interpolate
            and source_lon.size >= 99
            and abs(gap - 2 * dx_s) <= 1e-4
            and np.allclose(steps, dx_s, rtol=0, atol=1e-4)
        ):
            return obj

    # Only a global grid can supply periodic neighbours at the target seam.
    centre = (target_lon[0] + target_lon[-1]) / 2
    source_vals = source_lon - 360 * np.floor((source_lon - centre + 180) / 360)
    obj = ensure_monotonic(update_coord(obj, lon_coord, source_vals), lon_coord)
    source_lon = obj[lon_coord].values
    dx_t = np.max(np.diff(target_lon)) if target_lon.size > 1 else dx_s
    if source_lon.size > 1:
        left_pad = (source_lon[0] - target_lon[0] + dx_t / 2) / dx_s
        right_pad = (target_lon[-1] - source_lon[-1] + dx_t / 2) / dx_s
        left_pad = int(np.ceil(np.max([left_pad, 0])))
        right_pad = int(np.ceil(np.max([right_pad, 0])))
        obj = obj.pad({lon_coord: (left_pad, right_pad)}, mode="wrap", keep_attrs=True)
        # xarray/netCDF/dask-backed coordinate arrays can expose read-only
        # NumPy views after pad/wrap.  The longitude padding below is a new
        # coordinate vector, so copy before assigning wraparound edge values.
        lon_vals = obj.coords[lon_coord].values.copy()
        if left_pad:
            lon_vals[:left_pad] = source_lon[-left_pad:] - 360
        if right_pad:
            lon_vals[-right_pad:] = source_lon[:right_pad] + 360
        obj = update_coord(obj, lon_coord, lon_vals)
        obj = ensure_monotonic(obj, lon_coord)

    return obj


def coord_is_covered(obj: xr.DataArray | xr.Dataset, target: xr.Dataset, coord: Hashable) -> bool:
    """Check if the source coord fully covers the target coord."""
    pad = target[coord].diff(coord).max().values
    left_covered = obj[coord].min() <= target[coord].min() - pad
    right_covered = obj[coord].max() >= target[coord].max() + pad
    return bool(left_covered.item() and right_covered.item())


@overload
def ensure_monotonic(obj: xr.DataArray, coord: Hashable) -> xr.DataArray: ...


@overload
def ensure_monotonic(obj: xr.Dataset, coord: Hashable) -> xr.Dataset: ...


def ensure_monotonic(obj: xr.DataArray | xr.Dataset, coord: Hashable) -> xr.DataArray | xr.Dataset:
    """Ensure that an object has monotonically increasing indexes for a
    given coordinate. Only sort and drop duplicates if needed because this
    requires reindexing which can be expensive."""
    if not obj.indexes[coord].is_monotonic_increasing:
        obj = obj.sortby(coord)
    if not obj.indexes[coord].is_unique:
        obj = obj.drop_duplicates(coord)
    return obj


@overload
def update_coord(obj: xr.DataArray, coord: Hashable, coord_vals: np.ndarray) -> xr.DataArray: ...


@overload
def update_coord(obj: xr.Dataset, coord: Hashable, coord_vals: np.ndarray) -> xr.Dataset: ...


def update_coord(obj: xr.DataArray | xr.Dataset, coord: Hashable, coord_vals: np.ndarray) -> xr.DataArray | xr.Dataset:
    """Update the values of a coordinate, ensuring indexes stay in sync."""
    attrs = obj.coords[coord].attrs
    obj = obj.assign_coords({coord: coord_vals})
    obj.coords[coord].attrs = attrs
    return obj
