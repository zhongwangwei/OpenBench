"""Time-bootstrap confidence intervals without resampling entire grid cubes."""

from __future__ import annotations

import numpy as np
import xarray as xr

# Cap both the time-by-cell and draw-by-cell matrices per task.
_MAX_ELEMENTS = 512 * 1024


def _positive_spread(variance, dtype):
    # Preserve the input precision's underflow guard without rounding usable variances.
    if dtype.kind == "f" and dtype.itemsize < 8:
        return variance.astype(dtype) > 0
    return variance > 0


def _tile(array, start, end):
    """Flatten only a spatial tile when moving time first produces strided views."""
    if array.ndim <= 2 or array.flags.c_contiguous or array.size <= _MAX_ELEMENTS:
        return array.reshape(array.shape[0], -1)[:, start:end]
    indices = np.unravel_index(np.arange(start, end), array.shape[1:])
    return array[(slice(None),) + indices]


def normalized_difference(s, o):
    """Compute the primary statistic as one draw containing each time exactly once."""
    return xr.apply_ufunc(
        _primary_difference,
        s,
        o,
        input_core_dims=[["time"], ["time"]],
        join="inner",
        dask="parallelized",
        output_dtypes=[np.float64],
        dask_gufunc_kwargs={"allow_rechunk": True},
    )


def _primary_difference(sim, obs):
    sim, obs = np.broadcast_arrays(sim, obs)
    sim, obs = np.moveaxis(sim, -1, 0), np.moveaxis(obs, -1, 0)
    result = np.full(obs.shape[1:], np.nan)
    n = obs.shape[0]
    if n < 2:
        return result
    counts = np.ones((1, n))
    cells = max(1, _MAX_ELEMENTS // n)
    for start in range(0, result.size, cells):
        end = min(result.size, start + cells)
        result.flat[start:end] = _draw_values(_tile(sim, start, end), _tile(obs, start, end), counts)[0]
    return result


def _draw_values(sim, obs, counts):
    """Normalized squared biases for a batch of draws and one spatial tile."""
    obs_dtype = obs.dtype
    sim = np.asarray(sim, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    valid = np.isfinite(obs)
    # Center before computing moments to avoid subtracting two large squares.
    # Using a measured value also gives exactly zero for every constant column.
    origin = obs[valid.argmax(axis=0), np.arange(obs.shape[1])]
    origin = np.where(np.isfinite(origin), origin, 0)
    centered = np.where(valid, obs - origin, 0)
    n = counts @ valid if not valid.all() else obs.shape[0]
    obs_sum = counts @ centered
    squares = counts @ (centered * centered)
    sim_valid = np.isfinite(sim)
    ns = n if np.array_equal(sim_valid, valid) else counts @ sim_valid
    sim_sum = counts @ np.where(sim_valid, sim - origin, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = obs_sum / n
        spread = squares - mean * obs_sum
        # Some resamples of a varying series contain only one distinct
        # value. Recompute near-cancelling sums about a sampled origin.
        uncertain = (n > 1) & (squares > 0) & (spread <= 1e-10 * squares)
        for row in np.flatnonzero(uncertain.any(axis=1)):
            cols = np.flatnonzero(uncertain[row])
            w = np.where(valid[:, cols], counts[row, :, None], 0)
            first = obs[(w > 0).argmax(axis=0), cols]
            x = np.where(w > 0, obs[:, cols] - first, 0)
            spread[row, cols] = (w * (x - np.average(x, axis=0, weights=w)) ** 2).sum(axis=0)
        variance = spread / (n - 1)
        values = (sim_sum / ns - mean) ** 2 / variance
    keep = (n > 1) & _positive_spread(variance, obs_dtype) & np.isfinite(values)
    return np.where(keep, values, np.nan)


def _block_totals(sim, obs, weights, *, counts):
    """Return weighted sums and support for each replicate in one spatial tile."""
    values = _draw_values(sim, obs, counts)
    keep = np.isfinite(values)
    # A missing weight excludes that cell from both sums, even when its
    # observation is already masked (zero times NaN is still NaN).
    weight = np.where(np.isfinite(weights), weights, 0.0).ravel()
    total = np.where(keep, values, 0) @ weight
    support = keep @ weight
    return np.stack((total, support), axis=1)[:, :, None]


def bootstrap_means(s, o, n_bootstrap, choice, weights=None):
    """Resample hours/days as frequencies, using the same RNG draws across all cells."""
    n = s.sizes["time"]
    if n_bootstrap <= 0 or not n or not s.size:
        return np.array([], dtype=float)
    s, o = xr.broadcast(s, o)
    s = s.transpose("time", ...)
    o = o.transpose(*s.dims)
    sim, obs = s.data, o.data
    num_cells = sim.size // n
    if weights is None:
        weight = np.ones((1, num_cells))
    else:
        weight = weights.broadcast_like(s.isel(time=0, drop=True)).data[None, ...]
    batch = min(128, max(1, _MAX_ELEMENTS // n))
    cells = max(1, _MAX_ELEMENTS // max(n, batch))
    lazy = s.chunks is not None or o.chunks is not None or (weights is not None and weights.chunks is not None)
    if lazy:
        import dask.array as da

        sim, obs = (da.asarray(a).reshape(n, -1).rechunk((n, cells)) for a in (sim, obs))
        weight = da.asarray(weight).reshape(1, -1).rechunk((1, cells))

    samples = []
    for start in range(0, n_bootstrap, batch):
        size = min(batch, n_bootstrap - start)
        counts = np.empty((size, n), dtype=np.float64)
        for row in counts:
            row[:] = np.bincount(choice(n, size=n, replace=True), minlength=n)
        if lazy:
            totals = da.map_blocks(
                _block_totals,
                sim,
                obs,
                weight,
                counts=counts,
                chunks=(size, 2, 1),
                new_axis=1,
                dtype=np.float64,
                meta=np.empty((0, 0, 0)),
            ).sum(axis=2)
        else:
            totals = np.zeros((size, 2))
            for i in range(0, num_cells, cells):
                end = min(num_cells, i + cells)
                block = _block_totals(_tile(sim, i, end), _tile(obs, i, end), _tile(weight, i, end), counts=counts)
                totals += block[:, :, 0]
        samples.append(totals[:, 0] / np.where(totals[:, 1] != 0, totals[:, 1], np.nan))
    return np.concatenate(samples)
