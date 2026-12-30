"""Bound working memory for time-series metrics with per-cell missing values."""

from math import prod

import numpy as np
import xarray as xr


def finite_ensemble_mean(data: xr.DataArray, dim: str) -> xr.DataArray:
    """Avoid copying dense ensembles when skipna already handles every missing value."""
    if data.chunks is not None or data.dtype.kind != "f" or np.isinf(data.data).any():
        data = data.where(np.isfinite(data))
    return data.mean(dim=dim, skipna=True)


def paired_blocks(sim, obs, kernel, *, dim="time", minimum=2, outputs=1, **kwargs):
    """Apply dense row kernels to finite pairs, preserving their original order.

    Grouping by length keeps FFT frequencies, ranks and quantiles identical to
    those of individually filtered series. Gather only a bounded tile at once
    even when time is the outermost dimension of an unchunked NumPy array.
    """

    def reduce_pairs(s, o):
        s, o = np.broadcast_arrays(s, o)
        shape, width = s.shape[:-1], s.shape[-1]
        out = np.full((outputs, prod(shape)), np.nan)
        cells = out.shape[1] if width >= minimum else 0
        block = max(1, 262144 // max(1, width))
        for start in range(0, cells, block):
            end = min(start + block, cells)
            if shape:
                index = np.unravel_index(np.arange(start, end), shape)
                a, b = s[index], o[index]
            else:
                a, b = s[None], o[None]
            valid = np.isfinite(a) & np.isfinite(b)
            if valid.all():
                out[:, start:end] = kernel(a, b, **kwargs)
                continue
            counts = valid.sum(axis=1)
            for count in np.unique(counts[counts >= minimum]):
                rows = np.flatnonzero(counts == count)
                keep = valid[rows]
                x = a[rows][keep].reshape(-1, count)
                y = b[rows][keep].reshape(-1, count)
                out[:, start + rows] = kernel(x, y, **kwargs)
        if outputs == 1:
            return out[0].reshape(shape)
        return tuple(field.reshape(shape) for field in out)

    return xr.apply_ufunc(
        reduce_pairs,
        sim,
        obs,
        input_core_dims=[[dim], [dim]],
        output_core_dims=[[] for _ in range(outputs)],
        dask="parallelized",
        output_dtypes=[float] * outputs,
    )


def pearson(sim, obs):
    """Center one bounded tile in float64, preserving small signals on a large baseline."""
    x = sim - sim.mean(axis=1, keepdims=True, dtype=np.float64)
    y = obs - obs.mean(axis=1, keepdims=True, dtype=np.float64)
    scale = np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))
    valid = (scale > 0) & (np.ptp(sim, axis=1) > 0) & (np.ptp(obs, axis=1) > 0)
    r = np.divide((x * y).sum(axis=1), scale, out=np.full_like(scale, np.nan), where=valid)
    return np.clip(r, -1, 1)


def spearman(sim, obs):
    from scipy.stats import rankdata

    # paired_blocks already removed missing pairs and grouped rows by length.
    center = (sim.shape[1] + 1) / 2
    x = rankdata(sim, method="average", axis=1) - center
    y = rankdata(obs, method="average", axis=1) - center
    denom = np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))
    return np.divide((x * y).sum(axis=1), denom, out=np.full_like(denom, np.nan), where=denom > 0)


def kge_np(sim, obs, *, include_rho=False):
    rho = spearman(sim, obs)
    sim_mean = sim.mean(axis=1, dtype=np.float64)
    obs_mean = obs.mean(axis=1, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.sort(sim, axis=1) / (sim.shape[1] * sim_mean[:, None])
        o = np.sort(obs, axis=1) / (obs.shape[1] * obs_mean[:, None])
        delta = 0.5 * np.abs(s - o).sum(axis=1)
        score = 1 - np.sqrt((rho - 1) ** 2 + delta**2 + (sim_mean / obs_mean - 1) ** 2)
    score = np.where((sim_mean != 0) & (obs_mean != 0), score, np.nan)
    return (rho, score) if include_rho else score


def fdc_bias(sim, obs, *, high, low):
    def slope(data):
        a, b = np.quantile(data, [high, low], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where((a > 0) & (b > 0), np.log(a) - np.log(b), np.nan)

    s, o = slope(sim), slope(obs)
    return np.divide(100 * (s - o), o, out=np.full_like(o, np.nan), where=o != 0)


def weighted_r2(sim, obs, *, use_abs):
    # The original least-squares fit includes an intercept.
    x = obs - obs.mean(axis=1, keepdims=True, dtype=float)
    y = sim - sim.mean(axis=1, keepdims=True, dtype=float)
    xx, yy, xy = (a.sum(axis=1) for a in (x * x, y * y, x * y))
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = xy / xx
        if use_abs:
            slope = np.abs(slope)
        r2 = np.clip(xy**2 / (xx * yy), 0, 1)
        score = np.where(slope <= 1, r2 * slope, r2 / slope)
    return np.where((np.ptp(sim, axis=1) > 0) & (np.ptp(obs, axis=1) > 0), score, np.nan)


def omega(sim, obs, *, p, phase, scaling):
    mean = np.abs(obs.mean(axis=1))
    error = np.mean(np.abs(sim - obs) ** p, axis=1) ** (1 / p)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.exp(-error / mean)
    if phase and sim.shape[1] >= 4:
        spectrum = np.fft.rfft(obs)
        peak = np.argmax(np.abs(spectrum[:, 2:]), axis=1) + 2
        index = (np.arange(len(peak)), peak)
        sim_peak, obs_peak = np.fft.rfft(sim)[index], spectrum[index]
        # A phase is undefined when a coefficient is within FFT roundoff of zero.
        obs_noise = 8 * np.finfo(obs_peak.real.dtype).eps * np.abs(obs).sum(axis=1)
        sim_noise = 8 * np.finfo(sim_peak.real.dtype).eps * np.abs(sim).sum(axis=1)
        resolved = (np.abs(obs_peak) > obs_noise) & (np.abs(sim_peak) > sim_noise)
        angle = np.where(resolved, np.angle(sim_peak) - np.angle(obs_peak), 0.0)
        result = result * np.cos(((angle + np.pi) % (2 * np.pi) - np.pi) / scaling)
    return np.where(mean != 0, result, np.nan)


def _histograms(data, edges):
    # Count samples to the left of each interior edge. The last bin includes
    # its right boundary, matching np.histogram even for tied values.
    cumulative = np.empty((len(data), edges.shape[1]), dtype=np.int64)
    cumulative[:, 0], cumulative[:, -1] = 0, data.shape[1]
    for i in range(1, edges.shape[1] - 1):
        cumulative[:, i] = (data < edges[:, i, None]).sum(axis=1)
    return np.diff(cumulative, axis=1) / data.shape[1]


def histogram_score(sim, obs, *, bins, intersection):
    def entropy(p):
        return -(p * np.log(p, out=np.zeros_like(p), where=p > 0)).sum(axis=1)

    s_min, s_max = sim.min(axis=1), sim.max(axis=1)
    o_min, o_max = obs.min(axis=1), obs.max(axis=1)
    edges = np.linspace(np.minimum(s_min, o_min), np.maximum(s_max, o_max), bins + 1, axis=1)
    s = _histograms(sim, edges)
    o = _histograms(obs, edges)
    if intersection:
        return np.minimum(s, o).sum(axis=1)
    scaled = np.abs(entropy(s) - entropy(o))
    s_own = _histograms(sim, np.linspace(s_min, s_max, bins + 1, axis=1))
    o_own = _histograms(obs, np.linspace(o_min, o_max, bins + 1, axis=1))
    unscaled = np.abs(entropy(s_own) - entropy(o_own))
    return np.exp(-np.maximum(scaled, unscaled))
