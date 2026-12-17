# -*- coding: utf-8 -*-
import gc
import logging

import numpy as np
import xarray as xr
from scipy import stats


def _pair_difference(later, earlier):
    if later.dtype.kind not in "iu":
        return later - earlier
    # Form the absolute difference in integer space before conversion. Unsigned
    # subtraction handles spans across zero and across the int64 limits.
    upper = np.maximum(later, earlier).astype(np.uint64)
    lower = np.minimum(later, earlier).astype(np.uint64)
    magnitude = (upper - lower).astype(float)
    return np.where(later >= earlier, magnitude, -magnitude)


def stat_mann_kendall_trend_test(self, data):
    """
    Calculates the Mann-Kendall trend test for a time series using scipy's kendalltau.

    Args:
        data (xarray.Dataset or xarray.DataArray): Time series data.

    Returns:
        xarray.Dataset: Dataset containing trend test results for each variable and grid point.
    """
    try:
        method_config = self.stats_nml["Mann_Kendall_Trend_Test"]
    except (AttributeError, KeyError, TypeError):
        method_config = self.compare_nml["Mann_Kendall_Trend_Test"]
    significance_level = method_config["significance_level"]
    max_sen_pairs = int(method_config.get("max_sen_pairs", 2_000_000))
    if max_sen_pairs < 0:
        raise ValueError("Mann_Kendall_Trend_Test max_sen_pairs must be non-negative")

    def _apply_mann_kendall(da, significance_level):
        """
        Applies Mann-Kendall test to a single DataArray using kendalltau.
        """

        def mk_test(values):
            width = values.shape[-1]
            out = np.full((*values.shape[:-1], 7), np.nan)
            if width < 4:
                return out
            # Bound pairwise scratch per tile. Long records and low Sen limits
            # take the O(n log n) Kendall path without forming all pairs.
            pairs = width * (width - 1) // 2
            dense = pairs <= min(max_sen_pairs, 131072)
            if dense:
                i, j = np.triu_indices(width, 1)
            block = max(1, 262144 // (pairs if dense else width))
            rows = out.reshape(-1, 7)
            for start in range(0, len(rows), block):
                part = rows[start : start + block]
                if values.ndim == 1:
                    x = values[None]
                else:
                    idx = np.unravel_index(np.arange(start, start + len(part)), values.shape[:-1])
                    x = values[idx]
                valid = np.isfinite(x)
                counts = valid.sum(axis=1)
                keep = counts >= 4
                if not keep.any():
                    continue
                x = x[keep]
                if x.dtype.kind not in "iu":
                    x = np.where(valid[keep], x.astype(float), np.nan)
                n = counts[keep]
                total = n * (n - 1) // 2

                # Run lengths of equal values in each sorted row, excluding gaps.
                ordered = np.sort(x, axis=1)
                first = np.ones_like(ordered, dtype=bool)
                first[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
                r, c = np.nonzero(first & np.isfinite(ordered))
                lengths = np.where(np.diff(r, append=len(x)) == 0, np.diff(c, append=0), n[r] - c)
                ties = np.bincount(r, weights=lengths * (lengths - 1) // 2)
                correction = np.bincount(r, weights=lengths * (lengths - 1) * (2 * lengths + 5))
                scale = np.sqrt(total.astype(float) * (total - ties))
                if dense:
                    diffs = _pair_difference(x[:, j], x[:, i])
                    s_stat = np.nansum(np.sign(diffs), axis=1)
                    slope = np.nanmedian(diffs / (j - i), axis=1)
                    tau = np.divide(s_stat, scale, out=np.full_like(scale, np.nan), where=scale > 0)
                else:
                    tau = np.full(len(x), np.nan)
                    slope = np.full(len(x), np.nan)
                    for k, series in enumerate(x):
                        pos = np.flatnonzero(np.isfinite(series))
                        series = series[pos]
                        if scale[k]:
                            # Some SciPy versions convert inputs to float64 before
                            # ranking. Encode ties exactly for wide integer data.
                            ranks = np.unique(series, return_inverse=True)[1] if series.dtype.kind in "iu" else series
                            tau[k] = stats.kendalltau(pos, ranks, method="asymptotic")[0]
                        if total[k] <= max_sen_pairs:
                            slopes = np.concatenate(
                                [
                                    _pair_difference(series[h + 1 :], series[h]) / (pos[h + 1 :] - pos[h])
                                    for h in range(len(pos) - 1)
                                ]
                            )
                            slope[k] = np.median(slopes, overwrite_input=True)
                    # With unique time positions Kendall tau-b equals S / scale.
                    s_stat = np.where(scale == 0, 0, np.rint(tau * scale))

                var_s = (n * (n - 1) * (2 * n + 5) - correction) / 18
                trend = np.sign(s_stat)
                z = np.divide(s_stat - trend, np.sqrt(var_s), out=np.full_like(scale, np.nan), where=var_s > 0)
                p = 2 * stats.norm.sf(np.abs(z))
                significance = np.where(np.isnan(p), np.nan, p < significance_level)
                part[keep] = np.column_stack((trend, significance, p, tau, s_stat, z, slope))
            return out

        try:
            # Rechunk time dimension to single chunk for apply_ufunc with dask
            if hasattr(da, "chunks") and da.chunks is not None:
                da = da.chunk({"time": -1})

            result = xr.apply_ufunc(
                mk_test,
                da,
                input_core_dims=[["time"]],
                output_core_dims=[["mk_params"]],
                dask="parallelized",
                output_dtypes=[float],
                dask_gufunc_kwargs={"output_sizes": {"mk_params": 7}},
            )

            trend = result.isel(mk_params=0)
            significance = result.isel(mk_params=1)
            p_value = result.isel(mk_params=2)
            tau = result.isel(mk_params=3)
            s_statistic = result.isel(mk_params=4)
            z_score = result.isel(mk_params=5)
            sen_slope = result.isel(mk_params=6)

            ds = xr.Dataset(
                {
                    "trend": trend,
                    "significance": significance,
                    "p_value": p_value,
                    "tau": tau,
                    "s_statistic": s_statistic,
                    "z_score": z_score,
                    "sen_slope": sen_slope,
                }
            )

            ds.trend.attrs["long_name"] = "Mann-Kendall trend"
            ds.trend.attrs["description"] = "Trend direction: 1 (increasing), -1 (decreasing), 0 (no trend)"
            ds.significance.attrs["long_name"] = "Trend significance"
            ds.significance.attrs["description"] = (
                f"True if trend is significant at {significance_level} level, False otherwise"
            )
            ds.p_value.attrs["long_name"] = "p-value"
            ds.p_value.attrs["description"] = "p-value of the Mann-Kendall trend test"
            ds.tau.attrs["long_name"] = "Kendall's tau statistic"
            ds.tau.attrs["description"] = "Kendall's tau correlation coefficient"
            ds.s_statistic.attrs["long_name"] = "Mann-Kendall S statistic"
            ds.s_statistic.attrs["description"] = "Sum of signs over all forward time pairs"
            ds.z_score.attrs["long_name"] = "Mann-Kendall Z statistic"
            ds.z_score.attrs["description"] = "Tie-corrected normal Z statistic for the Mann-Kendall S statistic"
            ds.sen_slope.attrs["long_name"] = "Sen's slope"
            ds.sen_slope.attrs["description"] = "Median of all pairwise slopes per time step"

            ds.attrs["statistical_test"] = "Mann-Kendall trend test with Sen slope"
            ds.attrs["significance_level"] = significance_level
            ds.attrs["sen_slope_max_exact_pairs"] = max_sen_pairs

            del result
            gc.collect()

            return ds
        finally:
            gc.collect()

    try:
        if isinstance(data, xr.Dataset):
            results = []
            for var in data.data_vars:
                result = _apply_mann_kendall(data[var], significance_level)
                result = result.assign_coords(variable=var)
                results.append(result)
            return xr.concat(results, dim="variable")
        elif isinstance(data, xr.DataArray):
            return _apply_mann_kendall(data, significance_level)
        else:
            logging.error("Input must be an xarray Dataset or DataArray")
            raise TypeError("Input must be an xarray Dataset or DataArray")

    finally:
        gc.collect()
