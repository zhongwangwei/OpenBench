# -*- coding: utf-8 -*-
import logging
from collections.abc import Mapping

import numpy as np
import xarray as xr

from openbench.core import _metric_blocks as blocks
from openbench.core._hydrology_extreme_metrics import (
    inundation_temporal_csi,
    peak_timing_stats,
    quantile_flow_bias,
)
from openbench.util.groupby import without_flox

# Import CacheSystem - CacheSystem is mandatory for metrics calculation
try:
    from openbench.data.cache import cached, get_cache_manager  # noqa: F401  feature detection

    _HAS_CACHE = True
except ImportError:
    raise RuntimeError(
        "CacheSystem is required for metrics calculation (务必使用CacheSystem). "
        "Please ensure openbench.data.cache is available."
    )


def varies_along(x, dim="time"):
    """True where x takes more than one value along dim.

    Guards on the spread of a series use this alongside testing a standard
    deviation or a sum of squared anomalies against zero. For a series that
    repeats one value (a static map or a repeated climatology as reference) the
    mean taken in floating point differs from the value by rounding, so such a
    spread comes out near 1e-7 of the value in float32 rather than 0, the zero
    test passes and the division that follows gives 0 scores or values of 1e5
    and more.
    """
    return x.max(dim=dim) > x.min(dim=dim)


def _variance(data, dim="time"):
    """Population variance with a float64 accumulator and an explicit empty-cell mask."""
    present = data.notnull().any(dim)
    if data.chunks is None and bool(present.all()):
        return data.var(dim, dtype=np.float64)
    # Empty ocean cells would otherwise trigger a warning for every reduction.
    # Fill only entirely missing series, then restore their mask.
    return data.where(present, 0).var(dim, dtype=np.float64).where(present)


def _std(data, dim="time"):
    return np.sqrt(_variance(data, dim))


def _error_variance(s, o):
    """Preserve small fluctuations when a large mean bias dominates float32 errors."""
    if np.result_type(s.dtype, o.dtype).itemsize >= 8:
        return _variance(s - o)
    if s.chunks is not None or o.chunks is not None:
        if s.chunks is not None:
            return _variance(s.astype(np.float64) - o)
        return _variance(s - o.astype(np.float64))

    def variance(a, b):
        return np.subtract(a, b, dtype=np.float64).var(axis=1)

    return blocks.paired_blocks(s, o, variance, minimum=1)


def _paired_correlation(s, o, dim):
    """Accumulate covariances in double precision without promoting a whole eager grid."""
    if min(s.dtype.itemsize, o.dtype.itemsize) < 8 and s.chunks is None and o.chunks is None and isinstance(dim, str):
        return blocks.paired_blocks(s, o, blocks.pearson, dim=dim)
    # Keep reductions over multiple Dask time chunks lazy and avoid rechunking.
    corr = xr.corr(s.astype(np.float64, copy=False), o.astype(np.float64, copy=False), dim=dim)
    return xr.where(varies_along(s, dim) & varies_along(o, dim), corr, np.nan)


def _aligned_pair(s, o):
    if not isinstance(s, xr.DataArray) or not isinstance(o, xr.DataArray):
        logging.error("Inputs must be xarray DataArrays")
        raise TypeError("Inputs must be xarray DataArrays")
    return xr.align(s, o, join="inner", copy=False)


def validated_pair(s, o):
    """Align and mask inputs afresh so mutations between metric calls are respected.

    Returned NumPy-backed data are read-only; the inputs remain unchanged.
    """
    s_aligned, o_aligned = _aligned_pair(s, o)
    mask = np.isfinite(s_aligned) & np.isfinite(o_aligned)
    result = (s_aligned.where(mask), o_aligned.where(mask))
    for array in result:
        if isinstance(array.data, np.ndarray):
            array.data.flags.writeable = False

    return result


def _fss_box_mean_2d(
    bs_bool: np.ndarray, bo_bool: np.ndarray, valid_bool: np.ndarray, *, win: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact centered ``win x win`` neighborhood fractions via 2D prefix sums."""
    valid_arr = np.asarray(valid_bool, dtype=bool)
    ny, nx = valid_arr.shape[-2], valid_arr.shape[-1]
    out_shape = valid_arr.shape
    if valid_arr.size == 0:
        empty = np.empty(out_shape, dtype=np.float64)
        return empty, empty.copy()

    bs_2d = (np.asarray(bs_bool, dtype=bool) & valid_arr).reshape(-1, ny, nx)
    bo_2d = (np.asarray(bo_bool, dtype=bool) & valid_arr).reshape(-1, ny, nx)
    v_2d = valid_arr.reshape(-1, ny, nx)
    n_frames = v_2d.shape[0]
    p_dtype = np.int32 if ny * nx < 2_000_000_000 else np.int64
    batch = max(1, min(n_frames, 2_000_000 // max(1, ny * nx)))

    left = win // 2
    right = win - 1 - left
    ys = np.arange(ny)
    xs = np.arange(nx)
    y0 = np.clip(ys - left, 0, ny)
    y1 = np.clip(ys + right + 1, 0, ny)
    x0 = np.clip(xs - left, 0, nx)
    x1 = np.clip(xs + right + 1, 0, nx)

    fs_out = np.empty((n_frames, ny, nx), dtype=np.float64)
    fo_out = np.empty((n_frames, ny, nx), dtype=np.float64)
    for start in range(0, n_frames, batch):
        stop = min(start + batch, n_frames)
        b = stop - start
        ps = np.zeros((b, ny + 1, nx + 1), dtype=p_dtype)
        po = np.zeros((b, ny + 1, nx + 1), dtype=p_dtype)
        pc = np.zeros((b, ny + 1, nx + 1), dtype=p_dtype)
        np.cumsum(bs_2d[start:stop], axis=1, dtype=p_dtype, out=ps[:, 1:, 1:])
        np.cumsum(ps[:, 1:, 1:], axis=2, out=ps[:, 1:, 1:])
        np.cumsum(bo_2d[start:stop], axis=1, dtype=p_dtype, out=po[:, 1:, 1:])
        np.cumsum(po[:, 1:, 1:], axis=2, out=po[:, 1:, 1:])
        np.cumsum(v_2d[start:stop], axis=1, dtype=p_dtype, out=pc[:, 1:, 1:])
        np.cumsum(pc[:, 1:, 1:], axis=2, out=pc[:, 1:, 1:])

        cnt = (
            pc[:, y1[:, None], x1[None, :]]
            - pc[:, y0[:, None], x1[None, :]]
            - pc[:, y1[:, None], x0[None, :]]
            + pc[:, y0[:, None], x0[None, :]]
        )
        ss = (
            ps[:, y1[:, None], x1[None, :]]
            - ps[:, y0[:, None], x1[None, :]]
            - ps[:, y1[:, None], x0[None, :]]
            + ps[:, y0[:, None], x0[None, :]]
        )
        so = (
            po[:, y1[:, None], x1[None, :]]
            - po[:, y0[:, None], x1[None, :]]
            - po[:, y1[:, None], x0[None, :]]
            + po[:, y0[:, None], x0[None, :]]
        )
        has_valid = cnt > 0
        safe_cnt = np.where(has_valid, cnt, 1)
        fs_out[start:stop] = np.where(has_valid, ss / safe_cnt, np.nan)
        fo_out[start:stop] = np.where(has_valid, so / safe_cnt, np.nan)

    return fs_out.reshape(out_shape), fo_out.reshape(out_shape)


def _crps_block(ens_vals: np.ndarray, obs_vals: np.ndarray) -> np.ndarray:
    """Vectorized, memory-bounded empirical CRPS along the trailing ensemble axis."""
    obs_arr = np.asarray(obs_vals)
    ens_arr = np.asarray(ens_vals)
    m_max = ens_arr.shape[-1]
    out_shape = np.broadcast_shapes(obs_arr.shape, ens_arr.shape[:-1])
    if m_max == 0:
        return np.full(out_shape, np.nan, dtype=np.float64)
    n_pts = int(np.prod(out_shape)) if out_shape else 1
    if n_pts == 0:
        return np.empty(out_shape, dtype=np.float64)

    obs_flat = np.broadcast_to(obs_arr, out_shape).reshape(n_pts)
    ens_flat = np.broadcast_to(ens_arr, (*out_shape, m_max)).reshape(n_pts, m_max)
    out = np.empty(n_pts, dtype=np.float64)
    batch = max(1, min(n_pts, 1_000_000 // max(1, m_max)))
    k = np.arange(1, m_max + 1, dtype=np.float64)
    full_coeff = (2.0 * k - m_max - 1.0) / (m_max * m_max)

    for start in range(0, n_pts, batch):
        stop = min(start + batch, n_pts)
        ob = np.asarray(obs_flat[start:stop], dtype=np.float64)
        eb = np.asarray(ens_flat[start:stop], dtype=np.float64)
        valid_o = np.isfinite(ob)
        fin_m = np.isfinite(eb)
        if fin_m.all():
            s_sorted = np.sort(eb, axis=-1)
            obs_clean = np.where(valid_o, ob, 0.0)
            term1 = np.mean(np.abs(s_sorted - obs_clean[:, None]), axis=-1)
            term2 = np.tensordot(s_sorted, full_coeff, axes=([-1], [0]))
            out[start:stop] = np.where(valid_o, term1 - term2, np.nan)
        else:
            m_cnt = fin_m.sum(axis=-1)
            valid = valid_o & (m_cnt > 0)
            s_sorted = np.sort(np.where(fin_m, eb, np.inf), axis=-1)
            mask_k = k <= m_cnt[:, None]
            s_clean = np.where(mask_k, s_sorted, 0.0)
            obs_clean = np.where(valid_o, ob, 0.0)
            safe_m = np.where(m_cnt > 0, m_cnt, 1).astype(np.float64)
            term1 = np.sum(np.where(mask_k, np.abs(s_clean - obs_clean[:, None]), 0.0), axis=-1) / safe_m
            coeff = 2.0 * k - m_cnt[:, None] - 1.0
            term2 = np.sum(np.where(mask_k, coeff * s_clean, 0.0), axis=-1) / (safe_m * safe_m)
            out[start:stop] = np.where(valid, term1 - term2, np.nan)

    return out.reshape(out_shape)


class metrics:
    """
    A class for calculating various statistical metrics for model evaluation.
    """

    def __init__(self):
        """
        Initialize the Metrics class with metadata.
        """
        self.name = "metrics"
        self.version = "0.2"
        self.release = "0.2"
        self.date = "March 2024"
        self.author = "Zhongwang Wei / zhongwang007@gmail.com"

        # NOTE: We deliberately do NOT call `np.seterr(all="ignore")`
        # here. That is a process-wide setting and would silence
        # legitimate runtime warnings in unrelated code (and tests).
        # Individual metrics that need to suppress divide-by-zero or
        # invalid-value warnings use `xr.where(...)` guards or a local
        # `with np.errstate(...)` context.

    def _validate_inputs(self, s, o):
        """
        Validate and align input DataArrays.

        Args:
            s (xr.DataArray): Simulated data
            o (xr.DataArray): Observed data

        Returns:
            tuple: Aligned and validated DataArrays
        """
        return validated_pair(s, o)

    def percent_bias(self, s, o):
        """
        Calculate Percent Bias using the standard signed observed-sum denominator.

        This metric is intended for variables whose observed aggregate is
        meaningfully non-zero. Sign-changing anomaly or flux series can make
        percent bias unstable or difficult to interpret.

        Args:
            s (xr.DataArray): Simulated data
            o (xr.DataArray): Observed data

        Returns:
            xr.DataArray: Percent bias
        """
        s, o = self._validate_inputs(s, o)
        o_sum = o.sum(dim="time")
        return xr.where(o_sum != 0, 100.0 * (s - o).sum(dim="time") / o_sum, np.nan)

    def Q95_Bias(self, s, o):
        """High-flow 95th non-exceedance quantile bias (%), on paired dates."""
        return quantile_flow_bias(s, o, 0.95)

    def Q99_Bias(self, s, o):
        """High-flow 99th non-exceedance quantile bias (%), on paired dates."""
        return quantile_flow_bias(s, o, 0.99)

    def PeakTimingError(self, s, o):
        """Mean absolute matched flood-peak time error (days; smaller is better)."""
        return peak_timing_stats(s, o)[0]

    def PeakTimingMatchRate(self, s, o):
        """Fraction of independent observed floods matched to model peaks."""
        return peak_timing_stats(s, o)[1]

    def Inundation_CSI(self, s, o, threshold=0.05):
        """Per-pixel temporal inundation CSI, using 0-1 inundation fractions."""
        if getattr(self, "item", None) not in (None, "Inundation_Fraction"):
            raise ValueError("Inundation_CSI is defined for Inundation_Fraction only")
        return inundation_temporal_csi(s, o, threshold=threshold)

    def absolute_percent_bias(self, s, o):
        """
        Calculate Absolute Percent Bias (APB).

        Args:
            s (xr.DataArray): Simulated data
            o (xr.DataArray): Observed data

        Returns:
            xr.DataArray: Absolute percent bias
        """
        s, o = self._validate_inputs(s, o)

        # Calculate absolute percent bias (guard against zero observed sum)
        o_sum = o.sum(dim="time")
        apb = xr.where(o_sum != 0, 100.0 * abs((s - o).sum(dim="time")) / np.abs(o_sum), np.nan)
        return apb

    def RMSE(self, s, o):
        """
        Calculate Root Mean Squared Error (RMSE).

        Args:
            s (xr.DataArray): Simulated data
            o (xr.DataArray): Observed data

        Returns:
            xr.DataArray: Root mean squared error
        """
        s, o = self._validate_inputs(s, o)

        rmse = np.sqrt(((s - o) ** 2).mean(dim="time"))
        return rmse

    def MSE(self, s, o, dim="time"):
        """Mean square error from the appendix."""
        s, o = self._validate_inputs(s, o)
        return ((s - o) ** 2).mean(dim=dim)

    def NRMSE(self, s, o, dim="time"):
        """RMSE normalized by ``abs(mean(o))`` (appendix NRMSE_mu)."""
        s, o = self._validate_inputs(s, o)
        o_mean = o.mean(dim=dim, dtype=np.float64)
        return xr.where(o_mean != 0, np.sqrt(((s - o) ** 2).mean(dim=dim)) / np.abs(o_mean), np.nan)

    def RSR(self, s, o, dim="time"):
        """RMSE-observations standard deviation ratio."""
        s, o = self._validate_inputs(s, o)
        denom = _std(o, dim)
        numer = np.sqrt(((s - o) ** 2).mean(dim=dim, dtype=np.float64))
        return xr.where(varies_along(o, dim) & (denom != 0), numer / denom, np.nan)

    def RSS(self, s, o, dim="time"):
        """Residual sum of squares."""
        s, o = self._validate_inputs(s, o)
        return ((s - o) ** 2).sum(dim=dim)

    def NMAE(self, s, o, dim="time"):
        """Normalized mean absolute error using sum(abs(o)) denominator."""
        s, o = self._validate_inputs(s, o)
        denom = np.abs(o).sum(dim=dim)
        return xr.where(denom != 0, np.abs(s - o).sum(dim=dim) / denom, np.nan)

    def ubRMSE(self, s, o):
        """
        Calculate Unbiased Root Mean Squared Error (ubRMSE).

        Args:
            s (xr.DataArray): Simulated data
            o (xr.DataArray): Observed data

        Returns:
            xr.DataArray: Unbiased root mean squared error
        """
        s, o = self._validate_inputs(s, o)

        return np.sqrt(_error_variance(s, o))

    def CRMSD(self, s, o=None):
        """
        Calculate Centered Root Mean Square Difference (CRMSD).

        Args:
            s (xr.DataArray): Simulated data
            o (xr.DataArray, optional): Observed data. If not provided, the mean along the time dimension is used as the reference.

        Returns:
            xr.DataArray: Centered root mean square difference
        """
        # If observed data is not provided, use the mean of simulated data as reference
        if o is None:
            if not isinstance(s, xr.DataArray):
                logging.error("Input must be an xarray DataArray")
                raise TypeError("Input must be an xarray DataArray")
            if "time" not in s.dims:
                raise ValueError("CRMSD requires a 'time' dimension")
            s = s.where(np.isfinite(s))
            return _std(s)

        s, o = self._validate_inputs(s, o)

        # Calculate standard deviations
        std_s = _std(s)
        std_o = _std(o)

        # Calculate correlations
        correlations = _paired_correlation(s, o, "time")

        # Apply the CRMSD formula. Clamp the radicand to ≥ 0 — floating-point
        # error can make std_s² + std_o² − 2·std_s·std_o·r slightly negative
        # when std_s ≈ std_o and r ≈ 1, which would otherwise yield NaN.
        radicand = std_s**2 + std_o**2 - 2 * std_s * std_o * correlations
        crmsd = np.sqrt(np.maximum(radicand, 0))
        return crmsd

    def mean_absolute_error(self, s, o):
        """
        Mean Absolute Error
        input:
            s: simulated
            o: observed
        output:
            maes: mean absolute error
        """
        s, o = self._validate_inputs(s, o)
        # np.mean(abs(self.s-self.o))
        k1 = s - o
        var = (abs(k1)).mean(dim="time")
        return var

    def bias(self, s, o):
        """
        Bias
        input:
            s: simulated
            o: observed
        output:
            bias: bias
        """
        s, o = self._validate_inputs(s, o)
        # np.mean(s-o)
        var = (s - o).mean(dim="time")
        return var

    def L(self, s, o, N=5):
        """
        Likelihood
        input:
            s: simulated
            o: observed
        output:
            L: likelihood
        """
        s, o = self._validate_inputs(s, o)
        # np.exp(-N*sum((self.s-self.o)**2)/sum((self.o-np.mean(self.o))**2))
        tmp1 = _variance(o)
        tmp2 = -N * ((s - o) ** 2).mean(dim="time", dtype=np.float64)
        # Guard against constant-observation series (tmp1 == 0)
        var = xr.where(varies_along(o) & (tmp1 != 0), np.exp(tmp2 / tmp1), np.nan)
        return var

    def correlation(self, s, o):
        """
        correlation coefficient
        input:
            s: simulated
            o: observed
        output:
            correlation: correlation coefficient
        """
        s, o = self._validate_inputs(s, o)
        return _paired_correlation(s, o, "time")

    def correlation_R2(self, s, o):
        """
        correlation coefficient R2
        input:
            s: simulated
            o: observed
        output:
            correlation: correlation coefficient
        """
        return (self.correlation(s, o) ** 2).clip(min=0, max=1)

    def NSE(self, s, o):
        """
        Nash Sutcliffe efficiency coefficient
        input:
            s: simulated
            o: observed
        output:
            nse: Nash Sutcliffe efficient coefficient
        """
        s, o = self._validate_inputs(s, o)
        # 1 - sum((s-o)**2)/sum((o-np.mean(o))**2)
        _tmp1 = _variance(o)
        _tmp2 = ((s - o) ** 2).mean(dim="time", dtype=np.float64)
        var = xr.where(varies_along(o) & (_tmp1 != 0), 1 - _tmp2 / _tmp1, np.nan)
        return var

    def KGE(self, s, o):
        """
        Kling-Gupta Efficiency
        input:
            s: simulated
            o: observed
        output:
            kge: Kling-Gupta Efficiency
            cc: correlation
            alpha: ratio of the standard deviation
            beta: ratio of the mean
        """
        return self._kge_and_correlation(s, o)[0]

    def _kge_and_correlation(self, s, o):
        cc, alpha, beta, _ = self._kge_components(s, o)
        kge = 1 - ((cc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2) ** 0.5
        return kge, cc

    def KGESS(self, s, o):
        """
        Normalized Kling-Gupta Efficiency
        input:
            s: simulated
            o: observed
        output:
            kgess:Normalized Kling-Gupta Efficiency
        note:
        KGEbench= −0.41 from Knoben et al., 2019)
        Knoben, W. J. M., Freer, J. E., and Woods, R. A.: Technical note: Inherent benchmark or not? Comparing Nash–Sutcliffe and Kling–
        Gupta efficiency scores, Hydrol. Earth Syst. Sci., 23, 4323–4331,
        https://doi.org/10.5194/hess-23-4323-2019, 2019.
        """
        return self._kgess(self.KGE(s, o))

    @staticmethod
    def _kgess(kge):
        return (kge - (-0.41)) / (1.0 - (-0.41))

    def index_agreement(self, s, o):
        """
            index of agreement
            input:
            s: simulated
            o: observed
        output:
            ia: index of agreement
        """
        from openbench.core.scores import scores

        return scores.index_agreement(self, s, o)

    def kappa_coeff(self, s, o):
        """Calculate Cohen's kappa for integer-coded categorical labels."""
        s, o = xr.align(s, o, join="inner")

        def _kappa_1d(s_values, o_values):
            mask = np.isfinite(s_values) & np.isfinite(o_values)
            s_flat = s_values[mask]
            o_flat = o_values[mask]
            if s_flat.size == 0:
                return np.nan
            s_rounded = np.rint(s_flat)
            o_rounded = np.rint(o_flat)
            if not np.allclose(s_flat, s_rounded, rtol=0.0, atol=1e-8) or not np.allclose(
                o_flat, o_rounded, rtol=0.0, atol=1e-8
            ):
                raise ValueError("kappa_coeff requires integer-coded categorical labels")
            s_flat = s_rounded.astype(int)
            o_flat = o_rounded.astype(int)
            unique_data = np.unique(np.concatenate([s_flat, o_flat]))
            category_count = len(unique_data)
            s_codes = np.searchsorted(unique_data, s_flat)
            o_codes = np.searchsorted(unique_data, o_flat)
            kappa_mat = np.bincount(
                s_codes * category_count + o_codes,
                minlength=category_count**2,
            ).reshape(category_count, category_count)
            total = kappa_mat.sum()
            if total == 0:
                return np.nan
            pa = np.trace(kappa_mat) / total
            pred = kappa_mat.sum(axis=0) / total
            obs = kappa_mat.sum(axis=1) / total
            pe = np.sum(pred * obs)
            if abs(1 - pe) < 1e-10:
                return np.nan
            return (pa - pe) / (1 - pe)

        if "time" in getattr(s, "dims", ()) and "time" in getattr(o, "dims", ()):
            if hasattr(s, "chunks") and s.chunks is not None:
                s = s.chunk({"time": -1})
            if hasattr(o, "chunks") and o.chunks is not None:
                o = o.chunk({"time": -1})
            return xr.apply_ufunc(
                _kappa_1d,
                s,
                o,
                input_core_dims=[["time"], ["time"]],
                vectorize=True,
                dask="parallelized",
                output_dtypes=[float],
            )
        return xr.DataArray(_kappa_1d(np.asarray(s), np.asarray(o)))

    def rv(self, s, o):
        """
        Relative variability
        (or amplitude ratio)
        input:
            s: simulated
            o: observed
        output:
            rv : relative variability, amplitude ratio
        Reference:
        ****
        """
        s, o = self._validate_inputs(s, o)
        o_std = _std(o)
        # Protect against division by zero when observed std is 0 or very small.
        return xr.where(varies_along(o) & (o_std != 0), _std(s) / o_std - 1.0, np.nan)

    def ubNSE(self, s, o):
        """
        Unbiased Nash Sutcliffe efficiency coefficient
        input:
            s: simulated
            o: observed
        output:
            ubnse: Unbiased Nash Sutcliffe efficient coefficient
        """
        s, o = self._validate_inputs(s, o)
        _tmp1 = _variance(o)
        _tmp2 = _error_variance(s, o)
        # Mirror the NSE guard above — constant observations would otherwise
        # produce ±inf instead of NaN.
        var = xr.where(varies_along(o) & (_tmp1 != 0), 1 - _tmp2 / _tmp1, np.nan)
        return var

    def ubKGE(self, s, o):
        """
        Unbiased Kling-Gupta Efficiency
        input:
            s: simulated
            o: observed
        output:
            kge: Kling-Gupta Efficiency

        """
        s, o = self.rm_mean(s, o)
        cc = self.correlation(s, o)
        o_std = _std(o)
        alpha = xr.where(varies_along(o) & (o_std != 0), _std(s) / o_std, np.nan)
        # With mean-zero inputs beta is undefined (0/0), so ubKGE uses the
        # two-component unbiased form rather than delegating to KGE.
        return 1 - ((cc - 1) ** 2 + (alpha - 1) ** 2) ** 0.5

    def ubcorrelation(self, s, o):
        """
        correlation coefficient
        input:
            s: simulated
            o: observed
        output:
            correlation: correlation coefficient
        """
        s, o = self.rm_mean(s, o)
        var = self.correlation(s, o)
        return var

    def ubcorrelation_R2(self, s, o):
        """
        correlation coefficient R2
        input:
            s: simulated
            o: observed
        output:
            correlation: correlation coefficient
        """
        s, o = self.rm_mean(s, o)
        var = self.correlation_R2(s, o)
        return var

    def rm_mean(self, s, o):
        # Subtract each series' own mean (i.e. "remove bias" so that the
        # series have zero mean). The previous implementation shifted both
        # series by min(s.min, o.min), which is a common-shift, not a mean
        # removal. Note that downstream:
        #   * ubcorrelation / ubcorrelation_R2: correlation is invariant
        #     under a common shift AND under per-series mean removal, so
        #     these return the same value as correlation / correlation_R2.
        #   * ubKGE: with mean-zero inputs, KGE's beta = mean_s / mean_o
        #     becomes 0/0, so ubKGE uses an explicit 2-component
        #     (cc, alpha) reformulation.
        s, o = self._validate_inputs(s, o)
        return s - s.mean(dim="time", dtype=np.float64), o - o.mean(dim="time", dtype=np.float64)

    def pc_max(self, s, o):
        s, o = self._validate_inputs(s, o)

        o_max = o.max(dim="time")
        return xr.where(o_max != 0, (s.max(dim="time") - o_max) / np.abs(o_max), np.nan)

    def pc_min(self, s, o):
        s, o = self._validate_inputs(s, o)

        # Normalize by |o_min| so a negative observed minimum (e.g. winter
        # temperature minima) doesn't flip the sign of the relative-bias
        # interpretation: a model warmer than obs should always read as a
        # positive deviation, regardless of the absolute reference sign.
        o_min = o.min(dim="time")
        return xr.where(o_min != 0, (s.min(dim="time") - o_min) / np.abs(o_min), np.nan)

    def pc_ampli(self, s, o):
        s, o = self._validate_inputs(s, o)

        # Calculate amplitude (range) for observed data. Keep the guard
        # element-wise and lazy: a global ``np.any`` over a dask-backed grid
        # triggers eager computation during metric graph construction.
        o_range = o.max(dim="time") - o.min(dim="time")
        s_range = s.max(dim="time") - s.min(dim="time")
        safe_o_range = o_range.where((o_range != 0) & o_range.notnull())
        return s_range / safe_o_range - 1.0

    def _chunk_core_dim(self, *arrays, dim="time"):
        out = []
        for array in arrays:
            if hasattr(array, "chunks") and array.chunks is not None and dim in array.dims:
                array = array.chunk({dim: -1})
            out.append(array)
        return out

    def _kge_components(self, s, o, dim="time"):
        s, o = self._validate_inputs(s, o)
        o_varies = varies_along(o, dim)
        r = _paired_correlation(s, o, dim)
        s_mean = s.mean(dim=dim, dtype=np.float64)
        o_mean = o.mean(dim=dim, dtype=np.float64)
        s_std = _std(s, dim)
        o_std = _std(o, dim)
        alpha = xr.where(o_varies & (o_std != 0), s_std / o_std, np.nan)
        beta = xr.where(o_mean != 0, s_mean / o_mean, np.nan)
        cv_s = xr.where(s_mean != 0, s_std / s_mean, np.nan)
        cv_o = xr.where(o_mean != 0, o_std / o_mean, np.nan)
        gamma = xr.where(o_varies & (cv_o != 0), cv_s / cv_o, np.nan)
        return r, alpha, beta, gamma

    def rSD(self, s, o, dim="time"):
        """Ratio of simulated to observed standard deviation."""
        s, o = self._validate_inputs(s, o)
        o_std = _std(o, dim)
        return xr.where(varies_along(o, dim) & (o_std != 0), _std(s, dim) / o_std, np.nan)

    def PBIAS_HF(self, s, o, quantile=0.98, dim="time"):
        """Percent bias over observed high-flow samples; default threshold is Q98."""
        s, o = self._validate_inputs(s, o)
        s, o = self._chunk_core_dim(s, o, dim=dim)
        threshold = o.quantile(quantile, dim=dim, skipna=True)
        high = o >= threshold
        denom = o.where(high).sum(dim=dim)
        return xr.where(denom != 0, 100.0 * (s - o).where(high).sum(dim=dim) / denom, np.nan)

    def PBIAS_LF(self, s, o, quantile=0.30, dim="time"):
        """Percent bias over observed low-flow samples; default threshold is Q30."""
        s, o = self._validate_inputs(s, o)
        s, o = self._chunk_core_dim(s, o, dim=dim)
        threshold = o.quantile(quantile, dim=dim, skipna=True)
        low = o <= threshold
        selected = o.where(low)
        denom = selected.sum(dim=dim)
        strictly_positive = ((selected > 0) | selected.isnull()).all(dim=dim) & low.any(dim=dim)
        return xr.where(
            strictly_positive & (denom != 0),
            100.0 * (s - o).where(low).sum(dim=dim) / denom,
            np.nan,
        )

    def pbiasfdc(self, s, o, high_quantile=0.66, low_quantile=0.33, dim="time"):
        """Percent bias in the slope of the midsegment of the flow-duration curve."""
        s, o = self._validate_inputs(s, o)
        s, o = self._chunk_core_dim(s, o, dim=dim)
        return blocks.paired_blocks(s, o, blocks.fdc_bias, dim=dim, high=high_quantile, low=low_quantile)

    @staticmethod
    def _rank_inputs(s, o, dim="time"):
        # paired_blocks masks non-finite pairs inside each bounded tile.
        # Avoid allocating two full masked grids before this reduction.
        s, o = _aligned_pair(s, o)
        if s.chunks is not None or o.chunks is not None:
            return xr.unify_chunks(s.chunk({dim: -1}), o.chunk({dim: -1}))
        return s, o

    def rSpearman(self, s, o, dim="time"):
        """Spearman rank correlation using average ranks for ties."""
        s, o = self._rank_inputs(s, o, dim)
        return blocks.paired_blocks(s, o, blocks.spearman, dim=dim)

    def MIA(self, s, o, dim="time"):
        """Modified index of agreement."""
        s, o = self._validate_inputs(s, o)
        o_mean = o.mean(dim=dim, dtype=np.float64)
        denom = (np.abs(s - o_mean) + np.abs(o - o_mean)).sum(dim=dim)
        return xr.where(denom != 0, 1 - np.abs(s - o).sum(dim=dim) / denom, np.nan)

    def RIA(self, s, o, dim="time"):
        """Relative index of agreement for positive observations."""
        s, o = self._validate_inputs(s, o)
        valid_pair = np.isfinite(s) & np.isfinite(o)
        o_mean = o.mean(dim=dim, dtype=np.float64)
        positive = ((o > 0) | ~valid_pair).all(dim=dim) & (valid_pair.sum(dim=dim) > 0) & (o_mean > 0)
        numer = (np.abs(s - o) / o.where(o > 0)).sum(dim=dim)
        denom = ((np.abs(s - o_mean) + np.abs(o - o_mean)) / o_mean).sum(dim=dim)
        return xr.where(positive & (denom != 0), 1 - numer / denom, np.nan)

    def valindex(self, s, o, epsilon=0.0, dim="time"):
        """Fraction of valid pairs with absolute error <= epsilon (default exact match)."""
        s, o = self._validate_inputs(s, o)
        n = np.isfinite(s).sum(dim=dim)
        hits = (np.abs(s - o) <= epsilon).where(np.isfinite(s)).sum(dim=dim)
        return xr.where(n != 0, hits / n, np.nan)

    def VE(self, s, o, dim="time"):
        """Volumetric efficiency for non-negative observed volumes/flows."""
        s, o = self._validate_inputs(s, o)
        valid_pair = np.isfinite(s) & np.isfinite(o)
        denom = o.sum(dim=dim)
        nonnegative = ((o >= 0) | ~valid_pair).all(dim=dim) & (valid_pair.sum(dim=dim) > 0)
        return xr.where(nonnegative & (denom > 0), 1 - np.abs(s - o).sum(dim=dim) / denom, np.nan)

    def LNSE(self, s, o, dim="time"):
        """Log Nash-Sutcliffe efficiency for strictly positive pairs."""
        s, o = self._validate_inputs(s, o)
        valid_pair = np.isfinite(s) & np.isfinite(o)
        positive_pair = (s > 0) & (o > 0)
        valid_domain = (positive_pair | ~valid_pair).all(dim=dim) & (valid_pair.sum(dim=dim) > 0)
        log_s = np.log(s.where(positive_pair))
        log_o = np.log(o.where(positive_pair))
        denom = ((log_o - log_o.mean(dim=dim, dtype=np.float64)) ** 2).sum(dim=dim)
        numer = ((log_s - log_o) ** 2).sum(dim=dim)
        return xr.where(valid_domain & varies_along(log_o, dim) & (denom != 0), 1 - numer / denom, np.nan)

    def mNSE(self, s, o, dim="time"):
        """Modified NSE using absolute errors and absolute observed deviations."""
        s, o = self._validate_inputs(s, o)
        denom = np.abs(o - o.mean(dim=dim, dtype=np.float64)).sum(dim=dim)
        return xr.where(varies_along(o, dim) & (denom != 0), 1 - np.abs(s - o).sum(dim=dim) / denom, np.nan)

    def rNSE(self, s, o, dim="time"):
        """Relative NSE; only defined for non-zero observations and observed mean."""
        s, o = self._validate_inputs(s, o)
        valid_pair = np.isfinite(s) & np.isfinite(o)
        o_mean = o.mean(dim=dim, dtype=np.float64)
        nonzero = ((o != 0) | ~valid_pair).all(dim=dim) & (valid_pair.sum(dim=dim) > 0) & (o_mean != 0)
        numer = (((s - o) / o.where(o != 0)) ** 2).sum(dim=dim)
        denom = (((o - o_mean) / o_mean) ** 2).sum(dim=dim)
        return xr.where(nonzero & varies_along(o, dim) & (denom != 0), 1 - numer / denom, np.nan)

    def wNSE(self, s, o, weights, dim="time"):
        """Weighted NSE using explicit non-negative sample weights."""
        s, o = self._validate_inputs(s, o)
        s, o, weights = xr.align(s, o, weights, join="inner")
        valid_weight_domain = ((weights >= 0) | ~np.isfinite(weights)).all(dim=dim)
        weights = weights.where(np.isfinite(s) & np.isfinite(o) & np.isfinite(weights) & (weights >= 0))
        wsum = weights.sum(dim=dim, dtype=np.float64)
        o_mean = (weights * o).sum(dim=dim, dtype=np.float64) / wsum.where(wsum != 0)
        denom = (weights * (o - o_mean) ** 2).sum(dim=dim)
        numer = (weights * (s - o) ** 2).sum(dim=dim, dtype=np.float64)
        o_varies = varies_along(o.where(weights > 0), dim)
        return xr.where(valid_weight_domain & (wsum > 0) & o_varies & (denom != 0), 1 - numer / denom, np.nan)

    def wsNSE(self, s, o, season_weights, seasons=None, dim="time"):
        """Weighted seasonal NSE using explicit season weights and labels."""
        s, o = self._validate_inputs(s, o)
        if not isinstance(season_weights, Mapping):
            raise TypeError("wsNSE season_weights must map season labels to weights")
        if seasons is None:
            if dim not in o.coords:
                raise ValueError("wsNSE requires explicit seasons or a datetime coordinate")
            try:
                seasons = o[dim].dt.season
            except (AttributeError, TypeError) as exc:
                raise ValueError("wsNSE requires explicit seasons for non-datetime coordinates") from exc
        s, o, seasons = xr.align(s, o, seasons, join="inner")
        seasons = seasons.rename(seasons.name or "season")
        labels = np.asarray(seasons)
        missing = set(np.unique(labels)) - set(season_weights)
        if missing:
            raise ValueError(f"Missing wsNSE weights for seasons: {sorted(missing)}")
        if any(weight < 0 for weight in season_weights.values()):
            raise ValueError("wsNSE season weights must be non-negative")
        weights = xr.DataArray(
            [season_weights[label.item() if hasattr(label, "item") else label] for label in labels],
            coords={dim: o[dim]},
            dims=[dim],
        )
        with without_flox():
            season_mean = o.groupby(seasons).mean(dim=dim, dtype=np.float64)
            centered = o.groupby(seasons) - season_mean
        denom = (weights * centered**2).sum(dim=dim)
        numer = (weights * (s - o) ** 2).sum(dim=dim, dtype=np.float64)
        o_varies = varies_along(o.where(weights > 0), dim)
        return xr.where((weights.sum(dim=dim) > 0) & o_varies & (denom != 0), 1 - numer / denom, np.nan)

    def mKGE(self, s, o, dim="time"):
        """Modified KGE using coefficient-of-variation ratio gamma."""
        r, _alpha, beta, gamma = self._kge_components(s, o, dim=dim)
        return 1 - ((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2) ** 0.5

    def sKGE(self, s, o, dim="time"):
        """Split KGE components as [r, beta, gamma]."""
        r, _alpha, beta, gamma = self._kge_components(s, o, dim=dim)
        return xr.concat([r, beta, gamma], dim=xr.IndexVariable("component", ["r", "beta", "gamma"]))

    def KGEkm(self, s, o, dim="time"):
        """Known-moments KGE variant with alpha, beta, and CV-ratio gamma."""
        r, alpha, beta, gamma = self._kge_components(s, o, dim=dim)
        return 1 - ((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2) ** 0.5

    def KGEln(self, s, o, dim="time"):
        """KGE with log ratios: 1 - sqrt((r - 1)^2 + (ln alpha)^2 + (ln beta)^2).

        alpha is the ratio of simulated to observed standard deviation and beta the
        ratio of the means. On a log scale an over- and an underestimate by the same
        factor weigh the same; the metric is undefined unless both ratios are positive.
        """
        r, alpha, beta, _gamma = self._kge_components(s, o, dim=dim)
        valid = (alpha > 0) & (beta > 0)
        return 1 - ((r - 1) ** 2 + np.log(alpha.where(valid)) ** 2 + np.log(beta.where(valid)) ** 2) ** 0.5

    def KGElf(self, s, o, quantile=0.30, dim="time"):
        """Low-flow KGE over samples where observed values are <= Q30 by default."""
        s, o = self._validate_inputs(s, o)
        s, o = self._chunk_core_dim(s, o, dim=dim)
        threshold = o.quantile(quantile, dim=dim, skipna=True)
        low = o <= threshold
        r, alpha, beta, _gamma = self._kge_components(s.where(low), o.where(low), dim=dim)
        return 1 - ((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2) ** 0.5

    def KGEnp(self, s, o, dim="time"):
        """Pool et al. non-parametric KGE using normalized flow-duration curves."""
        s, o = self._rank_inputs(s, o, dim)
        return blocks.paired_blocks(s, o, blocks.kge_np, dim=dim)

    def _rank_metrics(self, s, o):
        """Keep the Spearman coefficient already computed for non-parametric KGE."""
        s, o = self._rank_inputs(s, o)
        return blocks.paired_blocks(s, o, blocks.kge_np, outputs=2, include_rho=True)

    def APFB(
        self,
        data_array,
        obs_array,
        start_month=1,
        out_per_year=False,
        fun=None,
        epsilon_type="none",
        epsilon_value=None,
    ):
        """
        Calculates the Annual Peak Flow Bias (APFB) along the time dimension of Xarray DataArrays.

        Args:
            data_array (xr.DataArray): Simulated data.
            obs_array (xr.DataArray): Observed data.
            start_month (int, optional): Starting month of the hydrological year (1-12). Defaults to 1 (January).
            out_per_year (bool, optional): If True, returns APFB per year. Defaults to False.
            fun (function, optional): Transformation function to apply to data before calculation. Defaults to None.
            epsilon_type (str, optional): Type of epsilon handling for zero values in 'fun'. Defaults to "none".
            epsilon_value (float, optional): Value for epsilon handling. Defaults to None.

        Returns:
            float or dict: Mean APFB or a dictionary with mean APFB and yearly APFB values.
        """

        # Align and handle missing values. Use inner coordinate alignment
        # rather than selecting sim by every obs timestamp; real model/ref
        # streams can have offset or partial time coverage.
        data_array, obs_array = self._validate_inputs(data_array, obs_array)
        if data_array.sizes.get("time", 0) == 0:
            return {"APFB_value": np.nan, "APFB_per_year": np.nan} if out_per_year else np.nan

        if "time" in data_array.dims and data_array.ndim > 1:
            # Decode the calendar once per time axis, including CFTimeIndex.
            clock = data_array.get_index("time")
            if not hasattr(clock, "year"):
                import pandas as pd

                try:
                    clock = pd.DatetimeIndex(clock)
                except (ValueError, TypeError, OverflowError):
                    return xr.full_like(data_array.isel(time=0, drop=True), np.nan, dtype=float)
            labels = clock.year
            if start_month != 1:
                labels = labels + (clock.month >= start_month).astype(int)
            years = xr.DataArray(np.asarray(labels), coords={"time": data_array["time"]}, dims="time", name="year")
            if fun is not None:
                # Preserve the original 1-D finite-only inputs for custom functions.
                def transform(sim, obs):
                    mask = np.isfinite(sim) & np.isfinite(obs)
                    a = np.full(sim.shape, np.nan)
                    b = np.full(obs.shape, np.nan)
                    if not mask.any():
                        return a, b
                    if epsilon_type == "Pushpalatha2012":
                        epsilon = obs[mask].mean() / 100
                    elif epsilon_type == "otherFactor":
                        epsilon = obs[mask].mean() * epsilon_value
                    elif epsilon_type == "otherValue":
                        epsilon = epsilon_value
                    else:
                        epsilon = 0
                    a[mask] = fun(sim[mask] + epsilon)
                    b[mask] = fun(obs[mask] + epsilon)
                    return a, b

                data_array, obs_array = xr.apply_ufunc(
                    transform,
                    *self._chunk_core_dim(data_array, obs_array),
                    input_core_dims=[["time"], ["time"]],
                    output_core_dims=[["time"], ["time"]],
                    vectorize=True,
                    dask="parallelized",
                    output_dtypes=[float, float],
                )
            with without_flox():
                sim_peak = data_array.groupby(years).max(dim="time", skipna=True)
                obs_peak = obs_array.groupby(years).max(dim="time", skipna=True)
            yearly = (sim_peak - obs_peak) / obs_peak.where(obs_peak != 0)
            value = yearly.mean(dim="year", skipna=True)
            if out_per_year:
                return {"APFB_value": value, "APFB_per_year": yearly}
            return value

        # Convert to pandas for easier time grouping
        df_sim = data_array.to_pandas().to_frame(name="simulated")
        df_obs = obs_array.to_pandas().to_frame(name="observed")

        if fun is not None:
            if epsilon_type == "Pushpalatha2012":
                epsilon = df_obs["observed"].mean() / 100
            elif epsilon_type == "otherFactor":
                epsilon = df_obs["observed"].mean() * epsilon_value
            elif epsilon_type == "otherValue":
                epsilon = epsilon_value
            else:
                epsilon = 0

            df_sim["simulated"] = df_sim["simulated"].apply(lambda x: fun(x + epsilon))
            df_obs["observed"] = df_obs["observed"].apply(lambda x: fun(x + epsilon))

        # Group by hydrological year and calculate peak flows. Pandas
        # Period does not support frequencies like "1MS"; compute the water
        # year directly so shifted model/ref timelines still work.
        sim_year = df_sim.index.year
        obs_year = df_obs.index.year
        if start_month != 1:
            sim_year = sim_year + (df_sim.index.month >= start_month).astype(int)
            obs_year = obs_year + (df_obs.index.month >= start_month).astype(int)
        df_sim["year"] = sim_year
        df_obs["year"] = obs_year
        annual_peaks_sim = df_sim.groupby("year")["simulated"].max()
        annual_peaks_obs = df_obs.groupby("year")["observed"].max()

        # Calculate APFB for each year. Guard zero observed peaks (dry
        # years) so the per-year ratio falls to NaN instead of inf, which
        # would otherwise propagate into the mean and silently corrupt
        # the multi-year aggregate.
        apfb_per_year = (annual_peaks_sim - annual_peaks_obs).where(annual_peaks_obs != 0) / annual_peaks_obs.where(
            annual_peaks_obs != 0
        )

        if out_per_year:
            return {"APFB_value": apfb_per_year.mean(), "APFB_per_year": apfb_per_year}
        else:
            return apfb_per_year.mean()

    def br2(self, data_array, obs_array, na_rm=True, use_abs=True, fun=None, epsilon_type="none", epsilon_value=None):
        """
        Calculates the br2 metric (R-squared multiplied by regression slope) along the time dimension.

        Args:
            data_array (xr.DataArray): Simulated data.
            obs_array (xr.DataArray): Observed data.
            na_rm (bool, optional): If True, removes missing values before calculation. Defaults to True.
            use_abs (bool, optional): If True, uses absolute value of slope in calculation. Defaults to True.
            fun (function, optional): Transformation function to apply to data before calculation. Defaults to None.
            epsilon_type (str, optional): Type of epsilon handling for zero values in 'fun'. Defaults to "none".
            epsilon_value (float, optional): Value for epsilon handling. Defaults to None.

        Returns:
            xr.DataArray: An array containing the br2 values for each time step.
        """
        # Align and handle missing values. Do not require identical time
        # axes; compute over the overlap and let the vectorized kernel drop
        # pairwise NaNs.
        data_array, obs_array = self._validate_inputs(data_array, obs_array)

        if fun is not None:
            if epsilon_type == "Pushpalatha2012":
                epsilon = obs_array.mean(dim="time") / 100
            elif epsilon_type == "otherFactor":
                epsilon = obs_array.mean(dim="time") * epsilon_value
            elif epsilon_type == "otherValue":
                epsilon = epsilon_value
            else:
                epsilon = 0

            data_array = fun(data_array + epsilon)
            obs_array = fun(obs_array + epsilon)

        data_array, obs_array = self._chunk_core_dim(data_array, obs_array)
        return blocks.paired_blocks(data_array, obs_array, blocks.weighted_r2, use_abs=use_abs)

    def cp(self, data_array, obs_array, fun=None, epsilon_type="none", epsilon_value=None):
        """
        Calculates the Coefficient of Persistence (CP) along the time dimension of Xarray DataArrays.

        Args:
            data_array (xr.DataArray): Simulated data.
            obs_array (xr.DataArray): Observed data.
            fun (function, optional): Transformation function to apply to data before calculation. Defaults to None.
            epsilon_type (str, optional): Type of epsilon handling for zero values in 'fun'. Defaults to "none".
            epsilon_value (float, optional): Value for epsilon handling. Defaults to None.

        Returns:
            xr.DataArray: An array containing the CP values for each time step.
        """

        if not isinstance(data_array, xr.DataArray) or not isinstance(obs_array, xr.DataArray):
            raise TypeError("Inputs must be xarray DataArrays")
        data_array, obs_array = xr.align(data_array, obs_array, join="inner")

        if fun is not None:
            if epsilon_type == "Pushpalatha2012":
                epsilon = obs_array.mean(dim="time") / 100
            elif epsilon_type == "otherFactor":
                epsilon = obs_array.mean(dim="time") * epsilon_value
            elif epsilon_type == "otherValue":
                epsilon = epsilon_value
            else:
                epsilon = 0

            data_array = fun(data_array + epsilon)
            obs_array = fun(obs_array + epsilon)

        # Numerator: model-vs-observation residual squared, summed over the
        # N-1 timesteps for which a persistence baseline exists (t >= 1).
        # Denominator: observed first-difference squared (persistence
        # baseline) over the same N-1 timesteps. Previously the numerator
        # was data_array.diff(dim="time") — that is S_t - S_{t-1}, which is
        # not a model-vs-obs residual and gives an undefined statistic.
        sim_t = data_array.isel(time=slice(1, None))
        obs_t = obs_array.isel(time=slice(1, None))
        obs_prev = obs_array.shift(time=1).isel(time=slice(1, None))
        valid_pairs = np.isfinite(sim_t) & np.isfinite(obs_t) & np.isfinite(obs_prev)

        sim_minus_obs = (sim_t - obs_t).where(valid_pairs)
        diff_obs_obs = (obs_t - obs_prev).where(valid_pairs)

        numerator = (sim_minus_obs**2).sum(dim="time")
        denominator = (diff_obs_obs**2).sum(dim="time")

        cp = xr.where(denominator != 0, 1 - (numerator / denominator), np.nan)
        return cp

    def dr(self, data_array, obs_array, fun=None, epsilon_type="none", epsilon_value=None):
        """
        Calculates the Refined Index of Agreement (dr) along the time dimension of Xarray DataArrays.

        Args:
            data_array (xr.DataArray): Simulated data.
            obs_array (xr.DataArray): Observed data.
            fun (function, optional): Transformation function to apply to data before calculation. Defaults to None.
            epsilon_type (str, optional): Type of epsilon handling for zero values in 'fun'. Defaults to "none".
            epsilon_value (float, optional): Value for epsilon handling. Defaults to None.

        Returns:
            xr.DataArray: An array containing the dr values for each time step.
        """

        # Align on the overlapping timestamps; missing pairs remain NaN and
        # are skipped by xarray reductions below.
        data_array, obs_array = self._validate_inputs(data_array, obs_array)

        if fun is not None:
            if epsilon_type == "Pushpalatha2012":
                epsilon = obs_array.mean(dim="time") / 100
            elif epsilon_type == "otherFactor":
                epsilon = obs_array.mean(dim="time") * epsilon_value
            elif epsilon_type == "otherValue":
                epsilon = epsilon_value
            else:
                epsilon = 0

            data_array = fun(data_array + epsilon)
            obs_array = fun(obs_array + epsilon)

        # The true spread can be just one float32 step. Accumulate the mean
        # and deviations in double precision before applying the zero-spread guard.
        obs_mean = obs_array.mean(dim="time", dtype=np.float64)
        A = np.abs(data_array - obs_array).sum(dim="time", dtype=np.float64)
        B = 2 * np.abs(obs_array - obs_mean).sum(dim="time", dtype=np.float64)

        # Calculate dr. A constant observed series makes B=0, so the
        # agreement ratio is undefined; returning 1.0 would falsely mark
        # any non-zero model error as perfect agreement.
        with np.errstate(divide="ignore", invalid="ignore"):
            dr = 1 - (A / B)
            dr = xr.where(A > B, (B / A) - 1, dr)  # Handle cases where A > B
        dr = xr.where(varies_along(obs_array) & (B != 0), dr, np.nan)

        return dr

    def smpi(self, s, o, n_bootstrap=100, seed=None):
        # Calculate the Single Model Performance Index (SMPI).
        # The comparison workflow defines SMPI from the climatological mean
        # model-observation difference normalized by observed temporal
        # variance. Keep this API consistent with that path instead of using
        # instantaneous per-time-step differences.
        # `seed` makes the bootstrap reproducible; pass an int (or pre-seeded
        # Generator) for regression tests. Default None keeps prior behavior.
        from openbench.core._smpi_bootstrap import bootstrap_means, normalized_difference

        s, o = self._validate_inputs(s, o)
        normalized_diff = normalized_difference(s, o)

        smpi_dims = list(normalized_diff.dims)
        smpi = normalized_diff.mean(dim=smpi_dims, skipna=True) if smpi_dims else normalized_diff

        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        bootstrap_array = bootstrap_means(s, o, n_bootstrap, rng.choice)
        if hasattr(bootstrap_array, "chunks"):
            bootstrap_da = xr.DataArray(bootstrap_array, dims="bootstrap").chunk({"bootstrap": -1})
            smpi_lower = bootstrap_da.quantile(0.05, dim="bootstrap", skipna=True)
            smpi_upper = bootstrap_da.quantile(0.95, dim="bootstrap", skipna=True)
        else:
            finite_bootstrap = bootstrap_array[np.isfinite(bootstrap_array)]
            if finite_bootstrap.size:
                smpi_lower, smpi_upper = np.percentile(finite_bootstrap, [5, 95])
            else:
                smpi_lower = smpi_upper = np.nan

        return smpi, smpi_lower, smpi_upper

    def _MFM_shared_components(self, s, o):
        """Return default MFM components plus combined MFM from one component pass."""
        omega = self.MFM_omega(s, o)
        varphi = self.MFM_varphi(s, o)
        eta = self.MFM_eta(s, o)
        mfm = 1 - np.sqrt(((1 - omega) ** 2 + (1 - varphi) ** 2 + (1 - eta) ** 2) / 3)
        return {"MFM_omega": omega, "MFM_varphi": varphi, "MFM_eta": eta, "MFM": mfm}

    def MFM_omega(self, s, o, p=1, phase_penalty_scaling=4, phase=True):
        """Return MFM's normalized error with phase penalty component (omega).

        ``p`` selects the error norm. ``phase_penalty_scaling`` controls how
        strongly phase differences affect the cosine penalty; the default 4
        preserves OpenBench's historical behavior and is not a physical constant.
        """
        s, o = self._validate_inputs(s, o)

        if "time" not in s.dims:
            return xr.full_like(s, np.nan)
        s, o = self._chunk_core_dim(s, o)
        return blocks.paired_blocks(s, o, blocks.omega, minimum=3, p=p, phase=phase, scaling=phase_penalty_scaling)

    def MFM_varphi(self, s, o, bins_suse=10):
        """Return MFM's variability capture component (varphi)."""
        s, o = self._validate_inputs(s, o)
        if "time" not in s.dims:
            return xr.full_like(s, np.nan)
        s, o = self._chunk_core_dim(s, o)
        return blocks.paired_blocks(s, o, blocks.histogram_score, minimum=3, bins=bins_suse, intersection=False)

    def MFM_eta(self, s, o, bins_phi=10):
        """Return MFM's distribution similarity component (eta)."""
        s, o = self._validate_inputs(s, o)
        if "time" not in s.dims:
            return xr.full_like(s, np.nan)
        s, o = self._chunk_core_dim(s, o)
        return blocks.paired_blocks(s, o, blocks.histogram_score, minimum=3, bins=bins_phi, intersection=True)

    def MFM(self, s, o, p=1, bins_suse=10, bins_phi=10, phase_penalty_scaling=4, phase=True):
        """
        Calculate Model Fidelity Metric (MFM) for each grid cell.

        MFM integrates four components:
        1. Normalized Mean Absolute p-Error (NMAEp) - relative error
        2. Scaled and Unscaled Entropy difference (SUSE) - variability capture
        3. Percentage of Histogram Intersection (PHI) - distribution matching
        4. Phase Difference Radius - phase difference (optional)

        Args:
            s (xr.DataArray): Simulated data (time, lat, lon)
            o (xr.DataArray): Observed data (time, lat, lon)
            p (float): Exponent for error calculation (default=1, p=1 gives MAE, p=2 gives RMSE)
            bins_suse (int): Number of bins for entropy calculation (default=10)
            bins_phi (int): Number of bins for histogram intersection (default=10)
            phase_penalty_scaling (float): Scaling factor for phase difference penalty. The default 4 preserves
                OpenBench's historical behavior and is not a physical constant.
            phase (bool): Whether to include phase difference component (default=True)

        Returns:
            xr.DataArray: Model Fidelity Metric value (lat, lon)
        """

        omega = self.MFM_omega(s, o, p, phase_penalty_scaling, phase)
        varphi = self.MFM_varphi(s, o, bins_suse)
        eta = self.MFM_eta(s, o, bins_phi)
        return 1 - np.sqrt(((1 - omega) ** 2 + (1 - varphi) ** 2 + (1 - eta) ** 2) / 3)

    @staticmethod
    def _primary_scalar(val, default):
        if val is None:
            return default
        if isinstance(val, (list, tuple)):
            return val[0] if val else default
        return val

    def _contingency_counts(self, s, o, threshold=None):
        """Return (hits, misses, false_alarms, correct_negatives, total) over time."""
        s, o = self._validate_inputs(s, o)
        thr = float(
            threshold if threshold is not None else self._primary_scalar(getattr(self, "forecast_threshold", None), 0.1)
        )
        valid = np.isfinite(s) & np.isfinite(o)
        sim_yes = (s >= thr) & valid
        obs_yes = (o >= thr) & valid
        hits = (sim_yes & obs_yes).sum(dim="time").astype("float64")
        misses = ((~sim_yes) & obs_yes).sum(dim="time").astype("float64")
        false_alarms = (sim_yes & (~obs_yes)).sum(dim="time").astype("float64")
        correct_negatives = ((~sim_yes) & (~obs_yes) & valid).sum(dim="time").astype("float64")
        total = valid.sum(dim="time").astype("float64")
        return hits, misses, false_alarms, correct_negatives, total

    def POD(self, s, o, threshold=None):
        """Probability of Detection (Hit Rate): H / (H + M)."""
        hits, misses, _, _, _ = self._contingency_counts(s, o, threshold=threshold)
        denom = hits + misses
        return xr.where(denom > 0, hits / denom, np.nan)

    def FAR(self, s, o, threshold=None):
        """False Alarm Ratio: FA / (H + FA)."""
        hits, _, false_alarms, _, _ = self._contingency_counts(s, o, threshold=threshold)
        denom = hits + false_alarms
        return xr.where(denom > 0, false_alarms / denom, np.nan)

    def CSI(self, s, o, threshold=None):
        """Critical Success Index (Threat Score): H / (H + M + FA)."""
        hits, misses, false_alarms, _, _ = self._contingency_counts(s, o, threshold=threshold)
        denom = hits + misses + false_alarms
        return xr.where(denom > 0, hits / denom, np.nan)

    def ETS(self, s, o, threshold=None):
        """Equitable Threat Score (Gilbert Skill Score)."""
        hits, misses, false_alarms, _, total = self._contingency_counts(s, o, threshold=threshold)
        hits_random = xr.where(total > 0, (hits + misses) * (hits + false_alarms) / total, np.nan)
        denom = hits + misses + false_alarms - hits_random
        return xr.where((total > 0) & (denom > 0), (hits - hits_random) / denom, np.nan)

    def HSS(self, s, o, threshold=None):
        """Heidke Skill Score for binary threshold exceedances."""
        hits, misses, false_alarms, correct_negatives, _ = self._contingency_counts(s, o, threshold=threshold)
        num = 2.0 * (hits * correct_negatives - false_alarms * misses)
        denom = (hits + misses) * (misses + correct_negatives) + (hits + false_alarms) * (
            false_alarms + correct_negatives
        )
        return xr.where(denom > 0, num / denom, np.nan)

    def FBI(self, s, o, threshold=None):
        """Frequency Bias Index: (H + FA) / (H + M)."""
        hits, misses, false_alarms, _, _ = self._contingency_counts(s, o, threshold=threshold)
        denom = hits + misses
        return xr.where(denom > 0, (hits + false_alarms) / denom, np.nan)

    def Persistence_SS(self, s, o):
        """Persistence Skill Score (equivalent to Coefficient of Persistence)."""
        return self.cp(s, o)

    def FSS(self, s, o, threshold=None, window=None):
        """Fractions Skill Score (Roberts & Lean, 2008) over a spatial neighborhood."""
        s, o = self._validate_inputs(s, o)
        out_dims = [d for d in s.dims if d != "time"]
        thr = float(
            threshold if threshold is not None else self._primary_scalar(getattr(self, "forecast_threshold", None), 0.1)
        )
        win = int(window if window is not None else self._primary_scalar(getattr(self, "fss_window", None), 3))
        valid = np.isfinite(s) & np.isfinite(o)
        if win > 1 and "lat" in s.dims and "lon" in s.dims:
            if s.chunks is not None or o.chunks is not None:
                s, o = xr.unify_chunks(s, o)
                valid = np.isfinite(s) & np.isfinite(o)
            spatially_chunked = s.chunks is not None and (
                len(s.chunks[s.get_axis_num("lat")]) > 1 or len(s.chunks[s.get_axis_num("lon")]) > 1
            )
            if not spatially_chunked:
                fs, fo = xr.apply_ufunc(
                    _fss_box_mean_2d,
                    s >= thr,
                    o >= thr,
                    valid,
                    kwargs={"win": win},
                    input_core_dims=[["lat", "lon"], ["lat", "lon"], ["lat", "lon"]],
                    output_core_dims=[["lat", "lon"], ["lat", "lon"]],
                    vectorize=False,
                    dask="parallelized",
                    output_dtypes=[np.float64, np.float64],
                )
            else:
                bs = (s >= thr).astype("float64").where(valid)
                bo = (o >= thr).astype("float64").where(valid)
                fs = bs.rolling(lat=win, lon=win, center=True, min_periods=1).mean()
                fo = bo.rolling(lat=win, lon=win, center=True, min_periods=1).mean()
        else:
            bs = (s >= thr).astype("float64").where(valid)
            bo = (o >= thr).astype("float64").where(valid)
            fs, fo = bs, bo
        num = ((fs - fo) ** 2).sum(dim="time")
        denom = (fs**2 + fo**2).sum(dim="time")
        result = xr.where(denom > 0, 1.0 - num / denom, np.nan)
        if set(result.dims) == set(out_dims) and list(result.dims) != out_dims:
            result = result.transpose(*out_dims)
        return result

    def ACC(self, s, o, climatology=None):
        """Anomaly Correlation Coefficient (climatological if provided, else spatial/temporal anomaly)."""
        s, o = self._validate_inputs(s, o)
        clim = climatology if climatology is not None else getattr(self, "climatology", None)
        if clim is not None:
            sa = s - clim
            oa = o - clim
        elif "lat" in s.dims and "lon" in s.dims:
            sa = s - s.mean(dim=("lat", "lon"), skipna=True)
            oa = o - o.mean(dim=("lat", "lon"), skipna=True)
        else:
            sa = s - s.mean(dim="time", skipna=True)
            oa = o - o.mean(dim="time", skipna=True)
        num = (sa * oa).sum(dim="time")
        denom = np.sqrt((sa**2).sum(dim="time") * (oa**2).sum(dim="time"))
        return xr.where(denom > 0, num / denom, np.nan)

    @staticmethod
    def _ensemble_dim(s) -> str | None:
        return next((d for d in s.dims if d in ("member", "number", "ensemble", "ens")), None)

    def CRPS(self, s, o):
        """Empirical Continuous Ranked Probability Score (falls back to MAE when deterministic)."""
        ens_dim = self._ensemble_dim(s)
        if ens_dim is None:
            return self.mean_absolute_error(s, o)
        # Align without collapsing the member dimension.
        s_a, o_a = xr.align(s, o, join="inner")
        if s_a.chunks is not None and len(s_a.chunks[s_a.get_axis_num(ens_dim)]) > 1:
            s_a = s_a.chunk({ens_dim: -1})
        if s_a.chunks is not None or o_a.chunks is not None:
            s_a, o_a = xr.unify_chunks(s_a, o_a)

        crps_t = xr.apply_ufunc(
            _crps_block,
            s_a,
            o_a,
            input_core_dims=[[ens_dim], []],
            output_core_dims=[[]],
            vectorize=False,
            dask="parallelized",
            output_dtypes=[np.float64],
        )
        return crps_t.mean(dim="time", skipna=True)

    def Spread_Skill_Ratio(self, s, o):
        """Ensemble Spread–Skill Ratio: sqrt(mean(var_m)) / RMSE(ens_mean, obs)."""
        ens_dim = self._ensemble_dim(s)
        if ens_dim is None or int(s.sizes[ens_dim]) < 2:
            return xr.full_like(o.isel(time=0, drop=True) if "time" in o.dims else o, np.nan, dtype="float64")
        s_a, o_a = xr.align(s, o, join="inner")
        ens_mean = s_a.mean(dim=ens_dim, skipna=True)
        ens_var = s_a.var(dim=ens_dim, ddof=1, skipna=True)
        valid = np.isfinite(ens_mean) & np.isfinite(o_a) & np.isfinite(ens_var)
        spread = np.sqrt(ens_var.where(valid).mean(dim="time", skipna=True))
        rmse = np.sqrt(((ens_mean - o_a) ** 2).where(valid).mean(dim="time", skipna=True))
        return xr.where(rmse > 0, spread / rmse, np.nan)

    def Brier_Score(self, s, o, threshold=None):
        """Brier Score for probabilistic exceedance of ``threshold``."""
        thr = float(
            threshold if threshold is not None else self._primary_scalar(getattr(self, "forecast_threshold", None), 0.1)
        )
        ens_dim = self._ensemble_dim(s)
        if ens_dim is None:
            s_a, o_a = self._validate_inputs(s, o)
            valid = np.isfinite(s_a) & np.isfinite(o_a)
            prob = (s_a >= thr).astype("float64").where(valid)
            obs = (o_a >= thr).astype("float64").where(valid)
        else:
            s_a, o_a = xr.align(s, o, join="inner")
            m_valid = np.isfinite(s_a)
            m_cnt = m_valid.sum(dim=ens_dim)
            valid = np.isfinite(o_a) & (m_cnt > 0)
            prob = ((s_a >= thr) & m_valid).sum(dim=ens_dim).astype("float64") / m_cnt.where(m_cnt > 0)
            prob = prob.where(valid)
            obs = (o_a >= thr).astype("float64").where(valid)
        return ((prob - obs) ** 2).mean(dim="time", skipna=True)

    def BSS(self, s, o, threshold=None):
        """Brier Skill Score relative to sample climatological exceedance frequency."""
        thr = float(
            threshold if threshold is not None else self._primary_scalar(getattr(self, "forecast_threshold", None), 0.1)
        )
        bs = self.Brier_Score(s, o, threshold=thr)
        ens_dim = self._ensemble_dim(s)
        if ens_dim is None:
            s_a, o_a = self._validate_inputs(s, o)
            valid = np.isfinite(s_a) & np.isfinite(o_a)
        else:
            s_a, o_a = xr.align(s, o, join="inner")
            valid = np.isfinite(o_a) & (np.isfinite(s_a).sum(dim=ens_dim) > 0)
        obs = (o_a >= thr).astype("float64").where(valid)
        o_bar = obs.mean(dim="time", skipna=True)
        bs_ref = o_bar * (1.0 - o_bar)
        return xr.where(bs_ref > 0, 1.0 - bs / bs_ref, np.nan)
