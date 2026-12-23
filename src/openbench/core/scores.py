import numpy as np
import xarray as xr

from openbench.core.metrics import _error_variance, _std, validated_pair, varies_along
from openbench.util.groupby import without_flox


def _station_monthly_stats(data, groups):
    """Use the same monthly means for the seasonal peak and the anomalies."""
    values = data.values
    means, sums = [], []
    for indices in groups:
        # Keep time contiguous and last. A different reduction order can change
        # the first peak month for stations with nearly identical monthly means.
        group = np.take(values, indices, axis=-1)
        count = np.count_nonzero(~np.isnan(group), axis=-1)
        total = np.nansum(group, axis=-1, dtype=np.float64)
        mean = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
        means.append(mean)
        residual = np.subtract(group, mean[..., None], dtype=np.float64)
        lo = np.fmin.reduce(group, axis=-1)
        hi = np.fmax.reduce(group, axis=-1)
        sums.append(np.where(hi > lo, np.nansum(residual**2, axis=-1), 0.0))
    total = data.count("time")
    squared = np.stack(sums, axis=-1).sum(axis=-1)
    return np.stack(means, axis=-1), np.sqrt(squared / total.where(total > 0))


def _phase_similarity(months):
    phase_shift = months * 365 / 12
    return 0.5 * (1 + np.cos(2 * np.pi * phase_shift / 365))


def _iav_similarity(s_iav, o_iav):
    return np.exp(-np.abs(s_iav - o_iav) / o_iav.where(o_iav != 0))


class scores:
    """
    A class for calculating various performance scores for model evaluation.
    The score varies from 0~1, 1 being the best.

    """

    def __init__(self):
        self.name = "scores"
        self.version = "0.1"
        self.release = "0.1"
        self.date = "Mar 2023"
        self.author = "Zhongwang Wei / zhongwang007@gmail.com"

        # NOTE: We deliberately do NOT call `np.seterr(all="ignore")`
        # here — see the matching comment in core/metrics.py. That call
        # is a process-wide setting and would silence legitimate runtime
        # warnings in unrelated code. Individual scores guard their own
        # divisions with `xr.where(...)`.

    def _validate_inputs(self, s, o):
        """
        Validate, coordinate-align, and pairwise-mask input DataArrays.

        Score normalizers (means, variances, seasonal amplitudes) must be
        calculated on the same finite sim/obs pairs as the errors. Otherwise
        a missing model value can be excluded from the numerator but still
        influence the observed variance/mean denominator.
        """
        return validated_pair(s, o)

    @staticmethod
    def _monthly_anomaly_rms(data):
        """Accumulate anomalies a month at a time, including months with no samples."""
        if (
            data.dims in (("time",), ("station", "time"))
            and data.size
            and data.chunks is None
            and data.dtype.kind == "f"
        ):
            # Per-station groupby.map builds up to 12 xarray reductions for
            # each short series. Keep xarray's calendar and month ordering,
            # and reduce only the underlying samples here.
            return _station_monthly_stats(data, data.groupby("time.month").groups.values())[1]

        def squared_anomalies(group):
            mean = group.mean("time", dtype=np.float64)
            residual = group - mean
            return (residual**2).sum("time").where(varies_along(group), 0.0)

        with without_flox():
            squares = data.groupby("time.month").map(squared_anomalies)
        total = data.count("time")
        return np.sqrt(squares.sum("month") / total.where(total > 0))

    def index_agreement(self, s, o):
        """
        Calculate index of agreement.

        Args:
            s (xarray.DataArray): Simulated data
            o (xarray.DataArray): Observed data

        Returns:
            xarray.DataArray: Index of agreement
        """
        s, o = self._validate_inputs(s, o)
        numerator = ((o - s) ** 2).sum(dim="time")
        o_mean = o.mean(dim="time", dtype=np.float64)
        denominator = ((np.abs(s - o_mean) + np.abs(o - o_mean)) ** 2).sum(dim="time")
        # Mirror the metrics.index_agreement guard — denominator is 0 when
        # observation is constant, which would otherwise produce inf.
        return xr.where(denominator != 0, 1 - numerator / denominator, np.nan)

    def nBiasScore(self, s, o):
        """
        Calculate normalized Bias Score.

        Args:
            s (xarray.DataArray): Simulated data
            o (xarray.DataArray): Observed data

        Returns:
            xarray.DataArray: Normalized Bias Score (0 to 1, 1 being best)
        """
        s, o = self._validate_inputs(s, o)
        bias = s.mean(dim="time", dtype=np.float64) - o.mean(dim="time", dtype=np.float64)
        crms = _std(o)
        # Constant observations -> crms=0 -> inf. Return NaN instead so the
        # overall score correctly drops these grid cells.
        return np.exp(-np.abs(bias) / crms.where(varies_along(o) & (crms != 0)))

    def nRMSEScore(self, s, o):
        """
        Calculate normalized RMSE Score.

        Args:
            s (xarray.DataArray): Simulated data
            o (xarray.DataArray): Observed data

        Returns:
            xarray.DataArray: Normalized RMSE Score (0 to 1, 1 being best)
        """
        s, o = self._validate_inputs(s, o)
        # RMS of the centered errors equals their population standard deviation.
        crms = _std(o)
        crmse = np.sqrt(_error_variance(s, o))
        return np.exp(-crmse / crms.where(varies_along(o) & (crms != 0)))

    @staticmethod
    def _annual_cycle(data):
        # Unequal month lengths can make rounded means of a constant differ.
        if (
            data.dims in (("time",), ("station", "time"))
            and data.size
            and data.chunks is None
            and data.dtype.kind == "f"
        ):
            groups = data.groupby("time.month").groups
            months = sorted(groups)
            means, _ = _station_monthly_stats(data, [groups[m] for m in months])
            monthly = xr.DataArray(
                means,
                dims=(*data.dims[:-1], "month"),
                coords={**{d: data.coords[d] for d in data.dims[:-1] if d in data.coords}, "month": months},
            )
            amplitude = monthly.max("month") - monthly.min("month")
            varying = np.fmax.reduce(data.values, axis=-1) > np.fmin.reduce(data.values, axis=-1)
            return monthly, xr.DataArray(
                np.where(varying, amplitude.values, 0.0), dims=amplitude.dims, coords=amplitude.coords
            )
        with without_flox():
            monthly = data.groupby("time.month").mean("time", dtype=np.float64)
        amplitude = monthly.max("month") - monthly.min("month")
        return monthly, xr.where(varies_along(data), amplitude, 0.0)

    def nPhaseScore(self, s, o):
        """
        Calculate normalized Phase Score.

        Args:
            s (xarray.DataArray): Simulated data
            o (xarray.DataArray): Observed data

        Returns:
            xarray.DataArray: Normalized Phase Score (0 to 1, 1 being best)
        """
        s, o = self._validate_inputs(s, o)
        ref_monthly, ref_amplitude = self._annual_cycle(o)
        sim_monthly, sim_amplitude = self._annual_cycle(s)
        complete_cycle = (np.isfinite(ref_monthly) & np.isfinite(sim_monthly)).sum("month") == 12
        valid = complete_cycle & (ref_amplitude > 0) & (sim_amplitude > 0)
        ref_max_month = ref_monthly.idxmax("month")
        sim_max_month = sim_monthly.idxmax("month")
        return xr.where(valid, _phase_similarity(sim_max_month - ref_max_month), np.nan)

    def nIavScore(self, s, o):
        """
        Calculate normalized Interannual Variability Score.

        Args:
            s (xarray.DataArray): Simulated data
            o (xarray.DataArray): Observed data

        Returns:
            xarray.DataArray: Normalized IAV Score (0 to 1, 1 being best)
        """
        s, o = self._validate_inputs(s, o)
        s_iav = self._monthly_anomaly_rms(s)
        o_iav = self._monthly_anomaly_rms(o)
        return _iav_similarity(s_iav, o_iav)

    def nSpatialScore(self, s, o):
        """
        Calculate normalized Spatial Score.

        Args:
            s (xarray.DataArray): Simulated data
            o (xarray.DataArray): Observed data

        Returns:
            xarray.DataArray: Normalized Spatial Score (0 to 1, 1 being best)
        """
        s, o = self._validate_inputs(s, o)
        smean = self._spatial_time_mean(s)
        omean = self._spatial_time_mean(o)

        spatial_score_0 = self._spatial_score_from_means(smean, omean)
        # Broadcast the network-wide score back to the spatial field.  This
        # preserves the existing grid output contract (lat/lon dimensions).
        return smean * 0.0 + spatial_score_0

    @staticmethod
    def _spatial_time_mean(data):
        # Unequal valid counts must not give spatial variance to a constant
        # field. Preserve the measured value for every constant time series.
        mean = data.mean(dim="time", dtype=np.float64)
        if not data.sizes["time"]:
            return mean
        lo = data.min("time")
        return xr.where(lo == data.max("time"), lo, mean)

    @staticmethod
    def _spatial_score_from_means(smean, omean, dim=None):
        """Return one spatial score from paired spatial/time-mean values.

        Grid evaluation calls this with a lat/lon field.  Station evaluation
        calls it once after collecting all station means, with ``dim`` set to
        the station dimension.  Degenerate networks return NaN so callers can
        apply their context-specific explicit/implicit error policy.
        """
        smean, omean = xr.align(smean, omean, join="inner")
        valid = np.isfinite(smean) & np.isfinite(omean)
        smean = smean.where(valid)
        omean = omean.where(valid)

        if dim is None and {"lat", "lon"}.issubset(smean.dims) and {"lat", "lon"}.issubset(omean.dims):
            corr_dim = ["lat", "lon"]
        else:
            corr_dim = dim

        # Calculate covariance directly to avoid dividing by the spread of
        # constant fields before masking them in lazy Dask evaluations.
        ref_std = omean.std(dim=corr_dim, dtype=np.float64)
        sim_std = smean.std(dim=corr_dim, dtype=np.float64)
        defined = varies_along(omean, corr_dim) & varies_along(smean, corr_dim) & (ref_std > 0) & (sim_std > 0)
        ref_delta = omean - omean.mean(dim=corr_dim, dtype=np.float64)
        sim_delta = smean - smean.mean(dim=corr_dim, dtype=np.float64)
        spatial_corr = (ref_delta * sim_delta).mean(dim=corr_dim) / (ref_std * sim_std).where(defined)
        sigma = sim_std / ref_std.where(defined)
        # Calculate the spatial score
        return 2.0 * (1 + spatial_corr) / (sigma + 1 / sigma) ** 2

    @staticmethod
    def _weighted_score_components(weighted_components):
        """Combine available score components and retain their weighted terms."""
        numerator = 0.0
        denominator = 0.0
        for score, weight in weighted_components:
            valid = np.isfinite(score)
            if np.isscalar(score):
                if not valid:
                    continue
                weighted = score * weight
            else:
                weighted = score.where(valid, 0.0) * weight
                weight = xr.where(valid, weight, 0.0)
            numerator = numerator + weighted
            denominator = denominator + weight
        if np.isscalar(denominator):
            return (numerator / denominator if denominator > 0 else np.nan), numerator, denominator
        result = numerator / denominator.where(denominator > 0)
        return result, numerator, denominator

    def _overall_nonspatial_components(self, s, o):
        """Return the four per-location Overall Score components and weights."""
        bias, rmse = self.nBiasScore(s, o), self.nRMSEScore(s, o)
        pair = getattr(self, "_prepared_pair", None)
        if (
            pair is not None
            and s is pair[0]
            and o is pair[1]
            and s.dims == o.dims
            and s.dims in (("time",), ("station", "time"))
            and s.size
            and s.chunks is None
            and o.chunks is None
            and getattr(self.nPhaseScore, "__func__", None) is __class__.nPhaseScore
            and getattr(self.nIavScore, "__func__", None) is __class__.nIavScore
        ):
            groups = s.groupby("time.month").groups
            indices = [groups[m] for m in sorted(groups)]
            sm, si = _station_monthly_stats(s, indices)
            om, oi = _station_monthly_stats(o, indices)
            # A complete January–December cycle makes argmax select the first tied peak.
            valid = len(indices) == 12
            for means, a in ((sm, s), (om, o)):
                valid = valid & np.isfinite(means).all(axis=-1) & (np.ptp(means, axis=-1) > 0)
                valid = valid & (np.fmax.reduce(a.values, axis=-1) > np.fmin.reduce(a.values, axis=-1))
            shift = sm.argmax(axis=-1) - om.argmax(axis=-1)
            phase = si.copy(data=np.where(valid, _phase_similarity(shift), np.nan))
            iav = _iav_similarity(si, oi)
        else:
            phase, iav = self.nPhaseScore(s, o), self.nIavScore(s, o)
        return [
            (bias, 1.0),
            (rmse, 2.0),
            (phase, 1.0),
            (iav, 1.0),
        ]

    def Overall_Score(self, s, o):
        """
        Calculate Overall Score based on multiple metrics.

        Args:
            s (xarray.DataArray): Simulated data
            o (xarray.DataArray): Observed data

        Returns:
            xarray.DataArray: Overall Score
        """
        # Aggregate Scores (Adjust weights as per your ILAMB configuration).
        # Some components are legitimately undefined for only part of a field
        # (for example IAV in cells with no interannual variability). Normalize
        # by the available weighted components per cell rather than decrementing
        # a single global denominator only when an entire component is NaN.
        return self._overall_score_details(s, o)[0]

    def _overall_score_details(self, s, o):
        """Reject spatial-only scores and retain the components for diagnostics."""
        weighted_components = self._overall_nonspatial_components(s, o)
        has_nonspatial = sum(np.isfinite(score).astype(int) for score, _ in weighted_components) > 0
        weighted_components.append((self.nSpatialScore(s, o), 1.0))
        result, _, _ = self._weighted_score_components(weighted_components)
        return result.where(has_nonspatial), weighted_components

    def Forecast_Score(self, s, o):
        """Composite short-range / sub-annual forecast score without annual-cycle terms.

        Combines nBiasScore (weight 1), nRMSEScore (weight 2), normalized Pearson
        correlation ``(1 + r) / 2`` (weight 1), and nSpatialScore (weight 1 when
        spatial dimensions are present). Works cleanly on multi-day forecast windows.
        """
        from openbench.core.metrics import metrics as _metrics_cls

        s, o = self._validate_inputs(s, o)
        bias = self.nBiasScore(s, o)
        rmse = self.nRMSEScore(s, o)
        corr = self.correlation(s, o) if hasattr(self, "correlation") else _metrics_cls().correlation(s, o)
        corr_score = ((1.0 + corr) / 2.0).clip(0.0, 1.0)
        weighted_components = [
            (bias, 1.0),
            (rmse, 2.0),
            (corr_score, 1.0),
        ]
        has_nonspatial = sum(np.isfinite(score).astype(int) for score, _ in weighted_components) > 0
        if "lat" in s.dims and "lon" in s.dims:
            weighted_components.append((self.nSpatialScore(s, o), 1.0))
        result, _, _ = self._weighted_score_components(weighted_components)
        return result.where(has_nonspatial)

    def nSeasonalityScore(self, s, o):
        """
        Calculate normalized Seasonality Score.

        Args:
            s (xarray.DataArray): Simulated data
            o (xarray.DataArray): Observed data

        Returns:
            xarray.DataArray: Normalized Seasonality Score (0 to 1, 1 being best)
        """
        s, o = self._validate_inputs(s, o)
        s_cycle, s_amp = self._annual_cycle(s)
        o_cycle, o_amp = self._annual_cycle(o)
        complete_cycle = (np.isfinite(s_cycle) & np.isfinite(o_cycle)).sum("month") == 12
        # Use annual-cycle amplitude so this score returns one value per
        # spatial cell, consistent with the other normalized score fields.
        relative_error = (s_amp - o_amp) / o_amp.where(o_amp != 0)
        return xr.where(complete_cycle, np.exp(-np.abs(relative_error)), np.nan)
