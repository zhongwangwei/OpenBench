# -*- coding: utf-8 -*-
import logging

import numpy as np
import xarray as xr
from joblib import Parallel, delayed

from openbench.util.netcdf import dataset_to_dataarray


def stat_partial_least_squares_regression(self, *variables):
    """
    Calculate the Partial Least Squares Regression (PLSR) analysis with cross-validation and parallel processing.

    Args:
        *variables: Variable number of xarray DataArrays. One should have '_Y' in its name as the dependent variable.
        max_components (int): Maximum number of components to consider
        n_splits (int): Number of splits for time series cross-validation
        n_jobs (int): Number of jobs for parallel processing

    Returns:
        xarray.Dataset: Dataset containing PLSR results
    """
    try:
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.model_selection import TimeSeriesSplit, cross_val_score
    except ImportError:
        logging.error("scikit-learn is required for this function")
        raise ImportError("scikit-learn is required for this function")
    from scipy.stats import t

    configured_max_components = self.stats_nml["Partial_Least_Squares_Regression"]["max_components"]
    n_splits = self.stats_nml["Partial_Least_Squares_Regression"]["n_splits"]
    n_jobs = self.stats_nml["Partial_Least_Squares_Regression"]["n_jobs"]

    Y_vars = variables[0]  # [var for var in variables if '_Y' in var.name]
    X_vars = list(variables[1:])  # [var for var in variables if '_Y' not in var.name]

    def extract_xarray_data(data):
        """统一提取 xarray.Dataset 或 xarray.DataArray 的数据。

        Dataset input must contain exactly one data variable — `squeeze('variable')`
        raises ValueError on a multi-variable Dataset, so check up front with a
        clearer message.
        """
        if isinstance(data, xr.Dataset):
            if len(data.data_vars) != 1:
                raise ValueError(
                    "stat_partial_least_squares_regression expects a single-variable "
                    f"Dataset, got {len(data.data_vars)}: {list(data.data_vars)}"
                )
            return dataset_to_dataarray(data).squeeze("variable")
        elif isinstance(data, xr.DataArray):
            return data  # DataArray → 直接取值
        else:
            raise TypeError(f"Unsupported type: {type(data)}. Expected xarray.Dataset or xarray.DataArray")

    # Prepare data on shared coordinates before dropping xarray labels.
    Y_da = extract_xarray_data(Y_vars)
    X_da = [extract_xarray_data(x) for x in X_vars]
    aligned = xr.align(Y_da, *X_da, join="inner")
    if aligned[0].sizes.get("time", 0) == 0:
        raise ValueError("Partial Least Squares Regression inputs have no overlapping time coordinates")
    Y_aligned = aligned[0]
    expected_dims = ("time", "lat", "lon")
    if set(Y_aligned.dims) != set(expected_dims):
        raise ValueError(f"Partial Least Squares Regression expects dimensions {expected_dims}, got {Y_aligned.dims}")
    Y_aligned = Y_aligned.transpose(*expected_dims)
    X_aligned = [x.transpose(*expected_dims) for x in aligned[1:]]
    if "time" in Y_aligned.coords and Y_aligned.sizes.get("time", 0) > 1:
        Y_aligned = Y_aligned.sortby("time")
        X_aligned = [x.sortby("time") for x in X_aligned]

    Y_data = Y_aligned.values
    X_data = np.concatenate([x.values[np.newaxis, ...] for x in X_aligned], axis=0)
    X_data = np.moveaxis(X_data, 0, 1)  # Reshape to (time, n_variables, lat, lon)
    # Validate global TimeSeriesSplit feasibility up front without capping
    # max_components by unmasked training size.
    list(TimeSeriesSplit(n_splits=n_splits).split(np.arange(Y_data.shape[0])))
    max_components = min(int(configured_max_components), X_data.shape[1])
    if max_components < 1:
        raise ValueError("Partial Least Squares Regression requires at least one predictor and component")

    # Apply the joint finite mask across Y and all predictors per grid cell
    # before computing any statistics or CV folds. Standardize inside each CV
    # training fold (scale=True) to prevent validation-fold scaling leakage,
    # and standardize on the full valid sample only for the final fit.
    def _extract_valid_cell(lat, lon):
        x_raw = X_data[:, :, lat, lon]
        y_raw = Y_data[:, lat, lon]
        valid = np.isfinite(y_raw) & np.all(np.isfinite(x_raw), axis=1)
        x_v = np.asarray(x_raw[valid], dtype=np.float64)
        y_v = np.asarray(y_raw[valid], dtype=np.float64)
        if len(y_v) == 0:
            return None
        x_mean = x_v.mean(axis=0)
        x_std = x_v.std(axis=0)
        y_mean = float(y_v.mean())
        y_std = float(y_v.std())
        if y_std == 0.0 or np.any(x_std == 0.0):
            return None
        return x_v, y_v, x_mean, x_std, y_mean, y_std

    def compute_best_components(lat, lon):
        extracted = _extract_valid_cell(lat, lon)
        if extracted is None:
            return lat, lon, np.nan
        x_v, y_v, *_ = extracted
        if len(y_v) < n_splits + 2:
            return lat, lon, np.nan

        tscv = TimeSeriesSplit(n_splits=n_splits)
        min_local_train = min(len(tr) for tr, _ in tscv.split(x_v))
        local_max = min(max_components, x_v.shape[1], min_local_train)
        if local_max < 1:
            return lat, lon, np.nan
        best_score = -np.inf
        best_n_components = np.nan
        for n in range(1, local_max + 1):
            pls = PLSRegression(n_components=n, scale=True, max_iter=500)
            score = cross_val_score(pls, x_v, y_v, cv=tscv, error_score="raise")
            finite_score = score[np.isfinite(score)]
            if finite_score.size == 0:
                continue
            mean_score = finite_score.mean()
            if mean_score > best_score:
                best_score = mean_score
                best_n_components = n

        return lat, lon, best_n_components

    def compute_plsr(lat, lon, n_components):
        n_vars = X_data.shape[1]
        empty = (
            lat,
            lon,
            np.full(n_vars, np.nan),
            np.nan,
            np.full(n_vars, np.nan),
            np.nan,
            np.full(n_vars, np.nan),
        )
        extracted = _extract_valid_cell(lat, lon)
        if extracted is None:
            return empty
        x_v, y_v, x_mean, x_std, y_mean, y_std = extracted
        x = (x_v - x_mean) / x_std
        y = (y_v - y_mean) / y_std
        if n_components < 1 or len(y) <= n_components + 1:
            return empty

        pls = PLSRegression(n_components=n_components, scale=False)
        pls.fit(x, y)
        coef = pls.coef_.T
        intercept = pls.intercept_.T
        residuals = y - pls.predict(x).ravel()
        # Residual degrees of freedom: n - n_components - 1 (the PLS
        # latent components plus the intercept consume parameters).
        df = len(y) - n_components - 1
        if df <= 0:
            return empty
        mse = np.sum(residuals**2) / df
        try:
            xtx_inv_diag = np.diag(np.linalg.pinv(x.T @ x))
            coef_var = mse * np.maximum(xtx_inv_diag, 0.0)
            coef_std_err = np.sqrt(coef_var)
            with np.errstate(divide="ignore", invalid="ignore"):
                t_vals = np.where(coef_std_err > 0, coef.ravel() / coef_std_err, np.nan)
        except np.linalg.LinAlgError:
            t_vals = np.full(n_vars, np.nan)
        p_vals = 2 * (1 - t.cdf(np.abs(t_vals), df))
        p_vals = np.where(np.isnan(t_vals), np.nan, p_vals)
        r_squared = pls.score(x, y)
        # Convert standardized coefficients back to original predictor units
        # using the exact same joint-valid sample standard deviations.
        anomaly = coef.ravel() * (y_std / x_std)

        return lat, lon, coef.ravel(), intercept.ravel(), p_vals, r_squared, anomaly

    results = Parallel(n_jobs=n_jobs)(
        delayed(compute_best_components)(lat, lon) for lat in range(Y_data.shape[1]) for lon in range(Y_data.shape[2])
    )

    best_n_components = np.zeros((Y_data.shape[1], Y_data.shape[2]), dtype=int)
    for lat, lon, n_components in results:
        if not np.isnan(n_components):
            best_n_components[lat, lon] = n_components

    results = Parallel(n_jobs=n_jobs)(
        delayed(compute_plsr)(lat, lon, best_n_components[lat, lon])
        for lat in range(Y_data.shape[1])
        for lon in range(Y_data.shape[2])
    )

    coef_values = np.zeros((X_data.shape[1], Y_data.shape[1], Y_data.shape[2]))
    intercept_values = np.zeros((X_data.shape[1], Y_data.shape[1], Y_data.shape[2]))
    p_values = np.zeros((X_data.shape[1], Y_data.shape[1], Y_data.shape[2]))
    r_squared_values = np.zeros((Y_data.shape[1], Y_data.shape[2]))
    anomaly = np.zeros((X_data.shape[1], Y_data.shape[1], Y_data.shape[2]))

    for lat, lon, coef, intercept, p_vals, r_squared, anom in results:
        coef_values[:, lat, lon] = coef
        intercept_values[:, lat, lon] = intercept
        p_values[:, lat, lon] = p_vals
        r_squared_values[lat, lon] = r_squared
        anomaly[:, lat, lon] = anom
    ds = xr.Dataset(
        data_vars={
            "best_n_components": (["lat", "lon"], best_n_components),
            "coefficients": (["variable", "lat", "lon"], coef_values),
            "intercepts": (["variable", "lat", "lon"], intercept_values),
            "p_values": (["variable", "lat", "lon"], p_values),
            "r_squared": (["lat", "lon"], r_squared_values),
            "anomaly": (["variable", "lat", "lon"], anomaly),
        },
        coords={"lat": Y_aligned.lat, "lon": Y_aligned.lon, "variable": [f"x{i + 1}" for i in range(len(X_vars))]},
    )

    ds["best_n_components"].attrs["long_name"] = "Best number of components"
    ds["coefficients"].attrs["long_name"] = "PLSR coefficients"
    ds["intercepts"].attrs["long_name"] = "PLSR intercepts"
    ds["p_values"].attrs["long_name"] = "P-values"
    ds["r_squared"].attrs["long_name"] = "R-squared"
    ds["anomaly"].attrs["long_name"] = "Anomaly (coefficients rescaled by Y_std / X_std)"

    return ds
