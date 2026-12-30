"""Tests for core statistics helper edge cases."""

import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.core.statistics import statistics_calculate
from openbench.core.statistics.Mod_Statistics import StatisticsProcessing
from openbench.core.statistics.stat_anova import stat_anova


def make_da(values):
    times = pd.date_range("2000-01-01", periods=len(values), freq="D")
    return xr.DataArray(values, coords={"time": times}, dims=["time"], name="var")


def test_stat_resample_returns_reduced_dataarray():
    stats = statistics_calculate({})
    data = make_da([1.0, 3.0, 5.0, 7.0])

    result = stats.stat_resample(data, "2D")

    assert isinstance(result, xr.DataArray)
    assert result.sizes["time"] == 2
    np.testing.assert_allclose(result.values, [2.0, 6.0])


@pytest.mark.parametrize("as_array", [False, True])
def test_stat_sum_distinguishes_missing_from_zero(as_array):
    data = xr.DataArray([[np.nan, 0, 2], [np.nan, 0, np.nan]], dims=("time", "cell"), name="rain")
    result = statistics_calculate({}).stat_sum(data if as_array else data.to_dataset())
    np.testing.assert_allclose(result if as_array else result.rain, [np.nan, 0, 2])


def test_statistics_fallback_uses_exact_target_centres(tmp_path, monkeypatch):
    general = dict(min_lon=0, max_lon=1.4, min_lat=0, max_lat=1.4, compare_grid_res=0.5, compare_tim_res="Day")
    processor = StatisticsProcessing({"general": general}, {"general": {}}, tmp_path)
    data = xr.DataArray(
        np.arange(18.0).reshape(2, 3, 3),
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2001", periods=2), "lat": [0.25, 0.75, 1.25], "lon": [0.25, 0.75, 1.25]},
        name="rain",
    )

    def unavailable(*args):
        raise ImportError("optional backend unavailable")

    monkeypatch.setattr(processor, "remap_xesmf", unavailable)
    monkeypatch.setattr(processor, "remap_cdo", unavailable)
    (result,) = processor.remap_data([data])
    xr.testing.assert_allclose(result, data)


def test_stat_rolling_returns_window_mean_dataarray():
    stats = statistics_calculate({})
    data = make_da([1.0, 3.0, 5.0])

    result = stats.stat_rolling(data, 2)

    assert isinstance(result, xr.DataArray)
    np.testing.assert_allclose(result.values, [np.nan, 2.0, 4.0])


def test_functional_response_zero_mean_dependent_series_returns_nan():
    stats = statistics_calculate({"stats_nml": {"Functional_Response": {"nbins": 2}}})
    v = make_da([-1.0, 1.0, -1.0, 1.0])
    u = make_da([0.0, 1.0, 2.0, 3.0])

    result = stats.stat_functional_response(v, u)

    assert np.isnan(float(result["functional_response_score"]))


def test_correlation_and_covariance_reject_multi_variable_datasets():
    """Dataset inputs are only unambiguous when they contain exactly one variable."""
    stats = statistics_calculate({})
    data = xr.Dataset({"a": make_da([1.0, 2.0, 3.0]), "b": make_da([3.0, 2.0, 1.0])})

    for method_name in ["stat_correlation", "stat_covariance"]:
        method = getattr(stats, method_name)
        try:
            method(data, data)
        except ValueError as exc:
            assert "exactly one data variable" in str(exc)
        else:
            raise AssertionError(f"{method_name} accepted an ambiguous multi-variable Dataset")


def test_covariance_accepts_single_variable_datasets_like_correlation():
    """Correlation/covariance should share the same single-variable Dataset contract."""
    stats = statistics_calculate({})
    data1 = make_da([1.0, 2.0, 3.0]).to_dataset()
    data2 = make_da([2.0, 4.0, 6.0]).to_dataset()

    result = stats.stat_covariance(data1, data2)

    assert result.name == "Covariance"
    assert abs(float(result) - 2.0) < 1e-10


def test_false_discovery_rate_handles_lazy_all_false_significance():
    """FDR should not rely on unavailable dask sort or lazy-array truthiness."""
    import dask.array as da

    stats = statistics_calculate({"stats_nml": {"False_Discovery_Rate": {"alpha": 0.05}}})
    times = pd.date_range("2000-01-01", periods=4, freq="D")
    values = da.from_array(np.ones((4, 2)), chunks=(2, 2))
    data1 = xr.DataArray(values, coords={"time": times, "x": [0, 1]}, dims=["time", "x"])
    data2 = xr.DataArray(values, coords={"time": times, "x": [0, 1]}, dims=["time", "x"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        result = stats.stat_False_Discovery_Rate(data1, data2)
        result["significant"].any().compute()

    assert result.attrs["FDR_threshold"] == 0.0
    assert not bool(result["significant"].any().compute())
    assert not [warning for warning in caught if issubclass(warning.category, RuntimeWarning)]


def test_false_discovery_rate_welch_p_values_match_scipy_sample_variance():
    """FDR's vectorized Welch test must use ddof=1 sample variances."""
    from scipy import stats as scipy_stats

    stats = statistics_calculate({"stats_nml": {"False_Discovery_Rate": {"alpha": 1.0}}})
    times = pd.date_range("2000-01-01", periods=3, freq="D")
    data1 = xr.DataArray([1.0, 2.0, 3.0], coords={"time": times}, dims=["time"])
    data2 = xr.DataArray([2.0, 3.0, 5.0], coords={"time": times}, dims=["time"])

    result = stats.stat_False_Discovery_Rate(data1, data2)
    expected = scipy_stats.ttest_ind(data1.values, data2.values, equal_var=False).pvalue

    assert abs(float(result["p_values"].isel(combination=0)) - expected) < 1e-12


def test_unsupported_statistics_method_fails_before_clearing_output(tmp_path):
    processor = StatisticsProcessing({"general": {"compare_grid_res": 0.5}}, {"general": {}}, str(tmp_path))
    previous = tmp_path / "Basic" / "previous.nc"
    previous.parent.mkdir()
    previous.write_bytes(b"previous")
    with pytest.raises(ValueError, match="Basic"):
        processor.scenarios_Basic_analysis("Basic", {}, {})
    assert previous.read_bytes() == b"previous"
    with pytest.raises(ValueError, match="MissingMethod"):
        processor.run_analysis("Runoff", ["Runoff"], "MissingMethod")


def test_false_discovery_rate_dispatcher_runs_registered_method(tmp_path, monkeypatch):
    main = {
        "general": {
            "compare_grid_res": 0.5,
            "compare_tim_res": "Day",
            "min_lon": 0,
            "max_lon": 1,
            "min_lat": 0,
            "max_lat": 1,
        }
    }
    stats_nml = {
        "general": {"False_Discovery_Rate_data_source": "Runoff"},
        "False_Discovery_Rate": {"Runoff1_dir": "", "Runoff2_dir": ""},
    }
    processor = StatisticsProcessing(main, stats_nml, str(tmp_path), num_cores=1)
    calls = []

    def fake_run_analysis(source, sources, statistic_method):
        calls.append((source, sources, statistic_method))
        return str(tmp_path / "fdr.nc")

    monkeypatch.setattr(processor, "run_analysis", fake_run_analysis)

    processor.scenarios_False_Discovery_Rate_analysis("False_Discovery_Rate", stats_nml["False_Discovery_Rate"], {})

    assert calls == [("Runoff", ["Runoff1", "Runoff2"], "False_Discovery_Rate")]
    assert hasattr(processor, "stat_false_discovery_rate")


def test_autocorrelation_uses_xarray_correlation_not_missing_pandas_api():
    stats = statistics_calculate({})
    data = make_da([1.0, 2.0, 3.0, 4.0])

    result = stats.stat_autocorrelation(data)

    assert result.name == "Autocorrelation"
    assert abs(float(result) - 1.0) < 1e-12


def test_standard_deviation_uses_sample_ddof_like_smpi():
    stats = statistics_calculate({})
    data = make_da([1.0, 2.0])

    assert abs(float(stats.stat_standard_deviation(data)) - np.sqrt(0.5)) < 1e-12


def test_mann_kendall_short_series_with_ties_uses_supported_p_value_method():
    stats = statistics_calculate({"stats_nml": {"Mann_Kendall_Trend_Test": {"significance_level": 0.05}}})

    result = stats.stat_mann_kendall_trend_test(make_da([1.0, 1.0, 2.0, 3.0, 4.0]))

    assert np.isfinite(float(result["tau"]))
    assert np.isfinite(float(result["p_value"]))


class _AnovaSelf:
    stats_nml = {"ANOVA": {"n_jobs": 1, "analysis_type": "oneway"}}


def _anova_cube(values):
    arr = np.asarray(values, dtype=float).reshape(len(values), 1, 1)
    return xr.DataArray(
        arr,
        coords={"time": np.arange(len(values)), "lat": [0.0], "lon": [0.0]},
        dims=("time", "lat", "lon"),
    )


def test_oneway_anova_nan_cell_returns_nan_dataset_instead_of_index_error():
    y = _anova_cube([1, 2, 3, 4, 5, 6, 7, 8])
    x_partial = _anova_cube([1, 2, np.nan, 4, 5, 6, 7, 8])
    partial_result = stat_anova(_AnovaSelf(), y, x_partial)
    assert np.isfinite(partial_result["F_statistic"].values[0, 0])
    assert np.isfinite(partial_result["raw_p_value"].values[0, 0])
    assert np.isfinite(partial_result["p_value"].values[0, 0])

    x_all_nan = _anova_cube([np.nan] * 8)
    result = stat_anova(_AnovaSelf(), y, x_all_nan)
    assert np.isnan(result["F_statistic"].values[0, 0])
    assert np.isnan(result["raw_p_value"].values[0, 0])
    assert np.isnan(result["p_value"].values[0, 0])

    x_too_few = _anova_cube([1, 2, 3, np.nan, np.nan, np.nan, np.nan, np.nan])
    few_result = stat_anova(_AnovaSelf(), y, x_too_few)
    assert np.isnan(few_result["F_statistic"].values[0, 0])
    assert np.isnan(few_result["raw_p_value"].values[0, 0])
    assert np.isnan(few_result["p_value"].values[0, 0])


def test_oneway_anova_all_negative_predictor_is_not_treated_as_empty():
    y = _anova_cube([1, 2, 3, 4, 5, 6, 7, 8])
    x = _anova_cube([-1, -2, -3, -4, -5, -6, -7, -8])

    result = stat_anova(_AnovaSelf(), y, x)

    assert np.isfinite(result["F_statistic"].values[0, 0])
    assert np.isfinite(result["raw_p_value"].values[0, 0])
    assert np.isfinite(result["p_value"].values[0, 0])


def test_anova_respects_requested_parallelism_and_effective_cpu_limit(monkeypatch):
    import importlib

    stat_anova_module = importlib.import_module("openbench.core.statistics.stat_anova")

    captured_n_jobs = []

    class FakeParallel:
        def __init__(self, n_jobs):
            captured_n_jobs.append(n_jobs)

        def __call__(self, tasks):
            results = []
            for func, args, kwargs in tasks:
                results.append(func(*args, **kwargs))
            return results

    class AnovaSelf:
        stats_nml = {"ANOVA": {"n_jobs": 16, "analysis_type": "oneway"}}

    monkeypatch.setattr(stat_anova_module.os, "cpu_count", lambda: 32)
    monkeypatch.setattr(stat_anova_module, "Parallel", FakeParallel)

    y = _anova_cube([1, 2, 3, 4, 5, 6, 7, 8])
    x = _anova_cube([-1, -2, -3, -4, -5, -6, -7, -8])

    stat_anova(AnovaSelf(), y, x)

    assert captured_n_jobs == [min(16, stat_anova_module.effective_cpu_count(32))]


def test_statistics_processing_freq_map_uses_non_deprecated_pandas_aliases():
    assert StatisticsProcessing.freq_map["hour"] == "h"
    assert StatisticsProcessing.freq_map["h"] == "h"
    assert StatisticsProcessing.freq_map["year"] == "YE"
    assert StatisticsProcessing.freq_map["y"] == "YE"


@pytest.mark.parametrize("offset", [1e-15, 0.05])
def test_statistics_cdo_only_snaps_roundoff_near_zero(tmp_path, monkeypatch, offset):
    import subprocess

    general = dict(min_lon=-0.5, max_lon=1.5, min_lat=-0.5, max_lat=1.5, compare_grid_res=1)
    proc = StatisticsProcessing({"general": general}, {"general": {}}, tmp_path)
    target = proc.create_target_grid()
    data = (target.lat + target.lon).rename("rain")

    def cdo(command, **kwargs):
        result = data.assign_coords(lon=[offset, 1.0])
        result.lon.attrs["units"] = "degrees_east"
        result.to_netcdf(command[-1])

    monkeypatch.setattr(subprocess, "run", cdo)
    if offset == 0.05:
        with pytest.raises(ValueError, match="lon"):
            proc.remap_cdo(data, target)
    else:
        result = proc.remap_cdo(data, target)
        np.testing.assert_array_equal(result.lon, target.lon)
        assert result.lon.attrs["units"] == "degrees_east"


@pytest.mark.parametrize("as_array", [False, True])
def test_statistics_cdo_preserves_fields_and_falls_back_only_on_failure(tmp_path, monkeypatch, caplog, as_array):
    import os
    import subprocess
    import sys

    monkeypatch.setitem(sys.modules, "xesmf", None)
    general = dict(min_lon=0, max_lon=2, min_lat=0, max_lat=2, compare_grid_res=1, compare_tim_res="Day")
    processor = StatisticsProcessing({"general": general}, {"general": {}}, str(tmp_path))
    grid = processor.create_target_grid()
    data = grid.assign_coords(time=pd.date_range("2000-01-01", periods=2))
    data["rain"] = (("time", "lat", "lon"), np.arange(8.0).reshape(2, 2, 2))
    data["rain"].attrs["units"] = "hours"
    if as_array:
        data = data.rain
        data.lat.attrs["standard_name"] = "grid_latitude"
        data.lon.attrs["units"] = "degree_east"
        monkeypatch.setenv("REMAP_AREA_MIN", "0.5")
    else:
        data["temp"] = data.rain + 10
        monkeypatch.delenv("REMAP_AREA_MIN", raising=False)

    original = data.copy(deep=True)
    thresholds = []

    def cdo(cmd, *, check, env=None, capture_output=False, text=False):
        assert cmd[0] == "cdo" and check
        thresholds.append((env or os.environ).get("REMAP_AREA_MIN"))
        with xr.open_dataset(cmd[-2], decode_timedelta=False) as source:
            assert source.lat.attrs["standard_name"] == ("grid_latitude" if as_array else "latitude")
            assert source.lat.attrs["units"] == "degrees_north"
            assert source.lon.attrs["standard_name"] == "longitude"
            assert source.lon.attrs["units"] == ("degree_east" if as_array else "degrees_east")
            assert capture_output and text
            result = source.load() + 10
            result.rain.attrs["units"] = "hours"
            result["time_bnds"] = (("time", "bnds"), np.array([[0, 1], [1, 2]]))
            result.time.attrs["bounds"] = "time_bnds"
            result.to_netcdf(cmd[-1])

    monkeypatch.setattr(subprocess, "run", cdo)
    (remapped,) = processor.remap_data([data])
    xr.testing.assert_identical(data, original)
    xr.testing.assert_allclose(remapped, data + 10)
    assert (remapped if as_array else remapped.rain).dtype == np.float32
    assert thresholds == ["0.5" if as_array else "0.999999"]
    assert os.getenv("REMAP_AREA_MIN") == ("0.5" if as_array else None)

    def unavailable(cmd, **kwargs):
        if as_array:
            raise subprocess.CalledProcessError(
                1, cmd, stderr="unrelated message\ncdo remapcon: No remappable grid found!\n"
            )
        raise FileNotFoundError("cdo")

    monkeypatch.setattr(subprocess, "run", unavailable)
    (fallback,) = processor.remap_data([data])
    xr.testing.assert_allclose(fallback, data)
    if as_array:
        assert "remap_cdo failed: cdo remapcon: No remappable grid found!" in caplog.text
        assert "unrelated message" not in caplog.text
