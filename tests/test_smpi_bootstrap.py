"""Regression checks against explicit time resampling and spatial averaging."""

import numpy as np
import pytest
import xarray as xr

from openbench.core._comparison_smpi import _smpi_grid_summary, _smpi_normalized_diff
from openbench.core.metrics import metrics


def _grid():
    # Different time axes in memory, missing observations, and a static cell.
    rng = np.random.default_rng(123)
    obs = rng.uniform(200, 300, (9, 3, 4))
    sim = obs + rng.normal(1, 2, size=obs.shape)
    obs[:, 1, 0] = 287.3
    obs[:, 0, 1] = [1, 1, 1, 1, 1, 1, 1, 1, 2]
    obs[1, 0, 0] = np.nan
    sim[2, 2, 3] = np.nan

    def grid(values):
        return xr.DataArray(values, dims=("time", "lat", "lon"), coords={"lat": [-60, 20, 50]})

    return grid(sim).transpose("lon", "time", "lat"), grid(obs)


def _oracle(s, o, choice, count, weight="none"):
    s = s.transpose(*o.dims).values
    w = np.cos(np.deg2rad(o.lat.values))[:, None] if weight != "none" else np.ones((1, 1))
    o = o.values
    if weight == "mass":
        w = w * np.abs(np.nanmean(o, axis=0))

    def calc(idx):
        sim, obs = s[idx], o[idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            values = (np.nanmean(sim, axis=0) - np.nanmean(obs, axis=0)) ** 2 / np.nanvar(obs, axis=0, ddof=1)
        good = (np.nanmax(obs, axis=0) > np.nanmin(obs, axis=0)) & np.isfinite(values)
        return np.average(values[good], weights=np.broadcast_to(w, good.shape)[good])

    samples = [calc(choice(len(s), size=len(s), replace=True)) for _ in range(count)]
    return [calc(slice(None)), *np.percentile(samples, [5, 95])]


def test_constant_float32_comparison_spread_is_undefined():
    o = xr.DataArray(np.full((120, 4, 4), 287.3, dtype="f4"), dims=("time", "lat", "lon"))
    assert np.isnan(_smpi_normalized_diff(o + 1, o)).all()
    assert np.isnan(_smpi_grid_summary(o + 1, o, weight="none", n_bootstrap=5)[:3]).all()


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_bootstrap_nonfinite_weights_exclude_only_their_own_cells(lazy, invalid, monkeypatch):
    from openbench.core import _smpi_bootstrap as smpi

    monkeypatch.setattr(smpi, "_MAX_ELEMENTS", 32)
    s, o = _grid()
    o.values[:, 1, 0] = np.nan
    w = xr.ones_like(o.isel(time=0, drop=True))
    w.values[1, :2] = invalid  # One missing cell and one otherwise valid cell.

    def sample(weights):
        return np.asarray(smpi.bootstrap_means(s, o, 12, np.random.default_rng(33).choice, weights))

    expected = sample(w.where(np.isfinite(w), 0.0))
    assert np.isfinite(expected).all()
    if lazy:
        s, o, w = s.chunk({"time": 3}), o.chunk({"lat": 1}), w.chunk({"lon": 2})
    np.testing.assert_allclose(sample(w), expected, rtol=1e-12)
    assert np.isnan(sample(xr.full_like(w, invalid))).all()


@pytest.mark.parametrize("weight", ["none", "area", "mass"])
def test_comparison_bootstrap_matches_explicit_draws(weight):
    s, o = _grid()
    rng = np.random.RandomState(5)
    expected = _oracle(s, o, rng.choice, 139, weight)
    state = np.random.get_state()
    try:
        np.random.seed(5)
        actual = _smpi_grid_summary(s, o, weight=weight, n_bootstrap=139)[:3]
        assert np.random.random() == rng.random()
    finally:
        np.random.set_state(state)
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


@pytest.mark.parametrize("lazy", [True, False])
def test_metric_resamples_valid_pairs_without_fancy_time_indexing(lazy, monkeypatch):
    s, o = _grid()
    # Force several spatial tiles and time-draw batches on a tiny test input.
    monkeypatch.setattr("openbench.core._smpi_bootstrap._MAX_ELEMENTS", 72)
    mask = np.isfinite(s) & np.isfinite(o)
    expected = _oracle(s.where(mask), o.where(mask), np.random.default_rng(45).choice, 75)
    if lazy:
        s, o = s.chunk({"time": 3, "lon": 2}), o.chunk({"time": 2, "lat": 2})
    original = xr.DataArray.isel

    def guard(x, *args, **kwargs):
        if isinstance(kwargs.get("time"), np.ndarray):
            pytest.fail("bootstrap copied a resampled time cube")
        return original(x, *args, **kwargs)

    monkeypatch.setattr(xr.DataArray, "isel", guard)
    result = metrics().smpi(s, o, seed=np.random.default_rng(45), n_bootstrap=75)
    np.testing.assert_allclose([float(x) for x in result], expected, rtol=1e-10)


def test_bootstrap_omits_constant_resample_even_when_it_excludes_first_value():
    from openbench.core._smpi_bootstrap import bootstrap_means

    obs = xr.DataArray([1.1, 3.3, 3.3], dims="time")
    draws = iter(([1, 1, 2], [0, 1, 2]))
    result = bootstrap_means(obs + 1, obs, 2, lambda *args, **kwargs: next(draws))
    assert np.isnan(result[0])
    assert result[1] == pytest.approx(1 / np.var(obs.values, ddof=1))


def test_float32_variance_underflow_is_excluded_from_bootstrap_too():
    obs = xr.DataArray(np.array([1e-26, 2e-26, 3e-26], dtype="float32"), dims="time")
    assert np.isnan(metrics().smpi(obs + 1, obs, n_bootstrap=5, seed=17)).all()


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("station", [False, True])
def test_smpi_primary_and_interval_share_centered_float32_moments(lazy, station):
    values = np.full((120, 1), 287.3, dtype="float32")
    values[::2] = np.nextafter(values[0], np.float32(300))
    if station:
        values[:2] = np.nan
    obs = xr.DataArray(values, dims=("time", "cell"))
    if station:
        obs = obs.isel(cell=0, drop=True)
    if lazy:
        obs = obs.chunk({"time": 17})
    expected = 1.0 / np.nanvar(values.astype("float64"), ddof=1)
    sim = obs + 1
    main, lower, upper = metrics().smpi(sim, obs, seed=42)
    comparison = _smpi_normalized_diff(sim, obs)
    np.testing.assert_allclose(float(main), expected, rtol=1e-12)
    np.testing.assert_allclose(comparison, expected, rtol=1e-12)
    rng = np.random.default_rng(42)
    draws = rng.choice(120, size=(100, 120), replace=True)
    reference = 1.0 / np.nanvar(values.astype("float64")[draws], axis=1, ddof=1)
    np.testing.assert_allclose([float(lower), float(upper)], np.percentile(reference, [5, 95]), rtol=1e-12)


def test_noncontiguous_large_tiles_are_not_flattened_before_slicing(monkeypatch):
    from openbench.core import _smpi_bootstrap as smpi

    s, o = _grid()
    monkeypatch.setattr(smpi, "_MAX_ELEMENTS", 72)
    inputs = []

    class NonContiguous(np.ndarray):
        def reshape(self, *args, **kwargs):
            if self.size > 72 and not self.flags.c_contiguous:
                pytest.fail("cannot flatten the whole non-contiguous input")
            return super().reshape(*args, **kwargs)

    for field in (s, o):
        inputs.append(field.copy(data=field.data.view(NonContiguous)))
    draws = np.random.default_rng(44)
    expected = _oracle(s, o, draws.choice, 10)
    results = smpi.bootstrap_means(*inputs, 10, np.random.default_rng(44).choice)
    np.testing.assert_allclose(np.percentile(results, [5, 95]), expected[1:], rtol=1e-10)


def test_bootstrap_weights_renormalize_when_only_tiny_weight_has_data():
    from openbench.core._smpi_bootstrap import bootstrap_means

    o = xr.DataArray([[0, np.nan], [2, np.nan], [np.nan, 1], [np.nan, 2]], dims=("time", "site"))
    weights = xr.DataArray([1e-100, 1.0], dims="site")
    draws = iter(([0, 1, 0, 1], [2, 2, 2, 2], [2, 2, 3, 3]))
    result = bootstrap_means(o + 1, o, 3, lambda *args, **kwargs: next(draws), weights)
    np.testing.assert_allclose(result, [0.75, np.nan, 3.0])
