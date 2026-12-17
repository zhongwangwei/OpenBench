"""Regression oracles for pairwise valid, calendar-aware metric reductions."""

import numpy as np
import pytest
import xarray as xr
from scipy import stats

from openbench.core.metrics import metrics
from openbench.core.statistics.stat_mann_kendall_trend_test import stat_mann_kendall_trend_test


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_constant_dr_does_not_promote_roundoff_to_variation(dtype):
    obs = xr.DataArray(np.full((120, 2, 2), 287.3, dtype=dtype), dims=("time", "lat", "lon"))
    assert np.isnan(metrics().dr(obs + 1, obs)).all()


@pytest.mark.parametrize("calendar", ["noleap", "360_day", "all_leap"])
@pytest.mark.parametrize("start_month", [1, 10])
def test_grid_annual_peak_matches_station_water_years(calendar, start_month):
    time = xr.date_range("2000-01-01", periods=24, freq="MS", calendar=calendar, use_cftime=True)
    obs = xr.DataArray(np.arange(48, dtype=float).reshape(24, 2), dims=("time", "station"), coords={"time": time})
    sim = 2 * obs
    sim[11, 1] = 100
    sim[15, 0] = np.nan
    obs[21:, 1] = 0
    m = metrics()
    expected = [m.APFB(sim[:, i], obs[:, i], start_month) for i in range(2)]
    for data in (sim, sim.chunk({"time": 8, "station": 1})):
        result = m.APFB(data, obs, start_month)
        np.testing.assert_allclose(result, expected)


def _reference(s, o):
    valid = np.isfinite(s) & np.isfinite(o)
    s, o = s[valid], o[valid]
    rho = stats.spearmanr(s, o)[0]
    regression = stats.linregress(o, s)
    slope = abs(regression.slope)
    alpha = 0.5 * np.abs(np.sort(s) / s.sum() - np.sort(o) / o.sum()).sum()
    qs, qo = (np.diff(np.log(np.quantile(x, [0.33, 0.66])))[0] for x in (s, o))
    phase_index = np.argmax(abs(np.fft.rfft(o)[2:])) + 2
    angles = [np.angle(np.fft.rfft(x)[phase_index]) for x in (s, o)]
    phase = (angles[0] - angles[1] + np.pi) % (2 * np.pi) - np.pi
    bins = np.linspace(min(s.min(), o.min()), max(s.max(), o.max()), 11)
    common = [np.histogram(x, bins=bins)[0] for x in (s, o)]
    own = [np.histogram(x, bins=np.linspace(x.min(), x.max(), 11))[0] for x in (s, o)]
    entropy = max(abs(stats.entropy(a) - stats.entropy(b)) for a, b in (common, own))
    return {
        "rSpearman": rho,
        "br2": regression.rvalue**2 * (slope if slope <= 1 else 1 / slope),
        "KGEnp": 1 - np.sqrt((rho - 1) ** 2 + alpha**2 + (s.mean() / o.mean() - 1) ** 2),
        "pbiasfdc": 100 * (qs - qo) / qo,
        "MFM_omega": np.exp(-np.mean(abs(s - o)) / abs(o.mean())) * np.cos(phase / 4),
        "MFM_varphi": np.exp(-entropy),
        "MFM_eta": np.minimum(*common).sum() / len(s),
    }


@pytest.mark.parametrize("lazy", [False, True])
def test_block_metrics_match_independent_pointwise_formulas(lazy):
    rng = np.random.default_rng(143)
    s, o = rng.integers(1, 26, (2, 3, 27, 4)).astype(float)
    s[1, 0:3, :] = np.nan
    o[1, 2:5, 2] = np.inf
    o[2, :, 3] = np.nan
    expected = {(i, j): _reference(s[i, :, j], o[i, :, j]) for i, j in np.ndindex(3, 4) if (i, j) != (2, 3)}
    sim, obs = [xr.DataArray(x, dims=("lat", "time", "lon")) for x in (s, o)]
    if lazy:
        sim, obs = [x.chunk({"lon": 2, "time": 7}) for x in (sim, obs)]
    for name in expected[0, 0]:
        actual = getattr(metrics(), name)(sim, obs)
        assert actual.dims == ("lat", "lon")
        assert (actual.chunks is not None) is lazy
        values = actual.values
        assert np.isnan(values[2, 3])
        for cell, result in expected.items():
            assert values[cell] == pytest.approx(result[name], abs=1e-12)


@pytest.mark.parametrize("lazy", [False, True])
def test_rank_metrics_use_average_ranks_only_on_shared_finite_pairs(lazy):
    obs = xr.DataArray([[1, 1, 2, 4, 4, np.inf, 12], [4, 4, 2, np.nan, 6, 1, 7]], dims=("site", "time"))
    sim = xr.DataArray([[6, 3, 4, 4, 2, 8, np.nan], [2, 2, 5, 7, 5, 9, np.inf]], dims=obs.dims)
    if lazy:
        obs, sim = obs.chunk({"time": 3}), sim.chunk({"time": 4})
    # Average ranks for tied values after dropping gaps from both inputs.
    obs_ranks = [[1.5, 1.5, 3, 4.5, 4.5], [3.5, 3.5, 2, 5, 1]]
    sim_ranks = [[5, 2, 3.5, 3.5, 1], [1.5, 1.5, 3.5, 3.5, 5]]
    expected = [np.corrcoef(x, y)[0, 1] for x, y in zip(obs_ranks, sim_ranks)]
    metric = metrics()
    np.testing.assert_allclose(metric.rSpearman(sim, obs), expected, atol=1e-12)
    for site in range(2):
        oracle = _reference(sim.values[site], obs.values[site])
        assert metric.KGEnp(sim, obs).values[site] == pytest.approx(oracle["KGEnp"], abs=1e-12)


def test_rank_metrics_do_not_copy_aligned_grids_before_tiling(monkeypatch):
    from openbench.core import _metric_blocks as blocks

    s = xr.DataArray([[1.0, 2, np.nan, 3], [4, 3, 1, 2]], dims=("site", "time"))
    o = xr.DataArray([[3.0, 2, 4, 1], [1, 2, np.inf, 3]], dims=s.dims)
    original = blocks.paired_blocks

    def track(sim, obs, *args, **kwargs):
        assert np.shares_memory(sim.values, s.values)
        assert np.shares_memory(obs.values, o.values)
        return original(sim, obs, *args, **kwargs)

    monkeypatch.setattr(blocks, "paired_blocks", track)
    metric = metrics()
    np.testing.assert_allclose(metric.rSpearman(s, o), [-1.0, -1.0])
    assert np.isfinite(metric.KGEnp(s, o)).all()
    assert s.values.flags.writeable and o.values.flags.writeable


@pytest.mark.parametrize("chunk_obs", [False, True])
def test_rank_metrics_align_dates_and_grid_chunks(chunk_obs):
    s = xr.DataArray(np.arange(40.0).reshape(8, 5), dims=("time", "site"), coords={"time": np.arange(8)})
    o = (50 - s).assign_coords(time=np.arange(1, 9))
    metric = metrics()
    for name in ("rSpearman", "KGEnp"):
        fn = getattr(metric, name)
        expected = fn(s[1:], o[:-1])
        got = fn(s.chunk({"time": 3, "site": 2}), o.chunk({"site": 3}) if chunk_obs else o)
        assert got.chunks is not None
        xr.testing.assert_allclose(got.compute(), expected)


@pytest.mark.parametrize("n", [33, 513])
def test_kendall_with_gaps_and_ties(n):
    from types import SimpleNamespace

    data = np.random.default_rng(218).integers(0, 20, (n, 5)).astype(float)
    data[::7, 1] = np.nan
    data[:, 2] = 1
    data[:3, 3] = np.inf
    data[2:, 4] = np.nan
    context = SimpleNamespace(stats_nml={"Mann_Kendall_Trend_Test": {"significance_level": 0.05}})
    result = stat_mann_kendall_trend_test(
        context, xr.DataArray(data, dims=("time", "site")).chunk({"time": 15})
    ).compute()
    for i, x in enumerate(data.T):
        mask = np.isfinite(x)
        if mask.sum() < 4:
            assert np.isnan(result.tau[i])
            continue
        t = np.flatnonzero(mask)
        a, b = np.triu_indices(len(t), 1)
        diff = x[t[b]] - x[t[a]]
        assert result.s_statistic[i] == np.sign(diff).sum()
        np.testing.assert_allclose(result.tau[i], stats.kendalltau(t, x[mask])[0], atol=1e-14)
        np.testing.assert_allclose(result.sen_slope[i], np.median(diff / (t[b] - t[a])))


def test_cftime_water_years_custom_transform_and_dry_period():
    time = xr.date_range("2000-09-01", periods=14, freq="MS", calendar="360_day", use_cftime=True)
    obs = xr.DataArray(np.ones((14, 1)), dims=("time", "site"), coords={"time": time})
    obs[-1] = 0
    sim = obs * 2
    sim[5] = np.nan
    result = metrics().APFB(sim.chunk({"time": 3}), obs, start_month=10, out_per_year=True, fun=np.square)
    np.testing.assert_allclose(result["APFB_value"], [3])
    annual = result["APFB_per_year"]
    np.testing.assert_array_equal(annual.year, [2000, 2001, 2002])
    np.testing.assert_allclose(annual.squeeze(), [3, 3, np.nan])


def test_apfb_retains_parseable_string_time_labels():
    times = ["2001-01-01", "2001-06-01", "2002-01-01"]
    obs = xr.DataArray([[1.0], [2.0], [4.0]], dims=("time", "cell"), coords={"time": times})
    np.testing.assert_allclose(metrics().APFB(obs * 2, obs), [1.0])


@pytest.mark.parametrize("lazy", [False, True])
def test_nearly_constant_dr_uses_accurate_center(lazy):
    first = np.float32(287.3)
    obs = np.full((360, 2, 2), first, dtype=np.float32)
    obs[1::2] = np.nextafter(first, np.float32(np.inf))
    sim = obs + np.float32(0.001)
    expected = np.spacing(first) / np.float64(sim[0, 0, 0] - first) - 1
    a, b = [xr.DataArray(x, dims=("time", "lat", "lon")) for x in (sim, obs)]
    if lazy:
        a, b = a.chunk({"time": 120}), b.chunk({"time": 120})
    np.testing.assert_allclose(metrics().dr(a, b), expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("name", ["br2", "rSpearman", "KGEnp"])
def test_block_correlation_degenerate_pairs(name):
    a = xr.DataArray([[1.0, 2.0, 3.0], [2.0, 2.0, 2.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dims=("site", "time"))
    b = xr.DataArray([[2.0, 2.0, 2.0], [1.0, 2.0, 3.0], [np.nan, 2.0, np.nan], [3.0, 2.0, 1.0]], dims=("site", "time"))
    result = getattr(metrics(), name)(a, b)
    np.testing.assert_allclose(result, [np.nan, np.nan, np.nan, 1.0 if name == "br2" else -1.0])


@pytest.mark.parametrize("limit", [0, 45])
def test_kendall_integer_order_above_float_precision(limit):
    from types import SimpleNamespace

    context = SimpleNamespace(
        stats_nml={"Mann_Kendall_Trend_Test": {"significance_level": 0.05, "max_sen_pairs": limit}}
    )
    result = stat_mann_kendall_trend_test(context, xr.DataArray(2**58 + np.arange(10, dtype=np.int64), dims="time"))
    assert result.s_statistic == 45
    assert float(result.tau) == pytest.approx(1)
    if limit:
        assert result.sen_slope == 1
