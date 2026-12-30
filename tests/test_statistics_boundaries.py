"""Regression cases for statistical input, evaluation and plotted values."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.core.evaluation import _load_climatology_for_acc
from openbench.core.metrics import metrics
from openbench.core.statistics.Mod_Statistics import StatisticsProcessing
from openbench.visualization import (
    Fig_ANOVA,
    Fig_Basic_Plot,
    Fig_Forecast_Verification,
    Fig_Hellinger_Distance,
    Fig_Partial_Least_Squares_Regression,
    Fig_Three_Cornered_Hat,
)


@pytest.fixture
def grid():
    return xr.DataArray(
        [[1.0, 2.0], [3.0, 4.0]], dims=("lat", "lon"), coords={"lat": [0.5, 1.5], "lon": [0.5, 1.5]}, name="q"
    )


@pytest.fixture
def processor(tmp_path):
    return StatisticsProcessing({"general": {"compare_grid_res": 1}}, {"general": {}}, str(tmp_path), 1)


@pytest.mark.parametrize("indexed", [False, True])
def test_acc_uses_geographic_coordinates_on_existing_dims(tmp_path, grid, indexed):
    path = tmp_path / "clim.nc"
    if indexed:
        grid = grid.assign_coords(lat=[0, 1], lon=[1, 2])
    coords = {"latitude": ("lat", grid.lat.values[::-1]), "longitude": ("lon", grid.lon.values[::-1])}
    if indexed:
        coords.update(grid.coords)
    xr.DataArray(grid.values[::-1, ::-1], dims=grid.dims, coords=coords, name="q").to_netcdf(path)
    target = grid.expand_dims(time=pd.date_range("2001-01-01", periods=5))
    aligned = _load_climatology_for_acc(path, target, "q")
    xr.testing.assert_equal(aligned, grid)
    np.testing.assert_allclose(metrics().ACC(target + 1, target - 0.5, aligned), -1.0)


def test_acc_deduplicates_lat_before_interpolation(tmp_path, grid):
    path = tmp_path / "clim.nc"
    grid.isel(lat=[0, 0, 1]).to_netcdf(path)
    target = grid.assign_coords(lat=[0.75, 1.25])
    aligned = _load_climatology_for_acc(path, target, "q")
    xr.testing.assert_allclose(aligned, grid.interp(lat=target.lat))


@pytest.mark.parametrize("curved", [False, True])
def test_acc_only_collapses_separable_2d_coordinates(tmp_path, grid, curved):
    path = tmp_path / "clim.nc"
    lon, lat = np.meshgrid(grid.lon, grid.lat)
    if curved:
        lon[1] += 0.1
    xr.DataArray(
        grid.values, dims=("y", "x"), coords={"lat": (("y", "x"), lat), "lon": (("y", "x"), lon)}, name="q"
    ).to_netcdf(path)
    if curved:
        with pytest.raises(ValueError, match="curvilinear"):
            _load_climatology_for_acc(path, grid, "q")
    else:
        xr.testing.assert_equal(_load_climatology_for_acc(path, grid, "q"), grid)


def test_acc_twelve_days_are_not_months(tmp_path, grid):
    path = tmp_path / "clim.nc"
    target = grid.expand_dims(time=pd.date_range("2001-01-01", periods=12))
    target.to_netcdf(path)
    xr.testing.assert_equal(_load_climatology_for_acc(path, target, "q"), target)


def test_mfm_phase_requires_a_signal_in_both_series():
    metric = metrics()
    constant = xr.DataArray(np.full(5, 0.3), dims="time")
    signal = xr.DataArray([1.0, 2.0, 1.0, 2.0, 1.0], dims="time")
    for sim, obs in [(constant + 0.01, constant), (signal, constant), (constant, signal)]:
        xr.testing.assert_allclose(metric.MFM_omega(sim, obs), metric.MFM_omega(sim, obs, phase=False))


def test_fdr_unwraps_each_unambiguous_field(processor):
    a = xr.DataArray(np.arange(12.0).reshape(6, 2), dims=("time", "lat"), name="q")
    b = (a + 1).rename("r")
    expected = processor.stat_False_Discovery_Rate(a, b)
    xr.testing.assert_equal(processor.stat_False_Discovery_Rate(a.to_dataset(), b.to_dataset()), expected)
    with pytest.raises(ValueError, match="one data variable"):
        processor.stat_False_Discovery_Rate(xr.merge([a, b]), b)


def test_statistics_frequency_preserves_multiplier(processor):
    for raw, expected in [("3month", "3ME"), ("6hr", "6h"), ("1day", "1D"), ("12H", "12h"), ("Day", "1D")]:
        assert processor.check_time_freq(raw) == expected
    for bad in ("0hr", "2bad", "day!"):
        with pytest.raises(ValueError):
            processor.check_time_freq(bad)


def test_statistics_resaves_loaded_float32_coords(tmp_path, grid, processor):
    path = tmp_path / "input.nc"
    grid.assign_coords(lat=grid.lat.astype("float32"), lon=grid.lon.astype("float32")).to_netcdf(path)
    processor.setup_output_directories("Mean")
    result = processor.save_result("Mean", xr.load_dataset(path), ["Q"])
    xr.testing.assert_allclose(xr.load_dataset(result).Mean, grid)


@pytest.mark.parametrize("module", [Fig_Three_Cornered_Hat, Fig_Partial_Least_Squares_Regression])
def test_statistics_strips_source_names_before_lookup(processor, monkeypatch, module):
    method = module.__name__.split("Fig_")[-1]
    processor.general_config[f"{method}_data_source"] = "A, B"
    seen = []
    monkeypatch.setattr(processor, "run_analysis", lambda source, *_: seen.append(source))
    monkeypatch.setattr(module, f"make_{method}", lambda *args: seen.append(args[2][0]))
    getattr(processor, f"scenarios_{method}_analysis")(method, {"A_nX": 3, "B_nX": 3}, {})
    assert seen == ["A", "A", "B", "B"]


def test_twoway_anova_maps_factors_and_skips_undefined_residual_p(tmp_path, grid, monkeypatch):
    path = tmp_path / "anova.nc"
    fields = xr.concat([grid, grid + 2], dim="factors").transpose("lat", "lon", "factors")
    xr.Dataset({"sum_sq": fields, "p_value": fields.where(fields.factors == 0) / 5}).to_netcdf(path)
    seen = {}
    monkeypatch.setattr(Fig_ANOVA, "map", lambda *args: seen.update({args[6]: args[5]}))
    Fig_ANOVA.make_ANOVA(path, "ANOVA", ["q"], {}, {}, {})
    assert len(seen) == 3
    assert sum("sum_sq" in title for title in seen) == 2
    assert all(field.dims == grid.dims and np.isfinite(field).all() for field in seen.values())


def test_plsr_skips_empty_maps_and_uses_nondegenerate_bounds(tmp_path, grid, monkeypatch):
    path = tmp_path / "pls.nc"
    fields = xr.concat([grid * np.nan, grid * 0 + 4], dim="variable")
    fields.rename("coefficients").to_netcdf(path)
    seen = []
    module = Fig_Partial_Least_Squares_Regression
    monkeypatch.setattr(module, "map", lambda *args: seen.append((args[6], args[8].copy())))
    module.make_Partial_Least_Squares_Regression(path, "PLS", ["q"], {}, {"q_nX": "2"}, {})
    assert len(seen) == 1 and seen[0][0] == "coefficients_X2"
    assert seen[0][1]["vmin"] < 4 < seen[0][1]["vmax"]


@pytest.mark.parametrize("labels", [["a", "b"], [1, 2]])
def test_three_cornered_hat_uses_positions(tmp_path, grid, monkeypatch, labels):
    path = tmp_path / "tch.nc"
    fields = xr.concat([grid, grid + 2], dim="variable").assign_coords(variable=labels)
    xr.Dataset({"relative_uncertainty": fields, "uncertainty": fields + 1}).to_netcdf(path)
    seen = []
    monkeypatch.setattr(Fig_Three_Cornered_Hat, "map", lambda *args: seen.append(args[5].values[0, 0]))
    Fig_Three_Cornered_Hat.make_Three_Cornered_Hat(path, "TCH", ["q"], {}, {}, {})
    assert seen == [1, 2, 3, 4]


@pytest.mark.parametrize("method", ["Mean", "Median", "Max", "Min", "Sum", "Hellinger_Distance"])
def test_statistic_map_replaces_netcdf_suffix(tmp_path, grid, monkeypatch, method):
    from openbench.config.adapter import build_fig_nml

    directory = tmp_path / "run.v1"
    directory.mkdir()
    stem = f"{method}_ET_Sim.2_output"
    path = directory / f"{stem}.nc"
    if method == "Hellinger_Distance":
        module, plot, section = Fig_Hellinger_Distance, Fig_Hellinger_Distance.make_Hellinger_Distance, method
        ((grid - 1) / 3).rename("hellinger_distance_score").to_netcdf(path)
    else:
        module, plot, section = Fig_Basic_Plot, Fig_Basic_Plot.make_Basic, "Basic"
        grid.rename(method).to_netcdf(path)
    monkeypatch.setattr(module, "add_map_features", lambda *args, **kwargs: None)
    fmt = "png" if method == "Sum" else "jpg"
    options = dict(build_fig_nml()["Statistic"][section], dpi=40, x_wise=5, y_wise=4, saving_format=fmt)
    original = path.read_bytes()
    plot(path, method, ["Sim.2"], dict(min_lon=0, max_lon=4, min_lat=0, max_lat=4), options)
    assert path.read_bytes() == original
    assert set(directory.iterdir()) == {path, directory / f"{stem}.{fmt}"}


@pytest.mark.parametrize(
    "custom,limits,expected",
    [
        (False, (0.1, 0.9), (0, 1)),
        (True, (0.1, 0.9), (0.1, 0.9)),
        (True, (1, 0), (0, 1)),
        (True, (0.25, 0.25), (-0.25, 0.75)),
    ],
)
def test_hellinger_color_range(tmp_path, grid, monkeypatch, custom, limits, expected):
    from cartopy.mpl.geoaxes import GeoAxes
    from matplotlib import pyplot as plt

    path = tmp_path / "hellinger.nc"
    ((grid - 1) / 3).rename("hellinger_distance_score").to_netcdf(path)
    options = dict(
        extend=None,
        cmap="coolwarm",
        font="DejaVu Sans",
        labelsize=8,
        xtick=8,
        ytick=8,
        x_wise=4,
        y_wise=3,
        show_method="imshow",
        vmin_max_on=custom,
        vmin=limits[0],
        vmax=limits[1],
    )

    class Rendered(Exception):
        pass

    def imshow(ax, data, **kwargs):
        plt.close(ax.figure)
        assert (kwargs["vmin"], kwargs["vmax"]) == expected
        raise Rendered

    monkeypatch.setattr(GeoAxes, "imshow", imshow)
    with pytest.raises(Rendered):
        Fig_Hellinger_Distance.make_Hellinger_Distance(path, "Hellinger_Distance", ["q"], {}, options)


def test_forecast_plots_skip_empty_model(tmp_path, monkeypatch):
    path = tmp_path / "forecast.csv"
    pd.DataFrame(
        dict(
            Model=["good", "empty"],
            Threshold=[1, 1],
            Threshold_Tag=["thr1"] * 2,
            Forecast_Probability=[0.2, np.nan],
            Observed_Frequency=[0.3, np.nan],
            Climatology=[0.2, 0.2],
            Bin_Lower=[0, 0],
            Bin_Upper=[0.5, 0.5],
            Count=[10, np.nan],
            AUC=[0.7, np.nan],
            POFD=[0.2, np.nan],
            POD=[0.6, np.nan],
        )
    ).to_csv(path, index=False)
    module = Fig_Forecast_Verification
    labels = []
    monkeypatch.setattr(
        module, "save_figure", lambda fig, *a, **kw: labels.extend(line.get_label() for line in fig.axes[0].lines)
    )
    assert module.make_scenarios_comparison_Reliability_Diagram(path, "q", "r")
    assert module.make_scenarios_comparison_ROC_Curve(path, "q", "r")
    assert sum(label.startswith("good") for label in labels) == 2
    assert all(not label.startswith("empty") for label in labels)
