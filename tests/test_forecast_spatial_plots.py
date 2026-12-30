"""The forecast conditions and the map layout must survive a redraw."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg

pytest.importorskip("cartopy")

from openbench.visualization import Fig_Basic_Plot as basic
from openbench.visualization.only_drawing import Evaluation_grid_only_drawing


def _renderer(tmp_path, metric, **options):
    path = Path(basic.__file__).parents[1] / "data/fignml/make_geo_plot_index.yaml"
    opt = yaml.safe_load(path.read_text())["general"]
    opt.update(options)
    return SimpleNamespace(
        casedir=str(tmp_path),
        item="Precipitation",
        ref_source="Obs",
        sim_source="Sim",
        ref_varname="p",
        metrics=[metric],
        scores=[],
        fig_nml={"make_geo_plot_index": opt},
        min_lon=80,
        max_lon=120,
        min_lat=20,
        max_lat=60,
    )


def _field(tmp_path, name, suffix="", values=None, **attrs):
    folder = tmp_path / ("scores" if name == "Forecast_Score" else "metrics")
    folder.mkdir(exist_ok=True)
    da = xr.DataArray(
        values if values is not None else [[0.1, 0.4], [0.6, 0.9]],
        coords={"lat": [20, 60], "lon": [80, 120]},
        dims=("lat", "lon"),
        name=name,
        attrs=attrs,
    )
    da.to_netcdf(folder / f"Precipitation_ref_Obs_sim_Sim_{name}{suffix}.nc")


@pytest.fixture
def figures(monkeypatch):
    rendered = {}

    def capture(fig, filename, **kwargs):
        fig.canvas.draw()
        rendered[Path(filename).stem] = fig

    monkeypatch.setattr(basic, "save_figure", capture)
    monkeypatch.setattr(basic, "add_map_features", lambda *a, **k: None)
    return rendered


def test_redraw_uses_saved_conditions_and_only_listed_variants(tmp_path, figures):
    obj = _renderer(tmp_path, "FSS", title="Rain")
    obj.forecast_threshold = [99]
    obj.fss_window = [9]
    variants = ["_thr1p000001_w5", "_thr1p000002_w5"]
    _field(
        tmp_path,
        "FSS",
        forecast_variants=json.dumps(variants),
        forecast_threshold=0.1,
        threshold_units="mm",
        fss_window=3,
    )
    for threshold, suffix in zip([1.000001, 1.000002, 45], [*variants, "_thr45_w5"], strict=True):
        _field(tmp_path, "FSS", suffix, forecast_threshold=threshold, threshold_units="mm", fss_window=5)
    Evaluation_grid_only_drawing(vars(obj), obj.fig_nml).make_Evaluation()
    stem = "Precipitation__ref__Obs__sim__Sim__FSS"
    assert set(figures) == {stem, *(stem + suffix for suffix in variants)}
    for (threshold, window), fig in zip([(0.1, 3), (1.000001, 5), (1.000002, 5)], figures.values(), strict=True):
        title = fig.axes[0].get_title()
        assert "Rain" in title and f"≥ {threshold} mm" in title and f"{window} × {window}" in title


def test_bad_variant_cannot_escape_metric_directory(tmp_path, figures):
    _field(tmp_path, "POD", forecast_variants='["_thr1/../../other"]', forecast_threshold=1)
    with pytest.raises(ValueError, match="forecast_variants"):
        basic.make_plot_index_grid(_renderer(tmp_path, "POD"))


def test_threshold_title_formats_units_without_changing_metadata():
    field = xr.DataArray(attrs={"forecast_threshold": 10, "threshold_units": "mm day-1"})
    assert basic._forecast_title("", field) == "Threshold ≥ 10 mm day⁻¹"
    assert field.attrs["threshold_units"] == "mm day-1"


@pytest.mark.parametrize("global_extent", [False, True])
@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_automatic_colorbar_and_labels_clear_map(tmp_path, figures, global_extent, orientation):
    obj = _renderer(tmp_path, "Spread_Skill_Ratio", colorbar_position=orientation)
    if global_extent:
        obj.min_lon, obj.max_lon, obj.min_lat, obj.max_lat = -180, 180, -90, 90
    _field(tmp_path, "Spread_Skill_Ratio", values=[[1.9, 2.5], [3.1, 3.7]])
    basic.make_plot_index_grid(obj)
    (fig,) = figures.values()
    ax, cb = fig.axes
    renderer = FigureCanvasAgg(fig).get_renderer()
    assert not ax.get_tightbbox(renderer).overlaps(cb.get_tightbbox(renderer))
    boxes = [t.get_window_extent(renderer) for t in ax.get_xticklabels()]
    assert len(boxes) >= 2 and all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:]))
    norm = ax.images[0].norm
    assert norm.vmax >= 3.7 and norm(1) == pytest.approx(0.5)


@pytest.mark.parametrize("metric", ["FSS", "POD", "FAR", "CSI", "Brier_Score", "Forecast_Score"])
def test_unit_interval_forecast_contours(tmp_path, figures, metric):
    _field(tmp_path, metric)
    obj = _renderer(tmp_path, metric, show_method="interpolate")
    if metric == "Forecast_Score":
        obj.metrics, obj.scores = [], [metric]
    basic.make_plot_index_grid(obj)
    (fig,) = figures.values()
    bar = fig.axes[1]._colorbar
    np.testing.assert_allclose(bar.mappable.levels, np.linspace(0, 1, 21))
    np.testing.assert_allclose(bar.get_ticks(), np.linspace(0, 1, 5))


def test_custom_forecast_contour_limits_apply_to_saved_variants(tmp_path, figures):
    _field(tmp_path, "FSS", forecast_variants=json.dumps(["_thr1_w5"]))
    _field(tmp_path, "FSS", "_thr1_w5")
    obj = _renderer(tmp_path, "FSS", show_method="interpolate", vmin_max_on=True, vmin=0.13, vmax=0.87)
    Evaluation_grid_only_drawing(vars(obj), obj.fig_nml).make_Evaluation()
    assert len(figures) == 2
    for fig in figures.values():
        bar = fig.axes[1]._colorbar
        np.testing.assert_allclose(bar.mappable.levels, np.linspace(0.13, 0.87, 21))
        assert bar.extend == "both"


@pytest.mark.parametrize("low, high", [(0.5, 0.5), (0.95, 0.05)])
def test_forecast_contours_require_increasing_levels(tmp_path, figures, low, high):
    _field(tmp_path, "POD")
    obj = _renderer(tmp_path, "POD", show_method="interpolate", vmin_max_on=True, vmin=low, vmax=high)
    basic.make_plot_index_grid(obj)
    (fig,) = figures.values()
    bar = fig.axes[1]._colorbar
    assert np.all(np.diff(bar.mappable.levels) > 0)
    assert bar.extend == ("both" if low == high else "neither")


@pytest.mark.parametrize("metric", ["ETS", "Spread_Skill_Ratio"])
@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("interpolate", [False, True])
def test_forecast_color_limits(tmp_path, figures, metric, custom, interpolate):
    _field(tmp_path, metric)
    obj = _renderer(tmp_path, metric, vmin_max_on=custom, vmin=-0.2, vmax=0.85)
    if interpolate:
        obj.fig_nml["make_geo_plot_index"]["show_method"] = "interpolate"
    basic.make_plot_index_grid(obj)
    (fig,) = figures.values()
    bar = fig.axes[1]._colorbar
    norm = bar.mappable.norm
    np.testing.assert_allclose(norm(bar.get_ticks()), np.linspace(0, 1, 5))
    if interpolate:
        np.testing.assert_allclose(norm(bar.mappable.levels), np.linspace(0, 1, 21))
    else:
        assert bar.mappable is fig.axes[0].images[0]
    if custom:
        assert (norm.vmin, norm.vmax) == pytest.approx((-0.2, 0.85))
    elif metric == "ETS":
        assert (norm.vmin, norm.vmax) == pytest.approx((-1 / 3, 1))
        assert norm(0) == pytest.approx(0.5)
    else:
        assert (norm.vmin, norm.vmax) == pytest.approx((0, 2))


def test_multi_threshold_run_writes_distinct_maps_and_skips_undefined_events(tmp_path, figures, caplog):
    from openbench.core.evaluation import Evaluation_grid

    obj = _renderer(tmp_path, "POD")
    obj.forecast_threshold = [0.1, 1.000001, 1.000002, 50]
    obj.fss_window = [1, 3]
    obj.metrics.append("FSS")
    runner = Evaluation_grid(vars(obj), obj.fig_nml)
    obs = xr.DataArray(
        np.full((2, 3, 3), 2.0),
        coords={"time": [0, 1], "lat": [20, 40, 60], "lon": [80, 100, 120]},
        dims=("time", "lat", "lon"),
        attrs={"units": "mm"},
    )
    runner._process_metrics_in_order(xr.full_like(obs, 1.0000015), obs)
    basic.make_plot_index_grid(runner)
    assert len([name for name in figures if "__POD" in name]) == 3
    assert "POD_thr50" in caplog.text
    stem = "Precipitation__ref__Obs__sim__Sim__"
    for t in ("1p000001", "1p000002"):
        assert stem + "POD_thr" + t in figures
        assert stem + "FSS_thr" + t + "_w1" in figures
        assert stem + "FSS_thr" + t + "_w3" in figures
    assert figures[stem + "POD"].axes[1]._colorbar.extend == "neither"


def test_constant_spread_does_not_expand_colorbar(tmp_path, figures):
    _field(tmp_path, "Spread_Skill_Ratio", values=np.full((2, 2), 2.0))
    obj = _renderer(tmp_path, "Spread_Skill_Ratio")
    basic.make_plot_index_grid(obj)
    (fig,) = figures.values()
    assert fig.axes[0].images[0].norm.vmax == 2
    assert fig.axes[1]._colorbar.extend == "neither"
