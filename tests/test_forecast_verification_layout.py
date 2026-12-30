"""Layout regressions for forecast comparison renderers shared by run and redraw."""

import matplotlib as mpl
import pandas as pd
import pytest
from matplotlib.collections import PathCollection

from openbench.visualization import Fig_Forecast_Verification as plots


@pytest.fixture
def render(tmp_path, monkeypatch):
    figures = []

    def capture(fig, *args, **kwargs):
        fig.canvas.draw()
        figures.append(fig)

    monkeypatch.setattr(plots, "save_figure", capture)

    def draw(name, data, size=12):
        csv = tmp_path / f"{name}.csv"
        pd.DataFrame(data).to_csv(csv, index=False)
        options = {"font_family": "DejaVu Serif", "font_size": size}
        before = mpl.rcParams["font.family"], mpl.rcParams["font.size"]
        getattr(plots, f"make_scenarios_comparison_{name}")(str(csv), "Precipitation", "Obs", options)
        assert (mpl.rcParams["font.family"], mpl.rcParams["font.size"]) == before
        fig = figures.pop()
        label = fig.axes[0].yaxis.label
        assert label.get_fontfamily() == ["DejaVu Serif"]
        assert label.get_fontsize() == size
        return fig

    return draw


@pytest.mark.parametrize("members", [15, 50, 100])
def test_rank_ticks_fit_and_keep_every_bar(render, members):
    n = members + 1
    data = dict(Model="Ensemble", Rank=range(n), Frequency=1 / n, Expected=1 / n)
    ax = render("Rank_Histogram", data).axes[0]
    assert len(ax.patches) == n
    ticks = ax.get_xticks()
    assert 0 in ticks and members in ticks
    assert set(ticks).issubset(range(n))
    boxes = [label.get_window_extent() for label in ax.get_xticklabels()]
    assert all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:], strict=False))


@pytest.mark.parametrize("count", [7, 11])
def test_threshold_skill_reserves_legend_height(render, count):
    data = dict(Model=[f"Forecast-{i}" for i in range(count)], Threshold=1)
    data.update(dict.fromkeys(["ETS", "CSI", "HSS", "POD", "FAR", "FBI"], 0.5))
    fig = render("Threshold_Skill", data)
    legend = fig.legends[0].get_window_extent()
    assert legend.y1 < min(ax.xaxis.label.get_window_extent().y0 for ax in fig.axes if ax.get_xlabel())
    assert 0 <= legend.x0 < legend.x1 <= fig.bbox.width


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("Performance_Diagram", dict(SR=0.5, POD=1)),
        ("ROC_Curve", dict(POFD=0, POD=1, AUC=1)),
        ("FSS_Scale", dict(Window=1, FSS=0, FSS_Useful=0.5)),
        (
            "Reliability_Diagram",
            dict(Forecast_Probability=0, Observed_Frequency=0, Bin_Lower=0, Bin_Upper=0.1, Count=1, Climatology=0.5),
        ),
    ],
)
def test_boundary_markers_are_visible(render, name, values):
    fig = render(name, dict(Model=["Model"], Threshold=1, Threshold_Tag="thr1", **values), size=24)
    ax = fig.axes[0]
    title = ax.title.get_window_extent()
    assert 0 <= title.x0 < title.x1 <= fig.bbox.width
    if name == "Performance_Diagram":
        assert all(not title.overlaps(label.get_window_extent()) for label in ax.texts)
    points = [c for c in ax.collections if isinstance(c, PathCollection)]
    points.extend(line for line in ax.lines if line.get_marker() == "o")
    assert points and all(not p.get_clip_on() and p.get_zorder() > ax.spines["bottom"].get_zorder() for p in points)


def test_close_performance_thresholds_have_distinct_legends(render):
    frame = dict(Model=["A", "A"], SR=[0.9, 0.8], POD=[0.8, 0.9], Threshold=[1.000001, 1.000002])
    ax = render("Performance_Diagram", frame).axes[0]
    assert [label.get_text() for label in ax.get_legend().texts] == ["≥ 1.000001", "≥ 1.000002"]


def test_null_forecast_output_options_use_default_format_and_dpi(tmp_path, monkeypatch):
    csv = tmp_path / "rank.csv"
    csv.write_text("Model,Rank,Frequency,Expected\nIFS,0,0.5,0.5\nIFS,1,0.5,0.5\n", encoding="utf-8")
    saved = []
    monkeypatch.setattr(plots, "save_figure", lambda fig, path, dpi: saved.append((path, dpi)))
    opts = dict.fromkeys(("font_family", "font_size", "saving_format", "dpi"))
    plots.make_scenarios_comparison_Rank_Histogram(str(csv), "Rain", "Obs", opts)
    assert saved == [(str(tmp_path / "Rank_Histogram_Rain_Obs.jpg"), 300)]
