"""Regression checks for forecast lead labels, styles and saved result units."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from openbench.core.comparison import ComparisonProcessing
from openbench.visualization import Fig_Lead_Time_Skill as lead


def test_window_ticks_and_style_do_not_leak(tmp_path, monkeypatch):
    path = tmp_path / "leads.csv"
    pd.DataFrame(
        {
            "Model": ["IFS", "IFS", "GFS"],
            "Lead_Hours": [36, 12, 36],
            "Lead_Label": ["24-48h", "0-24h", "24-48h"],
            "Metric": ["Spread_Skill_Ratio"] * 3,
            "Value": [0.5, 0.6, 0.7],
        }
    ).to_csv(path, index=False)
    options = dict(
        x_wise=12,
        y_wise=8,
        font_family="serif",
        font_size=17,
        title="Custom",
        titlesize=21,
        linewidth=3.5,
        markersize=9,
        dpi=100,
        saving_format="png",
    )
    original = (plt.rcParams["font.family"], plt.rcParams["font.size"])
    figures = []
    save = lead.save_figure

    def capture(fig, *args, **kwargs):
        figures.append(fig)
        save(fig, *args, **kwargs)

    monkeypatch.setattr(lead, "save_figure", capture)
    paths = lead.make_scenarios_comparison_Lead_Time_Skill(str(path), "Rain", "Obs", options)
    assert (plt.rcParams["font.family"], plt.rcParams["font.size"]) == original
    assert plt.imread(paths[0]).shape[:2] == (800, 1200)
    ax = figures[0].axes[0]
    assert ax.get_title() == "Custom"
    assert ax.title.get_fontsize() == 21
    assert ax.get_ylabel() == "Spread Skill Ratio"
    assert ax.yaxis.label.get_fontfamily() == ["serif"]
    assert ax.yaxis.label.get_fontsize() == 17
    assert ax.lines[0].get_linewidth() == 3.5
    assert ax.lines[0].get_markersize() == 9
    np.testing.assert_array_equal(ax.lines[1].get_xdata(), [12, 36])
    np.testing.assert_array_equal(ax.get_xticks(), [12, 36])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0-24h", "24-48h"]


def test_lead_result_unit_roundtrip_and_legacy_csv(tmp_path, monkeypatch):
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    for metric in ("CRPS", "RMSE", "Brier_Score"):
        da = xr.DataArray([[0.5]], dims=["lat", "lon"], name=metric)
        if metric == "CRPS":
            da.attrs["units"] = "mm"
        da.to_netcdf(metrics / f"Precipitation_ref_Obs_sim_IFS_24h_{metric}.nc")
    sim = {"general": {"Precipitation_sim_source": "IFS_24h"}, "Precipitation": {"IFS_24h_data_type": "grid"}}
    ref = {
        "general": {"Precipitation_ref_source": "Obs"},
        "Precipitation": {"Obs_data_type": "grid", "Obs_varname": "tp", "Obs_varunit": "mm day-1"},
    }
    figures = []
    monkeypatch.setattr(lead, "save_figure", lambda fig, *a, **kw: figures.append(fig))
    ComparisonProcessing.__new__(ComparisonProcessing).scenarios_Lead_Time_Skill_comparison(
        str(tmp_path), sim, ref, ["Precipitation"], [], ["CRPS", "RMSE", "Brier_Score"], {}
    )
    path = tmp_path / "comparisons/Lead_Time_Skill/Lead_Time_Skill_Precipitation_Obs.csv"
    df = pd.read_csv(path).set_index("Metric")
    assert df.loc["CRPS", "Unit"] == "mm"
    assert df.loc["RMSE", "Unit"] == "mm day-1"
    figures.clear()
    lead.make_scenarios_comparison_Lead_Time_Skill(str(path), "Precipitation", "Obs")
    assert [fig.axes[0].get_ylabel() for fig in figures] == ["Brier Score", "CRPS (mm)", "RMSE (mm day⁻¹)"]
    assert "Brier Score" in figures[0].axes[0].get_title()
    df.drop(columns=["Unit", "Lead_Label"]).to_csv(path)
    figures.clear()
    lead.make_scenarios_comparison_Lead_Time_Skill(str(path), "Precipitation", "Obs")
    assert figures[1].axes[0].get_ylabel() == "CRPS"
    np.testing.assert_array_equal(figures[1].axes[0].get_xticks(), [24])


def test_irregular_leads_keep_endpoints_and_all_points_without_label_overlap(tmp_path, monkeypatch):
    hours = [6, 12, 18, 24, 36, 48, 72, 96, 120, 168, 240]
    path = tmp_path / "leads.csv"
    pd.DataFrame(
        dict(
            Model="IFS",
            Metric="ACC",
            Lead_Hours=hours,
            Lead_Label=[f"{h}h" for h in hours],
            Value=np.linspace(0.93, 0.32, len(hours)),
        )
    ).to_csv(path, index=False)

    def check(fig, *args, **kwargs):
        fig.set_dpi(kwargs["dpi"])
        fig.canvas.draw()
        ax = fig.axes[0]
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), hours)
        ticks = ax.get_xticks()
        assert ticks[0] == hours[0] and ticks[-1] == hours[-1]
        assert len(ticks) >= 5 and set(ticks).issubset(hours)
        labels = ax.get_xticklabels()
        assert [t.get_text() for t in labels] == [f"{h:g}h" for h in ticks]
        boxes = [t.get_window_extent() for t in labels]
        assert all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:]))

    monkeypatch.setattr(lead, "save_figure", check)
    lead.make_scenarios_comparison_Lead_Time_Skill(str(path), "Rain", "Obs")


def test_null_options_use_defaults_and_explicit_zero_is_preserved(tmp_path, monkeypatch):
    path = tmp_path / "leads.csv"
    path.write_text("Model,Metric,Lead_Hours,Value\nIFS,ACC,24,0.8\n", encoding="utf-8")
    options = dict.fromkeys(
        ("font_family", "font_size", "x_wise", "y_wise", "dpi", "saving_format", "title", "titlesize")
    )
    options.update(markersize=0, linewidth=0)
    before = options.copy()

    def check(fig, filename, **kwargs):
        assert filename.endswith(".jpg") and kwargs["dpi"] == 300
        np.testing.assert_allclose(fig.get_size_inches(), (7.5, 4.5))
        ax = fig.axes[0]
        assert ax.title.get_fontsize() == 14
        assert ax.yaxis.label.get_fontfamily() == ["DejaVu Sans"]
        assert ax.yaxis.label.get_fontsize() == 12
        assert ax.lines[0].get_linewidth() == ax.lines[0].get_markersize() == 0

    monkeypatch.setattr(lead, "save_figure", check)
    lead.make_scenarios_comparison_Lead_Time_Skill(str(path), "Rain", "Obs", options)
    assert options == before
