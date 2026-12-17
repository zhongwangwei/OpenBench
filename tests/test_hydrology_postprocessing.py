"""Mixed-variable comparisons consume only products the evaluation creates."""

import pandas as pd
import pytest
import xarray as xr

from openbench.core import _comparison_diff_plot, comparison
from tests.test_groupby_metadata import groupby_case  # noqa: F401

METRICS = ["Q95_Bias", "RMSE", "Inundation_CSI"]
EXPECTED = {
    "Streamflow": ["Q95_Bias", "RMSE"],
    "Evapotranspiration": ["RMSE"],
    "Inundation_Fraction": ["RMSE", "Inundation_CSI"],
}


@pytest.fixture
def mixed_case(tmp_path):
    sim, ref = {"general": {}}, {"general": {}}
    (tmp_path / "metrics").mkdir()
    for item, names in EXPECTED.items():
        sim["general"][f"{item}_sim_source"] = "S"
        ref["general"][f"{item}_ref_source"] = "R"
        sim[item] = {"S_data_type": "stn", "S_varname": item}
        ref[item] = {"R_data_type": "stn", "R_varname": item}
        pd.DataFrame({"ID": ["1", "2"], **{m: [2.0, 4.0] for m in names}}).to_csv(
            tmp_path / "metrics" / f"{item}_stn_R_S_evaluations.csv", index=False
        )
    config = dict(basedir=str(tmp_path.parent), basename=tmp_path.name, compare_grid_res=1, compare_tim_res="month")
    handler = comparison.ComparisonProcessing({"general": config}, [], METRICS)
    return handler, (str(tmp_path), sim, ref, list(EXPECTED), [], METRICS, {})


@pytest.mark.parametrize("scenario", ["Kernel_Density_Estimate", "Whisker_Plot", "Ridgeline_Plot"])
@pytest.mark.parametrize("redraw", [False, True])
def test_distributions_use_available_metrics(mixed_case, monkeypatch, scenario, redraw):
    handler, args = mixed_case
    module = comparison
    if redraw:
        from openbench.visualization import only_drawing as module

        handler = module.ComparisonProcessing_only_drawing(handler.main_nml, [], METRICS)
    plotted = []
    monkeypatch.setattr(module, f"make_scenarios_comparison_{scenario}", lambda *a: plotted.append((a[1], a[4])))
    getattr(handler, f"scenarios_{scenario}_comparison")(*args)
    assert plotted == [(item, name) for item, names in EXPECTED.items() for name in names]


def test_diff_computes_and_plots_same_metrics(mixed_case, monkeypatch):
    handler, args = mixed_case
    computed, plotted = {}, {}
    monkeypatch.setattr(
        _comparison_diff_plot,
        "process_station_diff_plot",
        lambda **kw: computed.update({kw["evaluation_item"]: kw["metrics"]}),
    )
    monkeypatch.setattr(comparison, "make_scenarios_comparison_Diff_Plot", lambda *a: plotted.update({a[3]: a[1]}))
    handler.scenarios_Diff_Plot_comparison(*args)
    assert computed == plotted == EXPECTED


@pytest.mark.parametrize("scenario", ["Parallel_Coordinates", "Portrait_Plot_seasonal"])
def test_cross_variable_table_preserves_shared_and_specific_columns(mixed_case, monkeypatch, scenario):
    handler, args = mixed_case
    tables = []
    plot = "parallel_coordinates" if scenario == "Parallel_Coordinates" else scenario
    monkeypatch.setattr(comparison, f"make_scenarios_comparison_{plot}", lambda *a: tables.append(a[0]))
    monkeypatch.setattr(handler, "_run_parallel_or_serial", lambda jobs, **kwargs: [3.0 for job in jobs])
    getattr(handler, f"scenarios_{scenario}_comparison")(*args)
    (table,) = tables
    frame = pd.read_csv(table, sep="\t", index_col="Item")
    assert list(frame.index) == list(EXPECTED)
    for item, names in EXPECTED.items():
        for name in METRICS:
            for suffix in ["_DJF", "_MAM", "_JJA", "_SON"] if scenario == "Portrait_Plot_seasonal" else [""]:
                value = frame.loc[item, name + suffix]
                assert value == 3.0 if name in names else pd.isna(value)


@pytest.mark.parametrize("group", ["IGBP", "PFT", "CZ"])
def test_groupby_excludes_unavailable_metrics(groupby_case, group, tmp_path):  # noqa: F811
    case = groupby_case(group)
    case.metrics.extend(["Q95_Bias", "Inundation_CSI"])
    # A product from an older evaluation must not enter the new table.
    folder = tmp_path / "metrics"
    with xr.open_dataset(folder / "Evapotranspiration_ref_Ref_sim_Sim_RMSE.nc") as ds:
        ds.rename({"RMSE": "Q95_Bias"}).to_netcdf(folder / "Evapotranspiration_ref_Ref_sim_Sim_Q95_Bias.nc")
    case.run()
    table = case.path.read_text()
    assert "RMSE" in table and "Q95_Bias" not in table and "Inundation_CSI" not in table


@pytest.mark.parametrize("group", ["IGBP", "PFT", "CZ"])
def test_groupby_redraw_needs_no_table_for_unrelated_metrics(groupby_case, group, tmp_path):  # noqa: F811
    from openbench.visualization import only_drawing

    case = groupby_case(group)
    cls = only_drawing.CZ_groupby_only_drawing if group == "CZ" else only_drawing.LC_groupby_only_drawing
    handler = cls(case.main, [], ["Q95_Bias"])
    getattr(handler, f"scenarios_{group}_groupby_comparison")(
        str(tmp_path), case.sim, case.ref, ["Evapotranspiration"], [], ["Q95_Bias"], {}
    )
    assert not case.path.exists()


def test_parallel_plot_uses_only_applicable_axes(tmp_path, monkeypatch):
    from openbench.visualization import Fig_parallel_coordinates as fig
    from tests.test_visualization_failure_propagation import _parallel_coordinates_option

    path = tmp_path / "mixed.csv"
    pd.DataFrame(
        [
            {"Item": item, "Reference": "R", "Simulation": "S", **dict.fromkeys(names, 2.0)}
            for item, names in EXPECTED.items()
        ]
    ).to_csv(path, sep="\t", index=False)
    axes = []
    render = fig.parallel_coordinate_plot

    def capture(data, labels, models, **kwargs):
        axes.append(list(labels))
        figure, axis = render(data, labels, models, **kwargs)
        if len(labels) == 1:
            assert axis.lines[0].get_marker() != "None"
        return figure, axis

    monkeypatch.setattr(fig, "parallel_coordinate_plot", capture)
    monkeypatch.setattr(fig, "save_figure", lambda *a, **kw: None)
    fig.make_scenarios_comparison_parallel_coordinates(
        str(path), str(tmp_path), list(EXPECTED), [], METRICS, _parallel_coordinates_option()
    )
    assert axes == [*EXPECTED.values(), ["Streamflow"], sorted(EXPECTED), ["Inundation_Fraction"]]


@pytest.mark.parametrize("scenario", ["Parallel_Coordinates", "Portrait_Plot_seasonal"])
def test_only_flow_metrics_do_not_require_other_station_files(mixed_case, tmp_path, monkeypatch, scenario):
    handler, args = mixed_case
    for item in ("Evapotranspiration", "Inundation_Fraction"):
        (tmp_path / "metrics" / f"{item}_stn_R_S_evaluations.csv").unlink()
    tables = []
    plot = "parallel_coordinates" if scenario == "Parallel_Coordinates" else scenario
    monkeypatch.setattr(comparison, f"make_scenarios_comparison_{plot}", lambda *a: tables.append(a[0]))
    monkeypatch.setattr(handler, "_run_parallel_or_serial", lambda jobs, **kwargs: [3.0 for job in jobs])
    getattr(handler, f"scenarios_{scenario}_comparison")(*args[:5], ["Q95_Bias"], {})
    (table,) = tables
    assert pd.read_csv(table, sep="\t")["Item"].tolist() == ["Streamflow"]


def test_portrait_redraw_ignores_unrelated_grid_rows(mixed_case, monkeypatch):
    from openbench.visualization import only_drawing

    handler, args = mixed_case
    monkeypatch.setattr(comparison, "make_scenarios_comparison_Portrait_Plot_seasonal", lambda *a: None)
    monkeypatch.setattr(handler, "_run_parallel_or_serial", lambda jobs, **kwargs: [3.0 for job in jobs])
    handler.scenarios_Portrait_Plot_seasonal_comparison(*args)
    for nml, key in [(args[1], "S_data_type"), (args[2], "R_data_type")]:
        nml["Evapotranspiration"][key] = "grid"
    redraw = only_drawing.ComparisonProcessing_only_drawing(handler.main_nml, [], METRICS)
    tables = []
    monkeypatch.setattr(
        only_drawing, "make_scenarios_comparison_Portrait_Plot_seasonal", lambda *a: tables.append(a[0])
    )
    redraw.scenarios_Portrait_Plot_seasonal_comparison(*args)
    assert len(tables) == 1


def test_diff_redraw_ignores_unrelated_metrics(mixed_case):
    from openbench.visualization import only_drawing

    handler, args = mixed_case
    redraw = only_drawing.ComparisonProcessing_only_drawing(handler.main_nml, [], ["Q95_Bias"])
    redraw.scenarios_Diff_Plot_comparison(*args[:3], ["Evapotranspiration"], [], ["Q95_Bias"], {})


def test_portrait_redraw_does_not_require_unselected_variable_columns(mixed_case, monkeypatch):
    from openbench.visualization import only_drawing

    handler, args = mixed_case
    monkeypatch.setattr(comparison, "make_scenarios_comparison_Portrait_Plot_seasonal", lambda *a: None)
    monkeypatch.setattr(handler, "_run_parallel_or_serial", lambda jobs, **kwargs: [3.0 for job in jobs])
    handler.scenarios_Portrait_Plot_seasonal_comparison(*args[:3], ["Evapotranspiration"], [], ["RMSE"], {})
    redraw = only_drawing.ComparisonProcessing_only_drawing(handler.main_nml, [], METRICS)
    rendered = []
    monkeypatch.setattr(
        only_drawing, "make_scenarios_comparison_Portrait_Plot_seasonal", lambda *a: rendered.append(a[4])
    )
    redraw.scenarios_Portrait_Plot_seasonal_comparison(*args[:3], ["Evapotranspiration"], [], METRICS, {})
    assert rendered == [["RMSE"]]
