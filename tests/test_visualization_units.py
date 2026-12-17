from openbench.visualization.Fig_toolbox import process_unit


def test_process_unit_accepts_nrmse_display_casing():
    assert process_unit("mm", "mm", "nRMSE") == "(-)"


def test_process_unit_unknown_metric_does_not_crash():
    assert process_unit("mm", "mm", "custom_metric") == "(-)"


def test_process_unit_knows_every_implemented_metric(caplog):
    import logging

    from openbench.core.registry import IMPLEMENTED_METRIC_NAMES

    with caplog.at_level(logging.WARNING, logger="openbench.visualization.Fig_toolbox"):
        for metric in IMPLEMENTED_METRIC_NAMES:
            process_unit("mm", "mm", metric)

    assert "Unknown metric unit" not in caplog.text


def test_grid_and_plot_units_match_the_computed_quantity():
    import xarray as xr

    from openbench.core.evaluation import _grid_output_array

    source = xr.DataArray([[1.0]], dims=("lat", "lon"), attrs={"units": "mm"})
    for metric, unit, label in (
        ("MSE", "(mm)^2", "($(mm)^{2}$)"),
        ("RMSE", "mm", "(mm)"),
        ("pc_max", "1", "(-)"),
        ("pc_min", "1", "(-)"),
        ("pc_ampli", "1", "(-)"),
        ("percent_bias", "%", "(%)"),
        ("PeakTimingError", "d", "(days)"),
        ("Overall_Score", "1", "(-)"),
    ):
        assert _grid_output_array(source, source, metric).attrs["units"] == unit
        assert process_unit("mm", "mm", metric) == label
