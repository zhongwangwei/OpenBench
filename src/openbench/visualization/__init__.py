"""Plotting and figure generation."""

# Default to a non-interactive backend only for the common Linux/headless CLI
# case, and never override a backend chosen by the caller.  `matplotlib.use(...,
# force=False)` still changes a caller-selected backend when pyplot has not yet
# been imported, so guard explicitly instead of relying on force=False.
import os as _os
import sys as _sys
from importlib import import_module as _import_module

import matplotlib as _matplotlib


def _backend_name(value) -> str:
    return str(value).lower()


def _caller_selected_backend() -> bool:
    return bool(_os.environ.get("MPLBACKEND")) or _backend_name(_matplotlib.get_backend()) != _backend_name(
        _matplotlib.rcParamsOrig.get("backend")
    )


def _should_default_to_agg() -> bool:
    if "matplotlib.pyplot" in _sys.modules or _caller_selected_backend():
        return False
    if not _sys.platform.startswith("linux"):
        return False
    return not (_os.environ.get("DISPLAY") or _os.environ.get("WAYLAND_DISPLAY"))


if _should_default_to_agg():
    _matplotlib.use("Agg", force=False)


# Basic evaluation maps do not need the comparison renderers or their
# statistical dependencies. Resolve the public functions on first use.
_RENDERERS = {
    "make_scenarios_comparison_Portrait_Plot_seasonal": "Fig_portrait_plot_seasonal",
    "make_scenarios_scores_comparison_heat_map": "Fig_heatmap",
    "make_scenarios_comparison_parallel_coordinates": "Fig_parallel_coordinates",
    "make_scenarios_comparison_Taylor_Diagram": "Fig_taylor_diagram",
    "make_scenarios_comparison_Target_Diagram": "Fig_target_diagram",
    "make_scenarios_comparison_Kernel_Density_Estimate": "Fig_kernel_density_estimate",
    "make_geo_plot_index": "Fig_geo_plot_index",
    "make_stn_plot_index": "Fig_stn_plot_index",
    "make_LC_based_heat_map": "Fig_LC_based_heat_map",
    "make_CZ_based_heat_map": "Fig_LC_based_heat_map",
    "make_scenarios_comparison_Whisker_Plot": "Fig_Whisker_Plot",
    "make_scenarios_comparison_Single_Model_Performance_Index": "Fig_Single_Model_Performance_Index",
    "make_scenarios_comparison_Relative_Score": "Fig_Relative_Score",
    "make_scenarios_comparison_Ridgeline_Plot": "Fig_Ridgeline_Plot",
    "make_scenarios_comparison_Diff_Plot": "Fig_Diff_Plot",
    "make_scenarios_comparison_Lead_Time_Skill": "Fig_Lead_Time_Skill",
    "make_scenarios_comparison_Performance_Diagram": "Fig_Forecast_Verification",
    "make_scenarios_comparison_Threshold_Skill": "Fig_Forecast_Verification",
    "make_scenarios_comparison_FSS_Scale": "Fig_Forecast_Verification",
    "make_scenarios_comparison_Reliability_Diagram": "Fig_Forecast_Verification",
    "make_scenarios_comparison_Rank_Histogram": "Fig_Forecast_Verification",
    "make_scenarios_comparison_ROC_Curve": "Fig_Forecast_Verification",
    "make_scenarios_comparison_radar_map": "Fig_radarmap",
    "make_Mann_Kendall_Trend_Test": "Fig_Mann_Kendall_Trend_Test",
    "make_Correlation": "Fig_Correlation",
    "make_Standard_Deviation": "Fig_Standard_Deviation",
    "make_Hellinger_Distance": "Fig_Hellinger_Distance",
    "make_Functional_Response": "Fig_Functional_Response",
    "make_Partial_Least_Squares_Regression": "Fig_Partial_Least_Squares_Regression",
    "make_plot_index_stn": "Fig_Basic_Plot",
    "make_plot_index_grid": "Fig_Basic_Plot",
    "plot_stn": "Fig_Basic_Plot",
    "make_Basic": "Fig_Basic_Plot",
    "make_ANOVA": "Fig_ANOVA",
    "make_Three_Cornered_Hat": "Fig_Three_Cornered_Hat",
}
__all__ = list(_RENDERERS)


def __getattr__(name):
    if name in _RENDERERS:
        renderer = getattr(_import_module(f".{_RENDERERS[name]}", __name__), name)
        globals()[name] = renderer
        return renderer
    if name in _RENDERERS.values():
        return _import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()).union(_RENDERERS, _RENDERERS.values()))
