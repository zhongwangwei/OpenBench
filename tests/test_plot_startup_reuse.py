"""Basic maps should not initialise unrelated comparison renderers."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_basic_maps_load_only_their_renderers():
    src = str(Path(__file__).resolve().parents[1] / "src")
    code = """
import sys
import openbench.visualization as plots

assert "make_plot_index_grid" in dir(plots)
from openbench.visualization import make_plot_index_grid, make_plot_index_stn
from openbench.visualization import Fig_Basic_Plot
assert make_plot_index_grid is Fig_Basic_Plot.make_plot_index_grid
assert make_plot_index_stn is Fig_Basic_Plot.make_plot_index_stn
assert "openbench.visualization.Fig_parallel_coordinates" not in sys.modules
assert "openbench.visualization.Fig_kernel_density_estimate" not in sys.modules
from openbench.visualization import make_scenarios_comparison_Kernel_Density_Estimate as kde
assert kde is plots.Fig_kernel_density_estimate.make_scenarios_comparison_Kernel_Density_Estimate
assert plots.make_scenarios_comparison_Kernel_Density_Estimate is kde
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])},
        check=True,
    )


def test_plot_package_retains_public_renderers():
    import openbench.visualization as plots

    for name in plots.__all__:
        func = getattr(plots, name)
        assert callable(func)
        assert func.__name__ == name
    with pytest.raises(AttributeError, match="no_such_renderer"):
        getattr(plots, "no_such_renderer")
