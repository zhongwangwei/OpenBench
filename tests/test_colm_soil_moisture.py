"""Regression tests for CoLM Surface_Soil_Moisture layer thickness calculation."""

from __future__ import annotations

import numpy as np
import xarray as xr

from openbench.data.compute import execute_compute
from openbench.data.registry.manager import get_registry

_DZ1 = 0.017512817916255204
_DZ2 = 0.027578969259676255
_DZ12 = _DZ1 + _DZ2


def _make_wliq_dataset(theta1: float, theta2: float) -> xr.Dataset:
    data = np.zeros((2, 15, 2, 2), dtype=np.float64)
    # 5 snow slots (0..4) followed by 10 soil layers (5..14).
    data[:, 5, :, :] = theta1 * _DZ1 * 1000.0
    data[:, 6, :, :] = theta2 * _DZ2 * 1000.0
    return xr.Dataset(
        {"f_wliq_soisno": (("time", "soilsnow", "lat", "lon"), data)},
        coords={"time": [0, 1], "soilsnow": np.arange(-4, 11), "lat": [25.0, 26.0], "lon": [105.0, 106.0]},
    )


def test_colm_surface_soil_moisture_uses_exact_top_two_layer_thickness():
    profile = get_registry().get_model("CoLM")
    assert profile is not None
    compute = profile.variables["Surface_Soil_Moisture"].compute
    assert "0.0626" not in compute
    assert "0.04509178717593146" in compute

    uniform = _make_wliq_dataset(0.35, 0.35)
    result = execute_compute(uniform, compute, var_name="Surface_Soil_Moisture")
    np.testing.assert_allclose(result.values, 0.35, atol=1e-6)

    layered = _make_wliq_dataset(0.25, 0.40)
    expected = (0.25 * _DZ1 + 0.40 * _DZ2) / _DZ12
    result_layered = execute_compute(layered, compute, var_name="Surface_Soil_Moisture")
    np.testing.assert_allclose(result_layered.values, expected, atol=1e-6)
