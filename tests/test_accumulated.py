"""Running totals declared with `accumulated` are turned into per-step amounts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.config.loader import ConfigError, _validated_variables_mapping
from openbench.data._processing_transforms import ProcessingTransformMixin, deaccumulate, running_amounts
from openbench.data.registry.manager import RegistryManager


def _year_to_date(monthly: np.ndarray, start: str = "2004-01-31") -> xr.DataArray:
    time = pd.date_range(start, periods=len(monthly), freq="ME")
    totals = np.concatenate([np.cumsum(monthly[time.year == year]) for year in sorted(set(time.year))])
    return xr.DataArray(totals, dims="time", coords={"time": time}, name="f_sum_irrig", attrs={"units": "kg/m2"})


def test_year_mode_restores_monthly_amounts_across_the_january_reset():
    monthly = np.array([5, 0, 10, 20, 0, 0, 30, 0, 0, 0, 0, 0, 7, 0, 3], dtype=float)

    amounts = deaccumulate(_year_to_date(monthly), "year")

    np.testing.assert_allclose(amounts.values, monthly)
    assert amounts.name == "f_sum_irrig"
    assert amounts.attrs == {"units": "kg/m2"}


def test_year_mode_leaves_a_year_that_starts_after_january_missing():
    totals = _year_to_date(np.array([5, 0, 10, 20, 0, 0], dtype=float)).isel(time=slice(3, None))

    amounts = deaccumulate(totals, "year")

    assert np.isnan(amounts.values[0])
    np.testing.assert_allclose(amounts.values[1:], [0.0, 0.0])


@pytest.mark.parametrize("calendar", ["standard", "noleap"])
@pytest.mark.parametrize("freq", ["6h", "1D"])
def test_year_total_requires_the_first_native_interval_at_reset(freq, calendar):
    proc = ProcessingTransformMixin()
    proc.sim_source, proc.case_accumulated, proc.sim_tim_res = "case", "year", freq
    dates = xr.date_range("2001-01-01", periods=3, freq=freq, calendar=calendar, use_cftime=calendar != "standard")
    # Centre labels are still in the first interval, even if December ends with a gap.
    half = pd.Timedelta(freq) / 2
    times = [dates[0] - 3 * half, *(t + half for t in dates)]
    totals = xr.DataArray([100.0, 1.0, 3.0, 6.0], coords={"time": times})
    amounts = proc._deaccumulate_if_configured(totals, "sim")
    np.testing.assert_allclose(amounts, [np.nan, 1, 2, 3])

    missing = totals.drop_isel(time=1)
    np.testing.assert_allclose(proc._deaccumulate_if_configured(missing, "sim"), [np.nan, np.nan, 3])
    assert np.isnan(proc._deaccumulate_if_configured(missing[1:2], "sim").item())


@pytest.mark.parametrize(
    "freq,label,expected",
    [
        ("6h", "2001-01-01 06:00", np.nan),
        ("1ME", "2001-01-31 12:00", 3),
        ("3ME", "2001-03-31 12:00", 3),
        ("3ME", "2001-04-01 00:00", np.nan),
        ("1YE", "2001-12-31 12:00", 3),
    ],
)
def test_year_total_uses_the_declared_grid_interval(freq, label, expected):
    proc = ProcessingTransformMixin()
    proc.sim_source, proc.case_accumulated = "case", "year"
    totals = xr.DataArray([3.0], coords={"time": [pd.Timestamp(label)]})
    np.testing.assert_allclose(proc._deaccumulate_if_configured(totals, "sim", tim_res=freq), [expected])


def test_run_mode_differences_steps_and_drops_resets():
    time = pd.date_range("2004-06-01", periods=6, freq="h")
    rain = xr.Dataset({"pr": ("time", [10.0, 10.5, 12.0, 0.1, 0.6, 0.6])}, coords={"time": time})

    amounts = deaccumulate(rain, "run")["pr"].values

    np.testing.assert_allclose(amounts, [np.nan, 0.5, 1.5, np.nan, 0.5, 0.0])


@pytest.mark.parametrize("mode", ["day", "run"])
@pytest.mark.parametrize("unit,limit", [("mm hr-1", 1e-10), ("m hr-1", 1e-13), ("kg m-2", 1e-10)])
def test_precipitation_roundoff_is_zero_before_rate_conversion(mode, unit, limit):
    times = pd.date_range("2004-06-01 06:00", periods=2, freq="6h")
    totals = xr.DataArray(
        [[limit, 2 * limit, 1, np.nan, 0], [0, 0, 0, 2, 6]],
        dims=("time", "x"),
        coords={"time": times},
    )
    result = running_amounts(totals, "Precipitation", "6h", unit, mode=mode)
    expected = 1 if unit.endswith("hr-1") else 6
    np.testing.assert_array_equal(result.isel(time=1), [0, np.nan, np.nan, np.nan, expected])
    other = running_amounts(totals, "Total_Runoff", "6h", unit, mode=mode)
    assert np.isnan(other[1, 0])


def test_unknown_accumulation_mode_is_rejected():
    with pytest.raises(ValueError, match="accumulation mode"):
        deaccumulate(_year_to_date(np.ones(3)), "monthly")
    with pytest.raises(ConfigError, match="accumulated must be 'year', 'day', or 'run'"):
        _validated_variables_mapping(
            {"Total_Irrigation_Amount": {"accumulated": "monthly"}}, "simulation.CaseA.variables"
        )


def test_processor_reads_accumulated_by_source_name_before_unit_conversion():
    class Processor(ProcessingTransformMixin):
        item = "Total_Irrigation_Amount"
        sim_source = "CaseA"
        CaseA_accumulated = "year"

    totals = _year_to_date(np.array([5, 0, 10], dtype=float))

    amounts = Processor()._deaccumulate_if_configured(totals, "sim")
    untouched = Processor()._deaccumulate_if_configured(totals, "ref")

    np.testing.assert_allclose(amounts.values, [5.0, 0.0, 10.0])
    assert untouched is totals


def test_bundled_catalog_declares_running_totals(tmp_path):
    mgr = RegistryManager(user_dir=tmp_path)

    irrigation = mgr.get_model("CoLM2024").variables["Total_Irrigation_Amount"]
    rain = mgr.get_model("WRF").variables["Precipitation"]

    assert (irrigation.accumulated, irrigation.varunit) == ("year", "mm month-1")
    assert (rain.accumulated, rain.varunit) == ("run", "mm hr-1")
    assert irrigation.to_dict()["accumulated"] == "year"
