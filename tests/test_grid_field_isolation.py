"""Grid inputs resolve their own field and calibration before concatenation."""

from contextlib import ExitStack

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data.processing import DatasetProcessing


def _case(model="ECLand", item="Latent_Heat", name="Qle", unit="W m-2"):
    proc = object.__new__(DatasetProcessing)
    proc.sim_source = "Case"
    proc.Case_model = model
    proc.item = item
    proc.sim_varname = [name]
    proc.sim_varunit = unit
    return proc


def _file(tmp_path, day, **fields):
    path = tmp_path / f"case_2001-01-{day:02d}.nc"
    xr.Dataset(
        {name: ("time", [float(value)]) for name, value in fields.items()},
        coords={"time": [pd.Timestamp(2001, 1, day)]},
    ).to_netcdf(path)
    return path


@pytest.mark.parametrize("adapter_fallback", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_alternating_native_fields_have_independent_conversion(tmp_path, adapter_fallback, lazy, reverse):
    name = "Evap" if adapter_fallback else "Qle"
    proc = _case(name=name)
    proc.Case_fallbacks = [{"varname": "Evap", "varunit": "kg m-2 s-1", "convert": "value * 2.5e6"}]
    if adapter_fallback:
        proc._fb_convert_sim = "value * 2.5e6"
    files = [_file(tmp_path, 1, Evap=1e-5), _file(tmp_path, 2, Qle=50), _file(tmp_path, 3, Evap=2e-5)]
    expected = [25, 50, 50]
    if reverse:
        files.reverse()
        expected.reverse()
    with ExitStack() as sources:
        actual = proc._concat_sources(files, 2001, "Day", [name], "sim", sources if lazy else None)
        np.testing.assert_allclose(actual.values, expected)
    assert proc.sim_varname == [name]
    assert proc.sim_varunit == "W m-2"
    assert getattr(proc, "_fb_convert_sim", None) == ("value * 2.5e6" if adapter_fallback else None)


def test_fallback_then_primary_with_both_fields(tmp_path):
    proc = _case()
    files = [_file(tmp_path, 1, Evap=1e-5), _file(tmp_path, 2, Qle=50, Evap=9)]
    actual = proc._concat_sources(files, 2001, "Day", proc.sim_varname, "sim", None)
    np.testing.assert_allclose(actual.values, [25, 50])


@pytest.mark.parametrize("name,unit", [("temp_sol", "C"), ("AvgSurfT", "K")])
def test_mixed_units_are_normalized_before_concat(tmp_path, name, unit):
    proc = _case("ORCHIDEE", "Surface_Soil_Temperature", name, unit)
    files = [_file(tmp_path, 1, AvgSurfT=275.15), _file(tmp_path, 2, temp_sol=3)]
    actual = proc._concat_sources(files, 2001, "Day", proc.sim_varname, "sim", None)
    converted, _ = proc.process_units(actual, proc.sim_varunit, "sim")
    np.testing.assert_allclose(converted.values, [275.15, 276.15])


@pytest.mark.parametrize(
    "statement", ["raise ValueError('calibration failed')", "raise KeyError('bad input')", "return None"]
)
def test_filter_failure_is_not_raw_data(tmp_path, monkeypatch, statement):
    monkeypatch.setenv("OPENBENCH_CUSTOM_DIR", str(tmp_path))
    (tmp_path / "TestCalibration_filter.py").write_text(f"def filter_TestCalibration(info, ds):\n    {statement}\n")
    proc = _case("TestCalibration")
    with pytest.raises((RuntimeError, ValueError), match="TestCalibration"):
        proc.select_var(2001, 2001, "Day", _file(tmp_path, 1, Qle=3), ["Qle"], "sim")


def test_failed_conversion_leaves_next_file_unchanged(tmp_path):
    proc = _case()
    proc.Case_fallbacks = [{"varname": "Evap", "convert": "value + absent"}]
    with pytest.raises(RuntimeError, match="Fallback conversion"):
        proc.select_var(2001, 2001, "Day", _file(tmp_path, 1, Evap=3), ["Qle"], "sim")
    actual = proc.select_var(2001, 2001, "Day", _file(tmp_path, 2, Qle=5), ["Qle"], "sim")
    np.testing.assert_array_equal(actual.values, [5])


@pytest.mark.parametrize("name", ["Qle", "Evap"])
def test_combined_grid_rejects_different_fields_across_time_shards(tmp_path, name):
    from openbench.data.compute import ComputeIntegrityError

    proc = _case(name=name)
    if name == "Evap":
        proc._fb_convert_sim = "value * 2.5e6"
    files = [_file(tmp_path, 1, Evap=1e-5), _file(tmp_path, 2, Qle=50)]
    with pytest.raises(ComputeIntegrityError, match="different time coverage"):
        proc.select_var(2001, 2001, "Day", files, [name], "sim")


def test_combined_grid_allows_complementary_fields_at_same_times(tmp_path):
    proc = _case()
    primary = _file(tmp_path, 1, Qle=50)
    fallback = tmp_path / "alternate.nc"
    xr.Dataset({"Evap": ("time", [1e-5])}, coords={"time": [pd.Timestamp(2001, 1, 1)]}).to_netcdf(fallback)
    value = proc.select_var(2001, 2001, "Day", [primary, fallback], ["Qle"], "sim")
    np.testing.assert_allclose(value.values, [50])


@pytest.mark.parametrize("source", ["raise ImportError('helper unavailable')", "def wrong_name(): pass"])
def test_malformed_filter_is_not_treated_as_absent(tmp_path, monkeypatch, source):
    monkeypatch.setenv("OPENBENCH_CUSTOM_DIR", str(tmp_path))
    (tmp_path / "TestCalibration_filter.py").write_text(source)
    proc = _case("TestCalibration")
    with pytest.raises(RuntimeError, match="TestCalibration"):
        proc.select_var(2001, 2001, "Day", _file(tmp_path, 1, Qle=3), ["Qle"], "sim")


def test_combined_grid_can_have_fewer_fallback_than_primary_dates(tmp_path):
    proc = _case()
    primary = tmp_path / "primary.nc"
    xr.Dataset({"Qle": ("time", [45.0, 50.0])}, coords={"time": pd.date_range("2001-01-01", periods=2)}).to_netcdf(
        primary
    )
    fallback = _file(tmp_path, 1, Evap=1e-5)
    value = proc.select_var(2001, 2001, "Day", [primary, fallback], ["Qle"], "sim")
    np.testing.assert_allclose(value.values, [45, 50])
