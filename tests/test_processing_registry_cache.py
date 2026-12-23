"""Regression tests for cached registry usage in data processing hot paths."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data.registry.schema import FallbackVar, ModelProfile, VariableMapping


def _make_processor(processing_module):
    processor = object.__new__(processing_module.BaseDatasetProcessing)
    processor.sim_source = "SimA"
    processor.ref_source = "RefA"
    processor.SimA_model = "ModelA"
    processor.RefA_model = "RefModel"
    processor.item = "Runoff"
    processor.sim_varname = ["runoff"]
    processor.ref_varname = ["runoff"]
    processor.sim_varunit = "mm"
    processor.ref_varunit = "mm"
    return processor


def _bomb_registry_manager(*args, **kwargs):
    raise AssertionError("RegistryManager should not be instantiated in processing hot paths")


class _FakeRegistry:
    def __init__(self, profile):
        self.profile = profile

    def get_model(self, model):
        if model == self.profile.name:
            return self.profile
        return None


def test_apply_model_specific_time_adjustment_uses_cached_registry(monkeypatch):
    import openbench.data.processing as processing
    import openbench.data.registry as registry_pkg
    import openbench.data.registry.manager as registry_manager

    processor = _make_processor(processing)
    ds = xr.Dataset(
        {"runoff": ("time", [1.0, 2.0])},
        coords={"time": pd.date_range("2000-01-01", periods=2, freq="D")},
    )
    profile = ModelProfile(
        name="ModelA",
        description="test model",
        variables={},
        # New nested format: top-level group ("default" or file-pattern) → resolution → offset
        time_offset={"default": {"Day": "1 days"}},
    )

    monkeypatch.setattr(registry_pkg, "RegistryManager", _bomb_registry_manager)
    monkeypatch.setattr(registry_manager, "get_registry", lambda: _FakeRegistry(profile))

    adjusted = processing.BaseDatasetProcessing.apply_model_specific_time_adjustment(
        processor, ds, "sim", 2000, 2000, "Day"
    )

    assert adjusted.time.values[0] == np.datetime64("2000-01-02T00:30:00.000000000")
    assert adjusted.time.values[1] == np.datetime64("2000-01-03T00:30:00.000000000")


def test_try_compute_from_profile_uses_cached_registry(monkeypatch):
    import openbench.data.processing as processing
    import openbench.data.registry as registry_pkg
    import openbench.data.registry.manager as registry_manager

    processor = _make_processor(processing)
    ds = xr.Dataset(
        {
            "rain": xr.DataArray(np.array([0.5, 1.0, 0.3])),
            "snow": xr.DataArray(np.array([0.1, 0.0, 0.2])),
        }
    )
    profile = ModelProfile(
        name="ModelA",
        description="test model",
        variables={
            "Runoff": VariableMapping(
                varname="runoff",
                varunit="mm",
                compute="ds['rain'] + ds['snow']",
            )
        },
    )

    monkeypatch.setattr(registry_pkg, "RegistryManager", _bomb_registry_manager)
    monkeypatch.setattr(registry_manager, "get_registry", lambda: _FakeRegistry(profile))

    result = processing.BaseDatasetProcessing._try_compute_from_profile(processor, "ModelA", ds, "sim")

    np.testing.assert_array_equal(result.values, [0.6, 1.0, 0.5])
    assert result.name == "Runoff"
    assert processor.sim_varname == ["Runoff"]
    assert processor.sim_varunit == "mm"


def test_select_var_fallback_uses_cached_registry(monkeypatch):
    import openbench.data.processing as processing
    import openbench.data.registry as registry_pkg
    import openbench.data.registry.manager as registry_manager

    processor = _make_processor(processing)
    ds = xr.Dataset({"fallback_runoff": xr.DataArray(np.array([1.0, 2.0]))})
    profile = ModelProfile(
        name="ModelA",
        description="test model",
        variables={
            "Runoff": VariableMapping(
                varname="runoff",
                varunit="mm",
                fallbacks=[FallbackVar(varname="fallback_runoff", varunit="kg", convert="value * 2")],
            )
        },
    )

    def _raise_filter_error(datasource, opened_ds, varname):
        raise KeyError("force fallback lookup")

    monkeypatch.setattr(registry_pkg, "RegistryManager", _bomb_registry_manager)
    monkeypatch.setattr(registry_manager, "get_registry", lambda: _FakeRegistry(profile))
    monkeypatch.setattr(processing.xr, "open_dataset", lambda *args, **kwargs: ds)
    monkeypatch.setattr(processing.Convert_Type, "convert_nc", lambda obj: obj)
    processor.apply_custom_filter = _raise_filter_error

    result = processing.BaseDatasetProcessing.select_var(processor, 2000, 2000, "Day", "dummy.nc", ["runoff"], "sim")

    np.testing.assert_array_equal(result.values, [2.0, 4.0])
    assert processor.sim_varname == ["runoff"]
    # convert is present, so the data is now in the PRIMARY unit (mm), not the
    # fallback's native kg — process_units must not re-convert from kg.
    assert processor.sim_varunit == "mm"


def test_select_var_fallback_conversion_can_reference_peer_variables(monkeypatch):
    import openbench.data.processing as processing
    import openbench.data.registry as registry_pkg
    import openbench.data.registry.manager as registry_manager

    processor = _make_processor(processing)
    processor.item = "Net_Ecosystem_Exchange"
    processor.sim_varname = ["f_nee"]
    processor.sim_varunit = "g m-2 s-1"
    ds = xr.Dataset(
        {
            "f_respc": xr.DataArray(np.array([2.0, 3.0])),
            "f_assim": xr.DataArray(np.array([1.0, 1.5])),
        }
    )
    profile = ModelProfile(
        name="ModelA",
        description="test model",
        variables={
            "Net_Ecosystem_Exchange": VariableMapping(
                varname="f_nee",
                varunit="g m-2 s-1",
                fallbacks=[
                    FallbackVar(
                        varname="f_respc",
                        varunit="mol m-2 s-1",
                        convert="value * 12.011 - f_assim * 12.011",
                    )
                ],
            )
        },
    )

    def _raise_filter_error(datasource, opened_ds, varname):
        raise KeyError("force fallback lookup")

    monkeypatch.setattr(registry_pkg, "RegistryManager", _bomb_registry_manager)
    monkeypatch.setattr(registry_manager, "get_registry", lambda: _FakeRegistry(profile))
    monkeypatch.setattr(processing.xr, "open_dataset", lambda *args, **kwargs: ds)
    monkeypatch.setattr(processing.Convert_Type, "convert_nc", lambda obj: obj)
    processor.apply_custom_filter = _raise_filter_error

    result = processing.BaseDatasetProcessing.select_var(processor, 2000, 2000, "Day", "dummy.nc", ["f_nee"], "sim")

    np.testing.assert_allclose(result.values, [12.011, 18.0165])
    assert processor.sim_varname == ["f_nee"]
    # The fallback convert already applied the mol→gC molar mass (×12.011), so
    # the unit driving downstream process_units must be the PRIMARY unit
    # (g m-2 s-1), NOT the fallback's native mol m-2 s-1. Using mol m-2 s-1
    # would let process_units re-apply ×12.01, inflating NEE/GPP by ~12×.
    assert processor.sim_varunit == "g m-2 s-1"
    # The derived NEE must not keep the source variable's identity/label.
    assert result.name == "Net_Ecosystem_Exchange"
    assert result.attrs.get("long_name") == "Net Ecosystem Exchange"


def test_select_var_falls_back_to_standard_item_name(monkeypatch):
    """Data files that already use the OpenBench standard variable name must be
    read directly when the model's native varname (and fallbacks) are absent.

    Mirrors the real-world case where CoLM output is pre-processed to standard
    names: NEE maps to f_nee/f_respc in the profile, but the file only contains
    'Net_Ecosystem_Exchange'. The stale adapter-resolved convert (f_respc → NEE)
    must be dropped so the already-final data is not corrupted.
    """
    import openbench.data.processing as processing
    import openbench.data.registry as registry_pkg
    import openbench.data.registry.manager as registry_manager

    processor = _make_processor(processing)
    processor.item = "Net_Ecosystem_Exchange"
    processor.sim_varname = ["f_respc"]
    processor.sim_varunit = "g m-2 s-1"
    # Adapter resolved f_respc from a probe file, leaving a stale convert behind.
    processor._fb_convert_sim = "value * 12.011 - f_assim * 12.011"
    ds = xr.Dataset(
        {
            "Net_Ecosystem_Exchange": xr.DataArray(np.array([1.5, 2.5])),
            "f_assim": xr.DataArray(np.array([100.0, 100.0])),
        }
    )
    profile = ModelProfile(
        name="ModelA",
        description="test model",
        variables={
            "Net_Ecosystem_Exchange": VariableMapping(
                varname="f_nee",
                varunit="g m-2 s-1",
                fallbacks=[
                    FallbackVar(
                        varname="f_respc",
                        varunit="mol m-2 s-1",
                        convert="value * 12.011 - f_assim * 12.011",
                    )
                ],
            )
        },
    )

    def _raise_filter_error(datasource, opened_ds, varname):
        raise KeyError("force fallback lookup")

    monkeypatch.setattr(registry_pkg, "RegistryManager", _bomb_registry_manager)
    monkeypatch.setattr(registry_manager, "get_registry", lambda: _FakeRegistry(profile))
    monkeypatch.setattr(processing.xr, "open_dataset", lambda *args, **kwargs: ds)
    monkeypatch.setattr(processing.Convert_Type, "convert_nc", lambda obj: obj)
    processor.apply_custom_filter = _raise_filter_error

    result = processing.BaseDatasetProcessing.select_var(processor, 2000, 2000, "Day", "dummy.nc", ["f_respc"], "sim")

    # Data is used verbatim — NOT run through the f_respc convert expression.
    # select_var operates on a shallow per-file reader copy, so the caller's
    # stale attribute stays untouched while the per-file copy clears it.
    np.testing.assert_array_equal(result.values, [1.5, 2.5])
    assert processor.sim_varname == ["f_respc"]
    assert processor._fb_convert_sim == "value * 12.011 - f_assim * 12.011"
    # Repeating with a standard-named variable still bypasses stale convert even without f_assim.
    result_again = processing.BaseDatasetProcessing.select_var(
        processor, 2000, 2000, "Day", "dummy.nc", ["f_respc"], "sim"
    )
    np.testing.assert_array_equal(result_again.values, [1.5, 2.5])


def test_select_var_raises_if_materialization_fails(monkeypatch):
    """select_var must not return a lazy object after closing its source dataset."""
    import pytest

    import openbench.data.processing as processing

    processor = _make_processor(processing)
    ds = xr.Dataset({"runoff": xr.DataArray(np.array([1.0, 2.0]))})

    monkeypatch.setattr(processing.xr, "open_dataset", lambda *args, **kwargs: ds)
    monkeypatch.setattr(processing.Convert_Type, "convert_nc", lambda obj: obj)
    monkeypatch.setattr(xr.DataArray, "load", lambda self, **kwargs: (_ for _ in ()).throw(OSError("load failed")))

    with pytest.raises(RuntimeError, match="Failed to materialize selected variable"):
        processing.BaseDatasetProcessing.select_var(processor, 2000, 2000, "Day", "dummy.nc", ["runoff"], "sim")


def test_select_var_closes_source_even_when_returning_loaded_dataset(monkeypatch):
    """If a filter returns the opened Dataset itself, select_var still must close the source."""
    import openbench.data.processing as processing

    processor = _make_processor(processing)
    ds = xr.Dataset({"runoff": xr.DataArray(np.array([1.0, 2.0]))})
    calls = {"close": 0}

    original_close = xr.Dataset.close

    def close_spy(self):
        calls["close"] += 1
        return original_close(self)

    processor.apply_custom_filter = lambda datasource, opened_ds, varname: opened_ds

    monkeypatch.setattr(xr.Dataset, "close", close_spy)
    monkeypatch.setattr(processing.xr, "open_dataset", lambda *args, **kwargs: ds)
    monkeypatch.setattr(processing.Convert_Type, "convert_nc", lambda obj: obj)

    result = processing.BaseDatasetProcessing.select_var(processor, 2000, 2000, "Day", "dummy.nc", ["runoff"], "sim")

    assert result is ds
    assert calls["close"] == 1


def test_processing_atomic_netcdf_write_preserves_existing_file_on_failure(tmp_path):
    """Atomic NetCDF writes should not replace a valid existing file until temp write succeeds."""
    import pytest

    import openbench.data.processing as processing

    target = tmp_path / "existing.nc"
    xr.Dataset({"value": ("time", np.array([1.0]))}).to_netcdf(target)

    class FailingWriter:
        def to_netcdf(self, path, *args, **kwargs):
            Path(path).write_bytes(b"partial invalid netcdf")
            raise OSError("simulated write failure")

    with pytest.raises(OSError, match="simulated write failure"):
        processing._write_netcdf_atomic(FailingWriter(), target)

    with xr.open_dataset(target) as ds:
        np.testing.assert_allclose(ds["value"].values, [1.0])
    assert not list(tmp_path.glob(".existing.nc.*.tmp.nc"))


def test_data_cache_raises_when_disk_store_fails():
    import pytest

    from openbench.data.cache import CacheError, DataCache

    class FailingManager:
        def set(self, key, value, level=None):
            return False

    ds = xr.Dataset({"value": ("time", np.array([1.0]))})
    data_cache = DataCache(FailingManager())

    with pytest.raises(CacheError, match="Failed to cache dataset"):
        data_cache.cache_dataset(ds, "sample")


def test_find_data_files_escapes_glob_metachars_in_prefix_suffix(tmp_path):
    """Prefix/suffix containing glob metacharacters ([, ?, *) must be matched
    literally, not interpreted as wildcards. The intentional wildcard is only
    between {year} and {suffix}.
    """
    import openbench.data.processing as processing

    # Create real files: only the literal-bracketed name should be picked
    real_file = tmp_path / "case_[v1]_2010_h0.nc"
    real_file.touch()
    decoy = tmp_path / "case_xv1y_2010_h0.nc"  # would match '[v1]' if not escaped
    decoy.touch()

    processor = _make_processor(processing)
    # Disable any prefix-fallback list lookup
    processor.SimA_prefix_fallback = None
    processor.RefA_prefix_fallback = None

    result = processing.BaseDatasetProcessing._find_data_files(
        processor,
        str(tmp_path),
        prefix="case_[v1]_",
        year=2010,
        suffix="_h0",
        datasource="sim",
    )
    # Only the literal-bracketed file should match
    assert [str(real_file)] == result, f"Expected only {real_file.name}, got: {result}"


def test_find_data_files_prefers_prefix_fallback_over_primary_for_routing_variables(
    tmp_path,
    monkeypatch,
):
    import openbench.data.processing as processing
    import openbench.data.registry as registry_pkg
    import openbench.data.registry.manager as registry_manager

    main = tmp_path / "Mediterranean_hist_2000-01.nc"
    unitcat = tmp_path / "Mediterranean_hist_unitcat_2000-01.nc"
    xr.Dataset({"f_discharge": xr.DataArray(np.array([1.0]))}).to_netcdf(main)
    xr.Dataset({"f_discharge": xr.DataArray(np.array([2.0]))}).to_netcdf(unitcat)

    processor = _make_processor(processing)
    processor.item = "Streamflow"
    processor.SimA_prefix_fallback = ["_cama_", "_unitcat_"]
    profile = ModelProfile(
        name="ModelA",
        description="test model",
        variables={
            "Streamflow": VariableMapping(
                varname="outflw",
                varunit="m3 s-1",
                fallbacks=[FallbackVar(varname="f_discharge", varunit="m3 s-1")],
            )
        },
    )

    monkeypatch.setattr(registry_pkg, "RegistryManager", _bomb_registry_manager)
    monkeypatch.setattr(registry_manager, "get_registry", lambda: _FakeRegistry(profile))

    result = processing.BaseDatasetProcessing._find_data_files(
        processor,
        str(tmp_path),
        prefix="Mediterranean_hist_",
        year=2000,
        suffix="",
        datasource="sim",
        varname=["outflw"],
    )

    assert result == [str(unitcat)]


def test_make_time_integrity_accepts_climatology_frequency():
    import openbench.data.processing as processing

    processor = _make_processor(processing)
    da = xr.DataArray(
        np.arange(12.0),
        dims=["time"],
        coords={"time": pd.date_range("2001-01-15", periods=12, freq="MS")},
        name="runoff",
    )

    result = processing.BaseDatasetProcessing.make_time_integrity(processor, da, 2001, 2001, "climatology-month", "sim")

    assert result.identical(da)


def test_remap_data_uses_configured_backend_without_silent_fallback(monkeypatch):
    import openbench.data.processing as processing

    processor = object.__new__(processing.GridDatasetProcessing)
    processor.regrid_backend = "openbench_conservative"
    processor.create_target_grid = lambda: xr.Dataset({"lat": [0.0], "lon": [0.0]})
    processor.remap_interpolate = lambda data, grid: data.copy()
    processor.remap_cdo = lambda data, grid: (_ for _ in ()).throw(AssertionError("unexpected fallback"))
    processor.remap_xesmf = lambda data, grid: (_ for _ in ()).throw(AssertionError("unexpected fallback"))
    processor.remap_basic_interpolation = lambda data, grid: (_ for _ in ()).throw(
        AssertionError("unexpected fallback")
    )

    data = xr.Dataset({"v": (("lat", "lon"), np.array([[1.0]]))}, coords={"lat": [0.0], "lon": [0.0]})
    result = processing.GridDatasetProcessing.remap_data(processor, data)

    assert result.attrs["openbench_regrid_backend"] == "openbench_conservative"
    assert result.attrs["openbench_regrid_algorithm_version"] == processing.REGRID_ALGORITHM_VERSION


def test_remap_data_fails_configured_backend_instead_of_falling_back():
    import pytest

    import openbench.data.processing as processing

    processor = object.__new__(processing.GridDatasetProcessing)
    processor.regrid_backend = "cdo_remapcon"
    processor.create_target_grid = lambda: xr.Dataset({"lat": [0.0], "lon": [0.0]})
    processor.remap_cdo = lambda data, grid: (_ for _ in ()).throw(RuntimeError("cdo unavailable"))
    processor.remap_interpolate = lambda data, grid: data

    data = xr.Dataset({"v": (("lat", "lon"), np.array([[1.0]]))}, coords={"lat": [0.0], "lon": [0.0]})
    with pytest.raises(RuntimeError, match="Configured regrid backend 'cdo_remapcon' failed"):
        processing.GridDatasetProcessing.remap_data(processor, data)


def test_find_data_files_finds_scanner_nested_date_dirs(tmp_path):
    import openbench.data.processing as processing

    nested = tmp_path / "2000" / "01"
    nested.mkdir(parents=True)
    path = nested / "Case_200001.nc"
    xr.Dataset({"runoff": xr.DataArray(np.array([1.0]))}).to_netcdf(path)

    processor = _make_processor(processing)
    processor.SimA_prefix_fallback = None

    result = processing.BaseDatasetProcessing._find_data_files(
        processor,
        str(tmp_path),
        prefix="Case_",
        year=2000,
        suffix="",
        datasource="sim",
        varname=["runoff"],
    )

    assert result == [str(path)]


def test_try_compute_from_inline_namelist_wins_over_catalog(monkeypatch):
    import openbench.data.processing as processing
    import openbench.data.registry.manager as registry_manager

    processor = _make_processor(processing)
    processor.SimA_compute = "ds['rain'] + ds['snow']"
    processor.sim_varunit = "mm d-1"
    ds = xr.Dataset({"rain": ("time", [1.0]), "snow": ("time", [2.0])})
    monkeypatch.setattr(registry_manager, "get_registry", lambda: _FakeRegistry(ModelProfile("Nope", "", {})))

    result = processing.BaseDatasetProcessing._try_compute_from_profile(processor, "ModelA", ds, "sim")

    assert float(result.values[0]) == 3.0
    assert processor.sim_varunit == "mm d-1"


def test_find_data_files_falls_back_to_compute_dependency_files(tmp_path):
    import openbench.data.processing as processing

    times = pd.date_range("2000-01-01", periods=1)
    xr.Dataset({"rain": xr.DataArray([1.0], coords={"time": times})}).to_netcdf(tmp_path / "case_h0.RAIN.2000.nc")
    xr.Dataset({"snow": xr.DataArray([2.0], coords={"time": times})}).to_netcdf(tmp_path / "case_h0.SNOW.2000.nc")

    processor = _make_processor(processing)
    processor.SimA_compute = "ds['rain'] + ds['snow']"
    processor.SimA_prefix_fallback = None

    result = processing.BaseDatasetProcessing._find_data_files(
        processor,
        str(tmp_path),
        prefix="",
        year=2000,
        suffix="",
        datasource="sim",
        varname=["Runoff"],
    )

    assert {Path(path).name for path in result} == {"case_h0.RAIN.2000.nc", "case_h0.SNOW.2000.nc"}


def test_select_var_computes_from_dependency_files_found_by_lookup(tmp_path):
    import openbench.data.processing as processing

    times = pd.date_range("2000-01-01", periods=1)
    rain = tmp_path / "case_h0.RAIN.2000.nc"
    snow = tmp_path / "case_h0.SNOW.2000.nc"
    xr.Dataset({"rain": xr.DataArray([1.0], coords={"time": times})}).to_netcdf(rain)
    xr.Dataset({"snow": xr.DataArray([2.0], coords={"time": times})}).to_netcdf(snow)

    processor = _make_processor(processing)
    processor.SimA_compute = "ds['rain'] + ds['snow']"
    processor.sim_data_type = "grid"
    processor.ref_data_type = "grid"
    processor.sim_tim_res = "Day"
    processor.compare_tim_res = "Day"
    files = processing.BaseDatasetProcessing._find_data_files(processor, str(tmp_path), "", 2000, "", "sim", ["Runoff"])

    result = processing.BaseDatasetProcessing.select_var(processor, 2000, 2000, "Day", files, ["Runoff"], "sim")

    assert result.name == "Runoff"
    assert float(result.values[0]) == 3.0


@pytest.mark.parametrize("item", ["Suspended_Sediment_Concentration", "Suspended_Sediment_Load"])
@pytest.mark.parametrize("parts", [(1, 3), (1, 2, 3, 4), (1, 2, 3)])
def test_select_var_sediment_requires_complete_size_classes(tmp_path, item, parts):
    import openbench.data.processing as processing
    from openbench.data.compute import ComputeIntegrityError
    from openbench.data.registry.manager import RegistryManager

    mapping = RegistryManager(user_dir=tmp_path / "user").get_model("CoLM2024").variables[item]
    prefix = "f_sedcon_" if item == "Suspended_Sediment_Concentration" else "f_sedout_"
    variables = {f"{prefix}{part}": ("time", [float(part)]) for part in parts}
    variables[item] = ("time", [999.0])
    path = tmp_path / "sediment.nc"
    xr.Dataset(variables, coords={"time": pd.date_range("2000-01-01", periods=1)}).to_netcdf(path)
    processor = _make_processor(processing)
    processor.item = item
    processor.SimA_compute = mapping.compute
    processor.sim_varname = [mapping.varname]
    processor.sim_data_type = processor.ref_data_type = "grid"
    processor.sim_tim_res = processor.compare_tim_res = "Day"

    if parts == (1, 2, 3):
        out = processor.select_var(2000, 2000, "Day", path, [mapping.varname], "sim")
        np.testing.assert_allclose(out.values, [6.0 * 2650])
    else:
        with pytest.raises(ComputeIntegrityError, match=prefix):
            processor.select_var(2000, 2000, "Day", path, [mapping.varname], "sim")


def test_select_var_preserves_raw_fallback_for_optional_compute_dependency(tmp_path):
    import openbench.data.processing as processing

    path = tmp_path / "runoff.nc"
    xr.Dataset({"runoff": ("time", [2.0])}, coords={"time": pd.date_range("2000-01-01", periods=1)}).to_netcdf(path)
    processor = _make_processor(processing)
    processor.SimA_compute = "ds['rain'] + ds['snow']"

    out = processor.select_var(2000, 2000, "Day", path, ["runoff"], "sim")

    np.testing.assert_allclose(out.values, [2.0])


def test_find_single_file_returns_all_undated_compute_dependencies(tmp_path):
    import openbench.data.processing as processing

    xr.Dataset({"rain": ("time", [1.0])}).to_netcdf(tmp_path / "RAIN.nc")
    xr.Dataset({"snow": ("time", [2.0])}).to_netcdf(tmp_path / "SNOW.nc")
    processor = _make_processor(processing)
    processor.SimA_compute = "ds['rain'] + ds['snow']"
    processor.SimA_prefix_fallback = None

    result = processing.BaseDatasetProcessing._find_single_file(
        processor,
        str(tmp_path),
        prefix="",
        suffix="",
        datasource="sim",
        varname=["Runoff"],
    )

    assert {Path(path).name for path in result} == {"RAIN.nc", "SNOW.nc"}


def test_find_data_files_supports_undated_files_in_month_directories(tmp_path):
    import openbench.data.processing as processing

    for month in ("2000-01", "2000-02"):
        directory = tmp_path / month
        directory.mkdir()
        xr.Dataset({"QFLX_EVAP_TOT": ("time", [1.0])}).to_netcdf(directory / "QFLX_EVAP_TOT.nc")
    processor = _make_processor(processing)
    processor.SimA_prefix_fallback = None

    result = processing.BaseDatasetProcessing._find_data_files(
        processor,
        str(tmp_path),
        prefix="QFLX_EVAP_TOT",
        year=2000,
        suffix="",
        datasource="sim",
        varname=["QFLX_EVAP_TOT"],
    )

    assert {Path(path).parent.name for path in result} == {"2000-01", "2000-02"}


def test_reference_compute_from_namelist_finds_split_dependency_files(tmp_path, monkeypatch):
    import openbench.config.adapter as adapter
    import openbench.data.processing as processing
    import openbench.data.registry.manager as registry_manager
    from openbench.config.schema import (
        EvaluationConfig,
        OpenBenchConfig,
        ProjectConfig,
        ReferenceConfig,
        SimulationEntry,
    )
    from openbench.data.registry.schema import ReferenceDataset, VariableMapping

    times = pd.date_range("2000-01-01", periods=1)
    xr.Dataset({"rain": xr.DataArray([1.0], coords={"time": times})}).to_netcdf(tmp_path / "rain_2000.nc")
    xr.Dataset({"snow": xr.DataArray([2.0], coords={"time": times})}).to_netcdf(tmp_path / "snow_2000.nc")

    ref = ReferenceDataset(
        name="SplitRef",
        description="split dependency ref",
        category="Water",
        data_type="grid",
        tim_res="Day",
        data_groupby="Single",
        timezone=0,
        years=[2000, 2000],
        root_dir=str(tmp_path),
        variables={
            "Runoff": VariableMapping(
                varname="runoff",
                varunit="mm day-1",
                compute="ds['rain'] + ds['snow']",
            )
        },
    )

    class FakeRegistry:
        last_resolve_reason = ""

        def get_reference(self, name, **_kwargs):
            return ref if name == "SplitRef" else None

        def get_resolution_variants(self, _name):
            return {}

        def get_model(self, _name):
            return None

    monkeypatch.setattr(registry_manager, "get_registry", lambda: FakeRegistry())
    cfg = OpenBenchConfig(
        project=ProjectConfig(name="case", output_dir=str(tmp_path / "out"), years=[2000, 2000]),
        evaluation=EvaluationConfig(variables=["Runoff"]),
        reference=ReferenceConfig(sources={"Runoff": "SplitRef"}),
        simulation={
            "SimA": SimulationEntry(
                model="Unknown",
                root_dir=str(tmp_path),
                variables={"Runoff": {"varname": "runoff", "varunit": "mm day-1"}},
            )
        },
    )

    _, ref_nml, _ = adapter.build_legacy_namelists(cfg)
    section = ref_nml["Runoff"]
    assert section["SplitRef_compute"] == "ds['rain'] + ds['snow']"

    processor = _make_processor(processing)
    processor.ref_source = "SplitRef"
    # Runtime info copies namelist keys under the source name, as for SplitRef_compute.
    setattr(processor, "SplitRef_compute", section["SplitRef_compute"])
    processor.ref_data_type = "grid"
    processor.ref_tim_res = "Day"
    processor.compare_tim_res = "Day"
    files = processing.BaseDatasetProcessing._find_data_files(
        processor, str(tmp_path), "", 2000, "", "ref", [section["SplitRef_varname"]]
    )

    assert {Path(path).name for path in files} == {"rain_2000.nc", "snow_2000.nc"}
    result = processing.BaseDatasetProcessing.select_var(processor, 2000, 2000, "Day", files, ["runoff"], "ref")
    assert result.name == "Runoff"
    assert float(result.values[0]) == 3.0


def _sediment_lookup(tmp_path, monkeypatch, item, files):
    import openbench.data.processing as processing
    import openbench.data.registry.manager as registry_manager
    from openbench.data.registry.manager import RegistryManager

    for name, variables in files.items():
        xr.Dataset({var: xr.DataArray(np.array([value])) for var, value in variables.items()}).to_netcdf(
            tmp_path / name
        )
    colm = RegistryManager(user_dir=tmp_path / "user").get_model("CoLM2024")
    profile = ModelProfile(name="ModelA", description="CoLM2024 sediment", variables=dict(colm.variables))
    monkeypatch.setattr(registry_manager, "get_registry", lambda: _FakeRegistry(profile))
    processor = _make_processor(processing)
    processor.item = item
    processor.SimA_prefix_fallback = list(profile.variables[item].prefix_fallback)
    return processing.BaseDatasetProcessing._find_data_files(
        processor,
        str(tmp_path),
        prefix="case_hist_",
        year=1985,
        suffix="",
        datasource="sim",
        varname=[profile.variables[item].varname],
    )


@pytest.mark.parametrize(
    ("item", "prefix"),
    [("Suspended_Sediment_Concentration", "f_sedcon_"), ("Suspended_Sediment_Load", "f_sedout_")],
)
def test_a_month_missing_size_classes_stops_instead_of_summing_part(tmp_path, monkeypatch, item, prefix):
    """January keeps class 1 in the routing file and the rest elsewhere; February is whole."""
    from openbench.data.compute import ComputeIntegrityError, execute_compute
    from openbench.data.registry.manager import RegistryManager

    files = {
        "case_hist_unitcat_1985-01.nc": {"f_discharge": 1.0, f"{prefix}1": 1.0},
        "case_hist_1985-01.nc": {f"{prefix}2": 2.0, f"{prefix}3": 3.0},
        "case_hist_unitcat_1985-02.nc": {"f_discharge": 1.0, f"{prefix}1": 1.0, f"{prefix}2": 2.0, f"{prefix}3": 3.0},
    }
    selected = _sediment_lookup(tmp_path, monkeypatch, item, files)
    compute = RegistryManager(user_dir=tmp_path / "user").get_model("CoLM2024").variables[item].compute

    # Files of a year are computed one at a time (combine_year), so each must be whole.
    by_name = {Path(path).name: path for path in selected}
    with xr.open_dataset(by_name["case_hist_unitcat_1985-02.nc"]) as february:
        np.testing.assert_allclose(execute_compute(february, compute, item).values, [6.0 * 2650])
    with xr.open_dataset(by_name["case_hist_unitcat_1985-01.nc"]) as january:
        with pytest.raises(ComputeIntegrityError, match=f"{prefix}2"):
            execute_compute(january, compute, item)


def test_sediment_lookup_ignores_files_of_other_cases(tmp_path, monkeypatch):
    """Another case with more size classes in the same tree no longer matters."""
    from openbench.data.compute import execute_compute
    from openbench.data.registry.manager import RegistryManager

    whole = {"f_discharge": 1.0, "f_sedcon_1": 1.0, "f_sedcon_2": 2.0, "f_sedcon_3": 3.0}
    files = {
        "case_hist_unitcat_1985-01.nc": whole,
        "other_hist_unitcat_1985-01.nc": {**whole, "f_sedcon_4": 4.0},
    }
    selected = _sediment_lookup(tmp_path, monkeypatch, "Suspended_Sediment_Concentration", files)
    item = "Suspended_Sediment_Concentration"
    compute = RegistryManager(user_dir=tmp_path / "user").get_model("CoLM2024").variables[item].compute

    assert selected == [str(tmp_path / "case_hist_unitcat_1985-01.nc")]
    with xr.open_dataset(selected[0]) as ds:
        np.testing.assert_allclose(execute_compute(ds, compute, item).values, [6.0 * 2650])


def test_sediment_compute_dependencies_name_every_size_class(monkeypatch, tmp_path):
    import openbench.data.processing as processing
    import openbench.data.registry.manager as registry_manager
    from openbench.data.registry.manager import RegistryManager

    colm = RegistryManager(user_dir=tmp_path).get_model("CoLM2024")
    profile = ModelProfile(name="ModelA", description="CoLM2024 sediment", variables=dict(colm.variables))
    monkeypatch.setattr(registry_manager, "get_registry", lambda: _FakeRegistry(profile))
    processor = _make_processor(processing)
    processor.item = "Suspended_Sediment_Load"

    assert processor._compute_dependency_varnames_for_file_lookup("sim") == ["f_sedout_1", "f_sedout_2", "f_sedout_3"]


@pytest.mark.parametrize("profile_compute", [False, True])
@pytest.mark.parametrize(
    "expression,error_type",
    [
        ("ds.sum_prefix('runoff_', 0)", "integrity"),
        ("ds.sum_prefix('runoff_')", "compute"),
        ("ds.sum_prefx('runoff_', 3)", "compute"),
        ("ds['runoff'] + ds['missing']", "missing"),
        ("ds.runoff + ds['missing']", "missing"),
        ("ds.get('runoff') + ds['missing']", "missing"),
    ],
)
def test_select_var_does_not_hide_failed_derivation(tmp_path, monkeypatch, profile_compute, expression, error_type):
    import openbench.data.processing as processing
    import openbench.data.registry.manager as manager
    from openbench.data.compute import ComputeError, ComputeIntegrityError, MissingComputeVariable

    path = tmp_path / "runoff.nc"
    xr.Dataset({"runoff": ("time", [2.0])}, coords={"time": pd.date_range("2000-01-01", periods=1)}).to_netcdf(path)
    processor = _make_processor(processing)
    if profile_compute:
        profile = ModelProfile(
            name="ModelA",
            description="test",
            variables={"Runoff": VariableMapping(varname="runoff", varunit="mm", compute=expression)},
        )
        monkeypatch.setattr(manager, "get_registry", lambda: _FakeRegistry(profile))
    else:
        processor.SimA_compute = expression
    expected = {
        "integrity": ComputeIntegrityError,
        "compute": ComputeError,
        "missing": MissingComputeVariable,
    }[error_type]
    with pytest.raises(expected, match=r"runoff.nc.*2000"):
        processor.select_var(2000, 2000, "Day", path, ["runoff"], "sim")


@pytest.mark.parametrize("profile_compute", [False, True])
def test_select_var_all_missing_parts_allows_standard_result(tmp_path, monkeypatch, profile_compute):
    import openbench.data.processing as processing
    import openbench.data.registry.manager as manager

    path = tmp_path / "runoff.nc"
    xr.Dataset({"Runoff": ("time", [7.0])}, coords={"time": pd.date_range("2000-01-01", periods=1)}).to_netcdf(path)
    processor = _make_processor(processing)
    expression = "ds.sum_prefix('f_runoff_', 3)"
    if profile_compute:
        profile = ModelProfile(
            name="ModelA",
            description="test",
            variables={"Runoff": VariableMapping(varname="f_runoff_1", varunit="mm", compute=expression)},
        )
        monkeypatch.setattr(manager, "get_registry", lambda: _FakeRegistry(profile))
    else:
        processor.SimA_compute = expression
    result = processor.select_var(2000, 2000, "Day", path, ["f_runoff_1"], "sim")
    np.testing.assert_allclose(result.values, [7.0])


@pytest.mark.parametrize(
    "expression",
    [
        " ds['runoff'] + ds['missing']",
        "t = ds['runoff'];\n    t + ds['missing']",
        # Computed keys hide the input from the parser; the fallback must not be trusted.
        "key = 'runoff'; ds[key] + ds['missing']",
        "ds[['runoff']]['runoff'] + ds['missing']",
    ],
)
def test_select_var_whitespace_in_compute_cannot_expose_raw_input(tmp_path, expression):
    import openbench.data.processing as processing
    from openbench.data.compute import MissingComputeVariable

    path = tmp_path / "runoff.nc"
    xr.Dataset({"runoff": ("time", [2.0])}, coords={"time": pd.date_range("2000-01-01", periods=1)}).to_netcdf(path)
    processor = _make_processor(processing)
    processor.SimA_compute = expression

    with pytest.raises(MissingComputeVariable, match=r"runoff.nc.*2000"):
        processor.select_var(2000, 2000, "Day", path, ["runoff"], "sim")


@pytest.mark.parametrize("compute", ["ds['runoff'] * 2", "ds['rain'] + ds['snow']"])
def test_select_var_filter_failure_cannot_return_raw_data(tmp_path, compute):
    import openbench.data.processing as processing

    path = tmp_path / "runoff.nc"
    xr.Dataset({"runoff": ("time", [2.0])}, coords={"time": pd.date_range("2000-01-01", periods=1)}).to_netcdf(path)
    processor = _make_processor(processing)
    processor.SimA_compute = compute

    def broken_filter(*args, **kwargs):
        raise RuntimeError("filter broke")

    processor.apply_custom_filter = broken_filter
    with pytest.raises(RuntimeError, match="filter broke"):
        processor.select_var(2000, 2000, "Day", path, ["runoff"], "sim")
