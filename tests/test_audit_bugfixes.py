import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from click.testing import CliRunner


def test_km_per_hour_converts_to_meters_per_second():
    import openbench.data.unit as unit_mod
    from openbench.data.unit import UnitProcessing

    unit_mod._UNIT_LOOKUP_CACHE = None
    converted, base_unit = UnitProcessing.convert_unit(np.array([3.6]), "km h-1")

    assert base_unit == "m s-1"
    assert converted == pytest.approx(np.array([1.0]))


def test_process_units_preserves_time_for_calendar_aware_month_conversion():
    from openbench.data._processing_transforms import ProcessingTransformMixin

    class Processor(ProcessingTransformMixin):
        pass

    ds = xr.Dataset(
        {"precip": ("time", [29.0])},
        coords={"time": pd.DatetimeIndex(["2020-02-15"])},
    )

    converted, new_unit = Processor().process_units(ds, "mm month-1")

    assert new_unit == "mm day-1"
    assert float(converted["precip"].isel(time=0)) == pytest.approx(1.0)
    assert "time" in converted["precip"].coords


def test_process_units_keeps_data_array_name_for_calendar_aware_month_conversion():
    from openbench.data._processing_transforms import ProcessingTransformMixin

    class Processor(ProcessingTransformMixin):
        pass

    da = xr.DataArray(
        [31.0, 29.0],
        dims="time",
        coords={"time": pd.DatetimeIndex(["2004-01-15", "2004-02-15"])},
        name="E",
        attrs={"units": "mm.month-1"},
    )

    converted, new_unit = Processor().process_units(da, "mm month-1")

    assert new_unit == "mm day-1"
    assert converted.name == "E"
    assert converted.values == pytest.approx([1.0, 1.0])
    assert da.attrs["units"] == "mm.month-1"


def test_process_units_converts_w_m2_by_item_and_warns_on_file_unit_mismatch(caplog):
    import logging

    from openbench.data import unit
    from openbench.data._processing_transforms import ProcessingTransformMixin

    class Processor(ProcessingTransformMixin):
        def __init__(self, item):
            self.item = item
            self.ref_source = "GLEAM"

    unit._FILE_UNIT_WARNINGS.clear()

    def dataset(units):
        return xr.Dataset(
            {"v": ("time", [100.0], {"units": units})},
            coords={"time": pd.DatetimeIndex(["2004-01-15"])},
        )

    heat, heat_unit = Processor("Sensible_Heat").process_units(dataset("W/m2"), "W m-2", "ref")
    evap, evap_unit = Processor("Transpiration").process_units(dataset("W m-2"), "W m-2", "ref")
    assert (heat_unit, float(heat["v"][0])) == ("w m-2", 100.0)
    assert evap_unit == "mm day-1"
    assert float(evap["v"][0]) == pytest.approx(100.0 * 86400 / 2.5e6)
    assert not caplog.records

    with caplog.at_level(logging.WARNING):
        Processor("Evapotranspiration").process_units(dataset("mm.month-1"), "mm day-1", "ref")
    assert "GLEAM: the file says units 'mm.month-1' but varunit is 'mm day-1'" in caplog.text


def test_model_catalog_resolution_time_offset_is_applied():
    from openbench.data._processing_time_adjustments import TimeAdjustmentMixin

    class Processor(TimeAdjustmentMixin):
        sim_source = "BCC_AVIM"
        sim_prefix = ""
        sim_dir = ""
        item = "Streamflow"

    ds = xr.Dataset(
        {"q": ("time", [1.0])},
        coords={"time": pd.DatetimeIndex(["2001-01-02T00:00:00"])},
    )

    adjusted = Processor().apply_model_specific_time_adjustment(ds, "sim", 2001, 2001, "Day")

    assert pd.Timestamp(adjusted.time.values[0]) == pd.Timestamp("2001-01-01T00:30:00")


def test_reference_builder_preserves_compute_and_prefix_fallback():
    from openbench.data.registry.manager import _build_reference

    ref = _build_reference(
        {
            "name": "ExampleRef",
            "description": "example",
            "data_type": "grid",
            "tim_res": "Month",
            "variables": {
                "Runoff": {
                    "varname": "runoff",
                    "varunit": "mm day-1",
                    "compute": "ds['surface'] + ds['subsurface']",
                    "prefix_fallback": ["alt_"],
                }
            },
        }
    )

    mapping = ref.variables["Total_Runoff"]
    assert mapping.compute == "ds['surface'] + ds['subsurface']"
    assert mapping.prefix_fallback == ["alt_"]


def test_cache_status_prints_resolved_regrid_cache_directory(tmp_path):
    from openbench.cli.cache import cache

    result = CliRunner().invoke(cache, ["status", "--regrid", "--dir", str(tmp_path)])

    assert result.exit_code == 0
    assert f"Regrid weight cache: {tmp_path}" in result.output
    assert "OPENBENCH_REGRID_WEIGHT_CACHE_DIR" not in result.output


def test_cp_uses_same_pairwise_nan_mask_for_numerator_and_denominator():
    from openbench.core.metrics import metrics

    obs = xr.DataArray([np.nan, 2.0, 3.0], dims="time", coords={"time": pd.date_range("2000-01-01", periods=3)})
    sim = xr.DataArray([0.0, 10.0, 3.0], dims="time", coords={"time": pd.date_range("2000-01-01", periods=3)})

    value = metrics().cp(sim, obs)

    assert float(value) == pytest.approx(1.0)


def test_cp_does_not_discard_observed_lag_when_previous_simulation_is_missing():
    from openbench.core.metrics import metrics

    time = pd.date_range("2000-01-01", periods=3)
    obs = xr.DataArray([1.0, 2.0, 4.0], dims="time", coords={"time": time})
    sim = xr.DataArray([np.nan, 3.0, 4.0], dims="time", coords={"time": time})

    assert float(metrics().cp(sim, obs)) == pytest.approx(0.8)


def test_kappa_accepts_roundoff_noise_in_integer_labels():
    from openbench.core.metrics import metrics

    time = pd.date_range("2000-01-01", periods=4)
    obs = xr.DataArray([0.0, 1.0, 1.0, 2.0], dims="time", coords={"time": time})
    sim = xr.DataArray([0.0, 1.0 + 1e-10, 2.0, 2.0 - 1e-10], dims="time", coords={"time": time})

    assert float(metrics().kappa_coeff(sim, obs)) == pytest.approx(0.6363636363636364)


def test_station_csv_and_pair_ref_regressions_are_source_guarded():
    config_source = Path("src/openbench/data/_processing_config.py").read_text(encoding="utf-8")
    evaluation_source = Path("src/openbench/core/evaluation.py").read_text(encoding="utf-8")
    preprocessing_source = Path("src/openbench/runner/preprocessing.py").read_text(encoding="utf-8")

    assert "write_file_atomic(" in config_source
    assert "_write_file_atomic(" in evaluation_source
    assert "if not os.path.exists(pair_ref):" not in preprocessing_source


def test_water_depth_units_do_not_collapse_to_annual_rate():
    import openbench.data.unit as unit_mod
    from openbench.data.unit import UnitProcessing

    unit_mod._UNIT_LOOKUP_CACHE = None
    converted, base_unit = UnitProcessing.convert_unit(np.array([2.0]), "kg m-2")
    assert base_unit == "mm"
    assert converted == pytest.approx(np.array([2.0]))

    converted_rate, rate_unit = UnitProcessing.convert_unit(np.array([1.0]), "kg/m2/s")
    assert rate_unit == "mm day-1"
    assert converted_rate == pytest.approx(np.array([86400.0]))


def test_umol_carbon_flux_alias_converts_to_daily_grams_carbon():
    import openbench.data.unit as unit_mod
    from openbench.data.unit import UnitProcessing

    unit_mod._UNIT_LOOKUP_CACHE = None
    converted, base_unit = UnitProcessing.convert_unit(np.array([1.0]), "umol/m2/s")

    assert base_unit == "gc m-2 day-1"
    assert converted == pytest.approx(np.array([12.011e-6 * 86400]))


def test_taylor_summary_uses_geometrically_consistent_crmsd_for_diagram():
    from openbench.core._comparison_taylor import _taylor_summary_statistics

    summary = _taylor_summary_statistics(
        std_sim=4.0,
        cor_sim=0.5,
        mean_crmsd=10.0,
        std_ref=2.0,
    )

    expected_diagram_crmsd = np.sqrt(4.0**2 + 2.0**2 - 2.0 * 4.0 * 2.0 * 0.5)
    assert summary.diagram_crmsd == pytest.approx(expected_diagram_crmsd)
    assert summary.mean_crmsd == pytest.approx(10.0)


def test_glob_nc_matches_uppercase_extensions(tmp_path):
    from openbench.data.coordinates import glob_nc, nc_exists

    upper = tmp_path / "CASE.NC4"
    upper.write_text("not really netcdf")

    assert glob_nc(tmp_path) == [upper]
    assert nc_exists(str(tmp_path / "CASE.nc")) == str(upper)


def test_glob_nc_does_not_hide_permission_errors(tmp_path, monkeypatch):
    from pathlib import Path

    from openbench.data.coordinates import glob_nc

    def denied(_path):
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "iterdir", denied)

    with pytest.raises(PermissionError, match="denied"):
        glob_nc(tmp_path)


def test_ubkge_uses_two_component_unbiased_form():
    from openbench.core.metrics import metrics

    time = pd.date_range("2000-01-01", periods=3)
    obs = xr.DataArray([1.0, 2.0, 3.0], dims="time", coords={"time": time})
    sim = xr.DataArray([2.0, 4.0, 6.0], dims="time", coords={"time": time})

    assert float(metrics().ubKGE(sim, obs)) == pytest.approx(0.0)


def test_accumulated_precipitation_resamples_with_sum():
    from openbench.data._processing_time_core import TimeCoreMixin

    class Processor(TimeCoreMixin):
        item = "Precipitation"
        compare_tim_res = "2D"

    data = xr.DataArray(
        [1.0, 2.0, 3.0, 4.0],
        dims="time",
        coords={"time": pd.date_range("2001-01-01", periods=4, freq="D")},
        attrs={"units": "mm"},
    )

    result = Processor()._resample_to_compare_resolution(data, "test precip")

    np.testing.assert_allclose(result.values, [3.0, 7.0])


def test_accumulated_runoff_resamples_with_sum():
    from openbench.data._processing_time_core import TimeCoreMixin

    class Processor(TimeCoreMixin):
        item = "Total_Runoff"
        compare_tim_res = "2D"

    data = xr.DataArray(
        [1.0, 2.0, 3.0, 4.0],
        dims="time",
        coords={"time": pd.date_range("2001-01-01", periods=4, freq="D")},
        attrs={"units": "mm"},
    )

    result = Processor()._resample_to_compare_resolution(data, "test runoff")

    np.testing.assert_allclose(result.values, [3.0, 7.0])


def test_accumulated_precip_alias_and_unicode_units_resample_with_sum():
    from openbench.data._processing_time_core import TimeCoreMixin

    class Processor(TimeCoreMixin):
        item = "pr"
        compare_tim_res = "2D"

    data = xr.DataArray(
        [1.0, 2.0, 3.0, 4.0],
        dims="time",
        coords={"time": pd.date_range("2001-01-01", periods=4, freq="D")},
        attrs={"units": "kg m−2"},
    )

    result = Processor()._resample_to_compare_resolution(data, "test precip alias")

    np.testing.assert_allclose(result.values, [3.0, 7.0])


def test_ambiguous_accumulation_units_fail_instead_of_silently_averaging():
    from openbench.data._processing_time_core import TimeCoreMixin

    class Processor(TimeCoreMixin):
        item = "custom_water"
        compare_tim_res = "2D"

    data = xr.DataArray(
        [1.0, 2.0],
        dims="time",
        coords={"time": pd.date_range("2001-01-01", periods=2, freq="D")},
        attrs={"units": "mm"},
    )

    with pytest.raises(ValueError, match="units 'mm' are ambiguous"):
        Processor()._resample_to_compare_resolution(data, "custom data")


def test_known_state_in_millimetres_resamples_with_mean():
    from openbench.data._processing_time_core import TimeCoreMixin

    class Processor(TimeCoreMixin):
        item = "Surface Soil Moisture"
        compare_tim_res = "2D"

    data = xr.DataArray(
        [1.0, 3.0],
        dims="time",
        coords={"time": pd.date_range("2001-01-01", periods=2, freq="D")},
        attrs={"units": "mm"},
    )

    np.testing.assert_allclose(Processor()._resample_to_compare_resolution(data, "soil moisture"), [2.0])


def test_cli_expands_reference_override_paths(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from openbench.cli.run import _expand_config_paths

    monkeypatch.setenv("OPENBENCH_TEST_ROOT", str(tmp_path))
    cfg = SimpleNamespace(
        project=SimpleNamespace(output_dir="$OPENBENCH_TEST_ROOT/out"),
        reference=SimpleNamespace(
            data_root=None,
            overrides={
                "RefA": {
                    "root_dir": "$OPENBENCH_TEST_ROOT/ref",
                    "fulllist": "$OPENBENCH_TEST_ROOT/stations.csv",
                    "variables": {"Runoff": {"fulllist": "$OPENBENCH_TEST_ROOT/runoff.csv"}},
                }
            },
        ),
        simulation={},
    )

    _expand_config_paths(cfg)

    override = cfg.reference.overrides["RefA"]
    assert override["root_dir"] == str(tmp_path / "ref")
    assert override["fulllist"] == str(tmp_path / "stations.csv")
    assert override["variables"]["Runoff"]["fulllist"] == str(tmp_path / "runoff.csv")


def test_open_dataset_decode_false_fallback_decodes_nonstandard_time(tmp_path, monkeypatch):
    from openbench.util import dataset_loader

    path = tmp_path / "bad_time.nc"
    path.write_bytes(b"placeholder")

    def fake_open_dataset(_path, **kwargs):
        if kwargs.get("decode_times") is False:
            ds = xr.Dataset({"value": ("time", [1.0])}, coords={"time": [0]})
            ds["time"].attrs["units"] = "calendar months since 2000-01-01"
            return ds
        raise ValueError("bad calendar")

    monkeypatch.setattr(dataset_loader.xr, "open_dataset", fake_open_dataset)

    ds = dataset_loader.open_dataset(str(path), use_chunking=False)

    assert ds.time.values[0] == np.datetime64("2000-01-01T00:00:00")


def test_curvilinear_xesmf_defaults_to_conservative(monkeypatch):
    from openbench.data.regrid.regrid_wgs84 import convert_to_wgs84_xesmf

    methods = []

    class FakeRegridder:
        def __init__(self, _source, target_grid, method, *, unmapped_to_nan, periodic=False):
            assert unmapped_to_nan is True
            self.target_grid = target_grid
            methods.append((method, periodic))

        def __call__(self, _data):
            return xr.DataArray(
                np.zeros((self.target_grid.sizes["lat"], self.target_grid.sizes["lon"])),
                dims=("lat", "lon"),
            )

    monkeypatch.setitem(sys.modules, "xesmf", types.SimpleNamespace(Regridder=FakeRegridder))
    ds = xr.Dataset(
        {"flux": (("y", "x"), np.ones((2, 2)))},
        coords={
            "lat": (("y", "x"), np.array([[0.0, 0.0], [1.0, 1.0]])),
            "lon": (("y", "x"), np.array([[10.0, 11.0], [10.0, 11.0]])),
        },
    )

    convert_to_wgs84_xesmf(ds, resolution=1.0)

    assert methods == [("conservative", False)]


def test_unified_mask_non_strict_uses_overlapping_times(tmp_path):
    from openbench.runner.masking import apply_unified_mask
    from openbench.util.netcdf import write_netcdf_atomic

    case_dir = tmp_path / "case"
    data_dir = case_dir / "data"
    data_dir.mkdir(parents=True)
    ref_path = data_dir / "Runoff_ref_TestRef_runoff_ref.nc"
    sim_path = data_dir / "Runoff_sim_SimA_runoff_sim.nc"

    xr.Dataset(
        {"runoff_ref": (("time", "lat", "lon"), np.ones((3, 1, 1)))},
        coords={"time": pd.date_range("2001-01-01", periods=3, freq="D"), "lat": [0.0], "lon": [10.0]},
    ).to_netcdf(ref_path)
    xr.Dataset(
        {"runoff_sim": (("time", "lat", "lon"), np.array([[[np.nan]], [[1.0]]]))},
        coords={"time": pd.date_range("2001-01-02", periods=2, freq="D"), "lat": [0.0], "lon": [10.0]},
    ).to_netcdf(sim_path)

    apply_unified_mask(
        {
            "casedir": str(case_dir),
            "ref_varname": "runoff_ref",
            "sim_varname": "runoff_sim",
            "time_alignment": "intersection",
        },
        "Runoff",
        "TestRef",
        "SimA",
        write_netcdf_atomic_fn=write_netcdf_atomic,
    )

    with xr.open_dataset(ref_path) as ds:
        values = ds["runoff_ref"].values[:, 0, 0]
    assert values.shape == (1,)
    assert values[0] == pytest.approx(1.0)


def test_unified_mask_non_strict_write_failure_is_not_success(tmp_path):
    from openbench.runner.masking import apply_unified_mask

    case_dir = tmp_path / "case"
    data_dir = case_dir / "data"
    data_dir.mkdir(parents=True)
    ref_path = data_dir / "Runoff_ref_TestRef_runoff_ref.nc"
    sim_path = data_dir / "Runoff_sim_SimA_runoff_sim.nc"

    xr.Dataset(
        {"runoff_ref": (("time", "lat", "lon"), np.ones((2, 1, 1)))},
        coords={"time": pd.date_range("2001-01-01", periods=2, freq="D"), "lat": [0.0], "lon": [10.0]},
    ).to_netcdf(ref_path)
    xr.Dataset(
        {"runoff_sim": (("time", "lat", "lon"), np.ones((2, 1, 1)))},
        coords={"time": pd.date_range("2001-01-01", periods=2, freq="D"), "lat": [0.0], "lon": [10.0]},
    ).to_netcdf(sim_path)

    def broken_writer(*args, **kwargs):
        raise RuntimeError("simulated write failure")

    with pytest.raises(RuntimeError, match="simulated write failure"):
        apply_unified_mask(
            {
                "casedir": str(case_dir),
                "ref_varname": "runoff_ref",
                "sim_varname": "runoff_sim",
                "time_alignment": "intersection",
            },
            "Runoff",
            "TestRef",
            "SimA",
            write_netcdf_atomic_fn=broken_writer,
        )


def test_input_file_signature_falls_back_to_recursive_netcdf_scan(tmp_path):
    from openbench.runner.hashing import input_file_signature

    nested = tmp_path / "2001" / "region"
    nested.mkdir(parents=True)
    nc_path = nested / "unmatched_name.NC"
    nc_path.write_bytes(b"netcdf-ish")

    signature = input_file_signature(
        {"Case_dir": str(tmp_path), "Case_prefix": "prefix", "Case_varname": "missing", "Case_suffix": "suffix"},
        "Case",
    )

    assert [Path(item["path"]).name for item in signature["files"]] == ["unmatched_name.NC"]


def test_regrid_hash_ignores_unselected_backend_environment(tmp_path):
    import openbench.config.adapter as adapter
    from openbench.config.schema import (
        EvaluationConfig,
        OpenBenchConfig,
        ProjectConfig,
        ReferenceConfig,
        SimulationEntry,
    )
    from openbench.runner.cache import EvaluationCache
    from openbench.runner.hashing import task_hash_payload

    cfg = OpenBenchConfig(
        project=ProjectConfig(name="case", output_dir=str(tmp_path), years=[2000, 2001]),
        reference=ReferenceConfig(data_root=str(tmp_path), sources={"Runoff": "TestRef"}),
        simulation={"SimA": SimulationEntry(root_dir=str(tmp_path), model="ModelA")},
        evaluation=EvaluationConfig(variables={"Runoff": {"metrics": ["bias"], "scores": ["Overall_Score"]}}),
    )
    runner_cfg = adapter.RunnerConfig(
        basename="case",
        basedir=str(tmp_path),
        evaluation_items={"Runoff": True},
        metrics=["bias"],
        scores=["Overall_Score"],
        comparisons=[],
        statistics=[],
        general={
            "syear": 2000,
            "eyear": 2001,
            "min_lat": -90,
            "max_lat": 90,
            "min_lon": -180,
            "max_lon": 180,
            "compare_tim_res": "Month",
            "compare_grid_res": 0.5,
            "compare_tzone": 0,
            "weight": "area",
            "unified_mask": False,
            "time_alignment": "intersection",
            "only_drawing": False,
            "regrid_backend": "openbench_conservative",
        },
    )
    bindings = type(
        "Bindings",
        (),
        {
            "runner_cfg": runner_cfg,
            "namelists": adapter.LegacyNamelists(
                main={"general": runner_cfg.general},
                reference={"Runoff": {"TestRef_varname": "runoff_ref"}},
                simulation={"Runoff": {"SimA_varname": "runoff_sim"}},
            ),
        },
    )()

    def digest(signature):
        return EvaluationCache.hash_config(
            task_hash_payload(
                cfg=cfg,
                bindings=bindings,
                var_name="Runoff",
                sim_source="SimA",
                ref_source="TestRef",
                metric_vars=["bias"],
                score_vars=["Overall_Score"],
                comparison_vars=[],
                statistic_vars=[],
                regrid_backend_signature_fn=lambda: signature,
            )
        )

    first = digest({"openbench_conservative": True, "cdo": {"path": "/a/cdo"}, "scipy": {"version": "1"}})
    second = digest({"openbench_conservative": True, "cdo": {"path": "/b/cdo"}, "scipy": {"version": "2"}})
    assert first == second


def test_task_hash_payload_includes_algorithm_source_fingerprint(tmp_path):
    import openbench.config.adapter as adapter
    from openbench.config.schema import (
        EvaluationConfig,
        OpenBenchConfig,
        ProjectConfig,
        ReferenceConfig,
        SimulationEntry,
    )
    from openbench.runner.hashing import (
        algorithm_source_fingerprint,
        algorithm_source_modules_for_task,
        task_hash_payload,
    )

    cfg = OpenBenchConfig(
        project=ProjectConfig(name="case", output_dir=str(tmp_path), years=[2000, 2001]),
        reference=ReferenceConfig(data_root=str(tmp_path), sources={"Runoff": "TestRef"}),
        simulation={"SimA": SimulationEntry(root_dir=str(tmp_path), model="ModelA")},
        evaluation=EvaluationConfig(variables={"Runoff": {"metrics": ["bias"], "scores": ["Overall_Score"]}}),
    )
    runner_cfg = adapter.RunnerConfig(
        basename="case",
        basedir=str(tmp_path),
        evaluation_items={"Runoff": True},
        metrics=["bias"],
        scores=["Overall_Score"],
        comparisons=[],
        statistics=[],
        general={"syear": 2000, "eyear": 2001, "regrid_backend": "openbench_conservative"},
    )
    bindings = type(
        "Bindings",
        (),
        {
            "runner_cfg": runner_cfg,
            "namelists": adapter.LegacyNamelists(
                main={"general": runner_cfg.general},
                reference={"Runoff": {"TestRef_varname": "runoff_ref"}},
                simulation={"Runoff": {"SimA_varname": "runoff_sim"}},
            ),
        },
    )()

    payload = task_hash_payload(
        cfg=cfg,
        bindings=bindings,
        var_name="Runoff",
        sim_source="SimA",
        ref_source="TestRef",
        metric_vars=["bias"],
        score_vars=["Overall_Score"],
        comparison_vars=[],
        statistic_vars=[],
    )

    source_modules = algorithm_source_modules_for_task("grid", "grid")
    assert payload["openbench"]["source_fingerprint"] == algorithm_source_fingerprint(source_modules)


def test_taylor_diagram_uses_population_std_consistent_with_crmsd():
    from openbench.core._comparison_taylor import _taylor_standard_deviation

    values = xr.DataArray([1.0, 2.0], dims="time", coords={"time": pd.date_range("2001-01-01", periods=2)})

    assert float(_taylor_standard_deviation(values)) == pytest.approx(0.5)


def test_comparison_smpi_masks_zero_variance_without_clipping_large_values():
    from openbench.core._comparison_smpi import _smpi_normalized_diff

    times = pd.date_range("2001-01-01", periods=3)
    obs = xr.DataArray(
        np.array([[1.0, 0.0], [1.0, 10.0], [1.0, 20.0]]),
        dims=("time", "site"),
        coords={"time": times, "site": ["constant", "variable"]},
    )
    sim = xr.DataArray(
        np.array([[2.0, 500.0], [2.0, 510.0], [2.0, 520.0]]),
        dims=("time", "site"),
        coords={"time": times, "site": ["constant", "variable"]},
    )

    normalized = _smpi_normalized_diff(sim, obs)

    assert np.isnan(float(normalized.sel(site="constant")))
    assert float(normalized.sel(site="variable")) > 100.0


def test_climatology_weighting_honors_explicit_daily_resolution_over_delta_inference():
    from openbench.data.climatology import ClimatologyProcessor

    processor = ClimatologyProcessor()
    times = pd.to_datetime(["2001-01-15", "2001-02-15"])
    ds = xr.Dataset({"v": ("time", [31.0, 0.0])}, coords={"time": times})

    inferred = processor.prepare_reference_climatology(ds, processor.ANNUAL_CLIMATOLOGY, 2001)
    explicit_daily = processor.prepare_reference_climatology(
        ds,
        processor.ANNUAL_CLIMATOLOGY,
        2001,
        source_tim_res="Day",
    )

    assert float(inferred["v"].isel(time=0)) != pytest.approx(15.5)
    assert float(explicit_daily["v"].isel(time=0)) == pytest.approx(15.5)


def test_vertical_coordinate_aliases_are_centralized():
    from openbench.data.coordinates import COORDINATE_MAP_WITH_VERTICAL, VERTICAL_COORDINATE_MAP

    assert COORDINATE_MAP_WITH_VERTICAL["elevation"] == "elev"
    assert COORDINATE_MAP_WITH_VERTICAL["height"] == "elev"
    assert VERTICAL_COORDINATE_MAP["altitude"] == "elev"

    for path in [
        "src/openbench/core/comparison.py",
        "src/openbench/data/_processing_base.py",
        "src/openbench/visualization/only_drawing.py",
        "src/openbench/core/statistics/Mod_Statistics.py",
    ]:
        source = Path(path).read_text(encoding="utf-8")
        assert "COORDINATE_MAP_WITH_VERTICAL" in source
        assert '"elevation": "elev"' not in source


def test_selection_ref_fallbacks_and_upper_nc4(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    import xarray as xr

    from openbench.data._processing_selection import SelectionMixin

    class Dummy(SelectionMixin):
        item = "Runoff"
        ref_source = "RefA"
        RefA_model = "RefA"
        RefA_fallbacks = [{"varname": "Q", "varunit": "kg m-2 s-1", "convert": "value * 2"}]
        ref_varunit = "mm day-1"
        compare_tim_res = "Month"

        def apply_custom_filter(self, datasource, ds, varname):
            raise KeyError("force fallback")

    path = tmp_path / "ALT_2000.NC4"
    (
        xr.Dataset({"Q": ("time", np.array([1.0]))}, coords={"time": pd.date_range("2000-01-01", periods=1)}).to_netcdf(
            path
        )
    )
    dummy = Dummy()

    assert dummy._find_data_files(str(tmp_path), "ALT_", 2000, "", "ref", ["missing"]) == [str(path)]
    da = dummy.select_var(2000, 2000, "Month", str(path), ["missing"], "ref")
    assert float(da.values[0]) == 2.0
    assert not hasattr(dummy, "ref_varname")
    assert dummy.ref_varunit == "mm day-1"
