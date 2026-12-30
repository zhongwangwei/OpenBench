"""Tests for evaluation cache."""

import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from openbench.runner.cache import EvaluationCache, make_cache_key


def test_cache_miss():
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = EvaluationCache(Path(tmpdir))
        assert not cache.is_cached("key1", "hash1")


def test_cache_hit():
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = EvaluationCache(Path(tmpdir))
        cache.mark_done("key1", "hash1")
        assert cache.is_cached("key1", "hash1")


def test_cache_miss_on_hash_change():
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = EvaluationCache(Path(tmpdir))
        cache.mark_done("key1", "hash1")
        assert not cache.is_cached("key1", "hash2")


def test_cache_persistence():
    with tempfile.TemporaryDirectory() as tmpdir:
        cache1 = EvaluationCache(Path(tmpdir))
        cache1.mark_done("key1", "hash1")

        cache2 = EvaluationCache(Path(tmpdir))
        assert cache2.is_cached("key1", "hash1")


def test_cache_clear():
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = EvaluationCache(Path(tmpdir))
        cache.mark_done("key1", "hash1")
        cache.clear()
        assert not cache.is_cached("key1", "hash1")


def test_cache_key():
    key = make_cache_key("Evapotranspiration", "CoLM2024", "GLEAM_v4.2a")
    assert key.startswith("v2:")
    assert key == make_cache_key("Evapotranspiration", "CoLM2024", "GLEAM_v4.2a")


def test_cache_key_is_unambiguous_when_names_contain_separator():
    assert make_cache_key("A__B", "C", "D") != make_cache_key("A", "B__C", "D")


def test_hash_config():
    h1 = EvaluationCache.hash_config({"a": 1, "b": 2})
    h2 = EvaluationCache.hash_config({"b": 2, "a": 1})  # Same content, different order
    assert h1 == h2  # Should be same (sorted keys)

    h3 = EvaluationCache.hash_config({"a": 1, "b": 3})  # Different content
    assert h1 != h3


def test_load_preserves_corrupt_file_for_diagnostics(tmp_path):
    """A corrupted JSON cache file must be renamed to <cache>.corrupt-<ts>
    rather than silently overwritten on the next save. Preserves diagnostic
    evidence (e.g., partial write from a crashed process) for the user.
    """
    cache_file = tmp_path / ".openbench_cache.json"
    cache_file.write_text("{not valid json")
    original = cache_file.read_text(encoding="utf-8")

    cache = EvaluationCache(tmp_path)
    # Empty in-memory cache; re-evaluation expected on next run
    assert cache._cache == {}
    # Corrupted file renamed; original cache_file no longer exists
    assert not cache_file.exists()
    # Find the .corrupt sibling and verify it preserves the broken content
    corrupt_files = list(tmp_path.glob(".openbench_cache.corrupt-*"))
    assert len(corrupt_files) == 1, f"Expected one .corrupt-* file, found: {[f.name for f in corrupt_files]}"
    assert corrupt_files[0].read_text(encoding="utf-8") == original


def test_windows_file_lock_seeds_empty_lock_file_before_locking(monkeypatch, tmp_path):
    import openbench.runner.cache as cache_module

    class FakeMsvcrt:
        LK_LOCK = 1
        LK_UNLCK = 2

        def __init__(self):
            self.calls = []

        def locking(self, fileno, mode, nbytes):
            self.calls.append((mode, nbytes))

    fake_msvcrt = FakeMsvcrt()
    monkeypatch.setattr(cache_module, "_HAS_FCNTL", False)
    monkeypatch.setattr(cache_module, "_HAS_MSVCRT", True)
    monkeypatch.setattr(cache_module, "msvcrt", fake_msvcrt)

    lock_path = tmp_path / ".openbench_cache.lock"
    with cache_module._file_lock(lock_path):
        assert lock_path.stat().st_size == 1

    assert fake_msvcrt.calls == [(fake_msvcrt.LK_LOCK, 1), (fake_msvcrt.LK_UNLCK, 1)]


def test_posix_file_lock_failure_does_not_continue_without_lock(monkeypatch, tmp_path, caplog):
    import openbench.runner.cache as cache_module

    class FakeFcntl:
        LOCK_EX = 1
        LOCK_UN = 2

        def flock(self, fileno, mode):
            if mode == self.LOCK_EX:
                raise OSError("lock backend unavailable")

    monkeypatch.setattr(cache_module, "_HAS_FCNTL", True)
    monkeypatch.setattr(cache_module, "_HAS_MSVCRT", False)
    monkeypatch.setattr(cache_module, "fcntl", FakeFcntl())

    with caplog.at_level("WARNING"), pytest.raises(RuntimeError, match="failed to acquire cache lock"):
        with cache_module._file_lock(tmp_path / ".openbench_cache.lock"):
            raise AssertionError("unlocked body must not run")

    assert "fcntl.flock unavailable" in caplog.text


def test_input_file_signature_includes_ctime_ns(tmp_path):
    from openbench.runner.hashing import input_file_signature

    source_root = tmp_path / "input"
    source_root.mkdir()
    data_file = source_root / "sample.nc"
    data_file.write_bytes(b"abcdef")

    signature = input_file_signature({"Case_dir": str(source_root)}, "Case")

    assert len(signature["files"]) == 1
    assert "ctime_ns" in signature["files"][0]


def test_input_file_signature_refreshes_after_input_changes(tmp_path):
    from openbench.runner.hashing import input_file_signature

    source_root = tmp_path / "input"
    source_root.mkdir()
    data_file = source_root / "sample.nc"
    data_file.write_bytes(b"first")
    section = {"Case_dir": str(source_root)}

    first = input_file_signature(section, "Case")
    data_file.write_bytes(b"second-version")
    refreshed = input_file_signature(section, "Case")

    assert refreshed != first


def test_algorithm_source_fingerprint_tracks_runner_processing_and_comparisons():
    from openbench.runner.hashing import ALGORITHM_SOURCE_MODULES

    modules = set(ALGORITHM_SOURCE_MODULES)

    assert "openbench.core.evaluation" in modules
    assert "openbench.core._comparison_helpers" in modules
    assert "openbench.runner.masking" in modules
    assert "openbench.data._processing_grid_regrid" in modules
    assert "openbench.data.compute" in modules
    assert "openbench.data.time_coverage" in modules
    assert "openbench.data.file_lookup" in modules


def test_station_options_change_only_relevant_preprocessing_signatures(tmp_path):
    from openbench.config.schema import EvaluationConfig, OpenBenchConfig, ProjectConfig, ReferenceConfig
    from openbench.runner.hashing import task_hash_payload
    from openbench.runner.orchestration import _resume_preprocess_signature

    cfg = OpenBenchConfig(
        project=ProjectConfig(name="test", output_dir=str(tmp_path), years=[2000, 2001]),
        evaluation=EvaluationConfig(variables=["Streamflow", "Runoff"]),
        reference=ReferenceConfig(sources={}),
        simulation={},
    )
    bindings = SimpleNamespace(runner_cfg=SimpleNamespace(general={}))

    def signature(variable):
        return _resume_preprocess_signature(
            task_hash_payload(
                cfg=cfg,
                bindings=bindings,
                var_name=variable,
                sim_source="Sim",
                ref_source="Ref",
                metric_vars=[],
                score_vars=[],
                comparison_vars=[],
                statistic_vars=[],
            )
        )

    unfiltered = signature("Streamflow")
    runoff = signature("Runoff")
    cfg.project.streamflow_max_hii = 0.0
    assert signature("Streamflow") != unfiltered
    assert signature("Runoff") == runoff

    flow = signature("Streamflow")
    sediment = signature("Suspended_Sediment_Load")
    dam = signature("Dam_Inflow")
    cfg.project.cama_allocation_mode = "single"
    assert signature("Streamflow") != flow
    assert signature("Suspended_Sediment_Load") != sediment
    assert signature("Dam_Inflow") == dam
    assert signature("Runoff") == runoff


def test_station_matching_invalidates_only_its_source_in_task_and_resume(tmp_path, monkeypatch):
    import json

    from openbench.config.adapter import build_runner_bindings
    from openbench.config.schema import EvaluationConfig, OpenBenchConfig, ProjectConfig, ReferenceConfig
    from openbench.data.registry import manager
    from openbench.runner.hashing import task_hash_payload
    from openbench.runner.orchestration import _resume_signature_digest

    daily, monthly = "OpenBench_Streamflow_Daily", "OpenBench_Streamflow_Monthly"
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    registry = manager.RegistryManager(user_dir=tmp_path / "registry")
    monkeypatch.setattr(manager, "get_registry", lambda: registry)
    cfg = OpenBenchConfig(
        project=ProjectConfig(name="test", output_dir=str(tmp_path), years=[2001, 2001]),
        evaluation=EvaluationConfig(variables=["Streamflow"]),
        reference=ReferenceConfig(sources={"Streamflow": [daily, monthly]}),
        simulation={},
    )

    def signatures():
        bindings = build_runner_bindings(cfg)
        json.dumps(bindings.namelists.reference["Streamflow"], allow_nan=False)
        result = {}
        for source in (daily, monthly):
            payload = task_hash_payload(
                cfg=cfg,
                bindings=bindings,
                var_name="Streamflow",
                sim_source="Sim",
                ref_source=source,
                metric_vars=[],
                score_vars=[],
                comparison_vars=[],
                statistic_vars=[],
            )
            result[source] = EvaluationCache.hash_config(payload), _resume_signature_digest(payload)
        return result

    before = signatures()
    matching = registry.get_reference(daily).station_matching
    for field, value in (
        ("method", "direct"),
        ("area_var", "local_area"),
        ("dataset_file", "replacement.nc"),
        ("max_uparea", 5000),
    ):
        setattr(matching, field, value)
        after = signatures()
        assert after[daily][0] != before[daily][0]
        assert after[daily][1] != before[daily][1]
        assert after[monthly] == before[monthly]
        before = after


def test_source_specific_section_does_not_capture_longer_source_name():
    from openbench.runner.hashing import source_specific_section

    section = {
        "LAI_Yuan2011_varname": "lai",
        "LAI_Yuan2011_8Day_varname": "lai_8day",
    }

    assert source_specific_section(
        section,
        "LAI_Yuan2011",
        all_sources=["LAI_Yuan2011", "LAI_Yuan2011_8Day"],
    ) == {"LAI_Yuan2011_varname": "lai"}


def test_unified_mask_missing_inputs_raise(tmp_path):
    import openbench.runner.masking as masking_module

    info = {
        "casedir": str(tmp_path),
        "ref_varname": "ref",
        "sim_varname": "sim",
        "time_alignment": "intersection",
    }

    with pytest.raises(FileNotFoundError, match="Unified mask input file not found"):
        masking_module.apply_unified_mask(
            info,
            "GPP",
            "RefA",
            "SimA",
            write_netcdf_atomic_fn=lambda *args, **kwargs: None,
        )


def test_unified_mask_keeps_chunked_data_lazy_until_writer(tmp_path, monkeypatch):
    import dask.array as da
    import xarray as xr
    from dask.base import is_dask_collection

    import openbench.runner.masking as masking_module
    from openbench.util._nc_paths import NETCDF_IO_LOCK

    ref_path = tmp_path / "data" / "GPP_ref_RefA_ref.nc"
    sim_path = tmp_path / "data" / "GPP_sim_SimA_sim.nc"
    ref_path.parent.mkdir()
    ref_path.touch()
    sim_path.touch()
    coords = {"time": [0, 1], "lat": [0.0], "lon": [0.0]}

    states = {"ref": "closed", "sim": "closed"}

    def dataset(name, values):
        states[name] = "open"
        result = xr.DataArray(
            da.from_array(values, chunks=(1, 1, 1)),
            coords=coords,
            dims=("time", "lat", "lon"),
            name=name,
        ).to_dataset()
        result.set_close(lambda: states.__setitem__(name, "closed"))
        return result

    open_calls = []

    def open_dataset(path, **kwargs):
        open_calls.append(kwargs)
        if str(path) == str(ref_path):
            return dataset("ref", [[[1.0]], [[2.0]]])
        return dataset("sim", [[[1.0]], [[float("nan")]]])

    monkeypatch.setattr(xr, "open_dataset", open_dataset)
    observed = {}

    def writer(data, *_args, **_kwargs):
        observed["lazy"] = is_dask_collection(data.data)
        observed["values"] = data.compute().values
        Path(_args[0]).write_bytes(b"masked")

    real_replace = masking_module.os.replace

    def replace_after_close(source, target):
        assert states == {"ref": "closed", "sim": "closed"}
        real_replace(source, target)

    monkeypatch.setattr(masking_module.os, "replace", replace_after_close)

    masking_module.apply_unified_mask(
        {
            "casedir": str(tmp_path),
            "ref_varname": "ref",
            "sim_varname": "sim",
            "time_alignment": "intersection",
        },
        "GPP",
        "RefA",
        "SimA",
        write_netcdf_atomic_fn=writer,
    )

    assert observed["lazy"] is True
    assert open_calls == [{"chunks": "auto", "decode_timedelta": False, "lock": NETCDF_IO_LOCK}] * 2
    assert ref_path.read_bytes() == b"masked"
    assert observed["values"].shape == (1, 1, 1)
    assert observed["values"][0, 0, 0] == 1.0


def test_unified_mask_batches_sibling_sims_into_one_ref_write(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    import xarray as xr

    import openbench.runner.masking as masking_module

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    times = pd.date_range("2001-01-01", periods=2, freq="D")
    xr.Dataset(
        {"ref": (("time", "lat", "lon"), np.ones((2, 2, 2)))},
        coords={"time": times, "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
    ).to_netcdf(data_dir / "GPP_ref_Ref_ref.nc")
    nan_cells = [(0, 0, 0), (0, 0, 1), (1, 1, 0), (1, 1, 1)]
    for idx, cell in enumerate(nan_cells):
        values = np.ones((2, 2, 2))
        values[cell] = np.nan
        xr.Dataset(
            {f"sim{idx}": (("time", "lat", "lon"), values)},
            coords={"time": times, "lat": [0.0, 1.0], "lon": [10.0, 11.0]},
        ).to_netcdf(data_dir / f"GPP_sim_Sim{idx}_sim{idx}.nc")

    writes = []

    def writer(data, path, **_kwargs):
        writes.append(data.compute().values)
        Path(path).write_bytes(b"masked")

    masking_module.apply_unified_mask(
        {"casedir": str(tmp_path), "ref_varname": "ref", "time_alignment": "intersection"},
        "GPP",
        "Ref",
        [(f"Sim{idx}", f"sim{idx}") for idx in range(4)],
        write_netcdf_atomic_fn=writer,
    )

    assert len(writes) == 1
    assert np.isnan(writes[0]).sum() == 4


def test_unified_mask_batch_without_spatial_mask_writes_global_time_intersection_once(tmp_path):
    import numpy as np
    import pandas as pd
    import xarray as xr

    import openbench.runner.masking as masking_module

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    times = pd.date_range("2001-01-01", periods=4, freq="D")
    xr.Dataset(
        {"ref": (("time", "lat", "lon"), np.ones((4, 2, 3)))},
        coords={"time": times, "lat": [0.0, 1.0], "lon": [10.0, 11.0, 12.0]},
    ).to_netcdf(data_dir / "GPP_ref_Ref_ref.nc")
    sim_inputs = {
        "A": (times[:3], [0.0], [10.0, 11.0]),
        "B": (times[1:], [1.0], [11.0, 12.0]),
    }
    for sim, (sim_times, lat, lon) in sim_inputs.items():
        xr.Dataset(
            {"sim": (("time", "lat", "lon"), np.ones((3, len(lat), len(lon))))},
            coords={"time": sim_times, "lat": lat, "lon": lon},
        ).to_netcdf(data_dir / f"GPP_sim_Sim{sim}_sim.nc")

    writes = []

    def writer(data, path, **_kwargs):
        writes.append(data.compute())
        Path(path).write_bytes(b"masked")

    masking_module.apply_unified_mask(
        {"casedir": str(tmp_path), "ref_varname": "ref", "sim_varname": "sim", "time_alignment": "intersection"},
        "GPP",
        "Ref",
        ["SimA", "SimB"],
        write_netcdf_atomic_fn=writer,
        apply_spatial_mask=False,
    )

    assert len(writes) == 1
    assert list(writes[0]["time"].values) == list(times[1:3].values)
    assert writes[0].sizes == {"time": 2, "lat": 2, "lon": 3}


def test_unified_mask_batch_matches_sequential_for_spatial_coordinate_mismatch(tmp_path):
    import numpy as np
    import xarray as xr

    import openbench.runner.masking as masking_module
    from openbench.util.netcdf import write_netcdf_atomic

    coords_ref = {"time": [0], "lat": [0.0, 1.0], "lon": [10.0, 11.0, 12.0]}
    coords_sim1 = {"time": [0], "lat": [0.0, 1.0], "lon": [10.0, 11.0]}
    coords_sim2 = {"time": [0], "lat": [1.0], "lon": [11.0, 12.0]}

    def write_inputs(case):
        data_dir = case / "data"
        data_dir.mkdir(parents=True)
        xr.Dataset(
            {"ref": (("time", "lat", "lon"), np.arange(6.0).reshape(1, 2, 3))},
            coords=coords_ref,
        ).to_netcdf(data_dir / "GPP_ref_Ref_ref.nc")
        xr.Dataset(
            {"sim": (("time", "lat", "lon"), np.ones((1, 2, 2)))},
            coords=coords_sim1,
        ).to_netcdf(data_dir / "GPP_sim_Sim1_sim.nc")
        xr.Dataset(
            {"sim": (("time", "lat", "lon"), np.ones((1, 1, 2)))},
            coords=coords_sim2,
        ).to_netcdf(data_dir / "GPP_sim_Sim2_sim.nc")

    sequential_case = tmp_path / "sequential"
    batch_case = tmp_path / "batch"
    write_inputs(sequential_case)
    write_inputs(batch_case)

    info = {"ref_varname": "ref", "sim_varname": "sim", "time_alignment": "intersection"}
    for sim in ("Sim1", "Sim2"):
        masking_module.apply_unified_mask(
            {**info, "casedir": str(sequential_case)},
            "GPP",
            "Ref",
            sim,
            write_netcdf_atomic_fn=write_netcdf_atomic,
        )
    masking_module.apply_unified_mask(
        {**info, "casedir": str(batch_case)},
        "GPP",
        "Ref",
        ["Sim1", "Sim2"],
        write_netcdf_atomic_fn=write_netcdf_atomic,
    )

    with xr.open_dataset(sequential_case / "data" / "GPP_ref_Ref_ref.nc") as old_ds:
        old = old_ds.load()
    with xr.open_dataset(batch_case / "data" / "GPP_ref_Ref_ref.nc") as new_ds:
        new = new_ds.load()
    xr.testing.assert_identical(new, old)
    assert old.sizes == {"time": 1, "lat": 1, "lon": 1}


@pytest.mark.parametrize("changed_module", ["openbench.data.compute", "openbench.data.file_lookup"])
def test_algorithm_fingerprint_changes_with_compute_and_lookup(monkeypatch, changed_module):
    from openbench.runner import hashing

    sources = {}
    monkeypatch.setattr(hashing.importlib, "import_module", lambda name: name)
    monkeypatch.setattr(hashing.inspect, "getsource", lambda name: sources.get(name, "original"))
    hashing.algorithm_source_fingerprint.cache_clear()
    try:
        before = hashing.algorithm_source_fingerprint()
        sources[changed_module] = "updated"
        hashing.algorithm_source_fingerprint.cache_clear()
        assert hashing.algorithm_source_fingerprint() != before
    finally:
        hashing.algorithm_source_fingerprint.cache_clear()


def test_hashing_tracks_common_stations_and_merged_station_index():
    from openbench.runner.hashing import (
        ALGORITHM_SOURCE_MODULES,
        COMMON_ALGORITHM_SOURCE_MODULES,
        STATION_ALGORITHM_SOURCE_MODULES,
    )

    assert "openbench.core._comparison_stations" in COMMON_ALGORITHM_SOURCE_MODULES
    assert "openbench.core._comparison_stations" in ALGORITHM_SOURCE_MODULES
    assert "openbench.util.station_ids" in COMMON_ALGORITHM_SOURCE_MODULES
    assert "openbench.util.station_ids" in ALGORITHM_SOURCE_MODULES
    assert "openbench.data.merged_station_index" in STATION_ALGORITHM_SOURCE_MODULES
    assert "openbench.data.merged_station_index" in ALGORITHM_SOURCE_MODULES


def test_hashing_tracks_mpas_modules():
    from openbench.runner.hashing import ALGORITHM_SOURCE_MODULES

    for name in (
        "openbench.data.mpas",
        "openbench.data.mpas_discovery",
        "openbench.data.mpas_mesh",
        "openbench.data.mpas_monthly",
        "openbench.data.mpas_output",
        "openbench.data.mpas_river",
        "openbench.data.mpas_wind",
    ):
        assert name in ALGORITHM_SOURCE_MODULES
