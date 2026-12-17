import os
from pathlib import Path

import dask.array as da
import numpy as np
import pytest
import xarray as xr


def _grid_dataset(var="value", value=1.0):
    return xr.Dataset(
        {var: (("lat", "lon"), np.array([[value]], dtype=float))},
        coords={"lat": [0.0], "lon": [10.0]},
    )


def test_dataset_to_dataarray_uses_supported_xarray_method(monkeypatch):
    from openbench.util.netcdf import dataset_to_dataarray

    data = _grid_dataset("rain", 1.0)
    data["snow"] = 2.0
    if hasattr(xr.Dataset, "to_dataarray"):
        monkeypatch.setattr(xr.Dataset, "to_array", lambda *_: pytest.fail("Deprecated method used"), raising=False)
    result = dataset_to_dataarray(data)
    assert result.dims == ("variable", "lat", "lon")
    assert result.coords["variable"].values.tolist() == ["rain", "snow"]
    np.testing.assert_array_equal(result.values[:, 0, 0], [1.0, 2.0])


def test_dataset_to_dataarray_supports_older_xarray():
    from openbench.util.netcdf import dataset_to_dataarray

    expected = xr.DataArray([1, 2])

    class LegacyDataset:
        def to_array(self):
            return expected

    assert dataset_to_dataarray(LegacyDataset()) is expected


def test_statistics_save_result_preserves_existing_netcdf_on_write_failure(tmp_path, monkeypatch):
    import openbench.core.statistics.Mod_Statistics as stats_module

    output_dir = tmp_path / "statistics"
    target_dir = output_dir / "Mean"
    target_dir.mkdir(parents=True)
    target = target_dir / "Mean_source_output.nc"
    _grid_dataset("Mean", 1.0).to_netcdf(target)

    processor = object.__new__(stats_module.BasicProcessing)
    processor.output_dir = str(output_dir)

    def failing_to_netcdf(self, path, *args, **kwargs):
        Path(path).write_bytes(b"partial invalid netcdf")
        raise OSError("simulated write failure")

    monkeypatch.setattr(xr.Dataset, "to_netcdf", failing_to_netcdf)

    with pytest.raises(OSError, match="simulated write failure"):
        stats_module.BasicProcessing.save_result(processor, "Mean", _grid_dataset("raw", 2.0), ["source"])

    with xr.open_dataset(target) as ds:
        np.testing.assert_allclose(ds["Mean"].values, [[1.0]])
    assert not list(target_dir.glob(".Mean_source_output.nc.*.tmp.nc"))


def test_comparison_save_result_preserves_existing_netcdf_on_write_failure(tmp_path, monkeypatch):
    import openbench.core.comparison as comparison_module

    target = tmp_path / "comparison.nc"
    _grid_dataset("bias", 1.0).to_netcdf(target)

    processor = object.__new__(comparison_module.ComparisonProcessing)

    def failing_to_netcdf(self, path, *args, **kwargs):
        Path(path).write_bytes(b"partial invalid netcdf")
        raise OSError("simulated write failure")

    monkeypatch.setattr(xr.Dataset, "to_netcdf", failing_to_netcdf)

    with pytest.raises(OSError, match="simulated write failure"):
        comparison_module.ComparisonProcessing.save_result(processor, str(target), "bias", _grid_dataset("raw", 2.0))

    with xr.open_dataset(target) as ds:
        np.testing.assert_allclose(ds["bias"].values, [[1.0]])
    assert not list(tmp_path.glob(".comparison.nc.*.tmp.nc"))


def _evaluation_processor(tmp_path):
    import openbench.core.evaluation as evaluation_module

    processor = object.__new__(evaluation_module.Evaluation_grid)
    processor.casedir = str(tmp_path)
    processor.item = "Runoff"
    processor.ref_source = "TestRef"
    processor.sim_source = "SimA"
    processor.output_manager = None
    processor.bias = lambda s, o: np.array([[2.0, 3.0], [4.0, 5.0]])
    processor._overall_score_details = lambda s, o: _overall_details(np.array([[0.5, 0.6], [0.7, 0.8]]))
    return processor


def _lat_lon_array(data=None):
    return xr.DataArray(
        np.ones((2, 2), dtype=float) if data is None else data,
        coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0]},
        dims=("lat", "lon"),
    )


def _overall_details(result):
    # Stub the combined calculation used by Overall_Score diagnostics, while
    # exercising the real diagnostic writer and score output lifecycle.
    components = [(_lat_lon_array(), weight) for weight in (1, 2, 1, 1, 1)]
    return _lat_lon_array(result), components


def test_evaluation_metric_save_preserves_existing_netcdf_on_write_failure(tmp_path, monkeypatch):
    processor = _evaluation_processor(tmp_path)
    target_dir = tmp_path / "metrics"
    target_dir.mkdir()
    target = target_dir / "Runoff_ref_TestRef_sim_SimA_bias.nc"
    _grid_dataset("bias", 1.0).to_netcdf(target)

    def failing_to_netcdf(self, path, *args, **kwargs):
        Path(path).write_bytes(b"partial invalid netcdf")
        raise OSError("simulated metric write failure")

    monkeypatch.setattr(xr.DataArray, "to_netcdf", failing_to_netcdf)

    with pytest.raises(OSError, match="simulated metric write failure"):
        processor.process_metric("bias", _lat_lon_array(), _lat_lon_array())

    with xr.open_dataset(target) as ds:
        np.testing.assert_allclose(ds["bias"].values, [[1.0]])
    assert not list(target_dir.glob(".Runoff_ref_TestRef_sim_SimA_bias.nc.*.tmp.nc"))


def test_evaluation_score_save_preserves_existing_netcdf_on_write_failure(tmp_path, monkeypatch):
    processor = _evaluation_processor(tmp_path)
    target_dir = tmp_path / "scores"
    target_dir.mkdir()
    target = target_dir / "Runoff_ref_TestRef_sim_SimA_Overall_Score.nc"
    _grid_dataset("Overall_Score", 1.0).to_netcdf(target)

    def failing_to_netcdf(self, path, *args, **kwargs):
        Path(path).write_bytes(b"partial invalid netcdf")
        raise OSError("simulated score write failure")

    monkeypatch.setattr(xr.DataArray, "to_netcdf", failing_to_netcdf)

    inputs = _lat_lon_array().expand_dims(time=[np.datetime64("2000-01-01")])
    with pytest.raises(OSError, match="simulated score write failure"):
        processor.process_score("Overall_Score", inputs, inputs)

    with xr.open_dataset(target) as ds:
        np.testing.assert_allclose(ds["Overall_Score"].values, [[1.0]])
    assert not list(target_dir.glob(".Runoff_ref_TestRef_sim_SimA_Overall_Score.nc.*.tmp.nc"))
    assert not (tmp_path / "diagnostics").exists()


@pytest.mark.parametrize(
    ("method_name", "result_name", "output_name", "result"),
    [
        (
            "process_metric",
            "bias",
            "Runoff_ref_TestRef_sim_SimA_bias.nc",
            xr.DataArray(
                da.from_array(np.array([[2.0, 3.0], [4.0, 5.0]]), chunks=(1, 2)),
                coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0]},
                dims=("lat", "lon"),
            ),
        ),
        (
            "process_score",
            "Overall_Score",
            "Runoff_ref_TestRef_sim_SimA_Overall_Score.nc",
            da.from_array(np.array([[0.5, 0.6], [0.7, 0.8]]), chunks=(1, 2)),
        ),
    ],
)
def test_evaluation_netcdf_outputs_materialize_lazy_results_before_write(
    tmp_path, monkeypatch, method_name, result_name, output_name, result
):
    import openbench.core.evaluation as evaluation_module

    processor = _evaluation_processor(tmp_path)
    if result_name == "Overall_Score":
        processor._overall_score_details = lambda _s, _o: _overall_details(result)
    else:
        setattr(processor, result_name, lambda _s, _o: result)
    writes = []

    def fake_write(data, output_path, **_kwargs):
        writes.append((hasattr(data.data, "compute"), data.values.copy(), Path(output_path).name))

    monkeypatch.setattr(evaluation_module, "_write_netcdf_atomic", fake_write)

    inputs = _lat_lon_array().expand_dims(time=[np.datetime64("2000-01-01")])
    getattr(processor, method_name)(result_name, inputs, inputs)

    assert writes[0][0] is False
    assert writes[0][2] == output_name
    np.testing.assert_allclose(writes[0][1], result.compute() if hasattr(result, "compute") else result.values)


def test_core_comparison_uses_atomic_netcdf_writes_only():
    source = Path("src/openbench/core/comparison.py").read_text(encoding="utf-8")

    assert ".to_netcdf(" not in source


def test_groupby_modules_use_atomic_netcdf_writes_only():
    for path in (
        Path("src/openbench/core/climatezone_groupby.py"),
        Path("src/openbench/core/landcover_groupby.py"),
    ):
        assert ".to_netcdf(" not in path.read_text(encoding="utf-8"), str(path)


@pytest.mark.parametrize(
    "module_name",
    [
        "openbench.core.climatezone_groupby",
        "openbench.core.landcover_groupby",
    ],
)
def test_groupby_table_write_preserves_existing_csv_on_failure(tmp_path, monkeypatch, module_name):
    import importlib

    module = importlib.import_module(module_name)
    target = tmp_path / "groupby.csv"
    target.write_text("old complete table\n")
    original_write_text = Path.write_text

    def failing_write_text(path, text, *args, **kwargs):
        original_write_text(path, "partial table\n", *args, **kwargs)
        raise OSError("simulated CSV write failure")

    monkeypatch.setattr(Path, "write_text", failing_write_text)

    with pytest.raises(OSError, match="simulated CSV write failure"):
        module._write_lines_atomic(str(target), ["new complete table\n"])

    assert target.read_text(encoding="utf-8") == "old complete table\n"
    assert not list(tmp_path.glob(".groupby.csv.*.tmp.csv"))


def test_groupby_modules_use_atomic_table_writes_only():
    for path in (
        Path("src/openbench/core/climatezone_groupby.py"),
        Path("src/openbench/core/landcover_groupby.py"),
    ):
        source = path.read_text(encoding="utf-8")
        assert "with open(output_file_path" not in source, str(path)
        assert "_write_lines_atomic(" in source, str(path)


def test_cdo_remap_paths_use_closed_atomic_temp_netcdf_writes():
    for path in (
        Path("src/openbench/core/statistics/Mod_Statistics.py"),
        Path("src/openbench/data/processing.py"),
    ):
        source = path.read_text(encoding="utf-8")
        assert ".to_netcdf(" not in source, str(path)
        assert 'NamedTemporaryFile(suffix=".nc")' not in source, str(path)


def test_netcdf_compression_is_opt_in_by_environment(tmp_path, monkeypatch):
    from openbench.util.netcdf import write_netcdf_atomic

    captured = {}

    def fake_to_netcdf(self, path, *args, **kwargs):
        captured.update(kwargs)

    monkeypatch.delenv("OPENBENCH_NETCDF_COMPRESSION", raising=False)
    monkeypatch.delenv("OPENBENCH_NETCDF_COMP_LEVEL", raising=False)
    monkeypatch.setattr(xr.Dataset, "to_netcdf", fake_to_netcdf)

    write_netcdf_atomic(_grid_dataset("metric", 1.0), tmp_path / "out.nc")

    assert "encoding" not in captured


@pytest.mark.parametrize("kind", ["dataset", "dataarray"])
@pytest.mark.parametrize("distributed", [False, True])
def test_lazy_netcdf_write_uses_local_serial_scheduler(tmp_path, monkeypatch, kind, distributed):
    import openbench.util.netcdf as netcdf

    array = xr.DataArray(
        da.from_array(np.ones((2, 2)), chunks=(1, 1)),
        dims=("lat", "lon"),
        coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0]},
        name="metric",
    )
    lazy = array.to_dataset() if kind == "dataset" else array
    captured = {}

    import dask

    initial_scheduler = dask.config.get("scheduler", None)

    def fake_to_netcdf(self, path, *args, **kwargs):
        captured["compute"] = kwargs.get("compute", True)
        captured["scheduler"] = dask.config.get("scheduler", None)
        captured["lazy"] = hasattr(self["metric"].data if isinstance(self, xr.Dataset) else self.data, "compute")

    monkeypatch.setattr(netcdf, "_distributed_client_active", lambda: distributed)
    monkeypatch.setattr(type(lazy), "to_netcdf", fake_to_netcdf)

    netcdf.write_netcdf_atomic(lazy, tmp_path / "out.nc")

    assert hasattr(lazy["metric"].data if kind == "dataset" else lazy.data, "compute")
    assert captured == {"compute": True, "lazy": True, "scheduler": "synchronous"}
    assert dask.config.get("scheduler", None) == initial_scheduler


def test_distributed_netcdf_write_rejects_persisted_futures(tmp_path, monkeypatch):
    import openbench.util.netcdf as netcdf

    lazy = xr.Dataset({"metric": ("x", da.ones(2, chunks=1))})
    monkeypatch.setattr(netcdf, "_distributed_client_active", lambda: True)
    monkeypatch.setattr(netcdf, "_has_distributed_futures", lambda _data: True)

    with pytest.raises(ValueError, match="unpersisted lazy Dataset or DataArray"):
        netcdf.write_netcdf_atomic(lazy, tmp_path / "out.nc")

    assert not (tmp_path / "out.nc").exists()


def test_netcdf_write_without_distributed_client_keeps_normal_path(tmp_path, monkeypatch):
    import openbench.util.netcdf as netcdf

    captured = {}

    def fake_to_netcdf(self, path, *args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(netcdf, "_distributed_client_active", lambda: False)
    monkeypatch.setattr(xr.Dataset, "to_netcdf", fake_to_netcdf)

    netcdf.write_netcdf_atomic(_grid_dataset("metric", 1.0), tmp_path / "out.nc")

    assert "compute" not in captured


def test_netcdf_compression_defaults_to_level_one_for_numeric_variables(tmp_path, monkeypatch):
    from openbench.util.netcdf import write_netcdf_atomic

    captured = {}
    dataset = xr.Dataset(
        {
            "metric": (("lat", "lon"), np.ones((2, 2), dtype=np.float32)),
            "label": ("lat", np.array(["north", "south"], dtype=object)),
        },
        coords={"lat": [0.0, 1.0], "lon": [10.0, 11.0]},
    )

    def fake_to_netcdf(self, path, *args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setenv("OPENBENCH_NETCDF_COMPRESSION", "1")
    monkeypatch.delenv("OPENBENCH_NETCDF_COMP_LEVEL", raising=False)
    monkeypatch.setattr(xr.Dataset, "to_netcdf", fake_to_netcdf)

    write_netcdf_atomic(dataset, tmp_path / "out.nc")

    assert captured["encoding"]["metric"] == {"zlib": True, "complevel": 1, "shuffle": True}
    assert "label" not in captured["encoding"]


def test_netcdf_compression_can_be_disabled_for_intermediates(tmp_path, monkeypatch):
    from openbench.util.netcdf import write_netcdf_atomic

    captured = {}

    def fake_to_netcdf(self, path, *args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setenv("OPENBENCH_NETCDF_COMPRESSION", "1")
    monkeypatch.setenv("OPENBENCH_NETCDF_COMP_LEVEL", "4")
    monkeypatch.setattr(xr.Dataset, "to_netcdf", fake_to_netcdf)

    write_netcdf_atomic(_grid_dataset("metric", 1.0), tmp_path / "scratch.nc", compression=False)

    assert "encoding" not in captured


def test_netcdf_compression_preserves_explicit_encoding(tmp_path, monkeypatch):
    from openbench.util.netcdf import write_netcdf_atomic

    captured = {}

    def fake_to_netcdf(self, path, *args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setenv("OPENBENCH_NETCDF_COMPRESSION", "true")
    monkeypatch.setenv("OPENBENCH_NETCDF_COMP_LEVEL", "4")
    monkeypatch.setattr(xr.Dataset, "to_netcdf", fake_to_netcdf)

    write_netcdf_atomic(
        _grid_dataset("metric", 1.0),
        tmp_path / "out.nc",
        encoding={"metric": {"dtype": "float32", "complevel": 9}},
    )

    assert captured["encoding"]["metric"] == {
        "dtype": "float32",
        "complevel": 9,
        "zlib": True,
        "shuffle": True,
    }


def test_netcdf_compression_skips_netcdf3_backends(tmp_path, monkeypatch):
    from openbench.util.netcdf import write_netcdf_atomic

    captured = {}

    def fake_to_netcdf(self, path, *args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setenv("OPENBENCH_NETCDF_COMPRESSION", "1")
    monkeypatch.setattr(xr.Dataset, "to_netcdf", fake_to_netcdf)

    write_netcdf_atomic(_grid_dataset("metric", 1.0), tmp_path / "out.nc", format="NETCDF3_CLASSIC")

    assert captured == {"format": "NETCDF3_CLASSIC"}


def test_atomic_file_write_fsyncs_temp_file_and_parent_directory(tmp_path, monkeypatch):
    from openbench.util.netcdf import write_file_atomic

    fsynced = []
    opened_dirs = []
    real_open = os.open
    real_close = os.close

    def fake_fsync(fd):
        fsynced.append(fd)

    def fake_open(path, flags, *args, **kwargs):
        if Path(path) == tmp_path:
            opened_dirs.append(Path(path))
            return 987654
        return real_open(path, flags, *args, **kwargs)

    def fake_close(fd):
        if fd == 987654:
            return None
        return real_close(fd)

    monkeypatch.setattr(os, "fsync", fake_fsync)
    monkeypatch.setattr(os, "open", fake_open)
    monkeypatch.setattr(os, "close", fake_close)

    write_file_atomic(tmp_path / "out.txt", lambda p: p.write_text("ok"), suffix=".tmp")

    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "ok"
    # Directory fsync is POSIX-only (os.O_DIRECTORY); Windows skips it by design.
    if hasattr(os, "O_DIRECTORY"):
        assert len(fsynced) >= 2
        assert opened_dirs == [tmp_path]
    else:
        assert len(fsynced) >= 1
        assert opened_dirs == []


@pytest.mark.parametrize(
    ("compression", "env", "expect_zlib"), [(False, "1", False), (None, None, False), (None, "1", True)]
)
def test_netcdf_write_drops_compression_inherited_from_source(tmp_path, monkeypatch, compression, env, expect_zlib):
    import netCDF4

    from openbench.util.netcdf import write_netcdf_atomic

    source = tmp_path / "source.nc"
    xr.Dataset({"v": (("time", "x"), np.arange(20.0).reshape(4, 5))}).to_netcdf(
        source, encoding={"v": {"zlib": True, "complevel": 4, "shuffle": True}}
    )
    if env is None:
        monkeypatch.delenv("OPENBENCH_NETCDF_COMPRESSION", raising=False)
    else:
        monkeypatch.setenv("OPENBENCH_NETCDF_COMPRESSION", env)

    with xr.open_dataset(source) as ds:
        write_netcdf_atomic(ds, tmp_path / "out.nc", compression=compression)
        assert ds["v"].encoding["zlib"] is True  # caller's encoding is untouched

    with netCDF4.Dataset(tmp_path / "out.nc") as nc:
        filters = nc["v"].filters()
    assert bool(filters["zlib"]) is expect_zlib
    if expect_zlib:
        assert filters["complevel"] == 1
    with xr.open_dataset(tmp_path / "out.nc") as written:
        np.testing.assert_array_equal(written["v"].values, np.arange(20.0).reshape(4, 5))


@pytest.mark.parametrize("small", [True, False])
def test_lazy_write_closes_store_when_computation_fails(tmp_path, monkeypatch, small):
    import threading

    import dask

    from openbench.util import netcdf

    threads, closed = [], []
    close = xr.backends.NetCDF4DataStore.close

    def record_close(self, *args, **kwargs):
        closed.append(True)
        return close(self, *args, **kwargs)

    def fail():
        threads.append(threading.get_ident())
        raise ValueError("input chunk failed")

    monkeypatch.setattr(xr.backends.NetCDF4DataStore, "close", record_close)
    target = tmp_path / "original.nc"
    target.write_bytes(b"old")
    before = set(tmp_path.iterdir())
    size = 1 if small else 3_000_000
    lazy = xr.DataArray(da.from_delayed(dask.delayed(fail)(), shape=(size,), dtype="f8"), dims="x", name="v")
    with pytest.raises(ValueError, match="input chunk failed"):
        netcdf.write_netcdf_atomic(lazy, target, engine="netcdf4")
    assert threads == [threading.get_ident()]
    assert bool(closed) == (not small)
    assert target.read_bytes() == b"old"
    assert set(tmp_path.iterdir()) == before
