"""Intersection masks should not reread simulations that fit the mask budget."""

from collections import Counter
from pathlib import Path

import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr

from openbench.runner import masking


@pytest.mark.parametrize("sources", [["A"], ["A", "B"]])
@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("budget", [5, 6])
def test_intersection_reads_simulations_once_within_budget(tmp_path, monkeypatch, sources, partial, budget):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    reads = Counter()

    @dask.delayed
    def read(name):
        reads[name] += 1
        values = np.ones((3, 2), dtype="float32")
        if name == sources[-1]:
            values[0, 1] = np.nan
            if partial:
                values[1, :] = np.nan
        return values

    files = {}
    for name in ["Ref", *sources]:
        role = "ref" if name == "Ref" else "sim"
        path = data_dir / f"GPP_{role}_{name}_v.nc"
        path.touch()
        files[str(path)] = xr.Dataset(
            {"v": (("time", "lat"), da.from_delayed(read(name), shape=(3, 2), dtype="float32"))},
            coords={"time": [1, 2, 3], "lat": [0.0, 1.0]},
        )

    def write(field, path, **_):
        assert field.chunks is not None
        expected = [[1, np.nan], [1, 1]] if partial else [[1, np.nan], [1, 1], [1, 1]]
        np.testing.assert_equal(field.values, expected)
        np.testing.assert_equal(field.time.values, [1, 3] if partial else [1, 2, 3])
        Path(path).write_bytes(b"ok")

    monkeypatch.setattr(xr, "open_dataset", lambda path, **_: files[path])
    monkeypatch.setattr(masking, "_MASK_CACHE_BYTES", budget)
    with dask.config.set(scheduler="synchronous"):
        masking.apply_unified_mask(
            {"casedir": tmp_path, "ref_varname": "v", "sim_varname": "v"},
            "GPP",
            "Ref",
            sources,
            write_netcdf_atomic_fn=write,
        )
    assert all(reads[name] == (1 if budget >= 6 else 2) for name in sources), reads


@pytest.mark.parametrize("budget", [0, 6])
def test_no_finite_intersection_still_raises(monkeypatch, budget):
    monkeypatch.setattr(masking, "_MASK_CACHE_BYTES", budget)
    reference = xr.DataArray(da.ones((3, 2), chunks=(1, 2)), dims=("time", "lat"))
    with pytest.raises(ValueError, match="no overlapping finite timestamps for GPP"):
        masking._mask_intersection(reference, reference < 0, "GPP")


@pytest.mark.parametrize("budget", [0, 6])
def test_windows_mask_reductions_keep_file_handles_in_the_writer_process(monkeypatch, budget):
    from types import SimpleNamespace

    def remote_scheduler(*args, **kwargs):
        pytest.fail("a remote worker could retain the reference file across os.replace")

    monkeypatch.setattr(masking, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(masking, "_MASK_CACHE_BYTES", budget)
    ref = xr.DataArray(da.arange(6, chunks=2).reshape((3, 2)), dims=("time", "lat"))
    with dask.config.set(scheduler=remote_scheduler):
        result = masking._mask_intersection(ref, ref >= 3, "GPP")
        assert dask.config.get("scheduler") is remote_scheduler
    assert result.chunks is not None
    np.testing.assert_equal(result.values, [[np.nan, 3], [4, 5]])
