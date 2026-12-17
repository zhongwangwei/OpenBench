import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from openbench.core._overall_diagnostics import prepare_diagnostics, write_diagnostics
from openbench.core.evaluation import Evaluation_grid
from openbench.core.scores import scores


def test_counts_weights_zero_missing_and_masks(tmp_path, caplog):
    evaluator = SimpleNamespace(casedir=tmp_path, item="Flood", ref_source="Ref", sim_source="Sim")
    # six cells with 0..5 components; the one-component cell is spatial-only.
    fields = [
        xr.DataArray([np.nan, np.nan, 0, 0, 0, 0], dims="cell"),
        xr.DataArray([np.nan, np.nan, 0, 0, 0, 0], dims="cell"),
        xr.DataArray([np.nan, np.nan, np.nan, 0, 0, 0], dims="cell"),
        xr.DataArray([np.nan, np.nan, np.nan, np.nan, 0, 0], dims="cell"),
        xr.DataArray([np.nan, 0, np.nan, np.nan, np.nan, 0], dims="cell"),
    ]
    overall = xr.DataArray([np.nan, np.nan, 0, 0, 0, 0], dims="cell")
    paired = xr.DataArray([False, True, True, True, True, True], dims="cell")
    summary = write_diagnostics(evaluator, prepare_diagnostics(fields, overall, paired))
    assert [summary["valid_component_counts"][str(i)]["count"] for i in range(6)] == [1] * 6
    assert summary["spatial_only"] == 1
    assert summary["finite_overall_incomplete"] == 3
    assert summary["paired_data_locations"] == 5
    target = next((tmp_path / "diagnostics/overall_score").iterdir())
    with xr.open_dataset(target / "component_validity.nc") as ds:
        np.testing.assert_array_equal(ds.valid_weight_sum, [0, 1, 3, 4, 5, 6])
        assert ds.nBiasScore_valid_mask[2] == 1
    assert json.loads((target / "summary.json").read_text()) == summary
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 1


def test_empty_domain(tmp_path):
    evaluator = SimpleNamespace(casedir=tmp_path, item="Flood", ref_source="Ref", sim_source="Sim")
    empty = xr.DataArray(np.array([], dtype=float), dims="cell")
    summary = write_diagnostics(evaluator, prepare_diagnostics([empty] * 5, empty, empty.astype(bool)))
    assert summary["total_locations"] == 0
    assert summary["valid_component_counts"]["5"]["fraction"] == 0


def test_repeated_diagnostics_preserve_previous_artifacts(tmp_path):
    evaluator = SimpleNamespace(casedir=tmp_path, item="Flood", ref_source="Ref", sim_source="Sim")
    valid = xr.DataArray([1.0], dims="cell")
    missing = xr.DataArray([np.nan], dims="cell")
    paired = xr.DataArray([True], dims="cell")
    write_diagnostics(evaluator, prepare_diagnostics([valid] * 5, valid, paired))
    original = next((tmp_path / "diagnostics").rglob("summary.json"))
    original_contents = original.read_bytes()

    write_diagnostics(evaluator, prepare_diagnostics([missing] * 5, missing, paired))

    assert original.read_bytes() == original_contents
    summaries = list((tmp_path / "diagnostics").rglob("summary.json"))
    assert len(summaries) == 2
    latest = next(path for path in summaries if path != original)
    assert json.loads(latest.read_text())["finite_overall"] == 0
    assert (latest.parent / "component_validity.nc").exists()


def _grid_case(tmp_path):
    evaluator = Evaluation_grid.__new__(Evaluation_grid)
    evaluator.casedir = str(tmp_path)
    evaluator.item, evaluator.ref_source, evaluator.sim_source = "Flood", "Ref", "Sim"
    evaluator.output_manager = None
    time = np.arange("2000-01", "2002-01", dtype="datetime64[M]")
    ref = xr.DataArray(
        np.stack([np.zeros(24), np.arange(24)], axis=1)[:, None, :],
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [0], "lon": [0, 1]},
    )
    return evaluator, ref + 1, ref


def test_grid_integration_preserves_score_and_only_requested_diagnostics(tmp_path):
    evaluator, sim, ref = _grid_case(tmp_path)
    sim.attrs = ref.attrs = {"units": "m3 s-1", "long_name": "discharge"}
    evaluator.process_score("nBiasScore", sim, ref)
    assert not (tmp_path / "diagnostics").exists()
    components = scores()._overall_nonspatial_components(sim, ref)
    supported = sum(np.isfinite(a).astype(int) for a, _ in components) > 0
    components.append((scores().nSpatialScore(sim, ref), 1))
    before = scores._weighted_score_components(components)[0].where(supported)
    evaluator.process_score("Overall_Score", sim, ref)
    with xr.open_dataset(next((tmp_path / "scores").glob("*Overall_Score.nc"))) as ds:
        np.testing.assert_array_equal(ds.Overall_Score, before)
        assert ds.Overall_Score.attrs["units"] == "1"
    with xr.open_dataset(next((tmp_path / "diagnostics").rglob("component_validity.nc"))) as ds:
        for field in ds.data_vars.values():
            assert field.attrs["units"] == "1"
            assert field.attrs.get("long_name") != "discharge"
    assert list((tmp_path / "diagnostics").rglob("summary.json"))


def test_overall_grid_loads_shared_dask_work_once(tmp_path):
    import dask.array as da
    from dask import delayed

    evaluator, sim, ref = _grid_case(tmp_path)
    calls = []

    @delayed
    def load_component():
        calls.append(1)
        return np.array([[0.25, np.nan]])

    field = ref.isel(time=0, drop=True).copy(data=da.from_delayed(load_component(), shape=(1, 2), dtype=float))
    evaluator._overall_score_details = lambda *_: (field, [(field, w) for w in (1, 2, 1, 1, 1)])
    evaluator.process_score("Overall_Score", sim, ref)
    assert calls == [1]
    summary = json.loads(next((tmp_path / "diagnostics").rglob("summary.json")).read_text())
    assert summary["finite_overall"] == 1


@pytest.mark.parametrize("failed_file", ["netcdf", "summary"])
def test_grid_diagnostic_write_failure_preserves_score_and_no_partial_report(
    tmp_path, monkeypatch, caplog, failed_file
):
    evaluator, sim, ref = _grid_case(tmp_path)
    original_nc = xr.Dataset.to_netcdf
    original_json = Path.write_text

    def fail_nc(ds, path, *args, **kwargs):
        if "valid_component_count" in ds:
            Path(path).write_bytes(b"partial")
            raise OSError("diagnostic write failure")
        return original_nc(ds, path, *args, **kwargs)

    def fail_summary(path, *args, **kwargs):
        if "summary" in path.name:
            path.write_bytes(b"partial")
            raise OSError("diagnostic write failure")
        return original_json(path, *args, **kwargs)

    if failed_file == "netcdf":
        monkeypatch.setattr(xr.Dataset, "to_netcdf", fail_nc)
    else:
        monkeypatch.setattr(Path, "write_text", fail_summary)

    evaluator.process_score("Overall_Score", sim, ref)
    with xr.open_dataset(next((tmp_path / "scores").glob("*Overall_Score.nc"))) as ds:
        np.testing.assert_allclose(ds.Overall_Score, scores().Overall_Score(sim, ref))
    assert "diagnostic write failure" in caplog.text
    assert not any(p.is_file() for p in (tmp_path / "diagnostics").rglob("*"))
