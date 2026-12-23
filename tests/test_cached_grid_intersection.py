"""Partially cached grids still constrain the common time window."""

import pytest
import xarray as xr

from openbench.runner.local import _apply_unified_mask
from openbench.runner.preprocessing import preprocess_variable


@pytest.mark.parametrize("missing", [False, True])
def test_cached_grid_peer_constrains_rebuilt_intersection(tmp_path, monkeypatch, missing):
    data = tmp_path / "data"
    data.mkdir()

    def write(name, var, times):
        xr.Dataset({var: ("time", times)}, coords={"time": times}).to_netcdf(data / name)

    write("Runoff_ref_R_obs.nc", "obs", [1, 2, 3])
    write("Runoff_sim_A_q.nc", "q", [1, 2, 3])
    if not missing:
        write("Runoff_sim_B_flow.nc", "flow", [1, 3])
    peers = [
        {"sim_source": "A", "namelist": {"A_varname": "q"}},
        {"sim_source": "B", "namelist": {"B_varname": "flow"}},
    ]
    tasks = [
        {
            "var_name": "Runoff",
            "ref_source": "R",
            "sim_source": name,
            "cache_skipped": name != "A",
            "hash_payload": {"shared_unified_mask": {"peers": peers}},
        }
        for name in ("A", "B", "station")
    ]

    class Fake:
        def __init__(self, info):
            assert info["sim_source"] == "A"

        def prepare_source(self, role):
            pass

    monkeypatch.setattr("openbench.data.processing.DatasetProcessing", Fake)
    errors = preprocess_variable(
        "Runoff",
        tasks,
        unified_mask=False,
        time_alignment="intersection",
        build_bridge_runtime_info_fn=lambda task: dict(
            casedir=str(tmp_path), sim_source=task["sim_source"], sim_varname="q", ref_varname="obs"
        ),
        make_phase_error_fn=lambda phase, message, **kwargs: message,
        clone_or_link_ref_for_pair_fn=None,
        apply_unified_mask_fn=_apply_unified_mask,
    )
    if missing:
        assert errors and "Runoff_sim_B_flow.nc" in errors[0]
        assert tasks[0]["preprocess_failed"]
    else:
        assert not errors
        with xr.open_dataset(data / "Runoff_ref_R_obs.nc") as result:
            assert result.time.values.tolist() == [1, 3]
