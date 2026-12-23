"""Compare in-memory station scoring against the ordinary evaluation path."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data.station_missing import StationDataUnavailable
from tests.test_station_spatial_score import _run_and_read, _station_evaluator


def test_in_memory_station_scores_match_full_evaluation(tmp_path, monkeypatch):
    values = {"A": (10.0, 12.0), "B": (20.0, 18.0), "C": (30.0, 33.0)}
    ev = _station_evaluator(tmp_path, ["nSpatialScore", "Overall_Score"], values)
    ev.metrics = ["bias", "RMSE", "correlation"]
    full = _run_and_read(ev, tmp_path, monkeypatch)
    frame = []
    for site in values:
        folder = tmp_path / "data/stn_Ref_Sim"
        with (
            xr.open_dataset(folder / f"Runoff_sim_{site}_2000_2001.nc") as sim,
            xr.open_dataset(folder / f"Runoff_ref_{site}_2000_2001.nc") as obs,
        ):
            frame.append({"ID": site, **ev._station_pair_metrics(sim.flow, obs.flow, site)})
    result = pd.DataFrame(frame)
    ev._finish_station_scores(result)
    assert not any(key.startswith("_") for key in result)
    assert result.ID.tolist() == list(values)
    for name in ev.metrics + ev.scores:
        np.testing.assert_allclose(result[name], full[name], rtol=1e-6)


def test_station_metrics_use_common_mask_and_release_pair(tmp_path):
    ev = _station_evaluator(tmp_path, [], {"A": (1.0, 1.0)})
    ev.metrics = ["bias"]
    sim = xr.DataArray([1.0, 100.0, 3.0], dims="time")
    ref = xr.DataArray([1.0, np.nan, 5.0], dims="time")
    assert ev._station_pair_metrics(sim, ref, "A")["bias"] == pytest.approx(-1.0)
    assert ev._prepared_pair is None
    with pytest.raises(StationDataUnavailable):
        ev._station_pair_metrics(sim, ref * np.nan, "A")
    assert ev._prepared_pair is None
