"""Scoring a group must preserve the independent observations and station order."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from tests.test_station_spatial_score import _station_evaluator


def _case(tmp_path):
    names = ["001", "002", "003", "004", "005", "006"]
    ev = _station_evaluator(tmp_path, ["Overall_Score", "nSpatialScore", "nBiasScore"], dict.fromkeys(names, (3, 4)))
    ev.metrics = ["bias", "RMSE", "KGESS", "correlation", "MFM", "cp"]
    ev._collect_pair_coverage = True
    stations = pd.read_csv(tmp_path / "stn_Ref_Sim_list.txt", dtype={"ID": str})
    for i, name in enumerate(names):
        for side in ("ref", "sim"):
            path = tmp_path / "data/stn_Ref_Sim" / f"Runoff_{side}_{name}_2000_2001.nc"
            data = xr.load_dataset(path)
            data["flow"] += i
            if i == 1 and side == "sim":
                data.flow.values[:] = np.nan
            if i == 2:
                data.flow.values[:] = 287.3
            if i == 3:
                data = data.assign_coords(time=data.time + np.timedelta64(366, "D"))
            if i == 4 and side == "sim":
                data.flow.values[[0, 2, 17]] = np.nan
            data.to_netcdf(path)
    return ev, stations


def test_batched_station_scores_keep_each_time_axis_and_gap(tmp_path, monkeypatch):
    ev, frame = _case(tmp_path)
    expected = [ev.make_evaluation_parallel(frame, i) for i in range(len(frame))]
    calls = []
    original = ev._kge_and_correlation

    def counted(s, o):
        calls.append(s.shape)
        return original(s, o)

    monkeypatch.setattr(ev, "_kge_and_correlation", counted)
    actual = ev._evaluate_station_batch(frame)
    assert any(len(shape) == 2 and shape[0] > 1 for shape in calls)
    assert len(actual) == len(expected)
    # DataFrame conversion rounds float64 columns but preserves zero-dimensional
    # arrays. The batch must keep the same CSV precision as the scalar path.
    from openbench.util.converttype import Convert_Type

    def exported(rows):
        return Convert_Type.convert_Frame(pd.DataFrame(rows))[["KGESS", "bias", "MFM"]].to_csv(index=False)

    assert exported(actual) == exported(expected)
    for left, right in zip(actual, expected):
        assert left.keys() == right.keys()
        for key in left:
            if key in {"_pair_coverage", "_skip_reason"}:
                assert left[key] == right[key]
            else:
                np.testing.assert_allclose(left[key], right[key], rtol=1e-14, atol=1e-15, err_msg=key)


@pytest.mark.parametrize("mode", ["plot", "custom", "unsupported"])
def test_station_batch_respects_custom_dispatch(tmp_path, mode):
    ev, _ = _case(tmp_path)
    assert ev._can_batch_stations()
    if mode == "plot":
        ev.station_plots = True
    elif mode == "custom":
        ev.RMSE = lambda *_: 4
    else:
        ev.metrics.append("custom_metric")
    assert not ev._can_batch_stations()


@pytest.mark.parametrize("tied", [True, False])
def test_batch_preserves_monthly_rounding_and_tied_peak(tmp_path, tied):
    ev, frame = _case(tmp_path)
    ev.scores += ["nPhaseScore", "nIavScore"]
    t = np.arange(730)
    time = pd.date_range("2000", periods=len(t))
    sim, ref = [xr.DataArray(1e12 + func(t * 0.2) * 1e-3, coords={"time": time}) for func in (np.sin, np.cos)]
    if tied:
        time = pd.date_range("2000", periods=731)
        sim, ref = [
            xr.DataArray(np.where(time.month.isin(months), 287.3, 287.3 - 0.05), coords={"time": time})
            for months in ([1, 6], [1])
        ]
    ev._read_station_pair = lambda *_: (sim, ref, "")
    single = ev._station_pair_metrics(sim, ref, "A")
    for row in ev._evaluate_station_batch(frame[:2]):
        for name in ("Overall_Score", "nPhaseScore", "nIavScore"):
            np.testing.assert_equal(row[name], single[name])


def test_failed_station_block_cannot_be_flattened_or_silently_dropped(tmp_path, monkeypatch):
    ev, _ = _case(tmp_path)
    ev.num_cores = 2
    monkeypatch.setattr("openbench.core.evaluation._HAS_PARALLEL_ENGINE", True)
    monkeypatch.setattr("openbench.core.evaluation.parallel_map", lambda *_args, **_kwargs: [object()])
    with pytest.raises(RuntimeError, match="invalid worker results"):
        ev.make_evaluation_P()


def test_subclass_score_override_and_extreme_float_dual_path_parity():
    from openbench.core.scores import scores

    t = np.arange(730)
    time = pd.date_range("2000", periods=len(t))
    sim = xr.DataArray(1e12 + np.sin(t * 0.2) * 1e-3, coords={"time": time})
    ref = xr.DataArray(1e12 + np.cos(t * 0.2) * 1e-3, coords={"time": time})
    sim2 = xr.DataArray(np.stack([sim.values, sim.values]), dims=("station", "time"), coords={"time": time})
    ref2 = xr.DataArray(np.stack([ref.values, ref.values]), dims=("station", "time"), coords={"time": time})
    scorer = scores()
    np.testing.assert_equal(scorer.nPhaseScore(sim2, ref2).values, np.repeat(scorer.nPhaseScore(sim, ref).values, 2))
    np.testing.assert_equal(scorer.nIavScore(sim2, ref2).values, np.repeat(scorer.nIavScore(sim, ref).values, 2))

    called = []

    class CustomScores(scores):
        def nPhaseScore(self, s, o):
            called.append("phase")
            return xr.DataArray(0.5)

    custom = CustomScores()
    custom._prepared_pair = (sim, ref)
    comps = custom._overall_nonspatial_components(sim, ref)
    assert called == ["phase"]
    assert float(comps[2][0]) == 0.5
