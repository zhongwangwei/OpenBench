"""CoLM's routed inflow may differ from the total inflow reported by a reservoir."""

import pandas as pd
import pytest
import xarray as xr

from tests.test_station_partial_success import _evaluator


def test_inflow_warning_keeps_native_ids_scores_and_real_zeros(tmp_path, monkeypatch, caplog):
    ev, directory = _evaluator(tmp_path, monkeypatch)
    ev.item = "Dam_Inflow"
    ev.sim_varname = ["qresv_in"]
    for name, sim, obs in (
        ("A", [0, 0, 9], [1, 3, float("nan")]),
        ("B", [0, 0, 0], [0, 0, 0]),
        ("C", [0, 1, 0], [3, 0, 0]),
    ):
        for role, field, values in (("sim", "qresv_in", sim), ("ref", "flow", obs)):
            xr.Dataset(
                {field: ("time", values)},
                coords={"time": pd.date_range("2000-01-01", periods=3)},
                attrs={"native_id": f"0{name}"},
            ).to_netcdf(directory / f"Dam_Inflow_{role}_{name}_2000_2000.nc")
    ev.make_evaluation_P()
    frame = pd.read_csv(tmp_path / "metrics/Dam_Inflow_stn_Ref_Sim_evaluations.csv")
    status = pd.read_csv(directory / "Dam_Inflow_evaluation_status.csv")
    assert status.status.tolist() == ["ok"] * 3
    assert frame.bias.tolist() == pytest.approx([-2, 0, -2 / 3])
    assert status.qresv_in_native_id.tolist() == ["0A", "0B", "0C"]
    for df in [frame, status]:
        assert df.qresv_in_zero_with_positive_obs.tolist() == [True, False, False]
    assert "upstream reservoir releases" in caplog.text
    assert "1 of 3" in caplog.text
    # The same evaluator scores restricted common dates, which can change the flag.
    paired = ev._station_pair_metrics(xr.DataArray([0.0, 1.0], dims="time"), xr.DataArray([1.0, 2.0], dims="time"), "A")
    assert not paired["qresv_in_zero_with_positive_obs"]
    ev.sim_varname = ["daminf"]
    assert "qresv_in_zero_with_positive_obs" not in ev._station_pair_metrics(
        xr.DataArray([0.0, 0.0], dims="time"), xr.DataArray([1.0, 2.0], dims="time"), "A"
    )


def test_common_dates_recompute_diagnostic_and_preserve_id_on_redraw(tmp_path):
    from types import SimpleNamespace

    from openbench.core._comparison_helpers import _station_evaluation_frame
    from openbench.core._comparison_stations import common_station_comparisons

    item = "Dam_Inflow"
    models = ["A", "B"]
    sim = {"general": {"Dam_Inflow_sim_source": models}, item: {}}
    ref = {"general": {"Dam_Inflow_ref_source": "Obs"}, item: {"Obs_data_type": "stn", "Obs_varname": "obs"}}
    (tmp_path / "metrics").mkdir()
    for model, series in zip(models, [[0.0, 0.0, 1.0], [1.0, 2.0, float("nan")]], strict=True):
        sim[item].update({model + "_varname": "qresv_in", model + "_data_type": "grid"})
        folder = tmp_path / "data" / f"stn_Obs_{model}"
        folder.mkdir(parents=True)
        row = dict(
            ID="055", use_syear=2001, use_eyear=2001, qresv_in_native_id="007", qresv_in_zero_with_positive_obs=False
        )
        pd.DataFrame([dict(row, bias=0.0)]).to_csv(
            tmp_path / "metrics" / f"Dam_Inflow_stn_Obs_{model}_evaluations.csv", index=False
        )
        if model == "A":
            pd.DataFrame([dict(row, status="ok", reason="")]).to_csv(
                folder / "Dam_Inflow_evaluation_status.csv", index=False
            )
        for role, field, values in (("sim", "qresv_in", series), ("ref", "obs", [1.0, 2.0, 3.0])):
            xr.Dataset({field: ("time", values)}, coords={"time": pd.date_range("2001-01-01", periods=3)}).to_netcdf(
                folder / f"Dam_Inflow_{role}_055_2001_2001.nc"
            )
    handler = SimpleNamespace(compare_tim_res="Day")
    context = SimpleNamespace(
        namelists=SimpleNamespace(simulation=sim, reference=ref, main={"general": {}}),
        metric_vars=["bias"],
        score_vars=[],
    )
    for redraw in (False, True):
        with common_station_comparisons(handler, context, tmp_path, [item], redraw=redraw):
            for model in models:
                frame = _station_evaluation_frame(tmp_path, item, "Obs", model)
                assert frame.qresv_in_native_id.tolist() == ["007"]
                assert frame.qresv_in_zero_with_positive_obs.tolist() == [model == "A"]
    assert _station_evaluation_frame(tmp_path, item, "Obs", "A").qresv_in_zero_with_positive_obs.tolist() == [False]
