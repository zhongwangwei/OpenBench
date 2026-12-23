"""Native reader clocks must stay aligned with records through ordinary processing."""

from types import SimpleNamespace

import pandas as pd
import pytest
import xarray as xr

from openbench.data._processing_time_adjustments import TimeAdjustmentMixin
from openbench.data.cama import Layout
from openbench.data.time_position import apply_time_position, get_time_position


@pytest.mark.parametrize("hours", [1, 6, 24])
@pytest.mark.parametrize("leap", [False, True])
def test_native_time_has_one_center_per_record(hours, leap):
    per_day = 24 // hours
    layout = Layout([], [], 0.25, hours, (365 + leap) * per_day, 2000)
    times = layout.time()
    half_step = pd.Timedelta(hours=hours / 2)
    assert len(times) == layout.count
    assert times[0] == pd.Timestamp("2000-01-01") + half_step
    assert times[(59 + leap) * per_day] == pd.Timestamp("2000-03-01") + half_step
    assert times[-1] == pd.Timestamp("2001-01-01") - half_step


@pytest.mark.parametrize("fmt", ["nc", "bin"])
def test_native_clock_is_resolved_only_for_simulation(fmt):
    handler = SimpleNamespace(sim_source="flow", flow_cama_format=fmt, ref_source="obs")
    assert get_time_position(handler, "sim") == "center"
    assert get_time_position(handler, "ref") == "auto"


def test_centered_output_skips_legacy_adjustment():
    handler = SimpleNamespace(sim_source="prepared", prepared_time_position="center")
    ds = xr.Dataset(coords={"time": pd.date_range("2000-01-15", periods=2, freq="D")})
    position = get_time_position(handler, "sim")
    assert apply_time_position(ds, position=position, tim_res="Day") is ds
    assert TimeAdjustmentMixin.apply_model_specific_time_adjustment(handler, ds, "sim", 2000, 2000, "Day") is ds


@pytest.mark.parametrize("cadence", ["Day", "Month"])
def test_prepared_mpas_clock_replaces_raw_case_position(tmp_path, monkeypatch, cadence):
    import numpy as np

    from openbench.config.adapter import simulation_file_layout
    from openbench.config.schema import SimulationEntry
    from openbench.data import mpas

    path = tmp_path / "case_hist_unitcat_2000.nc"
    dates = pd.date_range("2000-01-01 12:00", periods=366, freq="D")
    xr.Dataset(
        {"f_discharge": (("time", "lat_ucat", "lon_ucat"), np.ones((366, 2, 2)), {"units": "m^3/s"})},
        coords={"time": dates, "lat_ucat": [40.25, 40], "lon_ucat": [105, 105.25]},
    ).to_netcdf(path)
    info = dict(
        prefix="case_hist_unitcat_", variables=["f_discharge"], files=[path], tim_res="Day", data_groupby="Year"
    )
    monkeypatch.setattr(mpas, "discover_mpas", lambda *_: {"riverlake": info})
    entry = SimulationEntry("MPAS_CoLM", str(tmp_path), time_position="end", mpas={"mesh_file": "unused.nc"})
    project = SimpleNamespace(tim_res=cadence, grid_res=None, years=[2000, 2000], output_dir=tmp_path)
    prepared = mpas.prepare_entry(entry, project, ["Streamflow"])
    layout = simulation_file_layout(prepared, None, "Streamflow")
    assert layout["time_position"] == "center"
    with xr.open_dataset(next(tmp_path.rglob("riverlake_2000.nc"))) as ds:
        expected = (
            dates if cadence == "Day" else pd.date_range("2000-01-01", periods=12, freq="MS") + pd.Timedelta(days=14)
        )
        assert ds.indexes["time"].equals(expected)
        assert apply_time_position(ds, position=layout["time_position"], tim_res=cadence) is ds
