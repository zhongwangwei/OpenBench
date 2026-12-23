"""Test interval membership with actual timestamps, not the file grouping."""

import cftime
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data.processing import DatasetProcessing
from openbench.data.time_position import apply_time_position, infer_time_position, position_labels


@pytest.mark.parametrize(
    ("freq", "left", "right"),
    [
        ("Hour", "2001-01-01 00:00", "2001-01-01 01:00"),
        ("6h", "2001-01-01 18:00", "2001-01-02 00:00"),
        ("Day", "2000-02-29", "2000-03-01"),
        ("Month", "2000-02-01", "2000-03-01"),
        ("Year", "2000-01-01", "2001-01-01"),
    ],
)
def test_inclusive_and_exclusive_end_labels_share_period(freq, left, right):
    edge = pd.Timestamp(right)
    ticks = pd.DatetimeIndex([edge - pd.Timedelta(minutes=1), edge - pd.Timedelta(seconds=1), edge])
    expected = [*ticks[:2], pd.Timestamp(left)]
    for stamps in [ticks, list(ticks)]:
        assert list(position_labels(stamps, freq, position="end")) == expected
        for position in ("instant", "start", "center"):
            assert position_labels(stamps, freq, position=position) is stamps


@pytest.mark.parametrize(("calendar", "day"), [(cftime.DatetimeNoLeap, 28), (cftime.Datetime360Day, 30)])
def test_end_labels_keep_native_calendar(calendar, day):
    stamps = [calendar(2000, 3, 1), calendar(2001, 1, 1)]
    assert position_labels(stamps, "Day", position="end") == [
        calendar(2000, 2, day),
        calendar(2000, 12, 30 if day == 30 else 31),
    ]


def _processor(position, model="CoLM"):
    p = object.__new__(DatasetProcessing)
    p.sim_source = "run"
    p.run_model = model
    p.sim_time_position = position
    p.sim_data_type = "grid"
    p.time_alignment = "strict"
    p.item = "Sensible_Heat"
    p.sim_varname = ["q"]
    p.sim_varunit = "1"
    p.compare_tim_res = "1ME"
    p.apply_custom_filter = lambda source, ds, names: ds[names[0]]
    p.process_units = lambda ds, units, source: (ds, units)
    p.coordinate_map = {}
    return p


@pytest.mark.parametrize("freq", ["1ME", "1D", "6h"])
@pytest.mark.parametrize("model", ["CoLM", "CLM5", "VIC5"])
def test_complete_grid_clock_selected_from_file_evidence(freq, model):
    p = _processor("auto", model)
    edges = pd.date_range("2000-01-01", "2001-01-01", freq="MS" if freq == "1ME" else freq)
    values = np.arange(len(edges) - 1)
    for stamps in (
        edges[:-1],
        edges[:-1] + (edges[1:] - edges[:-1]) / 2,
        edges[1:],
        edges[1:] - pd.Timedelta(minutes=1),
    ):
        ds = xr.DataArray(values, coords={"time": stamps})
        actual = p.check_dataset_time_integrity(ds, 2000, 2000, freq, "sim", source_files=["case_hist_2000.nc"])
        np.testing.assert_array_equal(actual.values, values)


def test_ambiguous_midnight_does_not_force_end():
    stamps = pd.date_range("2001-01-02", periods=2)
    assert infer_time_position(stamps, "Day", source_files=["2001.nc"]) == "auto"
    assert position_labels(stamps, "Day") is stamps


def test_bounds_before_catalog_and_explicit_before_bounds():
    data = xr.Dataset(
        {"bounds": (("time", "nv"), [[0, 31], [31, 59]])},
        coords={"time": pd.date_range("2001-02-01", periods=2, freq="MS")},
    )
    data.time.attrs["bounds"] = "bounds"
    data.time.encoding["units"] = "days since 2001-01-01"
    assert apply_time_position(data, tim_res="Month", model="CoLM").time.dt.month.values.tolist() == [1, 2]
    assert apply_time_position(data, tim_res="Month", position="instant", model="CLM5") is data
    data["bounds"][0, 1] = 0
    with pytest.raises(ValueError, match="bounds"):
        apply_time_position(data, tim_res="Month")


@pytest.mark.parametrize("group", ["year", "month"])
@pytest.mark.parametrize("position", ["end", "auto"])
def test_boundary_from_next_file_is_used_once(tmp_path, group, position):
    p = _processor(position)
    p.sim_data_groupby = group
    (tmp_path / "scratch").mkdir()
    dates = pd.date_range("2000-01-01", periods=14, freq="MS")
    for i in range(0, len(dates), 12 if group == "year" else 1):
        batch = dates[i : i + (12 if group == "year" else 1)]
        ds = xr.Dataset({"q": ("time", np.arange(i, i + len(batch), dtype=float))}, coords={"time": batch})
        if position == "auto":
            ds["edge"] = (("time", "nv"), np.column_stack([batch - pd.DateOffset(months=1), batch]))
            ds.time.attrs["bounds"] = "edge"
            ds.time.encoding["units"] = "days since 2000-01-01"
        ds.to_netcdf(tmp_path / ("q_" + batch[0].strftime("%Y" if group == "year" else "%Y-%m") + ".nc"))
    method = p.preprocess_yearly_files if group == "year" else p.preprocess_non_yearly_files
    method(str(tmp_path), 2000, 2000, "1ME", "1", ["q"], str(tmp_path), "", "q_", "sim")
    with xr.open_dataset(tmp_path / "scratch/sim_q_2000.nc") as out:
        assert "_ob_interval_start" not in out
        np.testing.assert_array_equal(out.q.values, np.arange(1, 13))
        assert out.time.dt.month.values.tolist() == list(range(1, 13))


def test_invalid_metadata_cannot_silently_relabel_data():
    ds = xr.Dataset({"time_bounds": (("time", "nv"), [[0, 1]])}, coords={"time": [pd.Timestamp("2002-01-01")]})
    ds.time.encoding["units"] = "days since 2001-01-01"
    with pytest.raises(ValueError, match="outside its interval"):
        apply_time_position(ds, tim_res="Day")
    assert apply_time_position(ds, tim_res="Day", position="start") is ds


def test_instant_preserves_native_grid_timestamps():
    stamps = pd.date_range("2000-01-01 11:45", periods=366, freq="D")
    data = xr.DataArray(np.arange(366), coords={"time": stamps})
    out = _processor("instant", "CLM5").check_dataset_time_integrity(data, 2000, 2000, "1D", "sim")
    xr.testing.assert_identical(out, data)


def test_point_samples_ignore_shared_bounds_and_respect_explicit_position():
    times = pd.date_range("2001-02-01", periods=2, freq="MS")
    bounds = np.column_stack((times - pd.offsets.MonthBegin(), times))
    ds = xr.Dataset(
        {"time_bnds": (("time", "bnds"), bounds), "temp": ("time", [1, 2]), "mean": ("time", [3, 4])},
        coords={"time": times},
    )
    ds.temp.attrs["cell_methods"] = "area: mean time: point"
    assert apply_time_position(ds, tim_res="Month", native_name="temp") is ds
    for name, position in (("temp", "end"), ("mean", "auto")):
        assert apply_time_position(
            ds, tim_res="Month", native_name=name, position=position
        ).time.dt.month.values.tolist() == [1, 2]


def test_gldas_native_clock_only_for_three_hourly_data():
    from openbench.data.time_position import variable_position

    for name, expected in (("Qair_f_inst", "instant"), ("Rainf_f_tavg", "end"), ("Qs_acc", "end")):
        assert variable_position("auto", model="GLDAS", native_name=name, tim_res="3hour") == expected
        assert variable_position("auto", model="GLDAS2", native_name=name, tim_res="Month") == "auto"
        assert variable_position("start", model="GLDAS", native_name=name, tim_res="3hour") == "start"


@pytest.mark.parametrize("model", ["CLM5", "ELM", "ECLand", "E3SM", "LM4", "ORCHIDEE", "BCC_AVIM", "CaMa"])
@pytest.mark.parametrize("freq", ["Day", "6h", "Month"])
def test_ambiguous_partial_year_does_not_hide_missing_first_period(model, freq):
    stamps = pd.date_range("2000-01-01", "2001-01-01", freq={"Day": "D", "Month": "MS"}.get(freq, freq))[1:-1]
    assert position_labels(stamps, freq, model=model, source_files=["q_2000.nc"]) is stamps


def test_grid_selection_preserves_point_measurement_clock(tmp_path):
    path = tmp_path / "q_2000.nc"
    p = _processor("auto", "CLM5")
    stamps = pd.date_range("2000-01-01 11:45", periods=366, freq="D")
    ds = xr.Dataset(
        {
            "q": ("time", np.arange(366)),
            "time_bnds": (("time", "nv"), np.column_stack((stamps.floor("D"), stamps.ceil("D")))),
        },
        coords={"time": stamps},
    )
    ds.q.attrs["cell_methods"] = "time: point"
    ds.to_netcdf(path)
    selected = p.select_var(2000, 2000, "1D", str(path), ["q"], "sim")
    assert "_ob_interval_start" not in selected.coords
    actual = p.check_dataset_time_integrity(selected, 2000, 2000, "1D", "sim", source_files=[path])
    assert actual.indexes["time"].equals(stamps)


def test_partial_clock_respects_custom_offset_on_existing_model():
    from openbench.data.registry.schema import ModelProfile

    profile = ModelProfile(name="CLM5", description="Custom", time_offset={"Day": {"temp": "-1 days"}})
    stamps = pd.date_range("2000-05-01", periods=2)
    shifted = position_labels(stamps, "Day", model=profile, native_name="temp", source_files=["run_2000.nc"])
    assert list(shifted) == list(stamps - pd.Timedelta(days=1))


@pytest.mark.parametrize("alignment", ["strict", "intersection"])
def test_auto_time_offset_clips_previous_year_boundary(alignment):
    p = _processor("auto", "CoLM")
    p.time_alignment = alignment
    stamps = pd.date_range("2000-01-01 00:00", "2001-01-01 00:00", freq="6h")
    # 6h CoLM file with generic -6h offset shifts 2000-01-01 00:00 into 1999-12-31 18:00.
    from openbench.data.registry.schema import ModelProfile

    profile = ModelProfile(name="CoLM", description="Offset", time_offset={"Hour": {"q": "-6 hours"}})
    p.run_model = profile
    data = xr.DataArray(np.arange(len(stamps), dtype=float), name="q", coords={"time": stamps})
    out = p.check_dataset_time_integrity(data, 2000, 2000, "6h", "sim", source_files=["q_2000.nc"])
    assert (out.time.dt.year == 2000).all()
    assert out.sizes["time"] == 366 * 4
