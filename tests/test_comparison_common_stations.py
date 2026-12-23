from contextvars import Context
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.core._comparison_helpers import _load_station_pair, _station_evaluation_frame
from openbench.core._comparison_stations import _common_pairs, common_station_comparisons


def _setup(root, sites, *, scores=()):
    sim = {"general": {"Streamflow_sim_source": list(sites)}, "Streamflow": {}}
    ref = {"general": {"Streamflow_ref_source": "OBS"}, "Streamflow": {"OBS_data_type": "stn", "OBS_varname": "q"}}
    (root / "metrics").mkdir()
    for model, rows in sites.items():
        sim["Streamflow"].update({model + "_data_type": "grid", model + "_varname": "q"})
        path = root / "data" / f"stn_OBS_{model}"
        path.mkdir(parents=True)
        records = []
        for station, values in rows.items():
            records.append(
                dict(ID=station, use_syear=2001, use_eyear=2001, RMSE=42.0, status="ok" if values else "unavailable")
            )
            if not values:
                continue
            for role, vals in zip(("sim", "ref"), values, strict=True):
                time = pd.date_range("2001-01-01", periods=len(vals), freq="D")
                xr.DataArray(np.array(vals, dtype=float), coords={"time": time}, dims="time", name="q").to_netcdf(
                    path / f"Streamflow_{role}_{station}_2001_2001.nc"
                )
        pd.DataFrame(records).to_csv(root / "metrics" / f"Streamflow_stn_OBS_{model}_evaluations.csv", index=False)
    return SimpleNamespace(compare_tim_res="1D"), SimpleNamespace(
        namelists=SimpleNamespace(simulation=sim, reference=ref, main={"general": {}}),
        metric_vars=["RMSE", "cp"],
        score_vars=list(scores),
    )


def _frame(root, sim):
    return _station_evaluation_frame(root, "Streamflow", "OBS", sim)


def test_station_and_date_intersection_preserves_original_evaluations(tmp_path):
    obs = [1, 2, 3, 4, 5]
    full = (obs, obs)
    handler, ctx = _setup(
        tmp_path,
        {
            "A": {"001": ([2, 200, 3, 400, 7], obs), "onlyA": full, "empty": full, "skip": full},
            "B": {"skip": None, "001": ([1, np.nan, 3, 4, 5], obs), "empty": ([1, np.nan], [1, 2])},
            "C": {"001": (obs, [1, 2, 3, np.nan, 5]), "empty": ([np.nan, 2], [1, 2])},
        },
    )
    originals = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"]):
        for sim in "ABC":
            frame = _frame(tmp_path, sim)
            assert frame.ID.tolist() == ["001"]
            assert frame.common_time_count.tolist() == [3]
            assert frame.RMSE.iloc[0] == pytest.approx(np.sqrt(5 / 3) if sim == "A" else 0.0)
            args = (handler, tmp_path, "Streamflow", "OBS", sim, frame.iloc[0], "q", "q")
            cached = _load_station_pair(*args)
            uncached = Context().run(_load_station_pair, *args)
            for x, y in zip(cached, uncached, strict=True):
                xr.testing.assert_equal(x, y)
                assert x.dropna("time").time.dt.day.values.tolist() == [1, 3, 5]
            assert np.isnan(frame.cp.iloc[0])  # no consecutive valid days
    assert not hasattr(handler, "_common_station_selections")
    assert _frame(tmp_path, "A").RMSE.tolist() == [42.0] * 4
    assert all(p.read_bytes() == data for p, data in originals.items())
    with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"], redraw=True):
        assert _frame(tmp_path, "A").ID.tolist() == ["001"]

    ctx.namelists.simulation["general"]["Streamflow_sim_source"] = ["A", "B"]
    with (
        pytest.raises(ValueError, match="Changed station group"),
        common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"], redraw=True),
    ):
        pytest.fail("cannot reuse the three-model intersection")


def test_shifted_time_labels_missing_records_and_different_windows():
    times = pd.date_range("2000-02-27", periods=5, freq="D")
    a = xr.DataArray([0, 1, 2, 3], dims="time", coords={"time": times[:4]})
    b = xr.DataArray([1, 3, 4], dims="time", coords={"time": times[[1, 3, 4]] + pd.Timedelta(hours=12)})
    matched = _common_pairs([(a, a), (b, b)], "1D")
    assert len(matched) == 2
    for (s, o), _ in matched:
        assert s.time.dt.day.values.tolist() == [28, 29, 1]
        np.testing.assert_allclose(s, [1, np.nan, 3])
        xr.testing.assert_equal(s, o)
    assert _common_pairs([(a[:1], a[:1]), (b, b)], "1D") == []


def test_network_spatial_score_uses_only_matched_sites(tmp_path):
    pair = ([1, 2, 3], [2, 3, 4])
    high = ([4, 5, 6], [5, 6, 7])
    handler, ctx = _setup(
        tmp_path, {"A": {"1": pair, "2": high, "3": high}, "B": {"2": high, "1": pair}}, scores=["nSpatialScore"]
    )
    with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"]):
        for sim in "AB":
            frame = _frame(tmp_path, sim)
            assert frame.ID.tolist() == ["1", "2"]
            np.testing.assert_allclose(frame.nSpatialScore, 1.0)
            assert "_station_sim_mean" not in frame


def test_no_overlap_fails_without_falling_back_to_independent_scores(tmp_path):
    pair = ([1, 2], [1, 2])
    handler, ctx = _setup(tmp_path, {"A": {"1": pair}, "B": {"2": pair}})
    with (
        pytest.raises(ValueError, match="no common stations"),
        common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"]),
    ):
        pytest.fail("cannot compare disjoint networks")
    assert not hasattr(handler, "_common_station_selections")
    ctx.namelists.simulation["general"]["Streamflow_sim_source"] = ["A"]
    with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"]):
        assert _frame(tmp_path, "A").ID.tolist() == ["1"]
    assert not (tmp_path / "comparisons").exists()


@pytest.mark.parametrize(
    ("freq", "dates", "gap"),
    [
        ("1D", ["2004-02-28 12:00", "2004-03-01 12:00"], "2004-02-29 12:00"),
        ("6hr", ["2004-01-01 03:00", "2004-01-01 15:00"], "2004-01-01 09:00"),
        ("Month", ["2004-01-31", "2004-03-31"], "2004-02-29"),
        ("Month", ["2004-01-15 12:00", "2004-03-15 12:00"], "2004-02-15 12:00"),
    ],
)
def test_shared_absence_keeps_the_gap_for_lagged_metrics(freq, dates, gap):
    from openbench.core._comparison_stations import select_common
    from openbench.data.time_utils import align_station_times

    data = xr.DataArray([1.0, 3.0], coords={"time": pd.to_datetime(dates)}, dims="time")
    pair = (data, data)
    direct = align_station_times(*pair, "A", freq)
    assert direct[0].indexes["time"][1] == pd.Timestamp(gap)
    for (s, o), selection in _common_pairs([pair, pair], freq):
        assert selection is not None
        np.testing.assert_allclose(s, [1.0, np.nan, 3.0])
        xr.testing.assert_identical(s, o)
        xr.testing.assert_identical(s, direct[0])
        xr.testing.assert_identical(s, select_common(pair, selection, freq)[0])


def test_nonstandard_calendar_and_irregular_stations():
    from openbench.data.time_utils import align_station_times

    cftime = pytest.importorskip("cftime")
    for date, length in ((cftime.DatetimeNoLeap, 2), (cftime.Datetime360Day, 4)):
        data = xr.DataArray([1.0, 3.0], coords={"time": [date(2004, 2, 28), date(2004, 3, 1)]}, dims="time")
        aligned, _ = align_station_times(data, data, "A", "Day")
        assert aligned.sizes["time"] == length
        assert isinstance(aligned.time.values[0], date)
    data = xr.DataArray(
        [1.0, 3.0], coords={"time": pd.to_datetime(["2004-01-01 03:00", "2004-01-03 12:00"])}, dims="time"
    )
    for freq in ("Day", ""):
        xr.testing.assert_identical(align_station_times(data, data, "A", freq)[0], data)


def test_same_site_requires_coordinates_on_each_network_and_wraps_longitude():
    from openbench.core._comparison_stations import _same_site

    point = {"sim_lat": 3, "sim_lon": -179}
    assert _same_site([point, {"ref_lat": 3, "ref_lon": 181}])
    for other in (
        {},
        {"sim_lat": 3, "sim_lon": np.nan},
        {"sim_lat": 3, "sim_lon": np.inf},
        {"sim_lat": 4, "sim_lon": 181},
    ):
        assert not _same_site([point, other])
    assert not _same_site([{}, {}])


def test_missing_day_recomputes_both_models_and_survives_uncached_loading(tmp_path):
    pair = ([1, 3], [1, 3])
    handler, ctx = _setup(tmp_path, {sim: {"001": pair} for sim in "AB"})
    for path in (tmp_path / "data").rglob("*.nc"):
        with xr.open_dataarray(path) as ds:
            data = ds.load().assign_coords(time=pd.to_datetime(["2001-01-01", "2001-01-03"]))
        data.to_netcdf(path)
    with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"]):
        for sim in "AB":
            row = _frame(tmp_path, sim).iloc[0]
            assert row.common_time_count == 2 and row.RMSE == 0 and np.isnan(row.cp)
            args = (handler, tmp_path, "Streamflow", "OBS", sim, row, "q", "q")
            cached = _load_station_pair(*args)
            uncached = Context().run(_load_station_pair, *args)
            for x, y in zip(cached, uncached, strict=True):
                xr.testing.assert_identical(x, y)
                np.testing.assert_allclose(x, [1.0, np.nan, 3.0])


@pytest.mark.parametrize("calendar", ["noleap", "360_day"])
@pytest.mark.parametrize("freq", ["Day", "Month", "Year", "6hr"])
def test_native_calendar_period_labels_match_after_clock_shift(calendar, freq):
    from openbench.data.time_utils import align_station_times

    cftime = pytest.importorskip("cftime")
    date = cftime.DatetimeNoLeap if calendar == "noleap" else cftime.Datetime360Day
    last_february = 28 if calendar == "noleap" else 30
    dates = {
        "Day": [date(2001, 2, last_february), date(2001, 3, 2)],
        "Month": [date(2001, 2, last_february), date(2001, 4, 1)],
        "Year": [date(2000, 2, last_february), date(2002, 3, 1)],
        "6hr": [date(2001, 2, last_february), date(2001, 2, last_february, 12)],
    }[freq]
    sim = xr.DataArray([1.0, 3.0], coords={"time": dates}, dims="time")
    obs = sim.assign_coords(time=sim.indexes["time"] + pd.Timedelta(hours=3 if freq == "6hr" else 12))
    a, b = align_station_times(sim, obs, "site", freq)
    assert a.indexes["time"].calendar == calendar
    xr.testing.assert_identical(a, b)
    np.testing.assert_allclose(a, [1.0, np.nan, 3.0])
    matches = _common_pairs([(sim, sim), (obs, obs)], freq)
    assert len(matches) == 2
    for (left, right), _ in matches:
        xr.testing.assert_identical(left, a)
        xr.testing.assert_identical(right, a)


def test_annual_centres_keep_missing_year_across_leap_year():
    from openbench.data.time_utils import align_station_times, normalize_station_time

    idx = pd.to_datetime(["2000-01-01", "2002-01-01", "2003-01-01"])
    series = xr.DataArray([1.0, 3.0, 4.0], coords={"time": idx}, dims="time")
    centred = normalize_station_time(series, "Year")
    a, b = align_station_times(centred, centred, "site", "Year")
    assert a.indexes["time"][1] == pd.Timestamp("2001-07-02 12:00")
    xr.testing.assert_identical(a, b)
    np.testing.assert_allclose(a, [1.0, np.nan, 3.0, 4.0])


def test_common_station_preserves_literal_na_and_null_ids(tmp_path):
    obs = [1, 2, 3, 4]
    handler, ctx = _setup(
        tmp_path,
        {
            "A": {"NA": (obs, obs), "NULL": (obs, obs), "001": (obs, obs)},
            "B": {"NA": (obs, obs), "NULL": (obs, obs), "001": (obs, obs)},
        },
    )
    with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"]):
        for sim in ("A", "B"):
            frame = _frame(tmp_path, sim)
            assert frame.ID.tolist() == ["NA", "NULL", "001"]
    with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"], redraw=True):
        for sim in ("A", "B"):
            assert _frame(tmp_path, sim).ID.tolist() == ["NA", "NULL", "001"]


def test_common_station_failure_is_isolated_per_group(tmp_path):
    obs = [1, 2, 3]
    handler, ctx = _setup(
        tmp_path,
        {
            "A": {"001": (obs, obs)},
            "B": {"002": (obs, obs)},
        },
    )
    errors = []
    with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"], errors=errors):
        assert len(errors) == 1
        assert errors[0][:2] == ("Streamflow", "OBS")
        # Never fall back to independent per-model CSVs for the failed group.
        with pytest.raises(ValueError, match="no common stations"):
            _frame(tmp_path, "A")


def test_common_station_redraw_restores_time_window_selections(tmp_path):
    a_dates = pd.date_range("2001-01-01", periods=10, freq="D")
    b_dates = pd.date_range("2001-01-06", periods=5, freq="D")
    sim = {"general": {"Streamflow_sim_source": ["A", "B"]}, "Streamflow": {}}
    ref = {"general": {"Streamflow_ref_source": "OBS"}, "Streamflow": {"OBS_data_type": "stn", "OBS_varname": "q"}}
    (tmp_path / "metrics").mkdir()
    for model, dates, vals in (
        ("A", a_dates, np.arange(1, 11, dtype=float) * 10),
        ("B", b_dates, np.arange(6, 11, dtype=float) * 10),
    ):
        sim["Streamflow"].update({f"{model}_data_type": "grid", f"{model}_varname": "q"})
        folder = tmp_path / "data" / f"stn_OBS_{model}"
        folder.mkdir(parents=True)
        for role, series in (("sim", vals), ("ref", vals / 2)):
            xr.DataArray(series, coords={"time": dates}, dims="time", name="q").to_netcdf(
                folder / f"Streamflow_{role}_001_2001_2001.nc"
            )
        pd.DataFrame([dict(ID="001", use_syear=2001, use_eyear=2001, RMSE=0.0, status="ok")]).to_csv(
            tmp_path / "metrics" / f"Streamflow_stn_OBS_{model}_evaluations.csv", index=False
        )
    handler = SimpleNamespace(compare_tim_res="1D")
    ctx = SimpleNamespace(
        namelists=SimpleNamespace(simulation=sim, reference=ref, main={"general": {}}),
        metric_vars=["RMSE"],
        score_vars=[],
    )
    with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"]):
        row = _frame(tmp_path, "A").iloc[0]
        normal_pair = _load_station_pair(handler, tmp_path, "Streamflow", "OBS", "A", row, "q", "q")
    with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"], redraw=True):
        assert hasattr(handler, "_common_station_selections")
        row = _frame(tmp_path, "A").iloc[0]
        redraw_pair = _load_station_pair(handler, tmp_path, "Streamflow", "OBS", "A", row, "q", "q")
        assert ("Streamflow", "OBS", "A", "001") in handler._common_station_selections
    for left, right in zip(normal_pair, redraw_pair, strict=True):
        xr.testing.assert_identical(left, right)
    assert float(redraw_pair[0].mean()) == pytest.approx(80.0)


def test_common_station_skips_single_station_with_duplicate_normalized_clock(tmp_path):
    sim = {"general": {"Streamflow_sim_source": ["A", "B"]}, "Streamflow": {}}
    ref = {"general": {"Streamflow_ref_source": "OBS"}, "Streamflow": {"OBS_data_type": "stn", "OBS_varname": "q"}}
    (tmp_path / "metrics").mkdir()
    for model in ("A", "B"):
        sim["Streamflow"].update({f"{model}_data_type": "grid", f"{model}_varname": "q"})
        folder = tmp_path / "data" / f"stn_OBS_{model}"
        folder.mkdir(parents=True)
        for sid, dates in (
            ("bad", pd.to_datetime(["2001-01-01", "2001-01-02"]) if model == "A" else pd.to_datetime(["2001-01-01"])),
            ("good", pd.to_datetime(["2001-01-15", "2001-02-15"])),
        ):
            for role in ("sim", "ref"):
                xr.DataArray(np.ones(len(dates)), coords={"time": dates}, dims="time", name="q").to_netcdf(
                    folder / f"Streamflow_{role}_{sid}_2001_2001.nc"
                )
        pd.DataFrame(
            [
                dict(ID="bad", use_syear=2001, use_eyear=2001, RMSE=0.0, status="ok"),
                dict(ID="good", use_syear=2001, use_eyear=2001, RMSE=0.0, status="ok"),
            ]
        ).to_csv(tmp_path / "metrics" / f"Streamflow_stn_OBS_{model}_evaluations.csv", index=False)
    handler = SimpleNamespace(compare_tim_res="1ME")
    ctx = SimpleNamespace(
        namelists=SimpleNamespace(simulation=sim, reference=ref, main={"general": {}}),
        metric_vars=["RMSE"],
        score_vars=[],
    )
    errors = []
    with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"], errors=errors):
        assert not errors
        assert _frame(tmp_path, "A").ID.tolist() == ["good"]


def test_common_station_redraw_without_data_dir_keeps_csv_frames(tmp_path):
    import shutil

    obs = [1.0, 2.0, 3.0, 4.0]
    handler, ctx = _setup(tmp_path, {"A": {"001": (obs, obs)}, "B": {"001": (obs, obs)}})
    with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"]):
        assert _frame(tmp_path, "A").ID.tolist() == ["001"]
    shutil.rmtree(tmp_path / "data")
    errors = []
    with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"], redraw=True, errors=errors):
        assert not errors
        assert _frame(tmp_path, "A").ID.tolist() == ["001"]
        assert _frame(tmp_path, "B").ID.tolist() == ["001"]


def test_common_station_redraw_rejects_changed_time_window(tmp_path):
    a_dates = pd.date_range("2001-01-01", periods=10, freq="D")
    b_dates = pd.date_range("2001-01-06", periods=5, freq="D")
    sim = {"general": {"Streamflow_sim_source": ["A", "B"]}, "Streamflow": {}}
    ref = {"general": {"Streamflow_ref_source": "OBS"}, "Streamflow": {"OBS_data_type": "stn", "OBS_varname": "q"}}
    (tmp_path / "metrics").mkdir(exist_ok=True)
    for model, dates in (("A", a_dates), ("B", b_dates)):
        sim["Streamflow"].update({f"{model}_data_type": "grid", f"{model}_varname": "q"})
        folder = tmp_path / "data" / f"stn_OBS_{model}"
        folder.mkdir(parents=True, exist_ok=True)
        for role in ("sim", "ref"):
            xr.DataArray(np.arange(len(dates), dtype=float), coords={"time": dates}, dims="time", name="q").to_netcdf(
                folder / f"Streamflow_{role}_001_2001_2001.nc"
            )
        pd.DataFrame([dict(ID="001", use_syear=2001, use_eyear=2001, RMSE=0.0, status="ok")]).to_csv(
            tmp_path / "metrics" / f"Streamflow_stn_OBS_{model}_evaluations.csv", index=False
        )
    handler = SimpleNamespace(compare_tim_res="1D")
    ctx = SimpleNamespace(
        namelists=SimpleNamespace(simulation=sim, reference=ref, main={"general": {}}),
        metric_vars=["RMSE"],
        score_vars=[],
    )
    with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"]):
        pass
    # Mutate A's underlying series to a shorter window so redraw cannot match saved common_time_count.
    shorter = pd.date_range("2001-01-08", periods=3, freq="D")
    folder_a = tmp_path / "data" / "stn_OBS_A"
    for role in ("sim", "ref"):
        xr.DataArray(np.arange(3, dtype=float), coords={"time": shorter}, dims="time", name="q").to_netcdf(
            folder_a / f"Streamflow_{role}_001_2001_2001.nc"
        )
    with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"], redraw=True):
        row = _frame(tmp_path, "A").iloc[0]
        with pytest.raises(ValueError, match="Common time window changed"):
            _load_station_pair(handler, tmp_path, "Streamflow", "OBS", "A", row, "q", "q")


def test_common_station_does_not_swallow_vertical_datum_error(tmp_path, monkeypatch):
    from openbench.data.vertical_datum import VerticalDatumError

    obs = [1.0, 2.0, 3.0]
    handler, ctx = _setup(tmp_path, {"A": {"001": (obs, obs)}, "B": {"001": (obs, obs)}})

    def _boom(*args, **kwargs):
        raise VerticalDatumError("bad datum config")

    monkeypatch.setattr("openbench.core._comparison_helpers.harmonize_station_vertical_datum", _boom)
    with pytest.raises(VerticalDatumError, match="bad datum config"):
        with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"]):
            pass


def test_common_station_all_clock_errors_reports_reason(tmp_path):
    sim = {"general": {"Streamflow_sim_source": ["A", "B"]}, "Streamflow": {}}
    ref = {"general": {"Streamflow_ref_source": "OBS"}, "Streamflow": {"OBS_data_type": "stn", "OBS_varname": "q"}}
    (tmp_path / "metrics").mkdir()
    for model in ("A", "B"):
        sim["Streamflow"].update({f"{model}_data_type": "grid", f"{model}_varname": "q"})
        folder = tmp_path / "data" / f"stn_OBS_{model}"
        folder.mkdir(parents=True)
        dates = pd.to_datetime(["2001-01-01", "2001-01-02"]) if model == "A" else pd.to_datetime(["2001-01-01"])
        for role in ("sim", "ref"):
            xr.DataArray(np.ones(len(dates)), coords={"time": dates}, dims="time", name="q").to_netcdf(
                folder / f"Streamflow_{role}_bad_2001_2001.nc"
            )
        pd.DataFrame([dict(ID="bad", use_syear=2001, use_eyear=2001, RMSE=0.0, status="ok")]).to_csv(
            tmp_path / "metrics" / f"Streamflow_stn_OBS_{model}_evaluations.csv", index=False
        )
    handler = SimpleNamespace(compare_tim_res="1ME")
    ctx = SimpleNamespace(
        namelists=SimpleNamespace(simulation=sim, reference=ref, main={"general": {}}),
        metric_vars=["RMSE"],
        score_vars=[],
    )
    with pytest.raises(ValueError, match="clock errors"):
        with common_station_comparisons(handler, ctx, tmp_path, ["Streamflow"]):
            pass


@pytest.mark.parametrize("station_count,num_cores", [(1, 2), (17, 0)])
def test_common_station_parallel_redraw_matches_normal_basic_mean(tmp_path, monkeypatch, station_count, num_cores):
    from openbench.core import comparison as comparison_mod

    a_dates = pd.date_range("2001-01-01", periods=10, freq="D")
    b_dates = pd.date_range("2001-01-06", periods=5, freq="D")
    sim = {"general": {"Streamflow_sim_source": ["A", "B"]}, "Streamflow": {}}
    ref = {"general": {"Streamflow_ref_source": "OBS"}, "Streamflow": {"OBS_data_type": "stn", "OBS_varname": "q"}}
    (tmp_path / "metrics").mkdir()
    station_ids = [f"{i:03d}" for i in range(1, station_count + 1)]
    for model, dates, vals in (
        ("A", a_dates, np.arange(1, 11, dtype=float) * 10),
        ("B", b_dates, np.arange(6, 11, dtype=float) * 10),
    ):
        sim["Streamflow"].update({f"{model}_data_type": "grid", f"{model}_varname": "q"})
        folder = tmp_path / "data" / f"stn_OBS_{model}"
        folder.mkdir(parents=True)
        rows = []
        for sid in station_ids:
            for role, series in (("sim", vals), ("ref", vals / 2)):
                xr.DataArray(series, coords={"time": dates}, dims="time", name="q").to_netcdf(
                    folder / f"Streamflow_{role}_{sid}_2001_2001.nc"
                )
            rows.append(dict(ID=sid, use_syear=2001, use_eyear=2001, RMSE=0.0, status="ok"))
        pd.DataFrame(rows).to_csv(tmp_path / "metrics" / f"Streamflow_stn_OBS_{model}_evaluations.csv", index=False)

    monkeypatch.setattr(comparison_mod, "make_stn_plot_index", lambda *args, **kwargs: None)
    main_nml = {
        "general": {
            "basedir": str(tmp_path.parent),
            "basename": tmp_path.name,
            "compare_grid_res": 1.0,
            "compare_tim_res": "Day",
            "num_cores": num_cores,
            "auto_num_cores": num_cores == 0,
        }
    }
    ctx = SimpleNamespace(
        namelists=SimpleNamespace(simulation=sim, reference=ref, main=main_nml),
        metric_vars=["RMSE"],
        score_vars=[],
    )
    option = {"key": "Mean"}
    out_csv = tmp_path / "comparisons" / "Mean" / "Streamflow_stn_OBS_A_Mean.csv"

    handler_normal = comparison_mod.ComparisonProcessing(main_nml, [], ["RMSE"])
    with common_station_comparisons(handler_normal, ctx, tmp_path, ["Streamflow"]):
        handler_normal.scenarios_Basic_comparison(str(tmp_path), sim, ref, ["Streamflow"], [], ["RMSE"], option)
    normal_df = pd.read_csv(out_csv)
    np.testing.assert_allclose(normal_df["sim_value"].to_numpy(), 80.0)
    np.testing.assert_allclose(normal_df["ref_value"].to_numpy(), 40.0)

    handler_redraw = comparison_mod.ComparisonProcessing(main_nml, [], ["RMSE"])
    with common_station_comparisons(handler_redraw, ctx, tmp_path, ["Streamflow"], redraw=True):
        handler_redraw.scenarios_Basic_comparison(str(tmp_path), sim, ref, ["Streamflow"], [], ["RMSE"], option)
    redraw_df = pd.read_csv(out_csv)
    np.testing.assert_allclose(redraw_df["sim_value"].to_numpy(), 80.0)
    np.testing.assert_allclose(redraw_df["ref_value"].to_numpy(), 40.0)


def test_load_station_pair_refuses_unprepared_redraw_selection(tmp_path):
    folder = tmp_path / "data" / "stn_OBS_A"
    folder.mkdir(parents=True)
    dates = pd.date_range("2001-01-01", periods=3, freq="D")
    for role in ("sim", "ref"):
        xr.DataArray([1.0, 2.0, 3.0], coords={"time": dates}, dims="time", name="q").to_netcdf(
            folder / f"Streamflow_{role}_001_2001_2001.nc"
        )
    handler = SimpleNamespace(
        compare_tim_res="1D",
        _common_station_redraw_groups={("Streamflow", "OBS")},
        _common_station_verified=set(),
        _common_station_selections={},
    )
    row = pd.Series({"ID": "001", "use_syear": 2001, "use_eyear": 2001})
    with pytest.raises(RuntimeError, match="was not prepared before worker execution"):
        _load_station_pair(handler, tmp_path, "Streamflow", "OBS", "A", row, "q", "q")


def test_only_drawing_skips_station_matching_in_runtime_info(tmp_path, monkeypatch):
    from openbench.config.runtime_info import GeneralInfoReader

    def _boom(*args, **kwargs):
        raise AssertionError("run_station_matching must not run under only_drawing=True")

    monkeypatch.setattr("openbench.data.station_matcher.run_station_matching", _boom)
    case_dir = tmp_path / "groups"
    case_dir.mkdir()
    cached_list = case_dir / "stn_OpenBench_Streamflow_Daily_MPAS-CoLM_list.csv"
    cached_list.write_text("ID,ref_lat,ref_lon,use_syear,use_eyear\n001,30.0,114.0,2004,2005\n", encoding="utf-8")

    main_nl = {
        "general": {
            "basedir": str(tmp_path),
            "basename": "groups",
            "only_drawing": True,
            "syear": 2004,
            "eyear": 2005,
            "compare_tim_res": "Day",
            "compare_grid_res": 0.25,
        }
    }
    sim_nml = {
        "Streamflow": {
            "MPAS-CoLM_data_type": "grid",
            "MPAS-CoLM_varname": "f_discharge",
            "MPAS-CoLM_varunit": "m3 s-1",
            "MPAS-CoLM_grid_res": "",
            "MPAS-CoLM_tim_res": "Day",
            "MPAS-CoLM_data_groupby": "Month",
            "MPAS-CoLM_syear": 2004,
            "MPAS-CoLM_eyear": 2005,
            "MPAS-CoLM_dir": str(tmp_path / "sim"),
        }
    }
    ref_nml = {
        "Streamflow": {
            "OpenBench_Streamflow_Daily_data_type": "stn",
            "OpenBench_Streamflow_Daily_varname": "discharge",
            "OpenBench_Streamflow_Daily_varunit": "m3 s-1",
            "OpenBench_Streamflow_Daily_tim_res": "Day",
            "OpenBench_Streamflow_Daily_data_groupby": "Single",
            "OpenBench_Streamflow_Daily_syear": 2004,
            "OpenBench_Streamflow_Daily_eyear": 2005,
            "OpenBench_Streamflow_Daily_dir": str(tmp_path / "ref"),
        }
    }
    reader = GeneralInfoReader(
        main_nl=main_nl,
        sim_nml=sim_nml,
        ref_nml=ref_nml,
        metric_vars=["RMSE"],
        score_vars=["nRMSEScore"],
        comparison_vars=[],
        statistic_vars=[],
        item="Streamflow",
        sim_source="MPAS-CoLM",
        ref_source="OpenBench_Streamflow_Daily",
    )
    assert reader.ref_fulllist == str(cached_list)
    assert reader.stn_list["ID"].tolist() == ["001"]
