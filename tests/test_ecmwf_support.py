"""Tests for Phase 1 ECMWF/CDS v2 compatibility, accumulated='day', date_range, and model profiles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.config.adapter import build_runner_config
from openbench.config.loader import ConfigError, load_config
from openbench.config.schema import ProjectConfig
from openbench.data._processing_transforms import (
    deaccumulate,
    effective_date_bounds,
    running_amounts,
)
from openbench.data.coordinates import COORDINATE_MAP, is_cell_axis, normalize_ecmwf_cds_coords
from openbench.data.processing import DatasetProcessing
from openbench.data.registry import RegistryManager
from openbench.data.unit import UnitProcessing
from openbench.runner.hashing import stable_hash_data


def _make_minimal_processor(**overrides):
    proc = object.__new__(DatasetProcessing)
    proc.item = overrides.pop("item", "Precipitation")
    proc.time_alignment = overrides.pop("time_alignment", "intersection")
    proc.compare_tim_res = overrides.pop("compare_tim_res", "1D")
    proc.minyear = overrides.pop("minyear", 2020)
    proc.maxyear = overrides.pop("maxyear", 2020)
    proc.sim_source = "SimA"
    proc.SimA_model = overrides.pop("model", "ERA5-Land")
    proc.SimA_accumulated = overrides.pop("accumulated", "")
    proc.SimA_data_type = "grid"
    for k, v in overrides.items():
        setattr(proc, k, v)
    return proc


def test_cds_v2_coord_map_and_cell_axes():
    assert COORDINATE_MAP["valid_time"] == "time"
    assert is_cell_axis(("values",))
    assert is_cell_axis(("rgrid",))
    assert not is_cell_axis(("lat", "lon"))


def test_normalize_ecmwf_cds_coords_expver_and_valid_time():
    closed = []
    times = pd.date_range("2024-01-01", periods=3, freq="D")
    vals = np.array(
        [
            [[10.0], [np.nan], [30.0]],  # expver 0001 (ERA5)
            [[99.0], [20.0], [99.0]],  # expver 0005 (ERA5T)
        ]
    )
    ds = xr.Dataset(
        {"t2m": (("expver", "valid_time", "lat"), vals, {"units": "K"})},
        coords={"expver": ["0001", "0005"], "valid_time": times, "lat": [10.0], "number": 0},
        attrs={"source": "cds"},
    )
    ds.set_close(lambda: closed.append(True))

    out = normalize_ecmwf_cds_coords(ds)
    assert "time" in out.dims
    assert "valid_time" not in out.dims
    assert "expver" not in out.dims and "expver" not in out.coords
    assert "number" not in out.coords
    assert out.attrs["source"] == "cds"
    assert out["t2m"].attrs["units"] == "K"
    np.testing.assert_allclose(out["t2m"].values[:, 0], [10.0, 20.0, 30.0])
    out.close()
    assert closed == [True]


def test_normalize_ecmwf_cds_coords_keeps_multimember_number():
    ds = xr.Dataset(
        {"t2m": (("number", "valid_time", "lat"), np.ones((3, 2, 1)))},
        coords={"number": [1, 2, 3], "valid_time": pd.date_range("2024-01-01", periods=2, freq="D"), "lat": [0.0]},
    )
    out = normalize_ecmwf_cds_coords(ds, drop_scalar_number=True)
    assert "time" in out.dims
    assert "number" in out.dims and out.sizes["number"] == 3

    ds_single = ds.isel(number=[0])
    out_single = normalize_ecmwf_cds_coords(ds_single, drop_scalar_number=True)
    assert "number" not in out_single.dims


def test_deaccumulate_day_era5_land_00_01_utc_boundary():
    # Day 1: 01:00..23:00 and Day 2 00:00 (24h total = 24), then Day 2 01:00..03:00 (1, 2, 3)
    times = pd.date_range("2020-01-31 01:00", periods=27, freq="h")
    cum = np.r_[np.arange(1.0, 25.0), np.array([1.0, 2.0, 3.0])]
    da = xr.DataArray(cum, dims=("time",), coords={"time": times}, attrs={"units": "m"})

    inc = deaccumulate(da, "day")
    np.testing.assert_allclose(inc.values, np.ones(27))

    # Midpoint labels (00:30..23:30) behave identically
    mid_times = pd.date_range("2020-01-31 00:30", periods=27, freq="h")
    da_mid = da.assign_coords(time=mid_times)
    np.testing.assert_allclose(deaccumulate(da_mid, "day").values, np.ones(27))


def test_running_amounts_day_mode_seed_and_rate_units():
    # File starting at 00:00 UTC on Jan 1 (24th hour of Dec 31)
    times = pd.date_range("2020-01-01 00:00", periods=4, freq="h")
    da = xr.DataArray([24.0, 2.0, 5.0, 9.0], dims=("time",), coords={"time": times}, name="tp", attrs={"units": "m"})

    # Without seed, 00:00 UTC is NaN; 01:00 UTC keeps its value (2.0) even without a seed.
    no_seed = running_amounts(da, "Precipitation", "Hour", "m hr-1", mode="day")
    assert np.isnan(no_seed.values[0])
    np.testing.assert_allclose(no_seed.values[1:], [2.0, 3.0, 4.0])

    # With Dec 31 23:00 UTC seed (=23.0), 00:00 UTC recovers 1.0.
    seed = xr.DataArray(
        [23.0], dims=("time",), coords={"time": [pd.Timestamp("2019-12-31 23:00")]}, name="tp", attrs={"units": "m"}
    )
    with_seed = running_amounts(da, "Precipitation", "Hour", "m hr-1", seed=seed, mode="day")
    np.testing.assert_allclose(with_seed.values, [1.0, 2.0, 3.0, 4.0])

    # 6-hour step-aware conversion for radiation in J m-2 hr-1
    t6 = pd.date_range("2020-01-01 00:00", periods=3, freq="6h")
    rad = xr.DataArray([0.0, 3600.0 * 6, 3600.0 * 18], dims=("time",), coords={"time": t6}, attrs={"units": "J m-2"})
    rad_rate = running_amounts(rad, "Surface_Downward_SW_Radiation", "6Hour", "J m-2 hr-1", mode="run")
    assert np.isnan(rad_rate.values[0])
    np.testing.assert_allclose(rad_rate.values[1:], [3600.0, 7200.0])
    wm2, out_unit = UnitProcessing.convert_unit(rad_rate, "j m-2 hr-1")
    assert out_unit == "w m-2"
    np.testing.assert_allclose(wm2.values[1:], [1.0, 2.0])


def test_unit_table_ecmwf_step_units():
    val, unit = UnitProcessing.convert_unit(3600.0, "j m-2 hr-1")
    assert unit == "w m-2" and np.isclose(val, 1.0)
    val6, _ = UnitProcessing.convert_unit(21600.0, "j m-2 6hr-1")
    assert np.isclose(val6, 1.0)
    p6, punit = UnitProcessing.convert_unit(0.001, "m 6hr-1")
    assert punit == "mm day-1" and np.isclose(p6, 4.0)
    pm12, _ = UnitProcessing.convert_unit(1.0, "mm 12hr-1")
    assert np.isclose(pm12, 2.0)


def test_accumulation_mode_none_blocks_profile_fallback():
    proc = _make_minimal_processor(model="IFS", accumulated="none")
    assert proc._accumulation_mode("sim") == ""
    proc2 = _make_minimal_processor(model="IFS", accumulated="")
    assert proc2._accumulation_mode("sim") == "run"


def test_date_range_loader_adapter_hash_and_slicing(tmp_path: Path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        """
project:
  name: dr_test
  output_dir: ./out
  date_range: ["2025-07-01", "2025-07-10"]
  tim_res: Day
evaluation:
  variables: [Surface_Air_Temperature]
reference:
  data_root: ./ref
  Surface_Air_Temperature: ERA5
simulation:
  SimA:
    model: IFS
    root_dir: ./sim
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.project.years == [2025, 2025]
    assert cfg.project.date_range == ["2025-07-01", "2025-07-10"]

    # Out-of-bounds years rejected
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(
        cfg_path.read_text(encoding="utf-8").replace(
            'date_range: ["2025-07-01", "2025-07-10"]',
            'years: [2024, 2024]\n  date_range: ["2025-07-01", "2025-07-10"]',
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="outside project.years"):
        load_config(bad_path)

    # Adapter & hashing omit date_range when None
    p_none = ProjectConfig(name="t", output_dir=str(tmp_path), years=[2025, 2025])
    p_set = ProjectConfig(
        name="t", output_dir=str(tmp_path), years=[2025, 2025], date_range=["2025-07-01", "2025-07-10"]
    )
    assert "date_range" not in stable_hash_data(p_none)
    assert stable_hash_data(p_set)["date_range"] == ["2025-07-01", "2025-07-10"]

    runner = build_runner_config(cfg)
    assert runner.general["date_range"] == ["2025-07-01", "2025-07-10"]

    # select_timerange & make_time_integrity respect date_range
    proc = _make_minimal_processor(date_range=["2025-07-03", "2025-07-05"])
    times = pd.date_range("2025-07-01", "2025-07-10", freq="D")
    ds = xr.Dataset(
        {"t2m": (("time", "lat", "lon"), np.ones((len(times), 1, 1)))},
        coords={"time": times, "lat": [0.0], "lon": [0.0]},
    )
    clipped = proc.select_timerange(ds, 2025, 2025)
    assert clipped.sizes["time"] == 3
    checked = proc.make_time_integrity(clipped.isel(time=[0, 2]), 2025, 2025, "1D", "sim")
    assert checked.sizes["time"] == 3
    assert np.isnan(checked["t2m"].values[1, 0, 0])

    s_eff, e_eff = effective_date_bounds(2025, 2025, ["2025-07-03", "2025-07-05"])
    assert s_eff == pd.Timestamp("2025-07-03 00:00:00")
    assert e_eff.date() == pd.Timestamp("2025-07-05").date()


def test_ecmwf_model_profiles_registered():
    mgr = RegistryManager()
    for name in ("ERA5", "ERA5-Land", "IFS", "AIFS", "GloFAS", "EC-Earth3"):
        profile = mgr.get_model(name)
        assert profile is not None, f"Missing profile {name}"
    assert len(mgr.get_model("ERA5-Land").variables) >= 25
    assert mgr.get_model("IFS").variables["Precipitation"].accumulated == "run"
    assert mgr.get_model("IFS").variables["Precipitation"].varunit == "m hr-1"
    assert mgr.get_model("AIFS").variables["Precipitation"].varunit == "mm hr-1"
    assert mgr.get_model("AIFS").variables["Snowfall"].varunit == "mm hr-1"
    assert mgr.get_model("AIFS").variables["Total_Runoff"].varname == "rowe"
    assert mgr.get_model("AIFS").variables["Total_Runoff"].varunit == "mm hr-1"
    assert mgr.get_model("GloFAS").variables["Streamflow"].varname == "dis24"
    assert mgr.get_model("EC-Earth3").variables["Surface_Air_Temperature"].varname == "tas"
    assert "Surface_Air_Temperature" in mgr.get_model("ERA5").variables


def test_accumulated_day_accepted_in_config_loader(tmp_path: Path):
    cfg_path = tmp_path / "era5l_hourly.yaml"
    cfg_path.write_text(
        """
project:
  name: era5l
  output_dir: ./out
  years: [2020, 2020]
  tim_res: Hour
evaluation:
  variables: [Precipitation]
reference:
  data_root: ./ref
  Precipitation: ERA5
simulation:
  ERA5L:
    model: ERA5-Land
    root_dir: ./sim
    variables:
      Precipitation:
        varname: tp
        varunit: m hr-1
        accumulated: day
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.simulation["ERA5L"].variables["Precipitation"]["accumulated"] == "day"


def test_make_time_integrity_coalesces_cds_v2_monthly_split_timestamps():
    from openbench.data._processing_time_integrity import coalesce_duplicate_times

    times = pd.to_datetime(
        [
            "2025-05-01T00:00:00",
            "2025-05-01T06:00:00",
            "2025-06-01T00:00:00",
            "2025-06-01T06:00:00",
            "2025-07-01T00:00:00",
            "2025-07-01T06:00:00",
        ]
    )
    t2m = np.array([290.0, np.nan, 294.0, np.nan, 296.0, np.nan], dtype=np.float32).reshape(6, 1, 1)
    tp = np.array([np.nan, 0.0024, np.nan, 0.0025, np.nan, 0.0026], dtype=np.float32).reshape(6, 1, 1)
    ds = xr.Dataset(
        {
            "t2m": (("time", "lat", "lon"), t2m, {"units": "K"}),
            "tp": (("time", "lat", "lon"), tp, {"units": "m"}),
        },
        coords={"time": times, "lat": [30.0], "lon": [110.0]},
        attrs={"source": "cds-v2"},
    )
    proc = _make_minimal_processor(date_range=("2025-05-01", "2025-07-31"))

    out_ds = proc.make_time_integrity(ds.copy(), 2025, 2025, "ME", "sim")
    assert out_ds.sizes["time"] == 3
    assert out_ds["t2m"].dtype == np.float32
    assert out_ds["tp"].dtype == np.float32
    assert out_ds["tp"].attrs["units"] == "m"
    assert out_ds.attrs["source"] == "cds-v2"
    np.testing.assert_allclose(out_ds["t2m"].values[:, 0, 0], [290.0, 294.0, 296.0])
    np.testing.assert_allclose(out_ds["tp"].values[:, 0, 0], [0.0024, 0.0025, 0.0026])

    # Also verify single DataArray path used by the preprocessing pipeline.
    out_tp = proc.make_time_integrity(ds["tp"].copy(), 2025, 2025, "ME", "sim")
    assert out_tp.sizes["time"] == 3
    assert out_tp.dtype == np.float32
    assert out_tp.attrs["units"] == "m"
    np.testing.assert_allclose(out_tp.values[:, 0, 0], [0.0024, 0.0025, 0.0026])

    # Sanity check direct helper preserves partial spatial NaNs.
    partial_times = pd.to_datetime(["2025-05-15", "2025-05-15"])
    partial = xr.DataArray(
        np.array([[10.0, np.nan], [99.0, 20.0]], dtype=np.float32),
        dims=("time", "lat"),
        coords={"time": partial_times, "lat": [0.0, 1.0]},
    )
    merged = coalesce_duplicate_times(partial)
    np.testing.assert_allclose(merged.values, [[10.0, 20.0]])


def test_make_time_integrity_coalesces_daily_hourly_yearly_and_check_time():
    proc = _make_minimal_processor()

    # Daily duplicate (first NaN, second finite)
    d_times = pd.to_datetime(["2025-05-01T00:00", "2025-05-01T06:00", "2025-05-02T00:00"])
    d_ds = xr.Dataset(
        {"tp": (("time", "lat", "lon"), np.array([np.nan, 1.5, 2.5]).reshape(3, 1, 1))},
        coords={"time": d_times, "lat": [0.0], "lon": [0.0]},
    )
    proc_d = _make_minimal_processor(date_range=("2025-05-01", "2025-05-02"))
    out_d = proc_d.make_time_integrity(d_ds, 2025, 2025, "1D", "sim")
    np.testing.assert_allclose(out_d["tp"].values[:, 0, 0], [1.5, 2.5])

    # Hourly <=24h duplicate
    h_times = pd.to_datetime(["2025-05-01T00:00", "2025-05-01T01:00", "2025-05-01T03:00"])
    h_ds = xr.Dataset(
        {"tp": (("time", "lat", "lon"), np.array([np.nan, 3.0, 4.0]).reshape(3, 1, 1))},
        coords={"time": h_times, "lat": [0.0], "lon": [0.0]},
    )
    proc_h = _make_minimal_processor(date_range=("2025-05-01 00:00", "2025-05-01 03:00"))
    out_h = proc_h.make_time_integrity(h_ds, 2025, 2025, "3Hour", "sim")
    np.testing.assert_allclose(out_h["tp"].values[:, 0, 0], [3.0, 4.0])

    # Hourly >24h duplicate
    h48_times = pd.to_datetime(["2025-05-01T00:00", "2025-05-01T12:00", "2025-05-03T00:00"])
    h48_ds = xr.Dataset(
        {"tp": (("time", "lat", "lon"), np.array([np.nan, 5.0, 6.0]).reshape(3, 1, 1))},
        coords={"time": h48_times, "lat": [0.0], "lon": [0.0]},
    )
    proc_h48 = _make_minimal_processor(date_range=("2025-05-01", "2025-05-03"))
    out_h48 = proc_h48.make_time_integrity(h48_ds, 2025, 2025, "48Hour", "sim")
    np.testing.assert_allclose(out_h48["tp"].values[:, 0, 0], [5.0, 6.0])

    # Yearly duplicate
    y_times = pd.to_datetime(["2025-01-01", "2025-06-01"])
    y_ds = xr.Dataset(
        {"tp": (("time", "lat", "lon"), np.array([np.nan, 7.0]).reshape(2, 1, 1))},
        coords={"time": y_times, "lat": [0.0], "lon": [0.0]},
    )
    out_y = proc.make_time_integrity(y_ds, 2025, 2025, "YE", "sim")
    np.testing.assert_allclose(out_y["tp"].values[:, 0, 0], [7.0])

    # check_time coalesces duplicates in intersection mode, still raises in strict mode
    dup_times = pd.to_datetime(["2025-05-01", "2025-05-01", "2025-05-02"])
    dup_ds = xr.Dataset(
        {"tp": (("time", "lat", "lon"), np.array([np.nan, 8.0, 9.0]).reshape(3, 1, 1))},
        coords={"time": dup_times, "lat": [0.0], "lon": [0.0]},
    )
    out_ct = proc.check_time(dup_ds.copy(), 2025, 2025, "1D")
    np.testing.assert_allclose(out_ct.values[:, 0, 0], [8.0, 9.0])

    strict_proc = _make_minimal_processor(time_alignment="strict")
    with pytest.raises(ValueError, match="strict time alignment requires unique time values"):
        strict_proc.check_time(dup_ds.copy(), 2025, 2025, "1D")


def test_coalesce_duplicate_times_edge_cases():
    from openbench.data._processing_time_integrity import coalesce_duplicate_times

    times = pd.to_datetime(["2025-05-15", "2025-05-15"])
    ds = xr.Dataset(
        {
            "tp": (("time", "lat"), np.array([[np.nan], [2.5]], dtype=np.float32), {"units": "m"}),
            "flag": (("time", "lat"), np.array([[1], [2]], dtype=np.int64)),
            "area": (("lat",), np.array([100.0], dtype=np.float64)),
        },
        coords={"time": times, "lat": [10.0], "extra": ("time", ["a", "b"])},
        attrs={"kind": "edge"},
    )
    out = coalesce_duplicate_times(ds)
    assert out["tp"].dtype == np.float32
    assert out["flag"].dtype == np.int64
    np.testing.assert_allclose(out["tp"].values[:, 0], [2.5])
    np.testing.assert_array_equal(out["flag"].values[:, 0], [1])
    np.testing.assert_allclose(out["area"].values, [100.0])
    assert out.coords["extra"].values.tolist() == ["a"]
    assert out.attrs["kind"] == "edge"


def test_coalesce_duplicate_times_preserves_dask_laziness():
    pytest.importorskip("dask")
    from openbench.data._processing_time_integrity import coalesce_duplicate_times

    times = pd.to_datetime(["2025-05-15", "2025-05-15"])
    da = xr.DataArray(
        np.array([[np.nan], [5.0]], dtype=np.float32),
        dims=("time", "lat"),
        coords={"time": times, "lat": [10.0]},
    ).chunk({"time": 1})
    out = coalesce_duplicate_times(da)
    assert hasattr(out.data, "dask")
    np.testing.assert_allclose(out.values[:, 0], [5.0])


def test_grib2_cfgrib_step_dim_and_scalar_time(tmp_path, monkeypatch):
    """Forecast extraction handles cfgrib-style step dims, scalar time, and auxiliary coords."""
    from types import SimpleNamespace

    from openbench.data import forecast as fc

    f1 = tmp_path / "aifs_20261224_18z.grib2"
    f2 = tmp_path / "aifs_20261225_18z.grib2"
    f1.write_bytes(b"grib1")
    f2.write_bytes(b"grib2")

    def _make_ds(init_iso, fill_vals, *, single_step=False):
        t0 = np.datetime64(init_iso)
        if single_step:
            return xr.Dataset(
                {"t2m": (("latitude", "longitude"), np.full((2, 2), fill_vals[0], dtype=np.float32), {"units": "K"})},
                coords={
                    "time": t0,
                    "step": np.array(24.0, dtype=np.float64),
                    "heightAboveGround": 2.0,
                    "latitude": [10.0, 11.0],
                    "longitude": [100.0, 101.0],
                    "valid_time": t0 + np.timedelta64(24, "h"),
                },
            )
        ds = xr.Dataset(
            {
                "t2m": (
                    ("step", "latitude", "longitude"),
                    np.stack([np.full((2, 2), v, dtype=np.float32) for v in fill_vals]),
                    {"units": "K"},
                )
            },
            coords={
                "time": t0,
                "step": ("step", np.array([0.0, 24.0], dtype=np.float64), {"units": "hours"}),
                "heightAboveGround": 2.0,
                "latitude": [10.0, 11.0],
                "longitude": [100.0, 101.0],
                "valid_time": (
                    "step",
                    np.array([t0, t0 + np.timedelta64(24, "h")], dtype="datetime64[ns]"),
                ),
            },
        )
        return ds

    datasets = {
        str(f1): lambda: _make_ds("2026-12-24T18:00:00", [280.0, 285.0]),
        str(f2): lambda: _make_ds("2026-12-25T18:00:00", [281.0, 288.0]),
    }

    def fake_open(path, **kwargs):
        return datasets[str(path)]()

    monkeypatch.setattr(fc, "open_field_dataset", fake_open)

    # 1. _header_init_time handles scalar 0-D time coordinate
    assert fc._header_init_time(f1) == pd.Timestamp("2026-12-24 18:00:00")

    # 2. _detect_layout falls back to file_per_init if unfiltered cfgrib open fails
    def fail_open(path, **kwargs):
        raise ValueError("multiple values for unique key")

    monkeypatch.setattr(fc, "open_field_dataset", fail_open)
    assert fc._detect_layout(tmp_path, {"layout": "auto"}) == "file_per_init"

    # 3. Multi-run file_per_init extraction with step dim + scalar time + valid_time
    monkeypatch.setattr(fc, "open_field_dataset", fake_open)
    opts = {"layout": "file_per_init", "lead_hours": 24}
    runs = [
        fc.ForecastRun(init_time=pd.Timestamp("2026-12-24 18:00:00"), files=(f1,)),
        fc.ForecastRun(init_time=pd.Timestamp("2026-12-25 18:00:00"), files=(f2,)),
    ]
    binding = {"varname": "t2m", "varunit": "K", "compute": None, "accumulated": None, "fallbacks": []}
    project = SimpleNamespace(years=[2026, 2026], date_range=None)
    merged, unit, deaccum, vtimes = fc._extract_variable_series(
        "file_per_init", runs, opts, binding, "Surface_Air_Temperature", project
    )
    assert unit == "K"
    assert deaccum is False
    assert vtimes == [pd.Timestamp("2026-12-25 18:00:00"), pd.Timestamp("2026-12-26 18:00:00")]
    assert merged.dims == ("time", "lat", "lon")
    np.testing.assert_allclose(merged.isel(lat=0, lon=0).values, [285.0, 288.0])
    for aux in ("step", "valid_time"):
        assert aux not in merged.coords

    # 4. Single-step file with scalar step coordinate also extracts cleanly
    f_single = tmp_path / "aifs_20261226_18z.grib2"
    f_single.write_bytes(b"grib3")
    datasets[str(f_single)] = lambda: _make_ds("2026-12-26T18:00:00", [291.0], single_step=True)
    runs_single = [fc.ForecastRun(init_time=pd.Timestamp("2026-12-26 18:00:00"), files=(f_single,))]
    merged_s, _, _, vtimes_s = fc._extract_variable_series(
        "file_per_init", runs_single, opts, binding, "Surface_Air_Temperature", project
    )
    assert vtimes_s == [pd.Timestamp("2026-12-27 18:00:00")]
    np.testing.assert_allclose(merged_s.isel(lat=0, lon=0).values, [291.0])
    for aux in ("step", "valid_time"):
        assert aux not in merged_s.coords

    # 5. file_per_init_step drops scalar cfgrib metadata before concatenating step files
    fs0 = tmp_path / "20261224180000-0h-oper-fc.grib2"
    fs24 = tmp_path / "20261224180000-24h-oper-fc.grib2"
    fs0.write_bytes(b"s0")
    fs24.write_bytes(b"s24")
    datasets[str(fs0)] = lambda: _make_ds("2026-12-24T18:00:00", [280.0], single_step=True)
    datasets[str(fs24)] = lambda: _make_ds("2026-12-24T18:00:00", [287.0], single_step=True)
    runs_step = [
        fc.ForecastRun(
            init_time=pd.Timestamp("2026-12-24 18:00:00"),
            files=(fs0, fs24),
            step_files={0.0: fs0, 24.0: fs24},
        )
    ]
    merged_step, _, _, vtimes_step = fc._extract_variable_series(
        "file_per_init_step",
        runs_step,
        {"layout": "file_per_init_step", "lead_hours": 24},
        binding,
        "Surface_Air_Temperature",
        project,
    )
    assert vtimes_step == [pd.Timestamp("2026-12-25 18:00:00")]
    np.testing.assert_allclose(merged_step.isel(lat=0, lon=0).values, [287.0])
    for aux in ("step", "valid_time"):
        assert aux not in merged_step.coords
