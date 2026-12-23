"""Tests for the model-agnostic rolling forecast engine (Phase 2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.cli.check import _simulation_findings
from openbench.config.loader import ConfigError, load_config
from openbench.config.schema import ProjectConfig, SimulationEntry
from openbench.data.forecast import prepare_entry
from openbench.data.registry import RegistryManager
from openbench.runner.hashing import stable_hash_data


def _write_rectilinear_nc(
    path: Path,
    init_ts: pd.Timestamp,
    steps: list[int],
    base_temp: float,
    rain_per_step: float,
    *,
    extra_vars=None,
):
    times = [init_ts + pd.Timedelta(hours=h) for h in steps]
    lats = np.array([10.0, 20.0])
    lons = np.array([100.0, 110.0])
    t2m = np.full((len(steps), 2, 2), base_temp, dtype=np.float32)
    for i, h in enumerate(steps):
        t2m[i] += h / 100.0
    tp = np.zeros((len(steps), 2, 2), dtype=np.float32)
    for i, h in enumerate(steps):
        tp[i] = rain_per_step * (h / 6.0)
    data = {
        "t2m": (("time", "latitude", "longitude"), t2m, {"units": "K"}),
        "tp": (("time", "latitude", "longitude"), tp, {"units": "m"}),
    }
    if extra_vars:
        data.update(extra_vars)
    ds = xr.Dataset(data, coords={"time": times, "latitude": lats, "longitude": lons})
    ds.attrs["forecast_reference_time"] = init_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    ds.to_netcdf(path)


def test_forecast_loader_expansion_and_validation(tmp_path: Path):
    cfg_path = tmp_path / "fc.yaml"
    cfg_path.write_text(
        """
project:
  name: fc_expand
  output_dir: ./out
  date_range: ["2026-12-20", "2026-12-25"]
  tim_res: Day
evaluation:
  variables: [Surface_Air_Temperature]
reference:
  data_root: ./ref
  Surface_Air_Temperature: ERA5
simulation:
  IFS:
    model: IFS
    root_dir: ./ifs
    forecast:
      init_hours: [0]
      lead_hours: [24, 48]
  WRF:
    model: WRF
    root_dir: ./wrf
    forecast:
      layout: dir_per_init
      lead_windows: [[0, 24], [24, 48]]
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert list(cfg.simulation.keys()) == ["IFS_24h", "IFS_48h", "WRF_0h_24h", "WRF_24h_48h"]
    assert cfg.simulation["IFS_24h"].forecast["lead_hours"] == 24
    assert cfg.simulation["WRF_24h_48h"].forecast["lead_window"] == [24, 48]

    # Conflicting keys rejected
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        cfg_path.read_text(encoding="utf-8").replace(
            "lead_hours: [24, 48]", "lead_hours: [24]\n      lead_window: [0, 24]"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="exactly one"):
        load_config(bad)

    # stable_hash_data omits forecast when None
    e_none = SimulationEntry(model="IFS", root_dir=str(tmp_path))
    e_fc = SimulationEntry(model="IFS", root_dir=str(tmp_path), forecast={"layout": "auto", "lead_hours": 24})
    assert "forecast" not in stable_hash_data(e_none)
    assert stable_hash_data(e_fc)["forecast"]["lead_hours"] == 24


def test_file_per_init_intra_init_deaccumulation_and_cache(tmp_path: Path):
    src = tmp_path / "ifs"
    out = tmp_path / "out"
    src.mkdir()
    steps = [0, 6, 12, 18, 24, 30, 36, 42, 48]
    # Different rain rates across inits: cross-init differencing would produce wrong values!
    _write_rectilinear_nc(src / "ifs_20261220_00z.nc", pd.Timestamp("2026-12-20 00:00"), steps, 280.0, 0.001)
    _write_rectilinear_nc(src / "ifs_20261221_00z.nc", pd.Timestamp("2026-12-21 00:00"), steps, 290.0, 0.002)
    _write_rectilinear_nc(src / "ifs_20261222_00z.nc", pd.Timestamp("2026-12-22 00:00"), steps, 300.0, 0.003)

    project = ProjectConfig(
        name="fc_test",
        output_dir=str(out),
        years=[2026, 2026],
        date_range=["2026-12-20", "2026-12-25"],
        tim_res="Day",
    )
    entry = SimulationEntry(
        model="IFS",
        root_dir=str(src),
        forecast={"layout": "auto", "init_hours": [0], "lead_window": [24, 48], "agg": "last"},
    )
    mat = prepare_entry(entry, project, ["Surface_Air_Temperature", "Precipitation"], label="IFS_d2")
    assert mat.forecast is None
    assert mat.variables["Precipitation"]["accumulated"] == "none"

    t_ds = xr.open_dataset(Path(mat.root_dir) / "Surface_Air_Temperature.nc")
    p_ds = xr.open_dataset(Path(mat.root_dir) / "Precipitation.nc")
    try:
        np.testing.assert_allclose(t_ds["Surface_Air_Temperature"].values[:, 0, 0], [280.48, 290.48, 300.48], rtol=1e-5)
        # Window [24, 48] = 4 six-hour steps over 24h -> (4 * rain_per_step) / 24 m hr-1
        expected_p = np.array([0.004, 0.008, 0.012]) / 24.0
        np.testing.assert_allclose(p_ds["Precipitation"].values[:, 0, 0], expected_p, rtol=1e-5)
        assert list(pd.DatetimeIndex(p_ds["time"].values)) == [
            pd.Timestamp("2026-12-21 12:00"),
            pd.Timestamp("2026-12-22 12:00"),
            pd.Timestamp("2026-12-23 12:00"),
        ]
    finally:
        t_ds.close()
        p_ds.close()

    # Cache hit on second run
    marker = Path(mat.root_dir) / ".ready.json"
    mtime_before = marker.stat().st_mtime_ns
    mat2 = prepare_entry(entry, project, ["Surface_Air_Temperature", "Precipitation"], label="IFS_d2")
    assert mat2.root_dir == mat.root_dir
    assert marker.stat().st_mtime_ns == mtime_before


def test_file_per_init_step_layout(tmp_path: Path):
    src = tmp_path / "od"
    out = tmp_path / "out"
    src.mkdir()
    for day in (20, 21):
        init_ts = pd.Timestamp(f"2026-12-{day} 00:00")
        for step in (0, 24, 48):
            _write_rectilinear_nc(
                src / f"202612{day}000000-{step}h-oper-fc.nc",
                init_ts,
                [step],
                280.0 + day,
                0.006,
            )
    project = ProjectConfig(
        name="od_test",
        output_dir=str(out),
        years=[2026, 2026],
        date_range=["2026-12-20", "2026-12-24"],
        tim_res="Day",
    )
    entry = SimulationEntry(
        model="IFS",
        root_dir=str(src),
        forecast={"layout": "auto", "lead_hours": 48, "init_hours": [0]},
    )
    mat = prepare_entry(entry, project, ["Surface_Air_Temperature", "Precipitation"], label="OD_48h")
    with xr.open_dataset(Path(mat.root_dir) / "Precipitation.nc") as ds:
        # Preceding step is 24h, so (tp(48)-tp(24))/24 = (4 * 0.006) / 24 = 0.001 m hr-1
        np.testing.assert_allclose(ds["Precipitation"].values[:, 0, 0], [0.001, 0.001], rtol=1e-5)


def test_multi_init_dataset_and_ensemble_member(tmp_path: Path):
    src = tmp_path / "ens"
    out = tmp_path / "out"
    src.mkdir()
    inits = pd.date_range("2026-12-20", periods=3, freq="D")
    steps = np.array([np.timedelta64(h, "h") for h in (0, 24, 48)])
    numbers = np.array([1, 2, 3])
    data = np.zeros((3, 3, 3, 2, 2), dtype=np.float32)
    for m_idx, m in enumerate(numbers):
        data[:, m_idx, :, :, :] = 280.0 + m
    ds = xr.Dataset(
        {"t2m": (("init_time", "number", "step", "latitude", "longitude"), data, {"units": "K"})},
        coords={
            "init_time": inits,
            "number": numbers,
            "step": steps,
            "latitude": [0.0, 1.0],
            "longitude": [10.0, 11.0],
        },
    )
    ds.to_netcdf(src / "wb2_sample.nc")

    project = ProjectConfig(
        name="ens_test", output_dir=str(out), years=[2026, 2026], date_range=["2026-12-20", "2026-12-25"], tim_res="Day"
    )
    entry_no_member = SimulationEntry(model="AIFS", root_dir=str(src), forecast={"layout": "auto", "lead_hours": 24})
    with pytest.raises(ValueError, match="ensemble dimension"):
        prepare_entry(entry_no_member, project, ["Surface_Air_Temperature"], label="ENS")

    entry_mean = SimulationEntry(
        model="AIFS", root_dir=str(src), forecast={"layout": "auto", "lead_hours": 24, "member": "mean"}
    )
    mat_mean = prepare_entry(entry_mean, project, ["Surface_Air_Temperature"], label="ENS_mean")
    with xr.open_dataset(Path(mat_mean.root_dir) / "Surface_Air_Temperature.nc") as res:
        np.testing.assert_allclose(res["Surface_Air_Temperature"].values[:, 0, 0], [282.0, 282.0, 282.0])

    entry_m1 = SimulationEntry(
        model="AIFS", root_dir=str(src), forecast={"layout": "auto", "lead_hours": 24, "member": 1}
    )
    mat_m1 = prepare_entry(entry_m1, project, ["Surface_Air_Temperature"], label="ENS_m1")
    with xr.open_dataset(Path(mat_m1.root_dir) / "Surface_Air_Temperature.nc") as res:
        np.testing.assert_allclose(res["Surface_Air_Temperature"].values[:, 0, 0], [281.0, 281.0, 281.0])


def test_dir_per_init_unstructured_and_duplicate_valid_time_guard(tmp_path: Path):
    src = tmp_path / "mpas_fc"
    out = tmp_path / "out"
    for tag in ("2026122000", "2026122012", "2026122100"):
        d = src / tag
        d.mkdir(parents=True)
        init_ts = pd.to_datetime(tag, format="%Y%m%d%H")
        times = [init_ts + pd.Timedelta(hours=h) for h in (0, 24, 48)]
        ds = xr.Dataset(
            {"t2m": (("time", "nCells"), np.full((3, 4), 285.0, dtype=np.float32), {"units": "K"})},
            coords={
                "time": times,
                "latCell": (("nCells",), np.array([0.0, 1.0, 2.0, 3.0])),
                "lonCell": (("nCells",), np.array([10.0, 11.0, 12.0, 13.0])),
            },
        )
        ds.to_netcdf(d / "diag.nc")

    project = ProjectConfig(
        name="dir_test", output_dir=str(out), years=[2026, 2026], date_range=["2026-12-20", "2026-12-25"], tim_res="Day"
    )
    # Overlapping 00Z+12Z with 24h lead_window triggers duplicate valid_time? Actually midpoint differs by 12h;
    # test exact duplicate by setting two files with same valid_time via custom check.
    entry_ok = SimulationEntry(
        model="IFS",
        root_dir=str(src),
        forecast={"layout": "dir_per_init", "init_hours": [0], "lead_hours": 24},
    )
    mat = prepare_entry(entry_ok, project, ["Surface_Air_Temperature"], label="MPAS_24h")
    with xr.open_dataset(Path(mat.root_dir) / "Surface_Air_Temperature.nc") as ds:
        assert "nCells" in ds.dims
        assert ds.sizes["time"] == 2

    # Force duplicate valid_time using 2026122000 + lead 36h and 2026122012 + lead 24h?
    # Better: duplicate valid_time in multi_init_dataset where both inits land on same timestamp.
    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    dup_ds = xr.Dataset(
        {"t2m": (("init_time", "step", "lat"), np.ones((2, 1, 1)), {"units": "K"})},
        coords={
            "init_time": [pd.Timestamp("2026-12-20 00:00"), pd.Timestamp("2026-12-20 00:00")],
            "step": [np.timedelta64(24, "h")],
            "lat": [0.0],
        },
    )
    dup_ds.to_netcdf(dup_dir / "dup.nc")
    with pytest.raises(ValueError, match="Duplicate valid_time"):
        prepare_entry(
            SimulationEntry(model="IFS", root_dir=str(dup_dir), forecast={"layout": "auto", "lead_hours": 24}),
            project,
            ["Surface_Air_Temperature"],
            label="DUP",
        )


def test_cli_check_reports_rolling_forecast(tmp_path: Path):
    src = tmp_path / "ifs"
    src.mkdir()
    _write_rectilinear_nc(src / "ifs_20261220_00z.nc", pd.Timestamp("2026-12-20 00:00"), [0, 24], 280.0, 0.001)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"""
project:
  name: chk
  output_dir: {tmp_path / "out"}
  date_range: ["2026-12-20", "2026-12-22"]
  tim_res: Day
evaluation:
  variables: [Surface_Air_Temperature]
reference:
  data_root: {tmp_path / "ref"}
  Surface_Air_Temperature: ERA5
simulation:
  IFS_24h:
    model: IFS
    root_dir: {src}
    forecast:
      init_hours: [0]
      lead_hours: 24
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    findings = _simulation_findings(cfg, RegistryManager(), comparison_only=False, mode="quick")
    assert findings["IFS_24h"]["errors"] == []
    assert any("Rolling forecast" in msg for msg in findings["IFS_24h"]["info"])


def test_forecast_range_and_edges_shorthand(tmp_path: Path):
    cfg_path = tmp_path / "shorthand.yaml"
    cfg_path.write_text(
        """
project:
  name: fc_shorthand
  output_dir: ./out
  date_range: ["2026-12-20", "2026-12-25"]
  tim_res: Day
evaluation:
  variables: [Surface_Air_Temperature]
reference:
  data_root: ./ref
  Surface_Air_Temperature: ERA5
simulation:
  IFS:
    model: IFS
    root_dir: ./ifs
    forecast:
      init_hours: [0]
      lead_windows:
        start: 0
        end: 96
        step: 24
  AIFS:
    model: AIFS
    root_dir: ./aifs
    forecast:
      init_hours: [0]
      lead_windows:
        edges: [0, 24, 48, 64, 96]
  WRF:
    model: WRF
    root_dir: ./wrf
    forecast:
      layout: dir_per_init
      lead_hours:
        start: 24
        end: 72
        step: 24
  SLIDE:
    model: IFS
    root_dir: ./slide
    forecast:
      lead_windows:
        start: 0
        end: 48
        step: 12
        width: 24
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert list(cfg.simulation.keys()) == [
        "IFS_0h_24h",
        "IFS_24h_48h",
        "IFS_48h_72h",
        "IFS_72h_96h",
        "AIFS_0h_24h",
        "AIFS_24h_48h",
        "AIFS_48h_64h",
        "AIFS_64h_96h",
        "WRF_24h",
        "WRF_48h",
        "WRF_72h",
        "SLIDE_0h_24h",
        "SLIDE_12h_36h",
        "SLIDE_24h_48h",
    ]
    assert cfg.simulation["AIFS_48h_64h"].forecast["lead_window"] == [48, 64]
    assert cfg.simulation["SLIDE_12h_36h"].forecast["lead_window"] == [12, 36]

    # Non-increasing edges rejected
    bad_edges = tmp_path / "bad_edges.yaml"
    bad_edges.write_text(
        cfg_path.read_text(encoding="utf-8").replace("[0, 24, 48, 64, 96]", "[0, 48, 24, 96]"),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="strictly increasing"):
        load_config(bad_edges)

    # Bad range step rejected
    bad_step = tmp_path / "bad_step.yaml"
    bad_step.write_text(
        cfg_path.read_text(encoding="utf-8").replace("step: 24\n  AIFS:", "step: 0\n  AIFS:"),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="step > 0"):
        load_config(bad_step)

    # Excessive range expansion capped
    huge = tmp_path / "huge.yaml"
    huge.write_text(
        cfg_path.read_text(encoding="utf-8")
        .replace("end: 72", "end: 2000")
        .replace("step: 24\n  SLIDE:", "step: 1\n  SLIDE:"),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="maximum 500"):
        load_config(huge)
