"""Tests for deterministic forecast metrics, Forecast_Score, min_year_threshold=0, and partial-year MPAS/CaMa."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.config.loader import ConfigError, load_config
from openbench.config.schema import ProjectConfig
from openbench.core.metrics import metrics
from openbench.core.registry import IMPLEMENTED_METRICS, IMPLEMENTED_SCORES, METRICS_ITEMS, SCORES_ITEMS
from openbench.core.scores import scores
from openbench.data import cama
from openbench.data.interval_aggregation import iter_snapshot_blocks
from openbench.data.mpas_river import _check_year


def test_forecast_metrics_registered_in_core_registry():
    expected = {"POD", "FAR", "CSI", "ETS", "HSS", "FBI", "Persistence_SS", "FSS", "ACC"}
    assert expected.issubset(IMPLEMENTED_METRICS)
    assert expected.issubset(set(METRICS_ITEMS["Forecast"]))
    assert "Forecast_Score" in IMPLEMENTED_SCORES
    assert "Forecast_Score" in SCORES_ITEMS["Forecast Scoring"]


def test_contingency_metrics_exact_values():
    # Binary at threshold=1.0:
    # t=0: s=2, o=2 -> H
    # t=1: s=2, o=2 -> H
    # t=2: s=0, o=2 -> M
    # t=3: s=2, o=0 -> FA
    # t=4: s=0, o=0 -> CN
    # t=5: s=0, o=0 -> CN
    t = pd.date_range("2026-12-20", periods=6, freq="D")
    s = xr.DataArray([2.0, 2.0, 0.0, 2.0, 0.0, 0.0], dims=("time",), coords={"time": t})
    o = xr.DataArray([2.0, 2.0, 2.0, 0.0, 0.0, 0.0], dims=("time",), coords={"time": t})
    m = metrics()
    # H=2, M=1, FA=1, CN=2, N=6
    assert np.isclose(float(m.POD(s, o, threshold=1.0)), 2 / 3)
    assert np.isclose(float(m.FAR(s, o, threshold=1.0)), 1 / 3)
    assert np.isclose(float(m.CSI(s, o, threshold=1.0)), 2 / 4)
    assert np.isclose(float(m.FBI(s, o, threshold=1.0)), 3 / 3)
    h_rand = (3 * 3) / 6.0  # 1.5
    assert np.isclose(float(m.ETS(s, o, threshold=1.0)), (2 - h_rand) / (4 - h_rand))
    assert np.isclose(float(m.HSS(s, o, threshold=1.0)), 2 * (4 - 1) / (3 * 3 + 3 * 3))
    assert np.isclose(float(m.Persistence_SS(s, o)), float(m.cp(s, o)))


def test_fss_rewards_neighborhood_match_for_displaced_storm():
    t = pd.date_range("2026-12-20", periods=2, freq="D")
    lat = np.arange(5, dtype=float)
    lon = np.arange(5, dtype=float)
    obs = np.zeros((2, 5, 5))
    sim = np.zeros((2, 5, 5))
    # Storm shifted by 1 grid cell
    obs[:, 2, 2] = 10.0
    sim[:, 2, 3] = 10.0
    o = xr.DataArray(obs, dims=("time", "lat", "lon"), coords={"time": t, "lat": lat, "lon": lon})
    s = xr.DataArray(sim, dims=("time", "lat", "lon"), coords={"time": t, "lat": lat, "lon": lon})
    m = metrics()
    point_csi = float(m.CSI(s, o, threshold=1.0).sel(lat=2, lon=2))
    neigh_fss = float(m.FSS(s, o, threshold=1.0, window=3).sel(lat=2, lon=2))
    assert point_csi == 0.0
    assert neigh_fss > 0.5


def test_acc_and_forecast_score_work_on_short_3day_forecast():
    t = pd.date_range("2026-12-20", periods=3, freq="D")
    lat = np.array([10.0, 20.0])
    lon = np.array([100.0, 110.0])
    o_vals = np.array(
        [[[280.0, 285.0], [290.0, 295.0]], [[281.0, 286.0], [291.0, 296.0]], [[279.0, 284.0], [289.0, 294.0]]]
    )
    s_vals = o_vals + 0.5
    o = xr.DataArray(o_vals, dims=("time", "lat", "lon"), coords={"time": t, "lat": lat, "lon": lon})
    s = xr.DataArray(s_vals, dims=("time", "lat", "lon"), coords={"time": t, "lat": lat, "lon": lon})

    m = metrics()
    acc_spatial = m.ACC(s, o)
    np.testing.assert_allclose(acc_spatial.values, 1.0, atol=1e-12)

    clim = xr.DataArray(np.full((2, 2), 287.5), dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    acc_clim = m.ACC(s, o, climatology=clim)
    assert np.all(np.isfinite(acc_clim.values)) and float(acc_clim.mean()) > 0.99

    sc = scores()
    fs = sc.Forecast_Score(s, o)
    assert np.all(np.isfinite(fs.values))
    assert float(fs.mean()) > 0.8


def test_min_year_threshold_defaults_to_zero_and_validates(tmp_path: Path):
    assert ProjectConfig(name="t", output_dir=str(tmp_path), years=[2026, 2026]).min_year_threshold == 0
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        """
project:
  name: minyr
  output_dir: ./out
  date_range: ["2026-12-20", "2026-12-24"]
evaluation:
  variables: [Surface_Air_Temperature]
reference:
  data_root: ./ref
  Surface_Air_Temperature: ERA5
simulation:
  IFS:
    model: IFS
    root_dir: ./ifs
""",
        encoding="utf-8",
    )
    assert load_config(cfg_path).project.min_year_threshold == 0

    bad = tmp_path / "bad.yaml"
    bad.write_text(
        cfg_path.read_text(encoding="utf-8").replace(
            'date_range: ["2026-12-20", "2026-12-24"]',
            'date_range: ["2026-12-20", "2026-12-24"]\n  min_year_threshold: -1',
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match=">= 0"):
        load_config(bad)


def test_cama_partial_year_nc_and_bin_nsimtime(tmp_path: Path):
    # 1. Sub-year NetCDF with forecast-specific origin (10 daily records starting 2026-12-20)
    nc_dir = tmp_path / "cama_nc"
    nc_dir.mkdir()
    nc_path = nc_dir / "o_outflw2026.nc"
    with netCDF4.Dataset(nc_path, "w") as nc:
        nc.createDimension("time", 10)
        nc.createDimension("lat", 2)
        nc.createDimension("lon", 2)
        tv = nc.createVariable("time", "f8", ("time",))
        tv.units = "hours since 2026-12-20 00:00:00"
        tv[:] = (np.arange(10) + 1) * 24.0
        nc.createVariable("lat", "f8", ("lat",))[:] = [30.5, 30.0]
        nc.createVariable("lon", "f8", ("lon",))[:] = [100.0, 100.5]
        fv = nc.createVariable("outflw", "f4", ("time", "lat", "lon"))
        fv.units = "m3/s"
        fv[:] = 10.0

    layout = cama.inspect_file(nc_path)
    assert layout.count == 10 and layout.hours == 24
    assert layout.time()[0] == pd.Timestamp("2026-12-20 12:00:00")
    assert layout.time()[-1] == pd.Timestamp("2026-12-29 12:00:00")

    # 2. Sub-year binary with NSIMTIME window (5 daily records)
    bin_dir = tmp_path / "cama_bin"
    bin_dir.mkdir()
    (bin_dir / "input_cmf.nam").write_text(
        "&NRUNVER\n LLEAPYR=.TRUE.\n/\n"
        "&NOUTPUT\n IFRQ_OUT=24\n/\n"
        "&NSIMTIME\n SYEAR=2026\n SMON=12\n SDAY=20\n SHOUR=0\n EYEAR=2026\n EMON=12\n EDAY=25\n EHOUR=0\n/\n"
        "&NDIMTIME\n CDIMINFO='diminfo.txt'\n/\n",
        encoding="utf-8",
    )
    (bin_dir / "diminfo.txt").write_text("2\n2\n1\n1\n1\n1\n1\n100.0\n101.0\n30.0\n31.0\n", encoding="utf-8")
    bin_path = bin_dir / "outflw2026.bin"
    np.full((5, 2, 2), 42.0, dtype="<f4").tofile(bin_path)
    bin_layout = cama.inspect_file(bin_path)
    assert bin_layout.count == 5
    assert bin_layout.time()[0] == pd.Timestamp("2026-12-20 12:00:00")
    assert bin_layout.time()[-1] == pd.Timestamp("2026-12-24 12:00:00")


def test_mpas_subyear_snapshot_blocks_and_river_bounds():
    start = datetime(2026, 12, 20, 0, 0)
    end = datetime(2026, 12, 23, 0, 0)  # 3 full days at 6h -> 13 snapshots (incl. both ends)
    stamps = [start + timedelta(hours=6 * i) for i in range(13)]
    records = [(str(ts), {"t2m": np.array([280.0 + i]), "rainnc": np.array([float(i)])}) for i, ts in enumerate(stamps)]
    blocks = list(
        iter_snapshot_blocks(
            records,
            2026,
            6,
            24,
            (1,),
            {"Surface_Air_Temperature": ("t2m",), "Precipitation": ("rainnc",)},
            {"Precipitation"},
            lambda key, delta, path: delta,
            bounds=(start, end),
        )
    )
    assert len(blocks) == 1
    times, out = blocks[0]
    assert times == [datetime(2026, 12, 20, 12), datetime(2026, 12, 21, 12), datetime(2026, 12, 22, 12)]
    np.testing.assert_allclose(out["Precipitation"][:, 0], [4.0, 4.0, 4.0])

    # Sub-year UnitCat river check passes when bounds are supplied
    river_times = pd.date_range("2026-12-20 00:00", periods=3, freq="D")
    _check_year(river_times, 2026, bounds=(start, end))


def test_forecast_threshold_and_fss_window_config_gui_hash_and_metrics(tmp_path: Path):
    import yaml

    from openbench.config.adapter import build_runner_config
    from openbench.gui.config_manager import ConfigManager
    from openbench.runner.hashing import stable_hash_data

    # Hash invariance when unset
    p_none = ProjectConfig(name="t", output_dir=str(tmp_path), years=[2026, 2026])
    hashed_none = stable_hash_data(p_none)
    assert "forecast_threshold" not in hashed_none and "fss_window" not in hashed_none

    p_set = ProjectConfig(name="t", output_dir=str(tmp_path), years=[2026, 2026], forecast_threshold=10.0, fss_window=5)
    hashed_set = stable_hash_data(p_set)
    assert hashed_set["forecast_threshold"] == 10.0 and hashed_set["fss_window"] == 5

    cfg_path = tmp_path / "fc_opts.yaml"
    cfg_path.write_text(
        """
project:
  name: fc_opts
  output_dir: ./out
  date_range: ["2026-12-20", "2026-12-24"]
  forecast_threshold: 10.0
  fss_window: 5
evaluation:
  variables: [Precipitation]
reference:
  data_root: ./ref
  Precipitation: ERA5
simulation:
  IFS:
    model: IFS
    root_dir: ./ifs
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.project.forecast_threshold == 10.0
    assert cfg.project.fss_window == 5
    runner = build_runner_config(cfg)
    assert runner.general["forecast_threshold"] == 10.0
    assert runner.general["fss_window"] == 5

    # Reject even fss_window
    bad_win = tmp_path / "bad_win.yaml"
    bad_win.write_text(cfg_path.read_text(encoding="utf-8").replace("fss_window: 5", "fss_window: 4"), encoding="utf-8")
    with pytest.raises(ConfigError, match="odd integer"):
        load_config(bad_win)

    # Metrics honor instance forecast_threshold and fss_window
    t = pd.date_range("2026-12-20", periods=4, freq="D")
    s = xr.DataArray([5.0, 12.0, 0.0, 15.0], dims=("time",), coords={"time": t})
    o = xr.DataArray([12.0, 12.0, 0.0, 5.0], dims=("time",), coords={"time": t})
    m = metrics()
    m.forecast_threshold = 10.0
    m.fss_window = 5
    # At thr=10: H=1 (t=1), M=1 (t=0), FA=1 (t=3), CN=1 (t=2)
    assert np.isclose(float(m.POD(s, o)), 0.5)
    assert np.isclose(float(m.FAR(s, o)), 0.5)

    # GUI ConfigManager roundtrip preserves date_range, forecast_threshold, fss_window, and forecast
    mgr = ConfigManager()
    raw_yaml = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_yaml["simulation"]["IFS"]["forecast"] = {"init_hours": [0], "lead_hours": 24}
    gui_cfg = mgr._convert_unified_to_gui_format(raw_yaml) if hasattr(mgr, "_convert_unified_to_gui_format") else None
    if gui_cfg is not None:
        assert gui_cfg["general"]["date_range"] == ["2026-12-20", "2026-12-24"]
        assert gui_cfg["general"]["forecast_threshold"] == 10.0
        assert gui_cfg["general"]["fss_window"] == 5
        assert gui_cfg["sim_data"]["source_configs"]["IFS"]["forecast"]["lead_hours"] == 24
        exported = yaml.safe_load(mgr.generate_config_yaml(gui_cfg))
        assert exported["project"]["forecast_threshold"] == 10.0
        assert exported["project"]["fss_window"] == 5
        assert exported["project"]["date_range"] == ["2026-12-20", "2026-12-24"]


def test_forecast_metric_colorbars_and_cli_guidance_and_render():
    from openbench.cli._metric_guidance import metric_score_errors
    from openbench.cli.init_cmd import _render_project_section
    from openbench.visualization.Fig_toolbox import get_index

    for name in ("POD", "FAR", "CSI", "FSS", "Forecast_Score"):
        _, mticks, _, _, _ = get_index(0.0, 1.0, "coolwarm", name)
        assert min(mticks) >= 0.0 and max(mticks) <= 1.0
    for name in ("ACC", "ETS", "HSS", "Persistence_SS"):
        _, mticks, _, _, _ = get_index(-1.0, 1.0, "coolwarm", name)
        assert min(mticks) >= -1.0 and max(mticks) <= 1.0
    _, mticks_fbi, _, _, _ = get_index(0.0, 2.0, "coolwarm", "FBI")
    assert min(mticks_fbi) >= 0.0

    # Single-year annual sample guidance flags Persistence_SS and ACC
    class _Cfg:
        class project:
            years = [2026, 2026]

        class evaluation:
            variables = ["Surface_Air_Temperature"]

        metrics = ["Persistence_SS", "ACC"]
        scores = []

    errs = metric_score_errors(_Cfg, "Year")
    assert any("Persistence_SS" in e for e in errs)
    assert any("ACC" in e for e in errs)

    # _render_project_section outputs date_range and commented forecast controls
    lines: list[str] = []
    _render_project_section(
        lines,
        {"name": "demo", "output_dir": "./out", "years": [2026, 2026], "date_range": ["2026-12-20", "2026-12-24"]},
    )
    rendered = "\n".join(lines)
    assert "date_range:" in rendered
    assert "# forecast_threshold:" in rendered
    assert "# fss_window:" in rendered
    assert "# min_year_threshold:" in rendered
