"""Tests for multi-threshold/window verification, GUI ForecastConfigDialog, GRIB filter_by_keys, and pure HEALPix."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.config.adapter import build_legacy_namelists
from openbench.config.loader import ConfigError, load_config
from openbench.core.evaluation import Evaluation_grid
from openbench.core.metrics import metrics as Metrics
from openbench.data._processing_selection import open_field_dataset
from openbench.data.coordinates import healpix_pix2ang, spatial_geometry, with_cell_coordinates

# ---------------------------------------------------------------------------
# 1. Multi-threshold & multi-window forecast verification
# ---------------------------------------------------------------------------


def test_load_config_multi_threshold_and_window(tmp_path: Path):
    ref_dir = tmp_path / "ref"
    sim_dir = tmp_path / "sim"
    ref_dir.mkdir()
    sim_dir.mkdir()
    cfg_path = tmp_path / "openbench.yaml"
    cfg_path.write_text(
        f"""
project:
  name: multi_fc
  output_dir: {tmp_path / "out"}
  years: [2025, 2025]
  tim_res: Day
  grid_res: 1.0
  forecast_threshold: [0.1, 10.0, 25.0, 10.0]
  fss_window: [3, 5, 3]
evaluation:
  variables: [Precipitation]
reference:
  data_root: {ref_dir}
  Precipitation: ERA5
simulation:
  IFS_run:
    model: IFS
    root_dir: {sim_dir}
    variables:
      Precipitation:
        filter_by_keys:
          typeOfLevel: surface
          shortName: tp
metrics: [POD, FSS]
scores: []
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.project.forecast_threshold == [0.1, 10.0, 25.0]
    assert cfg.project.fss_window == [3, 5]

    _, _, sim_nml = build_legacy_namelists(cfg, comparison_only=True)
    assert sim_nml["Precipitation"]["IFS_run_filter_by_keys"] == {"typeOfLevel": "surface", "shortName": "tp"}

    # Single-item list normalizes to scalar.
    cfg_single = tmp_path / "single.yaml"
    cfg_single.write_text(
        cfg_path.read_text(encoding="utf-8").replace("[0.1, 10.0, 25.0, 10.0]", "[2.5]").replace("[3, 5, 3]", "[5]"),
        encoding="utf-8",
    )
    single = load_config(cfg_single)
    assert single.project.forecast_threshold == 2.5
    assert single.project.fss_window == 5

    # Invalid even FSS window or empty list rejected.
    bad = tmp_path / "bad.yaml"
    bad.write_text(cfg_path.read_text(encoding="utf-8").replace("[3, 5, 3]", "[3, 4]"), encoding="utf-8")
    with pytest.raises(ConfigError, match="odd"):
        load_config(bad)


def test_fss_honors_instance_window_and_multi_outputs(tmp_path: Path):
    times = pd.date_range("2025-01-01", periods=2, freq="D")
    lat = np.arange(0.5, 5.5, 1.0)
    lon = np.arange(0.5, 5.5, 1.0)
    obs = np.zeros((2, 5, 5), dtype=float)
    sim = np.zeros((2, 5, 5), dtype=float)
    obs[:, 2, 2] = 15.0
    sim[:, 2, 4] = 15.0  # 2 grid cells away: outside w=3, inside w=5!

    o_da = xr.DataArray(obs, dims=("time", "lat", "lon"), coords={"time": times, "lat": lat, "lon": lon})
    s_da = xr.DataArray(sim, dims=("time", "lat", "lon"), coords={"time": times, "lat": lat, "lon": lon})
    m = Metrics()
    m.forecast_threshold = 10.0
    m.fss_window = 5
    fss_w5 = m.FSS(s_da, o_da)
    m.fss_window = 3
    fss_w3 = m.FSS(s_da, o_da)
    # Centered at (lat=2.5, lon=2.5): w=3 spans lon=[1.5..3.5] (misses sim at 4.5), w=5 spans [0.5..4.5] (hits sim).
    assert float(fss_w5.sel(lat=2.5, lon=2.5).values.item()) > 0.0
    assert float(fss_w3.sel(lat=2.5, lon=2.5).values.item()) == 0.0

    # End-to-end Evaluation_grid writes suffixed files for extra thresholds & windows.
    casedir = tmp_path / "multi_case"
    (casedir / "data").mkdir(parents=True)
    o_da.to_dataset(name="Precipitation").to_netcdf(casedir / "data" / "Precipitation_ref_Obs_Precipitation.nc")
    s_da.to_dataset(name="Precipitation").to_netcdf(casedir / "data" / "Precipitation_sim_Sim_Precipitation.nc")
    info = {
        "item": "Precipitation",
        "ref_source": "Obs",
        "sim_source": "Sim",
        "ref_varname": "Precipitation",
        "sim_varname": "Precipitation",
        "casedir": str(casedir),
        "metrics": ["POD", "FSS"],
        "scores": [],
        "forecast_threshold": [0.1, 10.0],
        "fss_window": [3, 5],
        "num_cores": 1,
        "only_drawing": False,
        "compare_tim_res": "Day",
        "syear": 2025,
        "eyear": 2025,
        "min_year": 0,
    }
    with patch("openbench.core.evaluation.make_plot_index_grid"):
        Evaluation_grid(info, {}).make_Evaluation()

    metrics_dir = casedir / "metrics"
    assert (metrics_dir / "Precipitation_ref_Obs_sim_Sim_POD.nc").is_file()
    assert (metrics_dir / "Precipitation_ref_Obs_sim_Sim_POD_thr10.nc").is_file()
    assert (metrics_dir / "Precipitation_ref_Obs_sim_Sim_FSS.nc").is_file()
    assert (metrics_dir / "Precipitation_ref_Obs_sim_Sim_FSS_thr0p1_w5.nc").is_file()
    assert (metrics_dir / "Precipitation_ref_Obs_sim_Sim_FSS_thr10_w3.nc").is_file()
    assert (metrics_dir / "Precipitation_ref_Obs_sim_Sim_FSS_thr10_w5.nc").is_file()


@pytest.mark.parametrize("chunked", [False, True])
def test_close_thresholds_preserve_values_and_grid_metadata(tmp_path, chunked):
    thresholds = [0.1, 1.000001, 1.000002]
    runner = Evaluation_grid(
        dict(
            item="Precipitation",
            ref_source="Obs",
            sim_source="Sim",
            casedir=str(tmp_path),
            metrics=["POD", "FSS", "Brier_Score"],
            forecast_threshold=thresholds,
            fss_window=[1, 3],
        ),
        {},
    )
    obs = xr.DataArray(np.full((2, 3, 3), 2.0), dims=("time", "lat", "lon"), attrs={"units": "mm day-1"})
    sim = xr.full_like(obs, 1.0000015)
    if chunked:
        obs, sim = obs.chunk(time=1), sim.chunk(time=1)
    runner._ensemble_sim = xr.concat([sim, obs], dim="member")
    runner._ensemble_obs = obs
    if chunked:
        runner._process_chunked_metrics(sim, obs, {}, workers=2)
    else:
        runner.output_manager = None
        runner._process_metrics_in_order(sim, obs)

    assert len(list((tmp_path / "metrics").glob("*.nc"))) == 12
    for metric in runner.metrics:
        stem = f"Precipitation_ref_Obs_sim_Sim_{metric}"
        windows = [1, 3] if metric == "FSS" else [None]
        pairs = [(t, w) for t in thresholds for w in windows]
        with xr.open_dataarray(tmp_path / "metrics" / f"{stem}.nc") as primary:
            suffixes = ["", *json.loads(primary.attrs["forecast_variants"])]
        for suffix, (threshold, window) in zip(suffixes, pairs, strict=True):
            with xr.open_dataarray(tmp_path / "metrics" / f"{stem}{suffix}.nc") as result:
                assert result.attrs["forecast_threshold"] == threshold
                assert result.attrs["threshold_units"] == "mm day-1"
                assert result.attrs.get("fss_window") == window
                detected = threshold <= 1.0000015
                expected = (0.0 if detected else 0.25) if metric == "Brier_Score" else float(detected)
                np.testing.assert_allclose(result, expected)


# ---------------------------------------------------------------------------
# 2. GRIB filter_by_keys propagation
# ---------------------------------------------------------------------------


def test_grib_filter_by_keys_passed_to_xarray(tmp_path: Path):
    grib_file = tmp_path / "sample.grib2"
    grib_file.write_bytes(b"GRIB")

    import builtins

    real_import = builtins.__import__
    fake_ds = xr.Dataset({"tp": (("lat", "lon"), np.ones((2, 2)))})
    with patch(
        "builtins.__import__",
        side_effect=lambda n, *a, **kw: SimpleNamespace() if n == "cfgrib" else real_import(n, *a, **kw),
    ):
        with patch("xarray.open_dataset", return_value=fake_ds) as mock_open:
            open_field_dataset(str(grib_file), filter_by_keys={"typeOfLevel": "surface", "shortName": "tp"})
            assert mock_open.call_args.kwargs["engine"] == "cfgrib"
            assert mock_open.call_args.kwargs["backend_kwargs"] == {
                "filter_by_keys": {"typeOfLevel": "surface", "shortName": "tp"}
            }


# ---------------------------------------------------------------------------
# 3. Pure HEALPix coordinate generation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nside", [1, 2, 4, 8])
def test_healpix_ring_and_nested_bijection_and_bounds(nside: int):
    npix = 12 * nside * nside
    ipix = np.arange(npix)
    lat_r, lon_r = healpix_pix2ang(nside, ipix, nest=False)
    lat_n, lon_n = healpix_pix2ang(nside, ipix, nest=True)

    assert lat_r.shape == (npix,) and lon_r.shape == (npix,)
    assert np.all((lat_r >= -90.0) & (lat_r <= 90.0))
    assert np.all((lon_r >= -180.0) & (lon_r < 180.0))
    # North/south hemisphere symmetry in ring order.
    np.testing.assert_allclose(lat_r, -lat_r[::-1], atol=1e-12)
    # NESTED must produce the exact same set of pixel centers as RING.
    pts_r = np.sort(np.round(lat_r * 1e6) * 1e9 + np.round(lon_r * 1e6))
    pts_n = np.sort(np.round(lat_n * 1e6) * 1e9 + np.round(lon_n * 1e6))
    np.testing.assert_array_equal(pts_n, pts_r)
    # Per-pixel Górski/healpy reference checks (catches kshift off-by-one bugs).
    if nside == 2:
        np.testing.assert_allclose(lat_n[0], np.rad2deg(np.arcsin(1.0 / 3.0)), atol=1e-9)
        np.testing.assert_allclose(lon_n[0], 45.0, atol=1e-9)
        # Pixel 1 lies in equatorial ring jr=2 (odd row offset) for face 0.
        np.testing.assert_allclose(lat_n[1], np.rad2deg(np.arcsin(2.0 / 3.0)), atol=1e-9)
        np.testing.assert_allclose(lon_n[1], 67.5, atol=1e-9)
    elif nside == 1:
        np.testing.assert_allclose(lat_n[0], np.rad2deg(np.arcsin(2.0 / 3.0)), atol=1e-9)
        np.testing.assert_allclose(lon_n[0], 45.0, atol=1e-9)
        # Face 4 is the first equatorial face: center is at (lat=0, lon=0).
        np.testing.assert_allclose(lat_n[4], 0.0, atol=1e-9)
        np.testing.assert_allclose(lon_n[4], 0.0, atol=1e-9)


def test_healpix_validation_and_dataset_attachment():
    with pytest.raises(ValueError, match="positive integer"):
        healpix_pix2ang(0, [0])
    with pytest.raises(ValueError, match="power-of-two"):
        healpix_pix2ang(3, [0], nest=True)
    with pytest.raises(ValueError, match="out of range"):
        healpix_pix2ang(1, [12])

    nside = 2
    npix = 12 * nside * nside
    ds = xr.Dataset(
        {
            "t2m": (("time", "ncells"), np.ones((2, npix))),
            "crs": xr.DataArray(
                np.int32(0),
                attrs={"grid_mapping_name": "healpix", "healpix_nside": nside, "healpix_order": "ring"},
            ),
        },
        coords={"time": pd.date_range("2025-01-01", periods=2)},
    )
    assert spatial_geometry(ds, xarray=True) == "unstructured"
    attached = with_cell_coordinates(ds)
    assert "lat" in attached.coords and "lon" in attached.coords
    assert attached.lat.dims == ("ncells",) and attached.lon.dims == ("ncells",)
    assert attached.lat.attrs["units"] == "degrees_north"
    assert attached.lon.attrs["units"] == "degrees_east"


# ---------------------------------------------------------------------------
# 4. GUI ForecastConfigDialog roundtrip
# ---------------------------------------------------------------------------


def test_gui_forecast_config_dialog_roundtrip(qapp):
    from openbench.gui.pages.page_sim_data import ForecastConfigDialog

    initial = {
        "layout": "dir_per_init",
        "lead_windows": {"edges": [0, 24, 48]},
        "member": "all",
        "sub_dir": "CoLM",
        "file_glob": "*hist*.nc",
        "init_hours": [0, 12],
    }
    dlg = ForecastConfigDialog("CRESM_case", initial)
    assert dlg.forecast_config() == initial

    dlg.cb_enable.setChecked(False)
    assert dlg.forecast_config() is None
