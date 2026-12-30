"""MPAS-to-station sampling uses the native mesh and the ordinary station artifacts."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data.mpas_mesh import MpasMesh
from openbench.data.mpas_output import write_fields
from openbench.data.processing import DatasetProcessing
from openbench.util.netcdf import write_netcdf_atomic


def _processor(tmp_path, stations, prefix="native_diag_", years=(2001, 2001), **options):
    table = tmp_path / "sites.csv"
    pd.DataFrame(stations, columns=["ID", "ref_lat", "ref_lon", "use_syear", "use_eyear"]).to_csv(table, index=False)
    cfg = dict(
        item="Surface_Specific_Humidity",
        casedir=str(tmp_path),
        ref_source="OBS",
        sim_source="MPAS",
        ref_varname="q",
        sim_varname="Surface_Specific_Humidity",
        ref_data_type="stn",
        sim_data_type="grid",
        ref_fulllist=str(table),
        sim_dir=str(tmp_path),
        sim_prefix=prefix,
        sim_suffix="",
        sim_data_groupby="Year",
        sim_tim_res="Month",
        compare_tim_res="Month",
        sim_varunit="kg kg-1",
        sim_syear=years[0],
        sim_eyear=years[1],
        use_syear=years[0],
        use_eyear=years[1],
        compare_grid_res=0.001,
        num_cores=1,
    )
    cfg.update(options)
    return DatasetProcessing(cfg)


def _year(tmp_path, proc, year=2001, *, ids=(3, 4, 5), times=None, tim_res=None):
    mesh = MpasMesh(
        np.array(ids),
        np.array([True, False, True]),
        np.ones(3),
        np.array([0.0, 0.0, 0.0]),
        np.array([179.0, -179.0, -177.0]),
    )
    if times is None:
        times = [datetime(year, m, 15) for m in range(1, 13)]
    values = np.broadcast_to(np.array([year - 2000.0, np.nan, 5.0]), (len(times), 3))
    write_fields(
        tmp_path / f"{proc.sim_prefix}{year}.nc", year, mesh, None, [(times, {proc.item: values})], tim_res=tim_res
    )


@pytest.mark.parametrize("prefix", ["native_diag_", "native_history_"])
def test_native_points_keep_cell_id_and_avoid_regular_grid(tmp_path, prefix, monkeypatch):
    proc = _processor(
        tmp_path,
        [
            ("near", 0, -181.2, 2001, 2002),
            ("second", 0, -176.8, 2002, 2002),
            ("masked", 0, -179.1, 2001, 2002),
            ("far", 0, -130, 2001, 2002),
            ("unknown", np.nan, np.nan, 2001, 2002),
        ],
        prefix,
        years=(2001, 2002),
    )
    for year in (2001, 2002):
        _year(tmp_path, proc, year)
    monkeypatch.setattr(proc, "prepare_grid_data", lambda *_: pytest.fail("regular regridding"))
    folder = tmp_path / "data/stn_OBS_MPAS"
    missing = folder / f"{proc.item}_sim_masked_2001_2002.nc"
    missing.touch()
    proc.prepare_source("sim")
    assert not missing.exists()
    for name in ["masked", "far", "unknown"]:
        assert (folder / f"{proc.item}_sim_{name}_2001_2002.skip.txt").read_text()
    with xr.open_dataset(folder / f"{proc.item}_sim_near_2001_2002.nc") as ds:
        assert ds[proc.item].dims == ("time", "lat", "lon")
        assert ds.cellID.item() == 3 and ds.lon.item() == 179
        assert ds[proc.item].attrs["units"] == "unitless"
        np.testing.assert_array_equal(ds[proc.item].values.ravel(), np.repeat([1.0, 2.0], 12))
        assert ds.indexes["time"][0] == pd.Timestamp("2001-01-31")
    with xr.open_dataset(folder / f"{proc.item}_sim_second_2002_2002.nc") as ds:
        assert len(ds.time) == 12 and ds.cellID.item() == 5


def test_native_grid_change_fails_before_writing(tmp_path):
    proc = _processor(tmp_path, [("near", 0, 179, 2001, 2002)], years=(2001, 2002))
    _year(tmp_path, proc)
    _year(tmp_path, proc, 2002, ids=(5, 4, 3))
    with pytest.raises(ValueError, match="MPAS"):
        proc.prepare_source("sim")
    assert not list((tmp_path / "data/stn_OBS_MPAS").glob("*.nc"))


@pytest.mark.parametrize("shift", [0, 8])
def test_regular_grid_with_same_prefix_uses_normal_dispatch(tmp_path, monkeypatch, shift):
    proc = _processor(
        tmp_path,
        [("a", 0, 179, 2001, 2001)],
        sim_tim_res="Hour",
        compare_tim_res="Hour",
        compare_tzone=shift,
        date_range=["2001-01-01 00:00", "2001-01-01 06:00"],
    )
    write_netcdf_atomic(
        xr.Dataset({proc.item: (("time", "lat", "lon"), np.ones((1, 1, 1)))}), tmp_path / "native_diag_2001.nc"
    )
    with monkeypatch.context() as patch:
        called = []
        patch.setattr(proc, "prepare_grid_data", lambda *_: called.append(True))
        patch.setattr(proc, "remap_and_combine_data", lambda *_: None)
        patch.setattr(proc, "extract_station_data_if_needed", lambda *_: None)
        proc.prepare_source("sim")
        assert called == [True]


@pytest.mark.parametrize("hours", [3, 6])
def test_strict_native_subdaily_times_and_colocated_sites(tmp_path, hours):
    proc = _processor(
        tmp_path,
        [("a", 0, 179.2, 2001, 2001), ("b", 0, 178.8, 2001, 2001)],
        sim_tim_res=f"{hours}Hour",
        compare_tim_res=f"{hours}Hour",
        time_alignment="strict",
    )
    labels = pd.date_range("2001-01-01", periods=365 * 24 // hours, freq=f"{hours}h")
    dates = (labels + pd.Timedelta(hours=hours / 2)).to_pydatetime()
    _year(tmp_path, proc, times=dates)
    proc.prepare_source("sim")
    for site in ["a", "b"]:
        with xr.open_dataset(tmp_path / f"data/stn_OBS_MPAS/{proc.item}_sim_{site}_2001_2001.nc") as ds:
            assert ds.indexes["time"].equals(labels)
            np.testing.assert_array_equal(ds[proc.item].values, 1)
    _year(tmp_path, proc, times=dates[:-1])
    with pytest.raises(ValueError, match="strict"):
        proc.prepare_source("sim")


def test_explicit_tolerance_restricts_local_spacing(tmp_path):
    proc = _processor(tmp_path, [("a", 0, 179.2, 2001, 2001)], station_snap_tolerance=0.05)
    _year(tmp_path, proc)
    proc.prepare_source("sim")
    assert "outside tolerance" in (tmp_path / f"data/stn_OBS_MPAS/{proc.item}_sim_a_2001_2001.skip.txt").read_text()


def test_corrupt_native_time_cannot_be_silently_averaged(tmp_path):
    proc = _processor(tmp_path, [("a", 0, 179, 2001, 2001)])
    _year(tmp_path, proc, times=[datetime(2001, 1, 15)] * 2)
    with pytest.raises(ValueError, match="Invalid native MPAS time"):
        proc.prepare_source("sim")


@pytest.mark.parametrize("invalid_group", [False, True])
def test_mixed_references_use_the_same_native_series(tmp_path, invalid_group):
    proc = _processor(tmp_path, [("near", 0, 1, 2001, 2001)], prefix="mixed_diag_")
    mesh = MpasMesh(
        np.array([3, 4]),
        np.array([True, True]),
        np.array([1.0, 3.0]),
        np.array([0.0, 0.0]),
        np.array([1.0, 2.0]),
    )
    # A deliberately coarse grid maps the only pixel to a different cell.
    grid = np.array([0.0]), np.array([2.0]), np.array([[1]])
    times = [datetime(2001, m, 15) for m in range(1, 13)]
    data = np.tile([1.0, 5.0], (12, 1))
    path = tmp_path / "mixed_diag_2001.nc"
    write_fields(path, 2001, mesh, grid, [(times, {proc.item: data})], keep_native=True)
    if invalid_group:
        import netCDF4

        with netCDF4.Dataset(path, "a") as root:
            root.groups["native_points"].remapping = "nearest"
        with pytest.raises(ValueError, match="Invalid native MPAS cache"):
            proc.prepare_source("sim")
        return
    with xr.open_dataset(path) as ds:
        np.testing.assert_array_equal(ds[proc.item].values, 5.0)
    with xr.open_dataset(path, group="native_statistics") as ds:
        np.testing.assert_array_equal(ds[proc.item].values, 4.0)
    proc.prepare_source("sim")
    with xr.open_dataset(tmp_path / f"data/stn_OBS_MPAS/{proc.item}_sim_near_2001_2001.nc") as ds:
        assert ds.cellID == 3
        np.testing.assert_array_equal(ds[proc.item].values, 1.0)


def test_native_geometry_dispatch_uses_binding_for_renamed_files(tmp_path, monkeypatch):
    proc = _processor(tmp_path, [("point", 0, 179, 2001, 2001)], prefix="custom_", MPAS_native_cells="native")
    _year(tmp_path, proc)
    monkeypatch.setattr(proc, "prepare_grid_data", lambda *_: pytest.fail("regular regridding"))
    proc.prepare_source("sim")
    with xr.open_dataset(tmp_path / f"data/stn_OBS_MPAS/{proc.item}_sim_point_2001_2001.nc") as ds:
        assert ds.cellID.item() == 3


def test_allocation_never_uses_unstructured_nearest_cell(tmp_path):
    proc = _processor(tmp_path, [("point", 0, 179, 2001, 2001)], station_matching_method="cama_allocation")
    _year(tmp_path, proc)
    with pytest.raises(ValueError, match="allocation"):
        proc.prepare_source("sim")


def test_later_year_cannot_fall_back_to_coarse_mixed_root(tmp_path):
    proc = _processor(tmp_path, [("near", 0, 179, 2001, 2002)], prefix="mixed_diag_", years=(2001, 2002))
    mesh = MpasMesh(np.array([1, 2]), np.ones(2, bool), np.ones(2), np.zeros(2), np.array([179.0, 180.0]))
    target = np.array([0.0]), np.array([179.0]), np.array([[0]])
    for year in (2001, 2002):
        times = [datetime(year, m, 15) for m in range(1, 13)]
        write_fields(
            tmp_path / f"mixed_diag_{year}.nc",
            year,
            mesh,
            target,
            [(times, {proc.item: np.ones((12, 2))})],
            keep_native=year == 2001,
        )
    with pytest.raises(ValueError, match="native_points.*2002"):
        proc.prepare_source("sim")
    assert not list((tmp_path / "data/stn_OBS_MPAS").glob("*.nc"))


@pytest.mark.parametrize("problem", ["units", "time bounds"])
def test_prepared_field_rejects_inconsistent_interval_metadata(tmp_path, problem):
    import netCDF4

    proc = _processor(tmp_path, [("point", 0, 179, 2001, 2001)])
    _year(tmp_path, proc, tim_res="Month")
    with netCDF4.Dataset(tmp_path / "native_diag_2001.nc", "a") as ds:
        if problem == "units":
            ds[proc.item].units = "K"
        else:
            ds["time_bnds"][0, 1] -= 3600
    with pytest.raises(ValueError, match=problem):
        proc.prepare_source("sim")
    assert not list((tmp_path / "data/stn_OBS_MPAS").glob("*.nc"))


def test_native_cells_cannot_stand_in_for_river_outlets(tmp_path):
    proc = _processor(tmp_path, [("near", 0, 179, 2001, 2001)])
    _year(tmp_path, proc)
    proc.item = "Streamflow"
    with pytest.raises(ValueError, match="outlet"):
        proc.prepare_source("sim")
    assert not list((tmp_path / "data").rglob("*_sim_*.nc"))


@pytest.mark.parametrize("mode", ["Climatology-month", "Climatology-year"])
def test_native_mpas_station_climatology_skips_resample(tmp_path, mode):
    proc = _processor(tmp_path, [("near", 0, 179, 2001, 2001)], compare_tim_res=mode)
    _year(tmp_path, proc, 2001)
    proc.prepare_source("sim")
    with xr.open_dataset(tmp_path / f"data/stn_OBS_MPAS/{proc.item}_sim_near_2001_2001.nc") as ds:
        assert ds.sizes["time"] == 12
        np.testing.assert_array_equal(ds[proc.item].values.ravel(), np.full(12, 1.0))
