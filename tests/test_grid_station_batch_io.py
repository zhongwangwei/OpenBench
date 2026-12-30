"""Grid-to-station batches share only the directory sync barrier."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data import _processing_grid_core as core
from openbench.data._processing_station_extract import StationExtractionMixin
from openbench.util import netcdf


class Processor(core.GridProcessingCoreMixin, StationExtractionMixin):
    num_cores = 2
    compare_grid_res = 1.0


@pytest.mark.parametrize("layout", ["paired", "gaps", "singleton"])
def test_point_batches_dispatch_only_selected_rows_and_cells(tmp_path, monkeypatch, layout):
    proc = Processor()
    source = tmp_path / "flat.nc"
    n = 1 if layout == "singleton" else 8
    xr.Dataset(
        {"q": (("lat", "lon"), np.arange(n).reshape(1, n))},
        coords={"lat": [0], "lon": np.arange(n)},
    ).to_netcdf(source)
    monkeypatch.setattr(proc, "get_output_filename", lambda _: str(source))
    points = np.arange(8, dtype=float) % n
    if layout == "gaps":
        points[[0, 3, 4, 6]] = np.nan
    proc.station_list = pd.DataFrame(
        {"ID": list("abcdefgh"), "ref_lat": 0, "ref_lon": points}, index=[10, 20, 30, 40, 50, 60, 70, 80]
    )
    file_syncs: list[Path] = []
    dir_syncs: list[Path] = []
    batches, seen = [], []
    monkeypatch.setattr(netcdf, "_fsync_file", file_syncs.append)
    monkeypatch.setattr(netcdf, "_fsync_directory", dir_syncs.append)

    def run(tasks):
        for func, args, kwargs in tasks:
            assert len(func.__self__.station_list) == 4
            grid = next(arg for arg in args if isinstance(arg, xr.Dataset))
            batches.append(grid.q.size)
            func(*args, **kwargs)

    def capture(datasource, grid, table, i):
        assert len(table) == 1 and i == 0
        row = table.iloc[i]
        seen.append(row.name)
        if pd.isna(row.ref_lon):
            assert not grid.data_vars
        else:
            assert proc.extract_single_station_data(grid, row, datasource).q.item() == row.ref_lon
        netcdf.write_file_atomic(tmp_path / row.ID, lambda path: path.write_bytes(b"done"))

    monkeypatch.setattr(core, "_parallel", lambda: lambda n_jobs: run)
    proc._extract_stn_parallel = capture
    proc.extract_station_data({"datasource": "sim"})
    assert seen == proc.station_list.index.tolist()
    assert batches == {"paired": [4, 4], "gaps": [2, 2], "singleton": [1, 1]}[layout]
    assert len(file_syncs) == 8
    assert dir_syncs == [tmp_path, tmp_path]
    assert not source.exists()


def test_parallel_batch_with_no_valid_points_preserves_following_ids(tmp_path, monkeypatch):
    proc = Processor()
    source = tmp_path / "flat.nc"
    proc.casedir = str(tmp_path)
    proc.ref_source, proc.sim_source, proc.item = "Ref", "Sim", "Flow"
    proc._is_climatology_mode = lambda: True
    monkeypatch.setattr(proc, "get_output_filename", lambda _: str(source))
    output = tmp_path / "data/stn_Ref_Sim"
    xr.Dataset(
        {"q": (("time", "lat", "lon"), [[[4.0, 5.0, 6.0]]])},
        coords={"time": pd.date_range("2001", periods=1), "lat": [0], "lon": [0, 1, 2]},
    ).to_netcdf(source)
    proc.station_list = pd.DataFrame(
        {"ID": list("abcdef"), "ref_lat": 0, "ref_lon": [np.nan, np.nan, np.nan, 2, np.nan, 0]}
    ).assign(use_syear=2001, use_eyear=2001)
    proc.extract_station_data({"datasource": "sim"})
    for name in "abce":
        assert "coordinates" in (output / f"Flow_sim_{name}_2001_2001.skip.txt").read_text()
    for name, expected in (("d", 6.0), ("f", 4.0)):
        with xr.open_dataset(output / f"Flow_sim_{name}_2001_2001.nc") as ds:
            assert ds.q.item() == expected


@pytest.mark.parametrize("item,units", [("Streamflow", "m3 s-1"), ("Precipitation", "mm"), ("Sensible_Heat", "W m-2")])
@pytest.mark.parametrize("different_years", [False, True])
@pytest.mark.parametrize("gap", [False, True])
def test_point_resampling_matches_independent_station_files(item, units, different_years, gap):
    from openbench.data.processing import DatasetProcessing

    proc = object.__new__(DatasetProcessing)
    proc.compare_tim_res = "1ME"
    proc.item = item
    proc.compare_grid_res = 1
    proc._is_climatology_mode = lambda: False
    proc.station_list = pd.DataFrame(
        dict(
            ID=list("abc"),
            ref_lat=0.0,
            ref_lon=[0.0, 1.0, 2.0],
            use_syear=[2000, 2001 if different_years else 2000, 2000],
            use_eyear=2001,
        )
    )
    times = pd.date_range("2000-01-01", "2001-02-28")
    data = np.sin(np.arange(len(times) * 3, dtype="float32")).reshape(-1, 3)
    data[2, 0] = -9999
    data[31:60, 2] = np.nan
    grid = xr.Dataset(
        {"q": (("time", "_station_point"), data, {"units": units})},
        coords={"time": times, "lat": ("_station_point", [0.0] * 3), "lon": ("_station_point", [0.0, 1.0, 2.0])},
    )
    if gap:
        grid = grid.assign_coords(_station_point=[7, 9, 10])
        missing = proc.station_list.iloc[[0]].assign(ID="missing", ref_lon=np.nan)
        proc.station_list = pd.concat([proc.station_list.iloc[:1], missing, proc.station_list.iloc[1:]])
    expected = []
    for j, row in proc.station_list[proc.station_list.ID != "missing"].iterrows():
        point = grid.isel(_station_point=j).expand_dims(["lat", "lon"], axis=[-2, -1])
        expected.append(proc.process_extracted_data(point, row.use_syear, row.use_eyear))
    calls, saved = [], []
    original = proc.process_extracted_data

    def process(ds, start, end):
        calls.append(ds.sizes.get("_station_point", 1))
        return original(ds, start, end)

    proc.process_extracted_data = process
    proc.save_extracted_data = lambda ds, *_: saved.append(ds)
    skipped = []
    proc._skip_station_point = lambda row, *_: skipped.append(row.ID)
    proc._extract_station_batch("sim", grid, ("lat", "lon"), 7 if gap else 0)
    assert skipped == (["missing"] if gap else [])
    assert len(saved) == 3
    for a, b in zip(expected, saved):
        xr.testing.assert_identical(a, b)
    assert calls == ([2, 1] if different_years else [3])
