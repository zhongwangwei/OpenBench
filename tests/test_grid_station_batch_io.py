"""Grid-to-station batches share only the directory sync barrier."""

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
    proc.get_output_filename = lambda _: str(source)
    points = np.arange(8, dtype=float) % n
    if layout == "gaps":
        points[[0, 3, 4, 6]] = np.nan
    proc.station_list = pd.DataFrame(
        {"ID": list("abcdefgh"), "ref_lat": 0, "ref_lon": points}, index=[10, 20, 30, 40, 50, 60, 70, 80]
    )
    file_syncs, dir_syncs, batches, seen = [], [], [], []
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


def test_parallel_batch_with_no_valid_points_preserves_following_ids(tmp_path):
    proc = Processor()
    source = tmp_path / "flat.nc"
    proc.casedir = str(tmp_path)
    proc.ref_source, proc.sim_source, proc.item = "Ref", "Sim", "Flow"
    proc._is_climatology_mode = lambda: True
    proc.get_output_filename = lambda _: str(source)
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
