"""A missing station location must never silently select a corner of the grid."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data.station_missing import StationDataUnavailable
from tests.test_grid_point_regressions import Processor


def _grid(size):
    axis = np.arange(1, size + 1, dtype=float) * 10
    return xr.Dataset(
        {"q": (("time", "lat", "lon"), np.arange(size**2, dtype=float).reshape(1, size, size))},
        coords={"time": pd.date_range("2000", periods=1), "lat": axis, "lon": axis},
    )


@pytest.mark.parametrize("size", [1, 3])
@pytest.mark.parametrize("value", [np.nan, np.inf, -9999, pd.NA, "", " ", "missing"])
@pytest.mark.parametrize("source", ["sim", "ref"])
def test_invalid_coordinates_are_known_gaps(size, value, source):
    station = pd.Series(dict(ID="bad", ref_lat=value, ref_lon=value, sim_lat=value, sim_lon=value))
    with pytest.raises(StationDataUnavailable, match="coordinates"):
        Processor().extract_single_station_data(_grid(size), station, source)


def test_missing_value_in_only_available_column_is_a_gap():
    station = pd.Series(dict(ID="bad", ref_lat=np.nan, ref_lon=10))
    with pytest.raises(StationDataUnavailable):
        Processor().extract_single_station_data(_grid(3), station, "sim")


@pytest.mark.parametrize("longitude", [-9999, "", "unknown"])
def test_use_intact_fallback_pair_when_primary_contains_invalid_coordinate(longitude):
    station = pd.Series(dict(ID="ok", ref_lat=10, ref_lon=longitude, sim_lat="20", sim_lon="30"))
    result = Processor().extract_single_station_data(_grid(3), station, "sim")
    assert result.q.item() == 5


@pytest.mark.parametrize("size", [1, 3])
@pytest.mark.parametrize("valid", [True, False])
def test_batch_skips_bad_locations_without_shifting_neighbors(tmp_path, size, valid):
    processor = Processor()
    processor.casedir = str(tmp_path)
    processor.ref_source, processor.sim_source, processor.item = "Ref", "Sim", "Runoff"
    processor._is_climatology_mode = lambda: True
    output = tmp_path / "data/stn_Ref_Sim"
    output.mkdir(parents=True)
    source = tmp_path / "grid.nc"
    processor.get_output_filename = lambda params: str(source)
    _grid(size).to_netcdf(source)
    rows = [
        dict(ID="bad", ref_lat=np.nan, ref_lon=np.nan, sim_lat=np.nan, sim_lon=np.nan),
        dict(ID="bad_lon", ref_lat=10, ref_lon=np.nan, sim_lat=10, sim_lon=np.inf),
    ]
    if valid:
        rows.insert(1, dict(ID="good", ref_lat=10, ref_lon=10 * size))
    processor.station_list = pd.DataFrame(rows).assign(use_syear=2000, use_eyear=2000)
    processor.extract_station_data({"datasource": "sim"})
    for name in ("bad", "bad_lon"):
        path = output / f"Runoff_sim_{name}_2000_2000.nc"
        assert not path.exists()
        assert "coordinates" in path.with_suffix(".skip.txt").read_text()
    if valid:
        with xr.open_dataset(output / "Runoff_sim_good_2000_2000.nc") as result:
            assert result.q.item() == size - 1


def test_no_coordinate_columns_is_a_schema_error():
    with pytest.raises(KeyError):
        Processor().extract_single_station_data(_grid(3), pd.Series({"ID": "C"}), "ref")


def test_only_valid_targets_reach_the_grid_indexers(monkeypatch):
    proc = Processor()
    proc.station_list = pd.DataFrame(
        {"ref_lat": [np.nan, 20, 10, np.inf], "ref_lon": [np.nan, 20, 30, 10]}, index=[4, 6, 8, 12]
    )
    original = pd.Index.get_indexer

    def checked(self, target, *args, **kwargs):
        if kwargs.get("method") == "nearest":
            assert np.isfinite(target).all() and len(target) == 2
        return original(self, target, *args, **kwargs)

    monkeypatch.setattr(pd.Index, "get_indexer", checked)
    points, _ = proc._subset_grid_for_station_extraction(_grid(3), "sim")
    assert points.q.size == 2
    assert points.q.values.ravel().tolist() == [4, 2]
