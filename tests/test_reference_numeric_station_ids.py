"""Reference station lists must preserve source IDs and measured year bounds."""

import netCDF4
import numpy as np
import pytest
import xarray as xr

from openbench.data._processing_station_core import StationProcessingCoreMixin
from openbench.data.registry import scanner
from openbench.util.station_ids import read_station_csv


def _stations(merged, days, ids=(1234, 9999)):
    coords = {"time": ("time", days, {"units": "days since 2000-01-01", "calendar": "noleap"})}
    if merged:
        coords.update(station_id=("station", list(ids)), lat=("station", [20, 30]), lon=("station", [100, 270]))
    else:
        coords.update(station_id=ids[0], lat=20, lon=100)
    return xr.Dataset(coords=coords)


@pytest.mark.parametrize("ids", [(1234, 9999), ("001", "002"), (0, 2**58 + 1), (120.5, 49.0)])
def test_merged_station_ids_match_runtime_lookup(tmp_path, ids):
    path = tmp_path / "stations.nc"
    _stations(True, [0, 1], ids).to_netcdf(path)
    frame = read_station_csv(scanner.generate_station_list(tmp_path))
    assert list(frame.ID) == list(map(str, ids))
    with xr.open_dataset(path) as ds:
        processor = StationProcessingCoreMixin()
        assert [processor._merged_station_index(ds, "station", label) for label in frame.ID] == [0, 1]


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("days", [[730, 365, 0], [365, 0, 730, 365], [np.nan, 730, 0, np.nan]])
def test_station_years_decode_only_valid_extrema(tmp_path, monkeypatch, merged, days):
    path = tmp_path / "stations.nc"
    _stations(merged, days).to_netcdf(path)
    called = []
    decode = netCDF4.num2date

    def track(values, *a, **kw):
        called.append(list(values))
        return decode(values, *a, **kw)

    monkeypatch.setattr(netCDF4, "num2date", track)
    frame = read_station_csv(scanner.generate_station_list(tmp_path))
    assert frame.ID.tolist() == (["1234", "9999"] if merged else ["1234"])
    assert frame.SYEAR.tolist() == [2000] * len(frame)
    assert frame.EYEAR.tolist() == [2002] * len(frame)
    assert called == [[0, 730]]


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("name,invalid", [("lon", -9999), ("lat", 91)])
def test_invalid_station_coordinates_block_publication(tmp_path, merged, name, invalid):
    ds = _stations(merged, [0, 1], ("AA", "BB"))
    ds[name].values.flat[0] = invalid
    ds.to_netcdf(tmp_path / "stations.nc")
    with pytest.raises(ValueError, match="stations.nc"):
        scanner.generate_station_list(tmp_path)
    assert not (tmp_path / "station_list.csv").exists()


def test_single_station_years_use_clock_before_filename(tmp_path):
    path = tmp_path / "site_2001.nc"
    _stations(False, [730, 365, 0]).to_netcdf(path)
    assert scanner._parse_single_station_file(path)[1:3] == [2000, 2002]


def test_missing_id_does_not_create_a_row_number(tmp_path):
    path = tmp_path / "stations.nc"
    _stations(True, [0, 1], (1234.0, np.nan)).to_netcdf(path)
    with pytest.raises(ValueError, match="Missing station ID"):
        scanner.generate_station_list(tmp_path)
    assert not (tmp_path / "station_list.csv").exists()
