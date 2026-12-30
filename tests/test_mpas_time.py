"""Intervals must be independent of MPAS output file boundaries."""

from datetime import datetime, timedelta
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from openbench.data import mpas_monthly as atm
from openbench.util._nc_paths import netcdf_write_path

_START = datetime(2001, 1, 1)
_TEMP = "Surface_Air_Temperature"


def _file(root, hours):
    stamps = [_START + timedelta(hours=h) for h in hours]
    path = root / f"diag.{stamps[0]:%Y-%m-%d_%H.%M.%S}.nc"
    with netcdf_write_path(path) as tmp, netCDF4.Dataset(tmp, "w") as ds:
        ds.createDimension("Time", len(hours))
        ds.createDimension("StrLen", 19)
        ds.createDimension("nCells", 2)
        ds.createVariable("xtime", "S1", ("Time", "StrLen"))[:] = (
            np.array([t.strftime("%Y-%m-%d_%H:%M:%S") for t in stamps], dtype="S19").view("S1").reshape(-1, 19)
        )
        ds.createVariable("indexToCellID", "i4", ("nCells",))[:] = [2, 1]
        for name, rate in (("rainc", 1), ("rainnc", 2), ("t2m", 4)):
            field = ds.createVariable(name, "f8", ("Time", "nCells"))
            field.units = "K" if name == "t2m" else "mm"
            field[:] = np.array(hours)[:, None] * rate + np.array([10, 0])
    return path


@pytest.fixture
def mesh():
    return SimpleNamespace(ids=[1, 2], valid=np.array([True, False]), permutation=lambda ids: np.argsort(ids))


def test_full_year_in_packed_files(tmp_path, mesh):
    paths = [_file(tmp_path, range(-6, 750, 6)), _file(tmp_path, range(750, 8767, 6))]
    variables = [_TEMP, "Precipitation"]
    atm.validate_headers({2001: paths}, mesh, variables, "6Hour")
    blocks = list(atm.iter_cells(paths, mesh, 2001, "6Hour", variables, target_res="Day"))
    assert len(blocks) == 12 and sum(len(t) for t, _ in blocks) == 365
    assert blocks[-1][0][-1] == datetime(2001, 12, 31, 12)
    values = np.concatenate([b[_TEMP] for _, b in blocks])
    np.testing.assert_allclose(values[:, 0], (np.arange(365) * 24 + 12) * 4)
    assert np.isnan(values[:, 1]).all()
    for _, block in blocks:
        np.testing.assert_allclose(block["Precipitation"][:, 0], 72)


@pytest.mark.parametrize("target,hours", [("Hour", 1), ("3Hour", 3), ("6Hour", 6), ("Day", 24), ("Month", 744)])
def test_hourly_source(monkeypatch, mesh, target, hours):
    def records(path, mesh, fields, **kwargs):
        for h in range(745):
            yield _START + timedelta(hours=h), {"t2m": h, "rainc": h, "rainnc": 0}

    monkeypatch.setattr(atm, "_records", records)
    times, block = next(atm.iter_cells(["a"], mesh, 2001, "Hour", [_TEMP, "Precipitation"], target_res=target))
    assert len(times) == 744 // hours
    assert times[0] == (datetime(2001, 1, 15) if target == "Month" else _START + timedelta(hours=hours / 2))
    np.testing.assert_allclose(block[_TEMP][0], hours / 2)
    np.testing.assert_allclose(block["Precipitation"], 24)


@pytest.mark.parametrize("start", [6, 18])
def test_reject_gap_and_overlap_across_files(tmp_path, mesh, start):
    paths = [_file(tmp_path, [0, 6]), _file(tmp_path, [start, start + 6])]
    with pytest.raises(ValueError, match="2001-01-01 12:00"):
        atm.validate_headers({2001: paths}, mesh, [_TEMP], "6Hour")
    with pytest.raises(ValueError, match="2001-01-01 12:00"):
        next(atm.iter_cells(paths, mesh, 2001, "6Hour", [_TEMP]))


def test_missing_endpoint_and_upsampling(tmp_path, mesh):
    paths = [_file(tmp_path, [0, 6])]
    with pytest.raises(ValueError, match="2001-01-01 12:00"):
        atm.validate_headers({2001: paths}, mesh, [_TEMP], "6Hour")
    with pytest.raises(ValueError, match="6Hour"):
        next(atm.iter_cells(paths, mesh, 2001, "6Hour", [_TEMP], target_res="Hour"))


@pytest.mark.parametrize("problem", ["missing", "repeated"])
def test_final_midnight_is_required_exactly_once(tmp_path, mesh, problem):
    paths = [_file(tmp_path, range(-24, 8760, 24))]
    if problem == "repeated":
        endpoint = _file(tmp_path, [8760, 8784])
        paths.extend([endpoint, endpoint])
    with pytest.raises(ValueError, match="2002-01-01 00:00"):
        atm.validate_headers({2001: paths}, mesh, [_TEMP], "Day")
    blocks = atm.iter_cells(paths, mesh, 2001, "Day", [_TEMP])
    for month in range(1, 12):
        assert next(blocks)[0][0].month == month
    with pytest.raises(ValueError, match="2002-01-01 00:00"):
        next(blocks)


@pytest.mark.parametrize("target,step,first", [("Day", 24, 24), ("6Hour", 6, 12)])
def test_shifted_partial_snapshots_keep_local_target_boundaries(tmp_path, mesh, target, step, first):
    from openbench.data.mpas import _year_bounds

    shift = timedelta(hours=8)
    path = _file(tmp_path, range(65))
    info = dict(first_time=_START, last_time=_START + timedelta(hours=64))
    bounds = _year_bounds(info, 2001, SimpleNamespace(), target, shift=shift)
    assert bounds == (_START + timedelta(hours=first), _START + timedelta(days=3))
    blocks = list(
        atm.iter_cells(
            [path],
            mesh,
            2001,
            "Hour",
            [_TEMP],
            target_res=target,
            bounds=bounds,
            source_bounds=tuple(edge - shift for edge in bounds),
        )
    )
    midpoints = np.arange(first, 72, step) + step / 2
    assert blocks[0][0] == [_START + timedelta(hours=h) for h in midpoints]
    np.testing.assert_allclose(blocks[0][1][_TEMP][:, 0], (midpoints - 8) * 4)
