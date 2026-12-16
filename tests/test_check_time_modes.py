"""Time coverage probes in the fast and exhaustive check commands."""

from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from openbench.cli.check import _simulation_data_years


def _years(directory, *, mode="quick", **overrides):
    values = dict(dir=directory, data_type="grid", prefix="run_", suffix="", data_groupby="Year")
    values.update(overrides)
    return _simulation_data_years(None, values, mode=mode)


def _write_times(path, days):
    with netCDF4.Dataset(str(path), "w") as nc:
        nc.createDimension("time", len(days))
        time = nc.createVariable("time", "f8", ("time",))
        time.units = "days since 2000-01-01"
        time.calendar = "360_day"
        time[:] = days


def test_quick_years_use_names_and_date_folders_without_opens(tmp_path, monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("A dated simulation should not need any extra time probes")

    monkeypatch.setattr(netCDF4, "Dataset", forbid)
    for year in range(2000, 2021):
        (tmp_path / f"run_{year}-01.nc").touch()
    (tmp_path / "other_2099.nc").touch()
    (tmp_path / "1999").mkdir()
    (tmp_path / "1999/run_.nc4").touch()
    assert _years(tmp_path) == [1999, 2020]
    assert _years(tmp_path, prefix="other_") == [2099, 2099]


def test_quick_filters_version_and_experiment_dates(tmp_path, monkeypatch):
    monkeypatch.setattr(netCDF4, "Dataset", lambda *a: pytest.fail("opened dated file"))
    for year in (2001, 2002):
        (tmp_path / f"v2020.model.1901-2014.h0.{year}-01.nc").touch()
    assert _years(tmp_path, prefix="", compute="ds['a'] + ds['b']") == [2001, 2002]


def test_single_probes_endpoints_and_deep_reads_all_times(tmp_path):
    _write_times(tmp_path / "sim_1999.nc", [720, 0, 360])
    _write_times(tmp_path / "sim_1999_other.nc", [3600])
    assert _years(tmp_path, data_groupby="Single", prefix="sim_1999") == [2001, 2002]
    assert _years(tmp_path, mode="deep", data_groupby="Single", prefix="sim_1999") == [2000, 2002]


def test_deep_years_read_each_coordinate_including_interior_files(tmp_path):
    for year in range(2000, 2018):
        _write_times(tmp_path / f"run_{year}.nc", [360 * (40 if year == 2001 else year - 2000)])
    assert _years(tmp_path) == [2000, 2017]
    assert _years(tmp_path, mode="deep") == [2000, 2040]


def test_quick_unknown_layout_cannot_infer_nonoverlap_from_partial_sample(tmp_path, monkeypatch):
    for name in "abcde":
        (tmp_path / f"run_{name}.nc").touch()
    monkeypatch.setattr(netCDF4, "Dataset", lambda *a: pytest.fail("unbounded time reads"))
    assert _years(tmp_path) is None


def test_quick_coordinate_access_is_bounded_and_calendar_aware():
    from openbench.cli._check_time import time_years

    class Time:
        units = "days since 2000-01-01"
        calendar = "360_day"
        size = 3601
        ndim = 1

        def __getitem__(self, key):
            assert key in (0, -1)
            return np.float64(0 if key == 0 else 3600)

    nc = SimpleNamespace(variables={"time": Time()})
    assert time_years(nc, deep=False) == (2000, 2010)


def test_deep_time_reads_bounded_blocks_and_skips_non_cf_variables():
    from openbench.cli._check_time import time_years

    class Time:
        units = "days since 2000-01-01"
        calendar = "360_day"
        size = 65537
        ndim = 1

        def __getitem__(self, key):
            assert self.units != "W/m2"
            assert isinstance(key, slice) and key.stop - key.start <= 65536
            return [720] if key.start else [360, 0]

    time = Time()
    nc = SimpleNamespace(variables={"time": time})
    assert time_years(nc, deep=True) == (2000, 2002)
    time.units = "W/m2"
    assert time_years(nc, deep=True) is None


def test_bare_year_layout_excludes_unrelated_streams(tmp_path):
    _write_times(tmp_path / "2001.nc", [360])
    _write_times(tmp_path / "unrelated_2030.nc", [10800])
    for mode in ("quick", "deep"):
        assert _years(tmp_path, mode=mode, prefix="") == [2001, 2001]


def test_named_year_ignores_a_date_folder_on_an_unrelated_drive():
    from pathlib import PureWindowsPath

    from openbench.cli._check_time import _named_year

    assert _named_year(PureWindowsPath("D:/1999/run_.nc"), PureWindowsPath("C:/case"), "run_", "") is None
