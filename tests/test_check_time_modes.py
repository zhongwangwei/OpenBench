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
    from openbench.cli import _check_headers

    monkeypatch.setattr(netCDF4, "Dataset", lambda *a: pytest.fail("opened dated file despite cached header"))
    monkeypatch.setattr(_check_headers, "read_header", lambda *_: _check_headers.Header({"a": "", "b": ""}, None))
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


@pytest.mark.parametrize("mode", ["quick", "deep"])
def test_compute_coverage_ignores_unrelated_files_and_partial_inputs(tmp_path, mode):
    for year in (2001, 2002, 2003):
        _write_times(tmp_path / f"run_{year}.nc", [360 * (year - 2000)])
    _write_times(tmp_path / "static_mask_2000.nc", [0])
    _write_times(tmp_path / "partial_2006.nc", [2160])
    with netCDF4.Dataset(tmp_path / "partial_2006.nc", "a") as nc:
        nc.createVariable("rain", "f4", ("time",))
    assert _years(tmp_path, mode=mode, compute="ds['rain'] + ds['snow']") == [2001, 2003]


@pytest.mark.parametrize("mode", ["quick", "deep"])
def test_compute_single_ignores_unrelated_helpers(tmp_path, mode):
    _write_times(tmp_path / "run_.nc", [360])
    for i in range(4):
        _write_times(tmp_path / f"helper{i}.nc", [0])
    assert _years(tmp_path, mode=mode, data_groupby="Single", compute="ds['rain'] + ds['snow']") == [2001, 2001]


@pytest.mark.parametrize("mode", ["quick", "deep"])
def test_compute_coverage_includes_complete_fallback_streams(tmp_path, mode):
    _write_times(tmp_path / "run_2001.nc", [360])
    for variable in ("rain", "snow"):
        path = tmp_path / f"{variable}_2002.nc"
        _write_times(path, [720])
        with netCDF4.Dataset(path, "a") as nc:
            nc.createVariable(variable, "f4", ("time",))
    _write_times(tmp_path / "static_mask_1999.nc", [-360])
    assert _years(tmp_path, mode=mode, compute="ds['rain'] + ds['snow']") == [2001, 2002]


@pytest.mark.parametrize("prefix", ["run_", ""])
@pytest.mark.parametrize("mode", ["quick", "deep"])
def test_compute_prefix_excludes_unrelated_stream_with_shared_prefix(tmp_path, mode, prefix):
    _write_times(tmp_path / f"{prefix}2001.nc", [360])
    _write_times(tmp_path / f"{prefix}static_mask_2000.nc", [0])
    assert _years(tmp_path, mode=mode, prefix=prefix, compute="ds['rain'] + ds['snow']") == [2001, 2001]


def test_deep_compute_coverage_uses_selected_stream_when_primary_lacks_field(tmp_path):
    _write_times(tmp_path / "run_2001.nc", [0])
    _write_times(tmp_path / "actual_2001.nc", [360])
    with netCDF4.Dataset(tmp_path / "actual_2001.nc", "a") as nc:
        nc.createVariable("rain", "f4", ("time",))
        nc.createVariable("snow", "f4", ("time",))
    assert _years(tmp_path, mode="deep", compute="ds['rain'] + ds['snow']") == [2001, 2001]


@pytest.mark.parametrize("mode", ["quick", "deep"])
def test_single_coverage_only_counts_selected_extension(tmp_path, mode):
    _write_times(tmp_path / "run_.nc", [360])
    _write_times(tmp_path / "run_.nc4", [720])
    assert _years(tmp_path, mode=mode, data_groupby="Single") == [2001, 2001]


@pytest.mark.parametrize("fields", [("mask",), ("rain",), ("rain", "snow")])
def test_compute_unnamed_stream_requires_dependencies_in_bounded_sample(tmp_path, monkeypatch, fields):
    for year in range(2001, 2011):
        with netCDF4.Dataset(tmp_path / f"stream_{year}.nc", "w") as nc:
            for name in fields:
                nc.createVariable(name, "f4")
    opened = []
    original = netCDF4.Dataset

    def observed(path, *args, **kwargs):
        opened.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", observed)
    expected = [2001, 2010] if "snow" in fields else None
    kwargs = {"prefix": "", "compute": "ds['rain'] + ds['snow']"}
    assert _years(tmp_path, mode="quick", **kwargs) == expected
    assert 0 < len(opened) <= 3
    assert _years(tmp_path, mode="deep", **kwargs) == expected
