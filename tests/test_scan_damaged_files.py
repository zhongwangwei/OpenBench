"""Detect incomplete transfers without treating equal-size NetCDF files as proof of corruption."""

import shutil

import pytest

from openbench.data.sim_scanner import materialize_station_cases, scan_simulation_roots
from tests.test_sim_scanner import _write_grid_nc, _write_station_nc


def _truncate(path):
    with path.open("r+b") as f:
        f.truncate(4096)


def test_probe_truncation_and_empty_file(tmp_path):
    from openbench.data._nc_integrity import file_problem

    path = tmp_path / "data.nc"
    path.touch()
    assert file_problem(path) == "empty file"
    _write_grid_nc(path)
    assert file_problem(path) is None
    size = path.stat().st_size
    _truncate(path)
    assert file_problem(path) == f"truncated HDF5, 4096 of {size} bytes"
    assert file_problem(path, probe=False) is None


@pytest.mark.parametrize("mode", [{"quick": True}, {"sample_files": True}, {}])
def test_grid_damage_outside_time_sample(tmp_path, mode):
    for i in range(8):
        path = tmp_path / f"field_{2000 + i}.nc"
        _write_grid_nc(path, start=f"{2000 + i}-01-01")
        if i == 2:
            path.write_bytes(b"")
        elif i in (5, 6):
            _truncate(path)
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM", **mode).cases
    assert "damaged_files" in case.unresolved
    assert "field_2002.nc (empty file)" in case.damaged_files
    assert any("truncated HDF5" in detail for detail in case.damaged_files)


def test_quick_does_not_probe_every_station_and_confirms_on_selection(tmp_path, monkeypatch):
    from openbench.data import _nc_integrity

    root = tmp_path / "case"
    for i in range(14):
        path = root / f"US-A{i:02}.nc"
        _write_station_nc(path, site_id=path.stem)
        if 3 <= i <= 10:
            _truncate(path)
    original = _nc_integrity._probe
    probes = []

    def trace(*args):
        probes.append(args[0])
        return original(*args)

    monkeypatch.setattr(_nc_integrity, "_probe", trace)
    result = scan_simulation_roots([root], model_name="CoLM", quick=True)
    (case,) = result.cases
    assert 1 <= len(probes) <= 3
    assert any("truncated HDF5" in d for d in case.damaged_files)
    materialize_station_cases(result, tmp_path / "lists", allow_partial=True, num_workers=1)
    assert case.station_count == 6
    assert len(case.damaged_files) == len(case.station_dropped_sites) == 8


def test_same_sizes_do_not_imply_damage(tmp_path):
    from openbench.data._nc_integrity import file_problems

    path = tmp_path / "grid.nc"
    _write_grid_nc(path)
    for i in range(4):
        shutil.copyfile(path, tmp_path / f"copy{i}.nc")
    assert not file_problems(list(tmp_path.glob("*.nc")), sample=True)


def test_quick_confirms_unaligned_failed_header(tmp_path):
    for i in range(3):
        path = tmp_path / f"field_{2000 + i}.nc"
        _write_grid_nc(path, start=f"{2000 + i}-01-01")
        if i == 0:
            with path.open("r+b") as stream:
                stream.truncate(3000)
    (case,) = scan_simulation_roots([tmp_path], model_name="CoLM", quick=True).cases
    assert "damaged_files" in case.unresolved
    assert "3000 of" in case.damaged_files[0]
