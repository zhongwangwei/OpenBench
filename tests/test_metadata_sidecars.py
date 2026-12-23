"""Finder metadata must never contribute data streams or cache signatures."""

from pathlib import Path

import pytest

from openbench.data.coordinates import glob_nc, glob_nc_pattern, list_nc_directory, nc_exists
from openbench.data.file_lookup import has_netcdf, netcdf_inventory, single_file_paths
from openbench.data.registry.scanner import _has_deeper_nc, _matching_nc_files
from openbench.data.sim_scanner import scan_simulation_roots
from openbench.data.station_scanner import station_metadata_paths
from openbench.runner.hashing import InputSnapshot
from tests.test_cli_sim_scan import _write_case_nc


def test_sidecars_are_not_datasets_or_cache_inputs(tmp_path):
    tmp_path = tmp_path / "simulation"
    tmp_path.mkdir()
    for filename in ("._run.nc", "._UPPER.NC4", ".DS_Store", "._station_list.csv", "._test_stations.csv"):
        (tmp_path / filename).touch()
    for name in (".AppleDouble", "__MACOSX"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.nc").touch()
        assert not single_file_paths(str(tmp_path / name), "run", "")
        assert not has_netcdf(tmp_path / name)
        assert not netcdf_inventory(str(tmp_path / name))
        assert not InputSnapshot().netcdf_files(tmp_path / name)
    assert list_nc_directory(tmp_path) == ([], [])
    assert glob_nc(tmp_path, recursive=True) == []
    assert not _matching_nc_files(tmp_path, "**/*.nc")
    assert not _has_deeper_nc(tmp_path)
    assert not has_netcdf(tmp_path)
    assert not has_netcdf(tmp_path, recursive=True)
    assert not single_file_paths(str(tmp_path), "._run", "")
    assert not nc_exists(str(tmp_path / "._run.nc"))
    assert not glob_nc_pattern(str(tmp_path / "._*.nc"))
    assert not any(path.name.startswith("._") for path in station_metadata_paths(tmp_path))
    assert not InputSnapshot().netcdf_files(tmp_path)

    data = tmp_path / "run.nc"
    data.touch()
    assert list_nc_directory(tmp_path) == ([], ["run.nc"])
    assert glob_nc(tmp_path, recursive=True) == [data]
    assert netcdf_inventory(str(tmp_path)) == [str(data)]
    assert _matching_nc_files(tmp_path, "**/*.nc") == [data]
    assert InputSnapshot().netcdf_files(tmp_path) == [data]
    assert InputSnapshot().netcdf_files(tmp_path.parent, Path(tmp_path.name)) == [data]


@pytest.mark.parametrize("options", [{"quick": True}, {"sample_files": True}, {}])
def test_sidecar_cannot_create_second_routing_stream(tmp_path, options):
    filename = "run_hist_cama_2000.nc"
    folder = _write_case_nc(tmp_path, var_name="outflw", filename=filename)
    baseline = scan_simulation_roots([tmp_path], **options)
    (folder / ("._" + filename)).write_bytes(b"metadata")
    (tmp_path / "__MACOSX").mkdir()
    (tmp_path / "__MACOSX" / filename).write_bytes(b"metadata")
    actual = scan_simulation_roots([tmp_path], **options)
    assert len(actual.cases) == len(baseline.cases) == 1
    assert actual.cases[0].variables == baseline.cases[0].variables
    assert actual.cases[0].unresolved == baseline.cases[0].unresolved
    assert not actual.cases[0].routing_choices
