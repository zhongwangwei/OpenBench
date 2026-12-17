import netCDF4
import numpy as np
import pytest
import xarray as xr

from openbench.data import station_scanner as stn
from openbench.data._station_header import StationIndex, fast_station_header
from openbench.data.registry import scanner


def _source(path, *, patches=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset(
        {
            "flow": (("time", "patch"), np.ones((3, patches))),
            "time_bnds": (("time", "bnds"), [[0, 1], [366, 367], [731, 732]]),
        },
        coords={"time": ("time", [0.0, 366, 731], {"units": "days since 2000-01-01", "bounds": "time_bnds"})},
    )
    ds.to_netcdf(path)


def test_station_patches_do_not_require_decoding_data_fields(tmp_path):
    path = tmp_path / "US-AAA.nc"
    _source(path, patches=4)
    header = fast_station_header(path)
    assert header is not None
    assert header[0] == stn._read_metadata(path)


@pytest.mark.parametrize("issue", ["missing", "origin"])
def test_bad_cf_station_clock_cannot_be_restored_by_filename_or_table(tmp_path, issue):
    from openbench.data import sim_scanner

    path = tmp_path / "sim_US-AAA_2000-2002.nc"
    _source(path)
    with netCDF4.Dataset(path, "r+") as nc:
        if issue == "missing":
            nc["time"][1] = np.nan
        else:
            nc["time"].units = "days since bad-origin"
    (tmp_path / "stations.csv").write_text("ID,LON,LAT,SYEAR,EYEAR\nUS-AAA,10,12,2000,2002\n")
    assert stn._parse_station_file(path, metadata=stn._load_station_metadata(tmp_path)) is None
    assert not sim_scanner._station_nc_dir_has_time(tmp_path)


def test_project_relative_table_and_cache_never_persist_table_coords(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path))
    path = tmp_path / "Initial_test/stn/sim_US-AAA_2000-2002.nc"
    _source(path)
    table = path.parent.parent / "station_case.csv"

    def write(x):
        table.write_text(
            f"ID,LON,LAT,DIR,SYEAR,EYEAR\nUS-AAA,{x},12,./dataset/Simulation/Initial_test/stn/{path.name},2001,2005\n"
        )

    write(89)
    metadata, summary = fast_station_header(path)
    assert metadata.coords is None
    index = StationIndex(path.parent)
    index.remember(path, (1,), metadata, summary)
    index.save()
    for lon in [89, 99]:
        write(lon)
        stored = StationIndex(path.parent).lookup(path, (1,))[0]
        assert stored.coords is None
        row = stn._parse_station_file(path, cached=stored, metadata=stn._load_station_metadata(path.parent))
        assert row["sim_lon"] == lon and row["sim_lat"] == 12
        assert (row["use_syear"], row["use_eyear"]) == (2000, 2002)


@pytest.mark.parametrize("bad", ["patchgrid", "unknownclock", "brokenbounds"])
def test_station_header_ambiguous_layout_requires_full_decode(tmp_path, bad):
    path = tmp_path / "US-AAA.nc"
    _source(path)
    with netCDF4.Dataset(path, "r+") as nc:
        if bad == "patchgrid":
            nc.createDimension("lat", 3)
            nc.createVariable("q", "f4", ("time", "lat"))
        if bad == "unknownclock":
            nc["flow"].units = "days since 2000-01-01"
        if bad == "brokenbounds":
            nc["time_bnds"].units = "months since 2000-01-01"
    assert fast_station_header(path) is None


def test_relocated_duplicate_or_wrong_file_does_not_supply_coords(tmp_path):
    path = tmp_path / "US-AAA.nc"
    _source(path)
    table = tmp_path / "stations.csv"
    for rows in [
        "US-AAA,10,12,old/US-BBB.nc",
        "US-AAA,10,12,old/US-AAA.nc\nUS-AAA,12,14,other/US-AAA.nc",
        "US-AAA,10,12,\nUS-AAA,12,14,",
    ]:
        table.write_text("ID,LON,LAT,DIR\n" + rows + "\n")
        row = stn._parse_station_file(path, metadata=stn._load_station_metadata(tmp_path))
        assert np.isnan(row["sim_lon"])


@pytest.mark.parametrize(
    "requested,expected", [((1990, 2001), (2000, 2001)), ((2001, 2001), (2001, 2001)), ((1980, 1995), None)]
)
def test_requested_years_do_not_widen_station_coverage(tmp_path, requested, expected):
    path = tmp_path / "US-AAA.nc"
    _source(path)
    table = tmp_path / "stations.csv"
    table.write_text(f"ID,LON,LAT,SYEAR,EYEAR\nUS-AAA,20,30,{requested[0]},{requested[1]}\n")
    row = stn._parse_station_file(path, metadata=stn._load_station_metadata(tmp_path))
    assert ((row["use_syear"], row["use_eyear"]) if row else None) == expected


@pytest.mark.parametrize("layout", ["empty", "unstructured"])
def test_local_axes_are_not_reference_fields(tmp_path, monkeypatch, layout):
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", {})
    path = tmp_path / "Grid/LowRes/Water/Streamflow/Source/q_2000.nc"
    path.parent.mkdir(parents=True)
    if layout == "empty":
        xr.Dataset(coords={"time": [0, 1], "lat": [4, 5], "lon": [1, 2]}).to_netcdf(path)
    else:
        xr.Dataset({"q": ("cell", [1, 2]), "geolon": ("cell", [7, 8]), "geolat": ("cell", [1, 2])}).to_netcdf(path)
    variant = scanner.scan_reference_directory(tmp_path)[0].variants["LowRes"]
    if layout == "empty":
        with pytest.raises(RuntimeError, match="q_2000.nc"):
            scanner.register_scanned_dataset(variant, tmp_path / "catalog.yaml")
    else:
        scanner.register_scanned_dataset(variant, tmp_path / "catalog.yaml")
        assert "varname: q" in (tmp_path / "catalog.yaml").read_text()


def test_duplicate_paths_cannot_supply_an_unknown_station(tmp_path):
    path = tmp_path / "US-AAA.nc"
    _source(path)
    (tmp_path / "stations.csv").write_text("ID,LON,LAT,DIR\nA,4,5,US-AAA.nc\nB,9,8,US-AAA.nc\n")
    row = stn._parse_station_file(path, metadata=stn._load_station_metadata(tmp_path))
    assert np.isnan(row["sim_lon"])


def test_sample_without_data_in_otherwise_valid_stream(tmp_path, monkeypatch):
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", {})
    directory = tmp_path / "Grid/LowRes/Water/Streamflow/Source"
    directory.mkdir(parents=True)
    ds = xr.Dataset(coords={"time": [0, 1], "lat": [4, 5], "lon": [1, 2]})
    ds.to_netcdf(directory / "q_2001.nc")
    ds["q"] = (("time", "lat", "lon"), np.ones((2, 2, 2)))
    ds.to_netcdf(directory / "q_2000.nc")
    variant = scanner.scan_reference_directory(tmp_path)[0].variants["LowRes"]
    with pytest.raises(RuntimeError, match="q_2001.nc"):
        scanner.register_scanned_dataset(variant, tmp_path / "catalog.yaml")


def test_colm_station_minutes_do_not_reopen_with_xarray(tmp_path, monkeypatch):
    from openbench.data.sim_scanner import scan_simulation_roots

    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path))
    root = tmp_path / "stn"
    path = root / "sim_US-AAA_2004-2004.nc"
    _source(path)
    with netCDF4.Dataset(str(path), "r+") as nc:
        nc["time"].units = "minutes since 1900-01-01"
        nc["time"][:] = [54699105, 54700545, 54701985]
    monkeypatch.setattr(xr, "open_dataset", lambda *a, **kw: pytest.fail("Reopened supported CoLM station"))
    (case,) = scan_simulation_roots([root], model_name="CoLM2024", sample_files=True).cases
    assert case.tim_res == "Day"


@pytest.mark.parametrize("kind", ["moved", "directory", "fresh", "stale"])
def test_nested_station_keeps_verified_coordinates_across_merge(tmp_path, kind):
    import os

    root = tmp_path / "stn"
    parent = root / "US-AAA" / "history"
    parent.mkdir(parents=True)
    for year in (2000, 2001):
        ds = xr.Dataset({"Q": ("time", [2.0])}, coords={"time": [np.datetime64(f"{year}-01-01", "ns")]})
        ds.to_netcdf(parent / f"part_{year}.nc")
    table = tmp_path / "station_case.csv"
    link = {
        "moved": "old/US-AAA/history/part_2000.nc",
        "directory": "stn/US-AAA/history",
        "fresh": "stn/US-AAA/history/part_2000.nc",
        "stale": "stn/US-AAA/history/part_2000.nc",
    }[kind]
    table.write_text(f"ID,LON,LAT,SYEAR,EYEAR,DIR\nUS-AAA,11,23,2001,2004,{link}\n")
    if kind == "stale":
        os.utime(table, (1, 1))
    for _ in range(2):
        frame = stn.scan_station_sim_dir(str(root), output_dir=str(tmp_path / "merged"), num_workers=1)
        assert frame.loc[0, "ID"] == "US-AAA"
        assert tuple(frame.loc[0, ["sim_lon", "sim_lat"]]) == (11, 23)
        assert frame.loc[0, "use_syear"] == (2001 if kind == "fresh" else 2000)
        assert frame.loc[0, "use_eyear"] == 2001


def test_parent_table_older_than_nested_file_only_supplies_coords(tmp_path):
    import os

    root = tmp_path / "stn"
    path = root / "US-AAA" / "history" / "out.nc"
    _source(path)
    table = tmp_path / "station_case.csv"
    table.write_text("ID,LON,LAT,SYEAR,EYEAR,DIR\nUS-AAA,11,23,2001,2001,stn/US-AAA/history/out.nc\n")
    os.utime(table, (1, 1))
    frame = stn.scan_station_sim_dir(str(root), num_workers=1)
    assert tuple(frame.loc[0, ["sim_lon", "sim_lat", "use_syear", "use_eyear"]]) == (11, 23, 2000, 2002)
