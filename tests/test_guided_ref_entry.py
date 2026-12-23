from pathlib import Path

import pytest
import xarray as xr
import yaml
from click.testing import CliRunner

from openbench.cli.main import cli


def invoke(*args, answers=()):
    return CliRunner().invoke(cli, ["ref", *args], input="".join(f"{v}\n" for v in answers))


@pytest.fixture
def tower(tmp_path):
    root = tmp_path / "Reference/Station/Energy/Sensible_Heat/MyTower"
    root.mkdir(parents=True)
    xr.Dataset(
        {"H": (("time", "station"), [[2.0], [3.0]], {"units": "W m-2"})},
        coords={
            "station_id": ("station", ["001"]),
            "time": ("time", [0, 1], {"units": "days since 2001-01-01"}),
            "lon": ("station", [3.0]),
            "lat": ("station", [4.0]),
        },
    ).to_netcdf(root / "OpenBench_Sensible_Heat_Daily_full.nc")
    return root


def catalog():
    return Path.home() / ".openbench/references/reference_catalog.yaml"


@pytest.mark.parametrize("csv", ["", "subset.csv"])
def test_guided_station(tower, csv):
    if csv:
        (tower / csv).write_text(
            "ID,SYEAR,EYEAR,LON,LAT,DIR\n001,2001,2001,3,4,OpenBench_Sensible_Heat_Daily_full.nc\n"
        )
    folder, selection = (f'"{tower}"', f'"{csv}"') if csv else (tower, "")
    result = invoke("register", answers=["NewTower", folder, "", "", selection, "", "", "", "yes"])
    assert result.exit_code == 0, result.output
    source = yaml.safe_load(catalog().read_text())["NewTower"]
    assert source["data_type"] == "stn" and source["data_groupby"] == "Single" and source["tim_res"] == "Day"
    assert "years" not in source
    assert source.get("fulllist") == (str(tower / csv) if csv else None)
    assert source["variables"]["Sensible_Heat"] == dict(
        varname="H", varunit="W m-2", prefix="OpenBench_Sensible_Heat_Daily_full"
    )


def test_guided_cancel(tower):
    result = invoke("register", answers=["NewTower", "back", "MyOtherTower", tower, "", "", "", "", "", "", "no"])
    assert result.exit_code == 0, result.output
    assert not catalog().exists()


def test_guided_scan(tower, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = invoke("scan", answers=[f'"{tower.parents[3]}"', "yes"])
    assert result.exit_code == 0, result.output
    assert "Create this directory" not in result.output
    assert "MyTower" in yaml.safe_load(catalog().read_text())


@pytest.mark.parametrize("flag", ["--auto", "--dry-run"])
def test_noninteractive_scan_needs_root(flag):
    result = invoke("scan", flag)
    assert result.exit_code == 2 and "REF_ROOT" in result.output


def test_separate_station_requires_csv(tower):
    for path in tower.glob("*.nc"):
        path.rename(tower / "001.nc")
    (tower / "noid.csv").write_text("X,Y\n")
    (tower / "list.csv").write_text("ID,SYEAR,EYEAR,LON,LAT,DIR\n001,2001,2001,3,4,001.nc\n")
    result = invoke("register", answers=["Split", tower, "", "", "bad.csv", "noid.csv", "list.csv", "", "", "", "yes"])
    assert result.exit_code == 0, result.output
    assert "Station CSV not found" in result.output
    assert "needs an ID column" in result.output
    assert yaml.safe_load(catalog().read_text())["Split"]["fulllist"] == str(tower / "list.csv")


def test_grid_review_back(tmp_path):
    root = tmp_path / "grid"
    root.mkdir()
    xr.Dataset(
        {"H": (("time", "lat", "lon"), [[[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]]], {"units": "W m-2"})},
        coords={"lat": [1.0, 2.0], "lon": [3.0, 4.0], "time": ("time", [0, 1], {"units": "days since 2001-01-01"})},
    ).to_netcdf(root / "obs.nc")
    result = invoke(
        "register", answers=["GridSource", root, "", "", "1", "Wrong", "", "", "back", "Sensible_Heat", "", "", "yes"]
    )
    assert result.exit_code == 0, result.output
    profile = yaml.safe_load(catalog().read_text())["GridSource"]
    assert profile["data_type"] == "grid" and profile["grid_res"] == 1.0
    assert list(profile["variables"]) == ["Sensible_Heat"]
    assert profile["variables"]["Sensible_Heat"]["prefix"] == "obs"


def test_profile_uses_sample_fields_without_binding_directory(tower):
    path = next(tower.glob("*.nc"))
    ds = xr.load_dataset(path)
    ds["LE"] = ds["H"]
    ds.to_netcdf(path)
    result = invoke(
        "register-profile",
        answers=["TowerProfile", tower, "", "", "", "Sensible_Heat", "1", "", "Latent_Heat", "2", "", "", "yes"],
    )
    assert result.exit_code == 0, result.output
    profile = yaml.safe_load(catalog().with_name("reference_profiles.yaml").read_text())["TowerProfile"]
    assert "root_dir" not in profile and "fulllist" not in profile
    assert profile["variables"]["Latent_Heat"]["varname"] == "LE"
    assert profile["variables"]["Sensible_Heat"]["varname"] == "H"
    assert not catalog().exists()
    cancelled = invoke("register-profile", answers=["TowerProfile", "back"])
    assert "already exists" in cancelled.output


@pytest.mark.parametrize(
    "command,flag",
    [
        ("register-profile", "--category"),
        ("register", "--category"),
        ("generate-station-list", "--output"),
        ("scan", "--only"),
    ],
)
def test_guided_flags_require_positional(command, flag):
    result = invoke(command, flag, "Other")
    assert result.exit_code == 2, result.output


def test_guided_station_csv(tower):
    path = tower / "station_list.csv"
    cancelled = invoke("generate-station-list", answers=[tower, "", "no"])
    assert cancelled.exit_code == 0 and not path.exists()
    result = invoke("generate-station-list", answers=[f'"{tower}"', f'"{path}"', "yes"])
    assert result.exit_code == 0, result.output
    assert "001" in path.read_text()
    path.write_text("protected")
    retry = invoke("generate-station-list", answers=[tower, "", "back", "back"])
    assert "already exists" in retry.output
    assert path.read_text() == "protected"


def test_station_csv_on_filesystem_without_hardlinks(tower, monkeypatch):
    def unsupported(*args):
        raise OSError("hard links unavailable")

    monkeypatch.setattr(Path, "hardlink_to", unsupported)
    result = invoke("generate-station-list", answers=[tower, "", "yes"])
    assert result.exit_code == 0, result.output
    assert "001" in (tower / "station_list.csv").read_text()


@pytest.mark.parametrize("mode", ["guided", "explicit", "scan"])
def test_merged_registration_rejects_normalized_duplicate_ids(tower, mode, tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)
    path = next(tower.glob("*.nc"))
    ds = xr.load_dataset(path)
    xr.concat([ds, ds.assign_coords(station_id=("station", ["1"]))], dim="station").to_netcdf(path)
    if mode == "guided":
        result = invoke("register", answers=["NewTower", tower, "", "", "", "", "", "", "yes"])
    elif mode == "scan":
        result = invoke("scan", str(tower.parents[3]), "--auto")
    else:
        result = invoke(
            "register",
            "NewTower",
            "--root-dir",
            str(tower),
            "--data-type",
            "stn",
            "-v",
            f"Sensible_Heat:H:W m-2:{path.stem}",
        )
    assert result.exit_code == 1, result.output
    assert "duplicate station IDs" in result.output and path.name in result.output
    assert not catalog().exists()


def test_explicit_station_registration_detects_single_product(tower):
    result = invoke("register", "Tower", "--data-type", "stn", "--root-dir", str(tower), "-v", "Sensible_Heat:H:W m-2")
    assert result.exit_code == 0, result.output
    entry = yaml.safe_load(catalog().read_text())["Tower"]
    assert entry["variables"]["Sensible_Heat"]["prefix"] == next(tower.glob("*.nc")).stem
    assert entry["data_groupby"] == "Single"


def test_bad_merged_source_does_not_replace_or_block_others(tower, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tower.parents[3]
    path = next(tower.glob("*.nc"))
    dataset = xr.load_dataset(path)
    assert invoke("scan", str(root), "--auto").exit_code == 0
    original = yaml.safe_load(catalog().read_text())["MyTower"]
    other = tower.parent / "SecondTower"
    other.mkdir()
    dataset.to_netcdf(other / path.name)
    xr.concat([dataset, dataset], dim="station").to_netcdf(path)
    result = invoke("scan", str(root), "--auto", "--rescan")
    assert result.exit_code == 0, result.output
    assert "Skipped MyTower" in result.output and "duplicate station IDs" in result.output
    assert "Registered/updated 1 dataset(s)" in result.output
    entries = yaml.safe_load(catalog().read_text())
    assert "SecondTower" in entries and entries["MyTower"] == original


def test_profile_scan_retains_only_station_time_fields_present_in_file(tower, tmp_path, monkeypatch):
    from openbench.data.registry import scanner

    monkeypatch.chdir(tmp_path)
    root = tower.parents[3]
    path = next(tower.glob("*.nc"))
    data = xr.load_dataset(path)
    data["quality"] = ("station", [0.5])
    data.to_netcdf(path)
    info = scanner.inspect_nc_file(tower)
    assert [field["name"] for field in info["all_data_vars"]] == ["H"]
    profile = dict(
        scan=dict(layout="station_direct", root_sub_dir=tower.relative_to(root).as_posix(), file_glob=path.name),
        variables={"Sensible_Heat": {"varname": "H"}, "Latent_Heat": {"varname": "LE"}},
    )
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", {"MyTower": profile})
    result = invoke("scan", str(root), "--auto")
    assert result.exit_code == 0, result.output
    assert "1 vars, 1 files" in result.output
    assert list(yaml.safe_load(catalog().read_text())["MyTower"]["variables"]) == ["Sensible_Heat"]


def test_rescan_shared_station_prefix_does_not_restore_absent_profile_fields(tower, tmp_path, monkeypatch):
    from openbench.data.registry import scanner

    root = tower.parents[3]
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(root))
    path = next(tower.glob("*.nc"))
    fields = {"Sensible_Heat": {"varname": "H"}, "Latent_Heat": {"varname": "LE"}}
    profile = dict(
        scan=dict(layout="station_direct", root_sub_dir=tower.relative_to(root).as_posix(), file_glob=path.name),
        variables=fields,
    )
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", {"MyTower": profile})
    variant = scanner.scan_reference_directory(root)[0].variants["Station"]
    entries = {}
    scanner._register_to_dict(variant, entries, existing_descriptor={"prefix": path.stem, "variables": fields})
    assert list(entries["MyTower"]["variables"]) == ["Sensible_Heat"]
    assert not entries["MyTower"].get("fulllist")


def test_guided_ref_rejects_empty_quoted_directory(tower):
    result = invoke("register", answers=["EmptyQuoteTest", '""', "''", str(tower), "", "", "", "", "", "", "no"])
    assert result.exit_code == 0, result.output
    assert "Enter a directory containing readable NetCDF files" in result.output
    assert not catalog().exists()
