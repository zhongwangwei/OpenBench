"""Guard the boundary between reference previews and catalog publication."""

from pathlib import Path

import netCDF4
import pytest
from click.testing import CliRunner

from openbench.cli._wizard import BackRequested
from openbench.cli.main import cli
from openbench.data.registry import scanner


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path))
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", {})
    return tmp_path


def _source(path, *, variable="q", grid=False, extra=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(str(path), "w") as ds:
        ds.createDimension("time", 2)
        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 2001-01-01"
        t[:] = [0, 1]
        dims = ("time",)
        for name in ("lat", "lon"):
            if grid:
                ds.createDimension(name, 2)
                dims += (name,)
                ds.createVariable(name, "f4", (name,))[:] = [10, 10.5]
            else:
                ds.createVariable(name, "f4").assignValue(30)
        ds.createVariable(variable, "f4", dims)
        if extra:
            ds.createVariable("q2", "f4", dims)


def _station(home):
    root = home / "data"
    _source(root / "station.nc")
    return scanner.ScannedDataset("AStation", "Station", "Water", "stn", str(root), {"Streamflow": ""})


def test_late_cancellation_leaves_existing_csv_untouched(home):
    s = _station(home)
    other = home / "other"
    _source(other / "other.nc", grid=True, extra=True)
    g = scanner.ScannedDataset("ZGrid", "LowRes", "Water", "grid", str(other), {"Streamflow": ""})
    existing = home / "station_lists/AStation.csv"
    existing.parent.mkdir()
    existing.write_bytes(b"original")

    def back(*args):
        assert existing.read_bytes() == b"original"
        raise BackRequested

    with pytest.raises(BackRequested):
        scanner.register_scanned_datasets_batch([s, g], home / "catalog.yaml", on_multi_var=back)
    assert existing.read_bytes() == b"original"
    assert not (home / "catalog.yaml").exists()


@pytest.mark.parametrize("existing", [True, False])
def test_catalog_failure_restores_station_list(home, monkeypatch, existing):
    station = _station(home)
    path = home / "station_lists/AStation.csv"
    if existing:
        path.parent.mkdir()
        path.write_bytes(b"original")

    def fail(*args, **kwargs):
        raise OSError("catalog write failed")

    monkeypatch.setattr(scanner, "_backup_then_write", fail)
    with pytest.raises(OSError, match="catalog write failed"):
        scanner.register_scanned_dataset(station, home / "catalog.yaml")
    assert (path.read_bytes() if path.exists() else None) == (b"original" if existing else None)


def test_replaced_local_grid_invalidates_preview(home):
    path = home / "Grid/Water/Runoff/WaterProduct/file.nc"
    _source(path, variable="old_q", grid=True)
    variant = scanner.scan_reference_directory(home)[0].variants["LowRes"]
    _source(home / "other.nc", variable="new_q", grid=True)
    (home / "other.nc").replace(path)
    with pytest.raises(RuntimeError, match="changed"):
        scanner.register_scanned_dataset(variant, home / "catalog.yaml")
    assert not (home / "catalog.yaml").exists()


def test_bad_station_sample_does_not_hide_cadence_or_publish(home):
    directory = home / "Reference/Station/Water/Streamflow/BadSource"
    _source(directory / "A.nc")
    (directory / "B.nc").touch()
    _source(directory / "C.nc")
    info = scanner.inspect_nc_file(directory)
    assert info["detected_tim_res"] == "Day"
    result = CliRunner().invoke(cli, ["ref", "scan", str(home / "Reference"), "--rescan", "--auto"])
    assert result.exit_code != 0 and "B.nc" in result.output
    assert not (home / ".openbench/references/reference_catalog.yaml").exists()


def test_unsampled_corrupt_station_does_not_publish_partial_list(home):
    s = _station(home)
    for name in ["a", "c", "d"]:
        _source(Path(s.root_dir) / f"{name}.nc")
    (Path(s.root_dir) / "b.nc").touch()
    with pytest.raises(ValueError, match="b.nc"):
        scanner.register_scanned_dataset(s, home / "catalog.yaml")
    assert not (home / "station_lists/AStation.csv").exists()
    assert not (home / "catalog.yaml").exists()


def test_failed_restore_keeps_original_csv_and_reports_recovery_path(home, monkeypatch):
    station = _station(home)
    target = home / "station_lists/AStation.csv"
    target.parent.mkdir()
    target.write_bytes(b"original")
    replace = scanner.os.replace
    restores = []

    def fail_catalog(*args, **kwargs):
        raise OSError("failed catalog")

    def deny_restore(source, destination):
        if Path(destination) == target and Path(source).read_bytes() == b"original":
            restores.append(Path(source))
            raise PermissionError("locked")
        return replace(source, destination)

    monkeypatch.setattr(scanner, "_backup_then_write", fail_catalog)
    monkeypatch.setattr(scanner.os, "replace", deny_restore)
    with pytest.raises(OSError) as exc:
        scanner.register_scanned_dataset(station, home / "catalog.yaml")
    assert restores and restores[0].read_bytes() == b"original"
    assert str(restores[0]) in str(exc.value)


def test_existing_csv_keeps_permissions(home):
    station = _station(home)
    target = home / "station_lists/AStation.csv"
    target.parent.mkdir()
    target.write_bytes(b"original")
    target.chmod(0o640)
    mode = target.stat().st_mode
    scanner.register_scanned_dataset(station, home / "catalog.yaml")
    assert target.stat().st_mode == mode
    assert target.read_bytes() != b"original"


@pytest.mark.parametrize("batch", [False, True])
def test_variable_picker_cannot_publish_changed_sample(home, monkeypatch, batch):
    path = home / "Grid/Water/Runoff/First/file.nc"
    _source(path, variable="old_q", grid=True, extra=not batch)
    if batch:
        _source(home / "Grid/Water/Runoff/Second/file.nc", grid=True, extra=True)
    variants = [group.variants["LowRes"] for group in scanner.scan_reference_directory(home)]
    replacement = home / "replacement.nc"
    _source(replacement, variable="new_q", grid=True)
    monkeypatch.setattr(netCDF4, "Dataset", lambda *a, **kw: pytest.fail("No reopening at publication"))

    def choose(*args):
        replacement.replace(path)
        return "q2"

    with pytest.raises(RuntimeError, match="changed"):
        if batch:
            scanner.register_scanned_datasets_batch(variants, home / "catalog.yaml", on_multi_var=choose)
        else:
            scanner.register_scanned_dataset(variants[0], home / "catalog.yaml", on_multi_var=choose)
    assert not (home / "catalog.yaml").exists()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "parse_error"])
def test_incomplete_merged_station_is_rejected_with_id(home, monkeypatch, bad):
    path = home / "merged.nc"
    with netCDF4.Dataset(str(path), "w") as ds:
        ds.createDimension("station", 2)
        ds.createDimension("time", 2)
        ds.createVariable("station", "i4", ("station",))[:] = [21, 22]
        ds.createVariable("lat", "f4", ("station",))[:] = [30, 40 if bad == "parse_error" else bad]
        ds.createVariable("lon", "f4", ("station",))[:] = [120, 140]
        ds.createVariable("q", "f4", ("time", "station"))
    if bad == "parse_error":
        original = scanner._station_coordinate_value

        def broken(values, name, i):
            if i == 1:
                raise ValueError("invalid coordinate")
            return original(values, name, i)

        monkeypatch.setattr(scanner, "_station_coordinate_value", broken)

    with pytest.raises(ValueError, match="merged.nc.*22"):
        scanner.generate_station_list(home, home / "output.csv")
    assert not (home / "output.csv").exists()
