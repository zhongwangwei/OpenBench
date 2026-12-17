"""A rescan may refresh scanner-owned lists, never a curated subset."""

import csv

import pytest
import yaml
from click.testing import CliRunner

from openbench.cli.main import cli
from openbench.data.registry import scanner
from tests.test_ref_scan_publication import _source, _station


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path))
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", {})
    return tmp_path


def _ids(path):
    with path.open(encoding="utf-8") as stream:
        return sorted(row["ID"] for row in csv.DictReader(stream))


def _scan(home):
    result = CliRunner().invoke(cli, ["ref", "scan", str(home / "Reference"), "--rescan", "--auto"])
    assert result.exit_code == 0, (result.output, result.exception)
    return result.output


def test_rescan_tracks_added_and_deleted_stations(home):
    root = home / "Reference/Station/Water/Streamflow/MyStation"
    target = home / "station_lists/MyStation.csv"
    _source(root / "A.nc")
    _scan(home)
    assert _ids(target) == ["A"]
    _source(root / "B.nc")
    _scan(home)
    assert _ids(target) == ["A", "B"]
    (root / "A.nc").unlink()
    _scan(home)
    assert _ids(target) == ["B"]


@pytest.mark.parametrize("legacy", [False, True])
def test_hand_edited_list_is_preserved_with_visible_notice(home, legacy):
    root = home / "Reference/Station/Water/Streamflow/MyStation"
    target = home / "station_lists/MyStation.csv"
    _source(root / "A.nc")
    _source(root / "B.nc")
    _scan(home)
    if legacy:
        _strip_digest(home / ".openbench/references/reference_catalog.yaml", "MyStation")
    curated = target.read_bytes().splitlines(keepends=True)
    target.write_bytes(b"".join(curated[:-1]))
    for _ in range(2):
        output = _scan(home)
        assert "Keeping" in output and "MyStation.csv" in output
        assert target.read_bytes() == b"".join(curated[:-1])


def _strip_digest(catalog, name):
    data = yaml.safe_load(catalog.read_text())
    data[name]["_provenance"].pop("fulllist_sha256", None)
    catalog.write_text(yaml.safe_dump(data))


def test_legacy_default_list_can_be_verified_and_adopted(home):
    station = _station(home)
    catalog = home / "catalog.yaml"
    target = home / "station_lists/AStation.csv"
    scanner.register_scanned_dataset(station, catalog)
    _strip_digest(catalog, "AStation")
    scanner.register_scanned_dataset(station, catalog)
    _source(home / "data/B.nc")
    scanner.register_scanned_dataset(station, catalog)
    assert _ids(target) == ["B", "station"]


def test_edit_during_regeneration_does_not_get_replaced(home, monkeypatch):
    station = _station(home)
    catalog = home / "catalog.yaml"
    target = home / "station_lists/AStation.csv"
    scanner.register_scanned_dataset(station, catalog)
    saved_catalog = catalog.read_bytes()
    generate = scanner.generate_station_list

    def edit(*args):
        generate(*args)
        target.write_bytes(b"user edit")

    monkeypatch.setattr(scanner, "generate_station_list", edit)
    with pytest.raises(ValueError, match="changed"):
        scanner.register_scanned_dataset(station, catalog)
    assert target.read_bytes() == b"user edit"
    assert catalog.read_bytes() == saved_catalog


def test_empty_source_does_not_publish_old_list(home):
    station = _station(home)
    catalog = home / "catalog.yaml"
    scanner.register_scanned_dataset(station, catalog)
    saved_catalog = catalog.read_bytes()
    (home / "data/station.nc").unlink()
    (home / "data").rmdir()
    with pytest.raises((ValueError, RuntimeError), match="AStation"):
        scanner.register_scanned_dataset(station, catalog)
    assert catalog.read_bytes() == saved_catalog


def test_failed_refresh_restores_previous_csv_and_digest(home, monkeypatch):
    station = _station(home)
    catalog = home / "catalog.yaml"
    target = home / "station_lists/AStation.csv"
    scanner.register_scanned_dataset(station, catalog)
    saved_catalog = catalog.read_bytes()
    _source(home / "data/B.nc")

    def fail(*args, **kwargs):
        assert _ids(target) == ["B", "station"]
        raise OSError("write failed")

    monkeypatch.setattr(scanner, "_backup_then_write", fail)
    with pytest.raises(OSError, match="write failed"):
        scanner.register_scanned_datasets_batch([station], catalog)
    assert _ids(target) == ["station"]
    assert catalog.read_bytes() == saved_catalog
