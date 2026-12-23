"""Legacy station products stay readable without adding extra wizard choices."""

from dataclasses import replace

import pytest
import yaml

from openbench.data.registry import manager, overlay_audit, scanner
from openbench.gui import remote_registry

OLD = "OBRefGen_Yuan2011_monthly"
NEW = "OpenBench_Leaf_Area_Index_Monthly"
GROUP = "OBRefGen_GEBA_monthly"
NET = "OpenBench_Net_Radiation_Monthly"
LW = "OpenBench_Surface_Net_LW_Radiation_Monthly"


@pytest.mark.parametrize("single", [True, False])
def test_station_overlay_merges_once_and_keeps_custom_fields(tmp_path, single):
    path = tmp_path / "references" / ("stations.yaml" if single else "reference_catalog.yaml")
    path.parent.mkdir()
    entry = {"name": OLD, "root_dir": "/user/lai"}
    path.write_text(yaml.safe_dump(entry if single else {OLD: entry}))
    registry = manager.RegistryManager(user_dir=tmp_path)
    ref = registry.get_reference(OLD.swapcase())
    assert ref is registry.get_reference(NEW)
    assert ref.name == NEW and ref.root_dir == "/user/lai"
    assert [r.name for r in registry.references_for_variable("Leaf_Area_Index") if r.name in {OLD, NEW}] == [NEW]
    assert registry.get_resolution_variants(OLD) == {"default": ref}
    if single:
        with pytest.raises(overlay_audit.SeparateFileOverride):
            overlay_audit.check_saved_entry_against_separate_files(
                "references", path.with_name("reference_catalog.yaml"), NEW, replace(ref, root_dir="/changed")
            )


def test_save_and_delete_station_alias_use_canonical_tombstone(tmp_path, monkeypatch):
    monkeypatch.setattr(manager, "get_user_config_dir", lambda *args: tmp_path)
    path = tmp_path / "references" / "reference_catalog.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump({OLD: {"description": "custom"}}))
    registry = manager.RegistryManager(user_dir=tmp_path)
    registry.save_reference(OLD, replace(registry.get_reference(OLD), name=OLD, description="saved"))
    assert list(yaml.safe_load(path.read_text())) == [NEW]
    assert registry.get_reference(NEW).name == NEW
    registry.delete_reference(OLD.lower())
    assert yaml.safe_load(path.read_text())[NEW]["_deleted"]
    fresh = manager.RegistryManager(user_dir=tmp_path)
    assert fresh.get_reference(OLD) is fresh.get_reference(NEW) is None


def test_old_scan_name_keeps_per_variable_station_profile(tmp_path):
    station = scanner.ScannedDataset(OLD, "Station", "Energy", "stn", str(tmp_path))
    assert station.name == station.registry_name == NEW
    assert scanner.get_reference_profile(OLD) == scanner.get_reference_profile(NEW)
    custom = replace(station, name="OBRefGen_private")
    assert custom.registry_name == "OBRefGen_private"


def test_old_remote_snapshot_and_statuses_have_one_station_name(tmp_path, monkeypatch):
    ref = manager.RegistryManager(user_dir=tmp_path).get_reference(OLD)
    data = {**ref.to_dict(), "name": OLD, "root_dir": "/remote/lai"}
    snapshot = remote_registry.RemoteRegistrySnapshot(None, (), {"references": [data]})
    monkeypatch.setattr(snapshot, "_ensure_current_target", lambda: None)
    monkeypatch.setattr(remote_registry, "_remote_json", lambda *args: {"Leaf_Area_Index": {OLD: "Local"}})
    assert [r.name for r in snapshot.list_references()] == [NEW]
    assert snapshot.get_reference(OLD.lower()) is snapshot.get_reference(NEW)
    assert snapshot.get_resolution_variants(OLD)["default"].root_dir == "/remote/lai"
    assert snapshot.reference_statuses(["Leaf_Area_Index"], (2000, 2001)) == {"Leaf_Area_Index": {NEW: "Local"}}


def test_legacy_station_group_does_not_guess_a_product(tmp_path):
    path = tmp_path / "references" / "reference_catalog.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump({GROUP: {"name": GROUP, "root_dir": "/user/rad"}}))
    registry = manager.RegistryManager(user_dir=tmp_path)
    assert registry.get_reference(GROUP) is None
    assert registry.get_reference(GROUP, var_name="Net_Radiation").name == NET
    assert registry.get_reference(GROUP.swapcase(), var_name="Surface_Net_LW_Radiation").name == LW
    assert registry.get_reference(NET).root_dir == registry.get_reference(LW).root_dir == "/user/rad"
    assert GROUP not in {r.name for r in registry.list_references()}
    audit = overlay_audit.audit_overlays(tmp_path)
    assert {NET, LW} <= {e.name for e in audit.references.entries}
    with pytest.raises(ValueError, match="individual"):
        registry.delete_reference(GROUP)
    assert list(yaml.safe_load(path.read_text())) == [GROUP]


def test_remote_group_split_preserves_variable_mappings(monkeypatch):
    data: dict = {
        "name": GROUP,
        "data_type": "stn",
        "tim_res": "Month",
        "root_dir": "/remote/geba",
        "variables": {k: {"varname": k, "varunit": "W m-2"} for k in ("Net_Radiation", "Surface_Net_LW_Radiation")},
    }
    original = "/remote/OBRefGen_GEBA_monthly_Net_Radiation.csv"
    data["variables"]["Net_Radiation"]["fulllist"] = original
    snapshot = remote_registry.RemoteRegistrySnapshot(None, (), {"references": [data]})
    monkeypatch.setattr(snapshot, "_ensure_current_target", lambda: None)
    assert snapshot.get_reference(NET).variables["Net_Radiation"].fulllist == original
    monkeypatch.setattr(remote_registry, "_remote_json", lambda *args: {"Net_Radiation": {GROUP: "Local"}})
    assert snapshot.get_reference(GROUP) is None
    assert list(snapshot.get_reference(GROUP, var_name="Net_Radiation").variables) == ["Net_Radiation"]
    assert list(snapshot.get_reference(LW).variables) == ["Surface_Net_LW_Radiation"]
    assert snapshot.reference_statuses(["Net_Radiation"], (2000, 2001)) == {"Net_Radiation": {NET: "Local"}}


def test_scanner_reads_old_group_catalog_and_preserves_backup(tmp_path):
    import xarray as xr

    xr.Dataset(
        {"Net_Radiation": (("station", "time"), [[1.0]])},
        coords={"station": ["001"], "time": [0]},
    ).to_netcdf(tmp_path / f"{NET}_full.nc")
    path = tmp_path / "reference_catalog.yaml"
    original = yaml.safe_dump({GROUP: {"_deleted": True}})
    path.write_text(original)
    catalog = scanner._safe_load_catalog(path)
    assert GROUP not in catalog and catalog[NET]["_deleted"] and catalog[LW]["_deleted"]
    scanned = scanner.ScannedDataset(GROUP, "Station", "Energy", "stn", str(tmp_path), variables={"Net_Radiation": ""})
    assert scanned.registry_name == NET
    scanner.register_scanned_dataset(scanned, catalog_path=path)
    result = yaml.safe_load(path.read_text())
    assert GROUP not in result and result[LW]["_deleted"]
    assert result[NET]["name"] == NET
    assert path.with_suffix(".yaml.bak").read_text() == original


def test_legacy_yaml_selects_file_by_variable_and_preserves_list():
    from openbench.config.loader import ConfigError, _build_reference

    raw = {
        "Net_Radiation": [GROUP, "GEBA"],
        "Surface_Net_LW_Radiation": GROUP,
        "overrides": {GROUP: {"root_dir": "/station/geba"}},
    }
    config = _build_reference(raw, {})
    assert config.sources == {"Net_Radiation": [NET, "GEBA"], "Surface_Net_LW_Radiation": LW}
    assert config.overrides[LW]["root_dir"] == "/station/geba"
    with pytest.raises(ConfigError, match="duplicate"):
        _build_reference({"Net_Radiation": [GROUP, NET]}, {})


@pytest.mark.parametrize("name,csv", [(GROUP, GROUP + "_Net_Radiation.csv"), (NET, NET + "_full.csv")])
def test_old_station_overlays_retire_only_standard_generated_lists(name, csv):
    from openbench.data.registry.station_names import canonical_station_overlays

    for directory in ("D:\\station_lists\\openbench_station_new", "/station_lists/openbench_station_new", "/custom"):
        path = directory + "/" + csv
        raw = {name: {"variables": {"Net_Radiation": {"fulllist": path, "prefix": NET + "_full"}}}}
        mapping = canonical_station_overlays(raw)[NET]["variables"]["Net_Radiation"]
        assert mapping.get("fulllist") == (path if directory == "/custom" else None)
        assert mapping["prefix"] == NET + "_full"
        assert raw[name]["variables"]["Net_Radiation"]["fulllist"] == path


def test_prefer_each_installed_station_product_independently(tmp_path):
    from openbench.data.path_guidance import preferred_station_sources

    registry = manager.RegistryManager(user_dir=tmp_path)
    refs = registry.references_for_variable("Sensible_Heat")
    sites = {"OpenBench_Sensible_Heat_Hourly_Urban_PLUMBER", "OpenBench_Sensible_Heat_Hourly_FLUX"}
    choices = [r.name for r in preferred_station_sources(refs, lambda ref: ref.name in sites)]
    assert sites <= set(choices)
    assert {"UrbanFlux_Hourly", "OpenBench_FLUX_Hourly"}.isdisjoint(choices)
    assert "GEBA" not in choices
    assert len(set(choices)) == len(choices)


def test_every_legacy_station_group_target_exists_in_bundled_catalog():
    from openbench.data.registry.manager import REGISTRY_DIR
    from openbench.data.registry.station_names import _GROUPS

    bundled = yaml.safe_load((REGISTRY_DIR / "reference_catalog.yaml").read_text(encoding="utf-8"))
    legacy_only = {
        *(f"OpenBench_{v}_Monthly_GEBA_Inferred" for v in _GROUPS["GEBA_inferred_heat_monthly"]),
        *(f"OpenBench_{v}_Daily_CMA_SURF" for v in _GROUPS["CMA_SURF_daily"]),
    }
    targets = {t for m in _GROUPS.values() for t in m.values()}
    assert "OpenBench_Snowfall_30min" not in targets
    assert "Snowfall" not in _GROUPS["Urban_PLUMBER_30min"]
    missing = {t for t in targets if t not in bundled and t not in legacy_only}
    assert missing == set()
