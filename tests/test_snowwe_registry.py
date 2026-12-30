"""Daily SWE has a local complete edition and a smaller public station set."""

from dataclasses import replace

import pandas as pd
import pytest
import xarray as xr
import yaml

from openbench.data.registry import manager, scanner, station_names

FIELD = "Snow_Water_Equivalent"
NAME = "OpenBench_Snow_Water_Equivalent_Daily"
FULL = NAME + "_full.nc"
DIST = NAME + "_dist.nc"


@pytest.mark.parametrize("editions,expected", [([DIST], DIST), ([FULL], FULL), ([DIST, FULL], FULL)])
def test_snowwe_scan_selects_one_merged_station_file(tmp_path, monkeypatch, editions, expected):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    folder = tmp_path / "Station/Water/Snow_Water_Equivalent/Daily"
    folder.mkdir(parents=True)
    for filename in ("NorSWE_daily.nc", "NH-SWE_daily.nc", "OpenBench_SnowWE_Daily_full.nc"):
        (folder / filename).touch()
    for filename in editions:
        xr.Dataset(
            {FIELD: (("station", "time"), [[7.0, 0.0]], {"units": "mm"})},
            coords={
                "station_id": ("station", ["101"]),
                "lat": ("station", [51.0]),
                "lon": ("station", [12.0]),
                "time": pd.date_range("2025-01-01 12:00", periods=2, freq="D"),
            },
        ).to_netcdf(folder / filename)

    groups = scanner.scan_reference_directory(tmp_path, max_workers=1)
    assert [group.base_name for group in groups] == [NAME]
    scanned = groups[0].variants["Station"]
    assert scanned.file_count == 1
    assert scanned.file_globs == {FIELD: expected}
    catalog = tmp_path / "catalog.yaml"
    scanner.register_scanned_dataset(scanned, catalog_path=catalog)
    entry = yaml.safe_load(catalog.read_text())[NAME]
    assert not entry.get("fulllist")
    assert entry["years"] == entry["variables"][FIELD]["years"] == [1928, 2025]
    mapping = entry["variables"][FIELD]
    assert mapping["varname"] == FIELD and mapping["varunit"] == "mm"
    assert mapping["prefix"] == FULL[:-3]
    assert station_names.station_product_path(folder, mapping["prefix"]) == folder / expected
    assert not list(tmp_path.rglob("*.csv"))
    if editions == [DIST]:
        overlay = tmp_path / "overlay.yaml"
        monkeypatch.setattr(manager, "get_writable_reference_catalog_path", lambda: overlay)
        scanner.register_scanned_dataset(scanned, catalog_path=overlay)
        user = yaml.safe_load(overlay.read_text()) or {}
        assert "prefix" not in user.get(NAME, {}).get("variables", {}).get(FIELD, {})
        (folder / FULL).touch()
        assert station_names.station_product_path(folder, mapping["prefix"]) == folder / FULL


def test_snowwe_download_only_targets_the_public_product(tmp_path):
    ref = manager.RegistryManager(user_dir=tmp_path / "registry").get_reference(NAME)
    mapping = ref.variables[FIELD]
    assert ref.years == mapping.years == [1928, 2025]
    assert station_names.canonical_station_name("OBRefGen_SWE_daily") == NAME
    assert station_names.station_product_filenames(mapping.prefix) == (FULL, DIST)
    assert station_names.station_distribution_filename(ref, mapping) == DIST
    dist = replace(mapping, prefix=DIST[:-3])
    assert station_names.is_station_product("", dist.prefix)
    assert station_names.station_product_filenames(dist.prefix) == (DIST,)
    assert station_names.station_distribution_filename(ref, dist) == DIST
    for override in ({"prefix": "another"}, {"suffix": "_alt"}, {"varname": "SWE_method"}, {"fulllist": "subset.csv"}):
        assert station_names.station_distribution_filename(ref, replace(mapping, **override)) is None
    assert station_names.station_product_filenames("OpenBench_Other_full") == ("OpenBench_Other_full.nc",)
