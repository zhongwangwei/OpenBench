"""Downloaded station files, rescans and the shipped mappings agree."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import xarray as xr
import yaml

from openbench.data.registry import manager, scanner
from openbench.data.registry.station_names import station_distribution_filename

GLEAM = "Transpiration_GLEAM_hybird"
USGS = "USGS_PR_Hourly"
ROOT = Path("Station/Water/Transpiration")
LEGACY = ROOT / "GLEAM_Hybird"
MERGED = ROOT / "GLEAM_History/records"


def _write(folder, filename, var, hourly=False):
    folder.mkdir(parents=True, exist_ok=True)
    xr.Dataset(
        {var: (("station", "time"), [[1.0, 2.0]])},
        coords={
            "station" if hourly else "station_id": ("station", ["001"]),
            "lat": ("station", [18.0]),
            "lon": ("station", [-66.0]),
            "time": pd.date_range("2011-01-01", periods=2, freq="h" if hourly else "D"),
        },
    ).to_netcdf(folder / filename)


def _rescan(root, name):
    scanned = [
        g.variants["Station"]
        for g in scanner.scan_reference_directory(root)
        if g.variants["Station"].registry_name == name
    ]
    assert len(scanned) == 1
    assert scanned[0].file_count == 1
    catalog = root / "scan.yaml"
    scanner.register_scanned_dataset(scanned[0], catalog_path=catalog)
    return manager._build_reference(yaml.safe_load(catalog.read_text())[name])


@pytest.mark.parametrize(
    "name,folder,filename,variable,field,other",
    [
        (GLEAM, MERGED, "gleam_history_T_daily.nc", "Canopy_Transpiration", "et", "gleam_history_ET_daily.nc"),
        (
            USGS,
            Path("Station/Water/StreamFlow/Hourly"),
            "USGS_PR_Hourly.nc",
            "Streamflow",
            "discharge",
            "USGS_PR_Hourly_backup.nc",
        ),
    ],
)
def test_only_exact_merged_product_is_downloadable(
    tmp_path, monkeypatch, name, folder, filename, variable, field, other
):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    registry = manager.RegistryManager(user_dir=tmp_path / "registry")
    _write(tmp_path / folder, other, field, name == USGS)
    _write(tmp_path / folder, filename + "4", field, name == USGS)
    assert all(g.variants["Station"].registry_name != name for g in scanner.scan_reference_directory(tmp_path))
    _write(tmp_path / folder, filename, field, name == USGS)
    for ref in (registry.get_reference(name), _rescan(tmp_path, name)):
        mapping = ref.variables[variable]
        assert Path(ref.root_dir) == tmp_path / folder
        assert mapping.varname == field
        assert station_distribution_filename(ref, mapping) == filename
        assert station_distribution_filename(replace(ref, name="unknown"), mapping) is None
        assert station_distribution_filename(ref, replace(mapping, varname="other")) is None
        assert station_distribution_filename(ref, replace(mapping, prefix="other")) is None
        if name == USGS:
            assert ref.time_position == "instant"
            assert (
                station_distribution_filename(
                    replace(ref, station_matching=replace(ref.station_matching, method="cama_allocation")), mapping
                )
                is None
            )


def test_legacy_site_csv_scan_and_upgrade(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    _write(tmp_path / LEGACY / "dataset", "site.nc", "et")
    csv = tmp_path / LEGACY / "list" / f"{GLEAM}.csv"
    csv.parent.mkdir()
    csv.write_text("ID,DIR\n001,../dataset/site.nc\n")
    ref = _rescan(tmp_path, GLEAM)
    mapping = ref.variables["Canopy_Transpiration"]
    assert Path(ref.fulllist) == csv
    assert mapping.sub_dir == "dataset"
    assert station_distribution_filename(ref, mapping) is None
    _write(tmp_path / MERGED, "gleam_history_T_daily.nc", "et")
    ref = _rescan(tmp_path, GLEAM)
    assert station_distribution_filename(ref, ref.variables["Canopy_Transpiration"]) == "gleam_history_T_daily.nc"


@pytest.mark.parametrize(
    "name,variable,field,filename,concept,record",
    [
        (GLEAM, "Canopy_Transpiration", "et", "gleam_history_T_daily.nc", 25777716, 25778660),
        (USGS, "Streamflow", "discharge", "USGS_PR_Hourly.nc", 25778658, 25778659),
    ],
)
def test_station_auto_download(tmp_path, monkeypatch, capsys, name, variable, field, filename, concept, record):
    from hashlib import sha256
    from types import SimpleNamespace

    from openbench.cli.check import _reference_metadata_findings
    from openbench.cli.init_cmd import _validate_selected_reference_data
    from openbench.cli.run import _resolve_references_for_run
    from openbench.config.loader import load_zenodo_catalog
    from openbench.config.zenodo import download_configured_references, prepare_zenodo
    from openbench.data import zenodo, zenodo_latest
    from openbench.data.path_guidance import reference_statuses
    from tests.test_zenodo_provenance import _no_network, _project

    root = tmp_path / "ref"
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(root))
    reg = manager.get_registry()
    ref = reg.get_reference(name)
    years = (2011, 2011)
    assert reference_statuses(reg, [variable], years)[variable][name] == "Zenodo"
    assert _validate_selected_reference_data({variable: ref}, years, catalog=load_zenodo_catalog())
    assert ("SAPFLUXNET" in capsys.readouterr().out) == (name == GLEAM)
    _write(tmp_path / "source", filename, field, name == USGS)
    source = tmp_path / "source" / filename
    entry = {
        "filename": filename,
        "size": source.stat().st_size,
        "sha256": sha256(source.read_bytes()).hexdigest(),
        "coverage": list(years),
    }

    def resolve(doi):
        assert doi == f"10.5281/zenodo.{concept}"
        return record, {"dataset": name, "files": {variable: entry}}

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: source.open("rb")))
    cfg = _project(tmp_path, name, [variable], list(years))
    download_configured_references(prepare_zenodo(cfg))
    assert list(root.rglob("*.nc")) == [Path(ref.root_dir) / filename]
    assert reference_statuses(reg, [variable], years)[variable][name] == "Local"
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    monkeypatch.setattr(zenodo, "build_opener", _no_network)
    cfg = _project(tmp_path, name, [variable], list(years))
    (resolved,) = _resolve_references_for_run(cfg)
    assert ("SAPFLUXNET" in capsys.readouterr().err) == (name == GLEAM)
    errors, warnings = _reference_metadata_findings(cfg, resolved, None)
    assert not errors
    assert any("SAPFLUXNET" in w for w in warnings) == (name == GLEAM)
    download_configured_references(prepare_zenodo(cfg))
