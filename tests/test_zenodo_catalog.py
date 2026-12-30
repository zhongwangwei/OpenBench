"""Offline checks for the bundled Zenodo catalog and its published examples."""

import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from openbench.config import load_config
from openbench.config.adapter import effective_reference_layout
from openbench.config.loader import _validate_zenodo_years, load_zenodo_catalog
from openbench.config.resolver import _strict_provenance_errors, resolve_all_references
from openbench.config.zenodo import (
    download_configured_references,
    prepare_zenodo,
    reference_download_plan,
    supports_catalog_download,
)
from openbench.data import zenodo, zenodo_latest
from openbench.data.registry.manager import get_registry
from openbench.data.registry.schema import reference_years
from tests.zenodo_samples import netcdf_bytes

_ROOT = Path(__file__).resolve().parents[1]
_MANUAL = _ROOT / "docs/manual"
_ERA = _MANUAL / "zenodo/era5-land.md"


def _concepts(options):
    return options.get("concept_dois") or [options["concept_doi"]]


def test_all_catalog_bindings_have_compatible_registry_layouts():
    catalog = load_zenodo_catalog()
    registry = get_registry()
    for name, dataset in catalog.items():
        # This historic user registration shares the daily 0.25-degree layout.
        ref = registry.get_reference("MSWEP_0p25_MidRes" if name == "MSWEP_MidRes" else name)
        assert ref is not None, name
        assert not _strict_provenance_errors(name, ref._provenance)
        for variable, options in dataset.variables.items():
            source = options.get("manifest_dataset", name)
            if source not in catalog:
                # One published station file supplies three distinct registry entries.
                assert ref.data_type == "stn"
                assert ref.station_matching.dataset_file == source + "_full.nc"
                assert ref.station_matching.discharge_var == variable
            elif source != name:
                original = catalog[source].variables[variable]
                assert _concepts(options) == _concepts(original)
                assert "manifest_dataset" not in original
                for key in ("annual_cache", "annual_prefix"):
                    assert options.get(key) == original.get(key), (name, variable)
            assert supports_catalog_download(ref, ref.variables[variable], options), (name, variable)


def test_every_dataset_and_concept_is_documented():
    docs = "\n".join(
        path.read_text(encoding="utf-8") for path in (_ROOT / "README.md", _ERA, _MANUAL / "gcp-models-zenodo.md")
    )
    catalog = load_zenodo_catalog()
    assert not {name for name in catalog if name not in docs}
    concepts = {
        doi for dataset in catalog.values() for options in dataset.variables.values() for doi in _concepts(options)
    }
    assert not concepts.difference(re.findall(r"10\.5281/zenodo\.\d+", docs))


@pytest.mark.parametrize("layout", ["Annual", "Whole-period"])
def test_documented_download_granularity_and_concept_match_registry(layout):
    catalog = load_zenodo_catalog()
    registry = get_registry()
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    table = readme.split(f"| Dataset | {layout} coverage |")[1].split("\n\n")[0]
    rows = table.splitlines()[2:]
    assert rows
    for row in rows:
        label, _, concept, _ = (cell.strip() for cell in row.strip("|").split("|"))
        dataset = label.split()[0]
        options = catalog[dataset].variables
        variable = label.partition("(")[2].rstrip(")")
        bindings = [options[variable]] if variable in options else options.values()
        assert any(f"/{doi})" in concept for binding in bindings for doi in _concepts(binding)), row
        assert (registry.get_reference(dataset).data_groupby.lower() == "single") == (layout == "Whole-period"), row


def _check_pin(source, dataset, variable, record):
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    assert data["record_id"] == record
    ref = get_registry().get_reference(dataset)
    mapping = ref.variables[variable]
    first, last = reference_years(ref, mapping)
    if record == 24826713:
        # The pinned FLUXCOM-X-BASE archive predates the local 2021 extension.
        assert (first, last) == (2001, 2021)
        last = 2020
    years = _validate_zenodo_years(data["years"], record, str(source))
    assert sorted(years) == list(range(first, last + 1))
    for year, entry in years.items():
        assert entry.filename == f"{mapping.prefix}{year}{mapping.suffix or ''}.nc"
    return f"{first}–{last}"


def test_readme_annual_pins_match_source_layouts():
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    bindings = {
        "gpcpv32-zenodo.yaml": ("GPCPv3.2_LowRes", "Precipitation", 24824611),
        "zenodo/gimms-lai4g.yaml": ("GIMMS_LAI4g_LowRes", "Leaf_Area_Index", 24827139),
        "zenodo/fluxcom-x-base-gpp.yaml": ("FLUXCOM-X-BASE_LowRes", "Gross_Primary_Productivity", 24826713),
        "zenodo/fluxcom-x-base-nee.yaml": ("FLUXCOM-X-BASE_LowRes", "Net_Ecosystem_Exchange", 24826713),
        "zenodo/fluxcom-x-base-et.yaml": ("FLUXCOM-X-BASE_LowRes", "Evapotranspiration", 24826713),
        "zenodo/fluxcom-x-base-et-t.yaml": ("FLUXCOM-X-BASE_LowRes", "Canopy_Transpiration", 24826713),
    }
    for variable in (
        "Surface_Soil_Moisture",
        "Root_Zone_Soil_Moisture",
        "Surface_Soil_Temperature",
        "Root_Zone_Soil_Temperature",
    ):
        bindings[f"zenodo/smap-l4-{variable.lower().replace('_', '-')}.yaml"] = (
            "SMAP_L4_Soil_LowRes",
            variable,
            24826660,
        )
    for source, (dataset, variable, record) in bindings.items():
        assert f"](docs/manual/{source})" in readme
        assert f"/10.5281/zenodo.{record})" in readme
        span = _check_pin(_MANUAL / source, dataset, variable, record)
        if record == 24826713:
            assert f"[{span} YAML](docs/manual/{source})" in readme


def test_gleam_downloads_keep_versions_and_resolutions_separate():
    catalog = load_zenodo_catalog()
    registry = get_registry()
    seen = set()
    paths = set()
    for version in ("4.2a", "4.3a", "4.3b"):
        for resolution in ("LowRes", "MidRes"):
            name = f"GLEAM_v{version}_{resolution}"
            bindings = catalog[name].variables
            ref = registry.get_reference(name)
            assert len(bindings) == 8
            assert bindings.keys() == ref.variables.keys()
            assert ref.variables["Soil_Evaporation"].varname == "Eb"
            for variable, options in bindings.items():
                mapping = ref.variables[variable]
                path = Path(ref.root_dir) / mapping.sub_dir / f"{mapping.prefix}2005{mapping.suffix}.nc"
                assert path not in paths
                paths.add(path)
                assert options.get("manifest_dataset", name) == name
                doi = options["concept_doi"]
                assert doi not in seen
                seen.add(doi)


def test_modis_night_download_reuses_the_daytime_file():
    registry = get_registry()
    variable = "Urban_Surface_Temperature"
    night = registry.get_reference("MODIS_LST_Night_LowRes")
    binding = load_zenodo_catalog()[night.name].variables[variable]
    assert binding["manifest_dataset"] == "MODIS_LST_LowRes"
    day = registry.get_reference(binding["manifest_dataset"])
    assert day.root_dir == night.root_dir
    d, n = day.variables[variable], night.variables[variable]
    assert (d.sub_dir, d.prefix, d.suffix) == (n.sub_dir, n.prefix, n.suffix)
    assert (d.varname, n.varname) == ("LST_D", "LST_N")


def test_era5_land_pins_match_tables_and_annual_file_layout():
    catalog = load_zenodo_catalog()
    documented = set()
    manual = _ERA.read_text(encoding="utf-8")
    for line in manual.splitlines():
        if line.startswith("| ERA5LAND_"):
            name, variable, span, _, record, link = (col.strip() for col in line.strip("|").split("|"))
            source = _ERA.parent / link.split("](")[1].removesuffix(")")
            pinned_id = int(record.split("]")[0].lstrip("["))
            assert f"/10.5281/zenodo.{pinned_id})" in record
            assert span == _check_pin(source, name, variable, pinned_id)
            if (name, variable) == ("ERA5LAND_MidRes", "Surface_Net_LW_Radiation"):
                assert pinned_id == 24975092
            documented.add(source)
    assert documented == set(_ERA.parent.glob("era5-land*.yaml"))
    low, mid = manual.split("### MidRes daily references")
    for name, section in (("ERA5LAND_LowRes", low), ("ERA5LAND_MidRes", mid)):
        for variable, options in catalog[name].variables.items():
            assert any(
                row.startswith(f"| {variable} |") and f"/{options['concept_doi']})" in row
                for row in section.splitlines()
            ), (name, variable)


@pytest.mark.parametrize(
    "dataset,variable,prefix,local_prefix",
    [
        ("GRADES_LowRes", "Total_Runoff", "runoff_", "runoff_zenodo_monthly_"),
        ("GRADES_MidRes", "Total_Runoff", "runoff_", "runoff_zenodo_daily_"),
        ("GRFR_LowRes", "Total_Runoff", "RUNOFF_", "RUNOFF_zenodo_monthly_"),
        ("GRFR_MidRes", "Total_Runoff", "RUNOFF_", "RUNOFF_zenodo_daily_"),
        ("GRFR_HigRes", "Total_Runoff", "RUNOFF_remap_", "RUNOFF_remap_"),
        ("GDHY2019ver_MajorSeason_LowRes", "Crop_Yield_Corn", "yield_", "yield_"),
        ("GDHY2019ver_MajorSeason_LowRes", "Crop_Yield_Rice", "yield_", "yield_"),
        ("GDHY2019ver_SecondSeason_LowRes", "Crop_Yield_Corn", "yield_", "yield_"),
        ("GDHY2019ver_SecondSeason_LowRes", "Crop_Yield_Rice", "yield_", "yield_"),
        ("GDHY2019ver_WinterWheat_LowRes", "Crop_Yield_Wheat", "yield_", "yield_"),
        ("GDHY2019ver_SpringWheat_LowRes", "Crop_Yield_Wheat", "yield_", "yield_"),
    ],
)
def test_runoff_and_crop_annual_downloads(tmp_path, monkeypatch, dataset, variable, prefix, local_prefix):
    config = tmp_path / "project.yaml"
    project = yaml.safe_load((Path(__file__).parent / "test_config/fixtures/minimal.yaml").read_text())
    project["project"].update(years=[1998, 1999], output_dir=str(tmp_path / "out"))
    project["evaluation"]["variables"] = [variable]
    project["reference"] = {"data_root": str(tmp_path / "ref"), variable: dataset, "zenodo": "auto"}
    config.write_text(yaml.safe_dump(project), encoding="utf-8")
    cfg = load_config(config)
    registry = get_registry()
    (ref,) = resolve_all_references(cfg, registry, strict=True)
    payload = netcdf_bytes(1998, 1999)
    fingerprint = {"size": len(payload), "sha256": sha256(payload).hexdigest()}
    # Request two years straddling the second and third GRFR volumes.
    concepts = _concepts(load_zenodo_catalog()[dataset].variables[variable])
    windows = [(1979, 1988), (1989, 1998), (1999, 2008), (2009, 2019)] if dataset == "GRFR_HigRes" else [(1998, 1999)]
    assert len(concepts) == len(windows)

    def resolve(doi):
        volume = concepts.index(doi)
        first, last = windows[volume]
        years = {str(y): {"filename": f"{prefix}{y}.nc", **fingerprint} for y in range(first, last + 1)}
        return 100 + volume, {"dataset": dataset, "variable": variable, "years": years}

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(payload)))
    selected = prepare_zenodo(cfg, resolved=[ref])
    layout = effective_reference_layout(selected, ref)
    plan, errors = reference_download_plan(selected, ref, layout, registry)
    assert not errors
    assert [source.record_id for source, _ in plan] == ([101, 102] if dataset == "GRFR_HigRes" else [100, 100])
    assert [dest.name for _, dest in plan] == [f"{local_prefix}{y}.nc" for y in (1998, 1999)]
    download_configured_references(selected)
    assert all(dest.read_bytes() == payload for _, dest in plan)
    assert reference_download_plan(selected, ref, layout, registry) == ([], [])
