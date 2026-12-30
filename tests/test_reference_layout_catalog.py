"""Catalog paths follow the retained standardized reference layout."""

from pathlib import Path

import pytest
import yaml

from openbench.data.registry import manager as registry_manager
from openbench.data.registry.schema import ReferenceDataset


def _catalog_reference(user_dir: Path, name: str) -> ReferenceDataset:
    reference = registry_manager.RegistryManager(user_dir=user_dir).get_reference(name)
    assert reference is not None, name
    return reference


def _catalog(filename="reference_catalog.yaml"):
    return yaml.safe_load(Path(registry_manager.__file__).with_name(filename).read_text())


@pytest.mark.parametrize("version", ["4.2a", "4.3a", "4.3b"])
@pytest.mark.parametrize("resolution", ["LowRes", "MidRes"])
def test_gleam_transpiration_uses_one_canonical_mapping(version, resolution):
    variables = _catalog()[f"GLEAM_v{version}_{resolution}"]["variables"]
    assert "Transpiration" not in variables
    assert variables["Canopy_Transpiration"]["sub_dir"] == f"Water/Canopy_Transpiration/GLEAM_v{version}"
    assert variables["Canopy_Transpiration"]["varname"] == "Et"
    assert variables["Canopy_Transpiration"]["varunit"] == "mm day-1"


@pytest.mark.parametrize(
    "dataset,variable,path",
    [
        ("FLUXCOM-X-BASE_LowRes", "Canopy_Transpiration", "Water/Canopy_Transpiration/FLUXCOM-X-BASE"),
        ("FLUXCOM-X-BASE_MidRes", "Canopy_Transpiration", "Water/Canopy_Transpiration/FLUXCOM-X-BASE"),
        (
            "Transpiration_Li_etal2024_LowRes",
            "Canopy_Transpiration",
            "Water/Canopy_Transpiration/Transpiration_Li_etal2024",
        ),
        ("ERA5LAND_MidRes", "Surface_Upward_LW_Radiation", "Heat/Surface_Upward_LW_Radiation/ERA5LAND"),
        ("globsnow_v3_MidRes", "Snow_Water_Equivalent", "Water/Snow_Water_Equivalent/globsnow_v3"),
        ("MSWEP_0p25_MidRes", "Precipitation", "Water/Precipitation/MSWEP"),
        ("Rn-Xu2022_0p25_MidRes", "Net_Radiation", "Heat/Net_Radiation/Rn-Xu2022"),
        ("ET_Xu_etal_2025_0p25_MidRes", "Evapotranspiration", "Water/Evapotranspiration/ET_Xu_etal_2025_0p25"),
        ("LGS_Reco_LowRes", "Ecosystem_Respiration", "Bio/Ecosystem_Respiration/LGS_Reco"),
        ("LGS_Reco_MidRes", "Ecosystem_Respiration", "Bio/Ecosystem_Respiration/LGS_Reco"),
    ],
)
def test_retained_reference_paths(dataset, variable, path):
    assert _catalog()[dataset]["variables"][variable]["sub_dir"].rstrip("/") == path


def test_gdhy_seasons_are_discoverable_as_distinct_sources(tmp_path):
    import numpy as np
    import xarray as xr

    from openbench.config.resolver import _strict_provenance_errors
    from openbench.data.registry import scanner

    crop_sources = {
        "GDHY2019ver": {
            "Crop_Yield_Corn": "maize",
            "Crop_Yield_Rice": "rice",
            "Crop_Yield_Soybean": "soybean",
            "Crop_Yield_Wheat": "wheat",
        },
        "GDHY2019ver_MajorSeason": {"Crop_Yield_Corn": "maize_major", "Crop_Yield_Rice": "rice_major"},
        "GDHY2019ver_SecondSeason": {"Crop_Yield_Corn": "maize_second", "Crop_Yield_Rice": "rice_second"},
        "GDHY2019ver_WinterWheat": {"Crop_Yield_Wheat": "wheat_winter"},
        "GDHY2019ver_SpringWheat": {"Crop_Yield_Wheat": "wheat_spring"},
    }
    root = tmp_path / "Reference"
    crop_dir = "Anth/Crop/GDHY2019ver"
    for crops in crop_sources.values():
        for child in crops.values():
            directory = root / "Grid" / "LowRes" / crop_dir / child
            directory.mkdir(parents=True)
            xr.Dataset(
                {"var": (("time", "lat", "lon"), np.ones((1, 2, 2)), {"units": "t ha-1"})},
                coords={"time": [np.datetime64("2016-01-01")], "lat": [0, 0.5], "lon": [0, 0.5]},
            ).to_netcdf(directory / "yield_2016.nc")

    groups = scanner.scan_reference_directory(root, max_workers=1)
    assert {group.base_name for group in groups} == set(crop_sources)
    scanned_path = tmp_path / "scanned.yaml"
    scanner.register_scanned_datasets_batch([group.variants["LowRes"] for group in groups], catalog_path=scanned_path)
    scanned = yaml.safe_load(scanned_path.read_text())
    registry = registry_manager.RegistryManager(user_dir=tmp_path / "user")
    expected_layout = ("Year", "Year", 0.5, [1981, 2016])
    for source, crops in crop_sources.items():
        name = f"{source}_LowRes"
        builtin = registry.get_reference(name)
        assert builtin is not None
        registered = scanned[name]
        assert (builtin.tim_res, builtin.data_groupby, builtin.grid_res, builtin.years) == expected_layout
        assert tuple(registered[key] for key in ("tim_res", "data_groupby", "grid_res", "years")) == expected_layout
        assert _strict_provenance_errors(name, builtin._provenance) == []
        assert set(builtin.variables) == set(registered["variables"]) == set(crops)
        for variable, child in crops.items():
            mapping = builtin.variables[variable]
            registered_mapping = registered["variables"][variable]
            assert (mapping.sub_dir, mapping.varname, mapping.varunit, mapping.prefix) == (
                f"{crop_dir}/{child}",
                "var",
                "t ha-1",
                "yield_",
            )
            for field in ("sub_dir", "varname", "varunit", "prefix"):
                assert registered_mapping[field] == getattr(mapping, field)

    for variable in crop_sources["GDHY2019ver"]:
        names = [ref.name for ref in registry.references_for_variable(variable) if ref.name.startswith("GDHY2019ver")]
        assert names == [f"{source}_LowRes" for source, crops in crop_sources.items() if variable in crops]


def test_li_transpiration_uses_the_verified_daily_time_axis():
    from openbench.config.resolver import _strict_provenance_errors

    name = "Transpiration_Li_etal2024_LowRes"
    reference = _catalog()[name]
    assert reference["tim_res"] == "Day"
    assert reference["years"] == [2000, 2020]
    assert _strict_provenance_errors(name, reference["_provenance"]) == []


@pytest.mark.parametrize("name", ["MSWX_LowRes", "MSWX_0p25_MidRes"])
def test_mswx_retains_native_fields_when_redundant_folder_suffix_is_removed(name):
    variables = _catalog()[name]["variables"]
    assert len(variables) == 8
    for mapping in variables.values():
        assert mapping["sub_dir"].endswith("/MSWX")
    assert variables["Surface_Air_Temperature"]["varname"] == "air_temperature"
    assert variables["Surface_Air_Temperature"]["varunit"] == "degree_Celsius"
    assert variables["Precipitation"]["varunit"] == "mm 3h-1"


def test_rn_xu_uses_daily_samples_in_monthly_files_and_flat_scan_layout():
    from openbench.config.resolver import _strict_provenance_errors

    catalog = _catalog()
    name = "Rn-Xu2022_0p25_MidRes"
    assert catalog[name]["tim_res"] == "Day"
    assert catalog[name]["data_groupby"] == "Month"
    assert catalog[name]["years"] == [1982, 2019]
    assert catalog[name]["grid_res"] == 0.25
    assert catalog[name]["variables"]["Net_Radiation"]["varunit"] == "W m-2"
    assert _strict_provenance_errors(name, catalog[name]["_provenance"]) == []
    high_res = catalog["Rn-Xu2022_HigRes"]
    assert _strict_provenance_errors(high_res["name"], high_res["_provenance"]) == []
    scan = _catalog("reference_profiles.yaml")["Rn-Xu2022_0p25"]["scan"]
    assert scan["root_sub_dir"] == "Grid/MidRes/Heat/Net_Radiation/Rn-Xu2022"
    assert scan["nc_sub_dir"] == "."


def test_era5land_daily_minimum_accepts_native_t2m_without_dropping_mn2t(tmp_path):
    mapping = _catalog_reference(tmp_path, "ERA5LAND_LowRes").variables["Diurnal_Min_Temperature"]
    assert mapping.varname == "mn2t"
    assert mapping.varunit == "K"
    assert mapping.suffix == "_daymin_2m_temperature_1D_0p25"
    assert [(fb.varname, fb.varunit, fb.convert) for fb in mapping.fallbacks or []] == [("t2m", "K", "")]
    profile = _catalog("reference_profiles.yaml")["ERA5LAND"]["variables"]["Diurnal_Min_Temperature"]
    assert profile["varname"] == "mn2t"
    assert profile["fallbacks"] == [{"varname": "t2m", "varunit": "K"}]


@pytest.mark.parametrize(
    "name,years",
    [
        ("LGS_Reco_LowRes", [1985, 2015]),
        ("LGS_Reco_MidRes", [1985, 2015]),
        ("GIEMS_v2_LowRes", [1992, 2015]),
        ("FLUXCOM-X-BASE_LowRes", [2001, 2021]),
        ("FLUXCOM-X-BASE_MidRes", [2001, 2021]),
    ],
)
def test_reference_period_corrections_survive_fresh_scanning(name, years, tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    import xarray as xr

    from openbench.data.registry import scanner

    catalog = _catalog()
    ref = _catalog_reference(tmp_path / "user", name)
    assert ref.years == years
    monkeypatch.setattr(scanner, "_REFERENCE_PROFILES", None)
    family, resolution = name.rsplit("_", 1)
    profile = scanner.get_reference_profile(name)
    assert profile is not None and profile["years"] == years
    root = tmp_path / "Reference"
    resolution_root = root / "Grid" / resolution
    sample_years = [years[0], years[1]]
    if family == "LGS_Reco":
        sample_years.insert(0, 1982)
    elif family == "FLUXCOM-X-BASE":
        sample_years.append(years[1] + 1)
    grid = ref.grid_res
    for logical, mapping in ref.variables.items():
        directory = resolution_root / mapping.sub_dir
        directory.mkdir(parents=True)
        for year in sample_years:
            time = pd.date_range(f"{year}-01-01", periods=3, freq="D" if ref.tim_res == "Day" else "MS")
            filename = (
                f"GIEMS_v2_2020_{mapping.varname}_15min_{year}.nc"
                if family == "GIEMS_v2"
                else f"{mapping.prefix}{year}{mapping.suffix or ''}.nc"
            )
            xr.Dataset(
                {mapping.varname: (("time", "lat", "lon"), np.ones((3, 2, 2)), {"units": mapping.varunit})},
                coords={"time": time, "lat": [0, grid], "lon": [0, grid]},
            ).to_netcdf(directory / filename)
    groups = scanner.scan_reference_directory(root, max_workers=1)
    if family == "LGS_Reco":
        assert {g.base_name for g in groups} == {family, "LGS_Reco_1982_1983"}
    else:
        assert len(groups) == 1
    scanned = next(g for g in groups if g.base_name == family).variants[resolution]
    output = tmp_path / "registered.yaml"
    scanner.register_scanned_datasets_batch([scanned], catalog_path=output)
    registered = yaml.safe_load(output.read_text())[name]
    assert registered["years"] == years
    for logical in catalog[name]["variables"]:
        assert registered["variables"][logical]["prefix"] == ref.variables[logical].prefix
        assert registered["variables"][logical].get("suffix", "") == (ref.variables[logical].suffix or "")


@pytest.mark.parametrize("scope", ["", "Grid"])
def test_colocated_monthly_and_daily_reference_variants(tmp_path, scope):
    import numpy as np
    import pandas as pd
    import xarray as xr

    from openbench.data.registry import scanner

    root = tmp_path / "Reference"
    grid = root / "Grid" / "LowRes"

    def write(directory, filename, names, year, step=0.25, freq="MS"):
        path = grid / directory
        path.mkdir(parents=True, exist_ok=True)
        xr.Dataset(
            {name: (("time", "lat", "lon"), np.ones((3, 2, 2))) for name in names},
            coords={"time": pd.date_range(f"{year}-01-01", periods=3, freq=freq), "lat": [0, step], "lon": [0, step]},
        ).to_netcdf(path / filename)

    flux = "Water/Evapotranspiration/FLUXCOM-X-BASE"
    lai = "Bio/Leaf_Area_Index/Linetal2023"
    reco = "Bio/Ecosystem_Respiration/LGS_Reco"
    lst = "Anth/Urban/MODIS_LST"
    write(flux, "ET_2021_025_monthly.nc", ["ET"], 2021)
    write(lai, "lai_monmean_2006_0p25.nc", ["lai"], 2006)
    write(reco, "LGS_Reco_1982.nc", ["Reco"], 1982, freq="D")
    write(lst, "MODIS_LST_2003-2020.nc", ["LST_D"], 2003, 0.5)

    skips: list[scanner.ScanSkip] = []

    def scan():
        return {
            g.base_name: g.variants["LowRes"]
            for g in scanner.scan_reference_directory(root / scope, max_workers=1, on_skip=skips.append)
        }

    assert set(scan()) == {"FLUXCOM-X-BASE_0p25_Monthly", "Linetal2023_Monthly", "LGS_Reco_1982_1983", "MODIS_LST"}
    assert len(skips) == 1 and "LST_N" in skips[0].hint
    skips.clear()
    write(lst, "MODIS_LST_Nit_2003-2020_monmean.nc", ["LST_N"], 2003, 0.5)
    standalone_night = scan()
    assert not skips
    assert set(standalone_night) == {
        "FLUXCOM-X-BASE_0p25_Monthly",
        "Linetal2023_Monthly",
        "LGS_Reco_1982_1983",
        "MODIS_LST",
        "MODIS_LST_Night",
    }
    standalone_out = tmp_path / "standalone_night.yaml"
    scanner.register_scanned_datasets_batch([standalone_night["MODIS_LST_Night"]], catalog_path=standalone_out)
    standalone_entry = yaml.safe_load(standalone_out.read_text())["MODIS_LST_Night_LowRes"]
    assert standalone_entry["variables"]["Urban_Surface_Temperature"]["varname"] == "LST_N"
    assert standalone_entry["variables"]["Urban_Surface_Temperature"]["prefix"] == "MODIS_LST_Nit_2003-2020_monmean"
    assert standalone_entry["variables"]["Urban_Surface_Temperature"].get("suffix", "") == ""
    write(flux, "ET_2021_050_monthly.nc", ["ET"], 2021, 0.5)
    write(lai, "lai_8-day_2006_0p25.nc", ["lai"], 2006, freq="8D")
    write(reco, "LGS_Reco_1985.nc", ["Reco"], 1985, freq="D")
    write(lst, "MODIS_LST_2003-2020.nc", ["LST_D", "LST_N"], 2003, 0.5)
    variants = scan()
    assert not skips
    assert len(variants) == 8
    assert (
        variants["MODIS_LST"].nc_inspections["Urban_Surface_Temperature"]
        is variants["MODIS_LST_Night"].nc_inspections["Urban_Surface_Temperature"]
    )
    assert all(s.file_count == 1 for s in variants.values())
    output = tmp_path / "registered.yaml"
    scanner.register_scanned_datasets_batch(list(variants.values()), catalog_path=output)
    entries = yaml.safe_load(output.read_text())
    catalog = _catalog()
    for key, entry in entries.items():
        expected = catalog[key]
        for field in ("grid_res", "tim_res", "data_groupby", "years"):
            assert entry[field] == expected[field], (key, field)
        for var, mapping in entry["variables"].items():
            for field in ("prefix", "suffix", "varname", "sub_dir"):
                assert mapping.get(field, "") == expected["variables"][var].get(field, ""), (key, var, field)
    assert entries["MODIS_LST_Night_LowRes"]["variables"]["Urban_Surface_Temperature"]["varname"] == "LST_N"


def test_scanner_nc4_profile_matching_unmatched_owner_and_corrupt_dedup(tmp_path):
    import numpy as np
    import pandas as pd
    import xarray as xr

    from openbench.data.registry import scanner

    root = tmp_path / "Reference"
    grid = root / "Grid" / "LowRes"

    def write(rel_dir, filename, varname, freq="MS", year=2021):
        folder = grid / rel_dir
        folder.mkdir(parents=True, exist_ok=True)
        xr.Dataset(
            {varname: (("time", "lat", "lon"), np.ones((3, 2, 2)))},
            coords={"time": pd.date_range(f"{year}-01-01", periods=3, freq=freq), "lat": [0, 0.25], "lon": [0, 0.25]},
        ).to_netcdf(folder / filename)

    write("Bio/Leaf_Area_Index/Linetal2023", "lai_monmean_2006_0p25.nc4", "lai", year=2006)
    write("Water/Evapotranspiration/FLUXCOM-X-BASE", "ET_2021_025_monthly.nc4", "ET", year=2021)
    write("Bio/Ecosystem_Respiration/LGS_Reco", "LGS_Reco_1984.nc", "Reco", freq="D", year=1984)
    skips: list[scanner.ScanSkip] = []
    groups = scanner.scan_reference_directory(root, max_workers=1, on_skip=skips.append)
    assert {g.base_name for g in groups} == {"Linetal2023_Monthly", "FLUXCOM-X-BASE_0p25_Monthly"}
    assert any(s.reason == "unmatched_profile_files" and "LGS_Reco" in s.path for s in skips)

    bad_root = tmp_path / "BadRef"
    bad_dir = bad_root / "Grid/LowRes/Anth/Urban/MODIS_LST"
    bad_dir.mkdir(parents=True)
    (bad_dir / "MODIS_LST_2003-2020.nc").write_bytes(b"corrupt netcdf")
    bad_skips: list[scanner.ScanSkip] = []
    assert scanner.scan_reference_directory(bad_root, max_workers=1, on_skip=bad_skips.append) == []
    assert len(bad_skips) == 1
    assert bad_skips[0].reason == "inspection_failed"
    assert "MODIS_LST_2003-2020.nc" in bad_skips[0].hint


@pytest.mark.parametrize("case", ["standalone", "standalone_nc4", "both", "combined", "saved_root"])
def test_modis_night_default_registration_matches_actual_file(tmp_path, monkeypatch, case):
    import numpy as np
    import pandas as pd
    import xarray as xr

    from openbench.data.file_lookup import single_file_paths
    from openbench.data.registry import scanner

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    registry_manager.clear_registry_cache()

    root = tmp_path / "root"
    if case == "saved_root":
        from openbench.config.user_settings import remember_reference_root

        monkeypatch.delenv("OPENBENCH_REF_ROOT", raising=False)
        root.mkdir()
        remember_reference_root(root)
        monkeypatch.chdir(tmp_path)
        root = Path("root")
        try:
            Path("relative-link").symlink_to(root, target_is_directory=True)
            root = Path("relative-link")
        except OSError:
            pass  # Windows may require elevated privileges to create a symlink.
    else:
        monkeypatch.setenv("OPENBENCH_REF_ROOT", str(root))
    folder = root / "Grid/LowRes/Anth/Urban/MODIS_LST"
    folder.mkdir(parents=True)
    da = xr.DataArray(
        np.ones((3, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2003-01-01", periods=3, freq="MS"), "lat": [0.0, 0.5], "lon": [0.0, 0.5]},
    )
    if case in ("standalone", "standalone_nc4", "both", "saved_root"):
        ext = ".nc4" if case == "standalone_nc4" else ".nc"
        da.rename("LST_N").to_netcdf(folder / f"MODIS_LST_Nit_2003-2020_monmean{ext}")
    if case == "combined":
        xr.Dataset({"LST_D": da, "LST_N": da}).to_netcdf(folder / "MODIS_LST_2003-2020.nc")
    if case == "both":
        da.rename("LST_D").to_netcdf(folder / "MODIS_LST_2003-2020.nc")

    groups = scanner.scan_reference_directory(root, max_workers=1)
    night = next(g.variants["LowRes"] for g in groups if g.base_name == "MODIS_LST_Night")
    scanner.register_scanned_datasets_batch([night])
    ref = registry_manager.RegistryManager().get_reference("MODIS_LST_Night_LowRes")
    assert ref is not None
    var = ref.variables["Urban_Surface_Temperature"]
    matches = single_file_paths(str(Path(ref.root_dir) / var.sub_dir), var.prefix, var.suffix or "")
    present = [p for p in matches if var.varname in xr.load_dataset(p).data_vars]
    assert present and all(Path(p).samefile(present[0]) for p in present)


@pytest.mark.parametrize("bad_year", [None, 2020, 2021])
def test_fluxcom_requires_field_in_each_opened_sample(tmp_path, monkeypatch, bad_year):
    import netCDF4

    from openbench.data.registry import scanner

    folder = tmp_path / "Grid/LowRes/Water/Evapotranspiration/FLUXCOM-X-BASE"
    folder.mkdir(parents=True)
    for year in (2020, 2021):
        with netCDF4.Dataset(folder / f"ET_{year}_025_monthly.nc", "w") as ds:
            ds.createDimension("lat", 2)
            ds.createDimension("lon", 2)
            ds.createVariable("GPP" if year == bad_year else "ET", "f4", ("lat", "lon"))

    opened = []
    original = scanner.open_nc_header

    def counted(opener, path, *args, **kwargs):
        opened.append(Path(path).name)
        return original(opener, path, *args, **kwargs)

    monkeypatch.setattr(scanner, "open_nc_header", counted)
    skips: list[scanner.ScanSkip] = []
    groups = scanner.scan_reference_directory(tmp_path, max_workers=1, on_skip=skips.append)
    assert opened == ["ET_2020_025_monthly.nc", "ET_2021_025_monthly.nc"]
    if bad_year is None:
        assert [g.base_name for g in groups] == ["FLUXCOM-X-BASE_0p25_Monthly"]
        assert not skips
    else:
        assert not groups
        assert len(skips) == 1 and skips[0].reason == "missing_grid_variable"
        assert f"ET_{bad_year}_025_monthly.nc" in skips[0].hint


def test_fluxcom_full_audit_finds_missing_fields_between_scan_samples(tmp_path, monkeypatch):
    from dataclasses import replace
    from unittest.mock import patch

    import netCDF4

    from openbench.cli._ref_audit import _audit_variable
    from openbench.data.registry import scanner

    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    item = "Gross_Primary_Productivity"
    folder = tmp_path / "Grid/LowRes/Bio" / item / "FLUXCOM-X-BASE"
    folder.mkdir(parents=True)
    for year in range(2001, 2011):
        with netCDF4.Dataset(folder / f"GPP_{year}_050_monthly.nc", "w") as ds:
            for dim in ("lat", "lon"):
                ds.createDimension(dim, 2)
                ds.createVariable(dim, "f4", dim)[:] = [0, 0.5]
            ds.createVariable("ET" if year in (2002, 2005) else "GPP", "f4", ("lat", "lon"))[:] = 1

    with patch.object(scanner, "open_nc_header", wraps=scanner.open_nc_header) as opened:
        groups = scanner.scan_reference_directory(tmp_path, max_workers=1)
    assert [Path(call.args[1]).name for call in opened.call_args_list] == [
        f"GPP_{year}_050_monthly.nc" for year in (2001, 2006, 2010)
    ]
    assert [g.base_name for g in groups] == ["FLUXCOM-X-BASE"]
    ref = _catalog_reference(tmp_path / "user", "FLUXCOM-X-BASE_LowRes")
    rows = list(_audit_variable(replace(ref, years=[2001, 2010]), item, year=None))
    assert len(rows) == 10
    assert [Path(row["path"]).name for row in rows if "error" in row] == [
        "GPP_2002_050_monthly.nc",
        "GPP_2005_050_monthly.nc",
    ]
    assert all("missing field" in row["error"] for row in rows if "error" in row)


def test_modis_corrupt_second_candidate_and_fluxcom_header_check(tmp_path):
    import numpy as np
    import pandas as pd
    import xarray as xr

    from openbench.data.registry import scanner

    modis_root = tmp_path / "modis"
    modis_dir = modis_root / "Grid/LowRes/Anth/Urban/MODIS_LST"
    modis_dir.mkdir(parents=True)
    xr.DataArray(
        np.ones((3, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2003-01-01", periods=3, freq="MS"), "lat": [0.0, 0.5], "lon": [0.0, 0.5]},
        name="LST_D",
    ).to_netcdf(modis_dir / "MODIS_LST_2003-2020.nc")
    (modis_dir / "MODIS_LST_Nit_2003-2020_monmean.nc").write_bytes(b"truncated")
    skips: list[scanner.ScanSkip] = []
    scanner.scan_reference_directory(modis_root, max_workers=1, on_skip=skips.append)
    assert any(s.reason == "inspection_failed" and "MODIS_LST_Nit_2003-2020_monmean.nc" in s.hint for s in skips)

    flux_root = tmp_path / "flux"
    et_dir = flux_root / "Grid/LowRes/Water/Evapotranspiration/FLUXCOM-X-BASE"
    et_dir.mkdir(parents=True)
    xr.DataArray(
        np.ones((3, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2021-01-01", periods=3, freq="MS"), "lat": [0.0, 0.25], "lon": [0.0, 0.25]},
        name="GPP",
    ).to_netcdf(et_dir / "GPP_2021_025_monthly.nc")
    flux_skips: list[scanner.ScanSkip] = []
    assert scanner.scan_reference_directory(flux_root, max_workers=1, on_skip=flux_skips.append) == []
    assert flux_skips


@pytest.mark.parametrize("logical,native", [("Inundation_Area", "fldare"), ("Inundation_Fraction", "fldfrc")])
def test_giems_version_label_is_not_the_scientific_year(logical, native, tmp_path):
    from openbench.data.file_lookup import year_matches

    mapping = _catalog_reference(tmp_path / "user", "GIEMS_v2_LowRes").variables[logical]
    expected = {}
    for year in range(1992, 2016):
        path = tmp_path / f"GIEMS_v2_2020_{native}_15min_{year}.nc"
        path.touch()
        expected[year] = [str(path)]
    assert mapping.prefix == f"GIEMS_v2_2020_{native}_15min_"
    assert (mapping.suffix or "") == ""
    assert year_matches(str(tmp_path), mapping.prefix, mapping.suffix or "", range(1992, 2016)) == expected


@pytest.mark.parametrize(
    "resolution,variable,years",
    [
        ("LowRes", "Latent_Heat", [1980, 2022]),
        ("LowRes", "Net_Radiation", [1970, 2020]),
        ("LowRes", "Sensible_Heat", [1970, 2020]),
        ("LowRes", "Surface_Albedo", [1979, 2020]),
        ("LowRes", "Surface_Net_LW_Radiation", [1970, 2020]),
        ("LowRes", "Surface_Net_SW_Radiation", [1970, 2020]),
        ("LowRes", "Surface_Upward_LW_Radiation", [1979, 2020]),
        ("LowRes", "Surface_Upward_SW_Radiation", [1979, 2020]),
        ("LowRes", "Surface_Specific_Humidity", [1980, 2022]),
        ("MidRes", "Latent_Heat", [1970, 2022]),
        ("MidRes", "Net_Radiation", [1970, 2020]),
        ("MidRes", "Sensible_Heat", [1970, 2020]),
        ("MidRes", "Surface_Albedo", [1979, 2020]),
        ("MidRes", "Surface_Net_LW_Radiation", [1970, 2020]),
        ("MidRes", "Surface_Net_SW_Radiation", [1970, 2020]),
        ("MidRes", "Surface_Upward_LW_Radiation", [1979, 2020]),
        ("MidRes", "Surface_Upward_SW_Radiation", [1979, 2020]),
        ("MidRes", "Surface_Downward_LW_Radiation", [1950, 2022]),
        ("MidRes", "Surface_Downward_SW_Radiation", [1950, 2022]),
    ],
)
def test_era5land_variable_periods_preserve_actual_coverage(resolution, variable, years, tmp_path):
    from openbench.data.registry.schema import reference_years

    name = f"ERA5LAND_{resolution}"
    raw = _catalog()[name]
    assert raw["years"] == [1950, 2022]
    assert raw["variables"][variable].get("years", raw["years"]) == years
    ref = _catalog_reference(tmp_path / "user", name)
    assert reference_years(ref, ref.variables[variable]) == years


def test_retired_globsnow_backup_is_not_advertised(tmp_path):
    registry = registry_manager.RegistryManager(user_dir=tmp_path / "user")
    assert registry.get_reference("globsnow_v3-bk_MidRes") is None
    daily = registry.get_reference("globsnow_v3_MidRes")
    assert daily is not None
    assert (daily.tim_res, daily.data_groupby, daily.years) == ("Day", "Year", [1979, 2018])
    assert "seasonal gaps and early alternate-day sampling" in daily.description
    assert registry.get_reference("globsnow_v3_LowRes") is not None


@pytest.mark.parametrize("resolution,grouping", [("LowRes", "Single"), ("MidRes", "Year")])
def test_globsnow_scan_keeps_resolution_specific_file_grouping(tmp_path, resolution, grouping):
    from openbench.data.registry import scanner

    reference = _catalog_reference(tmp_path / "user", f"globsnow_v3_{resolution}")
    var = "Snow_Water_Equivalent"
    scanned = scanner.ScannedDataset(
        name="globsnow_v3",
        resolution=resolution,
        category="Water",
        data_type="grid",
        root_dir=str(tmp_path),
        variables={var: reference.variables[var].sub_dir},
        detected_data_groupby=grouping,
    )
    catalog: dict[str, dict] = {}
    scanner._register_to_dict(scanned, catalog)
    assert catalog[reference.name]["data_groupby"] == reference.data_groupby == grouping
    assert catalog[reference.name]["tim_res"] == reference.tim_res


def test_gcos_midres_binds_the_netcdf_field_name(tmp_path):
    from openbench.data.registry import scanner

    reference = _catalog_reference(tmp_path, "GCOS_MidRes")
    mapping = reference.variables["Lake_Surface_Water_Temperature"]
    profile = scanner.get_reference_profile(reference.name)
    assert profile is not None
    assert mapping.varname == profile["variables"]["Lake_Surface_Water_Temperature"]["varname"]
    assert mapping.varname == "lake_surface_water_temperature"
    assert profile["tim_res"] == reference.tim_res == "Day"


@pytest.mark.parametrize(
    "name,grid",
    [
        ("CERES_EBAF_Ed4.2_LowRes", 1.0),
        ("CLARA_3_LowRes", 0.25),
        ("ET_Xu_etal_2025_LowRes", 0.25),
        ("GCOS_LowRes", 0.25),
        ("GIMMS_LAI4g_LowRes", 0.25),
        ("GLASS_LowRes", 0.25),
        ("GLDAS-2.2_LowRes", 0.25),
        ("GLEAM_v4.2a_LowRes", 0.25),
        ("GRADES_LowRes", 0.25),
        ("GRFR_LowRes", 0.25),
        ("HOMTS_LowRes", 0.25),
        ("IMERG_v7_LowRes", 0.25),
        ("Linetal2023_LowRes", 0.25),
        ("MSWEP_V280_LowRes", 0.25),
        ("MSWX_LowRes", 0.25),
        ("SMAP_L4_LowRes", 0.25),
        ("SWAMPS_v3.2_LowRes", 0.25),
        ("Transpiration_Li_etal2024_LowRes", 0.25),
        ("globsnow_v3_LowRes", 0.25),
    ],
)
def test_lowres_references_use_their_measured_grid(name, grid, tmp_path):
    reference = _catalog_reference(tmp_path, name)
    assert reference.grid_res == grid


def test_mcd43a3_uses_representative_year_for_monthly_climatology(tmp_path):
    reference = _catalog_reference(tmp_path, "MCD43A3_LowRes")
    assert "2001–2020" in reference.description
    assert reference.years == [2010, 2010]
    assert reference.tim_res == "Month"
    assert reference.grid_res == 0.5
    assert reference.variables["Urban_Albedo"].prefix == "Urban_MCD43A3_2010_settime"


def test_gimms_lai4g_preserves_already_scaled_leaf_area(tmp_path):
    from openbench.data.unit import UnitProcessing

    reference = _catalog_reference(tmp_path, "GIMMS_LAI4g_LowRes")
    unit = reference.variables["Leaf_Area_Index"].varunit
    assert unit == "m2 m-2"
    assert UnitProcessing.convert_unit(3.5, unit) == (3.5, "unitless")


def test_mod10cm_catalog_converts_snow_cover_percentage_to_fraction(tmp_path):
    from openbench.config.loader import load_zenodo_catalog
    from openbench.data.unit import UnitProcessing

    reference = _catalog_reference(tmp_path, "MODIS_MOD10CM_LowRes")
    profile = _catalog("reference_profiles.yaml")["MODIS_MOD10CM"]
    assert reference.years == profile["years"] == [2001, 2024]
    assert reference.variables["Snow_Cover_Extent"].prefix == "MOD10CM_merged_0p25d"
    binding = load_zenodo_catalog()[reference.name].variables["Snow_Cover_Extent"]
    assert binding["concept_doi"] == "10.5281/zenodo.25643907"
    unit = reference.variables["Snow_Cover_Extent"].varunit
    assert UnitProcessing.convert_unit(25.0, unit) == (0.25, "unitless")


def test_gpcp_keeps_all_twelve_months_and_scans_the_same_layout(tmp_path):
    from openbench.data.file_lookup import year_file_paths

    mapping = _catalog_reference(tmp_path / "registry", "GPCPv3.2_LowRes").variables["Precipitation"]
    profile = _catalog("reference_profiles.yaml")["GPCPv3.2"]["variables"]["Precipitation"]
    assert (profile["prefix"], profile["suffix"]) == (mapping.prefix, mapping.suffix)
    filenames = [f"GPCPMON_L3_2000{month:02d}_V3.2.nc" for month in range(1, 13)]
    for filename in [*filenames, "GPCPMON_L3_200101_V3.2.nc", "GPCPMON_L3_200002_V3.3.nc"]:
        (tmp_path / filename).touch()
    found = year_file_paths(str(tmp_path), mapping.prefix, 2000, mapping.suffix)
    assert sorted(Path(path).name for path in found) == filenames


def test_swamps_advertises_daily_coverage_only_for_daily_records(tmp_path):
    registry = registry_manager.RegistryManager(user_dir=tmp_path)
    monthly = registry.get_reference("SWAMPS_v3.2_LowRes")
    daily = registry.get_reference("SWAMPS_v3.2_MidRes")
    assert monthly is not None and daily is not None
    assert (monthly.tim_res, monthly.years) == ("Month", [1992, 2020])
    assert (daily.tim_res, daily.years, daily.time_position) == ("Day", [2000, 2020], "start")


def test_swamps_scan_excludes_ancillary_water_mask(tmp_path):
    from openbench.data.registry import scanner

    folder = tmp_path / "Grid/MidRes/Water/Inundation_Fraction/SWAMPS_v3.2"
    (folder / "ancil").mkdir(parents=True)
    (folder / "ancil/PERMANENT_WATER_FRACTIONS_EASE25KM.nc").touch()
    assert scanner.scan_reference_directory(tmp_path, max_workers=1) == []
    (folder / "SWAMPS_v3.2_regridded_0.25deg_zip1.nc").touch()
    (group,) = scanner.scan_reference_directory(tmp_path, max_workers=1)
    daily = group.variants["MidRes"]
    assert daily.registry_name == "SWAMPS_v3.2_MidRes"
    assert daily.file_count == 1
    assert daily.variables == {"Inundation_Fraction": "Water/Inundation_Fraction/SWAMPS_v3.2"}


def test_lgs_reco_catalog_distinguishes_the_two_observed_longitude_grids(tmp_path):
    from openbench.config.resolver import _strict_provenance_errors

    registry = registry_manager.RegistryManager(user_dir=tmp_path)
    catalog = _catalog()
    for name, convention in [("LGS_Reco_LowRes", "−180–180°"), ("LGS_Reco_MidRes", "0–360°")]:
        reference = registry.get_reference(name)
        assert reference is not None
        assert convention in reference.description
        assert (reference.grid_res, reference.tim_res) == (0.25, "Day")
        assert _strict_provenance_errors(name, catalog[name]["_provenance"]) == []


@pytest.mark.parametrize(
    ("name", "cache_prefix", "other_prefix"),
    [
        ("CARE_LowRes", "CARE_LWDR_zenodo_lowres_", "CARE_LWDR_zenodo_"),
        ("CARE_MidRes", "CARE_LWDR_zenodo_", "CARE_LWDR_zenodo_lowres_"),
    ],
)
def test_care_reference_accepts_monthly_files_and_own_annual_cache(name, cache_prefix, other_prefix, tmp_path):
    from openbench.config.zenodo import _annual_cache_prefix, _local_annual_inputs
    from openbench.data.file_lookup import select_data_files

    reference = _catalog_reference(tmp_path, name)
    binding = reference.variables["Surface_Downward_LW_Radiation"]
    assert (reference.grid_res, reference.tim_res, reference.data_groupby) == (0.25, "Hour", "Month")
    native = [tmp_path / f"CARE_LWDR_2000{month:02d}.nc" for month in range(1, 13)]
    for path in native:
        path.touch()
    assert _annual_cache_prefix(binding, {"annual_cache": True}) == cache_prefix
    assert _local_annual_inputs(str(tmp_path), binding, [2000], cache_prefix, "month") == {
        2000: [str(path) for path in native],
    }
    native[-1].unlink()
    (tmp_path / f"{other_prefix}2000.nc").touch()
    assert _local_annual_inputs(str(tmp_path), binding, [2000], cache_prefix, "month") == {2000: []}

    archive = tmp_path / f"{cache_prefix}2000.nc"
    archive.touch()
    selected, computed = select_data_files(
        str(tmp_path),
        binding.prefix,
        binding.suffix or "",
        2000,
        prefix_fallback=binding.prefix_fallback,
        candidate_varnames=[binding.varname],
    )
    assert selected == [str(archive)] and not computed


def test_rnxu_native_reference_reuses_daily_files_or_annual_cache(tmp_path):
    from datetime import date, timedelta

    from openbench.config.zenodo import _annual_cache_prefix, _local_annual_inputs
    from openbench.data.file_lookup import select_data_files

    reference = _catalog_reference(tmp_path, "Rn-Xu2022_HigRes")
    binding = reference.variables["Net_Radiation"]
    assert (reference.grid_res, reference.tim_res, reference.data_groupby) == (0.05, "Day", "Day")
    cache_prefix = _annual_cache_prefix(binding, {"annual_cache": True})
    assert cache_prefix == "AVHRR_Rn_zenodo_"

    days = [date(2000, 1, 1) + timedelta(days=index) for index in range(366)]
    native = [tmp_path / f"AVHRR_Rn_{day:%Y%m%d}.nc" for day in days]
    for path in native:
        path.touch()
    assert _local_annual_inputs(str(tmp_path), binding, [2000], cache_prefix, "day") == {
        2000: [str(path) for path in native],
    }
    (tmp_path / "AVHRR_Rn_20000229.nc").unlink()
    assert _local_annual_inputs(str(tmp_path), binding, [2000], cache_prefix, "day") == {2000: []}

    archive = tmp_path / f"{cache_prefix}2000.nc"
    archive.touch()
    assert _local_annual_inputs(str(tmp_path), binding, [2000], cache_prefix, "day") == {
        2000: [str(archive)],
    }
    selected, computed = select_data_files(
        str(tmp_path),
        binding.prefix,
        binding.suffix or "",
        2000,
        prefix_fallback=binding.prefix_fallback,
        candidate_varnames=[binding.varname],
    )
    assert selected == [str(archive)] and not computed


def test_imerg_reference_finds_all_monthly_files(tmp_path):
    from openbench.data.file_lookup import year_file_paths

    registry = registry_manager.RegistryManager(user_dir=tmp_path)
    ref = registry.get_reference("IMERG_v7_LowRes")
    assert ref is not None
    mapping = ref.variables["Precipitation"]
    paths = [tmp_path / f"IMERG_daily_2000_{month:02d}.nc" for month in range(1, 13)]
    for path in paths:
        path.touch()
    assert ref.data_groupby == "Month"
    assert year_file_paths(str(tmp_path), mapping.prefix, 2000, mapping.suffix or "") == [str(path) for path in paths]


def test_cru_precipitation_uses_processed_daily_rate(tmp_path):
    registry = registry_manager.RegistryManager(user_dir=tmp_path / "user")
    ref = registry.get_reference("CRU_TS_4.08_LowRes")
    assert ref is not None
    mapping = ref.variables["Precipitation"]
    assert mapping.sub_dir == "Water/Precipitation/CRU_TS_4.08"
    assert mapping.prefix == "pre"
    assert mapping.suffix in (None, "")
    assert mapping.varname == "pre"
    assert mapping.varunit == "mm day-1"
    assert mapping.years == [1901, 2023]


def test_era5land_lowres_wind_uses_half_degree_monthly_product(tmp_path):
    from openbench.data.registry.schema import reference_grid_res, reference_years

    ref = _catalog_reference(tmp_path / "user", "ERA5LAND_LowRes")
    mapping = ref.variables["Surface_Wind_Speed"]
    assert ref.grid_res == 0.25
    assert reference_grid_res(ref, mapping) == 0.5
    assert mapping.sub_dir == "Meteo/Surface_Wind_Speed/ERA5LAND"
    assert mapping.prefix == "ERA5LAND_"
    assert mapping.suffix == "_ws_monmean_0p5"
    assert mapping.varname == "ws"
    assert mapping.varunit == "m s-1"
    assert reference_years(ref, mapping) == [1950, 2022]


def test_era5land_midres_et_is_already_processed(tmp_path):
    from openbench.data.registry.schema import reference_years

    ref = _catalog_reference(tmp_path / "user", "ERA5LAND_MidRes")
    mapping = ref.variables["Evapotranspiration"]
    assert mapping.sub_dir == "Water/Evapotranspiration/ERA5LAND"
    assert mapping.prefix == "ERA5LAND_"
    assert mapping.suffix == "_ET_1D_0p25"
    assert mapping.varname == "ET"
    assert mapping.varunit == "mm day-1"
    assert not mapping.compute
    assert reference_years(ref, mapping) == [1970, 2022]


def test_zenodo_runoff_uses_original_values_and_chronological_volumes(tmp_path):
    from openbench.config import load_config

    single_volumes = {
        "GRADES_LowRes": "10.5281/zenodo.25175744",
        "GRADES_MidRes": "10.5281/zenodo.25175749",
        "GRFR_LowRes": "10.5281/zenodo.25175742",
        "GRFR_MidRes": "10.5281/zenodo.25175756",
    }
    config = {
        "project": {"name": "runoff", "years": [2000, 2000], "tim_res": "Month", "output_dir": str(tmp_path)},
        "evaluation": {"variables": ["Total_Runoff"]},
        "reference": {"zenodo": "auto", "Total_Runoff": [*single_volumes, "GRFR_HigRes"]},
        "simulation": {"example": {"model": "CoLM2024", "root_dir": str(tmp_path)}},
    }
    path = tmp_path / "runoff.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    catalog = load_config(path).reference.zenodo
    for dataset, doi in single_volumes.items():
        assert catalog[dataset].variables["Total_Runoff"] == {"concept_doi": doi, "annual_cache": True}
    assert catalog["GRFR_HigRes"].variables["Total_Runoff"]["concept_dois"] == [
        "10.5281/zenodo.25176735",
        "10.5281/zenodo.25177563",
        "10.5281/zenodo.25212816",
        "10.5281/zenodo.25215043",
    ]


@pytest.mark.parametrize(("family", "prefix"), [("GRADES", "runoff_"), ("GRFR", "RUNOFF_")])
def test_zenodo_runoff_keeps_daily_and_monthly_caches_separate(tmp_path, family, prefix):
    from openbench.config.zenodo import _annual_cache_prefix, _local_annual_inputs
    from openbench.data.file_lookup import select_data_files

    registry = registry_manager.RegistryManager(user_dir=tmp_path / "user")
    for frequency in ("monthly", "daily"):
        (tmp_path / f"{prefix}zenodo_{frequency}_2000.nc").touch()
    native = tmp_path / f"{prefix}2001.nc"
    native.touch()
    for resolution, frequency in (("LowRes", "monthly"), ("MidRes", "daily")):
        ref = registry.get_reference(f"{family}_{resolution}")
        assert ref is not None
        binding = ref.variables["Total_Runoff"]
        cache = _annual_cache_prefix(binding, {"annual_cache": True})
        assert cache == f"{prefix}zenodo_{frequency}_"
        archive = str(tmp_path / f"{cache}2000.nc")
        assert _local_annual_inputs(str(tmp_path), binding, [2000, 2001], cache, "year") == {
            2000: [archive],
            2001: [str(native)],
        }
        selected, _ = select_data_files(
            str(tmp_path), binding.prefix, binding.suffix or "", 2000, prefix_fallback=binding.prefix_fallback
        )
        assert selected == [archive]


def test_grfr_high_resolution_uses_existing_tenth_degree_daily_product(tmp_path):
    ref = _catalog_reference(tmp_path / "user", "GRFR_HigRes")
    mapping = ref.variables["Total_Runoff"]
    assert ref.grid_res == 0.1
    assert ref.tim_res == "Day"
    assert mapping.sub_dir == "Water/Total_Runoff/GRFR/0p1_daily"
    assert mapping.prefix == "RUNOFF_remap_"
    assert mapping.varname == "ro"
    assert mapping.varunit == "mm day-1"
    assert ref.years == [1979, 2019]


def test_gpcc_lowres_uses_native_half_degree_v2022_daily_rate(tmp_path):
    ref = _catalog_reference(tmp_path / "user", "GPCC_LowRes")
    mapping = ref.variables["Precipitation"]
    assert ref.grid_res == 0.5
    assert ref.tim_res == "Month"
    assert ref.data_groupby.lower() == "single"
    assert ref.years == [1891, 2020]
    assert mapping.sub_dir == "Water/Precipitation/GPCC"
    assert mapping.prefix == "precip.mon.total.0.5x0.5.v2022_mm_day"
    assert mapping.varname == "precip"
    assert mapping.varunit == "mm day-1"
    assert not mapping.compute


def test_rn_highres_uses_daily_mean_radiation_units(tmp_path):
    ref = _catalog_reference(tmp_path / "user", "Rn-Xu2022_HigRes")
    mapping = ref.variables["Net_Radiation"]
    assert ref.grid_res == 0.05
    assert ref.tim_res == "Day"
    assert mapping.varname == "Rn"
    assert mapping.varunit == "W m-2"
    assert mapping.sub_dir == "Heat/Net_Radiation/Rn-Xu2022/netcdf"
    assert not mapping.compute


@pytest.mark.parametrize("variable", ["Evapotranspiration", "Canopy_Transpiration"])
def test_fluxcom_x_base_lowres_water_uses_repaired_half_degree_files(variable, tmp_path):
    raw = _catalog()["FLUXCOM-X-BASE_LowRes"]
    assert raw["variables"][variable]["suffix"] == "_050_monthly"
    assert "grid_res" not in raw["variables"][variable]
    ref = _catalog_reference(tmp_path / "user", "FLUXCOM-X-BASE_LowRes")
    assert ref.grid_res == 0.5
    assert ref.variables[variable].suffix == "_050_monthly"


def test_giems_mc_components_and_non_rice_totals_have_distinct_files(tmp_path):
    from openbench.data.registry.scanner import get_reference_profile

    registry = registry_manager.RegistryManager(user_dir=tmp_path / "registry")
    source = registry.get_reference("GIEMS-MC_v1.1_LowRes")
    assert source is not None
    profile = get_reference_profile(source.name)
    assert profile is not None
    assert (source.tim_res, source.grid_res, source.years) == ("Month", 0.25, [1992, 2020])
    expected = {
        "Inundated_and_Saturated_Wetland_Fraction": "inund_sat_wetland_frac",
        "Wetland_Fraction": "fw",
        "Permanent_Water_Fraction": "permanent_water_fraction",
        "Rice_Area_Fraction": "rice_fraction",
        "Inundation_Fraction": "total_water_fraction",
        "Inundation_Area": "water_surface_area",
    }
    for key, field in expected.items():
        variable = source.variables[key]
        folder = "Anth" if key == "Rice_Area_Fraction" else "Water"
        assert variable.sub_dir == f"{folder}/{key}/GIEMS-MC_v1.1"
        assert variable.prefix == f"GIEMS-MC_v1.1_{field}"
        assert variable.varname == profile["variables"][key]["varname"] == field
        unit = "m2" if key == "Inundation_Area" else "fraction"
        assert variable.varunit == profile["variables"][key]["varunit"] == unit
    assert {r.name for r in registry.references_for_variable("Inundation_Area") if "giems" in r.name.lower()} == {
        source.name,
        "GIEMS_v2_LowRes",
    }


def test_giems_mc_aliases_resolve_locally_and_remotely(tmp_path, monkeypatch):
    from openbench.gui.remote_registry import RemoteRegistrySnapshot

    registry = registry_manager.RegistryManager(user_dir=tmp_path)
    source = registry.get_reference("GIEMS-MC_v1.1_LowRes")
    assert source is not None
    remote = RemoteRegistrySnapshot(None, (), {"references": [source.to_dict()]})
    monkeypatch.setattr(remote, "_ensure_current_target", lambda: None)
    for view in (registry, remote):
        for alias in ("GIEMS_MC", "giems_mc_lowres", "GIEMS-MC", "GIEMS-MC_LowRes"):
            resolved = view.get_reference(alias)
            assert resolved is not None and resolved.name == source.name
            assert [ref.name for ref in view.get_resolution_variants(alias).values()] == [source.name]


def test_explicit_giems_mc_registration_wins_over_alias(tmp_path):
    directory = tmp_path / "references"
    directory.mkdir()
    entry = {**_catalog()["GIEMS-MC_v1.1_LowRes"], "name": "GIEMS_MC_LowRes", "root_dir": str(tmp_path)}
    (directory / "custom.yaml").write_text(yaml.safe_dump(entry), encoding="utf-8")
    ref = _catalog_reference(tmp_path, "GIEMS_MC_LowRes")
    assert ref.root_dir == str(tmp_path)


@pytest.mark.parametrize("source_name", ["GIEMS-MC_v1.1_LowRes", "GIEMS_MC_LowRes"])
def test_giems_mc_zenodo_keeps_peat_inclusive_wetlands_on_the_existing_record(tmp_path, source_name):
    from openbench.config import ConfigError, load_config
    from openbench.config.resolver import resolve_all_references

    dataset = "GIEMS-MC_v1.1_LowRes"
    selection = ["Wetland_Fraction", "Inundation_Fraction", "Rice_Area_Fraction"]
    config = {
        "project": {"name": "giems", "years": [2001, 2001], "tim_res": "Month", "output_dir": str(tmp_path)},
        "evaluation": {"variables": selection},
        "reference": {"zenodo": "auto", **dict.fromkeys(selection, source_name)},
        "simulation": {"example": {"model": "CoLM2024", "root_dir": str(tmp_path)}},
    }
    path = tmp_path / "giems.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    cfg = load_config(path)
    registry = registry_manager.RegistryManager(user_dir=tmp_path)
    resolved = resolve_all_references(cfg, registry)
    assert [(r.resolved_name, r.status) for r in resolved] == [(dataset, "ok")] * len(selection)
    variables = cfg.reference.zenodo[dataset].variables
    assert variables["Wetland_Fraction"]["concept_doi"] == "10.5281/zenodo.24806923"
    for name in selection[1:]:
        assert variables[name]["concept_doi"] == "10.5281/zenodo.25173802"

    cfg.reference.sources["Inundation_Fraction"] = ["GIEMS_MC_LowRes", dataset]
    with pytest.raises(ConfigError, match="duplicate reference source"):
        resolve_all_references(cfg, registry)


def test_legacy_giems_mc_sparse_overlay_migrates_without_breaking_registry(tmp_path, monkeypatch):
    from openbench.data.registry.overlay_audit import _sparse_delta

    legacy_base = registry_manager._RETIRED_REFERENCE_BASES["giems_mc_lowres"]
    custom_root = str(tmp_path / "legacy_giems")
    delta = _sparse_delta(legacy_base, {**legacy_base, "root_dir": custom_root}, name="GIEMS_MC_LowRes")
    assert delta == {"root_dir": custom_root}

    openbench_home = tmp_path / "ob_home"
    refs_dir = openbench_home / ".openbench" / "references"
    refs_dir.mkdir(parents=True)
    (refs_dir / "reference_catalog.yaml").write_text(yaml.safe_dump({"GIEMS_MC_LowRes": delta}), encoding="utf-8")
    monkeypatch.setenv("OPENBENCH_HOME", str(openbench_home))
    registry_manager.clear_registry_cache()
    try:
        reg = registry_manager.get_registry()
        assert reg.get_reference("ERA5LAND_LowRes") is not None
        migrated = reg.get_reference("GIEMS_MC_LowRes")
        assert migrated is not None and migrated.root_dir == custom_root
        assert migrated.variables["Inundation_Area"].prefix == "GIEMS-MC_water_area_map_setrange"
    finally:
        registry_manager.clear_registry_cache()


def test_explicit_giems_mc_lowres_wins_for_base_name_locally_and_remotely(tmp_path, monkeypatch):
    from openbench.gui.remote_registry import RemoteRegistrySnapshot

    legacy_base = registry_manager._RETIRED_REFERENCE_BASES["giems_mc_lowres"]
    entry = {**legacy_base, "root_dir": str(tmp_path / "legacy_giems")}
    refs_dir = tmp_path / "references"
    refs_dir.mkdir()
    (refs_dir / "custom.yaml").write_text(yaml.safe_dump(entry), encoding="utf-8")

    local = registry_manager.RegistryManager(user_dir=tmp_path)
    explicit = local.get_reference("GIEMS_MC_LowRes")
    v11 = local.get_reference("GIEMS-MC_v1.1_LowRes")
    assert explicit is not None and v11 is not None
    remote = RemoteRegistrySnapshot(None, (), {"references": [explicit.to_dict(), v11.to_dict()]})
    monkeypatch.setattr(remote, "_ensure_current_target", lambda: None)

    for view in (local, remote):
        auto = view.get_reference("GIEMS_MC", "Month", 0.25, var_name="Inundation_Area")
        assert auto is not None
        assert (auto.name, auto.variables["Inundation_Area"].prefix) == (
            explicit.name,
            explicit.variables["Inundation_Area"].prefix,
        )


def test_ref_register_legacy_giems_preserves_v11(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from openbench.cli.main import cli

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENBENCH_REF_ROOT", raising=False)
    registry_manager.clear_registry_cache()
    try:
        path = registry_manager.get_writable_reference_catalog_path()
        legacy_root = tmp_path / "legacy_giems"
        legacy_root.mkdir()
        before = registry_manager.get_registry().get_reference("GIEMS-MC_v1.1_LowRes")
        assert before is not None
        res = CliRunner().invoke(
            cli,
            [
                "ref",
                "register",
                "GIEMS_MC_LowRes",
                "--root-dir",
                str(legacy_root),
                "--data-type",
                "grid",
                "--tim-res",
                "Month",
                "-v",
                "Inundation_Area:water_surface_area:m2:GIEMS-MC_water_area_map_setrange",
            ],
        )
        assert res.exit_code == 0, res.output
        registry_manager.clear_registry_cache()
        after = registry_manager.get_registry().get_reference("GIEMS-MC_v1.1_LowRes")
        assert after is not None
        keys = list(yaml.safe_load(path.read_text(encoding="utf-8")))
        assert "GIEMS_MC_LowRes" in keys and "GIEMS-MC_v1.1_LowRes" not in keys
        assert after.root_dir == before.root_dir
    finally:
        registry_manager.clear_registry_cache()


def test_migrated_giems_save_and_explicit_delete_tombstone(tmp_path, monkeypatch):
    from dataclasses import replace

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENBENCH_REF_ROOT", raising=False)
    registry_manager.clear_registry_cache()
    try:
        path = registry_manager.get_writable_reference_catalog_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump({"GIEMS_MC_LowRes": {"root_dir": str(tmp_path / "prev")}}), encoding="utf-8")
        reg = registry_manager.get_registry()
        ds = reg.get_reference("GIEMS_MC_LowRes")
        assert ds is not None
        edited = replace(ds, root_dir=str(tmp_path / "updated"))
        reg.save_reference("GIEMS_MC_LowRes", edited)
        registry_manager.clear_registry_cache()
        saved = registry_manager.get_registry().get_reference("GIEMS_MC_LowRes")
        assert saved is not None
        assert saved.root_dir == str(tmp_path / "updated") and saved.variables == ds.variables

        reg2 = registry_manager.get_registry()
        reg2.delete_reference("GIEMS_MC_LowRes")
        registry_manager.clear_registry_cache()
        reg3 = registry_manager.get_registry()
        assert reg3.get_reference("GIEMS-MC_v1.1_LowRes") is not None
        assert reg3.get_reference("GIEMS_MC_LowRes") is None
    finally:
        registry_manager.clear_registry_cache()
