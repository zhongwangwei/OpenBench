"""Urban-PLUMBER ships one indexed station file per UTC cadence."""

from pathlib import Path

import pandas as pd
import pytest
import xarray as xr
import yaml

from openbench.data.registry import manager, scanner
from openbench.data.registry.station_names import URBAN_PRODUCTS
from openbench.data.unit import UnitProcessing


@pytest.mark.parametrize(
    "label,step,frequency,position,first_year",
    [
        ("30min", "30min", "30min", "center", 2003),
        ("Hourly", "Hour", "h", "center", 2002),
        ("Daily", "Day", "D", "start", 2002),
    ],
)
def test_urban_plumber_merged_scan(tmp_path, monkeypatch, label, step, frequency, position, first_year):
    root = tmp_path / "Reference"
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(root))
    folder = root / "Station/Anth/Urban/UrbanFlux" / label.lower()
    folder.mkdir(parents=True)
    name = f"Urban-PLUMBER_{label}"
    registry = manager.RegistryManager(user_dir=tmp_path / "user")
    ref = registry.get_reference(name)
    assert ref is not None
    assert Path(ref.root_dir) == folder
    assert (ref.tim_res, ref.time_position, ref.years) == (step, position, [first_year, 2020])
    assert len(ref.variables) == (12 if label == "30min" else 13)
    assert ("Snowfall" in ref.variables) == (label != "30min")
    rain = ref.variables["Precipitation"]
    assert rain.varname == "Precip"
    assert UnitProcessing.convert_unit(1 / 86400, rain.varunit) == (1.0, "mm day-1")
    assert ref.variables["Latent_Heat"].varname == ref.variables["Urban_Latent_Heat_Flux"].varname == "LE"
    assert all(v.prefix == name for v in ref.variables.values())
    assert (
        registry.get_reference(f"UrbanFlux_{label}").variables["Sensible_Heat"].prefix == f"OpenBench_UrbanFlux_{label}"
    )

    # A new composite can coexist with both older formats and its informational CSV.
    times = pd.date_range("2011-01-01", periods=2, freq=frequency)
    if position == "center":
        times += (times[1] - times[0]) / 2
    ds = xr.Dataset(
        {v: (("station", "time"), [[1.0, 2.0]]) for v in ("H", "LE", "Snowf")},
        coords={
            "station_id": ("station", ["AU-Preston"]),
            "lat": ("station", [-37.7]),
            "lon": ("station", [145.0]),
            "time": times,
        },
    )
    ds.to_netcdf(folder / f"OpenBench_UrbanFlux_{label}.nc")
    ds.to_netcdf(folder / f"OpenBench_Sensible_Heat_{label}_full.nc")
    (folder / f"{name}.csv").write_text("ID,DIR\nAU-Preston,unrelated.nc\n")
    (folder / f"{name}.nc4").write_bytes(b"not the product")
    old = f"UrbanFlux_{label}"
    sensible = next(n for n in URBAN_PRODUCTS[name] if "Sensible_Heat" in n)
    assert {g.base_name for g in scanner.scan_reference_directory(root)} == {old, sensible}
    ds.to_netcdf(folder / f"{name}.nc")
    groups = scanner.scan_reference_directory(root)
    assert [g.base_name for g in groups] == [name]
    scanned = groups[0].variants["Station"]
    assert scanned.file_count == 1
    expected = {"Sensible_Heat", "Latent_Heat", "Urban_Latent_Heat_Flux"}
    if label != "30min":
        expected.add("Snowfall")
    assert scanned.variables.keys() == expected
    catalog = tmp_path / "scan.yaml"
    scanner.register_scanned_dataset(scanned, catalog_path=catalog)
    registered = manager._build_reference(yaml.safe_load(catalog.read_text())[name])
    assert not registered.fulllist
    assert (registered.tim_res, registered.time_position, registered.years) == (step, position, [first_year, 2020])
    assert registered.variables.keys() == expected
    for variable in expected:
        mapping = registered.variables[variable]
        assert mapping.prefix == name and not mapping.fulllist
        assert mapping.varname == ref.variables[variable].varname


def test_urban_plumber_scan_preserves_other_files_and_uncovered_fields(tmp_path, monkeypatch):
    folder = tmp_path / "Station/Anth/Urban/UrbanFlux/daily"
    folder.mkdir(parents=True)
    ds = xr.Dataset(
        {"H": (("station", "time"), [[1.0, 2.0]])},
        coords={
            "station_id": ("station", ["AU-Preston"]),
            "lat": ("station", [-37.7]),
            "lon": ("station", [145.0]),
            "time": pd.date_range("2011-01-01", periods=2),
        },
    )
    ds.to_netcdf(folder / "OpenBench_UrbanFlux_Daily.nc")
    ds.rename(H="Precipitation").to_netcdf(folder / "OpenBench_Precipitation_Daily_full.nc")
    ds.to_netcdf(folder / "custom.nc")
    profile = scanner.get_reference_profile("OpenBench_Sensible_Heat_Daily")
    monkeypatch.setitem(
        scanner._load_reference_profiles(),
        "OpenBench_Sensible_Heat_Daily",
        {**profile, "scan": {**profile["scan"], "file_glob": "custom.nc"}},
    )
    name = "Urban-PLUMBER_Daily"
    new = folder / f"{name}.nc"
    new.write_bytes(b"broken")
    others = {"OpenBench_Sensible_Heat_Daily", "OpenBench_Precipitation_Daily", name}
    assert {g.base_name for g in scanner.scan_reference_directory(tmp_path)} == others | {"UrbanFlux_Daily"}
    ds.rename(H="unrelated").to_netcdf(new)
    assert {g.base_name for g in scanner.scan_reference_directory(tmp_path)} == others | {"UrbanFlux_Daily"}
    ds.to_netcdf(new)
    assert {g.base_name for g in scanner.scan_reference_directory(tmp_path)} == others
