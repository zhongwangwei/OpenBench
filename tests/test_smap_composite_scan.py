"""SMAP composite registration must preserve the multi-field native layout."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from openbench.data.path_guidance import reference_availability
from openbench.data.registry import manager, scanner


@pytest.mark.parametrize("standalone", [False, True])
@pytest.mark.parametrize(
    "name,cached",
    [
        ("SMAP_L4_0p25_MidRes", False),
        ("SMAP_L4_0p25_MidRes", True),
        ("SMAP_L4_V8_0p25_MidRes", False),
        ("SMAP_L4_V8_0p1_HigRes", False),
    ],
)
def test_smap_composite_registration(tmp_path, monkeypatch, standalone, name, cached):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    ref = manager.RegistryManager().get_reference(name)
    root = Path(ref.root_dir)
    root.mkdir(parents=True)
    fields = ["baseflow_flux"] if cached else ["baseflow_flux", "snow_depth", "overland_runoff_flux"]
    sample = xr.Dataset(
        {name: (("time", "lat", "lon"), np.ones((3, 2, 2))) for name in fields},
        coords={
            "time": np.arange("2016-06-01", "2016-06-04", dtype="datetime64[D]"),
            "lat": [0, ref.grid_res],
            "lon": [0, ref.grid_res],
        },
    )
    prefix = ref.variables["Baseflow"].prefix
    sample.to_netcdf(root / (prefix + ("zenodo_2016.nc" if cached else "201606.nc")))
    (group,) = scanner.scan_reference_directory(tmp_path)
    output = tmp_path / "export.yaml" if standalone else None
    scanner.register_scanned_datasets_batch(
        list(group.variants.values()), catalog_path=output, on_multi_var=lambda *_: pytest.fail("known composite")
    )
    if output:
        descriptor = yaml.safe_load(output.read_text(encoding="utf-8"))[ref.name]
        registered = manager._build_reference(descriptor)
    else:
        registered = manager.RegistryManager().get_reference(ref.name)
    assert registered.grid_res == ref.grid_res
    assert registered.variables == ref.variables
    assert (registered.tim_res, registered.data_groupby) == ("Day", "Month")
    runoff = registered.variables["Surface_Runoff"]
    assert runoff.varname == "overland_runoff_flux"
    assert not runoff.prefix_fallback
    assert reference_availability(registered, runoff, (2016, 2016), None, {}) == ("Unavailable" if cached else "Local")


@pytest.mark.parametrize("prefix", ["SMAP_L4_SM_gph_zenodo_snow_depth_", "unrelated_"])
def test_composite_export_checks_remote_filename_without_local_reads(monkeypatch, prefix):
    monkeypatch.setattr(scanner, "_inspect_nc_file", lambda *_: pytest.fail("remote scan opened local files"))
    scanned = scanner.ScannedDataset(
        "SMAP_L4_0p25",
        "MidRes",
        "Other",
        "grid",
        "/remote/Grid/MidRes/Composite/SMAP_L4_0p25",
        variables={"SMAP_L4_0p25": ""},
        detected_data_groupby="Single",
        nc_inspections={"SMAP_L4_0p25": {"prefix": prefix, "varname": "snow_depth"}},
    )
    catalog = {}
    scanner._register_to_dict(scanned, catalog)
    entry = catalog[scanned.registry_name]
    if prefix == "unrelated_":
        assert "Snow_Depth" not in entry["variables"]
        assert entry["variables"]["Baseflow"]["prefix"] == prefix
    else:
        assert entry["variables"]["Snow_Depth"]["prefix_fallback"] == ["_zenodo_snow_depth_"]
        assert (entry["tim_res"], entry["data_groupby"]) == ("Day", "Month")
