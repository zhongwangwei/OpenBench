"""Zenodo publishes one merged hourly file for all variables in each PLUMBER2 selection."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import click
import numpy as np
import pytest
import xarray as xr

from openbench.cli.check import reference_data_findings
from openbench.cli.init_cmd import _validate_selected_reference_data
from openbench.config import loader
from openbench.config.zenodo import download_configured_references, prepare_zenodo, supports_catalog_download
from openbench.data import zenodo, zenodo_latest
from openbench.data.path_guidance import reference_availability, reference_statuses
from openbench.data.registry.manager import get_registry
from openbench.util.exceptions import DataProcessingError
from tests.test_zenodo_provenance import _no_network, _project


@pytest.mark.parametrize("name", ["FLUXNET_PLUMBER2", "PLUMBER2S"])
def test_merged_station_zenodo_preview_and_shared_download(name, tmp_path, monkeypatch):
    root = tmp_path / "Reference"
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(root))
    registry = get_registry()
    ref = registry.get_reference(name)
    target = root / "Station" / "Composite" / name / f"OpenBench_{name}_Hourly_full.nc"
    variables = ["Latent_Heat", "Sensible_Heat"]
    mapping = ref.variables["Latent_Heat"]
    catalog = loader.load_zenodo_catalog()
    bindings = catalog[name].variables
    assert bindings.keys() == ref.variables.keys()
    concept = 25777280 if name == "FLUXNET_PLUMBER2" else 25777270
    options = {"concept_doi": f"10.5281/zenodo.{concept}"}
    assert all(binding == options for binding in bindings.values())
    assert len(ref.variables) == 8
    assert all(supports_catalog_download(ref, m, options) for m in ref.variables.values())
    assert not supports_catalog_download(replace(ref, name="Other"), mapping, options)
    assert not supports_catalog_download(replace(ref, fulllist="selection.csv"), mapping, options)
    assert not supports_catalog_download(ref, replace(mapping, prefix="OpenBench_Other_full"), options)
    assert not supports_catalog_download(ref, replace(mapping, sub_dir="other"), options)
    years = (2004, 2005)
    assert reference_availability(ref, mapping, years, options, {}) == "Zenodo"
    assert _validate_selected_reference_data({"Latent_Heat": ref}, years, catalog=catalog)

    ds = xr.Dataset(
        {
            "Qle_cor": (("station", "time"), [[1.0, 2.0]]),
            "Qh_cor": (("station", "time"), [[3.0, 4.0]]),
            "lat": ("station", [10.0]),
            "lon": ("station", [20.0]),
            "station_id": ("station", ["AT-Neu"]),
        },
        coords={"time": np.array(["2004-01-01", "2005-01-01"], dtype="datetime64[ns]")},
    )
    target.parent.mkdir(parents=True)
    ds.drop_vars("station_id").to_netcdf(target)
    assert reference_availability(ref, mapping, years, options, {}) == "Invalid file"
    with pytest.raises(click.ClickException, match="Invalid file"):
        _validate_selected_reference_data({"Latent_Heat": ref}, years, catalog=catalog)
    target.unlink()
    payload = bytes(ds.to_netcdf(engine="scipy"))
    file = {"filename": target.name, "size": len(payload), "sha256": sha256(payload).hexdigest()}
    pin = {name: {"record_id": 124, **file}}
    assert reference_statuses(registry, variables, years, zenodo=pin)["Latent_Heat"][name] == "Zenodo"
    pin[name]["filename"] = "other.nc"
    assert reference_statuses(registry, variables, years, zenodo=pin)["Latent_Heat"][name] == "Unavailable"
    manifest = {"datasets": {}}
    for dataset in ("FLUXNET_PLUMBER2", "PLUMBER2S"):
        entry = {**file, "filename": f"OpenBench_{dataset}_Hourly_full.nc", "coverage": list(years)}
        manifest["datasets"][dataset] = {"files": dict.fromkeys(variables, entry)}
    files = manifest["datasets"][name]["files"]
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: (124, manifest))
    downloads = iter([BytesIO(payload)])
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: next(downloads)))
    cfg = _project(tmp_path, name, variables, list(years))
    files["Latent_Heat"]["filename"] = "other.nc"
    with pytest.raises(DataProcessingError, match="does not match"):
        download_configured_references(prepare_zenodo(cfg))
    files["Latent_Heat"]["filename"] = target.name
    download_configured_references(prepare_zenodo(cfg))
    assert list(root.rglob("*.nc")) == [target]
    assert target.read_bytes() == payload
    assert reference_availability(ref, mapping, years, options, {}) == "Local"
    assert not _validate_selected_reference_data({"Latent_Heat": ref}, years, catalog=catalog)
    assert not reference_data_findings(ref, mapping, ref.root_dir, ref.root_dir, mode="deep", project_years=years)[0]
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    download_configured_references(prepare_zenodo(_project(tmp_path, name, variables[1:], list(years))))
