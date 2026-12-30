"""The three Urban-PLUMBER time scales share a DOI, never a data file."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import xarray as xr

from openbench.config.loader import load_zenodo_catalog
from openbench.config.zenodo import download_configured_references, prepare_zenodo
from openbench.data import zenodo, zenodo_latest
from openbench.data.path_guidance import preferred_station_sources, reference_statuses
from openbench.data.registry.manager import get_registry
from tests.test_zenodo_provenance import _no_network, _project

LABELS = ("30min", "Hourly", "Daily")


@pytest.mark.parametrize("label", LABELS)
def test_select_urban_frequency_only(tmp_path, monkeypatch, label):
    root = tmp_path / "ref"
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(root))
    reg = get_registry()
    name = f"Urban-PLUMBER_{label}"
    ref = reg.get_reference(name)
    catalog = load_zenodo_catalog()
    concept = "10.5281/zenodo.25779406"
    assert catalog[name].variables.keys() == ref.variables.keys()
    assert all(opt["concept_doi"] == concept for opt in catalog[name].variables.values())
    variables = ["Sensible_Heat", "Latent_Heat"]
    assert not any(r.name.startswith("UrbanFlux_") for r in reg.list_references())
    refs = reg.references_for_variable("Sensible_Heat")
    assert all(not r.name.startswith("UrbanFlux_") for r in refs)
    assert name in {r.name for r in refs}
    assert reg.get_reference(f"UrbanFlux_{label}").variables["Sensible_Heat"].prefix == f"OpenBench_UrbanFlux_{label}"
    choices = {r.name for r in preferred_station_sources(refs, lambda r: True)}
    assert name in choices
    separate = f"OpenBench_Sensible_Heat_{label}" + ("_Urban_PLUMBER" if label == "Hourly" else "")
    assert separate not in choices
    assert separate not in {r.name for r in refs}
    assert reg.get_reference(separate).variables["Sensible_Heat"].prefix.endswith("_full")
    years = [2011, 2011]
    assert reference_statuses(reg, variables, years)["Sensible_Heat"][name] == "Zenodo"
    ds = xr.Dataset(
        {"H": (("station", "time"), [[1.0, 2.0]]), "LE": (("station", "time"), [[3.0, 4.0]])},
        coords={
            "station_id": ("station", ["FI-Kumpula"]),
            "lat": ("station", [60.0]),
            "lon": ("station", [24.0]),
            "time": pd.date_range("2011-01-02", periods=2, freq="h"),
        },
    )
    payload = bytes(ds.to_netcdf(engine="scipy"))
    shared = {}
    for period in LABELS:
        dataset = f"Urban-PLUMBER_{period}"
        entry = dict(filename=dataset + ".nc", size=len(payload), sha256=sha256(payload).hexdigest(), coverage=years)
        shared[dataset] = {"files": dict.fromkeys(variables, entry)}

    def resolve(doi):
        assert doi == concept
        return 25779407, {"datasets": shared}

    def retrieve(request, **kwargs):
        assert request.full_url.endswith(f"/{name}.nc/content")
        return next(files)

    files = iter([BytesIO(payload)])
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=retrieve))
    download_configured_references(prepare_zenodo(_project(tmp_path, name, variables, years)))
    assert list(root.rglob("*.nc")) == [Path(ref.root_dir) / f"{name}.nc"]
    assert reference_statuses(reg, variables, years)["Latent_Heat"][name] == "Local"
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    monkeypatch.setattr(zenodo, "build_opener", _no_network)
    download_configured_references(prepare_zenodo(_project(tmp_path, name, variables, years)))


def test_urban_legacy_entries_are_lookup_only_locally_and_remotely(tmp_path, monkeypatch):
    from dataclasses import replace

    from openbench.data.registry.manager import RegistryManager, reference_choices
    from openbench.data.registry.station_names import group_products
    from openbench.gui.remote_registry import RemoteRegistrySnapshot

    local = RegistryManager(user_dir=tmp_path)
    remote = RemoteRegistrySnapshot(None, (), {"references": [r.to_dict() for r in local.all_references()]})
    monkeypatch.setattr(remote, "_ensure_current_target", lambda: None)
    old = {name for label in LABELS for name in group_products("Urban_PLUMBER_" + label.lower())}
    assert len(old) == 35
    old.update("UrbanFlux_" + label for label in LABELS)
    for registry in (local, remote):
        visible = {r.name for r in registry.list_references()}
        assert visible.isdisjoint(old)
        assert all("Urban-PLUMBER_" + label in visible for label in LABELS)
        for name in old:
            ref = registry.get_reference(name)
            for key in ref.variables:
                assert name not in {r.name for r in registry.references_for_variable(key)}
    custom = replace(local.get_reference("OpenBench_Sensible_Heat_Daily"), root_dir="/custom")
    new = local.get_reference("Urban-PLUMBER_Daily")
    assert custom in reference_choices("sensible_heat", [custom, new])
