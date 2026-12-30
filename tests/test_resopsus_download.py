"""ResOpsUS shares a single file, with different observation windows for each field."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import xarray as xr
import yaml

from openbench.config import load_config
from openbench.config.adapter import effective_reference_layout
from openbench.config.loader import load_zenodo_catalog
from openbench.config.resolver import resolve_all_references
from openbench.config.zenodo import download_configured_references, prepare_zenodo, zenodo_run_metadata
from openbench.data import zenodo, zenodo_latest
from openbench.data.path_guidance import reference_statuses
from openbench.data.registry.manager import get_registry
from openbench.data.registry.schema import reference_years
from openbench.data.registry.station_names import station_distribution_filename
from tests.test_zenodo_provenance import _no_network

FILENAME = "OpenBench_ResOpsUS_Daily_full.nc"
START = {"Dam_Inflow": 1884, "Dam_Outflow": 1869, "Dam_Water_Storage": 1900}
CONCEPT = "10.5281/zenodo.25779928"


@pytest.fixture
def project_file(tmp_path, monkeypatch):
    root = tmp_path / "Reference"
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(root))
    project = yaml.safe_load((Path(__file__).parents[1] / "docs/manual/colm-resopsus.yaml").read_text(encoding="utf-8"))
    project["reference"]["zenodo"] = "auto"
    config = tmp_path / "project.yaml"
    config.write_text(yaml.safe_dump(project))
    return config, root / "Station/Anth/Dam/ResOpsUS" / FILENAME


def _payload():
    years = [1869, 1884, 1900, 2004, 2005, 2021]
    ds = xr.Dataset(
        {
            var: (("station", "time"), [[1.0 if y >= first else float("nan") for y in years]])
            for var, first in START.items()
        },
        coords={
            "station_id": ("station", ["ResOpsUS_100"]),
            "lat": ("station", [38.0]),
            "lon": ("station", [-96.0]),
            "time": pd.to_datetime([f"{year}-01-01" for year in years]),
        },
    )
    return bytes(ds.to_netcdf(engine="scipy"))


@pytest.mark.parametrize("first_selection", [["Dam_Inflow"], list(START)])
def test_resopsus_three_sources_download_one_file(project_file, monkeypatch, first_selection):
    config, target = project_file
    registry = get_registry()
    catalog = load_zenodo_catalog()
    project = yaml.safe_load(config.read_text())
    payload = _payload()
    published = {}
    status = reference_statuses(registry, list(START), (2004, 2005))
    for var, first in START.items():
        name = project["reference"][var]
        ref = registry.get_reference(name)
        mapping = ref.variables[var]
        assert catalog[name].variables[var]["concept_doi"] == CONCEPT
        assert ref.years == [1869, 2021]
        assert reference_years(ref, mapping) == [first, 2021]
        assert status[var][name] == "Zenodo"
        assert station_distribution_filename(ref, mapping) == FILENAME
        assert station_distribution_filename(replace(ref, name="Other"), mapping) is None
        assert station_distribution_filename(ref, replace(mapping, varname="other")) is None
        assert station_distribution_filename(ref, replace(mapping, prefix="other")) is None
        assert station_distribution_filename(replace(ref, station_matching=None), mapping) is None
        wrong_match = replace(ref.station_matching, discharge_var="other")
        assert station_distribution_filename(replace(ref, station_matching=wrong_match), mapping) is None
        published[var] = dict(
            filename=FILENAME, size=len(payload), sha256=sha256(payload).hexdigest(), coverage=[first, 2021]
        )

    def resolve(doi):
        assert doi == CONCEPT
        return 25779929, {"dataset": "OpenBench_ResOpsUS_Daily", "files": published}

    def retrieve(request, **kwargs):
        assert request.full_url.endswith(f"/{FILENAME}/content")
        return next(files)

    files = iter([BytesIO(payload)])
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=retrieve))
    initial = load_config(config)
    initial.evaluation.variables = first_selection
    selected = prepare_zenodo(initial)
    download_configured_references(selected)
    assert target.read_bytes() == payload
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    monkeypatch.setattr(zenodo, "build_opener", _no_network)
    offline = prepare_zenodo(load_config(config))
    download_configured_references(offline)
    versions = zenodo_run_metadata(offline)
    for ref in resolve_all_references(offline, registry, strict=True):
        assert versions[ref.resolved_name][ref.var_name]["record_id"] == 25779929
        assert reference_years(*effective_reference_layout(offline, ref)[:2]) == [START[ref.var_name], 2021]


def test_resopsus_local_dist_file_stays_offline(project_file, monkeypatch):
    config, target = project_file
    target.parent.mkdir(parents=True)
    legacy = target.with_name("OpenBench_ResOpsUS_Daily_dist.nc")
    legacy.write_bytes(_payload())
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    monkeypatch.setattr(zenodo, "build_opener", _no_network)
    download_configured_references(prepare_zenodo(load_config(config)))
    assert not target.exists()
    assert legacy.is_file()
