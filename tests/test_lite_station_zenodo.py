"""Offline station downloads must match the exact file read by station matching."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import click
import numpy as np
import pytest
import xarray as xr
import yaml

from openbench.cli.check import reference_data_findings
from openbench.cli.init_cmd import _validate_selected_reference_data
from openbench.config import load_config
from openbench.config.loader import load_zenodo_catalog
from openbench.config.zenodo import download_configured_references, prepare_zenodo, supports_catalog_download
from openbench.data import zenodo, zenodo_latest
from openbench.data.path_guidance import reference_availability, reference_statuses
from openbench.data.registry.manager import get_registry
from openbench.util.exceptions import DataProcessingError
from tests.zenodo_samples import netcdf_bytes


def _observations():
    ds = xr.Dataset(
        {"discharge": (("station", "time"), [[0.0, 5.0]]), "lat": ("station", [10.0]), "lon": ("station", [20.0])},
        coords={"station": [1], "time": np.array(["2004-01-01", "2005-01-01"], dtype="datetime64[ns]")},
    )
    return bytes(ds.to_netcdf(engine="scipy"))


def test_lite_rejects_time_only_file(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    ref = get_registry().get_reference("OpenBench_Streamflow_Lite_Daily")
    mapping = ref.variables["Streamflow"]
    path = Path(ref.root_dir) / ref.station_matching.dataset_file
    path.parent.mkdir(parents=True)
    path.write_bytes(netcdf_bytes(2004, 2005))
    assert reference_availability(ref, mapping, (2004, 2005), None, {}) == "Missing variable"
    with pytest.raises(click.ClickException, match="Missing variable"):
        _validate_selected_reference_data({"Streamflow": ref}, (2004, 2005))
    errors, _, _ = reference_data_findings(
        ref, mapping, ref.root_dir, ref.root_dir, mode="deep", project_years=(2004, 2005)
    )
    assert errors and "discharge" in errors[0]


@pytest.mark.parametrize("period", ["Daily", "Monthly"])
def test_lite_only_downloads_selected_station_file(tmp_path, monkeypatch, period):
    root = tmp_path / "Reference"
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(root))
    name = f"OpenBench_Streamflow_Lite_{period}"
    ref = get_registry().get_reference(name)
    mapping = ref.variables["Streamflow"]
    catalog = load_zenodo_catalog()
    options = catalog[name].variables["Streamflow"]
    target = Path(ref.root_dir) / ref.station_matching.dataset_file
    assert root in target.parents
    target.parent.mkdir(parents=True)
    target.with_suffix(".nc4").write_bytes(b"unrelated")
    assert not supports_catalog_download(ref, replace(mapping, sub_dir="other"), options)
    assert not supports_catalog_download(ref, replace(mapping, prefix="other"), options)
    assert not supports_catalog_download(replace(ref, station_matching=None), mapping, options)
    assert reference_availability(ref, mapping, (2004, 2005), options, {}) == "Zenodo"
    assert _validate_selected_reference_data({"Streamflow": ref}, (2004, 2005), catalog=catalog)

    config = tmp_path / "project.yaml"
    project = yaml.safe_load((Path(__file__).parent / "test_config/fixtures/minimal.yaml").read_text())
    project["project"].update(years=[2004, 2005], output_dir=str(tmp_path / "out"))
    project["evaluation"]["variables"] = ["Streamflow"]
    project["reference"] = {"Streamflow": name, "zenodo": "auto"}
    config.write_text(yaml.safe_dump(project), encoding="utf-8")
    payload = _observations()
    pin = {"record_id": 25737586, "filename": target.name, "size": len(payload), "sha256": sha256(payload).hexdigest()}
    assert (
        reference_statuses(get_registry(), ["Streamflow"], (2004, 2005), zenodo={name: pin})["Streamflow"][name]
        == "Zenodo"
    )
    pin["filename"] = "unrelated.nc"
    assert (
        reference_statuses(get_registry(), ["Streamflow"], (2004, 2005), zenodo={name: pin})["Streamflow"][name]
        == "Unavailable"
    )
    datasets = {}
    for step in ("Daily", "Monthly"):
        file = dict(
            filename=f"OpenBench_Streamflow_{step}_dist.nc",
            coverage=[2004, 2005],
            size=len(payload),
            sha256=sha256(payload).hexdigest(),
        )
        datasets[f"OpenBench_Streamflow_Lite_{step}"] = {"files": {"Streamflow": file}}

    def resolve(doi):
        assert doi == "10.5281/zenodo.25737585"
        return 25737586, {"datasets": datasets}

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(payload)))
    selected = datasets[name]["files"]["Streamflow"]
    selected["filename"] = target.with_suffix(".nc4").name
    with pytest.raises(DataProcessingError, match="does not match"):
        download_configured_references(prepare_zenodo(load_config(config)))
    selected["filename"] = target.name
    download_configured_references(prepare_zenodo(load_config(config)))
    assert list(root.rglob("*.nc")) == [target]
    assert target.read_bytes() == payload
    assert reference_availability(ref, mapping, (2004, 2005), options, {}) == "Local"
    assert reference_availability(ref, mapping, (1999, 2000), options, {}) == "No overlapping years"
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda *_: pytest.fail("already local"))
    download_configured_references(prepare_zenodo(load_config(config)))


@pytest.mark.parametrize("step", ["Daily", "Monthly", "Annual"])
@pytest.mark.parametrize("edition", ["full", "dist"])
def test_sediment_downloads_one_file_for_all_three_variables(tmp_path, monkeypatch, step, edition):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    name = f"OpenBench_Sediment_{step}"
    ref = get_registry().get_reference(name)
    target = Path(ref.root_dir) / f"{name}_{edition}.nc"
    assert tmp_path in target.parents
    variables = ["Discharge_For_Sediment", "Suspended_Sediment_Concentration", "Suspended_Sediment_Load"]
    options = load_zenodo_catalog()[name].variables
    assert set(options) == set(variables)
    for key in variables:
        mapping = ref.variables[key]
        assert supports_catalog_download(ref, mapping, options[key])
        assert not supports_catalog_download(ref, replace(mapping, prefix="Other"), options[key])
        assert not supports_catalog_download(ref, replace(mapping, varname="unknown"), options[key])
    project = yaml.safe_load((Path(__file__).parent / "test_config/fixtures/minimal.yaml").read_text())
    project["project"].update(years=[1998, 1999], output_dir=str(tmp_path / "out"))
    project["evaluation"]["variables"] = variables
    project["reference"] = {**dict.fromkeys(variables, name), "zenodo": "auto"}
    config = tmp_path / "project.yaml"
    config.write_text(yaml.safe_dump(project))
    payload = netcdf_bytes(1998, 1999)
    file = dict(filename=target.name, coverage=[1998, 1999], size=len(payload), sha256=sha256(payload).hexdigest())

    def resolve(doi):
        assert doi == "10.5281/zenodo.25785158"
        return (25785159 if edition == "full" else 25789243), {
            "datasets": {name: {"files": dict.fromkeys(variables, file)}}
        }

    requests = []

    def fetch(*args, **kwargs):
        requests.append(args)
        return BytesIO(payload)

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=fetch))
    download_configured_references(prepare_zenodo(load_config(config)))
    assert len(requests) == 1
    assert target.read_bytes() == payload

    # Reuse a managed installation even if the latest record has since changed.
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda *_: pytest.fail("unexpected lookup"))
    download_configured_references(prepare_zenodo(load_config(config)))
    assert len(requests) == 1
    if edition == "dist":
        from openbench.data.station_matcher import resolve_station_dataset

        full = target.with_name(f"{name}_full.nc")
        assert resolve_station_dataset(target.parent, full.name) == target
        full.write_bytes(payload)
        assert resolve_station_dataset(target.parent, full.name) == full
        download_configured_references(prepare_zenodo(load_config(config)))
        assert len(requests) == 1


def test_sediment_download_names_and_local_coverage():
    from openbench.data.registry.schema import reference_years
    from openbench.data.registry.station_names import station_download_names

    assert station_download_names("OpenBench_Sediment_Daily_full.nc") == (
        "OpenBench_Sediment_Daily_full.nc",
        "OpenBench_Sediment_Daily_dist.nc",
    )
    for filename in ("Other_full.nc", "OpenBench_Sediment_Hourly_full.nc", "OpenBench_Sediment_Daily_dist.nc"):
        assert station_download_names(filename) == (filename,)
    for step, spans in {
        "Daily": [[1928, 2026], [1925, 2025], [1908, 2026]],
        "Monthly": [[1938, 2024], [1938, 2000], [1938, 2024]],
        "Annual": [[1912, 2020]] * 3,
    }.items():
        ref = get_registry().get_reference(f"OpenBench_Sediment_{step}")
        keys = ("Discharge_For_Sediment", "Suspended_Sediment_Concentration", "Suspended_Sediment_Load")
        assert [reference_years(ref, ref.variables[key]) for key in keys] == spans
