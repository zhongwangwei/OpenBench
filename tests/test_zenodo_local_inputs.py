"""The file used in a run must match its configured publication."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from openbench.config.adapter import effective_reference_layout
from openbench.config.resolver import resolve_all_references
from openbench.config.schema import ZenodoFile
from openbench.config.zenodo import (
    download_configured_references,
    missing_catalog_inputs,
    prepare_zenodo,
    reference_download_plan,
    register_download,
)
from openbench.data import zenodo, zenodo_latest
from openbench.data.registry.manager import get_registry
from openbench.util.exceptions import DataProcessingError
from tests.test_zenodo_provenance import CLARA, MOISTURE, NET, SMAP, _file, _no_network, _project


def _layout(cfg):
    (ref,) = resolve_all_references(cfg, get_registry(), strict=True)
    return ref, effective_reference_layout(cfg, ref)


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("race", [False, True])
def test_explicit_hashes_apply_to_existing_and_concurrent_files(tmp_path, monkeypatch, whole, race):
    dataset, variable = (SMAP, MOISTURE) if whole else (CLARA, NET)
    cfg = _project(tmp_path, dataset, [variable], [2017, 2017])
    _, (_, mapping, _, directory) = _layout(cfg)
    path = Path(directory) / f"{mapping.prefix}{'' if whole else 2017}{mapping.suffix or ''}.nc"
    path.parent.mkdir(parents=True)
    entry = _file(path.name)
    tampered = b"x" * entry["size"]
    manifest = {"record_id": 123, **(entry if whole else {"years": {2017: entry}})}
    cfg = _project(tmp_path, dataset, [variable], [2017, 2017], mode={dataset: manifest})
    ref, layout = _layout(cfg)

    def concurrent_write(source, target, **kwargs):
        assert race and target == path
        target.write_bytes(tampered)
        return False

    if not race:
        path.write_bytes(tampered)
        with monkeypatch.context() as ctx:
            ctx.setattr(zenodo, "verify_local_file", _no_network)
            assert reference_download_plan(cfg, ref, layout, get_registry()) == ([], [])
    monkeypatch.setattr(zenodo, "download_missing_file", concurrent_write)
    with pytest.raises(DataProcessingError, match="differs from Zenodo record"):
        download_configured_references(cfg)
    assert path.read_bytes() == tampered


def test_alias_destinations_are_checked_before_writing(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    downloads = {}
    source = ZenodoFile(123, "x.nc", 1, "a" * 64)
    assert register_download(downloads, source, real / "sub" / "x.nc")
    assert not register_download(downloads, source, alias / "sub" / "x.nc")
    with pytest.raises(DataProcessingError, match="Conflicting Zenodo"):
        register_download(downloads, ZenodoFile(456, "x.nc", 1, "b" * 64), alias / "sub" / "x.nc")
    assert not (real / "sub").exists()


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("existing", [False, True])
def test_publication_must_cover_actual_years(tmp_path, monkeypatch, whole, existing):
    from tests.zenodo_samples import netcdf_bytes

    dataset, variable = (SMAP, MOISTURE) if whole else (CLARA, NET)
    mode = {dataset: {"variables": {variable: {"concept_doi": "10.5281/zenodo.1234"}}}}
    cfg = _project(tmp_path, dataset, [variable], [2017, 2017], mode=mode)
    _, (_, mapping, _, directory) = _layout(cfg)
    path = Path(directory) / f"{mapping.prefix}{'' if whole else 2017}{mapping.suffix or ''}.nc"
    path.parent.mkdir(parents=True)
    payload = netcdf_bytes(2016, 2018) if whole else netcdf_bytes(2016)
    if existing:
        path.write_bytes(payload)
    file = {"filename": path.name, "size": len(payload), "sha256": sha256(payload).hexdigest()}
    if whole:
        manifest = {"dataset": dataset, "files": {variable: {**file, "coverage": [2016, 2018]}}}
    else:
        manifest = {"dataset": dataset, "variable": variable, "years": {"2017": file}}
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: (1235, manifest))
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(payload)))
    with pytest.raises(DataProcessingError, match="years.*2017"):
        download_configured_references(prepare_zenodo(cfg))


def test_published_months_at_boundary_need_no_download(tmp_path, monkeypatch):
    from openbench.config.loader import load_zenodo_catalog

    dataset, variable = "IMERG_v7_LowRes", "Precipitation"
    cfg = _project(tmp_path, dataset, [variable], [2025, 2025])
    _, (ref, mapping, root, directory) = _layout(cfg)
    options = load_zenodo_catalog()[dataset].variables[variable]
    folder = Path(directory)
    folder.mkdir(parents=True)
    for month in (1, 2, 3):
        (folder / f"IMERG_daily_2025_{month:02d}.nc").touch()
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", _no_network)
    assert not prepare_zenodo(cfg).reference._zenodo_versions
    assert missing_catalog_inputs(ref, mapping, root, directory, options, [2024, 2025]) == [2024]
    (folder / "IMERG_daily_2025_02.nc").rename(folder / "IMERG_daily_2025_04.nc")
    assert missing_catalog_inputs(ref, mapping, root, directory, options, [2025]) == [2025]


@pytest.mark.parametrize("content", ["unreadable", "empty", "shared", "sparse"])
def test_validate_shared_whole_period_coverage(tmp_path, monkeypatch, content):
    from tests.test_zenodo_shared_receipts import TEMP, TEMP_MAX, TEMP_MIN
    from tests.zenodo_samples import netcdf_bytes

    cfg = _project(tmp_path, TEMP, [TEMP_MAX, TEMP_MIN], [2017, 2017])
    filename = "Urban_TEMP_Zhang_2003-2020.nc"
    payload = {
        "unreadable": b"not a NetCDF file",
        "empty": netcdf_bytes(),
        "shared": netcdf_bytes(2003, 2017, 2019),
        "sparse": netcdf_bytes(2003, 2017, 2019, 2020),
    }[content]
    source = {"filename": filename, "size": len(payload), "sha256": sha256(payload).hexdigest()}
    manifest = {
        "dataset": TEMP,
        "files": {
            TEMP_MAX: {**source, "coverage": [2003, 2020]},
            TEMP_MIN: {**source, "coverage": [2003, 2019]},
        },
    }
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda doi: (123, manifest))
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(payload)))
    selected = prepare_zenodo(cfg)
    for _ in range(2):
        if content == "sparse":
            download_configured_references(selected)
        else:
            with pytest.raises(DataProcessingError, match="2020" if content == "shared" else "time|NetCDF"):
                download_configured_references(selected)


def test_case_aliases_in_numeric_directories(tmp_path):
    numeric = tmp_path / "2026"
    numeric.mkdir()
    downloads = {}
    source = ZenodoFile(1, "a.nc", 1, "a" * 64)
    register_download(downloads, source, numeric / "a.nc")
    other = ZenodoFile(2, "A.nc", 1, "b" * 64)
    if tmp_path.with_name(tmp_path.name.upper()).exists():
        with pytest.raises(DataProcessingError, match="Conflicting Zenodo"):
            register_download(downloads, other, numeric / "A.nc")
    else:
        assert register_download(downloads, other, numeric / "A.nc")


@pytest.mark.parametrize("month,cache", [("2025-00", True), ("2025-13", True), (202503, True), ("2025-03", False)])
def test_partial_month_requires_a_dated_cache_boundary(month, cache):
    from openbench.config.loader import ConfigError, _validate_zenodo_concepts

    options = {"concept_doi": "10.5281/zenodo.123", "annual_cache": cache, "last_month": month}
    with pytest.raises(ConfigError, match="last_month"):
        _validate_zenodo_concepts({"variables": {"Precipitation": options}}, {}, "catalog", fallback=True)
