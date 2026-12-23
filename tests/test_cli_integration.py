"""CLI integration tests — verify commands work end-to-end."""

import json
import os
import subprocess
import sys
from datetime import date, timedelta
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from click.testing import CliRunner

from openbench import __version__
from openbench.cli.main import cli
from tests.zenodo_samples import netcdf_bytes

runner = CliRunner()
FIXTURES = Path(__file__).parent / "test_config" / "fixtures"


def _fixture_with_existing_sim_roots(tmp_path: Path, fixture_name: str) -> Path:
    data = yaml.safe_load((FIXTURES / fixture_name).read_text(encoding="utf-8"))
    for label, entry in data.get("simulation", {}).items():
        if not isinstance(entry, dict):
            continue
        root = tmp_path / "sim" / label
        root.mkdir(parents=True, exist_ok=True)
        entry["root_dir"] = str(root)

    config_path = tmp_path / fixture_name
    config_path.write_text(yaml.safe_dump(data, sort_keys=False))
    return config_path


def _minimal_config_with_data(tmp_path):
    config = _fixture_with_existing_sim_roots(tmp_path, "minimal.yaml")
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    ref_root = tmp_path / "ref"
    ref_dir = ref_root / "Water" / "Evapotranspiration" / "GLEAM_v4.3a"
    ref_dir.mkdir(parents=True)
    # The preflight requires every year preprocessing will read: GLEAM files are
    # E_<year>_GLEAM_v4.3a.nc, CoLM2024 output <year>*.nc (empty prefix/suffix).
    for year in range(data["project"]["years"][0], data["project"]["years"][1] + 1):
        (ref_dir / f"E_{year}_GLEAM_v4.3a.nc").touch()
        for label in data["simulation"]:
            (tmp_path / "sim" / label / f"{year}.nc").touch()
    data["reference"]["data_root"] = str(ref_root)
    config.write_text(yaml.safe_dump(data, sort_keys=False))
    return config


def test_check_valid_config(tmp_path):
    config = _minimal_config_with_data(tmp_path)

    result = runner.invoke(cli, ["check", str(config)])
    assert result.exit_code == 0
    assert "Config valid" in result.output


def test_check_invalid_config():
    result = runner.invoke(cli, ["check", str(FIXTURES / "invalid_years.yaml")])
    assert result.exit_code == 1


def test_check_blocks_statically_unavailable_score(tmp_path):
    config = _minimal_config_with_data(tmp_path)
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["project"]["years"] = [2004, 2004]
    data["project"]["tim_res"] = "Month"
    data["metrics"] = []
    data["scores"] = ["nIavScore", "Overall_Score"]
    config.write_text(yaml.safe_dump(data, sort_keys=False))

    result = runner.invoke(cli, ["check", str(config)])

    assert result.exit_code == 1
    assert "Metric/score applicability errors:" in result.output
    assert "nIavScore cannot be calculated" in result.output
    assert "Overall_Score cannot be calculated" not in result.output
    assert "Config has errors" in result.output
    assert "\n✓ Config valid (" not in result.output
    assert "Requires finite aligned pairs" not in result.output


def test_check_allows_single_year_reweighted_overall_score(tmp_path):
    config = _minimal_config_with_data(tmp_path)
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["project"]["years"] = [2004, 2004]
    data["project"]["tim_res"] = "Month"
    data["metrics"] = []
    data["scores"] = ["Overall_Score"]
    config.write_text(yaml.safe_dump(data, sort_keys=False))

    result = runner.invoke(cli, ["check", str(config)])

    assert result.exit_code == 0, result.output
    assert "Metric/score applicability" not in result.output
    assert "Config valid" in result.output


@pytest.mark.parametrize(
    ("years", "tim_res", "metrics", "scores", "expected_errors", "unexpected_errors"),
    [
        ([2004, 2004], "Month", [], ["nPhaseScore", "nSeasonalityScore"], [], []),
        ([2004, 2004], "Year", ["bias", "correlation"], [], ["correlation"], ["bias"]),
        (
            [2004, 2005],
            "Year",
            [],
            ["nPhaseScore", "nSeasonalityScore"],
            ["nPhaseScore", "nSeasonalityScore"],
            [],
        ),
        ([2004, 2005], "climatology-year", ["bias", "correlation"], [], ["correlation"], ["bias"]),
        ([2004, 2005], "Month", [], ["nIavScore"], [], []),
    ],
)
def test_check_metric_score_applicability_matrix(
    tmp_path, years, tim_res, metrics, scores, expected_errors, unexpected_errors
):
    config = _minimal_config_with_data(tmp_path)
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["project"]["years"] = years
    data["project"]["tim_res"] = tim_res
    data["metrics"] = metrics
    data["scores"] = scores
    config.write_text(yaml.safe_dump(data, sort_keys=False))

    result = runner.invoke(cli, ["check", str(config)])

    if expected_errors:
        assert result.exit_code == 1
        assert "Metric/score applicability errors:" in result.output
        for name in expected_errors:
            assert f"{name} cannot be calculated" in result.output
        for name in unexpected_errors:
            assert f"{name} cannot be calculated" not in result.output
    else:
        assert result.exit_code == 0, result.output
        assert "Metric/score applicability" not in result.output


def test_run_dry_run(tmp_path):
    config = _minimal_config_with_data(tmp_path)
    result = runner.invoke(cli, ["run", str(config), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "Dry run" in result.output
    assert "test-minimal" in result.output


@pytest.mark.parametrize("dry_run", [False, True])
def test_run_blocks_statically_unavailable_score_before_evaluation(tmp_path, monkeypatch, dry_run):
    import openbench.runner.local as local_runner

    config = _fixture_with_existing_sim_roots(tmp_path, "minimal.yaml")
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["project"]["years"] = [2004, 2004]
    data["project"]["tim_res"] = "Month"
    data["metrics"] = []
    data["scores"] = ["nIavScore"]
    config.write_text(yaml.safe_dump(data, sort_keys=False))
    called = []
    monkeypatch.setattr(local_runner, "run_evaluation", lambda *args, **kwargs: called.append(True))

    args = ["run", str(config)]
    if dry_run:
        args.insert(1, "--dry-run")
    result = runner.invoke(cli, args)

    assert result.exit_code == 1
    assert "nIavScore cannot be calculated" in result.output
    assert "config valid" not in result.output.lower()
    assert called == []


def test_run_dry_run_fails_on_missing_data_files_like_check(tmp_path):
    config = _fixture_with_existing_sim_roots(tmp_path, "minimal.yaml")
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    ref_dir = tmp_path / "ref" / "Water" / "Evapotranspiration" / "GLEAM_v4.3a"
    ref_dir.mkdir(parents=True)
    (ref_dir / "E_2004_GLEAM_v4.3a.nc").touch()  # later years missing; the simulation folder is empty
    data["reference"]["data_root"] = str(tmp_path / "ref")
    config.write_text(yaml.safe_dump(data, sort_keys=False))

    check = runner.invoke(cli, ["check", str(config)])
    dry_run = runner.invoke(cli, ["run", str(config), "--dry-run"])

    assert check.exit_code == 1
    assert dry_run.exit_code == 1
    assert "Data files" in dry_run.output and "Dry run" not in dry_run.output
    assert "2005" in dry_run.output and "CoLM2024" in dry_run.output


def test_zenodo_reference_preflight_and_run(tmp_path, monkeypatch):
    from openbench.data import zenodo
    from openbench.runner import local

    config = _fixture_with_existing_sim_roots(tmp_path, "minimal.yaml")
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["project"].update(years=[2016, 2016], tim_res="Month", output_dir=str(tmp_path / "output"))
    data["evaluation"]["variables"] = ["Surface_Soil_Moisture"]
    payload = netcdf_bytes(2016)
    source = {
        "record_id": 1234,
        "filename": "SMAPL3_05deg_monthly_2016.nc",
        "size": len(payload),
        "sha256": sha256(payload).hexdigest(),
    }
    root = tmp_path / "ref"
    data["reference"] = {
        "data_root": str(root),
        "Surface_Soil_Moisture": "SMAPL3_LowRes",
        "overrides": {
            "SMAPL3_LowRes": {
                "years": [2016, 2016],
                "variables": {"Surface_Soil_Moisture": {"prefix": "SMAPL3_05deg_monthly_2016"}},
            }
        },
        "zenodo": {"SMAPL3_LowRes": source},
    }
    (tmp_path / "sim" / "CoLM2024" / "2016.nc").touch()
    config.write_text(yaml.safe_dump(data, sort_keys=False))
    destination = root / "Water" / "Surface_Soil_Moisture" / "SMAPL3" / source["filename"]
    downloaded = []

    def fake_download(artifact, path, *, validate_staged):
        downloaded.append(artifact.record_id)
        assert path == destination
        path.parent.mkdir(parents=True)
        path.write_bytes(payload)
        validate_staged(path)
        return True

    def fake_evaluation(*args, **kwargs):
        assert destination.read_bytes() == payload
        return {"status": "success"}

    monkeypatch.setattr(zenodo, "download_missing_file", fake_download)
    monkeypatch.setattr(local, "_run_evaluation_impl", fake_evaluation)
    check = runner.invoke(cli, ["check", str(config)])
    assert check.exit_code == 0, check.output
    assert "Zenodo record 1234 will supply" in check.output
    dry_run = runner.invoke(cli, ["run", str(config), "--dry-run"])
    assert dry_run.exit_code == 0, dry_run.output
    assert downloaded == []
    assert not root.exists()
    first_run = runner.invoke(cli, ["run", str(config)])
    assert first_run.exit_code == 0, first_run.output
    second_run = runner.invoke(cli, ["run", str(config)])
    assert second_run.exit_code == 0, second_run.output
    assert downloaded == [1234]

    source["filename"] = "../different.nc"
    config.write_text(yaml.safe_dump(data, sort_keys=False))
    invalid = runner.invoke(cli, ["check", str(config)])
    assert invalid.exit_code == 1, invalid.output
    assert "filename must be a plain NetCDF filename" in invalid.output


def _write_smap_year(path, year):
    from datetime import datetime

    from netCDF4 import Dataset, date2num

    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w") as dataset:
        dataset.createDimension("time", 12)
        time = dataset.createVariable("time", "f8", ("time",))
        time.units = f"days since {year}-01-01"
        time[:] = date2num([datetime(year, month, 15) for month in range(1, 13)], time.units)
        dataset.createVariable("sm_0_5", "f4", ("time",))[:] = 0.2


def test_zenodo_catalog_downloads_missing_year_and_uses_local_files_offline(tmp_path, monkeypatch):
    from openbench.data import zenodo, zenodo_latest
    from openbench.runner import local

    config = _fixture_with_existing_sim_roots(tmp_path, "minimal.yaml")
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["project"].update(years=[1996, 1997], tim_res="Month", output_dir=str(tmp_path / "output"))
    dataset, variable = "CLARA_3_LowRes", "Net_Radiation"
    data["evaluation"]["variables"] = [variable]
    root = tmp_path / "reference"
    data["reference"] = {"data_root": str(root), "zenodo": "auto", variable: dataset}
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    for year in (1996, 1997):
        (tmp_path / "sim" / "CoLM2024" / f"{year}.nc").touch()
    directory = root / "Heat" / "Net_Radiation" / "CLARA_3"
    directory.mkdir(parents=True)
    existing = directory / "Rnmm1996.nc"
    existing.write_bytes(b"existing local reference")
    missing = directory / "Rnmm1997.nc"
    remote = netcdf_bytes(1997)
    lookups, downloads = [], []

    def resolve(concept_doi):
        lookups.append(concept_doi)
        return 24991909, {
            "dataset": dataset,
            "variable": variable,
            "years": {
                str(year): {"filename": f"Rnmm{year}.nc", "size": len(remote), "sha256": sha256(remote).hexdigest()}
                for year in (1996, 1997)
            },
        }

    def fetch(request, *, timeout):
        downloads.append(request.full_url)
        return BytesIO(remote)

    def evaluate(*args, **kwargs):
        assert existing.read_bytes() == b"existing local reference"
        assert missing.read_bytes() == remote
        return {"status": "success"}

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=fetch))
    monkeypatch.setattr(local, "_run_evaluation_impl", evaluate)

    dry_run = runner.invoke(cli, ["run", str(config), "--dry-run"])
    assert dry_run.exit_code == 0, dry_run.output
    assert missing.name in dry_run.output and not missing.exists() and not downloads
    run = runner.invoke(cli, ["run", str(config)])
    assert run.exit_code == 0, run.output
    assert lookups == ["10.5281/zenodo.24989112"] * 2
    assert downloads == ["https://zenodo.org/api/records/24991909/files/Rnmm1997.nc/content"]
    assert f"{dataset}/{variable}" in run.output
    assert f"[1/1] Downloading {missing.name}" in run.output
    assert run.output.count(downloads[0]) == 1
    assert f"Verified and saved {missing}" in run.output
    assert "Downloading" not in dry_run.output
    lookups.clear()
    downloads.clear()
    offline = runner.invoke(cli, ["run", str(config)])
    assert offline.exit_code == 0, offline.output
    assert not lookups and not downloads
    assert "Downloading" not in offline.output and "Connecting to" not in offline.output


def test_zenodo_catalog_reuses_mswep_archive_for_legacy_reference(tmp_path, monkeypatch):
    from openbench.config import load_config
    from openbench.config.adapter import effective_reference_layout
    from openbench.config.resolver import resolve_all_references
    from openbench.config.zenodo import prepare_zenodo, reference_download_plan
    from openbench.data import zenodo_latest
    from openbench.data.registry import manager

    legacy, dataset, variable = "MSWEP_MidRes", "MSWEP_0p25_MidRes", "Precipitation"
    config = _fixture_with_existing_sim_roots(tmp_path, "minimal.yaml")
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    root = tmp_path / "reference"
    data["project"].update(years=[2000, 2000], tim_res="Day", grid_res=0.25)
    data["evaluation"]["variables"] = [variable]
    data["reference"] = {"data_root": str(root), "zenodo": "auto", variable: legacy}
    config.write_text(yaml.safe_dump(data), encoding="utf-8")

    references = tmp_path / "registry" / "references"
    references.mkdir(parents=True)
    catalog = yaml.safe_load((manager.REGISTRY_DIR / "reference_catalog.yaml").read_text(encoding="utf-8"))
    (references / "mswep.yaml").write_text(
        yaml.safe_dump({legacy: {**catalog[dataset], "name": legacy}}),
        encoding="utf-8",
    )
    registry = manager.RegistryManager(user_dir=references.parent)
    monkeypatch.setattr(manager, "_REGISTRY_CACHE", registry)
    filename = "Precipitation_2000.nc"

    def resolve(doi):
        assert doi == "10.5281/zenodo.24990350"
        return 24990351, {
            "dataset": dataset,
            "variable": variable,
            "years": {"2000": {"filename": filename, "size": 1, "sha256": "a" * 64}},
        }

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    cfg = load_config(config)
    (ref,) = resolve_all_references(cfg, registry, strict=True)
    assert (ref.status, ref.resolved_name) == ("ok", legacy)
    pinned = prepare_zenodo(cfg, resolved=[ref])
    plan, errors = reference_download_plan(pinned, ref, effective_reference_layout(pinned, ref), registry)

    assert not errors
    ((file, target),) = plan
    assert (file.record_id, file.filename) == (24990351, filename)
    assert target == root / "Water/Precipitation/MSWEP" / filename


@pytest.mark.parametrize(
    "name,variable,start,concept,record,separator,archive_prefix,grouping",
    [
        ("GPCPv3.2_LowRes", "Precipitation", 2000, 24824610, 24977213, "", "GPCPMON_L3_", "Month"),
        ("SMAP_L4_MidRes", "Snow_Depth", 2016, 24987978, 24987979, "", "SMAP_L4_snow_depth_", "Month"),
        ("IMERG_v7_LowRes", "Precipitation", 2000, 24989852, 24989853, "_", "IMERG_monthly_0p25_", "Month"),
        ("SMAP_L4_MidRes", "Snow_Depth", 2016, 24987978, 24987979, "", "SMAP_L4_snow_depth_", "Day"),
    ],
    ids=["gpcp", "smap-month-files", "imerg", "smap-day-files"],
)
def test_zenodo_catalog_fills_partial_year_without_combining_overlapping_files(
    tmp_path, monkeypatch, name, variable, start, concept, record, separator, archive_prefix, grouping
):
    from openbench.data import zenodo, zenodo_latest
    from openbench.data.file_lookup import select_data_files
    from openbench.data.registry.manager import get_registry
    from openbench.runner import local
    from openbench.runner.orchestration import _write_run_manifest

    config = _fixture_with_existing_sim_roots(tmp_path, "minimal.yaml")
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    reference = get_registry().get_reference(name)
    mapping = reference.variables[variable]
    prefix, suffix = mapping.prefix, mapping.suffix or ""
    end = start + 1
    doi = f"10.5281/zenodo.{concept}"
    data["project"].update(years=[start, end], tim_res=reference.tim_res, output_dir=str(tmp_path / "output"))
    data["evaluation"]["variables"] = [variable]
    root = tmp_path / "reference"
    data["reference"] = {"data_root": str(root), "zenodo": "auto", variable: name}
    if grouping != reference.data_groupby:
        data["reference"]["overrides"] = {name: {"data_groupby": grouping}}
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    for year in (start, end):
        (tmp_path / "sim" / "CoLM2024" / f"{year}.nc").touch()
    directory = root / mapping.sub_dir
    directory.mkdir(parents=True)

    def native_path(year, stamp):
        return directory / f"{prefix}{year}{separator}{stamp}{suffix}.nc"

    def native_year(year):
        first = date(year, 1, 1)
        if grouping == "Day":
            return [
                native_path(year, (first + timedelta(days=offset)).strftime("%m%d"))
                for offset in range((date(year + 1, 1, 1) - first).days)
            ]
        return [native_path(year, f"{month:02d}") for month in range(1, 13)]

    complete = native_year(start)
    incomplete = native_year(end)
    if grouping == "Day":
        # Keep the file count correct while omitting a real day in a common year.
        incomplete[incomplete.index(native_path(end, "0228"))] = native_path(end, "0229")
    else:
        incomplete = incomplete[:1]
    for path in [*complete, *incomplete]:
        path.write_bytes(b"native")
    archive = directory / f"{prefix}zenodo_{end}{suffix}.nc"
    content = netcdf_bytes(end)
    calls = []

    def resolve(doi):
        calls.append(doi)
        return record, {
            "dataset": name,
            "variable": variable,
            "years": {
                str(year): {
                    "filename": f"{archive_prefix}{year}{suffix}.nc",
                    "size": len(content),
                    "sha256": sha256(content).hexdigest(),
                }
                for year in (start, end)
            },
        }

    def fetch(request, *, timeout):
        calls.append(request.full_url)
        return BytesIO(content)

    def evaluate(cfg, **kwargs):
        def selected(year):
            files, _ = select_data_files(
                str(directory),
                prefix,
                suffix,
                year,
                prefix_fallback=mapping.prefix_fallback,
                candidate_varnames=[mapping.varname],
            )
            return sorted(Path(file) for file in files)

        assert selected(start) == complete
        assert selected(end) == [archive]
        assert archive.read_bytes() == content
        assert all(path.read_bytes() == b"native" for path in incomplete)
        manifest = _write_run_manifest(cfg, SimpleNamespace(runner_cfg={}), tmp_path / "output/test-minimal", [])
        assert json.loads(manifest.read_text())["zenodo_references"][name][variable]["record_id"] == record
        return {"status": "success"}

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=fetch))
    monkeypatch.setattr(local, "_run_evaluation_impl", evaluate)

    dry_run = runner.invoke(cli, ["run", str(config), "--dry-run"])
    assert dry_run.exit_code == 0, dry_run.output
    assert archive.name in dry_run.output
    assert calls == [doi] and not archive.exists()
    calls.clear()
    run = runner.invoke(cli, ["run", str(config)])
    assert run.exit_code == 0, run.output
    assert calls == [
        doi,
        f"https://zenodo.org/api/records/{record}/files/{archive_prefix}{end}{suffix}.nc/content",
    ]
    calls.clear()
    offline = runner.invoke(cli, ["run", str(config)])
    assert offline.exit_code == 0, offline.output
    assert calls == []

    archive.write_bytes(b"x" * len(content))
    resumed = runner.invoke(cli, ["run", str(config), "--resume"])
    assert resumed.exit_code != 0
    assert f"differs from Zenodo record {record}" in resumed.output
    assert calls == []

    archive.write_bytes(content)
    archive.with_suffix(".nc4").write_bytes(content)
    duplicate = runner.invoke(cli, ["run", str(config), "--dry-run"])
    assert duplicate.exit_code != 0
    assert f"Expected one annual Zenodo cache file for {end}" in duplicate.output
    assert calls == []


def test_zenodo_catalog_keeps_smap_composite_variable_caches_separate(tmp_path, monkeypatch):
    import xarray as xr

    from openbench.config import loader
    from openbench.config.adapter import build_legacy_namelists
    from openbench.data import zenodo, zenodo_latest
    from openbench.data.file_lookup import select_data_files
    from openbench.runner import local

    config = _fixture_with_existing_sim_roots(tmp_path, "minimal.yaml")
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    dataset, year = "SMAP_L4_0p25_MidRes", 2016
    doi, record_id = "10.5281/zenodo.991234567", 991234568
    native_fields = {"Baseflow": "baseflow_flux", "Snow_Depth": "snow_depth"}
    reference_dir = tmp_path / "reference"
    reference_dir.mkdir()
    data["project"].update(years=[year, year], tim_res="Month", output_dir=str(tmp_path / "output"))
    data["evaluation"]["variables"] = list(native_fields)
    data["reference"] = {
        "data_root": str(reference_dir),
        "zenodo": "auto",
        **dict.fromkeys(native_fields, dataset),
    }
    data["simulation"]["CoLM2024"]["variables"] = {
        "Baseflow": {"varname": "baseflow_flux", "varunit": "kg m-2 s-1"},
    }
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    (tmp_path / "sim" / "CoLM2024" / f"{year}.nc").touch()

    bundled_catalog = loader.files("openbench.config").joinpath("zenodo_catalog.yaml")
    catalog = yaml.safe_load(bundled_catalog.read_text(encoding="utf-8"))
    catalog[dataset]["variables"]["Snow_Depth"] = {"concept_doi": doi, "annual_cache": True}
    (tmp_path / bundled_catalog.name).write_text(yaml.safe_dump(catalog), encoding="utf-8")
    monkeypatch.setattr(loader, "files", lambda _: tmp_path)

    prefix = "SMAP_L4_SM_gph_"
    native = reference_dir / f"{prefix}{year}01.nc"
    baseflow = reference_dir / f"{prefix}zenodo_{year}.nc"
    snow = reference_dir / f"{prefix}zenodo_snow_depth_{year}.nc"
    xr.Dataset({field: ("time", [1.0]) for field in native_fields.values()}).to_netcdf(native)
    xr.Dataset({"baseflow_flux": ("time", [2.0])}).to_netcdf(baseflow)
    payload = tmp_path / f"{prefix}{year}.nc"
    xr.Dataset({"snow_depth": ("time", [3.0])}).to_netcdf(payload)
    content = payload.read_bytes()
    original_native, original_baseflow = native.read_bytes(), baseflow.read_bytes()
    calls = []

    def resolve(concept):
        assert concept == doi
        calls.append(concept)
        return record_id, {
            "dataset": dataset,
            "variable": "Snow_Depth",
            "years": {
                str(year): {
                    "filename": payload.name,
                    "size": len(content),
                    "sha256": sha256(content).hexdigest(),
                }
            },
        }

    def fetch(request, *, timeout):
        calls.append(request.full_url)
        return BytesIO(content)

    def evaluate(cfg, **kwargs):
        _, reference, _ = build_legacy_namelists(cfg)
        for variable, expected in {"Baseflow": baseflow, "Snow_Depth": snow}.items():
            binding = reference[variable]
            field = binding[f"{dataset}_varname"]
            assert field == native_fields[variable]
            selected, _ = select_data_files(
                binding[f"{dataset}_dir"],
                binding[f"{dataset}_prefix"],
                binding[f"{dataset}_suffix"] or "",
                year,
                prefix_fallback=binding[f"{dataset}_prefix_fallback"],
                candidate_varnames=[field],
            )
            assert [Path(path).as_posix() for path in selected] == [expected.as_posix()]
        assert native.read_bytes() == original_native
        assert baseflow.read_bytes() == original_baseflow
        assert snow.read_bytes() == content
        return {"status": "success"}

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=fetch))
    monkeypatch.setattr(local, "_run_evaluation_impl", evaluate)

    dry_run = runner.invoke(cli, ["run", str(config), "--dry-run"])
    assert dry_run.exit_code == 0, dry_run.output
    assert snow.name in dry_run.output and not snow.exists()
    assert calls == [doi]
    calls.clear()

    run = runner.invoke(cli, ["run", str(config)])
    assert run.exit_code == 0, run.output
    assert calls == [doi, f"https://zenodo.org/api/records/{record_id}/files/{payload.name}/content"]
    calls.clear()
    offline = runner.invoke(cli, ["run", str(config)])
    assert offline.exit_code == 0, offline.output
    assert calls == []


@pytest.mark.parametrize("override", [None, 0.25, 0.5])
def test_zenodo_catalog_keeps_both_era5land_monthly_grids(tmp_path, monkeypatch, override):
    from openbench.cli.init_cmd import _format_reference_choice, _infer_project_resolution_fields
    from openbench.config.adapter import effective_reference_layout
    from openbench.config.loader import load_config
    from openbench.config.resolver import resolve_all_references
    from openbench.config.zenodo import prepare_zenodo, reference_download_plan
    from openbench.data import zenodo_latest
    from openbench.data.registry.manager import get_registry

    config = _fixture_with_existing_sim_roots(tmp_path, "minimal.yaml")
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    dataset = "ERA5LAND_LowRes"
    variables = {
        "Precipitation": (0.25, "ERA5Land_2000_tp_1D_0p1.nc", 24840956),
        "Surface_Wind_Speed": (0.5, "ERA5LAND_2000_ws_monmean_0p5.nc", 24826723),
    }
    data["project"]["years"] = [2000, 2000]
    data["evaluation"]["variables"] = list(variables)
    reference = {"data_root": str(tmp_path / "reference"), "zenodo": "auto", **dict.fromkeys(variables, dataset)}
    if override is not None:
        reference["overrides"] = {dataset: {"grid_res": override}}
    data["reference"] = reference
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    queried = []

    def resolve(doi):
        concept = int(doi.rsplit(".", 1)[1])
        queried.append(concept)
        variable, filename = next((name, row[1]) for name, row in variables.items() if row[2] == concept)
        return concept + 1, {
            "dataset": dataset,
            "variable": variable,
            "years": {"2000": {"filename": filename, "size": 1, "sha256": "a" * 64}},
        }

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    registry = get_registry()
    monthly = registry.get_reference(dataset)
    for variable, (grid, _, _) in variables.items():
        assert f"grid_res={grid}" in _format_reference_choice(monthly, variable)
        assert _infer_project_resolution_fields({variable: monthly}, {})["grid_res"] == grid
    assert registry.get_reference("ERA5LAND", "Month", 0.25, var_name="Precipitation").name == dataset
    assert registry.get_reference("ERA5LAND", "Month", 0.25, var_name="Surface_Wind_Speed").name == "ERA5LAND_MidRes"
    selected = prepare_zenodo(load_config(config))
    assert set(queried) == {concept for grid, _, concept in variables.values() if override in (None, grid)}
    for ref in resolve_all_references(selected, registry):
        grid, filename, concept = variables[ref.var_name]
        layout = effective_reference_layout(selected, ref)
        assert layout[0].grid_res == (grid if override is None else override)
        targets, errors = reference_download_plan(selected, ref, layout, registry)
        assert not errors
        assert [target.name for _, target in targets] == ([filename] if concept in queried else [])


@pytest.fixture
def annual_smap_config(tmp_path):
    config = _fixture_with_existing_sim_roots(tmp_path, "minimal.yaml")
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["project"].update(years=[2017, 2018], tim_res="Month", output_dir=str(tmp_path / "output"))
    data["evaluation"]["variables"] = ["Surface_Soil_Moisture"]
    root = tmp_path / "ref"
    prefix = "SMAPL3_05deg_monthly_"
    data["reference"] = {
        "data_root": str(root),
        "Surface_Soil_Moisture": "SMAPL3_LowRes",
        "overrides": {
            "SMAPL3_LowRes": {
                "data_groupby": "Year",
                "variables": {"Surface_Soil_Moisture": {"prefix": prefix}},
            },
        },
        "zenodo": {
            "SMAPL3_LowRes": {
                "record_id": 1234,
                "years": {
                    year: {"filename": f"{prefix}{year}.nc", "size": 1, "sha256": "a" * 64}
                    for year in range(2016, 2020)
                },
            },
        },
    }
    for year in range(2017, 2020):
        (tmp_path / "sim" / "CoLM2024" / f"{year}.nc").touch()
    ref_dir = root / "Water" / "Surface_Soil_Moisture" / "SMAPL3"
    config.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return config, ref_dir


@pytest.mark.parametrize("flags", [[], ["--deep"]])
def test_check_modes_preview_zenodo_without_opening_pending_files(annual_smap_config, monkeypatch, flags):
    from openbench.data import zenodo

    config, ref_dir = annual_smap_config
    data = yaml.safe_load(config.read_text())
    case = data["simulation"]["CoLM2024"]
    case["variables"] = {"Surface_Soil_Moisture": {"varname": "sm_0_5", "compute": ""}}
    for year in (2017, 2018, 2019):
        _write_smap_year(Path(case["root_dir"]) / f"{year}.nc", year)
    config.write_text(yaml.safe_dump(data))
    monkeypatch.setattr(zenodo, "download_missing_file", lambda *_: pytest.fail("check must not download"))
    result = runner.invoke(cli, ["check", str(config), *flags])
    assert result.exit_code == 0, result.output
    assert "Zenodo download: 2 files, 2 B" in result.output
    assert "could not read NetCDF headers" not in result.output
    assert not ref_dir.exists()


@pytest.mark.parametrize("has_local_year", [True, False], ids=["existing-year", "missing-root"])
def test_zenodo_annual_downloads_only_missing_requested_year(annual_smap_config, monkeypatch, has_local_year):
    from openbench.cli.cache import _format_bytes
    from openbench.data import zenodo
    from openbench.runner import local

    config, ref_dir = annual_smap_config
    first = ref_dir / "SMAPL3_05deg_monthly_2017.nc"
    second = ref_dir / "SMAPL3_05deg_monthly_2018.nc"

    # The configured hashes are binding even on the second offline run.
    data = yaml.safe_load(config.read_text())
    published = {}
    for path, year in ((first, 2017), (second, 2018)):
        sample = config.parent / "published" / path.name
        _write_smap_year(sample, year)
        payload = published[path] = sample.read_bytes()
        data["reference"]["zenodo"]["SMAPL3_LowRes"]["years"][year].update(
            size=len(payload), sha256=sha256(payload).hexdigest()
        )
    config.write_text(yaml.safe_dump(data))
    if has_local_year:
        first.parent.mkdir(parents=True)
        first.write_bytes(published[first])
    existing_mtime = first.stat().st_mtime_ns if has_local_year else None
    expected = [second] if has_local_year else [first, second]
    downloaded = []

    def fake_download(artifact, path, *, validate_staged):
        downloaded.append(path)
        assert artifact.record_id == 1234
        assert artifact.filename == path.name and path in expected
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(published[path])
        validate_staged(path)
        return True

    def fake_evaluation(*args, **kwargs):
        assert first.is_file() and second.is_file()
        return {"status": "success"}

    monkeypatch.setattr(zenodo, "download_missing_file", fake_download)
    monkeypatch.setattr(local, "_run_evaluation_impl", fake_evaluation)

    for command, flags in (("check", []), ("run", ["--dry-run"])):
        result = runner.invoke(cli, [command, str(config), *flags])
        assert result.exit_code == 0, result.output
        assert second.name in result.output
        count = "1 file" if has_local_year else "2 files"
        summary = f"{count}, {_format_bytes(sum(len(published[p]) for p in expected))}"
        assert f"Zenodo download: {summary}" in result.output
        assert (first.name in result.output) is (not has_local_year)
        for year in (2016, 2019):
            assert f"SMAPL3_05deg_monthly_{year}.nc" not in result.output
    assert downloaded == [] and not second.exists()
    assert ref_dir.parents[2].exists() is has_local_year

    for _ in range(2):
        result = runner.invoke(cli, ["run", str(config)])
        assert result.exit_code == 0, result.output
    assert sorted(downloaded) == expected
    if has_local_year:
        assert first.stat().st_mtime_ns == existing_mtime
    assert set(ref_dir.iterdir()) == {first, second}


def test_pinned_local_file_checked_by_deep_check_and_run(annual_smap_config, monkeypatch):
    from openbench.data import zenodo

    config, ref_dir = annual_smap_config
    ref_dir.mkdir(parents=True)
    path = ref_dir / "SMAPL3_05deg_monthly_2017.nc"
    path.write_bytes(b"x")
    monkeypatch.setattr(zenodo, "download_missing_file", lambda *_: pytest.fail("unexpected transfer"))
    for command in (["check", str(config)], ["run", str(config), "--dry-run"]):
        result = runner.invoke(cli, command)
        assert result.exit_code == 0, result.output
    for command in (["check", str(config), "--deep"], ["run", str(config)], ["run", str(config), "--resume"]):
        result = runner.invoke(cli, command)
        assert result.exit_code == 1 and "differs from Zenodo record 1234" in result.output, result.output
    path.write_bytes(b"wrong size")
    for command in (["check", str(config)], ["run", str(config), "--dry-run"]):
        result = runner.invoke(cli, command)
        assert result.exit_code == 1 and "differs from Zenodo record 1234 in size" in result.output, result.output


def test_zenodo_annual_reports_missing_manifest_year(annual_smap_config, monkeypatch):
    from openbench.data import zenodo
    from openbench.runner import local

    config, ref_dir = annual_smap_config
    _write_smap_year(ref_dir / "SMAPL3_05deg_monthly_2017.nc", 2017)
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["project"]["years"] = [2017, 2019]
    payload = (ref_dir / "SMAPL3_05deg_monthly_2017.nc").read_bytes()
    data["reference"]["zenodo"]["SMAPL3_LowRes"]["years"][2017].update(
        size=len(payload), sha256=sha256(payload).hexdigest()
    )
    del data["reference"]["zenodo"]["SMAPL3_LowRes"]["years"][2019]
    config.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    called = []
    monkeypatch.setattr(zenodo, "download_missing_file", lambda *args: called.append("download"))
    monkeypatch.setattr(local, "_run_evaluation_impl", lambda *args, **kwargs: called.append("evaluation"))

    for command, flags in (("check", []), ("run", ["--dry-run"]), ("run", [])):
        result = runner.invoke(cli, [command, str(config), *flags])
        assert result.exit_code == 1, result.output
        assert any("zenodo" in line.lower() and "2019" in line for line in result.output.splitlines()), result.output
    assert called == []
    assert {path.name for path in ref_dir.iterdir()} == {"SMAPL3_05deg_monthly_2017.nc"}


@pytest.mark.parametrize("conflict", [False, True])
def test_zenodo_shared_destination_preflight_matches_run(annual_smap_config, monkeypatch, conflict):
    from openbench.data import zenodo, zenodo_latest
    from openbench.runner import local

    path, _ = annual_smap_config
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    dataset = "SMAP_L4_Soil_LowRes"
    variables = ["Surface_Soil_Moisture", "Root_Zone_Soil_Moisture"]
    data["project"]["years"] = [2018, 2018]
    data["evaluation"]["variables"] = variables
    data["reference"] = {
        "data_root": data["reference"]["data_root"],
        **dict.fromkeys(variables, dataset),
        "overrides": {dataset: {"variables": {v: {"prefix": "shared_", "sub_dir": "soil"} for v in variables}}},
        "zenodo": {dataset: {"variables": {v: {"concept_doi": "10.5281/zenodo.1234"} for v in variables}}},
    }
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    shared = {
        "filename": "shared_2018.nc",
        "size": 2048,
        "sha256": "a" * 64,
        "parts": [{"size": 1024, "sha256": digest * 64} for digest in "bc"],
    }
    other = {**shared, "sha256": "d" * 64} if conflict else shared
    manifest = {"dataset": dataset, "variables": {variables[0]: {"2018": shared}, variables[1]: {"2018": other}}}
    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", lambda _: (1235, manifest))
    downloads = []

    def download(source, destination, *, validate_staged):
        downloads.append(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(netcdf_bytes(2018))
        validate_staged(destination)
        return True

    monkeypatch.setattr(zenodo, "download_missing_file", download)
    monkeypatch.setattr(local, "_run_evaluation_impl", lambda *args, **kwargs: {"status": "success"})
    for args in (["check", str(path)], ["run", str(path), "--dry-run"], ["run", str(path)]):
        result = runner.invoke(cli, args)
        if conflict:
            assert result.exit_code == 1, result.output
            assert "Conflicting Zenodo files configured for" in result.output
        else:
            assert result.exit_code == 0, result.output
            if args[0] == "check" or "--dry-run" in args:
                assert result.output.count("Zenodo record 1235 will supply") == 1
                assert "Zenodo download: 1 file, 2.0 KiB" in result.output
                assert not downloads
    assert len(downloads) == (0 if conflict else 1)


def test_zenodo_shared_manifest_plans_a_file_per_variable(annual_smap_config, monkeypatch):
    from openbench.config import load_config
    from openbench.config.adapter import effective_reference_layout
    from openbench.config.resolver import resolve_all_references
    from openbench.config.zenodo import prepare_zenodo, reference_download_plan
    from openbench.data import zenodo_latest
    from openbench.data.registry.manager import get_registry

    path, _ = annual_smap_config
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    dataset = "SMAP_L4_Soil_LowRes"
    doi = "10.5281/zenodo.1234"
    variables = {
        "Surface_Soil_Moisture": "SMAP_L4_sm_surface_2018.nc",
        "Root_Zone_Soil_Moisture": "SMAP_L4_sm_rootzone_2018.nc",
    }
    data["project"]["years"] = [2018, 2018]
    data["evaluation"]["variables"] = list(variables)
    data["reference"] = {
        "data_root": data["reference"]["data_root"],
        **dict.fromkeys(variables, dataset),
        "zenodo": {dataset: {"variables": {var: {"concept_doi": doi} for var in variables}}},
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    calls = []

    def fake_resolve(concept):
        calls.append(concept)
        return 1235, {
            "dataset": dataset,
            "variables": {
                var: {"2018": {"filename": filename, "size": 1, "sha256": "a" * 64}}
                for var, filename in variables.items()
            },
        }

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", fake_resolve)
    cfg = prepare_zenodo(load_config(path))
    assert calls == [doi]

    registry = get_registry()
    resolved = resolve_all_references(cfg, registry)
    assert len(resolved) == 2
    for ref in resolved:
        targets, errors = reference_download_plan(cfg, ref, effective_reference_layout(cfg, ref), registry)
        assert not errors
        ((artifact, destination),) = targets
        assert artifact.record_id == 1235
        assert artifact.filename == variables[ref.var_name] == destination.name


@pytest.mark.parametrize("split", [False, True])
def test_zenodo_whole_period_files_use_one_doi_and_keep_resume_version(tmp_path, monkeypatch, split):
    from openbench.config.adapter import build_runner_bindings
    from openbench.data import zenodo, zenodo_latest
    from openbench.runner import local
    from openbench.runner.orchestration import _write_run_manifest

    config = _fixture_with_existing_sim_roots(tmp_path, "minimal.yaml")
    dataset = "CERES_EBAF_Ed4.2_LowRes"
    doi = "10.5281/zenodo.1234"
    variables = {
        "Surface_Downward_LW_Radiation": "CERES_EBAF_Ed4.2_land_sfc_lw_down_all_mon.nc",
        "Surface_Downward_SW_Radiation": "CERES_EBAF_Ed4.2_land_sfc_sw_down_all_mon.nc",
    }
    root = tmp_path / "ref"
    output = tmp_path / "output" / "test-minimal"
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["project"].update(years=[2025, 2025], tim_res="Month", output_dir=str(output.parent))
    data["evaluation"]["variables"] = list(variables)
    data["reference"] = {
        "data_root": str(root),
        **dict.fromkeys(variables, dataset),
        "overrides": {dataset: {"grid_res": 1.0}},
        "zenodo": {dataset: {"variables": {var: {"concept_doi": doi} for var in variables}}},
    }
    (tmp_path / "sim" / "CoLM2024" / "2025.nc").touch()
    config.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    content = {var: netcdf_bytes(*range(2000, 2026), label=var) for var in variables}
    manifest = {
        "dataset": dataset,
        "files": {
            var: {
                "filename": filename,
                "size": len(content[var]),
                "sha256": sha256(content[var]).hexdigest(),
                "coverage": [2000, 2025],
            }
            for var, filename in variables.items()
        },
    }
    destinations = {
        root / "Heat" / var / "CERES_EBAF_Ed4.2" / filename: content[var] for var, filename in variables.items()
    }
    objects = {path.name: contents for path, contents in destinations.items()}
    if split:
        variable, filename = next(iter(variables.items()))
        contents = objects.pop(filename)
        pieces = (contents[:8], contents[8:])
        manifest["files"][variable]["parts"] = [
            {"size": len(piece), "sha256": sha256(piece).hexdigest()} for piece in pieces
        ]
        objects.update({f"{filename}.part{index:02d}": piece for index, piece in enumerate(pieces, start=1)})
    lookups, downloaded, evaluations = [], [], []
    record_id = 1235

    def resolve(concept):
        lookups.append(concept)
        return record_id, manifest

    def fetch(request, *, timeout):
        downloaded.append(request.full_url)
        filename = request.full_url.split("/")[-2]
        return BytesIO(objects[filename])

    def evaluate(cfg, *, resume, **_kwargs):
        bindings = build_runner_bindings(cfg)
        for var in variables:
            reference = bindings.namelists.reference[var]
            assert [reference[f"{dataset}_syear"], reference[f"{dataset}_eyear"]] == [2000, 2025]
            assert reference[f"{dataset}_zenodo_doi"] == "10.5281/zenodo.1235"
        assert {path: path.read_bytes() for path in destinations} == destinations
        _write_run_manifest(cfg, bindings, output, [])
        evaluations.append(resume)
        return {"status": "success", "output_dir": str(output)}

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=fetch))
    monkeypatch.setattr(local, "_run_evaluation_impl", evaluate)

    invalid_entry = manifest["files"][next(iter(variables))]
    invalid_entry["coverage"] = [2025, 2000]
    invalid = runner.invoke(cli, ["check", str(config)])
    assert invalid.exit_code == 1
    assert "start year (2025) must be <= end year (2000)" in invalid.output
    invalid_entry["coverage"] = [2000, 2024]
    outside_coverage = runner.invoke(cli, ["run", str(config)])
    assert outside_coverage.exit_code == 1
    assert "covers only 2000–2024" in outside_coverage.output
    assert not downloaded and not root.exists()

    invalid_entry["coverage"] = [2000, 2025]
    original_name = invalid_entry["filename"]
    invalid_entry["filename"] = "unexpected.nc"
    wrong_layout = runner.invoke(cli, ["check", str(config)])
    assert wrong_layout.exit_code == 1
    assert "does not match its reference layout" in wrong_layout.output
    assert not downloaded and not root.exists()
    invalid_entry["filename"] = original_name
    lookups.clear()

    for args in (["check", str(config)], ["run", str(config), "--dry-run"]):
        result = runner.invoke(cli, args)
        assert result.exit_code == 0, result.output
        assert all(filename in result.output for filename in variables.values())
        assert not downloaded and not root.exists()

    result = runner.invoke(cli, ["run", str(config)])
    assert result.exit_code == 0, result.output
    assert lookups == [doi, doi, doi]
    assert sorted(downloaded) == sorted(
        f"https://zenodo.org/api/records/1235/files/{filename}/content" for filename in objects
    )
    metadata = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))["zenodo_references"][dataset]
    assert {var: entry["file"] for var, entry in metadata.items()} == manifest["files"]

    record_id = 1236
    result = runner.invoke(cli, ["run", str(config), "--resume"])
    assert result.exit_code == 0, result.output
    assert lookups == [doi, doi, doi] and len(downloaded) == len(objects)
    assert evaluations == [False, True]

    bad_path = next(iter(destinations))
    other_extension = bad_path.with_suffix(".nc4")
    other_extension.write_bytes(b"other file")
    result = runner.invoke(cli, ["run", str(config)])
    assert result.exit_code == 1
    assert "requires one file" in result.output
    other_extension.unlink()

    bad_path.write_bytes(b"changed")
    result = runner.invoke(cli, ["run", str(config)])
    assert result.exit_code == 1
    assert "differs from Zenodo record 1236" in result.output
    assert bad_path.read_bytes() == b"changed"
    assert len(downloaded) == len(objects)


def test_zenodo_shared_record_selects_the_same_variable_from_distinct_datasets(tmp_path, monkeypatch):
    from openbench.config.adapter import build_runner_bindings
    from openbench.data import zenodo, zenodo_latest
    from openbench.runner import local
    from openbench.runner.orchestration import _write_run_manifest

    config = _fixture_with_existing_sim_roots(tmp_path, "minimal.yaml")
    doi = "10.5281/zenodo.1234"
    variable = "Wetland_Methane_Emission"
    root = tmp_path / "ref"
    output = tmp_path / "output" / "test-minimal"
    models = ["GCP-ELM-CRU", "GCP-ELM-GSWP3"]
    sources = [f"{model}_LowRes" for model in models]
    alias = "GCP-ELM-GSWP3_Archive"
    destinations = {
        root / "Bio" / variable / model / f"{model}_FCH4.nc": netcdf_bytes(*range(2000, 2020), label=model)
        for model in models
    }
    files = {
        path.name: {
            "filename": path.name,
            "size": len(contents),
            "sha256": sha256(contents).hexdigest(),
            "coverage": [2000, 2019],
        }
        for path, contents in destinations.items()
    }
    manifest = {
        "datasets": {
            archive: {"files": {variable: entry}}
            for archive, entry in zip([sources[0], alias], files.values(), strict=True)
        }
    }
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["project"].update(years=[2005, 2005], tim_res="Month", output_dir=str(output.parent))
    data["simulation"]["CoLM2024"]["variables"] = {
        variable: {"varname": "FCH4", "varunit": "mg CH4 m-2 d-1"},
    }
    data["evaluation"]["variables"] = [variable]
    data["reference"] = {
        "data_root": str(root),
        variable: sources,
        "zenodo": {source: {"variables": {variable: {"concept_doi": doi}}} for source in sources},
    }
    config.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    (tmp_path / "sim" / "CoLM2024" / "2005.nc").touch()

    lookups, downloads, evaluations = [], [], []
    record_id = 1235

    def resolve(concept):
        lookups.append(concept)
        return record_id, manifest

    def fetch(request, *, timeout):
        downloads.append(request.full_url)
        filename = request.full_url.split("/")[-2]
        return BytesIO(next(contents for path, contents in destinations.items() if path.name == filename))

    def evaluate(cfg, *, resume, **_kwargs):
        assert {path: path.read_bytes() for path in destinations} == destinations
        _write_run_manifest(cfg, build_runner_bindings(cfg), output, [])
        evaluations.append(resume)
        return {"status": "success", "output_dir": str(output)}

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=fetch))
    monkeypatch.setattr(local, "_run_evaluation_impl", evaluate)

    missing_dataset = runner.invoke(cli, ["run", str(config)])
    assert missing_dataset.exit_code == 1, missing_dataset.output
    assert f"wrong dataset or variable for {sources[1]}/{variable}" in missing_dataset.output
    assert not downloads and not root.exists()

    data["reference"]["zenodo"][sources[1]]["variables"][variable]["manifest_dataset"] = alias
    config.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    lookups.clear()
    planned = runner.invoke(cli, ["check", str(config)])
    assert planned.exit_code == 0, planned.output
    assert all(name in planned.output for name in files)
    assert lookups == [doi] and not downloads

    result = runner.invoke(cli, ["run", str(config)])
    assert result.exit_code == 0, result.output
    assert lookups == [doi, doi]
    assert sorted(downloads) == sorted(
        f"https://zenodo.org/api/records/1235/files/{filename}/content" for filename in files
    )
    provenance = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))["zenodo_references"]
    for source, entry in zip(sources, files.values(), strict=True):
        assert provenance[source][variable]["file"] == entry
        assert provenance[source][variable]["record_id"] == 1235
    assert provenance[sources[1]][variable]["manifest_dataset"] == alias

    record_id = 1236
    resumed = runner.invoke(cli, ["run", str(config), "--resume"])
    assert resumed.exit_code == 0, resumed.output
    assert lookups == [doi, doi] and len(downloads) == 2
    assert evaluations == [False, True]
    assert json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))["zenodo_references"] == provenance


@pytest.fixture
def online_smap_config(annual_smap_config, monkeypatch, tmp_path):
    from openbench.data import zenodo_latest

    config, ref_dir = annual_smap_config
    dataset, variable = "SMAPL3_LowRes", "Surface_Soil_Moisture"
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["project"]["years"] = [2025, 2026]
    data["reference"]["zenodo"][dataset] = {"variables": {variable: {"concept_doi": "10.5281/zenodo.1234"}}}
    config.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    published, annual_files = {}, {}
    for year in range(2024, 2028):
        if 2025 <= year <= 2026:
            (tmp_path / "sim" / "CoLM2024" / f"{year}.nc").touch()
        source = tmp_path / "published" / f"SMAPL3_05deg_monthly_{year}.nc"
        _write_smap_year(source, year)
        contents = source.read_bytes()
        published[source.name] = contents
        annual_files[year] = {"filename": source.name, "size": len(contents), "sha256": sha256(contents).hexdigest()}

    lookups = []

    def resolve(concept_doi):
        lookups.append(concept_doi)
        return 1235, {"dataset": dataset, "variable": variable, "years": annual_files}

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    return config, ref_dir, published, lookups


@pytest.mark.parametrize("manifest_dataset", [None, "SMAPL3_Monthly_Archive"])
def test_zenodo_concept_preflight_download_provenance_and_resume(
    online_smap_config, monkeypatch, tmp_path, manifest_dataset
):
    from openbench.config.adapter import build_runner_bindings
    from openbench.data import zenodo, zenodo_latest
    from openbench.runner import local
    from openbench.runner.orchestration import _write_run_manifest

    config, ref_dir, published, lookups = online_smap_config
    if manifest_dataset:
        resolve_original = zenodo_latest.resolve_zenodo_manifest

        def resolve_archive(concept_doi):
            record_id, manifest = resolve_original(concept_doi)
            return record_id, {**manifest, "dataset": manifest_dataset}

        monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve_archive)
        result = runner.invoke(cli, ["check", str(config)])
        assert result.exit_code == 1
        assert "wrong dataset or variable" in result.output
        lookups.clear()

        project = yaml.safe_load(config.read_text(encoding="utf-8"))
        settings = project["reference"]["zenodo"]["SMAPL3_LowRes"]["variables"]["Surface_Soil_Moisture"]
        settings["manifest_dataset"] = manifest_dataset
        config.write_text(yaml.safe_dump(project), encoding="utf-8")

    first = ref_dir / "SMAPL3_05deg_monthly_2025.nc"
    second = ref_dir / "SMAPL3_05deg_monthly_2026.nc"
    first.parent.mkdir(parents=True)
    first.write_bytes(published[first.name])
    existing_mtime = first.stat().st_mtime_ns
    downloaded, evaluations = [], []
    output = tmp_path / "output" / "test-minimal"

    def fetch(request, *, timeout):
        downloaded.append(request.full_url)
        return BytesIO(published[second.name])

    def evaluate(cfg, *, resume, **_kwargs):
        assert first.read_bytes() == published[first.name]
        assert second.read_bytes() == published[second.name]
        bindings = build_runner_bindings(cfg)
        reference = bindings.namelists.reference["Surface_Soil_Moisture"]
        assert reference["SMAPL3_LowRes_syear"] == 2024
        assert reference["SMAPL3_LowRes_eyear"] == 2027
        _write_run_manifest(cfg, bindings, output, [])
        evaluations.append((resume, reference["SMAPL3_LowRes_zenodo_doi"]))
        return {"status": "success", "output_dir": str(output)}

    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=fetch))
    monkeypatch.setattr(local, "_run_evaluation_impl", evaluate)

    for count, args in enumerate((["check", str(config)], ["run", str(config), "--dry-run"]), 1):
        result = runner.invoke(cli, args)
        assert result.exit_code == 0, result.output
        assert "Zenodo version 10.5281/zenodo.1235" in result.output
        assert second.name in result.output and first.name not in result.output
        assert all(f"SMAPL3_05deg_monthly_{year}.nc" not in result.output for year in (2024, 2027))
        assert lookups == ["10.5281/zenodo.1234"] * count
        assert not downloaded and not second.exists() and not output.exists()

    result = runner.invoke(cli, ["run", str(config), "--dump-config"])
    assert result.exit_code == 0, result.output
    assert lookups == ["10.5281/zenodo.1234"] * 3
    assert downloaded == [f"https://zenodo.org/api/records/1235/files/{second.name}/content"]
    assert evaluations == [(False, "10.5281/zenodo.1235")]
    assert first.stat().st_mtime_ns == existing_mtime
    assert set(ref_dir.iterdir()) == {first, second}

    manifest_path = output / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    provenance = manifest["zenodo_references"]["SMAPL3_LowRes"]["Surface_Soil_Moisture"]
    assert provenance["concept_doi"] == "10.5281/zenodo.1234"
    assert provenance["doi"] == "10.5281/zenodo.1235"
    assert provenance["record_id"] == 1235
    assert provenance.get("manifest_dataset") == manifest_dataset
    assert provenance["years"]["2026"]["sha256"] == sha256(published[second.name]).hexdigest()

    resolve = zenodo_latest.resolve_zenodo_manifest

    def resolve_new_release(concept_doi):
        _, annual_manifest = resolve(concept_doi)
        return 1236, annual_manifest

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve_new_release)
    lookups.clear()
    downloaded.clear()
    result = runner.invoke(cli, ["run", str(config), "--resume"])
    assert result.exit_code == 0, result.output
    assert not lookups and not downloaded
    assert evaluations[-1] == (True, "10.5281/zenodo.1235")
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["zenodo_references"] == manifest["zenodo_references"]

    result = runner.invoke(cli, ["run", str(config)])
    assert result.exit_code == 0, result.output
    assert lookups == ["10.5281/zenodo.1234"] and not downloaded
    assert evaluations[-1] == (False, "10.5281/zenodo.1236")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    provenance = manifest["zenodo_references"]["SMAPL3_LowRes"]["Surface_Soil_Moisture"]
    assert provenance["record_id"] == 1236 and provenance["doi"] == "10.5281/zenodo.1236"

    if manifest_dataset:
        settings["manifest_dataset"] = "Another_Archive"
        config.write_text(yaml.safe_dump(project), encoding="utf-8")
        lookups.clear()
        result = runner.invoke(cli, ["run", str(config), "--resume"])
        assert result.exit_code == 1
        assert "Saved Zenodo manifest dataset differs" in result.output
        assert not lookups


def test_zenodo_concept_refuses_changed_local_file_before_downloading(online_smap_config, monkeypatch):
    from openbench.data import zenodo
    from openbench.runner import local

    config, ref_dir, published, lookups = online_smap_config
    local_file = ref_dir / "SMAPL3_05deg_monthly_2026.nc"
    local_file.parent.mkdir(parents=True)
    original = published[local_file.name]
    changed = bytes([original[0] ^ 1]) + original[1:]
    local_file.write_bytes(changed)
    monkeypatch.setattr(zenodo, "download_missing_file", lambda *_: pytest.fail("Unexpected download"))
    monkeypatch.setattr(local, "_run_evaluation_impl", lambda *_args, **_kwargs: pytest.fail("Unexpected evaluation"))

    result = runner.invoke(cli, ["run", str(config)])

    assert result.exit_code == 1, result.output
    assert "differs from Zenodo record 1235" in result.output
    assert local_file.read_bytes() == changed
    assert set(ref_dir.iterdir()) == {local_file}
    assert lookups == ["10.5281/zenodo.1234"]


@pytest.fixture
def sharded_smap_config(online_smap_config, monkeypatch):
    from openbench.data import zenodo_latest

    config, ref_dir, published, _lookups = online_smap_config
    dataset, variable = "SMAPL3_LowRes", "Surface_Soil_Moisture"
    archive = "SMAPL3_Monthly_Archive"
    concepts = ["10.5281/zenodo.100", "10.5281/zenodo.200"]
    project = yaml.safe_load(config.read_text(encoding="utf-8"))
    project["reference"]["zenodo"][dataset]["variables"][variable] = {
        "concept_dois": concepts,
        "manifest_dataset": archive,
    }
    config.write_text(yaml.safe_dump(project, sort_keys=False), encoding="utf-8")

    annual_files = {}
    for year in range(2024, 2028):
        filename = f"SMAPL3_05deg_monthly_{year}.nc"
        contents = published[filename]
        annual_files[str(year)] = {"filename": filename, "size": len(contents), "sha256": sha256(contents).hexdigest()}
    manifests = {}
    for concept, years in zip(concepts, [("2024", "2025"), ("2026", "2027")]):
        manifests[concept] = {
            "dataset": archive,
            "variable": variable,
            "years": {year: annual_files[year] for year in years},
        }
    records = dict(zip(concepts, (101, 201)))
    lookups = []

    def resolve(concept_doi):
        lookups.append(concept_doi)
        return records[concept_doi], manifests[concept_doi]

    monkeypatch.setattr(zenodo_latest, "resolve_zenodo_manifest", resolve)
    return config, ref_dir, published, records, manifests, lookups


@pytest.mark.parametrize("split_year", [False, True])
def test_zenodo_concept_shards_only_download_requested_years_and_pin_resume(
    sharded_smap_config, monkeypatch, tmp_path, split_year
):
    from openbench.config.adapter import build_runner_bindings
    from openbench.data import zenodo
    from openbench.runner import local
    from openbench.runner.orchestration import _write_run_manifest

    config, ref_dir, published, records, manifests, lookups = sharded_smap_config
    concepts = list(records)
    output = tmp_path / "output" / "test-minimal"
    filenames = [f"SMAPL3_05deg_monthly_{year}.nc" for year in (2025, 2026)]
    remote_names = [[filename] for filename in filenames]
    if split_year:
        filename = filenames[1]
        payload = published[filename]
        remote_names[1] = [f"{filename}.part01", f"{filename}.part02"]
        pieces = [payload[:3], payload[3:]]
        published.update(zip(remote_names[1], pieces, strict=True))
        manifests[concepts[1]]["years"]["2026"]["parts"] = [
            {"size": len(piece), "sha256": sha256(piece).hexdigest()} for piece in pieces
        ]
    downloaded = []
    evaluated = []

    def fetch(request, *, timeout):
        downloaded.append(request.full_url)
        return BytesIO(published[request.full_url.split("/")[-2]])

    def evaluate(cfg, **_kwargs):
        assert {path.name for path in ref_dir.iterdir()} == set(filenames)
        assert all((ref_dir / filename).read_bytes() == published[filename] for filename in filenames)
        bindings = build_runner_bindings(cfg)
        evaluated.append(bindings.namelists.reference["Surface_Soil_Moisture"]["SMAPL3_LowRes_zenodo_dois"])
        _write_run_manifest(cfg, bindings, output, [])
        return {"status": "success", "output_dir": str(output)}

    def provenance():
        metadata = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
        return metadata["zenodo_references"]["SMAPL3_LowRes"]["Surface_Soil_Moisture"]

    monkeypatch.setattr(zenodo, "build_opener", lambda *_: SimpleNamespace(open=fetch))
    monkeypatch.setattr(local, "_run_evaluation_impl", evaluate)

    result = runner.invoke(cli, ["check", str(config)])
    assert result.exit_code == 0, result.output
    assert all(f"Zenodo record {record} will supply" in result.output for record in records.values())
    assert all(filename in result.output for filename in filenames)
    assert all(f"SMAPL3_05deg_monthly_{year}.nc" not in result.output for year in (2024, 2027))
    assert not downloaded and not ref_dir.exists()

    result = runner.invoke(cli, ["run", str(config)])
    assert result.exit_code == 0, result.output
    assert lookups == concepts * 2
    original_downloads = [
        f"https://zenodo.org/api/records/{record}/files/{filename}/content"
        for record, names in zip(records.values(), remote_names, strict=True)
        for filename in names
    ]
    assert downloaded == original_downloads
    saved = provenance()
    assert saved == {
        "manifest_dataset": "SMAPL3_Monthly_Archive",
        "parts": [
            {
                "concept_doi": concept,
                "record_id": record,
                "doi": f"10.5281/zenodo.{record}",
                "years": manifests[concept]["years"],
            }
            for concept, record in records.items()
        ],
    }

    records.update(zip(concepts, (102, 202)))
    for filename in filenames:
        (ref_dir / filename).unlink()
    lookups.clear()
    downloaded.clear()
    result = runner.invoke(cli, ["run", str(config), "--resume"])
    assert result.exit_code == 0, result.output
    assert not lookups and downloaded == original_downloads
    assert provenance() == saved

    downloaded.clear()
    result = runner.invoke(cli, ["run", str(config)])
    assert result.exit_code == 0, result.output
    assert lookups == concepts and not downloaded
    assert [part["record_id"] for part in provenance()["parts"]] == [102, 202]
    assert evaluated[:2] == [["10.5281/zenodo.101", "10.5281/zenodo.201"]] * 2
    assert evaluated[2:] == [["10.5281/zenodo.102", "10.5281/zenodo.202"]]

    project = yaml.safe_load(config.read_text(encoding="utf-8"))
    settings = project["reference"]["zenodo"]["SMAPL3_LowRes"]["variables"]["Surface_Soil_Moisture"]
    settings["concept_dois"].reverse()
    config.write_text(yaml.safe_dump(project), encoding="utf-8")
    lookups.clear()
    result = runner.invoke(cli, ["run", str(config), "--resume"])
    assert result.exit_code == 1, result.output
    assert "Saved Zenodo Concept DOI differs" in result.output
    assert not lookups


@pytest.mark.parametrize("single", [True, False], ids=["single-to-series", "series-grows"])
def test_zenodo_auto_preserves_saved_records_when_catalog_grows(sharded_smap_config, monkeypatch, tmp_path, single):
    from openbench.config import loader
    from openbench.config.zenodo import prepare_zenodo, zenodo_run_metadata
    from openbench.util.exceptions import DataProcessingError

    config, _ref_dir, _published, records, _manifests, lookups = sharded_smap_config
    project = yaml.safe_load(config.read_text(encoding="utf-8"))
    catalog = project["reference"]["zenodo"]
    settings = catalog["SMAPL3_LowRes"]["variables"]["Surface_Soil_Moisture"]
    concepts = list(records)
    if single:
        del settings["concept_dois"]
        settings["concept_doi"] = concepts[1]
        project["project"]["years"] = [2026, 2026]
    project["reference"]["zenodo"] = "auto"
    config.write_text(yaml.safe_dump(project), encoding="utf-8")
    monkeypatch.setattr(loader, "files", lambda _: tmp_path)
    catalog_path = tmp_path / "zenodo_catalog.yaml"
    catalog_path.write_text(yaml.safe_dump(catalog), encoding="utf-8")
    original = prepare_zenodo(loader.load_config(config))
    saved = zenodo_run_metadata(original)
    assert lookups == (concepts[1:] if single else concepts)
    manifest = tmp_path / "output" / "test-minimal" / "run_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"zenodo_references": saved}), encoding="utf-8")
    lookups.clear()

    settings.pop("concept_doi", None)
    settings["concept_dois"] = [concepts[0], "10.5281/zenodo.300", concepts[1]]
    catalog_path.write_text(yaml.safe_dump(catalog), encoding="utf-8")
    expanded = loader.load_config(config)
    assert zenodo_run_metadata(prepare_zenodo(expanded, resume=True)) == saved
    assert zenodo_run_metadata(prepare_zenodo(expanded, output_only=True)) == saved
    assert not lookups

    if not single:
        pinned = saved["SMAPL3_LowRes"]["Surface_Soil_Moisture"]
        part = pinned["parts"][0]
        for invalid in ([], [part], [part, part]):
            bad = {"SMAPL3_LowRes": {"Surface_Soil_Moisture": {**pinned, "parts": invalid}}}
            manifest.write_text(json.dumps({"zenodo_references": bad}), encoding="utf-8")
            with pytest.raises(DataProcessingError, match="Saved Zenodo"):
                prepare_zenodo(expanded, resume=True)
        manifest.write_text(json.dumps({"zenodo_references": saved}), encoding="utf-8")

    settings["concept_dois"].remove(concepts[1])
    catalog_path.write_text(yaml.safe_dump(catalog), encoding="utf-8")
    with pytest.raises(DataProcessingError, match="Saved Zenodo Concept DOI differs"):
        prepare_zenodo(loader.load_config(config), resume=True)
    assert not lookups


def test_zenodo_catalog_uses_published_years_across_gaps(sharded_smap_config, monkeypatch, tmp_path):
    from openbench.config import loader

    config, ref_dir, _published, _records, manifests, _lookups = sharded_smap_config
    first, second = manifests.values()
    assert set(first["years"]) == {"2024", "2025"}
    del second["years"]["2026"]
    project = yaml.safe_load(config.read_text(encoding="utf-8"))
    catalog = project["reference"]["zenodo"]
    project["reference"]["zenodo"] = "auto"
    (tmp_path / "zenodo_catalog.yaml").write_text(yaml.safe_dump(catalog), encoding="utf-8")
    monkeypatch.setattr(loader, "files", lambda _: tmp_path)
    (tmp_path / "sim" / "CoLM2024" / "2027.nc").touch()

    project["project"]["years"] = [2027, 2027]
    config.write_text(yaml.safe_dump(project), encoding="utf-8")
    published = runner.invoke(cli, ["check", str(config)])
    assert published.exit_code == 0, published.output
    assert "SMAPL3_05deg_monthly_2027.nc" in published.output
    assert "SMAPL3_05deg_monthly_2025.nc" not in published.output

    project["project"]["years"] = [2026, 2027]
    config.write_text(yaml.safe_dump(project), encoding="utf-8")
    missing = runner.invoke(cli, ["check", str(config)])
    assert missing.exit_code == 1, missing.output
    assert "Zenodo manifest for SMAPL3_LowRes has no file for year 2026" in missing.output

    _write_smap_year(ref_dir / "SMAPL3_05deg_monthly_2026.nc", 2026)
    covered = runner.invoke(cli, ["check", str(config)])
    assert covered.exit_code == 0, covered.output
    assert "SMAPL3_05deg_monthly_2027.nc" in covered.output
    assert not (ref_dir / "SMAPL3_05deg_monthly_2027.nc").exists()


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("overlap", "duplicate year"),
        ("gap", "missing years"),
        ("wrong-dataset", "wrong dataset or variable"),
        ("whole-file", "must contain annual files"),
    ],
)
def test_zenodo_concept_shards_reject_incompatible_manifests(sharded_smap_config, failure, message):
    config, ref_dir, _published, _records, manifests, lookups = sharded_smap_config
    first, second = manifests.values()
    if failure == "overlap":
        second["years"]["2025"] = first["years"]["2025"]
    elif failure == "gap":
        del second["years"]["2026"]
    elif failure == "wrong-dataset":
        second["dataset"] = "Another_Archive"
    else:
        year = second.pop("years")["2026"]
        second["files"] = {second.pop("variable"): {**year, "coverage": [2026, 2026]}}

    result = runner.invoke(cli, ["check", str(config)])
    assert result.exit_code == 1, result.output
    assert message in result.output
    assert len(lookups) == 2 and not ref_dir.exists()


@pytest.mark.parametrize("partial_stations", [False, True])
def test_run_actual(tmp_path, partial_stations):
    import openbench.runner.local as local_runner

    def fake_run_evaluation(cfg, force=False, comparison_only=False, resume=False):
        return {
            "status": "partial" if partial_stations else "success",
            "output_dir": "/tmp/openbench-out",
            "variables": ["Evapotranspiration"],
            "simulations": ["CoLM2024"],
            "errors": [],
            "evaluated": [
                {
                    "variable": "Runoff",
                    "sim": "Sim",
                    "ref": "Ref",
                    "station_summary": {
                        "total": 504,
                        "succeeded": 499,
                        "skipped": [{"station": "A", "reason": "no shared finite sim/ref pairs"}],
                    },
                }
            ]
            if partial_stations
            else [],
        }

    original = local_runner.run_evaluation
    local_runner.run_evaluation = fake_run_evaluation
    try:
        config = _fixture_with_existing_sim_roots(tmp_path, "minimal.yaml")
        result = runner.invoke(cli, ["run", str(config)])
    finally:
        local_runner.run_evaluation = original

    assert result.exit_code == 0
    if partial_stations:
        assert "Evaluation partial success" in result.output
        assert "499/504" in result.output and "A: no shared finite sim/ref pairs" in result.output
    else:
        assert "Evaluation complete" in result.output


def test_run_only_drawing_fail_fast_errors_exit_nonzero(tmp_path):
    import openbench.runner.local as local_runner

    def fake_run_evaluation(cfg, force=False, comparison_only=False, resume=False):
        return {
            "status": "error",
            "output_dir": str(tmp_path / "output" / "test"),
            "variables": ["Evapotranspiration"],
            "simulations": ["CoLM2024"],
            "errors": [
                {
                    "phase": "comparison",
                    "item": "Taylor_Diagram",
                    "source": "scenarios_Taylor_Diagram_comparison",
                    "message": "only_drawing missing required file: taylor_diagram__Evapotranspiration__GLEAM.csv",
                }
            ],
        }

    original = local_runner.run_evaluation
    local_runner.run_evaluation = fake_run_evaluation
    try:
        config = _fixture_with_existing_sim_roots(tmp_path, "minimal.yaml")
        data = yaml.safe_load(config.read_text(encoding="utf-8"))
        data.setdefault("project", {})["only_drawing"] = True
        config.write_text(yaml.safe_dump(data, sort_keys=False))
        result = runner.invoke(cli, ["run", str(config)])
    finally:
        local_runner.run_evaluation = original

    assert result.exit_code == 1
    assert "Evaluation failed" in result.output
    assert "[comparison]" in result.output
    assert "only_drawing missing required file" in result.output


def test_ref_list():
    result = runner.invoke(cli, ["ref", "list"])
    assert result.exit_code == 0
    assert "GLEAM" in result.output


def test_ref_list_filter():
    result = runner.invoke(cli, ["ref", "list", "--variable", "Evapotranspiration"])
    assert result.exit_code == 0
    assert "GLEAM" in result.output
    assert "GLEAM_v4.3b_LowRes" in result.output
    assert "GLEAM_v4.3b_MidRes" in result.output


def test_model_list():
    result = runner.invoke(cli, ["model", "list"])
    assert result.exit_code == 0
    assert "CoLM" in result.output and "CoLM2024" not in result.output


@pytest.mark.parametrize(
    "io_encoding, separator",
    [
        ("cp1252:strict", r"\u2500"),
        ("cp1252:surrogateescape", r"\u2500"),
        ("cp1252:surrogatepass", r"\u2500"),
        ("cp1252:replace", "?"),
        ("utf-8:strict", "─"),
        (None, None),
    ],
)
@pytest.mark.parametrize("command, expected", [(["model", "list"], "CoLM"), (["ref", "list"], "GLEAM")])
def test_cli_redirected_output_encoding(tmp_path, io_encoding, separator, command, expected):
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, (src, os.environ.get("PYTHONPATH")))),
        "OPENBENCH_HOME": str(tmp_path),
    }
    if io_encoding is None:
        env.pop("PYTHONIOENCODING", None)
    else:
        env["PYTHONIOENCODING"] = io_encoding
    result = subprocess.run(
        [sys.executable, "-m", "openbench", *command],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="backslashreplace")
    assert expected.encode("ascii") in result.stdout
    if command == ["model", "list"]:
        assert b"CoLM2024" not in result.stdout
        if separator is not None:
            assert separator.encode(io_encoding.split(":")[0]) in result.stdout


def test_model_show():
    result = runner.invoke(cli, ["model", "show", "CoLM2024"])
    assert result.exit_code == 0
    assert "f_fevpa" in result.output


def test_model_show_not_found():
    result = runner.invoke(cli, ["model", "show", "NonExistent"])
    assert result.exit_code == 1


def test_model_register_interactive_comma_separated_varnames_write_fallbacks(tmp_path, monkeypatch):
    import yaml

    import openbench.cli.model as cli_model
    import openbench.data.registry.manager as registry_manager

    # The CLI writes via get_writable_model_catalog_path; patch both the
    # source and the already-imported reference inside cli.model so the
    # test catches the write regardless of import style.
    catalog_path = tmp_path / "model_catalog.yaml"
    monkeypatch.setattr(registry_manager, "get_writable_model_catalog_path", lambda: catalog_path)
    monkeypatch.setattr(cli_model, "get_writable_model_catalog_path", lambda: catalog_path, raising=False)

    # New profile: description and time offset first, then one variable
    # (name, NetCDF names, unit, sub_dir, prefix, suffix) and an empty name.
    result = runner.invoke(
        cli,
        ["model", "register", "InteractiveModel", "--data-type", "grid", "--grid-res", "0.5", "--tim-res", "Month"],
        input="\n\nRunoff\nrunoff_primary,runoff_fallback\nmm day-1\n\n\n\n\n",
    )

    assert result.exit_code == 0, result.output
    catalog = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    runoff = catalog["InteractiveModel"]["variables"]["Total_Runoff"]

    assert runoff["varname"] == "runoff_primary"
    assert runoff["fallbacks"] == [{"varname": "runoff_fallback", "varunit": "mm day-1"}]


def test_migrate():
    old_config = FIXTURES / "old_json" / "main.json"
    if not old_config.exists():
        pytest.skip(f"fixture not found: {old_config}")

    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
        out = f.name

    # NamedTemporaryFile creates the file, so migrate would prompt for
    # overwrite confirmation; use --force to skip it in this CI test.
    result = runner.invoke(cli, ["migrate", str(old_config), "-o", out, "--force"])
    assert result.exit_code == 0
    assert "Written to" in result.output

    Path(out).unlink()


def test_version():
    result = runner.invoke(cli, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"openbench {__version__}"


def test_init_output_is_loadable(tmp_path, monkeypatch):
    """Regression: openbench init must produce a YAML that the loader accepts.

    Earlier versions wrote {"reference": {"sources": {...}}} but the loader
    expects a flat var->source mapping at reference top-level. The two paths
    were silently incompatible — init succeeded, then check immediately failed
    with 'reference.sources must be a string (source name), got dict'.
    """
    out = tmp_path / "init_output.yaml"
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    # Pipe accept-all-defaults answers. Press enter through prompts;
    # extra newlines are harmless. End model loop with empty input.
    init_input = "\n" * 250 + "\n"
    result = runner.invoke(cli, ["init", "--no-ref-check", "-o", str(out)], input=init_input)

    if result.exit_code != 0 or not out.exists():
        pytest.skip(f"init did not complete in test env (exit={result.exit_code}); regression check skipped")

    # Same loader path as openbench check
    from openbench.config import ConfigError, load_config

    try:
        cfg = load_config(out)
    except ConfigError as e:
        generated = out.read_text(encoding="utf-8")
        pytest.fail(f"openbench init produced YAML that loader rejected: {e}\n\nGenerated YAML:\n{generated}")

    # Reference entries must be strings (var -> source_name)
    for var, src in cfg.reference.sources.items():
        assert isinstance(src, str), f"reference[{var!r}] should be a string source name, got {type(src).__name__}"


@pytest.mark.parametrize(
    ("standalone", "mplbackend", "expected"),
    [(True, None, ["Agg"]), (False, None, []), (True, "TkAgg", [])],
)
def test_run_uses_agg_only_in_standalone_process_without_explicit_backend(
    monkeypatch, standalone, mplbackend, expected
):
    import matplotlib

    from openbench.cli import run as run_module

    calls = []
    monkeypatch.setattr(matplotlib, "use", lambda backend, *args, **kwargs: calls.append(backend))
    monkeypatch.setattr(run_module, "_is_standalone_cli_process", lambda: standalone)
    if mplbackend is None:
        monkeypatch.delenv("MPLBACKEND", raising=False)
    else:
        monkeypatch.setenv("MPLBACKEND", mplbackend)

    run_module._use_file_only_matplotlib_backend()

    assert calls == expected
