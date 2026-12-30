"""Standard merged products defer station indexing until evaluation."""

import pytest
import xarray as xr
import yaml

from openbench.data.registry import scanner
from tests.conftest import require_qt_widgets


@pytest.fixture
def merged_product(tmp_path, monkeypatch):
    name = "OpenBench_Net_Radiation_Monthly"
    profile = scanner.get_reference_profile(name)
    monkeypatch.setattr(scanner, "_load_reference_profiles", lambda: {name: profile})
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    directory = tmp_path / profile["scan"]["root_sub_dir"]
    directory.mkdir(parents=True)
    xr.Dataset(
        {"Net_Radiation": (("station", "time"), [[1.0], [2.0]], {"units": "W m-2"})},
        coords={
            "station_id": ("station", ["01", "02"]),
            "lat": ("station", [12, 13]),
            "lon": ("station", [1, 2]),
            "time": [0],
        },
    ).to_netcdf(directory / f"{name}_full.nc")
    monkeypatch.setattr(scanner, "generate_station_list", lambda *args, **kwargs: pytest.fail("unnecessary CSV"))
    (group,) = scanner.scan_reference_directory(tmp_path)
    return group.variants["Station"]


def test_merged_product_registers_without_station_list(merged_product, tmp_path):
    variant = merged_product
    path = tmp_path / "products.yaml"
    for old_remote_list in ("", "/stale/remote.csv"):
        variant.remote_fulllist = old_remote_list
        scanner.register_scanned_datasets_batch([variant], catalog_path=path)
        entry = yaml.safe_load(path.read_text())[variant.registry_name]
        assert not entry.get("fulllist")
        binding = entry["variables"]["Net_Radiation"]
        assert binding["prefix"] == variant.registry_name + "_full"
        assert not binding.get("fulllist")
    assert not list(tmp_path.rglob("*.csv"))


@pytest.mark.parametrize("per_variable", [False, True])
def test_rescan_preserves_explicit_subset(merged_product, tmp_path, per_variable):
    subset = tmp_path / "subset.csv"
    subset.write_text("ID,SYEAR,EYEAR,LON,LAT,DIR\n")
    catalog = {}
    binding = {"fulllist": str(subset)}
    existing = {"variables": {"Net_Radiation": binding}} if per_variable else binding
    scanner._register_to_dict(merged_product, catalog, existing_descriptor=existing)
    result = catalog[merged_product.registry_name]
    if per_variable:
        result = result["variables"]["Net_Radiation"]
    assert result["fulllist"] == str(subset)


@pytest.fixture
def tower(tmp_path, monkeypatch, request):
    stem = getattr(request, "param", "OpenBench_Sensible_Heat_Daily_full")
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    directory = tmp_path / "Station/Energy/Sensible_Heat/MyTower"
    directory.mkdir(parents=True)
    xr.Dataset(
        {"H": (("time", "station"), [[1.0, 2.0], [3.0, 4.0]], {"units": "W m-2"})},
        coords={
            "station_id": ("station", ["001", "002"]),
            "lat": ("station", [12, 13]),
            "lon": ("station", [1, 2]),
            "time": ("time", [0, 1], {"units": "days since 2001-01-01"}),
        },
    ).to_netcdf(directory / f"{stem}.nc")
    monkeypatch.setattr(scanner, "generate_station_list", lambda *args, **kwargs: pytest.fail("unnecessary CSV"))
    (group,) = scanner.scan_reference_directory(tmp_path)
    return group.variants["Station"], stem


@pytest.mark.parametrize(
    "tower", ["OpenBench_Sensible_Heat_Daily_full", "OpenBench_Sensible_Heat_2011_Daily_full"], indirect=True
)
def test_register_new_merged_source(tower, tmp_path):
    variant, stem = tower
    path = tmp_path / "products.yaml"
    scanner.register_scanned_datasets_batch([variant], catalog_path=path)
    entry = yaml.safe_load(path.read_text())["MyTower"]
    assert not entry.get("fulllist")
    assert entry["data_groupby"].lower() == "single"
    assert entry["tim_res"] == "Day"
    assert "years" not in entry
    mapping = entry["variables"]["Sensible_Heat"]
    assert mapping["varname"] == "H"
    assert mapping["prefix"] == stem and not mapping.get("suffix")
    assert not list(tmp_path.rglob("*.csv"))


def test_remote_new_merged_source_skips_station_list(tower, monkeypatch, tmp_path):
    import io
    import json
    from contextlib import redirect_stdout

    require_qt_widgets()
    from openbench.gui.pages import _scan_worker

    def execute(_, script, **kwargs):
        with redirect_stdout(io.StringIO()) as stdout:
            exec(compile(script, "<remote>", "exec"), {})
        return json.loads(stdout.getvalue())

    monkeypatch.setattr("openbench.gui.remote_python.run_remote_python_json", execute)
    variant, stem = tower
    (group,) = _scan_worker.scan_reference_datasets_remote(
        object(), str(tmp_path), only_names={"MyTower"}, selected_variants=[variant]
    )
    scanned = group.variants["Station"]
    assert not scanned.remote_fulllist
    assert not _scan_worker.remote_scan_caveats([scanned])
    assert scanned.nc_inspections["Sensible_Heat"]["prefix"] == stem


def test_single_station_file_with_similar_name_does_not_skip_csv(tmp_path):
    xr.Dataset({"H": ("time", [1.0])}, coords={"time": [0], "lat": 10.0, "lon": 20.0}).to_netcdf(
        tmp_path / "OpenBench_Sensible_Heat_Daily_full.nc"
    )
    info = scanner.inspect_nc_file(tmp_path)
    assert info["detected_data_type"] == "stn"
    assert not info.get("merged_station")
    assert not info.get("prefix")


def test_enriched_registration_checks_ids_on_publication_only(tower, tmp_path):
    variant, stem = tower
    path = next(tmp_path.rglob(f"{stem}.nc"))
    data = xr.load_dataset(path)
    data.assign_coords(station_id=("station", ["001", "1"])).to_netcdf(path)
    variant.detected_data_groupby = "Single"
    variant.nc_inspections = {"Sensible_Heat": dict(scanner.inspect_nc_file(path.parent))}
    scanner._register_to_dict(variant, {})  # A client-only preview must not inspect server paths.
    catalog = tmp_path / "catalog.yaml"
    with pytest.raises(ValueError, match="duplicate station IDs"):
        scanner.register_scanned_datasets_batch([variant], catalog_path=catalog)
    assert not catalog.exists()


def test_gui_enrichment_shares_inspection_but_not_selection(tower, monkeypatch):
    require_qt_widgets()
    from openbench.gui.pages import _scan_worker

    variant, _ = tower
    variant.variables["Latent_Heat"] = variant.variables["Sensible_Heat"]
    variant.nc_inspections = {}
    original = scanner._inspect_nc_file
    opens = []

    def count(directory, **kwargs):
        opens.append(directory)
        return original(directory, **kwargs)

    monkeypatch.setattr(scanner, "_inspect_nc_file", count)
    _scan_worker.enrich_local_variant_metadata([variant], should_abort=lambda: False)
    assert len(opens) == 1
    variant.nc_inspections["Latent_Heat"]["varname"] = "LE"
    assert variant.nc_inspections["Sensible_Heat"]["varname"] == "H"


@pytest.mark.parametrize("remote", [False, True])
def test_gui_reports_skipped_duplicate_product_on_publication(tower, tmp_path, monkeypatch, remote):
    import io
    import json
    from contextlib import redirect_stdout
    from copy import deepcopy

    require_qt_widgets()
    from openbench.gui.pages import _scan_worker

    def execute(_, script, **kwargs):
        with redirect_stdout(io.StringIO()) as stdout:
            exec(compile(script, "<remote>", "exec"), {})
        return json.loads(stdout.getvalue())

    monkeypatch.setattr("openbench.gui.remote_python.run_remote_python_json", execute)
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "registry"))
    bad, stem = tower
    good = deepcopy(bad)
    good.name = "ValidTower"
    good.root_dir = str(tmp_path / "other")
    good.variables["Sensible_Heat"] = ""
    path = next(tmp_path.rglob(f"{stem}.nc"))
    data = xr.load_dataset(path)
    (tmp_path / "other").mkdir()
    data.to_netcdf(tmp_path / "other" / path.name)
    data.assign_coords(station_id=("station", ["001", "1"])).to_netcdf(path)
    _scan_worker.enrich_local_variant_metadata([bad, good], should_abort=lambda: False)
    worker = _scan_worker.RegisterScannedDatasetsWorker(
        [bad, good], ssh_manager=object() if remote else None, data_root=str(tmp_path)
    )
    results, errors, displayed = [], [], []
    worker.finished_with_result.connect(results.append)
    worker.failed.connect(errors.append)
    worker.run()
    assert not errors
    monkeypatch.setattr(_scan_worker, "show_scan_complete", lambda _, msg, details: displayed.extend([msg, details]))
    _scan_worker.show_registration_result(None, 2, results[0])
    assert "Registered/updated 1 dataset(s). Skipped 1." in displayed[0]
    assert "Skipped MyTower" in displayed[1] and "duplicate station IDs" in displayed[1]
