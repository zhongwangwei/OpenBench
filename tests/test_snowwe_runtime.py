"""SnowWE registration, preview and evaluation must select the same station file."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import xarray as xr

from openbench.cli.check import reference_data_findings
from openbench.config import zenodo
from openbench.config.resolver import resolve_all_references
from openbench.config.runtime_info import GeneralInfoReader
from openbench.data.path_guidance import reference_availability, station_product_files
from openbench.data.registry.manager import get_registry
from tests.conftest import require_qt_widgets
from tests.test_zenodo_provenance import _project

NAME = "OpenBench_Snow_Water_Equivalent_Daily"
FIELD = "Snow_Water_Equivalent"


def _write(path, label):
    xr.Dataset(
        {FIELD: (("station", "time"), [[1.0, 2.0]], {"units": "mm"})},
        coords={
            "station_id": ("station", [label]),
            "lat": ("station", [60.0]),
            "lon": ("station", [24.0]),
            "time": pd.date_range("2010-01-01 12:00", periods=2),
        },
    ).to_netcdf(path)


@pytest.mark.parametrize("has_full,pin_dist", [(False, False), (True, False), (True, True)])
def test_snowwe_preview_check_and_runtime_agree(tmp_path, monkeypatch, has_full, pin_dist):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path / "ref"))
    ref = get_registry().get_reference(NAME)
    root = Path(ref.root_dir)
    root.mkdir(parents=True)
    dist, full = root / f"{NAME}_dist.nc", root / f"{NAME}_full.nc"
    _write(dist, "public")
    if has_full:
        _write(full, "local")
    mapping = ref.variables[FIELD]
    if pin_dist:
        mapping = replace(mapping, prefix=dist.stem)
    expected = full if has_full and not pin_dist else dist
    assert station_product_files(ref, mapping, root, root) == (expected,)
    assert reference_availability(ref, mapping, (2010, 2010), None, {}) == "Local"
    assert not reference_data_findings(ref, mapping, str(root), str(root), mode="deep", project_years=(2010, 2010))[0]

    reader = GeneralInfoReader.__new__(GeneralInfoReader)
    reader.ref_source, reader.item = NAME, FIELD
    reader.ref_data_type, reader.sim_data_type = "stn", "grid"
    reader.ref_dir, reader.ref_prefix, reader.ref_suffix = str(root), mapping.prefix, mapping.suffix
    reader.ref_fulllist, reader.ref_varname, reader.ref_tim_res = None, FIELD, ref.tim_res
    reader._read_and_merge_station_lists()
    assert reader.stn_list.ID.tolist() == ["local" if expected == full else "public"]
    assert Path(reader.stn_list.ref_dir.iloc[0]) == expected


def test_early_snowwe_years_only_have_local_full_data(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path / "ref"))
    ref = get_registry().get_reference(NAME)
    folder = Path(ref.root_dir)
    folder.mkdir(parents=True)
    mapping = ref.variables[FIELD]
    options = {"concept_doi": "10.5281/zenodo.25783283"}

    def preview():
        return reference_availability(ref, mapping, (1928, 1934), options, {})

    assert preview() == "No overlapping years"
    dist = folder / f"{NAME}_dist.nc"
    _write(dist, "demo")
    with xr.open_dataset(dist) as ds:
        data = ds.load().assign_coords(time=pd.to_datetime(["1928-01-01", "1935-03-22"]))
    data[FIELD][0, 0] = float("nan")
    data.to_netcdf(dist)
    assert preview() == "No overlapping years"
    data[FIELD][0, 0] = 3.0
    data.to_netcdf(folder / f"{NAME}_full.nc")
    assert preview() == "Local"


def test_full_added_after_download_does_not_inherit_dist_receipt(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path / "ref"))
    cfg = _project(tmp_path, NAME, [FIELD], [2010, 2010])
    registry = get_registry()
    (ref,) = resolve_all_references(cfg, registry, strict=True)
    _, _, _, directory = zenodo.effective_reference_layout(cfg, ref)
    root = Path(directory)
    assert tmp_path in root.parents
    root.mkdir(parents=True)
    dist = root / f"{NAME}_dist.nc"
    dist.touch()
    entry = {"record_id": 123}
    monkeypatch.setattr(zenodo, "read_receipt", lambda *_: {dist.name: entry})
    options = {"concept_doi": "10.5281/zenodo.123"}
    assert zenodo._local_catalog_version(cfg, ref, registry, options) == entry
    (root / f"{NAME}_full.nc").touch()
    assert zenodo._local_catalog_version(cfg, ref, registry, options) is None


def test_gui_checks_available_snowwe_variant(tmp_path):
    require_qt_widgets()
    from openbench.gui.data_validator import DataValidator

    _write(tmp_path / f"{NAME}_dist.nc", "public")
    config = dict(data_type="stn", data_groupby="single", root_dir=str(tmp_path), prefix=NAME + "_full", varname=FIELD)
    assert DataValidator().validate_source(FIELD, NAME, config, {}).is_valid
    (tmp_path / f"{NAME}_full.nc").write_bytes(b"corrupt full")
    assert not DataValidator().validate_source(FIELD, NAME, config, {}).is_valid


def test_remote_gui_uses_server_paths_for_both_candidates(monkeypatch):
    require_qt_widgets()
    from openbench.gui.data_validator import DataValidator, ValidationCheck

    gui = DataValidator(is_remote=True, ssh_manager=object(), remote_openbench_root="/shared")
    probes = []

    def exists(path):
        probes.append(path)
        return ValidationCheck("file_exists", path.endswith("_dist.nc"), path)

    monkeypatch.setattr(gui._validator, "check_file_exists", exists)
    config = dict(data_type="stn", root_dir="Reference", prefix=NAME + "_full")
    assert gui.validate_source(FIELD, NAME, config, {}).is_valid
    assert probes == [f"/shared/Reference/{NAME}_{edition}.nc" for edition in ("full", "dist")]
