"""Offline previews must stay cheap even with a full reference tree."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from openbench.cli.init_cmd import _format_reference_choice, _validate_selected_reference_data
from openbench.data import file_lookup, path_guidance
from openbench.data.registry.schema import VariableMapping


def test_catalog_reads_reference_setting_once_per_load(tmp_path, monkeypatch):
    from openbench.data.registry import manager

    monkeypatch.delenv("OPENBENCH_REF_ROOT", raising=False)
    roots = iter([str(tmp_path / "first"), str(tmp_path / "second")])
    monkeypatch.setattr(manager, "resolve_reference_root", lambda: next(roots))
    for folder in ("first", "second"):
        registry = manager.RegistryManager(user_dir=tmp_path / "empty")
        for name in ("CLARA_3_LowRes", "SMAPL3_LowRes"):
            assert Path(registry.get_reference(name).root_dir).is_relative_to(tmp_path / folder)


def test_root_guidance_stops_at_dataset_folders(tmp_path, monkeypatch):
    root = tmp_path / "Reference"
    target = root / "Grid/LowRes/Water/Precipitation/Product"
    station = root / "Station/Heat/GEBA"
    for folder in (target, station, root / "Grid/LowRes/Composite/FLUXCOM", target.parent / ".cache"):
        folder.mkdir(parents=True)
    (station / "station.nc").touch()
    stations = root / "Station/Water/Streamflow"
    for variant in ("Daily", "Monthly"):
        (stations / variant).mkdir(parents=True)
    assert path_guidance.suggest_reference_root(tmp_path) == root
    assert path_guidance.suggest_reference_root(root) is None
    for wrong in (target, target.parent, root / "Grid/LowRes", root / "Grid", station, root / "Station"):
        assert path_guidance.suggest_reference_root(wrong) == root

    scandir = path_guidance.os.scandir

    def guarded(path):
        assert Path(path) not in (
            target,
            stations / "Daily",
            stations / "Monthly",
            root / "Grid/LowRes/Composite/FLUXCOM",
        )
        return scandir(path)

    monkeypatch.setattr(path_guidance.os, "scandir", guarded)
    assert path_guidance.reference_overview(root) == {
        "Grid/LowRes": 2,
        "Grid/MidRes": 0,
        "Grid/HigRes": 0,
        "Station": 3,
    }


@pytest.fixture
def grid(tmp_path, monkeypatch):
    root = tmp_path / "grid"
    root.mkdir()
    monkeypatch.setattr(file_lookup, "variable_names", lambda *_: pytest.fail("init read a reference header"))
    mapping = VariableMapping(varname="pr", varunit="", prefix="pr_", suffix="", prefix_fallback=["_alt_"])
    return SimpleNamespace(
        name="Product",
        root_dir=str(root),
        variables={"Precipitation": mapping},
        data_type="grid",
        data_groupby="Year",
        years=[1990, 2020],
    )


def test_reference_menu_caches_filenames_without_opening_headers(grid, monkeypatch):
    tmp_path = Path(grid.root_dir)
    mapping = grid.variables["Precipitation"]
    options = {"concept": "placeholder"}
    preview = path_guidance.reference_availability
    years = (2000, 2001)
    assert preview(grid, mapping, years, None, {}) == "Unavailable"
    assert preview(grid, mapping, years, options, {}) == "Zenodo"
    (tmp_path / "pr_2000.nc").touch()
    assert preview(grid, mapping, years, None, {}) == "Partial"
    assert preview(grid, mapping, years, options, {}) == "Partial + Zenodo"
    (tmp_path / "pr_2001.nc4").touch()
    (tmp_path / "pr_alt_2001.nc").touch()
    cache = {}
    assert preview(grid, mapping, years, options, cache) == "Local"
    _validate_selected_reference_data({"Precipitation": grid}, years)
    monkeypatch.setattr(path_guidance.os, "scandir", lambda *_: pytest.fail("duplicate directory listing"))
    assert preview(grid, mapping, years, None, cache) == "Local"


def test_uncertain_previews_and_compute_defer_to_check(grid, monkeypatch):
    tmp_path = Path(grid.root_dir)
    mapping = grid.variables["Precipitation"]
    (tmp_path / "2000").mkdir()
    (tmp_path / "2000/pr_2000.nc").touch()
    preview = path_guidance.reference_availability
    assert preview(grid, mapping, (2000, 2001), None, {}) == "Unknown"
    mapping.compute = "ds['part1'] + ds['part2']"
    _validate_selected_reference_data({"Precipitation": grid}, (2000, 2001))
    grid.data_type = "stn"
    grid._corrected_wse_from = "raw"
    monkeypatch.setattr("openbench.cli.check._corrected_wse_field_errors", lambda *_: pytest.fail("full station scan"))
    _validate_selected_reference_data({"Precipitation": grid}, (2000, 2001))


def test_offline_zenodo_previews_accept_aliases_and_mixed_case(tmp_path, monkeypatch):
    from openbench.config.loader import load_zenodo_catalog
    from openbench.data.registry import RegistryManager

    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    registry = RegistryManager(user_dir=tmp_path / "user")
    catalog = load_zenodo_catalog()
    sources = {
        "surface_soil_moisture": "SMAPL3_LowRes",
        "total_runoff": "ERA5LAND_LowRes",
        "Runoff": "ERA5LAND_LowRes",
        "Sensible_Heat_Flux": "ERA5LAND_LowRes",
    }
    years = (2018, 2019)
    statuses = path_guidance.reference_statuses(registry, sources, years)
    assert statuses.keys() == sources.keys()
    for variable, name in sources.items():
        ref = registry.get_reference(name)
        assert statuses[variable][name] == "Zenodo"
        assert "[Zenodo]" in _format_reference_choice(ref, variable, catalog=catalog)
        assert "[Zenodo]" in _format_reference_choice(ref, variable, catalog=catalog, years=years, cache={})
        assert _validate_selected_reference_data({variable: ref}, years, catalog=catalog)


def test_reference_preview_honors_explicit_grid_overrides(tmp_path, monkeypatch):
    from openbench.data.registry import RegistryManager

    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    registry = RegistryManager(user_dir=tmp_path / "user")
    name, variable = "ERA5LAND_LowRes", "Surface_Wind_Speed"

    def preview(override):
        statuses = path_guidance.reference_statuses(registry, [variable], (2018, 2019), overrides={name: override})
        return statuses[variable][name]

    assert preview({}) == "Zenodo"
    assert preview({"grid_res": 0.5}) == "Zenodo"
    assert preview({"grid_res": 0.25}) == "Unavailable"
    assert preview({"variables": {variable: {"grid_res": 0.25}}}) == "Unavailable"
    assert preview({"grid_res": 0.25, "variables": {variable: {"grid_res": 0.5}}}) == "Unavailable"


def test_init_import_does_not_start_evaluation_engines():
    import os
    import subprocess
    import sys

    # A separate editable install may point at another worktree.
    src = str(Path(__file__).resolve().parents[1] / "src")
    pythonpath = os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")]))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import openbench.cli.init_cmd
assert "openbench.core.evaluation" not in sys.modules
assert "openbench.core.comparison" not in sys.modules
assert "scipy.stats" not in sys.modules
from openbench import core
from openbench.core.evaluation import Evaluation_grid
assert core.Evaluation_grid is Evaluation_grid
assert core.Metrics is core.metrics
assert core.Scores is core.scores
for key in core.__all__:
    assert getattr(core, key) is not None
""",
        ],
        env={**os.environ, "PYTHONPATH": pythonpath},
        check=True,
    )
