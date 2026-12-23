"""Explicit station assignments replace geographic allocation only for the configured case."""

import pytest
import xarray as xr

from openbench.cli._check_headers import header_cache
from openbench.cli.check import _simulation_findings
from openbench.config.schema import EvaluationConfig, OpenBenchConfig, ProjectConfig, ReferenceConfig, SimulationEntry
from openbench.data.registry.manager import RegistryManager


def _field(folder, year, ids):
    xr.Dataset(
        {"q": (("time", "ncells"), [[1, 2]]), "reach_id": ("ncells", ids)},
        coords={
            "time": ("time", [0], {"units": f"days since {year}-01-01"}),
            "clat": ("ncells", ids, {"units": "degrees_north"}),
            "clon": ("ncells", ids, {"units": "degrees_east"}),
        },
    ).to_netcdf(folder / f"q_{year}.nc")


@pytest.fixture
def check_case(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    registry = RegistryManager(user_dir=tmp_path / "registry")
    for year in range(2001, 2006):
        _field(tmp_path, year, [11, 12] if year % 2 else [12, 11])
    mapping = tmp_path / "ids.csv"
    mapping.write_text("reference,ID,native_id\nOpenBench_Streamflow_Daily,001,11\n")
    cfg = OpenBenchConfig(
        ProjectConfig("river", str(tmp_path / "results"), [2001, 2005], tim_res="Day"),
        EvaluationConfig(["Streamflow"]),
        ReferenceConfig(sources={"Streamflow": "OpenBench_Streamflow_Daily"}),
        {
            "case": SimulationEntry(
                "river",
                str(tmp_path),
                prefix="q_",
                data_groupby="Year",
                grid_res=0.25,
                variables={
                    "Streamflow": {"varname": "q", "station_mapping": {"file": mapping.name, "id_var": "reach_id"}}
                },
            )
        },
    )

    def errors(mode):
        return _simulation_findings(cfg, registry, comparison_only=False, mode=mode)["case"]["errors"]

    return errors


def test_check_by_id_allows_reordered_cells_and_respects_header_sample(check_case, tmp_path):
    assert not check_case("deep")
    _field(tmp_path, 2002, [12, 13])
    assert not check_case("quick")
    assert any("q_2002.nc" in error for error in check_case("deep"))


@pytest.mark.parametrize("mode", ["quick", "deep"])
def test_mapping_targets_participate_in_header_cache_key(check_case, tmp_path, mode):
    with header_cache():
        assert not check_case(mode)
        (tmp_path / "ids.csv").write_text("reference,ID,native_id\nOpenBench_Streamflow_Daily,001,99\n")
        assert any("q_2001.nc" in error for error in check_case(mode))


def test_mapping_error_is_a_finding(check_case, tmp_path):
    (tmp_path / "ids.csv").unlink()
    assert any("ids.csv" in error for error in check_case("quick"))


def test_explicit_native_field_never_falls_back_to_item_name(check_case, tmp_path):
    path = tmp_path / "q_2001.nc"
    with xr.open_dataset(path) as ds:
        data = ds.load()
    data.rename(q="Q").to_netcdf(path)
    assert not check_case("deep")
    data.rename(q="Streamflow").to_netcdf(path)
    assert any("q_2001.nc" in error for error in check_case("quick"))
