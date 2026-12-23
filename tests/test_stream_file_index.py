"""Check and preprocessing must respect stream boundaries, including cached year matches."""

from unittest.mock import patch

import pandas as pd
import pytest
import xarray as xr

from openbench.cli.check import _effective_sim_values, _simulation_data_years, _simulation_file_findings
from openbench.config.adapter import build_legacy_namelists
from openbench.config.loader import _build_simulation
from openbench.config.schema import EvaluationConfig, OpenBenchConfig, ProjectConfig, ReferenceConfig
from openbench.data import file_lookup
from openbench.data.processing import DatasetProcessing


@pytest.mark.parametrize("mode", ["quick", "deep"])
def test_direct_stream_missing_year_does_not_read_sibling(tmp_path, mode):
    other = tmp_path / "history"
    other.mkdir()
    for year, path in ((2001, tmp_path), (2002, other)):
        xr.Dataset({"q": ("time", [1.0])}, coords={"time": pd.date_range(str(year), periods=1)}).to_netcdf(
            path / f"output_{year}.nc"
        )
    name = "Surface_Albedo"
    entry = _build_simulation(
        {
            "case": dict(
                model="custom",
                root_dir=str(tmp_path),
                data_groupby="Year",
                streams={"diag": {"prefix": "output_"}, "history": {"prefix": "output_", "sub_dir": "history"}},
                variables={name: {"stream": "diag", "varname": "q", "varunit": "1"}},
            )
        }
    )["case"]
    cfg = OpenBenchConfig(
        ProjectConfig("case", str(tmp_path), [2001, 2002]), EvaluationConfig([name]), ReferenceConfig(), {"case": entry}
    )
    layout = _effective_sim_values(entry, None, name)
    errors, _ = _simulation_file_findings(layout, (2001, 2002), mode=mode, standard_varname=name)
    assert "2002" in " ".join(errors)
    assert _simulation_data_years(entry, layout, mode=mode) == [2001, 2001]
    _, _, sim = build_legacy_namelists(cfg)
    proc = object.__new__(DatasetProcessing)
    proc.__dict__.update(sim[name], sim_source="case")
    assert proc._find_data_files(str(tmp_path), "output_", 2002, "", "sim", ["q"]) == []
    assert proc._find_data_files(str(tmp_path), "output_", 2001, "", "sim", ["q"]) == [str(tmp_path / "output_2001.nc")]


@pytest.mark.parametrize("deps", [[], ["q"]])
def test_preindexed_matches_still_respect_named_stream(tmp_path, deps):
    sibling = str(tmp_path / "history" / "output_2002.nc")
    direct = str(tmp_path / "2002-01" / "output_2002.nc")
    files, _ = file_lookup.select_data_files(
        str(tmp_path),
        "output_",
        "",
        2002,
        stream="diag",
        named_matches={"output_": [sibling, direct]},
        dependencies=deps,
    )
    assert files == [direct]


@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("grouping", ["day", "year"])
def test_year_tasks_share_nested_inventory_only(tmp_path, monkeypatch, grouping, nested):
    proc = object.__new__(DatasetProcessing)
    proc.minyear, proc.maxyear = 2001, 2003
    proc.casedir, proc.num_cores = str(tmp_path), 1
    proc.sim_data_type, proc.ref_data_type = "grid", "stn"
    proc.sim_source, proc.sim_varname = "case", ["q"]
    proc.case_stream = "diag"
    expected = {}
    for year in range(2000, 2005):
        folder = tmp_path / f"{year}-01" if nested else tmp_path
        folder.mkdir(exist_ok=True)
        path = folder / f"q_{year}.nc"
        path.touch()
        expected[year] = [str(path)]
    seen = []

    def preprocess(self, folder, year, *args, **kwargs):
        for y in (year - 1, year, year + 1):
            assert self._find_data_files(folder, "q_", y, "", "sim", ["q"]) == expected[y]
        seen.append(year)

    monkeypatch.setattr(DatasetProcessing, "preprocess_yearly_files", preprocess)
    monkeypatch.setattr(DatasetProcessing, "check_all", preprocess)
    params = dict(
        data_dir=str(tmp_path),
        datasource="sim",
        prefix="q_",
        suffix="",
        varname=["q"],
        varunit="K",
        tim_res="D",
        data_groupby=grouping,
    )
    with patch.object(file_lookup, "netcdf_inventory", wraps=file_lookup.netcdf_inventory) as walk:
        proc.prepare_grid_data(params)
        assert seen == [2001, 2002, 2003]
        assert walk.call_count == int(nested)


def test_ignored_direct_filename_cannot_redirect_stream_to_sibling(tmp_path):
    # A non-data suffix matches the initial glob but fails the year/date syntax check.
    paths = [str(tmp_path / "output_2001_mask.nc"), str(tmp_path / "history" / "2001" / "output_.nc")]
    assert not file_lookup.year_file_paths(str(tmp_path), "output_", 2001, "", inventory=paths, stream="diag")
