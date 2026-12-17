"""A small station table should not start a process for every host CPU."""

from types import SimpleNamespace

import pytest

from openbench.config import adapter
from openbench.config.schema import EvaluationConfig, OpenBenchConfig, ProjectConfig, ReferenceConfig, SimulationEntry
from openbench.core import comparison
from openbench.core._comparison_common import CommonComparisonMixin
from openbench.runner.context import build_bridge_runtime_info


@pytest.mark.parametrize(
    "stations,budget,automatic,expected",
    [(1, 16, True, 1), (54, 16, True, 4), (54, 2, True, 2), (1888, 16, True, 16), (54, 16, False, 16)],
)
def test_station_budget_used_by_preprocessing_evaluation_and_comparison(
    monkeypatch, stations, budget, automatic, expected
):
    payload = dict(num_cores=budget, auto_num_cores=automatic, stn_list=range(stations), ref_data_type="stn")
    task = dict(
        bindings=SimpleNamespace(build_runtime_info_for=lambda *_: payload),
        ref_source="R",
        sim_source="S",
        var_name="Latent_Heat",
    )
    info = build_bridge_runtime_info(task)
    assert info["num_cores"] == expected
    assert payload["num_cores"] == budget

    calls = []

    def capture(n_jobs):
        calls.append(n_jobs)
        return lambda jobs: [fn(*args, **kwargs) for fn, args, kwargs in jobs]

    monkeypatch.setattr(comparison, "Parallel", capture)
    handler = CommonComparisonMixin()
    handler.num_cores = budget
    handler.auto_num_cores = automatic
    assert handler._run_parallel_or_serial((int, (i,), {}) for i in range(stations)) == list(range(stations))
    assert calls == ([] if expected == 1 else [expected])
    assert handler.num_cores == budget


@pytest.mark.parametrize("requested,expected", [(None, 4), (0, 4), (8, 8), (16, 16)])
def test_requested_cores_reach_station_bridge(tmp_path, monkeypatch, requested, expected):
    # The final 16 rows are outside the evaluation period.
    station_csv = tmp_path / "stations.csv"
    station_csv.write_text(
        "ID,sim_lon,sim_lat,use_syear,use_eyear,sim_dir\n"
        + "".join(f"S{i},0,0,{2004 if i < 54 else 2006},2008,S{i}.nc\n" for i in range(70)),
        encoding="utf-8",
    )

    cfg = OpenBenchConfig(
        project=ProjectConfig(name="auto", output_dir=str(tmp_path), years=[2004, 2005], num_cores=requested),
        evaluation=EvaluationConfig(variables=["Latent_Heat"]),
        reference=ReferenceConfig(sources={"Latent_Heat": "ERA5LAND_MidRes"}),
        simulation={
            "Case": SimulationEntry(
                model="CoLM2024", root_dir=str(tmp_path), data_type="stn", tim_res="Month", fulllist=str(station_csv)
            )
        },
    )
    monkeypatch.setattr(adapter, "effective_cpu_count", lambda *_: 16)
    bindings = adapter.build_runner_bindings(cfg)
    task = dict(bindings=bindings, ref_source="ERA5LAND_MidRes", sim_source="Case", var_name="Latent_Heat")
    info = build_bridge_runtime_info(task)
    assert len(info["stn_list"]) == 54
    assert info["num_cores"] == expected
    assert bindings.namelists.main["general"]["num_cores"] == (requested or 16)


@pytest.mark.parametrize("missing", [True, False])
def test_streamflow_pool_falls_back_for_unsupported_executor(monkeypatch, missing):
    from openbench.data import _station_pool as pool

    def unsupported(**kwargs):
        raise ValueError("worker count exceeds the platform limit")

    monkeypatch.setattr(pool, "ProcessPoolExecutor", None if missing else unsupported)
    monkeypatch.setattr(pool, "effective_n_jobs", lambda n: n)
    with pool.station_preprocessing_pool("Streamflow", 4):
        run = pool.preprocessing_parallel(lambda **kw: pytest.fail("unexpected second pool"), -1)
        assert run([(int, ("2",), {})]) == [2]
        with pytest.raises(ValueError, match="invalid literal"):
            run([(int, ("bad input",), {})])
