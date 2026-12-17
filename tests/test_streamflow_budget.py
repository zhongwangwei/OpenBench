"""Memory limits apply to the station workflow, not unrelated grid evaluations."""

import logging
from types import SimpleNamespace

import pytest

from openbench.data import _system_resources as resources
from openbench.runner.context import build_bridge_runtime_info


@pytest.fixture(autouse=True)
def _isolate_container_limits(monkeypatch, tmp_path):
    monkeypatch.setattr(resources, "_CGROUP_ROOT", tmp_path / "no-cgroup")
    monkeypatch.setattr(resources, "_SELF_MOUNTINFO", tmp_path / "no-mountinfo")


def _task(variable="Streamflow", *, workers=24, automatic=True, stations=1888):
    payload = dict(num_cores=workers, auto_num_cores=automatic, sim_data_type="grid", ref_data_type="grid")
    if stations is not None:
        payload.update(ref_data_type="stn", stn_list=range(stations))
    return dict(
        bindings=SimpleNamespace(build_runtime_info_for=lambda *_: payload),
        ref_source="GRDC",
        sim_source="CaMa",
        var_name=variable,
    )


def _memory(monkeypatch, gib):
    monkeypatch.setattr(
        resources, "psutil", SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=gib * 1024**3))
    )


@pytest.mark.parametrize("gib,expected", [(64, 4), (8, 4), (7.9, 2), (5, 2), (4.9, 1), (0.1, 1)])
def test_streamflow_budget_uses_available_memory_and_cpu_count(monkeypatch, gib, expected):
    _memory(monkeypatch, gib)
    assert build_bridge_runtime_info(_task())["num_cores"] == expected
    assert build_bridge_runtime_info(_task("streamflow", workers=2))["num_cores"] == min(2, expected)
    assert build_bridge_runtime_info(_task(stations=12))["num_cores"] == 1
    assert build_bridge_runtime_info(_task(stations=None))["num_cores"] == 24
    assert build_bridge_runtime_info(_task("Latent_Heat"))["num_cores"] == 24


def test_missing_memory_info_uses_conservative_station_budget(monkeypatch):
    monkeypatch.setattr(resources, "psutil", None)
    assert build_bridge_runtime_info(_task())["num_cores"] == 2
    monkeypatch.setattr(resources, "psutil", SimpleNamespace(virtual_memory=lambda: 1 / 0))
    assert build_bridge_runtime_info(_task())["num_cores"] == 2


def test_override_is_preserved_and_warning_only_emitted_once_per_task(monkeypatch, caplog):
    _memory(monkeypatch, 6)
    task = _task(workers=8, automatic=False)
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            assert build_bridge_runtime_info(task)["num_cores"] == 8
        assert build_bridge_runtime_info(_task(workers=2, automatic=False))["num_cores"] == 2
    assert sum("Streamflow" in r.message and "--cores 2" in r.message for r in caplog.records) == 1


def test_streamflow_comparison_uses_same_worker_limit(monkeypatch):
    from openbench.core import comparison
    from openbench.core._comparison_common import CommonComparisonMixin

    calls = []
    _memory(monkeypatch, 6)

    def capture(n_jobs):
        calls.append(n_jobs)
        return lambda jobs: [fn(*args, **kwargs) for fn, args, kwargs in jobs]

    monkeypatch.setattr(comparison, "Parallel", capture)
    handler = CommonComparisonMixin()
    handler.auto_num_cores = True
    handler.num_cores = 16
    for item in ("Streamflow", "Latent_Heat"):
        handler._run_parallel_or_serial(((int, (i,), {}) for i in range(1888)), item=item)
    assert calls == [2, 16]


def test_preprocessing_closes_only_its_own_pool_even_on_error(monkeypatch):
    from concurrent.futures import Future

    from openbench.data import _station_pool as pool
    from openbench.data import processing

    events = []

    class FakePool:
        def __init__(self, max_workers, **kw):
            events.append(("start", max_workers))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            events.append("closed")

        def submit(self, func, *args, **kw):
            result = Future()
            try:
                result.set_result(func(*args, **kw))
            except Exception as exc:
                result.set_exception(exc)
            return result

    monkeypatch.setenv("JOBLIB_MULTIPROCESSING", "1")
    monkeypatch.setattr(pool, "effective_n_jobs", lambda n: n)
    monkeypatch.setattr(pool, "ProcessPoolExecutor", FakePool)
    with pytest.raises(ValueError, match="invalid literal"):
        with pool.station_preprocessing_pool("Streamflow", 4):
            assert pool.preprocessing_parallel(processing.Parallel, 4)([(int, ("1",), {})]) == [1]
            pool.preprocessing_parallel(processing.Parallel, 2)([(int, ("bad",), {})])
    with pool.station_preprocessing_pool("Streamflow", 1):
        assert pool.preprocessing_parallel(processing.Parallel, 1)([(int, ("1",), {})]) == [1]
    with pool.station_preprocessing_pool("Latent_Heat", 4):
        assert pool.preprocessing_parallel(processing.Parallel, 1)([(int, ("1",), {})]) == [1]
    assert events == [("start", 4), "closed"]


def test_pending_station_writes_finish_before_serial_retry():
    from concurrent.futures import Future

    from openbench.data._station_pool import _run_batches

    first, second = Future(), Future()
    first.set_exception(OSError("worker failed"))
    futures = iter((first, second))
    executor = SimpleNamespace(submit=lambda *args: next(futures))

    with pytest.raises(OSError, match="worker failed"):
        _run_batches(executor, 2, [(int, (), {})] * 3)
    assert second.cancelled()


@pytest.mark.parametrize("workers", [None, 0, -1])
def test_auto_sentinels_never_bypass_memory_limits(workers, monkeypatch):
    _memory(monkeypatch, 6)
    monkeypatch.setattr(resources, "effective_cpu_count", lambda: 12)
    assert build_bridge_runtime_info(_task(workers=workers, automatic=False))["num_cores"] == 2
    assert resources.auto_station_workers(workers, 64, item="Streamflow") == 2


@pytest.mark.parametrize("failure", ["disabled", "create", "submit"])
def test_pool_failure_forces_both_sources_serial_without_replaying_completed_jobs(monkeypatch, failure):
    from concurrent.futures import Future

    from openbench.data import _station_pool as pool

    calls = []
    events = []

    class Executor:
        def __init__(self, max_workers, **kwargs):
            assert failure != "disabled"
            if failure == "create":
                raise PermissionError("cannot create semaphore")
            assert max_workers == 2

        def __enter__(self):
            return self

        def __exit__(self, *args):
            events.append("closed")

        def submit(self, fn, i):
            events.append(i)
            if i > 1:
                raise OSError("cannot start worker")
            future = Future()
            future.set_result(fn(i))
            return future

    monkeypatch.setattr(pool, "effective_n_jobs", lambda n: n)
    monkeypatch.setattr(pool, "ProcessPoolExecutor", Executor)
    monkeypatch.setenv("JOBLIB_MULTIPROCESSING", "0" if failure == "disabled" else "1")
    _memory(monkeypatch, 6)
    monkeypatch.setattr(resources, "effective_cpu_count", lambda: 12)

    def job(i):
        calls.append(i)
        return i * 10

    with pool.station_preprocessing_pool("Streamflow", None):
        for n_jobs in (-1, 4):
            run = pool.preprocessing_parallel(lambda **kwargs: pytest.fail("shared pool"), n_jobs)
            assert run((job, (i,), {}) for i in range(1, 4)) == [10, 20, 30]
    assert calls == [1, 2, 3] * 2
    assert events == ([1, 2, "closed"] if failure == "submit" else [])


def test_pool_refills_from_first_completed_and_returns_input_order():
    from concurrent.futures import Future

    from openbench.data._station_pool import _run_batches

    class SlowFirst(Future):
        def result(self, timeout=None):
            assert self.done(), "waited for the first batch before refilling the free slot"
            return super().result(timeout=timeout)

    first = SlowFirst()

    def submit(fn, i):
        if i == 1:
            return first
        if i == 3:
            first.set_result(10)
        future = Future()
        future.set_result(i * 10)
        return future

    assert _run_batches(SimpleNamespace(submit=submit), 2, [(int, (i,), {}) for i in range(1, 4)]) == [10, 20, 30]


@pytest.mark.parametrize("v1", [True, False])
def test_cgroup_available_memory_is_the_remaining_quota(tmp_path, monkeypatch, v1):
    _memory(monkeypatch, 64)
    monkeypatch.setattr(resources, "_CGROUP_ROOT", tmp_path)
    monkeypatch.setattr(resources, "_SELF_CGROUP", tmp_path / "membership")
    path = tmp_path / "memory" if v1 else tmp_path
    path.mkdir(exist_ok=True)
    (tmp_path / "membership").write_text("7:memory:/job\n" if v1 else "0::/job\n")
    limit, used = ("memory.limit_in_bytes", "memory.usage_in_bytes") if v1 else ("memory.max", "memory.current")
    (path / limit).write_text(str(12 * 1024**3))
    (path / used).write_text(str(6 * 1024**3))
    assert resources.streamflow_worker_limit() == 2
    child = path / "job"
    child.mkdir()
    (child / limit).write_text(str(4 * 1024**3))
    (child / used).write_text(str(3 * 1024**3))
    assert resources.streamflow_worker_limit() == 1
    (child / limit).write_text("max")
    (path / limit).write_text("max")
    assert resources.streamflow_worker_limit() == 4


@pytest.mark.parametrize(
    "workers,automatic,has_table,max_workers,gib,expected",
    [
        (None, False, False, None, 4, 1),
        (0, False, False, None, 4, 1),
        (-1, False, False, None, 4, 1),
        (16, True, False, None, 6, 2),
        (16, True, False, 1, 8, 1),
        (2, True, False, None, 8, 2),
        (8, False, False, None, 4, 8),
        (4, True, True, None, 4, 4),
    ],
)
def test_preprocessing_normalizes_legacy_worker_budget_before_processor_init(
    tmp_path, monkeypatch, workers, automatic, has_table, max_workers, gib, expected
):
    from contextlib import nullcontext

    from openbench.data import _station_pool, processing
    from openbench.runner import preprocessing

    _memory(monkeypatch, gib)
    monkeypatch.setattr(_station_pool, "station_preprocessing_pool", lambda *args: nullcontext())
    seen = []

    class Processor:
        station_extraction_uses_yearly_files = True

        def __init__(self, info):
            seen.append(info["num_cores"])

        def prepare_source(self, side):
            seen.append(side)

    monkeypatch.setattr(processing, "DatasetProcessing", Processor)
    task = {"var_name": "Streamflow", "ref_source": "GRDC", "sim_source": "Sim"}
    errors = preprocessing.preprocess_variable(
        "Streamflow",
        [task],
        unified_mask=False,
        time_alignment="intersection",
        max_workers=max_workers,
        build_bridge_runtime_info_fn=lambda task: dict(
            casedir=str(tmp_path),
            ref_data_type="stn",
            sim_data_type="grid",
            num_cores=workers,
            auto_num_cores=automatic,
            **({"stn_list": range(1888)} if has_table else {}),
        ),
        make_phase_error_fn=lambda phase, message, **kw: {"phase": phase, "message": message},
        clone_or_link_ref_for_pair_fn=None,
        apply_unified_mask_fn=None,
    )
    assert not errors
    assert seen == [expected, "ref", "sim"]


@pytest.mark.parametrize("v1", [True, False])
@pytest.mark.parametrize("membership", ["/tenant/job/task", "/job/task", "/"])
def test_cgroup_memory_mount_roots_and_namespaces(tmp_path, monkeypatch, v1, membership):
    _memory(monkeypatch, 64)
    mount = tmp_path / "custom mount"
    mountinfo = tmp_path / "mountinfo"
    member = tmp_path / "membership"
    monkeypatch.setattr(resources, "_SELF_MOUNTINFO", mountinfo)
    monkeypatch.setattr(resources, "_SELF_CGROUP", member)
    member.write_text(("7:cpu,memory:" if v1 else "0::") + membership + "\n")
    escaped = str(mount).replace(" ", r"\040")
    fs = "cgroup cgroup rw,memory,cpu" if v1 else "cgroup2 cgroup rw"
    mountinfo.write_text(
        "malformed entry\n"
        f"30 12 0:27 /tenant {tmp_path}/cpu rw - cgroup cgroup rw,cpu\n"
        f"31 12 0:28 /tenant {escaped} rw shared:1 - {fs}\n"
    )
    limit, used = ("memory.limit_in_bytes", "memory.usage_in_bytes") if v1 else ("memory.max", "memory.current")
    child = mount if membership == "/" else mount / "job/task"
    child.mkdir(parents=True)
    (child / limit).write_text(str(9 * 1024**3))
    (child / used).write_text(str(3 * 1024**3))
    assert resources.streamflow_worker_limit() == 2
    # Usage changes must be reread even when the mount mapping is reused.
    (mount / limit).write_text(str(8 * 1024**3))
    (mount / used).write_text(str(6 * 1024**3))
    assert resources.streamflow_worker_limit() == 1
