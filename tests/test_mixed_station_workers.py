"""Keep local station evaluation independent of the distributed backend."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from openbench.util import parallel


def test_local_evaluation_does_not_start_distributed_imports():
    src = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from openbench.util.parallel import ParallelEngine
assert ParallelEngine("concurrent", max_workers=2).backend == "concurrent"
assert "dask.distributed" not in sys.modules
assert "distributed" not in sys.modules
""",
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])},
        check=True,
    )


@pytest.mark.parametrize("joblib", [True, False])
def test_unavailable_dask_falls_back_without_starting_a_cluster(monkeypatch, joblib):
    monkeypatch.setattr(parallel, "_HAS_JOBLIB", joblib)
    monkeypatch.setitem(sys.modules, "dask.distributed", None)
    expected = "joblib" if joblib else "concurrent"
    for backend in ["dask", "auto"]:
        engine = parallel.ParallelEngine(backend, max_workers=1)
        assert engine.backend == expected and engine.dask_client is None


def test_explicit_distributed_backend_still_maps_and_closes(monkeypatch):
    from types import ModuleType

    calls = []

    class Client:
        def __init__(self, **kwargs):
            calls.append(kwargs["n_workers"])

        def run(self, func):
            calls.append(func)

        def compute(self, items):
            return [SimpleNamespace(result=t.compute) for t in items]

        def close(self):
            calls.append("closed")

    module = ModuleType("dask.distributed")
    module.Client = Client
    module.as_completed = reversed
    monkeypatch.setitem(sys.modules, module.__name__, module)
    engine = parallel.ParallelEngine("dask", max_workers=2)
    try:
        assert engine.map(abs, [-3, -5]) == [3, 5]
    finally:
        engine.shutdown()
    assert calls == [2, parallel.limit_native_threads, "closed"]
