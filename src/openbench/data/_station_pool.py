"""Process lifetime for station preprocessing before a separate evaluation pool."""

from __future__ import annotations

import logging
import os
from concurrent.futures import FIRST_COMPLETED, Future, wait
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import partial
from typing import Any

from joblib import effective_n_jobs

try:
    from joblib.externals.loky import ProcessPoolExecutor
except ImportError:  # A private executor is optional for serial preprocessing.
    ProcessPoolExecutor = None

from openbench.data._system_resources import limit_native_threads, station_worker_budget

# None leaves normal joblib behaviour intact. A serial scope must also override
# n_jobs=-1 in downstream stages, even when creation of the pool failed.
_SERIAL = (None, 1)
_POOL: ContextVar[tuple[ProcessPoolExecutor | None, int] | None] = ContextVar(
    "station_preprocessing_pool", default=None
)


@contextmanager
def station_preprocessing_pool(item: str, workers: int | None):
    """Own just this pair's workers. Never shut down joblib's shared executor."""
    if item.casefold() != "streamflow":
        yield
        return
    if workers is None or workers <= 0:
        workers = station_worker_budget(workers, item=item)
    with ExitStack() as stack:
        executor = None
        if workers > 1 and ProcessPoolExecutor is not None and os.environ.get("JOBLIB_MULTIPROCESSING") != "0":
            try:
                if effective_n_jobs(workers) > 1:
                    executor = stack.enter_context(
                        ProcessPoolExecutor(max_workers=workers, initializer=limit_native_threads)
                    )
            except (OSError, RuntimeError, ValueError, ImportError) as exc:
                logging.warning("Station worker pool unavailable (%s). Preprocessing serially.", exc)
        token = _POOL.set((executor, workers) if executor is not None else _SERIAL)
        try:
            yield
        finally:
            _POOL.reset(token)


def _serial(jobs):
    return [fn(*args, **kwargs) for fn, args, kwargs in jobs]


def _run_batches(executor, n_jobs, jobs):
    # Bound queued arrays. Refill available slots without waiting for the slowest
    # earlier batch, but keep output order identical to serial processing.
    pending: dict[Future, int] = {}
    results: list[Any] = []
    jobs = iter(jobs)

    def collect(done):
        for future in done:
            results[pending.pop(future)] = future.result()

    try:
        for fn, args, kwargs in jobs:
            if len(pending) >= n_jobs:
                collect(wait(pending, return_when=FIRST_COMPLETED).done)
            try:
                future = executor.submit(fn, *args, **kwargs)
            except (OSError, RuntimeError, ValueError, ImportError) as exc:
                # Only submission errors trigger fallback. Propagate computation
                # failures and finish all accepted writes before continuing.
                if _POOL.get() is not None:
                    _POOL.set(_SERIAL)
                collect(list(pending))
                logging.warning("Cannot submit station work (%s). Continuing serially.", exc)
                results.append(fn(*args, **kwargs))
                results.extend(_serial(jobs))
                return results
            pending[future] = len(results)
            results.append(None)
        while pending:
            collect(wait(pending, return_when=FIRST_COMPLETED).done)
    finally:
        if pending:
            wait([f for f in pending if not f.cancel()])
    return results


def preprocessing_parallel(backend, n_jobs: int | None):
    pool = _POOL.get()
    if pool is None:
        return backend(n_jobs=n_jobs)
    executor, budget = pool
    workers = min(n_jobs, budget) if n_jobs and n_jobs > 0 else budget
    if executor is None or workers == 1:
        return _serial
    return partial(_run_batches, executor, workers)
