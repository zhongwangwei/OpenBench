"""Task-level evaluation dispatch helpers for the local runner."""

from __future__ import annotations

import importlib
import logging
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from openbench.data._system_resources import effective_cpu_count, limit_native_threads
from openbench.runner.progress_events import emit_gui_task_completion

logger = logging.getLogger(__name__)


def _local_attr(name: str, default: Any = None) -> Any:
    """Return monkeypatch-aware attributes from ``openbench.runner.local``."""
    local_runner = sys.modules.get("openbench.runner.local")
    if local_runner is not None and hasattr(local_runner, name):
        return getattr(local_runner, name)
    return default


def _core_budget(num_cores: Any) -> int:
    """Return the configured core budget capped to CPUs on this host."""
    try:
        requested = int(num_cores)
    except (TypeError, ValueError):
        requested = 1
    if requested <= 1:
        return 1
    os_module = _local_attr("os", os)
    return min(requested, effective_cpu_count(os_module.cpu_count() or 1))


def evaluation_task_worker_count(num_cores: Any, task_count: int) -> int:
    """Return task-level evaluation workers, bounded by user cores, CPUs, and work size."""
    if task_count <= 1:
        return 1
    return min(_core_budget(num_cores), task_count)


def task_level_parallel_safe(ready_tasks: list[dict[str, Any]]) -> bool:
    """Return whether task-level process parallelism is safe for these tasks."""
    try:
        from openbench.config.adapter import RunnerBindings
    except ImportError:  # pragma: no cover
        return False

    return all(
        isinstance(task.get("bindings"), RunnerBindings)
        and task.get("ref_data_type", "grid") == "grid"
        and task.get("sim_data_type", "grid") == "grid"
        for task in ready_tasks
    )


def evaluate_task_group(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Evaluate a serial group inside one process."""
    from openbench.runner.local import _evaluate_single

    return [_evaluate_single(task) for task in tasks]


def unified_mask_parallel_groups(ready_tasks: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group preprocessed unified-mask tasks by shared flat-ref mutation domain."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for task in ready_tasks:
        groups.setdefault((str(task.get("var_name", "")), str(task.get("ref_source", ""))), []).append(task)
    return list(groups.values())


def _grid_pool(workers: int):
    executor_cls = _local_attr("ProcessPoolExecutor", ProcessPoolExecutor)
    if executor_cls is not ProcessPoolExecutor:
        return executor_cls(max_workers=workers)
    if multiprocessing.get_start_method() == "fork":
        # Concurrent imports from NFS can stall workers on their first NetCDF write or map.
        for module in ("distributed", "matplotlib"):
            try:
                package = importlib.import_module(module)
                # Inspect a copy so an undecided backend stays undecided in the parent.
                if module == "matplotlib" and str(package.rcParams.copy().get("backend")).lower() == "agg":
                    importlib.import_module("openbench.visualization.Fig_Basic_Plot")
            except (ImportError, OSError):
                logger.debug("Deferring %s import to the grid worker", module, exc_info=True)
    return ProcessPoolExecutor(max_workers=workers, initializer=limit_native_threads)


def evaluate_ready_tasks(
    ready_tasks: list[dict[str, Any]],
    *,
    num_cores: Any,
    unified_mask: bool,
    only_drawing: bool,
    dask_distributed: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate ready tasks, parallelizing only when task independence is explicit."""
    if not ready_tasks:
        return []

    from openbench.runner.local import _evaluate_single as evaluate_single

    worker_count = _local_attr("_evaluation_task_worker_count", evaluation_task_worker_count)
    parallel_safe = _local_attr("_task_level_parallel_safe", task_level_parallel_safe)
    group_tasks = _local_attr("_unified_mask_parallel_groups", unified_mask_parallel_groups)
    evaluate_group = _local_attr("_evaluate_task_group", evaluate_task_group)

    def serial_results(tasks):
        results = []
        for task in tasks:
            result = evaluate_single(task)
            emit_gui_task_completion(result)
            results.append(result)
        return results

    workers = worker_count(num_cores, len(ready_tasks))
    if dask_distributed:
        logger.info("Task-level process parallelism disabled while dask.distributed is active")
        return serial_results(ready_tasks)
    if only_drawing or workers <= 1 or not parallel_safe(ready_tasks):
        return serial_results(ready_tasks)

    if unified_mask:
        # Preprocessing already applied the shared mask. Keep tasks that share
        # a flat ref serial, but allow different refs to evaluate in parallel.
        if not all(task.get("ref_preprocessed") for task in ready_tasks):
            return serial_results(ready_tasks)
        groups = group_tasks(ready_tasks)
        group_workers = worker_count(num_cores, len(groups))
        if group_workers <= 1 or len(groups) <= 1:
            return serial_results(ready_tasks)
        cores_per_worker = max(1, _core_budget(num_cores) // group_workers)
        groups = [[{**task, "num_cores_override": cores_per_worker} for task in group] for group in groups]
        logger.info(
            "Evaluating %d unified-mask ref group(s) with %d worker(s), %d core(s) each",
            len(groups),
            group_workers,
            cores_per_worker,
        )
        with _grid_pool(group_workers) as executor:
            grouped_results = executor.map(evaluate_group, groups)
            results = []
            for group in grouped_results:
                for result in group:
                    emit_gui_task_completion(result)
                    results.append(result)
        return results

    cores_per_worker = max(1, _core_budget(num_cores) // workers)
    budgeted_tasks = [{**task, "num_cores_override": cores_per_worker} for task in ready_tasks]
    logger.info(
        "Evaluating %d independent grid task(s) with %d worker(s), %d core(s) each",
        len(ready_tasks),
        workers,
        cores_per_worker,
    )
    with _grid_pool(workers) as executor:
        results = []
        for result in executor.map(evaluate_single, budgeted_tasks):
            emit_gui_task_completion(result)
            results.append(result)
        return results
