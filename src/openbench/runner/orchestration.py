"""High-level local runner orchestration."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openbench.config.schema import OpenBenchConfig
from openbench.data._system_resources import effective_cpu_count

logger = logging.getLogger(__name__)


def _remove_stale_rerun_outputs(output_dir: Path, tasks: list[dict[str, Any]], expected_paths) -> None:
    """Remove artifacts that could otherwise be mistaken for the current rerun."""

    def ignore_disappeared_entries(_func, _path, exc_info):
        if not isinstance(exc_info[1], FileNotFoundError):
            raise exc_info[1]

    try:
        for task in tasks:
            for path in expected_paths(output_dir, task):
                path.unlink(missing_ok=True)
        for subdir in ("comparisons", "reports"):
            path = output_dir / subdir
            if path.exists():
                shutil.rmtree(path, onerror=ignore_disappeared_entries)
            path.mkdir(parents=True, exist_ok=True)
    except PermissionError as exc:
        locked_path = exc.filename or output_dir
        raise RuntimeError(
            f"Cannot clear stale output {locked_path}; close any open report or figure and retry"
        ) from exc


def _manifest_data(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    return value


def _resume_preprocess_signature(payload: Any) -> dict[str, Any] | None:
    """Return the config/input subset that must match before reusing preprocessing."""
    if not isinstance(payload, dict):
        return None

    general = dict(payload.get("general") or {})
    project = dict(payload.get("project") or {})
    # Drawing mode changes execution only; it does not change preprocessed data.
    general.pop("only_drawing", None)
    project.pop("only_drawing", None)

    return {
        "variable": payload.get("variable"),
        "sim_source": payload.get("sim_source"),
        "ref_source": payload.get("ref_source"),
        # Preprocessed files written by other preprocessing code are not reusable;
        # evaluation-code changes (the full source fingerprint) do not matter here.
        "preprocessing_code": (payload.get("openbench") or {}).get("preprocessing_fingerprint"),
        "general": general,
        "project": project,
        "regrid_backend": payload.get("regrid_backend"),
        "reference": payload.get("reference"),
        "simulation": payload.get("simulation"),
        "shared_unified_mask": payload.get("shared_unified_mask"),
    }


def _resume_signature_digest(payload: Any) -> str | None:
    """Return a stable digest of the preprocessing signature for completion markers."""
    signature = _resume_preprocess_signature(payload)
    if signature is None:
        return None
    encoded = json.dumps(signature, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _mark_resumable_preprocessing(
    output_dir: Path,
    tasks: list[dict[str, Any]],
    station_preprocessed_inputs_ready,
) -> None:
    """Mark station tasks whose completed preprocessing can be safely reused."""
    for task in tasks:
        key = (str(task["var_name"]), str(task["sim_source"]), str(task["ref_source"]))
        if task.get("cache_skipped"):
            continue
        ready, reason = station_preprocessed_inputs_ready(output_dir, task)
        if not ready:
            logger.info("Resume: cannot reuse preprocessing for %s/%s/%s: %s", *key, reason)
            continue

        task["preprocess_reused"] = True
        task["ref_preprocessed"] = True
        logger.info("Resume: reusing preprocessing for %s/%s/%s: %s", *key, reason)


def _write_run_manifest(
    cfg: OpenBenchConfig,
    bindings: Any,
    output_dir: Path,
    tasks: list[dict[str, Any]],
) -> Path:
    """Persist the resolved configuration and the exact evidence behind task hashes."""
    from openbench.config._zenodo_provenance import clear_pending
    from openbench.config.zenodo import zenodo_run_metadata
    from openbench.util.netcdf import write_file_atomic

    path = output_dir / "run_manifest.json"
    # Rendering must not replace the provenance of the cached evaluation.
    if cfg.project.only_drawing and path.exists():
        return path

    namelists = getattr(bindings, "namelists", None)
    if namelists is None:
        namelists = {
            "main": getattr(bindings, "main_nl", {}),
            "reference": getattr(bindings, "ref_nml", {}),
            "simulation": getattr(bindings, "sim_nml", {}),
        }
    canonical_config = _manifest_data(cfg)
    if isinstance(canonical_config, dict):
        reference = canonical_config.get("reference", {})
        reference.pop("_zenodo_versions", None)
    versions = zenodo_run_metadata(cfg)
    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "canonical_config": canonical_config,
        **({"zenodo_references": versions} if versions else {}),
        "resolved_runtime": {
            "runner_config": _manifest_data(bindings.runner_cfg),
            "namelists": _manifest_data(namelists),
            "figures": _manifest_data(getattr(bindings, "figures", getattr(bindings, "fig_nml", {}))),
        },
        "tasks": [
            {
                "variable": task.get("var_name"),
                "simulation": task.get("sim_source"),
                "reference": task.get("ref_source"),
                "cache_key": task.get("cache_key"),
                "config_hash": task.get("config_hash"),
                "hash_payload": task.get("hash_payload"),
                "preprocessing_reused": bool(task.get("preprocess_reused")),
            }
            for task in tasks
        ],
    }

    def _write(temp_path: Path) -> None:
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, default=str)
            handle.write("\n")

    write_file_atomic(path, _write, suffix=".tmp.json")
    if not cfg.project.only_drawing:
        clear_pending(output_dir)
    return path


def run_evaluation_impl(
    cfg: OpenBenchConfig,
    force: bool = False,
    comparison_only: bool = False,
    resume: bool = False,
    dask_distributed_active: bool | None = None,
) -> dict[str, Any]:
    """Run evaluation from a validated config.

    This is the main entry point that replaces the old openbench.py script.
    It uses the config adapter to bridge between new and legacy formats,
    builds legacy namelists from the registry, and drives the evaluation
    engine for each variable / reference / simulation combination.

    Dataset preprocessing and statistics may use joblib internally when
    ``cfg.project.num_cores`` is greater than 1. The runner also maintains an
    incremental cache that skips re-computation when a task's runtime-sensitive
    config has not changed (pass ``force=True`` to bypass).

    Args:
        cfg: Validated OpenBenchConfig instance.
        force: If True, bypass the incremental cache and re-run all evaluations.

    Returns:
        Summary dict with results.
    """
    # Disable HDF5 file locking for parallel reads.
    # HDF5 ≥ 1.14 locks files even for read-only access, which causes
    # "Resource temporarily unavailable" when multiple workers open the
    # same reference NC file.  All writes go to distinct output files,
    # so disabling the lock is safe.

    # Resolve through runner.local so downstream helper overrides still apply.
    from openbench.runner import local as _local_runner

    _apply_unified_mask = _local_runner._apply_unified_mask
    _build_evaluation_tasks = _local_runner._build_evaluation_tasks
    _cleanup_pair_ref_overrides = _local_runner._cleanup_pair_ref_overrides
    _collect_cached_results = _local_runner._collect_cached_results
    _dask_distributed_requested = _local_runner._dask_distributed_requested
    _evaluate_ready_tasks = _local_runner._evaluate_ready_tasks
    _expected_output_paths = _local_runner._expected_output_paths
    _group_tasks_by_variable = _local_runner._group_tasks_by_variable
    _has_complete_outputs = _local_runner._has_complete_outputs
    _make_phase_error = _local_runner._make_phase_error
    _missing_expected_outputs = _local_runner._missing_expected_outputs
    _preprocess_variable_tasks = _local_runner._preprocess_variable_tasks
    _project_dask_config = _local_runner._project_dask_config
    _run_comparison = _local_runner._run_comparison
    _run_groupby = _local_runner._run_groupby
    _run_report = _local_runner._run_report
    _run_statistics = _local_runner._run_statistics
    _station_preprocessed_inputs_ready = _local_runner._station_preprocessed_inputs_ready
    _validate_comparison_only_inputs = _local_runner._validate_comparison_only_inputs

    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

    from openbench.config.adapter import build_runner_bindings, comparison_only_binding_context

    with comparison_only_binding_context(comparison_only):
        bindings = build_runner_bindings(cfg)
    if comparison_only and not getattr(getattr(cfg, "project", None), "only_drawing", False):
        sim_nml = getattr(getattr(bindings, "namelists", None), "simulation", None)
        if isinstance(sim_nml, dict):
            from openbench.config.adapter import _restore_mpas_comparison_variables

            _restore_mpas_comparison_variables(cfg, sim_nml)
    runner_cfg = bindings.runner_cfg
    general = runner_cfg.general

    basedir = Path(runner_cfg.basedir)
    basename = runner_cfg.basename
    output_dir = basedir / basename
    for sub in ["data", "metrics", "scores", "figures", "comparisons", "reports", "scratch", "tmp"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    logger.info("Starting evaluation: %s", basename)
    logger.info("Output directory: %s", output_dir)
    logger.info("Variables: %s", list(runner_cfg.evaluation_items.keys()))
    logger.info("Simulations: %s", list(cfg.simulation.keys()))

    metric_vars = list(runner_cfg.metrics)
    score_vars = list(runner_cfg.scores)
    comparison_vars = list(runner_cfg.comparisons)
    statistic_vars = list(runner_cfg.statistics)

    # None/0 selects available cores; explicit requests stay within the CPU limit.
    available_cores = effective_cpu_count(os.cpu_count() or 1)
    num_cores: int = available_cores
    if hasattr(cfg, "project") and cfg.project is not None:
        num_cores = min(available_cores, getattr(cfg.project, "num_cores", 0) or num_cores)

    # Also honour force flag from cfg.project if not passed directly
    if not force and hasattr(cfg, "project") and cfg.project is not None:
        force = bool(getattr(cfg.project, "force", False))

    only_drawing = bool(general.get("only_drawing", False))
    if (
        comparison_only or (only_drawing and (cfg.comparison.enabled or cfg.project.generate_report))
    ) and "Water_Surface_Elevation" in runner_cfg.evaluation_items:
        from openbench.core._comparison_helpers import _require_uncorrected_comparison_cache

        _require_uncorrected_comparison_cache(bindings.namelists.reference, runner_cfg.evaluation_items)
    if resume and comparison_only:
        raise ValueError("resume cannot be combined with comparison_only")
    if resume and only_drawing:
        raise ValueError("resume cannot be combined with only_drawing")
    if resume and force:
        raise ValueError("resume cannot be combined with force")
    use_cache = not force and not only_drawing

    tasks = _build_evaluation_tasks(
        cfg=cfg,
        bindings=bindings,
        output_dir=output_dir,
        metric_vars=metric_vars,
        score_vars=score_vars,
        comparison_vars=comparison_vars,
        statistic_vars=statistic_vars,
        use_cache=use_cache,
        only_drawing=only_drawing,
    )
    # Station preprocessing writes this digest into a completion marker; resume
    # reuses artifacts only when the marker matches the current inputs/config.
    for task in tasks:
        payload = task.get("hash_payload")
        task["preprocess_signature"] = _resume_signature_digest(payload)
        shared_mask = payload.get("shared_unified_mask") if isinstance(payload, dict) else None
        if shared_mask:
            task["shared_unified_mask"] = shared_mask
    if resume and not comparison_only and not only_drawing:
        _mark_resumable_preprocessing(output_dir, tasks, _station_preprocessed_inputs_ready)
    try:
        if not comparison_only or not (output_dir / "run_manifest.json").exists():
            _write_run_manifest(cfg, bindings, output_dir, tasks)
    except Exception as exc:
        if getattr(cfg.reference, "_zenodo_versions", None) and not comparison_only and not only_drawing:
            raise
        logger.warning(
            "Run manifest unavailable at %s: %s; continuing without an audit manifest.",
            output_dir / "run_manifest.json",
            exc,
        )
    finally:
        for task in tasks:
            task.pop("hash_payload", None)

    if not tasks:
        errors = [
            _make_phase_error(
                "preflight",
                "no evaluation tasks were queued; check evaluation.variables and reference mappings",
            )
        ]
        return {
            "status": "error",
            "basename": basename,
            "output_dir": str(output_dir),
            "variables": list(runner_cfg.evaluation_items.keys()),
            "simulations": list(cfg.simulation.keys()),
            "metrics": metric_vars,
            "evaluated": [],
            "errors": errors,
        }

    if comparison_only and not cfg.comparison.enabled:
        return {
            "status": "error",
            "basename": basename,
            "output_dir": str(output_dir),
            "variables": list(runner_cfg.evaluation_items.keys()),
            "simulations": list(cfg.simulation.keys()),
            "metrics": metric_vars,
            "evaluated": [],
            "errors": [
                _make_phase_error(
                    "preflight",
                    "comparison-only mode requires comparison.enabled: true",
                )
            ],
        }

    # ─── Phase 1: Evaluation ───
    if comparison_only:
        logger.info("Comparison-only mode: skipping evaluation phase")
        # Validate up front: every requested task must have the complete
        # metric/score outputs. Running comparison from a partial task set can
        # generate figures that look complete while silently excluding a model
        # or variable.
        errors = _validate_comparison_only_inputs(output_dir, tasks)
        if errors:
            return {
                "status": "error",
                "basename": basename,
                "output_dir": str(output_dir),
                "variables": list(runner_cfg.evaluation_items.keys()),
                "simulations": list(cfg.simulation.keys()),
                "metrics": metric_vars,
                "evaluated": [],
                "errors": errors,
            }

        evaluated = []
        skipped = 0
        for t in tasks:
            if _has_complete_outputs(output_dir, t):
                evaluated.append({"variable": t["var_name"], "sim": t["sim_source"], "ref": t["ref_source"]})
            else:
                skipped += 1
                logger.info(
                    "Comparison-only: skipping %s/%s (no pre-existing outputs)",
                    t["var_name"],
                    t["sim_source"],
                )
        if skipped:
            logger.info("Comparison-only: %d task(s) skipped, %d available", skipped, len(evaluated))

    elif only_drawing:
        logger.info("only_drawing mode: validating existing evaluation outputs before rendering")
        # only_drawing reuses previously generated metrics/scores to render
        # figures. Validate the same exact task-level output contract as
        # comparison-only before invoking visualizers; otherwise a missing
        # output can either fail deep inside plotting code or be hidden by a
        # visualizer that does not touch every requested metric/score.
        errors = _validate_comparison_only_inputs(output_dir, tasks)
        if errors:
            return {
                "status": "error",
                "basename": basename,
                "output_dir": str(output_dir),
                "variables": list(runner_cfg.evaluation_items.keys()),
                "simulations": list(cfg.simulation.keys()),
                "metrics": metric_vars,
                "evaluated": [],
                "errors": errors,
            }

    unified_mask = general.get("unified_mask", True)

    var_tasks = _group_tasks_by_variable(tasks)
    cached_results = _collect_cached_results(
        var_tasks,
        comparison_only=comparison_only,
        only_drawing=only_drawing,
        unified_mask=bool(unified_mask),
    )

    # Do not let a failed rerun leave prior metrics or an old polished report
    # looking like results from the current run manifest.
    rerun_tasks = [task for task in tasks if not task.get("cache_skipped")]
    if rerun_tasks and not comparison_only and not only_drawing:
        _remove_stale_rerun_outputs(output_dir, rerun_tasks, _expected_output_paths)

    time_alignment = cfg.project.time_alignment  # "intersection", "per_pair", "strict"
    if dask_distributed_active is None:
        dask_active_for_tasks = _dask_distributed_requested(_project_dask_config(cfg)) and not comparison_only
    else:
        dask_active_for_tasks = bool(dask_distributed_active) and not comparison_only

    # Dispatch preprocessing + evaluation (skip preprocessing in comparison-only
    # and only_drawing modes).
    if not comparison_only:
        var_names = [
            var_name for var_name, vtasks in var_tasks.items() if not all(task.get("cache_skipped") for task in vtasks)
        ]
        # Preprocess variables serially to avoid nested-parallel deadlocks and
        # shared-reference I/O contention; station/yearly processing may parallelize
        # internally. Ready evaluation tasks are dispatched separately below.
        preprocess_errors: list[dict[str, Any]] = []
        if only_drawing:
            logger.info("only_drawing mode: skipping preprocessing and metric recomputation")
        else:
            for vn in var_names:
                preprocess_errors.extend(
                    _preprocess_variable_tasks(
                        vn,
                        var_tasks[vn],
                        unified_mask=bool(unified_mask),
                        time_alignment=time_alignment,
                        max_workers=1 if dask_active_for_tasks else None,
                    )
                )

        ready_tasks = [task for task in tasks if not task.get("preprocess_failed") and not task.get("cache_skipped")]

        raw_results: list[dict[str, Any]] = list(cached_results)
        task_level_num_cores = getattr(cfg.project, "num_cores", 1) if getattr(cfg, "project", None) else 1
        try:
            raw_results.extend(
                _evaluate_ready_tasks(
                    ready_tasks,
                    num_cores=task_level_num_cores or 1,
                    unified_mask=bool(unified_mask),
                    only_drawing=bool(only_drawing),
                    dask_distributed=dask_active_for_tasks,
                )
            )
        except Exception:
            if not only_drawing:
                _cleanup_pair_ref_overrides(rerun_tasks)
            raise

        evaluated = []
        errors = list(preprocess_errors)
        for res in raw_results:
            if res["status"] == "success":
                evaluated.append(
                    {
                        "variable": res["variable"],
                        "sim": res["sim"],
                        "ref": res["ref"],
                        "status": "success",
                        "skipped": res.get("skipped", False),
                        **({"station_summary": res["station_summary"]} if res.get("station_summary") else {}),
                    }
                )
            else:
                errors.append(
                    _make_phase_error(
                        "evaluation",
                        res.get("error", "evaluation failed"),
                        variable=res["variable"],
                        sim=res["sim"],
                        ref=res["ref"],
                    )
                )

    logger.info("Evaluation phase: %d succeeded, %d failed", len(evaluated), len(errors))
    post_phases_allowed = bool(evaluated) and (comparison_only or not errors)
    if evaluated and errors and not comparison_only:
        logger.warning(
            "Skipping post-evaluation phases because %d evaluation/preprocessing error(s) occurred",
            len(errors),
        )

    # ─── Phase 2: Comparison ───
    if cfg.comparison.enabled and comparison_vars and post_phases_allowed:
        logger.info("Starting comparison phase: %s", comparison_vars)
        try:
            errors.extend(_run_comparison(bindings, comparison_vars, output_dir) or [])
        except Exception as exc:
            logger.exception("Comparison phase failed")
            errors.append(_make_phase_error("comparison", f"comparison phase failed: {exc}"))

    # ─── Phase 2b: Groupby (IGBP / PFT / Climate Zone) ───
    # Skipped under --comparison-only: the CLI flag advertises "only run
    # comparisons", so groupby/statistics/report belong to the full
    # pipeline only.
    groupby_enabled = bool(cfg.project.IGBP_groupby or cfg.project.PFT_groupby or cfg.project.climate_zone_groupby)
    if groupby_enabled and post_phases_allowed and not comparison_only:
        try:
            errors.extend(_run_groupby(cfg, bindings, output_dir) or [])
        except Exception as exc:
            logger.exception("Groupby phase failed")
            errors.append(_make_phase_error("groupby", f"groupby phase failed: {exc}"))

    # ─── Phase 3: Statistics ───
    # Statistics module operates on gridded NC files (spatial remap + aggregation).
    # Skip for purely station-based evaluations where metrics are CSV-only.
    # Also skip under --comparison-only (see note above).
    grid_evidence = bindings.has_grid_evaluation(cfg.evaluation.variables)
    if (
        cfg.statistics.enabled
        and statistic_vars
        and grid_evidence.has_grid
        and post_phases_allowed
        and not comparison_only
        and not only_drawing
    ):
        logger.info("Starting statistics phase: %s", statistic_vars)
        try:
            errors.extend(_run_statistics(bindings, statistic_vars, output_dir) or [])
        except Exception as exc:
            logger.exception("Statistics phase failed")
            errors.append(
                _make_phase_error("statistics", f"statistics phase failed: {exc}", source="StatisticsProcessing")
            )
    elif cfg.statistics.enabled and statistic_vars and post_phases_allowed and only_drawing and not comparison_only:
        logger.info("Skipping statistics phase in only_drawing mode: statistics recomputation is disabled")
    elif (
        cfg.statistics.enabled
        and statistic_vars
        and not grid_evidence.has_grid
        and post_phases_allowed
        and not comparison_only
    ):
        logger.info("Skipping statistics phase: not applicable for station-only evaluations")

    # ─── Phase 4: Report ───
    # Skipped under --comparison-only — the report aggregates evaluation
    # outputs across all phases and would partially regenerate reports
    # users may have already curated.
    if cfg.project.generate_report and post_phases_allowed and not comparison_only:
        try:
            errors.extend(_run_report(bindings, output_dir) or [])
        except Exception as exc:
            logger.exception("Report generation failed")
            errors.append(_make_phase_error("report", f"report generation failed: {exc}"))

    if not errors and not evaluated:
        errors.append(
            _make_phase_error(
                "evaluation",
                "no evaluation tasks completed successfully; check preprocessing, cache, and output prerequisites",
            )
        )

    partial_stations = any(result.get("station_summary", {}).get("skipped") for result in evaluated)
    if errors and evaluated:
        status = "partial"
    elif errors:
        status = "error"
    else:
        status = "partial" if partial_stations else "success"

    results: dict[str, Any] = {
        "status": status,
        "basename": basename,
        "output_dir": str(output_dir),
        "variables": list(runner_cfg.evaluation_items.keys()),
        "simulations": list(cfg.simulation.keys()),
        "metrics": metric_vars,
        "evaluated": evaluated,
        "errors": errors,
    }

    if errors and not comparison_only and not only_drawing:
        successful_pairs = {(result["variable"], result["sim"], result["ref"]) for result in evaluated}
        _cleanup_pair_ref_overrides(
            [
                task
                for task in rerun_tasks
                if (task["var_name"], task["sim_source"], task["ref_source"]) not in successful_pairs
            ]
        )

    logger.info("All phases complete: %d evaluated, %d errors", len(evaluated), len(errors))
    return results
