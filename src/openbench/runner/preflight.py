"""Runner preflight and output-completeness helpers.

This module owns the rules that decide whether an evaluation task already has
usable metric/score outputs and whether post-processing/comparison-only phases
can safely run against existing files.  ``runner.local`` keeps compatibility
wrappers for older tests and imports, but the logic lives here to keep the runner
orchestrator focused on orchestration.
"""

from __future__ import annotations

import glob
import json
import logging
from itertools import product
from pathlib import Path
from stat import S_ISREG
from typing import Any, Callable

from openbench.runner.pair_ref import pair_ref_path
from openbench.util._nc_paths import open_nc_dataset
from openbench.util.station_ids import read_station_csv

logger = logging.getLogger(__name__)

RuntimeInfoBuilder = Callable[[dict[str, Any]], dict[str, Any]]
_PREFLIGHT_CHUNK_VALUES = 1_000_000


def make_phase_error(phase: str, message: str, **details: Any) -> dict[str, Any]:
    """Create a structured error entry for runner results."""
    error = {"phase": phase, "status": "error", "message": message}
    error.update(details)
    return error


def find_existing_outputs(output_dir: Path, task: dict[str, Any]) -> list[Path]:
    """Find existing evaluation outputs for comparison-only mode."""
    var_name = glob.escape(str(task["var_name"]))
    ref_source = glob.escape(str(task["ref_source"]))
    sim_source = glob.escape(str(task["sim_source"]))
    patterns = [
        f"{var_name}_ref_{ref_source}_sim_{sim_source}_*",
        f"{var_name}_stn_{ref_source}_{sim_source}_evaluations*",
    ]
    matches: list[Path] = []
    for subdir in ("metrics", "scores"):
        output_subdir = output_dir / subdir
        if not output_subdir.is_dir():
            continue
        for pattern in patterns:
            matches.extend(output_subdir.glob(pattern))
    return matches


def task_output_requirement(task: dict[str, Any], key: str) -> list[str]:
    """Return requested output names from the task's runner-owned contract."""
    requirements = task.get("output_requirements")
    if isinstance(requirements, dict) and requirements.get(key) is not None:
        names = requirements[key]
    else:
        names = task.get("metric_vars" if key == "metrics" else "score_vars")
    if key == "metrics" and task.get("var_name"):
        from openbench.core.registry import metrics_for_variable

        return metrics_for_variable(task["var_name"], names or ())
    return list(names or ())


def task_output_data_types(
    task: dict[str, Any],
    *,
    build_runtime_info_fn: RuntimeInfoBuilder | None = None,
) -> tuple[str, str]:
    """Return ref/sim data types for output naming, defaulting to grid."""
    var_name = str(task.get("var_name", ""))
    ref_source = str(task.get("ref_source", ""))
    sim_source = str(task.get("sim_source", ""))

    requirements = task.get("output_requirements")
    if isinstance(requirements, dict):
        ref_dtype = requirements.get("ref_data_type")
        sim_dtype = requirements.get("sim_data_type")
        if ref_dtype or sim_dtype:
            return str(ref_dtype or "grid"), str(sim_dtype or "grid")

    ref_dtype = task.get("ref_data_type")
    sim_dtype = task.get("sim_data_type")
    if ref_dtype or sim_dtype:
        return str(ref_dtype or "grid"), str(sim_dtype or "grid")

    bindings = task.get("bindings")
    namelists = getattr(bindings, "namelists", None)
    if namelists is not None:
        ref_section = getattr(namelists, "reference", {}).get(var_name, {})
        sim_section = getattr(namelists, "simulation", {}).get(var_name, {})
        ref_dtype = ref_section.get(f"{ref_source}_data_type")
        sim_dtype = sim_section.get(f"{sim_source}_data_type")
        if ref_dtype or sim_dtype:
            return str(ref_dtype or "grid"), str(sim_dtype or "grid")

    if bindings is not None and build_runtime_info_fn is not None:
        try:
            info = build_runtime_info_fn(task)
            return str(info.get("ref_data_type", "grid")), str(info.get("sim_data_type", "grid"))
        except Exception as exc:
            logger.debug(
                "Could not derive output data types for %s/%s/%s: %s",
                var_name,
                ref_source,
                sim_source,
                exc,
            )

    return "grid", "grid"


def station_preprocess_marker_path(casedir: str | Path, var_name: str, ref_source: str, sim_source: str) -> Path:
    """Return the marker written after a station task's preprocessing completes."""
    return Path(casedir) / "data" / f"stn_{ref_source}_{sim_source}" / f".{var_name}.preprocess_complete.json"


def read_station_preprocess_marker(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def station_preprocessed_inputs_ready(
    output_dir: Path,
    task: dict[str, Any],
    *,
    build_runtime_info_fn: RuntimeInfoBuilder | None = None,
) -> tuple[bool, str]:
    """Return whether a station-involved task can reuse preprocessing outputs.

    A resumable station task must have a completion marker matching the current
    preprocessing signature, the same station list the evaluator will consume
    and, for every station row, both reference and simulation artifacts
    must be present. Expected data gaps are represented by durable .skip.txt
    markers and count as complete preprocessing.
    """
    var_name = str(task["var_name"])
    ref_source = str(task["ref_source"])
    sim_source = str(task["sim_source"])

    # Artifacts are only trusted when the marker written at the end of a
    # successful preprocessing run carries the current inputs/config digest;
    # file presence alone cannot tell a finished run from stale leftovers.
    signature = task.get("preprocess_signature")
    if not signature:
        return False, "preprocessing signature is unavailable"
    marker_path = station_preprocess_marker_path(output_dir, var_name, ref_source, sim_source)
    marker = read_station_preprocess_marker(marker_path)
    if marker is None:
        return False, f"no completed-preprocessing marker: {marker_path}"
    if marker.get("signature") != signature:
        return False, "preprocessing inputs/config changed since the marker was written"

    ref_dtype, sim_dtype = task_output_data_types(task, build_runtime_info_fn=build_runtime_info_fn)
    if ref_dtype != "stn" and sim_dtype != "stn":
        return False, "resume currently reuses station-involved preprocessing only"
    if build_runtime_info_fn is None:
        return False, "runtime info builder is unavailable"

    try:
        info = build_runtime_info_fn(task)
    except Exception as exc:
        return False, f"could not resolve runtime info: {exc}"

    explicit_ref_list = str(info.get("ref_fulllist") or "").strip()
    if explicit_ref_list and Path(explicit_ref_list).is_file():
        station_list_path = Path(explicit_ref_list)
    else:
        station_list_path = output_dir / f"stn_{ref_source}_{sim_source}_list.txt"

    if not station_list_path.is_file():
        return False, f"station list is missing: {station_list_path}"

    try:
        station_list = read_station_csv(station_list_path, header=0)
    except Exception as exc:
        return False, f"station list is unreadable: {station_list_path} ({exc})"

    return station_artifacts_ready(marker_path.parent, var_name, station_list, pair=(sim_source, ref_source))


def _artifact_identity(stat) -> tuple[int, int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def station_artifact_snapshot(data_dir: Path, var_name: str) -> dict[str, tuple[int, int, int, int, int]]:
    """Remember old outputs without opening NetCDF files or scanning other pairs."""
    if not data_dir.is_dir():
        return {}
    prefixes = (f"{var_name}_ref_", f"{var_name}_sim_")
    previous = {}
    for path in data_dir.iterdir():
        if path.name.startswith(prefixes) and path.name.endswith((".nc", ".skip.txt")):
            try:
                previous[path.name] = _artifact_identity(path.stat())
            except FileNotFoundError:
                continue
    return previous


def station_artifacts_ready(
    data_dir: Path, var_name: str, station_list, *, pair: tuple[str, str], previous=None
) -> tuple[bool, str]:
    """Check both sides of each row, rejecting leftovers on a fresh run."""
    required_columns = {"ID", "use_syear", "use_eyear"}
    missing_columns = sorted(required_columns.difference(station_list.columns))
    if missing_columns:
        return False, f"station list is missing columns: {', '.join(missing_columns)}"
    if station_list.empty:
        return False, "station list is empty"
    if not data_dir.is_dir():
        return False, f"station preprocessing directory is missing: {data_dir}"

    missing_count = 0
    paired = 0
    first = last = None
    examples: list[str] = []
    rows = station_list[["ID", "use_syear", "use_eyear"]].itertuples(index=False, name=None)
    for station_id, start_year, end_year in rows:
        # The writers and evaluator interpolate the original labels, including
        # ID whitespace and years such as 2001.0. Validate without renaming.
        try:
            valid_years = float(start_year).is_integer() and float(end_year).is_integer()
        except (TypeError, ValueError, OverflowError):
            valid_years = False
        if not valid_years:
            return False, f"invalid station year bounds for {station_id!r}"

        has_both = True
        for side in ("ref", "sim"):
            data_path = data_dir / f"{var_name}_{side}_{station_id}_{start_year}_{end_year}.nc"
            skip_path = data_path.with_suffix(".skip.txt")
            # Evaluation uses a .nc first and consults .skip.txt only if absent.
            for path in (data_path, skip_path):
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    continue
                if previous is not None and previous.get(path.name) == _artifact_identity(stat):
                    return False, f"station preprocessing left an unchanged artifact: {path}"
                break
            else:
                stat = None
            if stat is not None and S_ISREG(stat.st_mode) and stat.st_size > 0:
                if path == skip_path:
                    has_both = False
                continue
            missing_count += 1
            if len(examples) < 4:
                examples.append(str(data_path))
        if has_both:
            paired += 1
            start, end = int(float(start_year)), int(float(end_year))
            first = start if first is None else min(first, start)
            last = end if last is None else max(last, end)

    if missing_count:
        detail = "; ".join(examples)
        if missing_count > len(examples):
            detail += f"; ... ({missing_count - len(examples)} more)"
        return False, f"{missing_count} preprocessed station artifact(s) missing: {detail}"

    # Both files can still have gaps or no overlapping finite samples.
    span = f"{first}-{last}" if paired else "none"
    logging.getLogger("openbench.runner.station_coverage").info(
        "%s (%s / %s)  %d/%d stations with both inputs, selected year span %s",
        var_name,
        *pair,
        paired,
        len(station_list),
        span,
    )
    return True, f"{len(station_list)} station rows have complete ref/sim preprocessing artifacts"


_CSI_TABLE_COLUMNS = {
    "_Inundation_CSI_spatial_timeseries.csv": {
        "time",
        "CSI_spatial",
        "hit_weight",
        "false_alarm_weight",
        "miss_weight",
        "valid_weight",
        "threshold_fraction",
    },
    "_Inundation_CSI_spatial_summary.csv": {
        "CSI_spatial_pooled",
        "CSI_spatial_mean",
        "n_defined_times",
        "n_total_times",
        "threshold_fraction",
    },
}


_FORECAST_DATA_COMPARISONS = frozenset(
    {
        "Performance_Diagram",
        "Threshold_Skill",
        "FSS_Scale",
        "Reliability_Diagram",
        "Rank_Histogram",
        "ROC_Curve",
    }
)


def expected_output_paths(
    output_dir: Path,
    task: dict[str, Any],
    *,
    build_runtime_info_fn: RuntimeInfoBuilder | None = None,
) -> list[Path]:
    """Return the exact evaluation outputs needed to reuse this task."""
    metric_vars = task_output_requirement(task, "metrics")
    score_vars = task_output_requirement(task, "scores")
    if not metric_vars and not score_vars:
        return []

    var_name = str(task["var_name"])
    ref_source = str(task["ref_source"])
    sim_source = str(task["sim_source"])
    ref_dtype, sim_dtype = task_output_data_types(task, build_runtime_info_fn=build_runtime_info_fn)
    uses_station_outputs = ref_dtype == "stn" or sim_dtype == "stn"

    expected: list[Path] = []
    if uses_station_outputs:
        filename = f"{var_name}_stn_{ref_source}_{sim_source}_evaluations.csv"
        if metric_vars:
            expected.append(output_dir / "metrics" / filename)
        if score_vars:
            expected.append(output_dir / "scores" / filename)
        return expected

    stem = f"{var_name}_ref_{ref_source}_sim_{sim_source}"
    expected.extend(output_dir / "metrics" / f"{stem}_{metric}.nc" for metric in metric_vars)
    expected.extend(output_dir / "scores" / f"{stem}_{score}.nc" for score in score_vars)
    if "Inundation_CSI" in metric_vars:
        expected.extend(output_dir / "metrics" / f"{stem}{suffix}" for suffix in _CSI_TABLE_COLUMNS)
    pair_ref = pair_ref_path(output_dir, task)
    if pair_ref is not None:
        expected.append(pair_ref)

    bindings = task.get("bindings")
    if bindings is not None:
        cfg_comp = getattr(getattr(bindings, "cfg", None), "comparison", None)
        runner_cfg = getattr(bindings, "runner_cfg", None)
        if cfg_comp is not None:
            comp_items = list(getattr(cfg_comp, "items", ()) or ()) if getattr(cfg_comp, "enabled", False) else []
        elif runner_cfg is not None and getattr(runner_cfg, "general", {}).get("comparison", False):
            comp_items = list(getattr(runner_cfg, "comparisons", ()) or ())
        else:
            comp_items = []
        if set(comp_items) & _FORECAST_DATA_COMPARISONS:
            namelists = getattr(bindings, "namelists", None)
            if namelists is not None:
                sim_var = getattr(namelists, "simulation", {}).get(var_name, {}).get(f"{sim_source}_varname")
                ref_var = getattr(namelists, "reference", {}).get(var_name, {}).get(f"{ref_source}_varname")
                if sim_var:
                    expected.append(output_dir / "data" / f"{var_name}_sim_{sim_source}_{sim_var}.nc")
                if pair_ref is None and ref_var:
                    expected.append(output_dir / "data" / f"{var_name}_ref_{ref_source}_{ref_var}.nc")
    return expected


def _has_finite_data(data: Any) -> bool:
    """Scan an xarray variable in bounded chunks and stop at the first finite value."""
    import numpy as np

    if not data.size or any(size == 0 for size in data.shape):
        return False

    remaining = _PREFLIGHT_CHUNK_VALUES
    chunk_sizes = []
    for size in data.shape:
        chunk = min(int(size), remaining)
        chunk_sizes.append(max(1, chunk))
        remaining = max(1, remaining // max(1, chunk))

    ranges = [range(0, int(size), chunk) for size, chunk in zip(data.shape, chunk_sizes)]
    for starts in product(*ranges):
        indexers = {
            dim: slice(start, min(start + chunk, int(size)))
            for dim, size, chunk, start in zip(data.dims, data.shape, chunk_sizes, starts)
        }
        if np.isfinite(np.asarray(data.isel(indexers).values)).any():
            return True
    return False


def output_file_is_readable(path: Path, required_variable: str | None = None) -> bool:
    """Return True when an output file exists and contains finite requested data."""
    if not path.is_file():
        return False
    try:
        if path.stat().st_size <= 0:
            logger.warning("Evaluation output is empty: %s", path)
            return False
    except OSError as exc:
        logger.warning("Could not stat evaluation output %s: %s", path, exc)
        return False

    suffix = path.suffix.lower()
    try:
        if suffix in {".nc", ".nc4", ".cdf"}:
            import xarray as xr

            with open_nc_dataset(xr.open_dataset, path) as ds:
                if required_variable is not None:
                    if required_variable in ds.data_vars:
                        data = ds[required_variable]
                    else:
                        logger.warning("Evaluation output %s is missing variable %s", path, required_variable)
                        return False
                elif len(ds.data_vars) == 1:
                    data = next(iter(ds.data_vars.values()))
                else:
                    return any(_has_finite_data(data) for data in ds.data_vars.values())
                if not _has_finite_data(data):
                    logger.warning(
                        "Evaluation output %s has no finite data for %s",
                        path,
                        required_variable or data.name,
                    )
                    return False
                return True
        if suffix == ".csv":
            import pandas as pd

            df = pd.read_csv(path, nrows=1)
            for suffix, columns in _CSI_TABLE_COLUMNS.items():
                if path.name.endswith(suffix) and (df.empty or not columns.issubset(df.columns)):
                    logger.warning("Incomplete inundation CSI table %s", path)
                    return False
            if required_variable is not None and required_variable not in df.columns:
                logger.warning("Evaluation output %s is missing column %s", path, required_variable)
                return False
            return True
    except Exception as exc:
        logger.warning("Evaluation output is unreadable: %s (%s)", path, exc)
        return False

    return True


def station_outputs_missing_required_columns(
    output_dir: Path,
    task: dict[str, Any],
    *,
    build_runtime_info_fn: RuntimeInfoBuilder | None = None,
) -> list[Path]:
    """Return station CSV outputs that lack requested metric/score columns."""
    ref_dtype, sim_dtype = task_output_data_types(task, build_runtime_info_fn=build_runtime_info_fn)
    if ref_dtype != "stn" and sim_dtype != "stn":
        return []

    var_name = str(task["var_name"])
    ref_source = str(task["ref_source"])
    sim_source = str(task["sim_source"])
    filename = f"{var_name}_stn_{ref_source}_{sim_source}_evaluations.csv"
    checks = (
        (output_dir / "metrics" / filename, task_output_requirement(task, "metrics")),
        (output_dir / "scores" / filename, task_output_requirement(task, "scores")),
    )

    missing: list[Path] = []
    for path, required_columns in checks:
        if not required_columns or not path.is_file():
            continue
        try:
            import numpy as np
            import pandas as pd

            columns = list(pd.read_csv(path, nrows=0).columns)
        except Exception as exc:
            logger.warning("Station output is unreadable: %s (%s)", path, exc)
            missing.append(path)
            continue
        absent = [column for column in required_columns if column not in columns]
        finite = {column: False for column in required_columns if column in columns}
        if finite:
            try:
                for chunk in pd.read_csv(path, usecols=list(finite), chunksize=100_000):
                    for column in finite:
                        if not finite[column]:
                            values = pd.to_numeric(chunk[column], errors="coerce").to_numpy(dtype=float)
                            finite[column] = bool(np.isfinite(values).any())
                    if all(finite.values()):
                        break
            except Exception as exc:
                logger.warning("Station output is unreadable: %s (%s)", path, exc)
                missing.append(path)
                continue
        no_finite = [column for column, present in finite.items() if not present]
        if absent or no_finite:
            logger.warning(
                "Station output %s is missing/empty for requested columns: missing=%s no_finite=%s",
                path,
                absent,
                no_finite,
            )
            missing.append(path)
    return missing


def missing_expected_outputs(
    output_dir: Path,
    task: dict[str, Any],
    *,
    build_runtime_info_fn: RuntimeInfoBuilder | None = None,
) -> list[Path]:
    """Return requested outputs that are absent or unreadable."""
    metric_vars = task_output_requirement(task, "metrics")
    score_vars = task_output_requirement(task, "scores")
    expected = expected_output_paths(output_dir, task, build_runtime_info_fn=build_runtime_info_fn)
    if not expected:
        existing_outputs = find_existing_outputs(output_dir, task)
        return [] if any(output_file_is_readable(path) for path in existing_outputs) else [output_dir]

    required_by_path: dict[Path, str] = {}
    for name, path in zip(metric_vars, expected[: len(metric_vars)]):
        required_by_path[path] = name
    for name, path in zip(score_vars, expected[len(metric_vars) :]):
        required_by_path[path] = name
    missing = [
        path
        for path in expected
        if not output_file_is_readable(path, required_by_path.get(path) if path.suffix.lower() != ".csv" else None)
    ]
    missing.extend(
        station_outputs_missing_required_columns(output_dir, task, build_runtime_info_fn=build_runtime_info_fn)
    )
    # Preserve order while avoiding duplicates when an unreadable CSV also has
    # missing columns by construction.
    return list(dict.fromkeys(missing))


def has_complete_outputs(
    output_dir: Path,
    task: dict[str, Any],
    *,
    build_runtime_info_fn: RuntimeInfoBuilder | None = None,
) -> bool:
    """Return True only when all requested task outputs exist."""
    return not missing_expected_outputs(output_dir, task, build_runtime_info_fn=build_runtime_info_fn)


def validate_comparison_only_inputs(
    output_dir: Path,
    tasks: list[dict[str, Any]],
    *,
    build_runtime_info_fn: RuntimeInfoBuilder | None = None,
) -> list[dict[str, Any]]:
    """Ensure comparison-only mode has pre-existing evaluation outputs."""
    errors = []
    for task in tasks:
        missing = missing_expected_outputs(output_dir, task, build_runtime_info_fn=build_runtime_info_fn)
        if not missing:
            continue
        errors.append(
            make_phase_error(
                "preflight",
                "missing prerequisite outputs for comparison-only mode",
                variable=task["var_name"],
                sim=task["sim_source"],
                ref=task["ref_source"],
                missing_outputs=[str(path) for path in missing if path != output_dir],
            )
        )
    return errors


def filter_evaluation_items_with_outputs(output_dir: Path, evaluation_items: list[str]) -> list[str]:
    """Return evaluation items that have at least one readable metrics/scores output file."""
    scores_dir = output_dir / "scores"
    metrics_dir = output_dir / "metrics"
    filtered = []
    for item in evaluation_items:
        item_escaped = glob.escape(item)
        patterns = (f"{item_escaped}_ref_*", f"{item_escaped}_stn_*")
        has_scores = scores_dir.exists() and any(
            any(output_file_is_readable(path) for path in scores_dir.glob(pattern)) for pattern in patterns
        )
        has_metrics = metrics_dir.exists() and any(
            any(output_file_is_readable(path) for path in metrics_dir.glob(pattern)) for pattern in patterns
        )
        if has_scores or has_metrics:
            filtered.append(item)
        else:
            logger.info("Skipping post-processing for '%s': no evaluation outputs found", item)
    return filtered


def task_sources_from_bindings(bindings: Any, variables: list[str]) -> list[Any]:
    """Return task sources from bindings when available."""
    iter_task_sources = getattr(bindings, "iter_task_sources", None)
    if not callable(iter_task_sources):
        return []
    try:
        return list(iter_task_sources(variables))
    except Exception as exc:
        logger.debug("Could not derive task sources for post-phase completeness check: %s", exc)
        return []


def as_list(value: Any) -> list[Any]:
    """Return value as a list while treating strings as scalar values."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def post_phase_tasks_from_namelists(
    namelists: Any,
    evaluation_items: list[str],
    metric_vars: list[str],
    score_vars: list[str],
) -> list[dict[str, Any]]:
    """Build post-phase output checks from legacy namelist source lists."""
    if namelists is None:
        return []

    reference = getattr(namelists, "reference", {}) or {}
    simulation = getattr(namelists, "simulation", {}) or {}
    ref_general = reference.get("general", {})
    sim_general = simulation.get("general", {})

    tasks: list[dict[str, Any]] = []
    for var_name in evaluation_items:
        ref_sources = as_list(ref_general.get(f"{var_name}_ref_source"))
        sim_sources = as_list(sim_general.get(f"{var_name}_sim_source"))
        if not ref_sources or not sim_sources:
            continue

        ref_section = reference.get(var_name, {})
        sim_section = simulation.get(var_name, {})
        for ref_source in ref_sources:
            for sim_source in sim_sources:
                tasks.append(
                    {
                        "var_name": var_name,
                        "sim_source": sim_source,
                        "ref_source": ref_source,
                        "ref_data_type": ref_section.get(f"{ref_source}_data_type", "grid"),
                        "sim_data_type": sim_section.get(f"{sim_source}_data_type", "grid"),
                        "output_requirements": {
                            "metrics": list(metric_vars),
                            "scores": list(score_vars),
                        },
                    }
                )
    return tasks


def post_phase_preflight_errors(
    bindings: Any,
    output_dir: Path,
    evaluation_items: list[str],
    metric_vars: list[str],
    score_vars: list[str],
    namelists: Any | None = None,
    *,
    build_runtime_info_fn: RuntimeInfoBuilder | None = None,
) -> list[dict[str, Any]]:
    """Validate complete task outputs before post-processing helpers run."""
    sources = task_sources_from_bindings(bindings, evaluation_items)
    if sources:
        tasks = [
            {
                "var_name": source.var_name,
                "sim_source": source.sim_source,
                "ref_source": source.ref_source,
                "bindings": bindings,
                "output_requirements": {
                    "metrics": list(metric_vars),
                    "scores": list(score_vars),
                },
            }
            for source in sources
        ]
    else:
        tasks = post_phase_tasks_from_namelists(
            namelists or getattr(bindings, "namelists", None),
            evaluation_items,
            metric_vars,
            score_vars,
        )

    if not tasks:
        return []
    return validate_comparison_only_inputs(output_dir, tasks, build_runtime_info_fn=build_runtime_info_fn)
