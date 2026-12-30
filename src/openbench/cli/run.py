"""openbench run command."""

import logging
import os
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import click

from openbench.cli._names import resolve_variable_filters
from openbench.cli._options import remote_not_implemented_message
from openbench.cli._reference_errors import emit_reference_resolution_error
from openbench.cli._simulation_validation import simulation_root_errors


@click.command()
@click.argument("config", required=False, type=click.Path(exists=True, file_okay=True, dir_okay=False))
@click.option("--dry-run", is_flag=True, help="Check only, don't execute.")
@click.option("--cores", type=int, default=None, help="Override number of CPU cores.")
@click.option(
    "--variable",
    "--variables",
    "variables",
    multiple=True,
    help="Run only specified variable (repeatable). --variables retained as alias.",
)
@click.option(
    "--remote",
    default=None,
    help="[NOT IMPLEMENTED in CLI — use 'openbench gui' for remote runs] Remote host or saved profile name.",
)
@click.option("--dump-config", is_flag=True, help="Write intermediate runner/debug configs to output dir.")
@click.option("--comparison-only", is_flag=True, help="Skip evaluation, only run comparisons on existing results.")
@click.option(
    "--resume",
    is_flag=True,
    help="Reuse compatible preprocessed station data and continue evaluation.",
)
@click.option("--force", is_flag=True, help="Bypass incremental cache and re-run evaluations.")
@click.option("--output-dir", type=click.Path(file_okay=False), default=None, help="Override project.output_dir.")
def run(config, dry_run, cores, variables, remote, dump_config, comparison_only, resume, force, output_dir):
    """Run evaluation from a config file.

    Omit CONFIG to select a project, variables, run mode and CPU cores.

    Performance settings live in ``project.io`` and ``project.dask``:
    NetCDF compression, multi-file NetCDF batch combine, and optional
    dask.distributed workers can be configured in YAML. Environment variables
    such as OPENBENCH_NETCDF_COMPRESSION, OPENBENCH_MFDATASET_BATCH_SIZE, and
    OPENBENCH_DASK override YAML for temporary benchmarking.
    """
    from openbench.config import ConfigError, load_config

    if config is None:
        from openbench.cli._project_wizard import choose_project

        choice = choose_project(run=True)
        if choice is None:
            return
        cfg, selected_mode = choice
        comparison_only = selected_mode == "comparison"
        dry_run = selected_mode == "dry-run"
        resume = selected_mode == "resume"
        force = selected_mode == "force"
    else:
        try:
            cfg = load_config(config)
        except ConfigError as e:
            raise click.ClickException(f"Config error: {e}") from e
    _use_file_only_matplotlib_backend()

    with ExitStack() as dry_run_stack:
        if dry_run:
            from openbench.data._preview_cache import read_only as preview_read_only
            from openbench.data.registry.overlay_audit import suspend_sync

            token = preview_read_only.set(True)
            dry_run_stack.callback(preview_read_only.reset, token)
            dry_run_stack.callback(suspend_sync())
        if remote:
            raise click.ClickException(remote_not_implemented_message(remote))

        _expand_config_paths(cfg)

        # Apply CLI overrides
        if cores is not None:
            if cores < 1:
                raise click.ClickException(f"--cores must be >= 1, got {cores}")
            cfg.project.num_cores = cores
        if output_dir is not None:
            cfg.project.output_dir = _expand_path_value(output_dir)
        if variables:
            cfg.evaluation.variables = resolve_variable_filters(variables, cfg.evaluation.variables)

        missing_refs = [var for var in cfg.evaluation.variables if not cfg.reference.sources.get(var)]
        if missing_refs:
            raise click.ClickException("Config error:\n  missing reference source for: " + ", ".join(missing_refs))

        if comparison_only and not cfg.comparison.enabled:
            raise click.ClickException("--comparison-only requires comparison.enabled: true in the config")
        if comparison_only and cfg.project.only_drawing:
            raise click.ClickException("--comparison-only conflicts with project.only_drawing=true; choose one mode")

        if resume and comparison_only:
            raise click.ClickException("--resume conflicts with --comparison-only; resume already continues evaluation")
        if resume and cfg.project.only_drawing:
            raise click.ClickException("--resume conflicts with project.only_drawing=true")
        if resume and (force or cfg.project.force):
            raise click.ClickException(
                "--resume conflicts with --force/project.force because force rebuilds evaluation inputs"
            )

        output_only = comparison_only or cfg.project.only_drawing
        _run_static_preflight(cfg, check_metric_applicability=not output_only)

        if not output_only:
            sim_errors = simulation_root_errors(cfg)
            if sim_errors:
                details = "\n  ".join(f"{label}: {message}" for label, message in sim_errors)
                raise click.ClickException(f"Config error:\n  {details}")
            fulllist_errors = _simulation_fulllist_errors(cfg)
            if fulllist_errors:
                details = "\n  ".join(fulllist_errors)
                raise click.ClickException(f"Config error:\n  {details}")

        resolved = _resolve_references_for_run(cfg)
        _run_model_preflight(cfg, output_only=output_only)

        if dry_run or dump_config:
            from openbench.config.zenodo import prepare_zenodo
            from openbench.util.exceptions import DataProcessingError

            try:
                cfg = prepare_zenodo(cfg, resolved=resolved, resume=resume, output_only=output_only)
            except DataProcessingError as exc:
                raise click.ClickException(str(exc)) from exc

        if dry_run and comparison_only:
            _validate_comparison_only_dry_run(cfg)
        elif dry_run and cfg.project.only_drawing:
            _validate_existing_outputs_dry_run(cfg)
        elif dry_run:
            _validate_data_files_dry_run(cfg, resolved)

        if dry_run:
            click.secho("Dry run — config valid, would evaluate:", bold=True)
            click.echo(f"  Project: {cfg.project.name}")
            click.echo(f"  Variables: {', '.join(cfg.evaluation.variables)}")
            click.echo(f"  Simulations: {', '.join(cfg.simulation.keys())}")
            click.echo(f"  Metrics: {cfg.metrics or 'all'}")
            click.echo(f"  Force: {force or cfg.project.force}")
            click.echo(f"  Resume: {resume}")
            click.echo(f"  Time alignment: {cfg.project.time_alignment}")
            click.echo(f"  Unified mask: {cfg.project.unified_mask}")
            for r in resolved or []:
                status_icon = "✓" if r.status == "ok" else "⚠" if r.status == "not_found" else "✗"
                click.echo(f"  {status_icon} {r.var_name} → {r.resolved_name} [{r.provenance or r.status}]")
            if dump_config:
                click.echo("  Debug config dump skipped in dry-run mode.")
            return

    # Dump intermediate config only after the same reference resolver path has
    # succeeded, so failed configs and dry-runs do not leave debug artifacts behind.
    if dump_config:
        _dump_debug_config(cfg, comparison_only=comparison_only)

    from openbench.runner.local import run_evaluation

    if comparison_only:
        click.secho(f"Running comparisons only: {cfg.project.name}", bold=True)
    elif resume:
        click.secho(f"Resuming evaluation from compatible preprocessed data: {cfg.project.name}", bold=True)
    else:
        click.secho(f"Running evaluation: {cfg.project.name}", bold=True)
    with _run_file_logging(cfg):
        try:
            results = run_evaluation(cfg, force=force, comparison_only=comparison_only, resume=resume)
        except Exception as e:
            logging.getLogger(__name__).exception("Evaluation failed")
            _release_worker_pools()
            _arm_exit_watchdog(1)
            raise click.ClickException(f"Evaluation failed: {e}") from e

    # Evaluation results are final; tear down worker pools now so lingering
    # workers (e.g. joblib/loky's reusable executor) cannot keep the process
    # alive after the summary below is printed. The GUI and remote runners
    # wait on process exit, so a hang here looks like a stuck run.
    _release_worker_pools()

    status = results.get("status", "success")
    if status == "success" or (status == "partial" and not results.get("errors")):
        if status == "partial":
            click.secho("\n⚠ Evaluation partial success (stations skipped)", fg="yellow", bold=True)
            for result in results.get("evaluated", []):
                summary = result.get("station_summary", {})
                if summary.get("skipped"):
                    click.echo(
                        f"  {result['variable']} ({result['sim']} / {result['ref']}): "
                        f"{summary['succeeded']}/{summary['total']} stations succeeded"
                    )
                    for skipped in summary["skipped"]:
                        click.echo(f"    - {skipped['station']}: {skipped['reason']}")
        else:
            click.secho("\n✓ Evaluation complete", fg="green", bold=True)
        click.echo(f"  Output: {results.get('output_dir', 'unknown')}")
        click.echo(f"  Variables: {len(results.get('variables', []))}")
        click.echo(f"  Simulations: {len(results.get('simulations', []))}")
        _arm_exit_watchdog(0)
        return

    heading = "Evaluation completed with errors" if status == "partial" else "Evaluation failed"
    click.secho(f"\n✗ {heading}", fg="red", bold=True)
    click.echo(f"  Output: {results.get('output_dir', 'unknown')}")
    for error in results.get("errors", []):
        phase = error.get("phase", "evaluation")
        message = error.get("message", "unknown error")
        click.echo(f"  - [{phase}] {message}")
    # Per-error context emitted above; exit silently with non-zero status.
    _arm_exit_watchdog(1)
    raise SystemExit(1)


def _release_worker_pools() -> None:
    """Best-effort teardown of worker pools so the interpreter can exit.

    joblib's loky backend keeps a reusable executor (and its worker
    processes) alive after ``Parallel()`` returns. A stuck or slow worker
    then blocks interpreter shutdown — and because the workers inherit
    stdout/stderr, an orphaned worker also keeps the SSH channel of a remote
    run open even after the main process dies. Kill the pools explicitly
    once results are final.
    """
    try:
        from openbench.util.parallel import shutdown_parallel_engine

        shutdown_parallel_engine()
    except Exception:
        pass
    try:
        from joblib.externals.loky import get_reusable_executor

        get_reusable_executor().shutdown(kill_workers=True)
    except Exception:
        pass
    try:
        import multiprocessing as mp

        for child in mp.active_children():
            child.terminate()
    except Exception:
        pass


def _is_standalone_cli_process() -> bool:
    """True when this process exists only to run the openbench CLI.

    The watchdog below force-exits the whole process; that is only safe when
    the process is ``python -m openbench`` / the ``openbench`` console script.
    Embedders (pytest's CliRunner, API users) keep running after the command
    returns and must never be killed by a leftover timer.
    """
    import sys

    main_module = sys.modules.get("__main__")
    spec = getattr(main_module, "__spec__", None)
    if spec is not None and getattr(spec, "name", "") in {"openbench", "openbench.__main__"}:
        return True
    argv0 = os.path.basename(sys.argv[0] or "")
    return argv0 in {"openbench", "openbench.exe"}


def _use_file_only_matplotlib_backend() -> None:
    """Render figures with Agg in a standalone ``openbench run`` process.

    A run only saves figures, many of them from worker threads. Interactive
    backends (macosx, TkAgg, QtAgg) create a native canvas per figure, which is
    slower and unsafe off the main thread. Embedders keep their backend, and an
    explicit MPLBACKEND still wins.
    """
    if not _is_standalone_cli_process() or os.environ.get("MPLBACKEND"):
        return
    import matplotlib

    matplotlib.use("Agg")


def _arm_exit_watchdog(exit_code: int, timeout: float = 20.0) -> None:
    """Force process exit if interpreter shutdown hangs after a finished run.

    Armed only in a standalone CLI process, after results are printed. The
    daemon timer cannot keep a healthy process alive; it only fires when
    shutdown (e.g. joining a wedged worker thread) blocks an exit that
    should already be over.
    """
    import sys
    import threading

    if not _is_standalone_cli_process():
        return

    def _force_exit():
        sys.stderr.write(
            f"openbench: shutdown did not complete within {timeout:.0f}s (lingering workers); forcing exit.\n"
        )
        try:
            sys.stderr.flush()
            sys.stdout.flush()
        except Exception:
            pass
        os._exit(exit_code)

    timer = threading.Timer(timeout, _force_exit)
    timer.daemon = True
    timer.start()


def _expand_path_value(value):
    if value is None:
        return None
    from openbench.config.user_settings import _REF_ROOT_TOKEN_RE, expand_path_with_ref_root

    expanded = expand_path_with_ref_root(value)
    if _REF_ROOT_TOKEN_RE.search(expanded):
        return expanded
    return os.path.normpath(expanded)


def _expand_config_paths(cfg):
    """Expand shell-style env vars and user paths before preflight/runner use."""
    cfg.project.output_dir = _expand_path_value(cfg.project.output_dir)
    if cfg.reference.data_root:
        cfg.reference.data_root = _expand_path_value(cfg.reference.data_root)
    for override in (cfg.reference.overrides or {}).values():
        for key in ("root_dir", "fulllist"):
            if override.get(key):
                override[key] = _expand_path_value(override[key])
        for variable in (override.get("variables") or {}).values():
            if isinstance(variable, dict) and variable.get("fulllist"):
                variable["fulllist"] = _expand_path_value(variable["fulllist"])
    for entry in cfg.simulation.values():
        entry.root_dir = _expand_path_value(entry.root_dir)
        if entry.fulllist:
            entry.fulllist = _expand_path_value(entry.fulllist)
        for inline in (entry.variables or {}).values():
            if isinstance(inline, dict) and inline.get("fulllist"):
                inline["fulllist"] = _expand_path_value(inline["fulllist"])


def _run_static_preflight(cfg, *, check_metric_applicability=True):
    """Run non-data-mutating checks shared with openbench check."""
    from openbench.cli.check import (
        _config_findings,
        _groupby_static_dataset_findings,
    )

    errors, _warnings = _config_findings(cfg)
    errors.extend(_groupby_static_dataset_findings(cfg))

    if check_metric_applicability:
        from openbench.cli._metric_guidance import (
            effective_metric_tim_res,
            metric_score_errors,
        )
        from openbench.config import ConfigError
        from openbench.data.registry.manager import get_registry

        registry = get_registry()

        try:
            effective_tim_res = effective_metric_tim_res(cfg, registry)
        except ConfigError:
            # Defer resolution ambiguity to the existing
            # reference resolver, which provides actionable guidance.
            effective_tim_res = None

        if effective_tim_res is not None:
            errors.extend(metric_score_errors(cfg, effective_tim_res))

    if errors:
        details = "\n  ".join(errors)
        raise click.ClickException(f"Config error:\n  {details}")


def _run_model_preflight(cfg, *, output_only: bool = False):
    """Run registry-backed simulation model checks shared with openbench check."""
    from openbench.cli.check import _simulation_model_error_messages
    from openbench.data.registry.manager import get_registry

    errors = _simulation_model_error_messages(cfg, get_registry(), output_only=output_only)
    if errors:
        details = "\n  ".join(errors)
        raise click.ClickException(f"Config error:\n  {details}")


def _simulation_fulllist_errors(cfg):
    """Validate only lists used by selected station variables."""
    from openbench.cli.check import _simulation_list_findings
    from openbench.config.adapter import simulation_file_layout
    from openbench.data.registry.manager import get_registry

    errors = []
    for label, entry in cfg.simulation.items():
        if not entry.fulllist and not any(
            isinstance(v, dict) and v.get("fulllist") for v in (entry.variables or {}).values()
        ):
            continue
        registry = get_registry() if not entry.data_type else None
        profile = registry.get_model(entry.model) if registry is not None and hasattr(registry, "get_model") else None
        checked_lists: set[str] = set()
        for var_name in cfg.evaluation.variables:
            layout = simulation_file_layout(entry, profile, var_name)
            if str(layout["data_type"]).lower() != "stn":
                continue
            list_errors, _warnings = _simulation_list_findings(label, var_name, layout, checked_lists)
            errors.extend(list_errors)
    return errors


def _validate_data_files_dry_run(cfg, resolved) -> None:
    """Fail a dry run on the raw-data errors ``openbench check`` reports."""
    from openbench.cli.check import data_file_errors
    from openbench.data.registry.manager import get_registry

    reference_info: list[str] = []
    errors = data_file_errors(cfg, resolved, get_registry(), reference_info=reference_info)
    if errors:
        details = "\n  ".join(errors)
        raise click.ClickException(f"Data files:\n  {details}\nRun `openbench check` for details.")
    for message in reference_info:
        click.echo(f"  {message}")


def _resolve_references_for_run(cfg):
    """Run the resolver path used by real execution and format failures for CLI."""
    from openbench.config.resolver import resolve_all_references
    from openbench.data.registry.manager import get_registry

    try:
        resolved = resolve_all_references(cfg, get_registry(), strict=cfg.project.strict_reference)
    except Exception as e:
        # Report resolver guidance without Click adding a second error message.
        emit_reference_resolution_error(str(e), prefix="Reference resolution failed: ")
        raise SystemExit(1) from e

    problems = [r for r in resolved if getattr(r, "status", "ok") != "ok"]
    if problems:
        lines = []
        for r in problems:
            if r.status == "not_found" and r.source_name:
                lines.append(
                    f"{r.var_name} → {r.source_name} "
                    "(not in registry; runtime fallback is disabled for CLI run preflight)"
                )
            elif r.status == "not_found":
                lines.append(f"{r.var_name}: no reference configured")
            elif r.status == "no_variable":
                lines.append(f"{r.var_name} → {r.resolved_name}: {r.message}")
            else:
                lines.append(f"{r.var_name} → {r.source_name}: {r.message}")
        emit_reference_resolution_error("Reference resolution errors:\n  - " + "\n  - ".join(lines))
        raise SystemExit(1)

    from openbench.data.path_guidance import station_product_notice

    for r in resolved:
        if notice := station_product_notice(getattr(r, "ref_ds", None), getattr(r, "var_map", None)):
            click.secho(notice, fg="yellow", err=True)
    return resolved


def _validate_comparison_only_dry_run(cfg):
    from openbench.runner.local import comparison_only_preflight_errors

    errors = comparison_only_preflight_errors(cfg)
    if errors:
        details = "\n  ".join(error.get("message", "unknown error") for error in errors)
        raise click.ClickException(f"Config error:\n  {details}")


def _validate_existing_outputs_dry_run(cfg):
    from openbench.runner.local import existing_output_preflight_errors

    errors = existing_output_preflight_errors(cfg)
    if errors:
        details = "\n  ".join(error.get("message", "unknown error") for error in errors)
        raise click.ClickException(f"Config error:\n  {details}")


@contextmanager
def _run_file_logging(cfg):
    """Attach a DEBUG file log for one real run invocation."""
    log_dir = (Path(cfg.project.output_dir) / cfg.project.name).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "run.log"

    root_logger = logging.getLogger()
    matplotlib_logger = logging.getLogger("matplotlib")
    previous_root_level = root_logger.level
    previous_matplotlib_level = matplotlib_logger.level
    previous_handler_levels = {handler: handler.level for handler in root_logger.handlers}
    coverage = logging.getLogger("openbench.runner.station_coverage")
    console = logging.StreamHandler()

    handler = None
    handler_added = False
    try:
        handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))

        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"\n=== run started at {datetime.now().isoformat(timespec='seconds')} ===\n")
        for existing in root_logger.handlers:
            if existing.level == logging.NOTSET:
                existing.setLevel(previous_root_level or logging.INFO)
        root_logger.setLevel(logging.DEBUG)
        matplotlib_logger.setLevel(logging.WARNING)
        root_logger.addHandler(handler)
        handler_added = True
        coverage.addHandler(console)
        logging.getLogger(__name__).debug("Run log started: %s", log_path)
        yield log_path
    finally:
        coverage.removeHandler(console)
        console.close()
        if handler is not None:
            if handler_added:
                root_logger.removeHandler(handler)
            handler.close()
        root_logger.setLevel(previous_root_level)
        matplotlib_logger.setLevel(previous_matplotlib_level)
        for existing, level in previous_handler_levels.items():
            existing.setLevel(level)


def _dump_debug_config(cfg, *, comparison_only: bool = False):
    """Write intermediate runner/debug configs to output dir."""
    import os

    import yaml

    from openbench.config.adapter import build_runner_bindings, comparison_only_binding_context

    with comparison_only_binding_context(comparison_only):
        bindings = build_runner_bindings(cfg)
    runner_cfg = bindings.runner_cfg
    namelists = bindings.namelists
    figures = bindings.figures

    basename = str(runner_cfg.basename)
    output_dir = Path(runner_cfg.basedir) / basename
    dump_dir = output_dir / "debug"
    os.makedirs(dump_dir, exist_ok=True)

    files = {
        "runner_config.yaml": asdict(runner_cfg),
        "main_nl.yaml": namelists.main,
        "ref_nml.yaml": namelists.reference,
        "sim_nml.yaml": namelists.simulation,
        "fig_nml.yaml": figures.raw,
    }

    for filename, data in files.items():
        path = dump_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    click.secho(f"Debug configs written to {dump_dir}/", fg="cyan")
    for filename in files:
        click.echo(f"  {filename}")
