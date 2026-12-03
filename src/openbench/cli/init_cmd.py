"""openbench init command — interactive config generator."""

import math
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import click
import yaml

from openbench.cli._wizard import BackRequested, navigation_hint, prompt_fields, prompt_steps
from openbench.cli._wizard import confirm as _wizard_confirm
from openbench.cli._wizard import prompt as _base_wizard_prompt
from openbench.core.evaluation_items import (
    EVALUATION_CATEGORIES,
    EVALUATION_ITEMS,
    LEGACY_CORRECTED_WSE,
    selection_variable_name,
)
from openbench.core.registry import IMPLEMENTED_METRIC_NAMES, IMPLEMENTED_SCORE_NAMES
from openbench.data.registry.schema import reference_years
from openbench.util.names import canonical_variable_name, get_mapping_value_case_insensitive, normalize_name


def _wizard_prompt(text: str, **kwargs):
    """Init prompts accept the short ``b`` for back everywhere."""
    kwargs.setdefault("short_back", True)
    return _base_wizard_prompt(text, **kwargs)


_SEED_MANIFEST_NAME = ".seeded_defaults.yaml"
_UNRESOLVED_ENV_RE = re.compile(r"(\$\{?[A-Za-z_][A-Za-z0-9_]*\}?|%[A-Za-z_][A-Za-z0-9_]*%)")

DEFAULT_METRICS = ["bias", "RMSE", "correlation"]
DEFAULT_SCORES = ["Overall_Score"]
DEFAULT_COMPARISONS = ["Taylor_Diagram", "HeatMap"]
DEFAULT_STATISTICS = ["Mean", "Median", "Min", "Max", "Sum"]

METRIC_OPTIONS = list(IMPLEMENTED_METRIC_NAMES)

SCORE_OPTIONS = list(IMPLEMENTED_SCORE_NAMES)

COMPARISON_OPTIONS = [
    "Taylor_Diagram",
    "Target_Diagram",
    "Whisker_Plot",
    "Parallel_Coordinates",
    "Portrait_Plot_seasonal",
    "Ridgeline_Plot",
    "HeatMap",
    "Kernel_Density_Estimate",
    "Diff_Plot",
    "Diff_Kernel_Density_Estimate",
    "RadarMap",
    "Single_Model_Performance_Index",
    "Relative_Score",
    "Mann_Kendall_Trend_Test",
    "Correlation",
    "Standard_Deviation",
    "Functional_Response",
    "Mean",
    "Median",
    "Min",
    "Max",
    "Sum",
]

STATISTICS_OPTIONS = [
    "Mean",
    "Median",
    "Min",
    "Max",
    "Sum",
    "Standard_Deviation",
    "Mann_Kendall_Trend_Test",
    "Correlation",
    "Functional_Response",
    "Z_Score",
    "Hellinger_Distance",
    "Three_Cornered_Hat",
    "Partial_Least_Squares_Regression",
    "False_Discovery_Rate",
    "ANOVA",
]


@dataclass(frozen=True)
class ReferenceCatalogStatus:
    catalog_path: Path
    exists: bool
    empty: bool
    corrupted: bool = False


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resource_sha256(resource: Any) -> str:
    digest = sha256()
    digest.update(resource.read_bytes())
    return digest.hexdigest()


def _read_seed_manifest(base_dir: Path) -> dict:
    path = base_dir / _SEED_MANIFEST_NAME
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError:
        return {}
    return data if isinstance(data, dict) else {}


def _write_seed_manifest(base_dir: Path, manifest: dict) -> None:
    if manifest:
        (base_dir / _SEED_MANIFEST_NAME).write_text(yaml.safe_dump(manifest, sort_keys=True))


def _copy_default_file_if_missing(
    source: Any,
    target: Path,
    base_dir: Path,
    manifest: dict,
) -> None:
    """Seed target from a bundled default file without overwriting user edits."""
    relative_target = target.relative_to(base_dir).as_posix()
    seed_info = manifest.get(relative_target, {})
    seeded_hash = seed_info.get("sha256") if isinstance(seed_info, dict) else None
    source_hash = _resource_sha256(source) if source.is_file() else None

    if target.exists():
        target_hash = _file_sha256(target)
        if source_hash is not None and target_hash == source_hash:
            manifest[relative_target] = {"sha256": target_hash}
            return
        if not seeded_hash or target_hash != seeded_hash:
            return

    if not source.is_file():
        manifest.pop(relative_target, None)
        return

    target.write_bytes(source.read_bytes())
    manifest[relative_target] = {"sha256": _file_sha256(target)}


def _ensure_empty_yaml_overlay(target: Path, base_dir: Path, manifest: dict) -> None:
    """Create an empty user overlay, replacing old untouched seeded copies."""
    relative_target = target.relative_to(base_dir).as_posix()
    seed_info = manifest.get(relative_target, {})
    seeded_hash = seed_info.get("sha256") if isinstance(seed_info, dict) else None
    seed_kind = seed_info.get("kind") if isinstance(seed_info, dict) else None

    if target.exists():
        if seed_kind != "empty-overlay" and seeded_hash and _file_sha256(target) == seeded_hash:
            target.write_text("{}\n")
            manifest[relative_target] = {
                "sha256": _file_sha256(target),
                "kind": "empty-overlay",
            }
        return

    target.write_text("{}\n")
    manifest[relative_target] = {
        "sha256": _file_sha256(target),
        "kind": "empty-overlay",
    }


def ensure_user_registry_overlays(user_dir: str | Path | None = None) -> Path:
    """Create the per-user registry overlay skeleton and seed custom filters."""
    from openbench.config.user_settings import get_user_config_dir

    base_dir = get_user_config_dir(user_dir)
    references_dir = base_dir / "references"
    models_dir = base_dir / "models"
    custom_dir = base_dir / "custom"

    references_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    custom_dir.mkdir(parents=True, exist_ok=True)

    seed_manifest = _read_seed_manifest(base_dir)
    _ensure_empty_yaml_overlay(
        references_dir / "reference_catalog.yaml",
        base_dir,
        seed_manifest,
    )
    _ensure_empty_yaml_overlay(
        references_dir / "reference_profiles.yaml",
        base_dir,
        seed_manifest,
    )
    _ensure_empty_yaml_overlay(
        models_dir / "model_catalog.yaml",
        base_dir,
        seed_manifest,
    )
    custom_source_dir = files("openbench.data.custom")
    custom_filters = sorted(
        (child for child in custom_source_dir.iterdir() if child.name.endswith("_filter.py") and child.is_file()),
        key=lambda child: child.name,
    )
    for custom_filter in custom_filters:
        _copy_default_file_if_missing(
            custom_filter,
            custom_dir / custom_filter.name,
            base_dir,
            seed_manifest,
        )
    _write_seed_manifest(base_dir, seed_manifest)

    return base_dir


def _default_init_output_path() -> Path:
    return Path(f"openbench_init_{datetime.now().strftime('%Y%m%d-%H%M%S')}.yaml")


def _expand_output_file_path(value: str | Path) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if _UNRESOLVED_ENV_RE.search(expanded):
        raise click.ClickException(f"Output path contains unresolved environment variable: {value}")
    path = Path(expanded)
    if path.exists() and path.is_dir():
        raise click.ClickException(f"Output path must be a file, got directory: {path}")
    if path.exists() and not path.is_file():
        raise click.ClickException(f"Output path must be a regular file: {path}")
    return path


def _expand_project_output_dir(value: str | Path) -> str:
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if _UNRESOLVED_ENV_RE.search(expanded):
        raise click.ClickException(f"project.output_dir contains unresolved environment variable: {value}")
    return expanded


def _atomic_text_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with NamedTemporaryFile(
            "w",
            delete=False,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            encoding="utf-8",
        ) as tmp:
            tmp.write(text)
            tmp_path = Path(tmp.name)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _default_min_year_threshold_for_span(syear: int, eyear: int) -> int:
    from openbench.config.schema import ProjectConfig

    default = ProjectConfig(name="_", output_dir=".", years=[syear, eyear]).min_year_threshold
    span_years = max(1, int(eyear) - int(syear) + 1)
    return min(default, span_years)


def _coerce_year_span(years) -> tuple[int, int] | None:
    if not years or not isinstance(years, (list, tuple)) or len(years) < 2:
        return None
    try:
        start = int(years[0])
        end = int(years[1])
    except (TypeError, ValueError):
        return None
    if end < start:
        return None
    return start, end


def _year_spans_overlap(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return max(left[0], right[0]) <= min(left[1], right[1])


def _format_year_span(span: tuple[int, int]) -> str:
    return f"{span[0]}-{span[1]}"


def _selected_reference_items(selected_refs: dict):
    """Iterate variable/source pairs for both single and multi-reference choices."""
    for variable, refs in selected_refs.items():
        for ref in refs if isinstance(refs, list) else [refs]:
            yield variable, ref


def _warn_reference_year_coverage(selected_refs: dict, project_years: tuple[int, int]) -> None:
    for variable, ref in _selected_reference_items(selected_refs):
        mapping = get_mapping_value_case_insensitive(getattr(ref, "variables", {}) or {}, variable)
        ref_years = _coerce_year_span(reference_years(ref, mapping))
        if ref_years is None or _year_spans_overlap(project_years, ref_years):
            continue
        click.secho(
            "  Warning: reference "
            f"{getattr(ref, 'name', '<unknown>')} for {variable} covers "
            f"{_format_year_span(ref_years)}, outside project years "
            f"{_format_year_span(project_years)}.",
            fg="yellow",
        )


def _warn_simulation_case_year_coverage(cases: list, project_years: tuple[int, int]) -> None:
    for case in cases:
        case_years = _coerce_year_span(getattr(case, "years", None))
        if case_years is None or _year_spans_overlap(project_years, case_years):
            continue
        click.secho(
            "  Warning: simulation case "
            f"{getattr(case, 'label', '<unknown>')} covers "
            f"{_format_year_span(case_years)}, outside project years "
            f"{_format_year_span(project_years)}.",
            fg="yellow",
        )


def _expand_existing_directory(value: str | Path, label: str) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    if not path.exists() or not path.is_dir():
        raise click.ClickException(f"{label} does not exist: {path}")
    return path


def _reference_catalog_status(user_dir: str | Path | None = None) -> ReferenceCatalogStatus:
    from openbench.config.user_settings import get_user_config_dir

    base_dir = get_user_config_dir(user_dir)
    catalog_path = base_dir / "references" / "reference_catalog.yaml"
    if not catalog_path.exists():
        return ReferenceCatalogStatus(catalog_path=catalog_path, exists=False, empty=True)

    try:
        content = yaml.safe_load(catalog_path.read_text()) or {}
    except yaml.YAMLError:
        return ReferenceCatalogStatus(
            catalog_path=catalog_path,
            exists=True,
            empty=False,
            corrupted=True,
        )

    return ReferenceCatalogStatus(
        catalog_path=catalog_path,
        exists=True,
        empty=not bool(content),
    )


def _resolve_reference_root(ref_root: str | Path | None = None) -> Path:
    from openbench.config.user_settings import resolve_reference_root

    if ref_root:
        return _expand_existing_directory(ref_root, "Reference data root")

    env_root = resolve_reference_root()
    default = None
    if env_root:
        expanded = Path(os.path.expandvars(os.path.expanduser(env_root)))
        if expanded.exists() and expanded.is_dir():
            default = str(expanded)
        else:
            click.secho(
                f"Configured reference root is not available: {expanded}",
                fg="yellow",
            )

    if default is None:
        local_reference = Path.cwd() / "Reference"
        if local_reference.exists() and local_reference.is_dir():
            default = str(local_reference)

    if default:
        value = click.prompt("  Reference data root", default=default)
    else:
        value = click.prompt("  Reference data root")
    return _expand_existing_directory(value, "Reference data root")


def _scan_reference_variants(ref_root: Path) -> list:
    from openbench.data.registry.scanner import scan_reference_directory

    def _progress(msg):
        click.echo(msg)

    def _scan_once():
        old_ref_root = os.environ.get("OPENBENCH_REF_ROOT")
        os.environ["OPENBENCH_REF_ROOT"] = str(ref_root.expanduser().resolve())
        click.secho(f"Scanning {ref_root} (dry run)...", bold=True)
        skipped_now = []
        try:
            groups_now = scan_reference_directory(
                ref_root,
                on_progress=_progress,
                on_skip=skipped_now.append,
            )
        finally:
            if old_ref_root is None:
                os.environ.pop("OPENBENCH_REF_ROOT", None)
            else:
                os.environ["OPENBENCH_REF_ROOT"] = old_ref_root
        return groups_now, skipped_now

    groups, skipped = _scan_once()

    while skipped:
        from openbench.cli.data import (
            _create_ignore_profiles_for_scan_skips,
            _create_profiles_for_scan_skips,
            _format_scan_skip_key,
            _print_scan_skip_report,
            _profile_rescue_supported,
            _prompt_scan_skip_action,
            _scan_skip_keys,
        )

        click.echo()
        _print_scan_skip_report(skipped)
        action = _prompt_scan_skip_action(
            len(skipped),
            can_profile=any(_profile_rescue_supported(item) for item in skipped),
        )
        if action == "s":
            click.secho("Continuing after skipping unsupported folders.", fg="yellow")
            break
        if action == "a":
            raise click.ClickException("Reference scan cancelled because unsupported folders were not skipped.")
        if action == "i":
            before_skip_keys = _scan_skip_keys(skipped)
            updated = _create_ignore_profiles_for_scan_skips(skipped)
            if updated == 0:
                raise click.ClickException("No ignore profiles were created from the skipped folders.")
            click.secho(f"Updated {updated} ignore profile(s). Rescanning...", fg="green")
        else:
            before_skip_keys = _scan_skip_keys(skipped)
            try:
                updated = _create_profiles_for_scan_skips(skipped, ref_root)
            except BackRequested:
                click.secho("Returning to the unsupported-folder action menu.", fg="yellow")
                continue
            if updated == 0:
                raise click.ClickException("No reference profiles were created from the skipped folders.")
            click.secho(f"Updated {updated} reference profile(s). Rescanning...", fg="green")

        click.echo()
        groups, skipped = _scan_once()
        if skipped and _scan_skip_keys(skipped) == before_skip_keys:
            unresolved = ", ".join(sorted(_format_scan_skip_key(key) for key in before_skip_keys))
            raise click.ClickException(f"Profile handling did not resolve unsupported folder(s): {unresolved}")

    variants = []
    for group in groups:
        variants.extend(variant for _, variant in sorted(group.variants.items()))

    click.echo()
    if not variants:
        click.secho(
            f"[DRY RUN] No datasets matching OpenBench reference layouts were found under {ref_root}.",
            fg="yellow",
        )
        click.echo(
            "Expected Station/<Category>/<Variable>/<Dataset>/... or "
            "Grid/{LowRes,MidRes,HigRes}/<Category>/<Variable>/<Dataset>/..."
        )
        return variants

    click.secho(
        f"[DRY RUN] Found {len(variants)} dataset(s) to register/update. No catalog changes made yet.",
        fg="cyan",
        bold=True,
    )
    for variant in variants[:30]:
        click.echo(
            f"  {variant.registry_name:<35} {variant.data_type:<5} "
            f"{variant.category:<10} {len(variant.variables)} vars, "
            f"{variant.file_count} files"
        )
    if len(variants) > 30:
        click.echo(f"  ... {len(variants) - 30} more")
    click.echo()
    return variants


def _register_reference_variants(variants: list, catalog_path: Path, ref_root: Path | None = None) -> Path:
    from openbench.data.registry.manager import clear_registry_cache
    from openbench.data.registry.scanner import register_scanned_datasets_batch

    def _multi_var_handler(var_name, sub_dir, all_vars):
        if not all_vars:
            click.secho(f"  No selectable NC variables found for {sub_dir}/ ({var_name}); skipping.", fg="yellow")
            return None
        click.echo()
        click.secho(f"  Multiple variables in {sub_dir}/ (evaluating: {var_name}):", fg="yellow")
        for i, var in enumerate(all_vars, 1):
            desc = var.get("long_name") or var.get("standard_name") or ""
            suffix = f"  - {desc}" if desc else ""
            click.echo(f"    [{i}] {var['name']:<20} {var['unit']:<15} {var['dims']}{suffix}")
        while True:
            try:
                choice = _wizard_prompt("  Select variable number", type=int, default=1)
                break
            except BackRequested:
                click.secho("  Already at the first variable selection.", fg="yellow")
        if choice < 1 or choice > len(all_vars):
            raise click.ClickException(
                f"Variable choice out of range for {sub_dir}/ ({var_name}): {choice} (expected 1-{len(all_vars)})"
            )
        idx = choice - 1
        selected = all_vars[idx]["name"]
        click.echo(f"  Selected {selected} for {sub_dir}/ ({var_name})")
        return selected

    def _progress(msg):
        click.secho(f"  {msg.strip()}", fg="green")

    old_ref_root = os.environ.get("OPENBENCH_REF_ROOT")
    if ref_root is not None:
        os.environ["OPENBENCH_REF_ROOT"] = str(ref_root.expanduser().resolve())
    try:
        written_path = register_scanned_datasets_batch(
            variants,
            catalog_path=catalog_path,
            on_multi_var=_multi_var_handler,
            on_progress=_progress,
        )
    finally:
        if ref_root is not None:
            if old_ref_root is None:
                os.environ.pop("OPENBENCH_REF_ROOT", None)
            else:
                os.environ["OPENBENCH_REF_ROOT"] = old_ref_root
    clear_registry_cache()
    return written_path


def _init_reference_registry_preflight(
    status: ReferenceCatalogStatus,
    ref_root: str | Path | None = None,
    refresh_ref: bool = False,
) -> None:
    from openbench.config.user_settings import remember_reference_root

    if status.corrupted:
        raise click.ClickException(
            f"Reference catalog is corrupt: {status.catalog_path}. "
            "Restore it from a backup, delete it and rescan, or run "
            "`openbench ref scan ROOT --auto` after moving the broken file aside."
        )

    if not status.exists or status.empty:
        click.secho(
            "The user reference overlay has no entries; the bundled reference catalog is still available.",
            fg="yellow",
        )

    root = _resolve_reference_root(ref_root)
    settings_path = remember_reference_root(root)
    click.echo(f"Saved reference root: {root} ({settings_path})")
    if not refresh_ref:
        click.echo(f"Reference catalog was not rescanned; re-run with --refresh-ref to rescan {root}.")
        click.echo()
        return

    click.echo("Rescanning the reference root because --refresh-ref was set.")
    variants = _scan_reference_variants(root)
    if not variants:
        click.secho(
            "No datasets were discovered to register; the bundled catalog remains available.",
            fg="yellow",
        )
        click.echo()
        return
    written_path = _register_reference_variants(variants, status.catalog_path, ref_root=root)
    click.secho(f"Reference catalog updated: {written_path}", fg="green")
    click.echo()


def _validate_selected_reference_data(selected: dict[str, object], years: tuple[int, int] | None = None) -> None:
    """Fail init when a selected registry entry does not resolve to local data.

    With ``years`` (the evaluation period), also require the grid files
    preprocessing will read, named from the entry's prefix/suffix.
    """
    from types import SimpleNamespace

    from openbench.cli.check import (
        _expanded_reference_path,
        _file_candidate_names,
        _probe_years,
        data_file_findings,
        reference_data_findings,
    )
    from openbench.config.adapter import reference_data_dir
    from openbench.util.names import get_mapping_key_case_insensitive

    errors = []
    cfg = SimpleNamespace(reference=SimpleNamespace(data_root=None))
    for variable, ref in _selected_reference_items(selected):
        name = getattr(ref, "name", "<unknown>")
        mappings = getattr(ref, "variables", None) or {}
        key = get_mapping_key_case_insensitive(mappings, variable)
        var_map = mappings.get(key) if key is not None else None
        root, directory = reference_data_dir(cfg, ref, var_map, None)
        ref_errors, warnings, _info = reference_data_findings(ref, var_map, root, directory)
        if (
            not ref_errors
            and not any("no NetCDF files" in message for message in warnings)
            and getattr(ref, "data_type", None) != "stn"
            and years is not None
            and var_map is not None
        ):
            file_errors, file_warnings = data_file_findings(
                "Reference",
                str(_expanded_reference_path(str(directory))[0]),
                prefix=getattr(var_map, "prefix", ""),
                suffix=getattr(var_map, "suffix", ""),
                data_groupby=getattr(ref, "data_groupby", "Year"),
                years=_probe_years(list(years), reference_years(ref, var_map)),
                prefix_fallback=getattr(var_map, "prefix_fallback", None),
                compute=getattr(var_map, "compute", None),
                standard_varname=variable,
                fallback_varnames=_file_candidate_names(getattr(var_map, "varname", None))[:1]
                + _file_candidate_names([], getattr(var_map, "fallbacks", None)),
                candidate_varnames=_file_candidate_names(
                    getattr(var_map, "varname", None), getattr(var_map, "fallbacks", None)
                ),
            )
            ref_errors.extend(file_errors)
            warnings.extend(file_warnings)
        errors.extend(f"{variable} / {name}: {message}" for message in ref_errors)
        for message in warnings:
            click.secho(f"{variable} / {name}: {message}", fg="yellow")

    if errors:
        details = "\n".join(f"  - {error}" for error in errors)
        raise click.ClickException(
            f"Selected reference data is not ready:\n{details}\n"
            "Correct OPENBENCH_REF_ROOT/the registry path, or use --no-ref-check to generate a template."
        )


def _parse_simulation_roots(value: str) -> list[str]:
    roots: list[str] = []
    for item in value.split(","):
        text = item.strip()
        if not text:
            continue
        path = Path(os.path.expandvars(os.path.expanduser(text)))
        if not path.exists() or not path.is_dir():
            raise click.ClickException(f"Simulation data root does not exist: {path}")
        roots.append(str(path))
    return roots


def _parse_simulation_root_values(values: tuple[str, ...] | list[str]) -> list[str]:
    roots: list[str] = []
    for value in values:
        roots.extend(_parse_simulation_roots(value))
    return roots


def _scan_simulation_config(
    roots: list[str],
    *,
    model_name: str,
    output_path: str | Path,
    project_years: tuple[int, int] | None = None,
    case_depth: int,
    case_pattern: str | None,
    exclude: tuple[str, ...],
    climatology: str,
) -> dict | None:
    from openbench.cli.sim import (
        _handle_climatology_candidates,
        _print_scan_summary,
        _simulation_yaml,
    )
    from openbench.data.sim_scanner import materialize_station_cases, scan_simulation_roots

    def _run_scan(current_model_name: str):
        result = scan_simulation_roots(
            roots,
            model_name=current_model_name,
            case_depth=case_depth,
            case_pattern=case_pattern,
            exclude=exclude,
            climatology=climatology,
        )
        if not result.cases:
            raise click.ClickException("Simulation scan found no cases.")

        _handle_climatology_candidates(
            result,
            climatology=climatology,
            auto=False,
            dry_run=False,
        )
        _print_scan_summary(result, dry_run=False)
        return result

    result = _run_scan(model_name)

    if result.unresolved:
        labels = ", ".join(case.label for case in result.unresolved)
        if model_name == "auto":
            retry_model = _wizard_prompt(
                "  Model profile for unresolved simulation case(s)",
                default="",
                show_default=False,
            ).strip()
            if retry_model:
                result = _run_scan(retry_model)
                if not result.unresolved:
                    model_name = retry_model
            labels = ", ".join(case.label for case in result.unresolved)
        if result.unresolved:
            hint = (
                "Pass --sim-model MODEL for an existing profile, or register the model first."
                if model_name != "auto"
                else "Register the model first or re-run with --sim-model MODEL."
            )
            raise click.ClickException(f"Simulation scan has unresolved model inference for: {labels}. {hint}")

    labels = [case.label for case in result.cases]
    click.echo(f"  Found {len(labels)} simulation case(s): {', '.join(labels)}")
    click.echo("  Answer 'no' to enter different roots or add simulations manually.")
    if not _wizard_confirm("  Use these scanned simulation cases?", default=True):
        return None

    output = Path(output_path)
    station_output = output.with_name(f"{output.stem}_sim_station_lists")
    materialize_station_cases(result, station_output, allow_partial=False)
    partial_station_cases = [case for case in result.cases if case.station_dropped_sites]
    if partial_station_cases:
        labels = ", ".join(case.label for case in partial_station_cases)
        raise click.ClickException(
            f"Station materialization dropped sites for: {labels}. "
            "Run `openbench sim scan ... --allow-partial-stations` to inspect and publish "
            "a simulation fragment explicitly."
        )
    if project_years is not None:
        _warn_simulation_case_year_coverage(result.cases, project_years)
    return _simulation_yaml(result)["simulation"]


def _prompt_manual_simulations(mgr) -> dict:
    models = mgr.list_models()
    known_model_names = {m.name.lower() for m in models}
    if models:
        click.echo("  Known models:")
        for i, m in enumerate(models, 1):
            click.echo(f"    [{i}] {m.name} ({len(m.variables)} variables)")

    simulation = {}
    model_default = ""
    entry_defaults = None
    while True:
        click.echo()
        try:
            model_input = _wizard_prompt(
                "  Model name (or number from list, empty to finish)",
                default=model_default,
            )
        except BackRequested:
            if not simulation:
                raise
            previous_label, previous = simulation.popitem()
            model_default = previous["model"]
            entry_defaults = (previous["root_dir"], previous_label)
            click.secho("  Returning to the previous simulation.", fg="yellow")
            continue
        if not model_input:
            break

        if model_input.isdigit() and models:
            midx = int(model_input) - 1
            if 0 <= midx < len(models):
                model_name = models[midx].name
            else:
                model_name = model_input
        else:
            model_name = model_input

        root_default, label_default = entry_defaults or (None, model_name)
        try:
            values = prompt_fields(
                [
                    (
                        "root_dir",
                        f"  Data root directory for {model_name}",
                        {"default": root_default, "short_back": True}
                        if root_default is not None
                        else {"short_back": True},
                    ),
                    ("label", "  Label for this run", {"default": label_default, "short_back": True}),
                ]
            )
        except BackRequested:
            model_default = model_input
            continue
        root_dir = values["root_dir"]
        if known_model_names and model_name.lower() not in known_model_names:
            click.secho(
                f"  Warning: model is not registered: {model_name}",
                fg="yellow",
            )
        root_path = Path(os.path.expandvars(os.path.expanduser(root_dir)))
        if _UNRESOLVED_ENV_RE.search(str(root_path)):
            click.secho(
                f"  Warning: simulation root contains an unresolved environment variable: {root_dir}",
                fg="yellow",
            )
        elif not root_path.exists() or not root_path.is_dir():
            click.secho(
                f"  Warning: simulation root does not exist yet: {root_path}",
                fg="yellow",
            )
        label = values["label"]
        if label in simulation:
            click.secho(f"  Label already exists: {label}. Choose a different label.", fg="red")
            model_default = model_input
            entry_defaults = (root_dir, label)
            continue

        simulation[label] = {"model": model_name, "root_dir": root_dir}
        click.echo(f"  Added: {label}")
        model_default = ""
        entry_defaults = None

    if not simulation:
        click.secho("  No simulations added. Adding placeholder.", fg="yellow")
        simulation["MyModel"] = {"model": "MyModel", "root_dir": "/path/to/data"}

    return simulation


def _common_non_null_value(values) -> object | None:
    non_null = [value for value in values if value is not None]
    if not non_null:
        return None
    first = non_null[0]
    if all(value == first for value in non_null):
        return first
    return None


def _simulation_entries_with_defaults(simulation: dict) -> list[dict]:
    defaults = simulation.get("_defaults", {})
    if not isinstance(defaults, dict):
        defaults = {}

    entries = []
    for label, entry in simulation.items():
        if label == "_defaults" or not isinstance(entry, dict):
            continue
        entries.append({**defaults, **entry})
    return entries


def _infer_project_resolution_fields(selected_refs: dict, simulation: dict) -> dict:
    refs = [ref for _, ref in _selected_reference_items(selected_refs)]
    sim_entries = _simulation_entries_with_defaults(simulation)
    sim_tim_res = _common_non_null_value(entry.get("tim_res") for entry in sim_entries)
    sim_grid_res = _common_non_null_value(entry.get("grid_res") for entry in sim_entries)
    ref_tim_res = _common_non_null_value(getattr(ref, "tim_res", None) for ref in refs)
    ref_grid_res = _common_non_null_value(getattr(ref, "grid_res", None) for ref in refs)

    fields = {}
    # Every source must be able to supply the target cadence, so use the
    # coarsest known time resolution across simulations and references.
    from openbench.data.registry._tim_res import _tim_res_rank

    tim_res_values = _unique_non_null_values(
        [entry.get("tim_res") for entry in sim_entries] + [getattr(ref, "tim_res", None) for ref in refs]
    )
    ranked_tim_res = [(_tim_res_rank(str(value)), value) for value in tim_res_values]
    ranked_tim_res = [item for item in ranked_tim_res if item[0] >= 0]
    tim_res = min(ranked_tim_res)[1] if ranked_tim_res else sim_tim_res or ref_tim_res

    # Spatial resolution follows selected references first because target
    # grids are usually chosen from reference products.
    grid_res = ref_grid_res if ref_grid_res is not None else sim_grid_res
    if tim_res is not None:
        fields["tim_res"] = tim_res
    if grid_res is not None:
        fields["grid_res"] = grid_res
    return fields


def _unique_non_null_values(values) -> list:
    result = []
    for value in values:
        if value in (None, ""):
            continue
        if value in result:
            continue
        result.append(value)
    return result


TIME_ALIGNMENT_OPTIONS = ("intersection", "per_pair", "strict")
_UNSET_WORDS = {"", "none"}


class _NumericRangeType(click.ParamType):
    """Parse ``min,max`` into a validated two-float list."""

    name = "range"

    def __init__(self, lower: float, upper: float):
        self.lower = lower
        self.upper = upper

    def convert(self, value, param, ctx):
        if isinstance(value, (list, tuple)):
            parts = list(value)
        else:
            parts = [part for part in re.split(r"[,\s]+", str(value).strip()) if part]
        try:
            low, high = (float(part) for part in parts)
        except (TypeError, ValueError):
            self.fail(
                f"enter two numbers separated by a comma, e.g. {self.lower:g},{self.upper:g}",
                param,
                ctx,
            )
        if not self.lower <= low < high <= self.upper:
            self.fail(
                f"need {self.lower:g} <= min < max <= {self.upper:g}, got {low:g},{high:g}",
                param,
                ctx,
            )
        return [low, high]


_TIM_RES_CHOICES_TEXT = "Year, Month, Day, Hour, 3Hour, 6Hour, 8Day, Nmonth (e.g. 3month), climatology-month/-year"
_MIXED_SIM_UNSET_MESSAGE = (
    "the simulations use different {name} values, so a target is required ('none' would fail openbench check)"
)


class _TargetTimResType(click.ParamType):
    """Accept a supported tim_res, or ``none`` to leave it unset unless one is required."""

    name = "tim_res"

    def __init__(self, *, required: bool = False):
        self.required = required

    def convert(self, value, param, ctx):
        text = "" if value is None else str(value).strip()
        if text.lower() in _UNSET_WORDS:
            if self.required:
                self.fail(_MIXED_SIM_UNSET_MESSAGE.format(name="tim_res"), param, ctx)
            return None
        from openbench.config.loader import ConfigError, _validated_optional_tim_res

        if re.fullmatch(r"[1-9]\d*month", text, flags=re.IGNORECASE):
            text = text.lower()  # the loader only accepts the lower-case Nmonth form
        try:
            return _validated_optional_tim_res(text, "tim_res")
        except ConfigError:
            self.fail(f"unsupported tim_res {value!r}; choose one of: {_TIM_RES_CHOICES_TEXT}", param, ctx)


class _TargetGridResType(click.ParamType):
    """Accept a positive grid spacing in degrees, or ``none`` to leave it unset unless one is required."""

    name = "grid_res"

    def __init__(self, *, required: bool = False):
        self.required = required

    def convert(self, value, param, ctx):
        if value is None or str(value).strip().lower() in _UNSET_WORDS:
            if self.required:
                self.fail(_MIXED_SIM_UNSET_MESSAGE.format(name="grid_res"), param, ctx)
            return None
        try:
            grid_res = float(value)
        except (TypeError, ValueError):
            self.fail(f"enter a positive number of degrees (e.g. 0.5) or 'none', got {value!r}", param, ctx)
        if not math.isfinite(grid_res) or grid_res <= 0:
            self.fail(f"grid_res must be a positive finite number, got {value!r}", param, ctx)
        return grid_res


class _NumCoresType(click.ParamType):
    """Accept a positive core count, or ``auto`` for all CPU cores."""

    name = "cores"

    def convert(self, value, param, ctx):
        if value is None or str(value).strip().lower() in {"", "auto"}:
            return None
        try:
            cores = int(str(value).strip())
        except ValueError:
            self.fail(f"enter a whole number of cores or 'auto', got {value!r}", param, ctx)
        if cores < 1:
            self.fail(f"number of cores must be at least 1 (or 'auto'), got {cores}", param, ctx)
        return cores


def _parse_item_selection(selection: str, options: list[str]) -> list[str]:
    selected = []
    invalid = []
    by_lower = {option.lower(): option for option in options}
    for token in selection.split(","):
        item = token.strip()
        if not item:
            continue
        if item.isdigit():
            index = int(item)
            if 1 <= index <= len(options):
                selected.append(options[index - 1])
            else:
                invalid.append(f"{item} (expected 1-{len(options)})")
            continue
        match = by_lower.get(item.lower())
        if match:
            selected.append(match)
        else:
            invalid.append(item)
    if invalid:
        raise ValueError(
            "unknown item(s): " + ", ".join(invalid) + ". Use numbers or names from the list, separated by commas."
        )
    if not selected:
        raise ValueError("select at least one item.")
    return _unique_preserving_order(selected)


class _ItemSelectionType(click.ParamType):
    """Parse comma-separated numbers or names from a fixed option list."""

    name = "selection"

    def __init__(self, options: list[str]):
        self.options = list(options)

    def convert(self, value, param, ctx):
        if isinstance(value, list):
            return value
        try:
            return _parse_item_selection(str(value), self.options)
        except ValueError as exc:
            self.fail(str(exc), param, ctx)


def _echo_numbered_options(options: list[str], defaults: list[str], *, max_columns: int = 3) -> None:
    default_set = set(defaults)
    number_width = len(str(len(options)))
    cells = [
        f"[{index:>{number_width}}] {name}{'*' if name in default_set else ''}" for index, name in enumerate(options, 1)
    ]
    cell_width = max(len(cell) for cell in cells) + 2
    columns = max(1, min(max_columns, 96 // cell_width))
    for start in range(0, len(cells), columns):
        row = "".join(cell.ljust(cell_width) for cell in cells[start : start + columns])
        click.echo("    " + row.rstrip())
    click.echo("    (* = default)")


def _format_number(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def _prompt_domain_runtime_options(project_resolution: dict, simulation: dict, state: dict) -> dict:
    """Ask for spatial domain, target resolution, alignment, group-by and cores."""
    sim_entries = _simulation_entries_with_defaults(simulation)
    sim_tim_values = _unique_non_null_values(entry.get("tim_res") for entry in sim_entries)
    sim_grid_values = _unique_non_null_values(entry.get("grid_res") for entry in sim_entries)
    inferred_tim = project_resolution.get("tim_res")
    inferred_grid = project_resolution.get("grid_res")
    tim_default = inferred_tim or (sim_tim_values[0] if sim_tim_values else None)
    grid_default = inferred_grid if inferred_grid is not None else (sim_grid_values[0] if sim_grid_values else None)
    cpu_count = os.cpu_count() or 1

    defaults = {
        "lat_range": "-90,90",
        "lon_range": "-180,180",
        "tim_res": str(tim_default) if tim_default else "none",
        "grid_res": _format_number(grid_default) if grid_default is not None else "none",
        "time_alignment": "intersection",
        "IGBP_groupby": False,
        "PFT_groupby": False,
        "climate_zone_groupby": False,
        "num_cores": "auto",
    }
    defaults.update(state)

    def ask(key: str, text: str, param_type, *explanation: str, unset_word: str = "none") -> Any:
        for line in explanation:
            click.echo(line)
        value = _wizard_prompt(text, type=param_type, default=defaults[key])
        defaults[key] = _format_prompt_default(value, unset_word=unset_word)
        state[key] = defaults[key]
        return value

    def ask_yes_no(key: str, text: str, *explanation: str) -> bool:
        for line in explanation:
            click.echo(line)
        defaults[key] = _wizard_confirm(text, default=defaults[key])
        state[key] = defaults[key]
        return defaults[key]

    tim_required = len(sim_tim_values) > 1
    grid_required = len(sim_grid_values) > 1
    try:
        _TargetTimResType().convert(defaults["tim_res"], None, None)
    except click.BadParameter:
        # e.g. a reference registered as "2-Day": never offer a default that Enter would reject.
        click.secho(f"  Inferred tim_res {defaults['tim_res']!r} is not a supported target; choose one.", fg="yellow")
        defaults["tim_res"] = "none"

    if tim_required:
        mixed = ", ".join(map(str, sim_tim_values))
        tim_source_note = f"    Simulations use mixed time resolutions ({mixed}); a target is required."
    elif tim_default:
        tim_source_note = "    Default = coarsest resolution among the selected references and simulations."
    else:
        tim_source_note = "    No resolution could be inferred; 'none' leaves it for OpenBench to derive at run time."
    if grid_required:
        mixed = ", ".join(map(_format_number, sim_grid_values))
        grid_source_note = f"    Simulations use mixed grid spacings ({mixed}); a target is required."
    elif inferred_grid is not None:
        grid_source_note = "    Default = grid spacing of the selected references (or of the simulations)."
    else:
        grid_source_note = "    No grid spacing could be inferred; 'none' leaves it unset (fine for station-only runs)."

    steps = [
        (
            "lat_range",
            "Latitude range",
            lambda: ask(
                "lat_range",
                "    Latitude range (south,north; -90..90)",
                _NumericRangeType(-90.0, 90.0),
                "  Spatial domain - only grid cells and stations inside this box are evaluated.",
                "    Global coverage is -90,90 and -180,180.",
            ),
        ),
        (
            "lon_range",
            "Longitude range",
            lambda: ask(
                "lon_range",
                "    Longitude range (west,east; -180..180)",
                _NumericRangeType(-180.0, 180.0),
            ),
        ),
        (
            "tim_res",
            "Target tim_res",
            lambda: ask(
                "tim_res",
                "    Target tim_res",
                _TargetTimResType(required=tim_required),
                "",
                "  Target time resolution - all data are aggregated to this step before metrics are computed.",
                f"    Choices: {_TIM_RES_CHOICES_TEXT}" + ("." if tim_required else ", or 'none'."),
                tim_source_note,
            ),
        ),
        (
            "grid_res",
            "Target grid_res",
            lambda: ask(
                "grid_res",
                "    Target grid_res in degrees",
                _TargetGridResType(required=grid_required),
                "",
                "  Target grid resolution - gridded data are regridded to this spacing (degrees).",
                grid_source_note,
            ),
        ),
        (
            "time_alignment",
            "Time alignment",
            lambda: ask(
                "time_alignment",
                "    Time alignment (intersection, per_pair, strict)",
                click.Choice(TIME_ALIGNMENT_OPTIONS, case_sensitive=False),
                "",
                "  Time alignment - how the evaluation period is chosen when data coverage differs:",
                "    intersection  overlap of project years, references and simulations (OpenBench default)",
                "    per_pair      overlap computed separately for each simulation/reference pair",
                "    strict        use project years exactly; warn on coverage gaps, fail on time mismatch",
            ),
        ),
        (
            "IGBP_groupby",
            "Group by IGBP",
            lambda: ask_yes_no(
                "IGBP_groupby",
                "    Group results by IGBP land cover class?",
                "",
                "  Group-by analysis - extra per-class summaries of gridded results (station pairs are skipped).",
                "    The class masks (IGBP, PFT, Koppen climate zones) ship with OpenBench.",
            ),
        ),
        (
            "PFT_groupby",
            "Group by PFT",
            lambda: ask_yes_no("PFT_groupby", "    Group results by PFT (plant functional type)?"),
        ),
        (
            "climate_zone_groupby",
            "Group by climate zone",
            lambda: ask_yes_no("climate_zone_groupby", "    Group results by Koppen climate zone?"),
        ),
        (
            "num_cores",
            "Number of cores",
            lambda: ask(
                "num_cores",
                "    Number of cores",
                _NumCoresType(),
                "",
                f"  Parallel workers - 'auto' uses all CPU cores on this machine ({cpu_count}).",
                "    On shared HPC login or compute nodes, enter the number of cores you were allocated.",
                unset_word="auto",
            ),
        ),
    ]

    values = prompt_steps(steps)
    options = {
        "lat_range": values["lat_range"],
        "lon_range": values["lon_range"],
        "time_alignment": values["time_alignment"].lower(),
        "IGBP_groupby": values["IGBP_groupby"],
        "PFT_groupby": values["PFT_groupby"],
        "climate_zone_groupby": values["climate_zone_groupby"],
    }
    for key in ("tim_res", "grid_res", "num_cores"):
        if values[key] is not None:
            options[key] = values[key]
    return options


def _format_prompt_default(value, *, unset_word: str = "none") -> str:
    """Turn a converted prompt answer back into the text shown as its default."""
    if value is None:
        return unset_word
    if isinstance(value, list):
        return ",".join(_format_number(item) for item in value)
    return _format_number(value)


def _prompt_analysis_options(state: dict) -> dict:
    """Ask for metrics, scores, and comparison/statistics items."""
    defaults = {
        "metrics": list(DEFAULT_METRICS),
        "scores": list(DEFAULT_SCORES),
        "comparison": True,
        "comparison_items": list(DEFAULT_COMPARISONS),
        "statistics": False,
        "statistics_items": list(DEFAULT_STATISTICS),
    }
    defaults.update(state)

    def select(key: str, title: str, text: str, options: list[str], *explanation: str) -> list[str]:
        click.echo()
        for line in explanation:
            click.echo(line)
        click.echo(f"  {title} ({len(options)} available):")
        _echo_numbered_options(options, defaults[key])
        value = _wizard_prompt(
            f"    {text}",
            type=_ItemSelectionType(options),
            default=", ".join(defaults[key]),
        )
        defaults[key] = value
        state[key] = value
        return value

    def ask_yes_no(key: str, text: str, *explanation: str) -> bool:
        click.echo()
        for line in explanation:
            click.echo(line)
        defaults[key] = _wizard_confirm(text, default=defaults[key])
        state[key] = defaults[key]
        return defaults[key]

    click.echo("  Enter numbers or names separated by commas; press Enter to keep the defaults marked with *.")
    steps = [
        (
            "metrics",
            "Metrics",
            lambda: select(
                "metrics",
                "Metrics",
                "Metrics",
                METRIC_OPTIONS,
                "  Metrics - statistics computed between each simulation and its reference.",
            ),
        ),
        (
            "scores",
            "Scores",
            lambda: select(
                "scores",
                "Scores",
                "Scores",
                SCORE_OPTIONS,
                "  Scores - normalized 0-1 skill scores (higher is better).",
            ),
        ),
        (
            "comparison",
            "Enable comparison?",
            lambda: ask_yes_no(
                "comparison",
                "  Enable comparison?",
                "  Comparison - cross-simulation figures such as Taylor diagrams and heat maps.",
            ),
        ),
        (
            "comparison_items",
            "Comparison items",
            lambda: select(
                "comparison_items",
                "Comparison figures",
                "Comparison items",
                COMPARISON_OPTIONS,
            ),
            lambda: defaults["comparison"],
        ),
        (
            "statistics",
            "Enable statistics?",
            lambda: ask_yes_no(
                "statistics",
                "  Enable statistics?",
                "  Statistics - independent statistical analysis of each dataset.",
            ),
        ),
        (
            "statistics_items",
            "Statistics items",
            lambda: select(
                "statistics_items",
                "Statistics methods",
                "Statistics items",
                STATISTICS_OPTIONS,
            ),
            lambda: defaults["statistics"],
        ),
    ]

    values = prompt_steps(steps)
    return {
        "metrics": values["metrics"],
        "scores": values["scores"],
        "comparison": {
            "enabled": values["comparison"],
            "items": values.get("comparison_items") if values["comparison"] else None,
        },
        "statistics": {
            "enabled": values["statistics"],
            "items": values.get("statistics_items") if values["statistics"] else None,
        },
    }


def _parse_variable_selection(selection: str, var_list: list[str], *, allow_numbers: bool) -> list[str]:
    if selection.strip().lower() == "all":
        return list(var_list)

    selected = []
    invalid = []
    by_name = {normalize_name(selection_variable_name(var)): var for var in var_list}
    for token in selection.split(","):
        item = token.strip()
        if not item:
            continue
        if item.isdigit():
            if not allow_numbers:
                raise click.ClickException(
                    "Variable selection numbers depend on the current menu. "
                    "Use variable names when piping input to init."
                )
            index = int(item)
            if index < 1 or index > len(var_list):
                raise click.ClickException(f"Variable selection out of range: {item} (expected 1-{len(var_list)})")
            selected.append(var_list[index - 1])
            continue
        match = by_name.get(normalize_name(selection_variable_name(item)))
        if match:
            selected.append(match)
            continue
        invalid.append(item)

    if invalid:
        choices = "numbers, variable names" if allow_numbers else "variable names"
        raise click.ClickException(
            f"Invalid variable selection: {', '.join(invalid)}. Use comma-separated {choices}, or 'all'."
        )
    if not selected:
        raise click.ClickException("No variables selected.")
    return _unique_preserving_order(selected)


def _parse_freeform_variable_selection(selection: str) -> list[str]:
    variables = {}
    for token in selection.split(","):
        if token.strip():
            variable = selection_variable_name(token.strip())
            variables.setdefault(normalize_name(variable), variable)
    if not variables:
        raise click.ClickException("No variables selected.")
    return list(variables.values())


def _format_reference_choice(ref) -> str:
    details = []
    data_type = getattr(ref, "data_type", None)
    tim_res = getattr(ref, "tim_res", None)
    if data_type:
        details.append(str(data_type))
    if tim_res:
        details.append(str(tim_res))
    grid_res = getattr(ref, "grid_res", None)
    if grid_res is not None:
        details.append(f"grid_res={grid_res}")
    years = getattr(ref, "years", None)
    if years and len(years) == 2:
        details.append(f"years={years[0]}-{years[1]}")
    category = getattr(ref, "category", None)
    if category:
        details.append(f"category={category}")
    root_dir = getattr(ref, "root_dir", None)
    if root_dir:
        details.append(str(root_dir))
    suffix = f" ({', '.join(details)})" if details else ""
    return f"{ref.name}{suffix}"


def _parse_reference_selection(selection: str, available: list, variable: str):
    selection = selection.strip() or "1"
    if selection == "0":
        return None
    selected = []
    for token in selection.split(","):
        item = token.strip()
        if item == "0":
            raise click.ClickException(f"Use 0 alone to skip {variable}; it cannot be combined with references.")
        if item.isdigit():
            choice = int(item)
            if choice < 1 or choice > len(available):
                raise click.ClickException(
                    f"Reference choice out of range for {variable}: {choice} (expected 0-{len(available)})"
                )
            ref = available[choice - 1]
        else:
            ref = next((ref for ref in available if item == ref.name), None)
            if ref is None:
                ref = next((ref for ref in available if item.lower() == ref.name.lower()), None)
        if ref is None:
            raise click.ClickException(
                f"Invalid reference selection for {variable}: {item!r}. "
                "Use comma-separated numbers or reference names, or 0 to skip."
            )
        if ref not in selected:
            selected.append(ref)
    return selected


def _unique_preserving_order(values) -> list:
    seen = set()
    unique = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def _yaml_inline(value) -> str:
    text = yaml.safe_dump(
        value,
        default_flow_style=True,
        sort_keys=False,
        allow_unicode=True,
    )
    lines = [line for line in text.strip().splitlines() if line != "..."]
    return " ".join(lines) if lines else "null"


def _yaml_key(value) -> str:
    text = str(value)
    if text and all(ch.isalnum() or ch in "_.-" for ch in text):
        return text
    return _yaml_inline(text)


def _is_scalar(value) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _append_key_value(lines: list[str], key: str, value, *, indent: int = 0, commented: bool = False) -> None:
    prefix = " " * indent + ("# " if commented else "")
    key_text = _yaml_key(key)

    if isinstance(value, dict):
        lines.append(f"{prefix}{key_text}:")
        for child_key, child_value in value.items():
            _append_key_value(
                lines,
                child_key,
                child_value,
                indent=indent + 2,
                commented=commented,
            )
        return

    if isinstance(value, list):
        if all(_is_scalar(item) for item in value):
            lines.append(f"{prefix}{key_text}: {_yaml_inline(value)}")
            return
        lines.append(f"{prefix}{key_text}:")
        item_prefix = " " * (indent + 2) + ("# " if commented else "")
        for item in value:
            if _is_scalar(item):
                lines.append(f"{item_prefix}- {_yaml_inline(item)}")
            else:
                dumped = yaml.safe_dump(item, sort_keys=False, allow_unicode=True).rstrip()
                item_lines = dumped.splitlines()
                if item_lines:
                    lines.append(f"{item_prefix}- {item_lines[0]}")
                    for extra in item_lines[1:]:
                        lines.append(f"{' ' * (indent + 4)}{'# ' if commented else ''}{extra}")
        return

    lines.append(f"{prefix}{key_text}: {_yaml_inline(value)}")


def _append_sequence_with_commented_options(
    lines: list[str],
    key: str,
    active_items: list[str],
    all_items: list[str],
    *,
    indent: int = 0,
) -> None:
    lines.append(f"{' ' * indent}{_yaml_key(key)}:")
    active = _unique_preserving_order(active_items)
    active_set = set(active)
    for item in active:
        lines.append(f"{' ' * (indent + 2)}- {_yaml_inline(item)}")
    for item in _unique_preserving_order(all_items):
        if item not in active_set:
            lines.append(f"{' ' * (indent + 2)}# - {_yaml_inline(item)}")


def _reference_candidates_by_variable(all_refs: list) -> dict[str, list]:
    candidates: dict[str, list] = {}
    seen: set[tuple[str, str]] = set()
    for ref in all_refs:
        for variable in getattr(ref, "variables", {}) or {}:
            variable_key = normalize_name(canonical_variable_name(variable))
            if variable_key == normalize_name(LEGACY_CORRECTED_WSE):
                continue
            key = (variable_key, ref.name)
            if key in seen:
                continue
            seen.add(key)
            candidates.setdefault(variable_key, []).append(ref)
    return candidates


def _render_project_section(lines: list[str], project: dict) -> None:
    lines.append("project:")
    active_order = [
        "name",
        "output_dir",
        "years",
        "min_year_threshold",
        "tim_res",
        "grid_res",
        "lat_range",
        "lon_range",
        "time_alignment",
        "IGBP_groupby",
        "PFT_groupby",
        "climate_zone_groupby",
        "num_cores",
    ]
    for key in active_order:
        if key in project:
            _append_key_value(lines, key, project[key], indent=2)
    if "num_cores" not in project:
        lines.append("  # num_cores: 4  # unset = all CPU cores (auto)")

    lines.append("  # Optional project controls:")
    examples = {
        "lat_range": [-90.0, 90.0],
        "lon_range": [-180.0, 180.0],
        "timezone": 0,
        "weight": "area",
        "time_alignment": "intersection",
        "unified_mask": True,
        "generate_report": True,
        "station_plots": True,
        "IGBP_groupby": False,
        "PFT_groupby": False,
        "climate_zone_groupby": False,
        "debug_mode": False,
        "only_drawing": False,
        "force": False,
        "strict_reference": False,
    }
    if "tim_res" not in project:
        examples = {"tim_res": "Month", **examples}
    if "grid_res" not in project:
        examples = {"grid_res": 0.5, **examples}
    for key, value in examples.items():
        if key not in project:
            _append_key_value(lines, key, value, indent=2, commented=True)


def _render_evaluation_section(lines: list[str], selected_vars: list[str], all_vars: list[str]) -> None:
    lines.append("")
    lines.append("evaluation:")
    _append_sequence_with_commented_options(
        lines,
        "variables",
        selected_vars,
        all_vars,
        indent=2,
    )


def _render_reference_section(lines: list[str], reference: dict, all_refs: list, all_vars: list[str]) -> None:
    candidates = _reference_candidates_by_variable(all_refs)
    lines.append("")
    if not reference:
        lines.append("reference: {}")
        lines.append("# data_root: /path/to/reference/root")
        lines.append("# Variable -> reference dataset. Uncomment and fill one source per evaluation variable.")
        variables = _unique_preserving_order(all_vars)
        for variable in variables:
            lines.append(f"# {_yaml_key(variable)}: <reference_dataset>")
        return

    lines.append("reference:")
    lines.append("  # data_root: /path/to/reference/root")
    lines.append("  # Variable -> reference dataset or list of datasets to evaluate separately.")

    variables = _unique_preserving_order([*reference.keys(), *all_vars])
    for variable in variables:
        active_source = reference.get(variable)
        active_sources = active_source if isinstance(active_source, list) else [active_source]
        available = candidates.get(normalize_name(canonical_variable_name(variable)), [])
        if active_source:
            _append_key_value(lines, variable, active_source, indent=2)
        elif not available:
            lines.append(f"  # {_yaml_key(variable)}: <reference_dataset>")
        for ref in available:
            if ref.name in active_sources:
                continue
            details = ", ".join(
                str(value)
                for value in (
                    getattr(ref, "data_type", None),
                    getattr(ref, "tim_res", None),
                    getattr(ref, "grid_res", None),
                )
                if value is not None
            )
            suffix = f"  # {details}" if details else ""
            lines.append(f"  # {_yaml_key(variable)}: {_yaml_inline(ref.name)}{suffix}")


def _render_simulation_section(lines: list[str], simulation: dict) -> None:
    lines.append("")
    lines.append("simulation:")
    optional_examples = {
        "data_type": "grid",
        "grid_res": 0.5,
        "tim_res": "Month",
        "data_groupby": "Month",
        "prefix": "Case01_hist_",
        "suffix": ".nc",
        "fulllist": "/path/to/station_list.csv",
    }

    defaults = simulation.get("_defaults", {})
    for label, entry in simulation.items():
        if not isinstance(entry, dict):
            continue
        lines.append(f"  {_yaml_key(label)}:")
        for key, value in entry.items():
            _append_key_value(lines, key, value, indent=4)

        if label == "_defaults":
            continue

        merged = {**defaults, **entry} if isinstance(defaults, dict) else dict(entry)
        lines.append("    # Optional per-case overrides:")
        for key, value in optional_examples.items():
            if key not in merged:
                _append_key_value(lines, key, value, indent=4, commented=True)
        if "variables" not in merged:
            lines.append("    # variables:")
            lines.append("    #   Latent_Heat:")
            lines.append("    #     varname: f_lfevpa")
            lines.append("    #     varunit: W m-2")


def _render_metric_score_option_sections(lines: list[str], config: dict) -> None:
    lines.append("")
    _append_sequence_with_commented_options(
        lines,
        "metrics",
        config.get("metrics", DEFAULT_METRICS),
        METRIC_OPTIONS,
    )

    lines.append("")
    _append_sequence_with_commented_options(
        lines,
        "scores",
        config.get("scores", DEFAULT_SCORES),
        SCORE_OPTIONS,
    )

    lines.append("")
    lines.append("comparison:")
    _append_key_value(lines, "enabled", config["comparison"]["enabled"], indent=2)
    if config["comparison"].get("items"):
        _append_sequence_with_commented_options(
            lines,
            "items",
            config["comparison"]["items"],
            COMPARISON_OPTIONS,
            indent=2,
        )
    else:
        lines.append("  # items:")
        for item in COMPARISON_OPTIONS:
            lines.append(f"  #   - {_yaml_inline(item)}")

    lines.append("")
    lines.append("statistics:")
    _append_key_value(lines, "enabled", config["statistics"]["enabled"], indent=2)
    if config["statistics"].get("items"):
        _append_sequence_with_commented_options(
            lines,
            "items",
            config["statistics"]["items"],
            STATISTICS_OPTIONS,
            indent=2,
        )
    else:
        lines.append("  # items:")
        for item in STATISTICS_OPTIONS:
            lines.append(f"  #   - {_yaml_inline(item)}")


def _render_init_config_template(config: dict, *, all_refs: list, all_vars: list[str]) -> str:
    lines = [
        "# OpenBench configuration generated by `openbench init`.",
        "# Active lines are used by OpenBench; commented lines are editable alternatives.",
    ]
    _render_project_section(lines, config["project"])
    _render_evaluation_section(lines, config["evaluation"]["variables"], all_vars)
    _render_reference_section(lines, config["reference"], all_refs, all_vars)
    _render_simulation_section(lines, config["simulation"])
    _render_metric_score_option_sections(lines, config)
    return "\n".join(lines) + "\n"


@click.command("init")
@click.option(
    "-o",
    "--output",
    default=None,
    help="Output file path. Default: openbench_init_YYYYmmdd-HHMMSS.yaml.",
)
@click.option(
    "--ref-root",
    type=str,
    default=None,
    help="Reference data root to use and remember during init.",
)
@click.option(
    "--refresh-ref",
    is_flag=True,
    help="Rescan the reference root and update the reference catalog during init. "
    "Without this flag init never rescans.",
)
@click.option(
    "--no-ref-check",
    is_flag=True,
    help="Skip reference root and selected-dataset readiness checks.",
)
@click.option(
    "--sim-root",
    "sim_roots",
    multiple=True,
    type=str,
    help="Simulation data root to scan during init. Repeat for multiple roots.",
)
@click.option("--sim-model", default="auto", show_default=True, help="Simulation model profile name, or 'auto'.")
@click.option("--sim-case-depth", type=click.IntRange(0, 10), default=5, show_default=True)
@click.option("--sim-case-pattern", default=None, help="Only include simulation case labels matching this glob.")
@click.option("--sim-exclude", multiple=True, help="Simulation directory name or glob to exclude. Repeatable.")
@click.option(
    "--sim-climatology",
    type=click.Choice(["auto", "off", "year", "month"]),
    default="auto",
    show_default=True,
    help="Detect or force simulation climatology tim_res handling.",
)
@click.option(
    "--no-interactive",
    is_flag=True,
    help="[NOT IMPLEMENTED] Generate without prompts.",
    hidden=True,
)
def init_cmd(
    output,
    ref_root,
    refresh_ref,
    no_ref_check,
    sim_roots,
    sim_model,
    sim_case_depth,
    sim_case_pattern,
    sim_exclude,
    sim_climatology,
    no_interactive,
):
    """Interactively generate an openbench.yaml config file."""
    from openbench.data.registry import RegistryManager

    if no_interactive:
        raise click.ClickException(
            "init --no-interactive is not implemented yet. "
            "Use explicit scan/register commands for non-interactive setup."
        )

    if output is None:
        output = _default_init_output_path()
    output = _expand_output_file_path(output)
    if output.exists() and not click.confirm(f"Output file already exists: {output}. Overwrite?", default=False):
        raise click.ClickException(f"Init cancelled by user; output file was not overwritten: {output}")

    ensure_user_registry_overlays()
    reference_status = _reference_catalog_status()
    if not no_ref_check:
        _init_reference_registry_preflight(
            reference_status,
            ref_root=ref_root,
            refresh_ref=refresh_ref,
        )
    mgr = RegistryManager()

    click.secho("OpenBench Configuration Wizard", bold=True)
    click.echo()

    navigation_hint(short_back=True)
    step = 1
    reference_step_interactive = False
    reference_defaults = {}
    project_defaults = {
        "name": "my-evaluation",
        "output_dir": "./output",
        "syear": 2004,
        "eyear": 2010,
    }
    domain_state = {}
    analysis_state = {}
    while step <= 6:
        try:
            if step == 1:
                click.secho("1. Project Settings", bold=True)
                from openbench.config.schema import is_simple_project_name

                def project_name():
                    value = _wizard_prompt("  Project name", default=project_defaults["name"])
                    if not is_simple_project_name(value):
                        raise click.ClickException("project.name must be a simple directory name, not a path.")
                    project_defaults["name"] = value
                    return value

                def project_output_dir():
                    value = _wizard_prompt("  Output directory", default=project_defaults["output_dir"])
                    expanded = _expand_project_output_dir(value)
                    project_defaults["output_dir"] = value
                    return expanded

                def project_year(key, text):
                    value = _wizard_prompt(text, type=int, default=project_defaults[key])
                    project_defaults[key] = value
                    return value

                fields = prompt_steps(
                    [
                        ("name", "Project name", project_name),
                        ("output_dir", "Output directory", project_output_dir),
                        ("syear", "Start year", lambda: project_year("syear", "  Start year")),
                        ("eyear", "End year", lambda: project_year("eyear", "  End year")),
                    ]
                )
                name = fields["name"]
                output_dir = fields["output_dir"]
                syear = fields["syear"]
                eyear = fields["eyear"]
                if eyear < syear:
                    raise click.ClickException(f"Start year must be <= end year (got {syear} > {eyear}).")
                step = 2
                continue

            if step == 2:
                click.echo()
                click.secho("2. Evaluation Variables", bold=True)
                click.echo("  Available variables (by category):")
                all_refs = mgr.list_references()
                categories = {category: {} for category in EVALUATION_ITEMS}
                for ref in all_refs:
                    for variable_name in ref.variables:
                        var = canonical_variable_name(variable_name)
                        key = normalize_name(var)
                        if key != normalize_name(LEGACY_CORRECTED_WSE):
                            category = EVALUATION_CATEGORIES.get(key, "Other")
                            categories[category].setdefault(key, var)

                var_list = []
                for cat, ordered_variables in EVALUATION_ITEMS.items():
                    available = categories[cat]
                    category_vars = [var for var in ordered_variables if available.pop(normalize_name(var), None)]
                    category_vars.extend(sorted(available.values(), key=normalize_name))
                    if not category_vars:
                        continue
                    click.echo(f"  {cat}:")
                    for var in category_vars:
                        var_list.append(var)
                        click.echo(f"    [{len(var_list)}] {var}")

                template_reference_mode = False
                if not var_list:
                    if not no_ref_check:
                        raise click.ClickException(
                            "Reference registry has no variables. Run `openbench ref scan ROOT --auto` first."
                        )
                    template_reference_mode = True
                    click.secho(
                        "  Reference registry has no variables. "
                        "Continuing in template mode because --no-ref-check was set.",
                        fg="yellow",
                    )
                    selection = _wizard_prompt(
                        "  Enter evaluation variables (comma-separated names)",
                        default="",
                        show_default=False,
                    )
                    selected_vars = _parse_freeform_variable_selection(selection)
                    var_list = list(selected_vars)
                else:
                    click.echo()
                    allow_numbers = sys.stdin.isatty()
                    choices = "session-local numbers, names" if allow_numbers else "variable names"
                    selection = _wizard_prompt(
                        f"  Select variables (comma-separated {choices}, or 'all')",
                        default="all",
                    )
                    selected_vars = _parse_variable_selection(selection, var_list, allow_numbers=allow_numbers)
                step = 3
                continue

            if step == 3:
                click.echo()
                click.secho("3. Reference Data Sources", bold=True)
                reference = {}
                selected_reference_objects = {}
                candidate_vars = list(selected_vars)
                reference_step_interactive = False
                if template_reference_mode:
                    click.secho(
                        "  No reference registry entries are available; generated YAML will contain placeholders.",
                        fg="yellow",
                    )
                else:
                    reference_steps = []
                    available_by_var = {}

                    def select_reference(var, available):
                        choice = _parse_reference_selection(
                            _wizard_prompt(
                                f"  Select for {var} (comma-separated numbers or names; 0 to skip)",
                                default=reference_defaults.get(var, "1"),
                            ),
                            available,
                            var,
                        )
                        reference_defaults[var] = (
                            "0" if choice is None else ",".join(str(available.index(ref) + 1) for ref in choice)
                        )
                        return choice

                    for var in list(candidate_vars):
                        available = mgr.references_for_variable(var)
                        available_by_var[var] = available
                        if len(available) == 1:
                            click.echo(f"  {var} -> {available[0].name} (only option)")
                        elif len(available) > 1:
                            reference_step_interactive = True
                            click.echo(f"  {var} - available sources:")
                            click.echo("    [0] skip this variable")
                            for i, ref in enumerate(available, 1):
                                click.echo(f"    [{i}] {_format_reference_choice(ref)}")
                            reference_steps.append(
                                (
                                    var,
                                    f"Select for {var}",
                                    lambda var=var, available=available: select_reference(var, available),
                                )
                            )

                    choices = prompt_steps(reference_steps)
                    for var in list(candidate_vars):
                        available = available_by_var[var]
                        if len(available) == 1:
                            chosen = [available[0]]
                        elif len(available) > 1:
                            chosen = choices[var]
                            if chosen is None:
                                candidate_vars.remove(var)
                                click.secho(f"  {var} skipped", fg="yellow")
                                continue
                        else:
                            click.secho(f"  {var} - no reference data available, skipping", fg="yellow")
                            candidate_vars.remove(var)
                            continue
                        names = [ref.name for ref in chosen]
                        reference[var] = names[0] if len(names) == 1 else names
                        selected_reference_objects[var] = chosen
                    if not candidate_vars:
                        raise click.ClickException("No reference data selected for evaluation variables.")
                    if not no_ref_check:
                        _validate_selected_reference_data(selected_reference_objects, years=(syear, eyear))
                    _warn_reference_year_coverage(selected_reference_objects, (syear, eyear))
                selected_vars = candidate_vars
                step = 4
                continue

            if step == 4:
                click.echo()
                click.secho("4. Simulation Data", bold=True)
                roots = _parse_simulation_root_values(list(sim_roots))
                while True:
                    if not roots:
                        root_input = _wizard_prompt(
                            "  Simulation data root(s) to scan (comma-separated, empty for manual entry)",
                            default="",
                            show_default=False,
                        )
                        roots = _parse_simulation_roots(root_input)

                    if roots:
                        try:
                            simulation = _scan_simulation_config(
                                roots,
                                model_name=sim_model,
                                output_path=output,
                                project_years=(syear, eyear),
                                case_depth=sim_case_depth,
                                case_pattern=sim_case_pattern,
                                exclude=tuple(sim_exclude),
                                climatology=sim_climatology,
                            )
                        except BackRequested:
                            simulation = None
                        if simulation is not None:
                            break
                        roots = []
                        click.secho("  Returning to simulation data roots.", fg="yellow")
                        continue
                    try:
                        simulation = _prompt_manual_simulations(mgr)
                        break
                    except BackRequested:
                        roots = []
                        click.secho("  Returning to simulation data roots.", fg="yellow")
                # References or simulations may have changed; re-infer the resolution defaults.
                domain_state.pop("tim_res", None)
                domain_state.pop("grid_res", None)
                step = 5
                continue

            if step == 5:
                click.echo()
                click.secho("5. Domain, Resolution & Runtime", bold=True)
                project_options = _prompt_domain_runtime_options(
                    _infer_project_resolution_fields(selected_reference_objects, simulation),
                    simulation,
                    domain_state,
                )
                step = 6
                continue

            click.echo()
            click.secho("6. Metrics, Scores & Analyses", bold=True)
            analysis_options = _prompt_analysis_options(analysis_state)
            step = 7
        except BackRequested:
            if step == 1:
                click.secho("  Already at the first step; restarting Project Settings.", fg="yellow")
            else:
                step -= 1
                if step == 3 and not reference_step_interactive:
                    step = 2
                click.secho(f"  Returning to step {step}.", fg="yellow")

    # NOTE: reference uses flat var→source mapping (matches loader._build_reference);
    # not {"sources": {...}} which loader rejects as "reference.sources must be a string".
    project = {
        "name": name,
        "output_dir": output_dir,
        "years": [syear, eyear],
        "min_year_threshold": _default_min_year_threshold_for_span(syear, eyear),
        **project_options,
    }
    config = {
        "project": project,
        "evaluation": {"variables": selected_vars},
        "reference": reference,
        "simulation": simulation,
        **analysis_options,
    }

    rendered = _render_init_config_template(
        config,
        all_refs=all_refs,
        all_vars=_unique_preserving_order(var_list),
    )
    _atomic_text_write(output, rendered)

    click.echo()
    click.secho(f"Generated {output}", fg="green", bold=True)
    if template_reference_mode:
        click.echo(f"  Next: Fill in reference placeholders in {output}, then run openbench check.")
    else:
        click.echo(f"  Next: openbench check {output}")
