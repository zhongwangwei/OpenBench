"""Implementation helpers for ``openbench ref register`` commands."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Callable

import click
import yaml

from openbench.cli._wizard import BackRequested, navigation_hint, prompt_fields
from openbench.cli._wizard import prompt as wizard_prompt
from openbench.data.registry.station_names import is_station_product
from openbench.util.names import (
    canonical_variable_name,
    get_mapping_key_case_insensitive,
    normalize_name,
)


def _check_canonical_variable_conflicts(variables: dict[str, dict]) -> None:
    seen: dict[str, str] = {}
    for var_name in variables:
        canon_key = normalize_name(canonical_variable_name(var_name))
        if canon_key in seen:
            raise click.ClickException(
                f"Conflicting variable names: '{seen[canon_key]}' and '{var_name}' map to the same canonical variable."
            )
        seen[canon_key] = var_name


def _find_canonical_key(mapping: dict, var_name: str) -> str | None:
    existing_key = get_mapping_key_case_insensitive(mapping, var_name)
    if existing_key is not None:
        return existing_key
    target_canon = normalize_name(canonical_variable_name(var_name))
    for key in mapping:
        if normalize_name(canonical_variable_name(key)) == target_canon:
            return key
    return None


def _bundled_reference_descriptor(name: str) -> tuple[str, dict] | None:
    """Return the normalized bundled descriptor used as the sparse-overlay base."""
    from openbench.data.registry.manager import REGISTRY_DIR, _build_reference

    catalog = yaml.safe_load((REGISTRY_DIR / "reference_catalog.yaml").read_text(encoding="utf-8")) or {}
    key = get_mapping_key_case_insensitive(catalog, name)
    if key is None:
        return None
    return key, _build_reference(catalog[key], expand_paths=False).to_dict()


def register_reference(
    name,
    root_dir,
    data_type,
    tim_res,
    grid_res,
    category,
    years,
    fulllist,
    variable,
    fallback,
    *,
    expand_existing_directory_fn: Callable,
    normalize_fulllist_path_fn: Callable,
    load_catalog_for_cli_fn: Callable[[Path], dict],
) -> None:
    """Register or update a reference dataset in the registry."""
    from openbench.cli._parsing import parse_fallbacks, parse_variables
    from openbench.data.registry import RegistryManager
    from openbench.data.registry.manager import (
        _clear_omitted_reference_fields,
        _preserve_reference_paths,
        get_writable_reference_catalog_path,
    )
    from openbench.data.registry.scanner import (
        _backup_then_write,
        _catalog_write_lock,
        _invalidate_registry_caches,
        validate_station_products,
    )

    def _get_exact_reference(ref_name):
        return RegistryManager().get_reference(ref_name, resolve_retired_alias=False)

    guided = name is None
    groupby = "Year"
    if guided:
        from openbench.cli._reference_wizard import new_reference
        from openbench.cli._wizard import require_bare

        require_bare("NAME")
        details = new_reference(_get_exact_reference)
        if not details:
            click.echo("Registration cancelled.")
            return
        name, root_dir = details["name"], details["root_dir"]
        data_type, tim_res = details["data_type"], details["tim_res"]
        grid_res, fulllist = details.get("grid_res"), details.get("fulllist")
        years, groupby = details["years"], details["groupby"]
        category, new_vars = details["category"], details["variables"]
    else:
        new_vars = parse_variables(variable)
    catalog_path = get_writable_reference_catalog_path()
    if root_dir:
        root_dir = expand_existing_directory_fn(root_dir, "--root-dir")

    existing_catalog = load_catalog_for_cli_fn(catalog_path)

    def _resolve_existing(catalog):
        existing_ref = _get_exact_reference(name)
        if existing_ref is not None:
            return existing_ref.name, existing_ref.to_dict()
        existing_key = get_mapping_key_case_insensitive(catalog, name)
        existing = catalog.get(existing_key) if existing_key is not None else None
        if existing is not None:
            return existing_key, {} if existing.get("_deleted") else existing
        return name, {}

    _, existing = _resolve_existing(existing_catalog)
    is_new = not bool(existing)

    if grid_res is not None:
        if grid_res <= 0:
            raise click.ClickException("--grid-res must be a positive value")
        effective_data_type = data_type or existing.get("data_type")
        if effective_data_type == "stn":
            raise click.ClickException("--grid-res is not valid for station reference datasets")
    if years and years[1] < years[0]:
        raise click.ClickException("--years start year must be <= end year")

    if is_new and not root_dir:
        raise click.ClickException("--root-dir is required for new datasets.")

    if not new_vars and not fallback and is_new:
        navigation_hint()
        click.echo("\nAdd variables (empty name to finish):")
        entries = []
        index = 0
        draft_name = ""
        while True:
            previous = entries[index] if index < len(entries) else None
            try:
                var_name = wizard_prompt(
                    "  Standard variable name (e.g., Evapotranspiration)",
                    default=previous[0] if previous else draft_name,
                )
            except BackRequested:
                if index == 0:
                    click.secho("  Already at the first variable.", fg="yellow")
                    continue
                index -= 1
                draft_name = ""
                click.secho(f"  Returning to variable: {entries[index][0]}", fg="yellow")
                continue
            if not var_name:
                del entries[index:]
                break
            canon_key = normalize_name(canonical_variable_name(var_name))
            existing_canon = {
                normalize_name(canonical_variable_name(n)) for i, (n, _e) in enumerate(entries) if i != index
            }
            if canon_key in existing_canon:
                click.secho(f"  Standard variable '{var_name}' conflicts with an already-added variable.", fg="yellow")
                draft_name = ""
                continue
            defaults = previous[1] if previous else {}
            try:
                fields = prompt_fields(
                    [
                        (
                            "nc_name",
                            "  Variable name in NetCDF file",
                            {"default": defaults.get("varname", var_name)},
                        ),
                        ("unit", "  Unit (e.g. mm day-1)", {"default": defaults.get("varunit", "")}),
                        ("prefix", "  File prefix", {"default": defaults.get("prefix", "")}),
                        ("suffix", "  File suffix", {"default": defaults.get("suffix", "")}),
                    ]
                )
            except BackRequested:
                draft_name = var_name
                continue
            entry = {"varname": fields["nc_name"], "varunit": fields["unit"]}
            if fields["prefix"]:
                entry["prefix"] = fields["prefix"]
            if fields["suffix"]:
                entry["suffix"] = fields["suffix"]
            if previous:
                entries[index] = (var_name, entry)
            else:
                entries.append((var_name, entry))
            index += 1
            draft_name = ""
        new_vars = dict(entries)

    if not new_vars and is_new and not fallback:
        click.secho("No variables defined. Registration cancelled.", fg="yellow")
        return

    _check_canonical_variable_conflicts(new_vars)
    data_type_override = data_type

    if data_type is None and root_dir:
        from openbench.data.coordinates import glob_nc
        from openbench.data.registry.scanner import _detect_data_type_from_nc

        root_path = Path(root_dir)
        try:
            nc_files = glob_nc(root_path)
            if not nc_files:
                children = sorted(root_path.iterdir())
                for child in children:
                    if child.is_dir():
                        nc_files = glob_nc(child)
                        if nc_files:
                            break
        except OSError as exc:
            click.secho(
                f"  Could not inspect subdirectories for data_type auto-detection ({exc}); using default: grid",
                fg="yellow",
            )
            nc_files = []
        nc_file = nc_files[0] if nc_files else None
        if nc_file is not None:
            detected = _detect_data_type_from_nc(nc_file)
            if detected:
                data_type = detected
                data_type_override = detected
                click.echo(f"  Auto-detected data_type: {data_type}")
            else:
                click.echo("  Could not auto-detect data_type from NC file, using default: grid")
    if (
        is_new
        and not guided
        and data_type == "stn"
        and new_vars
        and not any(v.get("prefix") or v.get("suffix") or v.get("sub_dir") for v in new_vars.values())
    ):
        from openbench.data.registry.scanner import inspect_nc_file

        sample = inspect_nc_file(Path(root_dir))
        if sample.get("merged_station"):
            for entry in new_vars.values():
                entry["prefix"] = sample["prefix"]

    if grid_res is not None and data_type == "stn":
        raise click.ClickException("--grid-res is not valid for station reference datasets")

    cancellation_reason = None
    latest_is_new = is_new
    merged_vars = {}
    updated = []
    added = []
    registration_race = False
    wrote_catalog = False
    backup_path = None
    with _catalog_write_lock(catalog_path):
        latest_catalog = load_catalog_for_cli_fn(catalog_path)
        catalog_name, existing = _resolve_existing(latest_catalog)
        latest_is_new = not bool(existing)
        if guided and not latest_is_new:
            raise click.ClickException(f"Reference {name!r} already exists. Registration cancelled.")
        registration_race = latest_is_new != is_new
        latest_effective_data_type = data_type_override or existing.get("data_type") or data_type
        if grid_res is not None and latest_effective_data_type == "stn":
            raise click.ClickException("--grid-res is not valid for station reference datasets")
        vars_to_merge = deepcopy(new_vars)
        parse_fallbacks(fallback, vars_to_merge, existing.get("variables") or {})
        _check_canonical_variable_conflicts(vars_to_merge)
        if latest_is_new and not root_dir:
            cancellation_reason = "no_root_dir"
        elif not vars_to_merge and latest_is_new:
            cancellation_reason = "no_vars"
        else:
            descriptor = existing.copy()
            descriptor["name"] = catalog_name
            if latest_is_new or root_dir:
                descriptor["root_dir"] = root_dir
            if latest_is_new:
                descriptor.setdefault("description", f"{name} reference dataset")
                descriptor.setdefault("category", category)
                descriptor.setdefault("data_type", data_type or "grid")
                descriptor.setdefault("tim_res", tim_res or "Month")
                descriptor.setdefault("data_groupby", groupby)
                descriptor.setdefault("timezone", 0)
                if years or not guided:
                    descriptor.setdefault("years", list(years) if years else [2000, 2020])
            else:
                if category != "Other":
                    descriptor["category"] = category
                if years:
                    descriptor["years"] = list(years)
                if data_type_override is not None:
                    descriptor["data_type"] = data_type_override
                if tim_res is not None:
                    descriptor["tim_res"] = tim_res

            if grid_res is not None:
                descriptor["grid_res"] = grid_res
            elif descriptor.get("data_type") == "stn":
                descriptor.pop("grid_res", None)
            if fulllist is not None:
                descriptor["fulllist"] = normalize_fulllist_path_fn(
                    fulllist,
                    descriptor.get("root_dir") or root_dir,
                )

            bundled = _bundled_reference_descriptor(catalog_name)
            merged_vars = deepcopy(descriptor.get("variables") or {})
            for var_name, var_descriptor in vars_to_merge.items():
                existing_key = _find_canonical_key(merged_vars, var_name)
                target_key = existing_key or var_name
                if existing_key is None:
                    added.append(var_name)
                else:
                    updated.append(target_key)
                    if bundled is not None:
                        var_descriptor = {**merged_vars[target_key], **var_descriptor}
                merged_vars[target_key] = var_descriptor
            _check_canonical_variable_conflicts(merged_vars)
            descriptor["variables"] = merged_vars
            if (
                descriptor.get("data_type") == "stn"
                and merged_vars
                and all(is_station_product(catalog_name, m.get("prefix")) for m in merged_vars.values())
            ):
                descriptor["data_groupby"] = "Single"

            try:
                validate_station_products(descriptor)
            except ValueError as exc:
                raise click.ClickException(str(exc)) from exc

            overlay_key = get_mapping_key_case_insensitive(latest_catalog, catalog_name)
            if not latest_is_new:
                _preserve_reference_paths(
                    descriptor,
                    latest_catalog.get(overlay_key) or {},
                    bundled[1] if bundled else None,
                    root_dir=root_dir,
                    fulllist=fulllist,
                )
            stored_descriptor = descriptor
            if bundled is not None:
                from openbench.data.registry.overlay_audit import _sparse_delta

                catalog_name, bundled_descriptor = bundled
                # A recreated entry is a complete replacement. On later updates,
                # keep its removals even though to_dict() omits empty fields.
                _clear_omitted_reference_fields(descriptor, bundled_descriptor)
                stored_descriptor = _sparse_delta(bundled_descriptor, descriptor)
            if bundled is None and stored_descriptor:
                from openbench.data.registry.manager import _RETIRED_REFERENCE_ALIASES

                if normalize_name(catalog_name) in _RETIRED_REFERENCE_ALIASES:
                    stored_descriptor["_standalone"] = True
            if overlay_key is not None:
                latest_catalog.pop(overlay_key)
            if stored_descriptor:
                latest_catalog[catalog_name] = stored_descriptor
            backup_path = _backup_then_write(catalog_path, latest_catalog)
            wrote_catalog = True
    if wrote_catalog:
        _invalidate_registry_caches()
    if cancellation_reason == "no_root_dir":
        raise click.ClickException("--root-dir is required for new datasets.")
    if cancellation_reason == "no_vars":
        click.secho("No variables defined. Registration cancelled.", fg="yellow")
        return
    if registration_race:
        click.secho(
            "Dataset state changed while registering; merged against the latest catalog snapshot.",
            fg="yellow",
        )

    if latest_is_new:
        click.secho(f"✓ Created '{name}' ({len(merged_vars)} variables)", fg="green")
    else:
        parts = []
        if added:
            parts.append(f"{len(added)} added")
        if updated:
            parts.append(f"{len(updated)} updated")
        summary = ", ".join(parts) if parts else "metadata updated"
        click.secho(f"✓ Updated '{name}': {summary} ({len(merged_vars)} total)", fg="green")
    if backup_path is not None:
        click.echo(f"Backup: {backup_path}")
    click.echo(f"Verify: openbench ref show {name}")


def register_reference_profile(
    name,
    variable,
    *,
    fallback=(),
    tim_res=None,
    category=None,
    data_groupby=None,
    fulllist=None,
    description=None,
    load_catalog_for_cli_fn: Callable[[Path], dict],
) -> None:
    """Register a reference profile (variable mappings for a dataset type)."""
    from openbench.cli._parsing import parse_fallbacks, parse_variables
    from openbench.data.registry.manager import get_writable_reference_profiles_path
    from openbench.data.registry.scanner import (
        _backup_then_write,
        _catalog_write_lock,
        _invalidate_registry_caches,
    )

    guided = name is None
    if guided:
        from openbench.cli._reference_wizard import new_reference
        from openbench.cli._wizard import require_bare
        from openbench.data.registry.scanner import get_reference_profile, validate_station_products

        require_bare("NAME")
        details = new_reference(get_reference_profile, profile=True)
        if not details:
            click.echo("Registration cancelled.")
            return
        try:
            validate_station_products(details)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        name, new_vars = details["name"], details["variables"]
        tim_res, data_groupby = details["tim_res"], details["groupby"]
        category, fulllist = details["category"], details.get("fulllist")
    else:
        new_vars = parse_variables(variable)
    _check_canonical_variable_conflicts(new_vars)
    profile_path = get_writable_reference_profiles_path()
    profile_path.parent.mkdir(parents=True, exist_ok=True)

    profiles = load_catalog_for_cli_fn(profile_path)

    profile_key = get_mapping_key_case_insensitive(profiles, name)
    existing = profiles.get(profile_key, {}) if profile_key is not None else {}
    is_new = not bool(existing)

    if not new_vars and not fallback and not existing:
        raise click.ClickException(
            'No variables specified. Use -v "Runoff:ro:mm day-1" or -v "Runoff name=ro unit=mm day-1".'
        )

    latest_is_new = is_new
    merged = {}
    wrote_profile = False
    backup_path = None
    with _catalog_write_lock(profile_path):
        latest_profiles = load_catalog_for_cli_fn(profile_path)
        profile_key = get_mapping_key_case_insensitive(latest_profiles, name)
        if guided and profile_key is not None:
            raise click.ClickException(f"Profile {name!r} already exists. Registration cancelled.")
        profile_name = profile_key or name
        existing = latest_profiles.get(profile_key, {}) if profile_key is not None else {}
        latest_is_new = not bool(existing)
        vars_to_merge = deepcopy(new_vars)
        parse_fallbacks(fallback, vars_to_merge, existing.get("variables") or {})
        _check_canonical_variable_conflicts(vars_to_merge)

        profile = existing.copy()
        if description:
            profile["description"] = description
        elif "description" not in profile:
            profile["description"] = f"{name} reference dataset"
        if tim_res:
            profile["tim_res"] = tim_res
        if category:
            profile["category"] = category
        if data_groupby:
            profile["data_groupby"] = data_groupby
        if fulllist:
            profile["fulllist"] = fulllist

        merged = deepcopy(profile.get("variables") or {})
        for var_name, var_descriptor in vars_to_merge.items():
            existing_key = _find_canonical_key(merged, var_name)
            merged[existing_key or var_name] = var_descriptor
        _check_canonical_variable_conflicts(merged)
        profile["variables"] = merged

        latest_profiles[profile_name] = profile
        backup_path = _backup_then_write(profile_path, latest_profiles)
        wrote_profile = True

    if wrote_profile:
        _invalidate_registry_caches()

    action = "Created" if latest_is_new else "Updated"
    click.secho(f"✓ {action} profile '{name}' ({len(merged)} variables)", fg="green")
    if backup_path is not None:
        click.echo(f"Backup: {backup_path}")
    click.echo("Re-scan to apply: openbench ref scan /path/to/reference --rescan --auto")
