"""Implementation for ``openbench ref scan`` kept out of the Click command module."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable

import click

from openbench.cli._options import (
    ensure_reference_directory,
    expand_existing_directory,
    pasted_path,
    reference_directory,
)
from openbench.cli._wizard import BackRequested, navigation_hint
from openbench.cli._wizard import confirm as wizard_confirm
from openbench.cli._wizard import prompt as wizard_prompt

SkipHandler = Callable[[object], None]


def run_scan(
    ref_root,
    auto,
    dry_run,
    *,
    rescan=False,
    only_pattern=None,
    allow_skip=False,
    pick_first=False,
    time_position=None,
    filter_scan_groups_fn: Callable,
    filter_scan_skips_fn: Callable,
    print_scan_skip_report_fn: Callable,
    print_profile_rescue_preview_fn: Callable,
    prompt_scan_skip_action_fn: Callable,
    profile_rescue_supported_fn: Callable,
    create_ignore_profiles_for_scan_skips_fn: Callable,
    create_profiles_for_scan_skips_fn: Callable,
    scan_skip_keys_fn: Callable,
    format_scan_skip_key_fn: Callable,
) -> None:
    """Scan a directory for reference datasets and register new ones."""
    from openbench.config.user_settings import remember_reference_root
    from openbench.data.registry.manager import get_writable_reference_catalog_path
    from openbench.data.registry.scanner import (
        find_new_datasets,
        register_scanned_datasets_batch,
        scan_reference_directory,
    )

    if pick_first and not auto:
        raise click.ClickException("--pick-first requires --auto.")

    def _progress(msg):
        click.echo(msg)

    if ref_root is None:
        if auto or dry_run:
            raise click.UsageError("REF_ROOT is required with --auto or --dry-run.")
        while True:
            try:
                raw_root = pasted_path(wizard_prompt("Reference root containing Grid or Station"))
            except BackRequested:
                click.echo("Reference scan cancelled.")
                return
            try:
                ref_root_path = reference_directory(raw_root)
            except click.ClickException as exc:
                if not sys.stdin.isatty():
                    raise
                click.secho(f"  {exc.format_message()}", fg="yellow")
                continue
            try:
                if not ensure_reference_directory(ref_root_path):
                    click.echo("Reference scan cancelled.")
                    return
                break
            except BackRequested:
                click.secho("  Returning to reference root.", fg="yellow")
                continue
    elif auto or dry_run:
        ref_root_path = expand_existing_directory(ref_root, "Reference root")
    else:
        ref_root_path = reference_directory(ref_root)
        try:
            if not ensure_reference_directory(ref_root_path):
                raise click.ClickException("Reference scan cancelled.")
        except BackRequested:
            raise click.ClickException("Reference scan cancelled.") from None
    ref_root = str(ref_root_path)

    def _save_root():
        try:
            settings_path = remember_reference_root(ref_root_path)
        except OSError as exc:
            click.secho(f"Could not save the reference root: {exc}", fg="yellow", err=True)
            return
        click.echo(f"Saved reference root: {ref_root_path} ({settings_path})")

    had_ref_root_env = "OPENBENCH_REF_ROOT" in os.environ
    previous_ref_root_env = os.environ.get("OPENBENCH_REF_ROOT")
    os.environ["OPENBENCH_REF_ROOT"] = ref_root

    try:
        catalog_path = get_writable_reference_catalog_path()

        def _scan_once():
            skipped_now = []
            click.secho(f"Scanning {ref_root}...", bold=True)
            groups = (
                scan_reference_directory(ref_root, on_progress=_progress, on_skip=skipped_now.append)
                if rescan
                else find_new_datasets(ref_root, on_progress=_progress, on_skip=skipped_now.append)
            )
            if only_pattern:
                groups = filter_scan_groups_fn(groups, only_pattern)
                skipped_now = filter_scan_skips_fn(skipped_now, only_pattern)
            return groups, skipped_now

        profiles_updated_during_scan = False
        new_groups, skipped = _scan_once()
        final_skipped_count = len(skipped)
        click.echo()
        while skipped:
            final_skipped_count = len(skipped)
            print_scan_skip_report_fn(skipped)
            if dry_run:
                print_profile_rescue_preview_fn(skipped)
                break
            if allow_skip:
                click.secho("Continuing because --allow-skip was set.", fg="yellow")
                break
            if auto:
                raise click.ClickException(
                    f"ref scan found {len(skipped)} unsupported folder(s). "
                    "Re-run with --allow-skip to skip them explicitly."
                )

            action = prompt_scan_skip_action_fn(
                len(skipped),
                can_profile=any(profile_rescue_supported_fn(item) for item in skipped),
            )
            if action == "s":
                click.secho("Continuing after skipping unsupported folders.", fg="yellow")
                break
            if action == "a":
                raise click.ClickException("Scan cancelled because unsupported folders were not skipped.")
            if action == "i":
                before_skip_keys = scan_skip_keys_fn(skipped)
                updated = create_ignore_profiles_for_scan_skips_fn(skipped)
                if updated == 0:
                    raise click.ClickException("No ignore profiles were created from the skipped folders.")
                profiles_updated_during_scan = True
                click.secho(f"Updated {updated} ignore profile(s). Rescanning...", fg="green")
                click.echo()
                new_groups, skipped = _scan_once()
                final_skipped_count = len(skipped)
                if skipped and scan_skip_keys_fn(skipped) == before_skip_keys:
                    unresolved = ", ".join(sorted(format_scan_skip_key_fn(key) for key in before_skip_keys))
                    raise click.ClickException(
                        f"Ignore profile creation did not resolve unsupported folder(s): {unresolved}"
                    )
                click.echo()
                continue

            before_skip_keys = scan_skip_keys_fn(skipped)
            try:
                updated = create_profiles_for_scan_skips_fn(skipped, ref_root_path)
            except BackRequested:
                click.secho("Returning to the unsupported-folder action menu.", fg="yellow")
                continue
            if updated == 0:
                if any(profile_rescue_supported_fn(item) for item in skipped):
                    raise click.ClickException("Reference profile creation was cancelled or produced no updates.")
                raise click.ClickException(
                    "None of the skipped folders support automatic reference profile creation. "
                    "Use [i] to ignore them, [s] to skip for now, or register a profile manually."
                )
            profiles_updated_during_scan = True
            click.secho(
                f"Updated {updated} reference profile(s). Rescanning...",
                fg="green",
            )
            click.echo()
            new_groups, skipped = _scan_once()
            final_skipped_count = len(skipped)
            if skipped and scan_skip_keys_fn(skipped) == before_skip_keys:
                unresolved = ", ".join(sorted(format_scan_skip_key_fn(key) for key in before_skip_keys))
                raise click.ClickException(f"Profile creation did not resolve unsupported folder(s): {unresolved}")
            click.echo()

        if not new_groups:
            message = "No datasets found to rescan." if rescan else "No new datasets found."
            click.secho(message, fg="yellow")
            if not dry_run:
                _save_root()
                if profiles_updated_during_scan and not rescan:
                    click.secho(
                        "Profile changes were saved. Use --rescan if matching datasets were "
                        "already registered and should be refreshed.",
                        fg="yellow",
                    )
                if final_skipped_count:
                    click.secho(f"Skipped {final_skipped_count} folder(s) during scan.", fg="yellow")
            return

        action_label = "dataset group(s) to register/update" if rescan else "new dataset(s)"
        click.secho(f"Found {len(new_groups)} {action_label}:", bold=True)
        click.echo()

        to_register = []
        for group in new_groups:
            for _res_name, variant in sorted(group.variants.items()):
                label = (
                    f"  {variant.registry_name:<35} {variant.data_type:<5} "
                    f"{variant.category:<10} {len(variant.variables)} vars, "
                    f"{variant.file_count} files"
                )
                if time_position:
                    variant.time_position = time_position
                    label += f", time_position={time_position}"
                click.echo(label)
                to_register.append(variant)

        click.echo()

        if not time_position:
            click.echo("Use --time-position end when a boundary labels the preceding interval. Limit with --only.")
        if dry_run:
            action = "register/update" if rescan else "register"
            click.secho(
                f"[DRY RUN] Would {action} {len(to_register)} dataset(s). No catalog changes made.",
                fg="cyan",
                bold=True,
            )
            if skipped:
                if allow_skip:
                    click.echo(
                        f"{len(skipped)} unsupported folder(s) would be skipped "
                        "when committing because --allow-skip is set."
                    )
                else:
                    click.echo(
                        f"{len(skipped)} unsupported folder(s) would still need "
                        "--allow-skip or interactive profile handling when committing."
                    )
            click.echo("Re-run without --dry-run to commit. Use --auto to skip the confirmation prompt.")
            return

        def _multi_var_handler(var_name, sub_dir, all_vars):
            """Pick a variable when NC file has multiple data variables."""
            click.echo()
            click.secho(f"  Multiple variables in {sub_dir}/ (evaluating: {var_name}):", fg="yellow")
            if not all_vars:
                raise click.ClickException(f"No NetCDF variables found in {sub_dir}/ while evaluating {var_name}.")
            for i, v in enumerate(all_vars, 1):
                desc = v.get("long_name") or v.get("standard_name") or ""
                if desc:
                    desc = f"  — {desc}"
                click.echo(f"    [{i}] {v['name']:<20} {v['unit']:<15} {v['dims']}{desc}")
            if auto:
                if pick_first:
                    click.echo(f"    → Auto-selected: {all_vars[0]['name']}")
                    return all_vars[0]["name"]
                candidates = ", ".join(v["name"] for v in all_vars)
                raise click.ClickException(
                    f"--auto cannot pick a variable in {sub_dir}/ "
                    f"(evaluating: {var_name}); got {len(all_vars)} candidates "
                    f"({candidates}). Re-run interactively, or pass --pick-first "
                    "to silently choose the first candidate."
                )
            while True:
                choice = wizard_prompt("  Select variable number", type=int, default=1)
                if 1 <= choice <= len(all_vars):
                    return all_vars[choice - 1]["name"]
                click.secho(
                    f"Variable choice out of range for {sub_dir}/ "
                    f"(evaluating: {var_name}): {choice} (expected 1-{len(all_vars)})",
                    fg="yellow",
                )

        skipped_products = set()

        def _register_progress(msg):
            if msg.startswith("Skipped "):
                skipped_products.add(msg)
                click.secho(msg, fg="yellow")
                return
            click.secho(f"  ✓{msg.lstrip()}", fg="green")

        if not auto:
            navigation_hint()
        while True:
            if not auto:
                action = "Register/update" if rescan else "Register"
                try:
                    if not wizard_confirm(f"{action} {len(to_register)} dataset(s)?", default=False):
                        return
                except BackRequested:
                    click.secho("  Already at the first registration step.", fg="yellow")
                    continue
            try:
                written_catalog_path = register_scanned_datasets_batch(
                    to_register,
                    catalog_path=catalog_path,
                    on_multi_var=_multi_var_handler,
                    on_progress=_register_progress,
                )
                break
            except BackRequested:
                click.secho("  Returning to the dataset registration confirmation.", fg="yellow")
            except (OSError, RuntimeError, ValueError) as exc:
                hint = " Retry with --only PATTERN to register selected datasets." if len(to_register) > 1 else ""
                raise click.ClickException(f"{exc}{hint}") from exc
        from openbench.data._preview_cache import commit_previews

        commit_previews()
        registered = len(to_register) - len(skipped_products)

        # Clear registry cache so subsequent lookups see newly registered datasets
        from openbench.data.registry.manager import clear_registry_cache

        clear_registry_cache()

        click.echo()
        action_done = "Registered/updated" if rescan else "Registered"
        click.secho(f"{action_done} {registered} dataset(s).", fg="green", bold=True)
        click.echo(f"Catalog: {written_catalog_path}")
        if catalog_path.exists():
            backup_path = Path(str(written_catalog_path) + ".bak")
            if backup_path.exists():
                click.echo(f"Backup: {backup_path}")
        _save_root()
        if final_skipped_count:
            click.secho(f"Skipped {final_skipped_count} folder(s) during scan.", fg="yellow")
        click.echo("Verify: openbench ref list")

        click.echo()
        click.secho(
            "Note: Some fields (tim_res, grid_res, years) may be defaults and not verified from data.",
            fg="yellow",
        )
        click.echo("Use 'openbench ref show <name>' to check, and 'openbench ref register <name>' to fix.")
    finally:
        if had_ref_root_env:
            os.environ["OPENBENCH_REF_ROOT"] = previous_ref_root_env or ""
        else:
            os.environ.pop("OPENBENCH_REF_ROOT", None)
