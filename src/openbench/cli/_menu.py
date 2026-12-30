"""Interactive routing to the existing Click commands. No configuration writes here."""

from __future__ import annotations

import click

from openbench.cli._wizard import BackRequested, prompt

_MAIN = (
    ("Create evaluation project", "init"),
    ("Check evaluation project", "check"),
    ("Run evaluation", "run"),
    ("Reference data", "ref"),
    ("Simulation data", "sim scan"),
    ("Models", "model"),
    ("Migrate legacy configuration", "migrate"),
    ("Cache", "cache"),
    ("Launch GUI", "gui"),
    ("Registry maintenance", "registry"),
)
_GROUPS = {
    "ref": (
        ("Scan reference directories", "ref scan"),
        ("Register a dataset", "ref register"),
        ("Register a shared variable profile", "ref register-profile"),
        ("Generate a station CSV", "ref generate-station-list"),
        ("List datasets", "ref list"),
        ("Show dataset details", "ref show"),
        ("Show data path", "ref path"),
        ("Delete a user entry", "ref delete"),
        ("Audit local grid values", "ref audit"),
    ),
    "model": (
        ("Register a new model", "model register"),
        ("Import a model", "model import"),
        ("Export a model", "model export"),
        ("List models", "model list"),
        ("Show model details", "model show"),
        ("Validate a profile", "model validate"),
        ("Delete a user profile", "model delete"),
    ),
    "cache": (("Show cache usage", "cache status"), ("Clear selected cache", "cache clear")),
    "registry": (
        ("Review local overrides", "registry diff"),
        ("Restore bundled settings", "registry reset"),
        ("Preview redundant overrides", "registry prune --dry-run"),
        ("Remove redundant overrides", "registry prune"),
    ),
}


def _query_name(group):
    from openbench.cli._wizard import choose_model
    from openbench.data.registry.manager import RegistryManager

    registry = RegistryManager()
    if group == "model":
        return choose_model(registry).name
    names = [ref.name for ref in registry.list_references() if group != "grid" or ref.data_type.casefold() == "grid"]
    return choose_name(names, "Reference")


def choose_name(names, label):
    if not names:
        raise click.ClickException(f"No {label.lower()} entries available.")
    for i, name in enumerate(names, 1):
        click.echo(f"  [{i}] {name}")
    while True:
        value = prompt(f"{label} number or name").strip()
        if value.isdecimal() and 1 <= int(value) <= len(names):
            return names[int(value) - 1]
        for name in names:
            if name.casefold() == value.casefold():
                return name
        click.echo("Choose a number or name from the list.")


def menu_args(group):
    """Select one command. The normal parser handles flags, logging and exit codes."""
    if group == "sim":
        return ["sim", "scan"]
    while True:
        items = _GROUPS[group] if group else _MAIN
        title = next((label for label, cmd in _MAIN if cmd == group), "OpenBench")
        click.secho(f"\n{title}", bold=True)
        for n, (label, command) in enumerate(items, 1):
            shortcut = f"[{n}]"
            click.echo(f"  {shortcut:<4} {label:<34} openbench {command}")
        click.echo("  [0] Back" if group else "  [0] Exit")
        try:
            n = prompt("Select an action", type=click.IntRange(0, len(items)))
        except BackRequested:
            n = 0
        if not n:
            if not group:
                return []
            group = None
            continue
        command = items[n - 1][1]
        if command in _GROUPS:
            group = command
            continue
        args = command.split()
        if command in {"ref show", "ref path", "ref audit", "model show", "model validate"}:
            try:
                args.extend(["--", _query_name("grid" if command == "ref audit" else args[0])])
            except BackRequested:
                continue
        return args


def choose_user_entry(catalog, label, catalog_path):
    """Limit deletion choices to the actual user file, never bundled names."""
    from openbench.cli._wizard import confirm, require_bare

    require_bare("NAME")
    if not catalog:
        click.echo(f"No user {label.lower()} entries to delete.")
        return None
    names = sorted(catalog, key=str.casefold)
    while True:
        try:
            name = choose_name(names, label)
        except BackRequested:
            return None
        click.echo("Only the user entry will be removed. Bundled entries and data files are preserved.")
        try:
            return name if confirm(f"Delete {label.lower()} '{name}' from {catalog_path}?", default=False) else None
        except BackRequested:
            continue
