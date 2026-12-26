"""Choose a project and session-only settings for check or run."""

from pathlib import Path

import click

from openbench.cli._options import expand_path, pasted_path
from openbench.cli._wizard import BackRequested, confirm, navigation_hint, prompt, prompt_steps, require_bare


def _choose_config():
    from openbench.config import ConfigError, load_config

    paths = sorted(
        (
            p
            for p in Path.cwd().iterdir()
            if p.suffix.lower() in {".yaml", ".yml"}
            and not p.name.startswith((".", "openbench_sim_scan_"))
            and p.is_file()
        ),
        key=lambda p: (p.name != "openbench.yaml", p.name.casefold()),
    )
    for n, path in enumerate(paths, 1):
        click.echo(f"  [{n}] {path.name}")
    while True:
        answer = prompt("Project YAML (number or path)", default="1" if paths else None).strip()
        if answer.isdecimal():
            if not 1 <= int(answer) <= len(paths):
                click.echo("Select a listed number or enter a file path.")
                continue
            path = paths[int(answer) - 1]
        else:
            path = expand_path(pasted_path(answer))
        try:
            cfg = load_config(path)
        except ConfigError as exc:
            click.echo(str(exc))
            continue
        click.echo(f"{cfg.project.name} ({cfg.project.years[0]}–{cfg.project.years[1]})  {path}")
        cfg._source_path = str(path.resolve())
        return cfg


def choose_project(*, run: bool):
    """Return the reviewed in-memory config and mode, or None on cancellation."""
    require_bare("CONFIG")
    from openbench.cli.init_cmd import _NumCoresType, _parse_variable_selection

    navigation_hint()
    draft: dict = {}

    def pick_config():
        cfg = _choose_config()
        src_path = getattr(cfg, "_source_path", None)
        if src_path is not None:
            key = ("file", src_path)
        else:
            key = (
                cfg.project.name,
                cfg.project.output_dir,
                tuple(cfg.evaluation.variables),
                bool(cfg.project.only_drawing),
                bool(cfg.project.force),
                bool(cfg.comparison.enabled),
            )
        if draft.get("_cfg_key") != key:
            for stale in ("variables", "mode", "cores"):
                draft.pop(stale, None)
            draft["_cfg_key"] = key
        return cfg

    def variables():
        items = draft["cfg"].evaluation.variables
        for i, name in enumerate(items, 1):
            click.echo(f"  [{i}] {name}")
        prev = draft.get("variables")
        default_vars = ",".join(prev) if prev else "all"
        while True:
            selection = prompt("Variables (comma-separated numbers or names)", default=default_vars)
            try:
                return _parse_variable_selection(selection, items, allow_numbers=True)
            except click.ClickException as exc:
                click.echo(exc.format_message())

    def mode():
        cfg = draft["cfg"]
        choices = ["quick", "deep"]
        if run:
            if cfg.project.only_drawing:
                choices = ["plots"]
            elif cfg.project.force:
                choices = ["force"]
            else:
                choices = ["normal", "resume", "force"]
        if cfg.comparison.enabled and not cfg.project.only_drawing:
            choices.append("comparison")
        if run:
            choices.append("dry-run")
        prev_mode = draft.get("mode")
        default_mode = prev_mode if prev_mode in choices else choices[0]
        return prompt(
            "Mode (" + "/".join(choices) + ")", type=click.Choice(choices, case_sensitive=False), default=default_mode
        )

    def review():
        cfg = draft["cfg"]
        click.echo(f"{cfg.project.name}  {draft['mode']}  {', '.join(draft['variables'])}")
        click.echo(f"  Simulations: {', '.join(cfg.simulation)}")
        if run:
            click.echo(f"  Cores: {draft['cores'] or 'auto'}  Output: {cfg.project.output_dir}")
        if cfg.reference.zenodo and draft["mode"] != "comparison" and not cfg.project.only_drawing:
            if run and draft["mode"] != "dry-run":
                click.echo("  Zenodo is configured. Missing reference files may be downloaded.")
            else:
                click.echo("  OpenBench may contact Zenodo to check available files.")
        return confirm("Start run?" if run else "Start check?", default=False)

    try:
        prompt_steps(
            [
                ("cfg", "project", pick_config),
                ("variables", "variables", variables),
                ("mode", "mode", mode),
                (
                    "cores",
                    "cores",
                    lambda: prompt(
                        "CPU cores (auto or a positive number)",
                        type=_NumCoresType(),
                        default=(
                            ("auto" if draft["cores"] is None else draft["cores"])
                            if "cores" in draft
                            else (draft["cfg"].project.num_cores or "auto")
                        ),
                    ),
                    lambda: run,
                ),
                ("accepted", "review", review),
            ],
            values=draft,
        )
    except BackRequested:
        return None
    if not draft["accepted"]:
        return None
    cfg = draft["cfg"]
    cfg.evaluation.variables = draft["variables"]
    if run:
        cfg.project.num_cores = draft["cores"]
    return cfg, draft["mode"]
