"""Interactive creation of a model profile from one sampled case or manual input."""

from __future__ import annotations

import click

from openbench.cli._options import TIM_RES_TYPE, expand_existing_directory, pasted_path
from openbench.cli._wizard import BackRequested, confirm, navigation_hint, prompt, prompt_steps
from openbench.core.evaluation_items import EVALUATION_ITEMS
from openbench.data.time_position import TIME_POSITIONS
from openbench.util.names import canonical_variable_name, get_mapping_key_case_insensitive


def _new_name():
    from openbench.cli.model import _resolve_write_name
    from openbench.data.registry.manager import RegistryManager

    registry = RegistryManager()
    while True:
        raw = prompt("New model name").strip()
        try:
            name, alias = _resolve_write_name(raw, registry)
        except click.ClickException as exc:
            click.echo(exc.format_message())
            continue
        if not alias and name.casefold() != "auto" and registry.get_model(name) is None:
            return name
        click.echo(f"Name already in use or reserved. To edit a profile, use openbench model register {name}.")


def _sample():
    from openbench.cli.sim import _draft_model_variables, _select_routing_sources
    from openbench.data._station_header import MixedStationLayout
    from openbench.data.sim_scanner import scan_simulation_roots

    while True:
        folder = pasted_path(
            prompt("Sample simulation directory (Enter for manual entry)", default="", show_default=False)
        )
        if not folder:
            return None, {}
        try:
            root = expand_existing_directory(folder, "Simulation directory")
        except click.ClickException as exc:
            click.echo(exc.format_message())
            continue
        try:
            result = scan_simulation_roots([root], quick=True)
        except (MixedStationLayout, OSError, ValueError) as exc:
            click.echo(f"Cannot scan simulation directory: {exc}")
            continue
        if not result.cases:
            click.echo("No cases found. Choose another folder or enter the variables manually.")
            continue
        try:
            if len(result.cases) > 1:
                for i, case in enumerate(result.cases, 1):
                    click.echo(f"  [{i}] {case.label}  {case.root_dir}")
                index = prompt("Sample case", type=click.IntRange(1, len(result.cases)))
                result.cases = [result.cases[index - 1]]
            _select_routing_sources(result, {})
        except BackRequested:
            continue
        case = result.cases[0]
        click.echo(f"Sampled headers from {case.label}. Review the defaults and map only the fields you need.")
        return case, _draft_model_variables(result)


def _mappings(fields, variables):
    from openbench.cli.init_cmd import _echo_numbered_options

    names = list(fields)
    options = [key for group in EVALUATION_ITEMS.values() for key in group]
    for i, key in enumerate(names, 1):
        click.echo(f"  [{i}] {key}  {fields[key]['varunit']}")
    previous: dict[str, str] = {}
    label = "NetCDF field (number or name, Enter to finish)" if names else "NetCDF field (Enter to finish)"
    while True:
        try:
            raw = prompt(label, default=previous.get("varname", ""), show_default=bool(previous)).strip()
        except BackRequested:
            if not variables:
                raise
            old_name, previous = variables.popitem()
            previous["standard"] = old_name
            click.echo(f"Editing {old_name}.")
            continue
        if not raw:
            return variables
        if raw.isdecimal() and names and raw not in fields:
            if not 1 <= int(raw) <= len(names):
                click.echo("Select a number from the list or type a field name.")
                continue
            raw = names[int(raw) - 1]
        if names and raw not in fields:
            click.echo(f"{raw} was not in the sample. Verify the field name before saving.")
        if previous.get("varname") != raw:
            previous = {}
        candidate = previous.get("standard") or canonical_variable_name(raw)
        default = next((key for key in options if key.casefold() == candidate.casefold()), previous.get("standard"))
        try:
            while True:
                standard = prompt(f"OpenBench variable for {raw} (? for list)", default=default).strip()
                if standard == "?":
                    _echo_numbered_options(options, [])
                    continue
                if standard.isdecimal():
                    if not 1 <= int(standard) <= len(options):
                        click.echo("Choose a variable from the list.")
                        continue
                    standard = options[int(standard) - 1]
                standard = canonical_variable_name(standard)
                if not standard or get_mapping_key_case_insensitive(variables, standard):
                    click.echo("Enter a unique OpenBench variable name.")
                    continue
                break
            unit = prompt(
                "Native unit (1 for dimensionless)",
                default=previous.get("varunit") or fields.get(raw, {}).get("varunit") or None,
            )
        except BackRequested:
            continue
        variables[standard] = {"varname": raw, "varunit": unit.strip()}
        previous = {}


def register_new_model():
    from openbench.cli.init_cmd import _TargetGridResType
    from openbench.cli.model import _write_model_profile_descriptor

    navigation_hint()
    draft: dict = {}

    def sample():
        draft.pop("variables", None)
        return _sample()

    def setting(label, key, kind, fallback=None):
        def ask():
            case, _ = draft["sample"]
            return prompt(label, type=kind, default=getattr(case, key, None) or fallback)

        return key, label, ask

    def mappings():
        return _mappings(draft["sample"][1], draft.get("variables", {}))

    def review():
        if not draft["variables"]:
            click.echo("No variables defined. Registration cancelled.")
            return False
        click.echo(
            f"Review {draft['name']}  {draft['data_type']}  {draft['tim_res']}  {draft['time_position']}"
            f"  grid={draft.get('grid_res')}"
        )
        for key, field in draft["variables"].items():
            click.echo(f"  {key} <- {field['varname']}  {field['varunit']}")
        return confirm("Save new model profile?", default=False)

    resolution = setting("Grid resolution in degrees (none for native mesh)", "grid_res", _TargetGridResType(), "none")
    try:
        prompt_steps(
            [
                ("name", "model name", _new_name),
                ("sample", "simulation directory", sample),
                setting("Data type (grid/stn)", "data_type", click.Choice(["grid", "stn"]), "grid"),
                (*resolution, lambda: draft["data_type"] == "grid"),
                setting("Time resolution (e.g. Day or Month)", "tim_res", TIM_RES_TYPE),
                setting(
                    "Time position (" + "/".join(TIME_POSITIONS) + ")",
                    "time_position",
                    click.Choice(TIME_POSITIONS),
                    "auto",
                ),
                ("variables", "variable mappings", mappings),
                ("confirmed", "confirmation", review),
            ],
            values=draft,
        )
    except BackRequested:
        return
    if draft.pop("confirmed"):
        draft.pop("sample")
        name = draft["name"]
        _write_model_profile_descriptor(name, draft)
        click.echo(f"Created model profile '{name}'. Verify with openbench model show {name}")
