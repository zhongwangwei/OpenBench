"""Interactive input for a single new reference source."""

import click

from openbench.cli._options import TIM_RES_TYPE, expand_path, pasted_path
from openbench.cli._profile_rescue import _prompt_profile_variables_for_child
from openbench.cli._wizard import BackRequested, confirm, navigation_hint, prompt, prompt_steps


def new_reference(lookup, *, profile=False):
    from openbench.config.schema import is_simple_project_name
    from openbench.data.registry.scanner import ScannedDataset, _detect_data_groupby, inspect_nc_file

    navigation_hint()
    label = "profile" if profile else "reference"
    draft: dict = {}

    def source():
        while True:
            name = prompt(f"New {label} name").strip()
            if not is_simple_project_name(name):
                click.echo("Enter a simple name without spaces or path separators.")
            elif lookup(name) is not None:
                click.echo(f"{name} already exists. Choose another name.")
            else:
                return name

    def directory():
        while True:
            text = pasted_path(prompt("Directory containing the NetCDF files")).strip()
            if not text:
                click.echo("Enter a directory containing readable NetCDF files.")
                continue
            try:
                root = expand_path(text).resolve()
            except (OSError, RuntimeError) as exc:
                click.echo(f"Invalid directory path: {exc}")
                continue
            info = inspect_nc_file(root) if root.is_dir() else {}
            if info.get("all_data_vars") and not any(
                info.get(k) for k in ("inspection_failed", "unreadable_samples", "inconsistent_data_type")
            ):
                if draft.get("root") != root:
                    draft.pop("variables", None)
                    draft.pop("fulllist", None)
                draft.update(root=root, info=info)
                return str(root)
            click.echo("Choose a directory with readable NetCDF files of one data type.")

    def kind():
        return prompt(
            "Data type (grid/stn)", type=click.Choice(["grid", "stn"]), default=draft["info"].get("detected_data_type")
        )

    def selection():
        import csv

        optional = draft["info"].get("merged_station")
        while True:
            value = pasted_path(
                prompt(
                    "Station CSV (Enter to read stations from NetCDF)"
                    if optional
                    else "Station CSV for separate files",
                    default="" if optional else None,
                    show_default=False,
                )
            )
            if not value and optional:
                return None
            path = draft["root"] / expand_path(value)
            if not path.is_file():
                click.echo(f"Station CSV not found: {path}")
                continue
            try:
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    if "ID" in next(csv.reader(handle), []):
                        if profile:
                            from pathlib import Path

                            from openbench.config.user_settings import resolve_reference_root

                            resolved_path = path.resolve()
                            ref_root = resolve_reference_root()
                            if ref_root:
                                candidate = (Path(ref_root) / "Station").resolve()
                                if resolved_path.is_relative_to(candidate):
                                    return (
                                        "${OPENBENCH_REF_ROOT}/Station/"
                                        + resolved_path.relative_to(candidate).as_posix()
                                    )
                                return str(resolved_path)
                            root = draft["root"].resolve()
                            station_dir = None
                            if len(root.parents) > 2 and root.parents[2].name == "Station":
                                station_dir = root.parents[2]
                            elif (
                                len(root.parents) > 1
                                and root.parents[1].name == "Station"
                                and root.parents[0].name == "Composite"
                            ):
                                station_dir = root.parents[1]
                            if station_dir is not None and resolved_path.is_relative_to(station_dir):
                                return (
                                    "${OPENBENCH_REF_ROOT}/Station/" + resolved_path.relative_to(station_dir).as_posix()
                                )
                            return str(resolved_path)
                        return str(path)
                click.echo("Station CSV needs an ID column.")
            except (OSError, UnicodeError, csv.Error) as exc:
                click.echo(f"Cannot read station CSV: {exc}")

    def variables():
        info = draft["info"]
        root = draft["root"]
        fields = info["all_data_vars"]
        for i, field in enumerate(fields, 1):
            click.echo(f"  [{i}] {field['name']}  {field['unit']}")
        conventional = len(root.parents) > 2 and root.parents[2].name == "Station"
        mappings = _prompt_profile_variables_for_child(
            child_rel=str(root),
            nc_rel="",
            child_name=root.name,
            all_vars=fields,
            default_std=root.parent.name if conventional else None,
            default_nc=info["varname"],
            default_unit=info["varunit"],
            existing_names=set(),
            file_glob=None,
            allow_skip_single=False,
            include_root_sub_dir=False,
            initial_entries=draft.get("variables"),
        )
        if not mappings:
            raise BackRequested
        if (not profile and draft["data_type"] == "grid") or info.get("merged_station"):
            for mapping in mappings.values():
                mapping.update({key: info[key] for key in ("prefix", "suffix") if info.get(key)})
        return mappings

    def review():
        click.echo(f"{draft['name']}  {draft['data_type']}  {draft['tim_res']}  {draft['root_dir']}")
        if draft["data_type"] == "stn" and draft.get("fulllist"):
            click.echo(f"  Station CSV: {draft['fulllist']}")
        for standard, mapping in draft["variables"].items():
            click.echo(f"  {standard} <- {mapping['varname']} ({mapping['varunit']})")
        return confirm(f"Register this {label}?", default=False)

    try:
        result = prompt_steps(
            [
                ("name", "reference name", source),
                ("root_dir", "data directory", directory),
                ("data_type", "data type", kind),
                (
                    "tim_res",
                    "time resolution",
                    lambda: prompt(
                        "Time resolution (e.g. Day or Month)",
                        type=TIM_RES_TYPE,
                        default=draft["info"].get("detected_tim_res"),
                    ),
                ),
                (
                    "grid_res",
                    "grid resolution",
                    lambda: prompt(
                        "Grid resolution in degrees",
                        type=click.FloatRange(min=0, min_open=True),
                        default=draft["info"].get("detected_grid_res"),
                    ),
                    lambda: not profile and draft["data_type"] == "grid",
                ),
                ("fulllist", "station CSV", selection, lambda: draft["data_type"] == "stn"),
                ("variables", "variable mappings", variables),
                ("confirmed", "confirmation", review),
            ],
            values=draft,
        )
    except BackRequested:
        return None
    if not result.pop("confirmed"):
        return None
    info = result.pop("info")
    root = result.pop("root")
    try:
        info.validate(root, None)
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc
    result["category"] = (
        root.parents[1].name
        if len(root.parents) > 2 and root.parents[2].name in {"Station", "LowRes", "MidRes", "HigRes"}
        else "Other"
    )
    result["groupby"] = (
        "Single"
        if result["data_type"] == "stn"
        else _detect_data_groupby(
            ScannedDataset(
                result["name"],
                "",
                result["category"],
                "grid",
                result["root_dir"],
                {next(iter(result["variables"])): ""},
            )
        )
    )
    result["years"] = [info["syear"], info["eyear"]] if "syear" in info and result["data_type"] == "grid" else None
    return result


def station_list_paths():
    from openbench.data.registry.scanner import inspect_nc_file

    navigation_hint()
    draft: dict = {}

    def source():
        while True:
            text = pasted_path(prompt("Station NetCDF directory")).strip()
            if not text:
                click.echo("Enter a directory containing station NetCDF files.")
                continue
            try:
                root = expand_path(text).resolve()
            except (OSError, RuntimeError) as exc:
                click.echo(f"Invalid directory path: {exc}")
                continue
            info = inspect_nc_file(root) if root.is_dir() else {}
            if info.get("nc_file_count") and info.get("detected_data_type") != "grid":
                click.echo(f"  {info['nc_file_count']} NetCDF files in {root}")
                if info.get("merged_station"):
                    click.echo("Standard merged references can also be registered without a CSV.")
                return root
            click.echo("Choose a directory containing station NetCDF files.")

    def output():
        while True:
            path = expand_path(pasted_path(prompt("New CSV file", default=str(draft["source"] / "station_list.csv"))))
            if path.exists() or path.is_symlink():
                click.echo(f"{path} already exists. Choose a different file.")
            elif path.suffix.lower() != ".csv":
                click.echo("Use a .csv filename.")
            else:
                return path.absolute()

    try:
        prompt_steps(
            [
                ("source", "station directory", source),
                ("output", "station CSV", output),
                (
                    "save",
                    "confirmation",
                    lambda: confirm(f"Generate station list at {draft['output']}?", default=False),
                ),
            ],
            values=draft,
        )
    except BackRequested:
        return None
    return (draft["source"], draft["output"]) if draft["save"] else None
