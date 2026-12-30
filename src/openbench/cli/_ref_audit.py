"""Explicit, offline audit of registered grid files. Never invoked by preflight."""

from __future__ import annotations

import json
from collections.abc import Iterable
from contextlib import nullcontext
from pathlib import Path

import click

from openbench.cli._check_headers import declared_units
from openbench.config.adapter import UNRESOLVED_ENV_RE, reference_data_dir
from openbench.data.coordinates import is_nc_name
from openbench.data.file_lookup import file_candidate_names, netcdf_inventory, select_data_files
from openbench.data.grid_audit import audit_field, compare_masks
from openbench.data.registry import RegistryManager
from openbench.data.registry.schema import reference_grid_res, reference_years
from openbench.util._nc_paths import open_nc_header
from openbench.util.names import canonical_variable_name, get_mapping_key_case_insensitive


def _files(ref, mapping, names, directory, year):
    single = ref.data_groupby.casefold() == "single"
    years: Iterable[int | None]
    if single:
        years = [None]
        inventory = None
    else:
        span = reference_years(ref, mapping)
        if not span and year is None:
            raise ValueError("no year range registered, specify --year")
        years = [year] if year is not None else range(span[0], span[1] + 1)
        inventory = netcdf_inventory(directory)
    seen = set()
    for label in years:
        paths, _ = select_data_files(
            directory,
            mapping.prefix or "",
            mapping.suffix or "",
            label,
            prefix_fallback=mapping.prefix_fallback,
            data_groupby=ref.data_groupby,
            candidate_varnames=names,
            inventory=inventory,
        )
        if not paths:
            yield label, None
        for path in paths:
            if path not in seen:
                seen.add(path)
                yield label, path


def _audit_variable(ref, variable, year, zeros_only=False, fixed_mask=False):
    from netCDF4 import Dataset

    mapping = ref.variables[variable]
    if mapping.compute:
        raise ValueError("derived expressions cannot be audited as a stored field")
    root, directory = reference_data_dir(None, ref, mapping, None)
    if not root or UNRESOLVED_ENV_RE.search(directory) or not Path(directory).is_dir():
        raise ValueError(f"local directory unavailable: {directory or 'set OPENBENCH_REF_ROOT'}")
    names = file_candidate_names(mapping.varname, mapping.fallbacks)
    units = declared_units(mapping)
    time_tail: list = []
    for label, path in _files(ref, mapping, names, directory, year):
        if not path:
            time_tail.clear()
            yield {"path": directory, "error": f"No matching file for {label or 'single-file dataset'}"}
            continue
        try:
            with open_nc_header(Dataset, path, "r") as ds:
                for name in names:
                    key = get_mapping_key_case_insensitive(ds.variables, name)
                    if key is not None:
                        break
                else:
                    raise ValueError(f"missing field, expected one of {names}")
                result = audit_field(
                    ds,
                    ds[key],
                    variable,
                    units.get(key.lower()),
                    reference_grid_res(ref, mapping),
                    ref.tim_res,
                    year=year,
                    file_year=label,
                    time_tail=time_tail,
                    cadence_years=reference_years(ref, mapping),
                    zeros_only=zeros_only,
                    fixed_mask=fixed_mask,
                )
        except (OSError, RuntimeError, ValueError, TypeError, IndexError, OverflowError) as exc:
            time_tail.clear()
            result = {"error": str(exc)}
        yield {"path": path, **result}


def _variable_rows(ref, item, year, zeros_only, fixed_mask):
    # Preserve earlier rows if a later year cannot be enumerated during mask collection.
    try:
        yield from _audit_variable(ref, item, year, zeros_only, fixed_mask)
    except (OSError, ValueError, RuntimeError) as exc:
        yield {"error": str(exc)}


def _rows(refs, variable, year, zeros_only=False, fixed_mask=False):
    for ref in refs:
        for item in ref.variables:
            if variable and item.casefold() != variable.casefold():
                continue
            span = reference_years(ref, ref.variables[item])
            if year is not None and span and not span[0] <= year <= span[1]:
                continue
            base = {"dataset": ref.name, "variable": item}
            rows = _variable_rows(ref, item, year, zeros_only, fixed_mask)
            if fixed_mask:
                with click.progressbar(rows, label=f"Checking masks for {ref.name} / {item}", show_pos=True) as bar:
                    rows = compare_masks(bar)
            for row in rows:
                yield {**base, **row}


def run_audit(name, all_grids, variable, year, output, zeros_only=False, fixed_mask=False):
    if fixed_mask and zeros_only:
        raise click.UsageError("--fixed-mask requires a full value scan and cannot be combined with --zeros-only.")
    if bool(name) == all_grids:
        raise click.UsageError("Specify one grid dataset NAME or --all.")
    if output and is_nc_name(output.name):
        raise click.UsageError("Choose a report name such as audit.jsonl instead of a NetCDF filename.")
    registry = RegistryManager()
    if all_grids:
        refs = [ref for ref in registry.list_references() if ref.data_type.casefold() == "grid"]
    else:
        ref = registry.get_reference(name)
        if ref is None or ref.data_type.casefold() != "grid":
            raise click.UsageError(f"Expected a registered grid dataset name, got {name}. See openbench ref list.")
        refs = [ref]
    if variable:
        variable = canonical_variable_name(variable)
        if not any(get_mapping_key_case_insensitive(ref.variables, variable) for ref in refs):
            raise click.UsageError(f"No selected grid has variable {variable}.")
    if output and output.exists():
        raise click.ClickException(f"Cannot create report {output}: file already exists")
    # Retain exclusive creation on first write, including error rows, but leave empty selections untouched.
    stream = click.open_file(output.absolute(), "x", encoding="utf-8", lazy=True) if output else nullcontext()
    checked = flagged = errors = 0
    action = "Checking for all-zero grids" if zeros_only else "Reading local grid values"
    click.echo(f"{action} for {name or 'all registered grids'} (read-only)...")
    with stream as report:
        for row in _rows(refs, variable, year, zeros_only, fixed_mask):
            if report:
                click.echo(json.dumps(row, ensure_ascii=False, allow_nan=False), file=report)
            label = f"{row['dataset']} / {row['variable']} {row.get('path', '')}"
            if "error" in row:
                errors += 1
                click.echo(f"ERROR {label}: {row['error']}", err=True)
            else:
                checked += 1
                if row["warnings"]:
                    flagged += 1
                    click.echo(f"WARN {label}: {'; '.join(row['warnings'])}")
                elif checked % 100 == 0:
                    click.echo(f"Checked {checked} fields. Latest: {label}")
    click.echo(f"Checked {checked} file-field pairs, {flagged} with warnings, {errors} errors.")
    if not checked and not errors:
        raise click.ClickException("No registered grid fields cover the requested selection.")
    if errors:
        raise click.exceptions.Exit(1)
