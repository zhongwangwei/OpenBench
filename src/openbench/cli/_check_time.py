"""Simulation year coverage for check, without loading simulation fields."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from openbench.data.coordinates import nc_stem
from openbench.data.file_lookup import inventory_branches, is_dated_directory, prefix_candidates, year_matches
from openbench.data.registry._filename_dates import _filename_split_match, _is_year_range_endpoint
from openbench.data.routing import is_routing_prefix
from openbench.data.time_coverage import time_years as time_years


def _named_year(path: Path, root: Path, prefix: str, suffix: str) -> int | None:
    stem = nc_stem(path)
    stem = stem[len(prefix) : len(stem) - len(suffix)]
    match = _filename_split_match(stem)
    if match and not _is_year_range_endpoint(stem, match):
        return int(match.group("year"))
    if not stem:
        try:
            folders = path.relative_to(root).parts[:-1]
        except ValueError:
            return None  # An unrelated root (including a different drive) provides no date evidence.
        for part in folders:
            if is_dated_directory(part):
                return int(part[:4])
    return None


def _selected_matches(root, inventory, values, matches, *, single, mode):
    """Restrict time coverage to the selected Single file or actual compute inputs."""
    from openbench.cli._check_headers import read_header, sample_paths
    from openbench.data.compute import compute_dependency_names, compute_required_inputs
    from openbench.data.file_lookup import compute_input_files, select_data_files

    dependencies = compute_dependency_names(values["compute"]) if values.get("compute") else []

    bare = bool(dependencies) and not single and not values["prefix"]
    candidates = [*values.get("candidate_varnames", ()), *dependencies]
    if bare:
        required_inputs = {name.lower() for name in compute_required_inputs(values["compute"])[0]}
        operands = {name.lower() for name in dependencies}
        direct = {name.lower() for name in candidates} - operands

    @lru_cache(maxsize=3)
    def names(filename):
        header = read_header(filename, mode)
        return frozenset(header.units) if header else None

    def select(year, pool):
        files, used_compute = select_data_files(
            str(root),
            values["prefix"] or "",
            values["suffix"] or "",
            year,
            data_groupby=values["data_groupby"],
            prefix_fallback=values.get("prefix_fallback"),
            candidate_varnames=candidates,
            dependencies=dependencies,
            stream=values.get("stream"),
            inventory=pool,
            read_names=names,
        )
        # The selector retains a first named match for diagnostics even if it
        # lacks all inputs. A bare year alone does not prove compute coverage.
        if bare and not used_compute:
            present: set[str] = set()
            for path in files:
                present.update(names(path) or ())
                if direct & present or (operands & present and required_inputs <= present):
                    break
            else:
                return {}
        return dict.fromkeys(files, year)

    if single:
        if not dependencies and not values["prefix"] and not values["suffix"] and len(matches) == 1:
            # Even without an explicit filename the sole local file provides a time diagnostic.
            return matches
        return select(None, sample_paths(inventory) if mode == "quick" else inventory)
    if (
        not dependencies
        or is_routing_prefix(values["prefix"])
        or (values.get("stream") and (values["prefix"] or values["suffix"]))
    ):
        return matches

    covered = set(matches.values())
    required = values.get("required_years")
    if mode == "quick" and not bare and required is not None and covered.issuperset(required):
        return matches
    alternatives: dict[int, list[str]] = {}
    for filename in inventory:
        year = matches[filename] if filename in matches else _named_year(Path(filename), root, "", "")
        if year is None or (year not in covered and required is not None and year not in required):
            continue
        if mode == "deep" or bare or year not in covered:
            alternatives.setdefault(year, []).append(filename)

    if mode == "deep":
        selected = {path: year for path, year in matches.items() if year is None}
        for year, pool in alternatives.items():
            selected.update(select(year, pool))
        return selected

    # Keep the quick pass bounded even if a compute uses a differently named
    # stream for the entire project. A partial sample cannot prove non-overlap.
    if bare:
        matches = {}
    sample = sample_paths(sorted(alternatives))
    if bare and len(sample) == 3:
        # Probe both ends first so the field check can reuse the same headers.
        sample = [sample[0], sample[-1], sample[1]]
    for year in sample:
        files = alternatives[year]
        pool = sample_paths(files)
        inputs = (
            select(year, pool)
            if bare
            else compute_input_files(str(root), year, dependencies, inventory=pool, read_names=names)
        )
        if not inputs and len(pool) < len(files):
            return {}
        matches.update(dict.fromkeys(inputs, year))
        if bare and len(sample) == 3 and set(sample[:2]).issubset(matches.values()):
            return matches
    if len(sample) < len(alternatives):
        # A valid fallback may exist in an unsampled project year.
        relevant = set(alternatives) if required is None else set(alternatives).intersection(required)
        if relevant.difference(sample) and not relevant.intersection(matches.values()):
            return {}
    return matches


def _header_position(header, position, model, native_name, tim_res):
    from openbench.data.time_position import variable_position

    return variable_position(
        position,
        model=model,
        native_name=native_name,
        tim_res=tim_res,
        cell_methods=header.cell_methods.get(native_name.lower(), ""),
    )


def positioned_years(header, path, *, position, tim_res, model, item, native_name, years):
    """Use the runtime clock before comparing a sampled axis to project years."""
    position = _header_position(header, position, model, native_name, tim_res)
    if not header.years or not header.endpoints or position in ("instant", "start", "center"):
        return header.years
    if position == "end" and header.diagnostic_years:
        from openbench.data.wrf import DIAGNOSTIC_MEANS

        if native_name.upper() in DIAGNOSTIC_MEANS:
            return header.diagnostic_years
    if position == "auto" and header.bounds:
        dates = [pair[0] for pair in header.bounds]
    elif position == "auto" and not tim_res:
        return header.years
    else:
        from openbench.data.time_position import position_labels

        dates = position_labels(
            header.endpoints,
            tim_res,
            position=position,
            source_files=[path],
            model=model,
            item=item,
            native_name=native_name,
            years=(min(years), max(years)) if years else None,
            cell_methods=header.cell_methods.get(native_name.lower(), ""),
        )
    return min(date.year for date in dates), max(date.year for date in dates)


def single_time_warning(header, path, *, position, tim_res, model, item, native_name, years):
    """A Single file has no dated filename to establish coverage."""
    from openbench.data.time_position import infer_time_position

    position = _header_position(header, position, model, native_name, tim_res)
    span = positioned_years(
        header, path, position=position, tim_res=tim_res, model=model, item=item, native_name=native_name, years=years
    )
    window = (min(years), max(years))
    if span[1] < window[0] or span[0] > window[1]:
        return (
            f"sampled time coverage {span[0]}–{span[1]} with time_position={position} "
            f"does not overlap {window[0]}–{window[1]}. Check the interval labels."
        )
    if position != "auto" or header.bounds or not header.endpoints or span != header.years:
        return None
    first = header.endpoints[0]
    if (first.hour, first.minute, first.second, first.microsecond) == (0, 0, 0, 0) and infer_time_position(
        header.endpoints, tim_res, source_files=[path], years=window
    ) == "auto":
        return (
            "midnight timestamps without interval bounds can mark either day. "
            "Set time_position=end if midnight represents the preceding interval, "
            "or start/instant for the recorded time."
        )
    return None


def simulation_years(root: Path, inventory: list[str], values: dict, *, mode: str) -> list[int] | None:
    """Use dated names in quick mode and inspect each matching time axis in deep mode."""
    from openbench.cli._check_headers import read_header

    if values.get("stream"):
        inventory = inventory_branches(str(root), inventory, stream=values["stream"])
    single = str(values["data_groupby"]).lower() == "single"
    suffix = values["suffix"] or ""
    prefixes = sorted(prefix_candidates(values["prefix"] or "", values.get("prefix_fallback")), key=len, reverse=True)
    matches: dict[str, int | None] = {}
    for filename in inventory:
        path = Path(filename)
        stem = nc_stem(path)
        if not stem.endswith(suffix):
            continue
        for prefix in prefixes:
            if not stem.startswith(prefix):
                continue
            if single and (path.parent != root or ((prefix or suffix) and stem != prefix + suffix)):
                continue
            if not single and (not prefix or values.get("compute")):
                # A direct yearly match has a date immediately after the prefix.
                # A similarly named compute fallback must prove it supplies inputs.
                tail = stem[len(prefix) : len(stem) - len(suffix)]
                if tail and not tail[:4].isdigit():
                    continue
            matches[filename] = None if single else _named_year(path, root, prefix, suffix)
            break

    if not single and (dated := {year for year in matches.values() if year is not None}):
        # A date token alone is not a runtime match. For example run_2000_mask.nc
        # can only extend run_ coverage if it provides a valid compute fallback.
        named = year_matches(
            str(root), values["prefix"] or "", suffix, dated, values.get("prefix_fallback"), inventory=list(matches)
        )
        matches = {path: year for path, year in matches.items() if year is None}
        matches.update((path, year) for year, files in named.items() for path in files)
    if single or values.get("compute"):
        matches = _selected_matches(root, inventory, values, matches, single=single, mode=mode)

    if mode == "quick" and not single and sum(year is None for year in matches.values()) > 2:
        # Sampling an arbitrary subset of undated files could falsely reject the project.
        return None
    years: list[int] = []
    for filename, year in matches.items():
        if mode == "deep" or year is None:
            header = read_header(filename, mode)
            if header and header.years:
                candidates = values.get("candidate_varnames", ())
                native_name = next((name for name in candidates if name.lower() in header.units), "")
                years.extend(
                    positioned_years(
                        header,
                        filename,
                        position=values.get("time_position", "auto"),
                        tim_res=values.get("tim_res"),
                        model=values.get("model"),
                        item=values.get("item", ""),
                        native_name=native_name,
                        years=values.get("required_years"),
                    )
                )
                continue
        if year is not None:
            years.append(year)
        elif mode == "quick":
            return None
    return [min(years), max(years)] if years else None
