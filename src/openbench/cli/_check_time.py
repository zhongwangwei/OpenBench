"""Simulation year coverage for check, without loading simulation fields."""

from __future__ import annotations

from pathlib import Path

from openbench.data.file_lookup import is_dated_directory, prefix_candidates
from openbench.data.registry._filename_dates import _filename_split_match, _is_year_range_endpoint
from openbench.data.time_coverage import time_years as time_years


def _named_year(path: Path, root: Path, prefix: str, suffix: str) -> int | None:
    stem = path.stem[len(prefix) : len(path.stem) - len(suffix)]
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
    from openbench.data.compute import compute_dependency_names
    from openbench.data.file_lookup import compute_input_files, select_data_files

    dependencies = compute_dependency_names(values["compute"]) if values.get("compute") else []

    def names(filename):
        header = read_header(filename, mode)
        return frozenset(header.units) if header else None

    def select(year, pool):
        files, _ = select_data_files(
            str(root),
            values["prefix"] or "",
            values["suffix"] or "",
            year,
            data_groupby=values["data_groupby"],
            prefix_fallback=values.get("prefix_fallback"),
            candidate_varnames=[*values.get("candidate_varnames", ()), *dependencies],
            dependencies=dependencies,
            inventory=pool,
            read_names=names,
        )
        return dict.fromkeys(files, year)

    if single:
        if not dependencies and not values["prefix"] and not values["suffix"] and len(matches) == 1:
            # Even without an explicit filename the sole local file provides a time diagnostic.
            return matches
        return select(None, sample_paths(inventory) if mode == "quick" else inventory)
    if not dependencies:
        return matches

    covered = set(matches.values())
    required = values.get("required_years")
    if mode == "quick" and required is not None and covered.issuperset(required):
        return matches
    alternatives: dict[int, list[str]] = {}
    for filename in inventory:
        year = matches[filename] if filename in matches else _named_year(Path(filename), root, "", "")
        if year is None or (year not in covered and required is not None and year not in required):
            continue
        if mode == "deep" or year not in covered:
            alternatives.setdefault(year, []).append(filename)

    if mode == "deep":
        selected = {path: year for path, year in matches.items() if year is None}
        for year, pool in alternatives.items():
            selected.update(select(year, pool))
        return selected

    # Keep the quick pass bounded even if a compute uses a differently named
    # stream for the entire project. A partial sample cannot prove non-overlap.
    sample = sample_paths(sorted(alternatives))
    for year in sample:
        files = alternatives[year]
        pool = sample_paths(files)
        inputs = compute_input_files(str(root), year, dependencies, inventory=pool, read_names=names)
        if not inputs and len(pool) < len(files):
            return {}
        matches.update(dict.fromkeys(inputs, year))
    if len(sample) < len(alternatives) and not set(matches.values()).intersection(sample):
        # Other required years may still have a valid fallback outside the sample.
        return {}
    return matches


def simulation_years(root: Path, inventory: list[str], values: dict, *, mode: str) -> list[int] | None:
    """Use dated names in quick mode and inspect each matching time axis in deep mode."""
    from openbench.cli._check_headers import read_header

    single = str(values["data_groupby"]).lower() == "single"
    suffix = values["suffix"] or ""
    prefixes = sorted(prefix_candidates(values["prefix"] or "", values.get("prefix_fallback")), key=len, reverse=True)
    matches: dict[str, int | None] = {}
    for filename in inventory:
        path = Path(filename)
        if not path.stem.endswith(suffix):
            continue
        for prefix in prefixes:
            if not path.stem.startswith(prefix):
                continue
            if single and (path.parent != root or ((prefix or suffix) and path.stem != prefix + suffix)):
                continue
            if not single and (not prefix or values.get("compute")):
                # A direct yearly match has a date immediately after the prefix.
                # A similarly named compute fallback must prove it supplies inputs.
                tail = path.stem[len(prefix) : len(path.stem) - len(suffix)]
                if tail and not tail[:4].isdigit():
                    continue
            matches[filename] = None if single else _named_year(path, root, prefix, suffix)
            break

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
                years.extend(header.years)
                continue
        if year is not None:
            years.append(year)
        elif mode == "quick":
            return None
    return [min(years), max(years)] if years else None
