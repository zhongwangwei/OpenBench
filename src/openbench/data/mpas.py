"""Native MPAS input adapter for OpenBench comparisons."""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timedelta
from hashlib import sha256
import logging
from pathlib import Path

from openbench.config.schema import evaluation_years
from openbench.data.coordinates import is_metadata_name
from openbench.data.mpas_discovery import AmbiguousRiverlakeError, discover_mpas, filename_time
from openbench.data.mpas_mesh import MpasMesh
from openbench.data.mpas_monthly import FIELDS, _HOURS, iter_cells
from openbench.data.mpas_output import field_writer
from openbench.data.mpas_wind import WIND_FIELDS, WindStencil

logger = logging.getLogger(__name__)


def _mapping(streams, *, level_wind=False):
    bindings = {}
    for variable, (units, keys) in FIELDS.items():
        if variable in WIND_FIELDS:
            if level_wind and "u" in streams.get("history", {}).get("variables", ()):
                bindings[variable] = {"stream": "history", "varname": variable, "varunit": units}
            continue
        for stream in ("diag", "history"):
            if stream in streams and set(keys).issubset(streams[stream]["variables"]):
                bindings[variable] = {"stream": stream, "varname": variable, "varunit": units}
                break
    river = streams.get("riverlake", {})
    river_vars = river.get("variables", ())
    if "hist_cama_" in river.get("prefix", "").lower() and "outflw" in river_vars:
        bindings["Streamflow"] = {"stream": "riverlake", "varname": "outflw", "varunit": "m3 s-1"}
    elif "f_discharge" in river_vars:
        bindings["Streamflow"] = {"stream": "riverlake", "varname": "f_discharge", "varunit": "m3 s-1"}
    elif "outflw" in river_vars:
        bindings["Streamflow"] = {"stream": "riverlake", "varname": "outflw", "varunit": "m3 s-1"}
    return bindings


def _build_native_case(root, case_dir, label, depth, streams):
    from openbench.data.sim_scanner import SimulationCase

    meshes = sorted(path for path in case_dir.glob("*.init.nc") if not is_metadata_name(path.name))
    if not meshes and (case_dir / "static.nc").is_file():
        meshes = [case_dir / "static.nc"]
    if len(meshes) != 1:
        raise ValueError(f"Expected one MPAS *.init.nc or static.nc in {case_dir}. Set mpas.mesh_file manually.")
    options = {"mesh_file": meshes[0].name, "land_only": True, "signed_udrunoff": False}
    nml = case_dir / "namelist.atmosphere"
    coupled = "riverlake" in streams
    if nml.is_file():
        import f90nml
        from openbench.config._legacy_text import read_legacy_text

        groups = f90nml.reads(read_legacy_text(nml))
        coupled |= any(str(g.get("config_lsm_scheme", "")).strip().lower() == "sf_colm" for g in groups.values())
        options["signed_udrunoff"] = any(
            str(g.get("config_lsm_scheme", "")).strip().lower() == "sf_noahmp" for g in groups.values()
        )
    bindings = _mapping(streams)
    provenance = {"model": "MPAS", "variables": "sample"}
    for name, info in streams.items():
        if info.get("multi_record") is False:
            provenance[f"{name}_layout"] = "snapshot"
    if spacing := streams.get("riverlake", {}).get("native_spacing"):
        provenance["riverlake_grid"] = f"{spacing:g}°"
    atmosphere = streams["diag"] if "diag" in streams else streams["history"]
    first, last = atmosphere["first_time"], atmosphere["last_time"]
    # Midnight on January 1 is the right endpoint of the preceding interval.
    last_year = max(first.year, (last - timedelta(seconds=1)).year)
    return SimulationCase(
        label=label,
        root_dir=case_dir,
        source_root=root,
        depth=depth,
        data_type="grid",
        model="MPAS_CoLM" if coupled else "MPAS",
        tim_res="Month",
        data_groupby="Year",
        years=[first.year, last_year],
        variables=[b["varname"] for b in bindings.values()],
        variable_overrides=bindings,
        streams={
            s: {k: v for k, v in info.items() if k in {"prefix", "suffix", "sub_dir", "data_groupby", "tim_res"}}
            for s, info in streams.items()
        },
        mpas=options,
        provenance=provenance,
    )


def scan_native(root, case_dir, label, depth):
    from openbench.data.sim_scanner import SimulationCase

    try:
        streams = discover_mpas(case_dir)
    except AmbiguousRiverlakeError as exc:
        routing_choices = {}
        resolved_case = case_dir.resolve()
        prefix_counts: dict[str, int] = defaultdict(int)
        folder_prefix_counts: dict[tuple[str, str], int] = defaultdict(int)
        normalized_candidates = []
        for folder, prefix, group, _hint in exc.candidates:
            resolved_folder = folder.resolve()
            sub_dir = "" if resolved_folder == resolved_case else str(resolved_folder.relative_to(resolved_case))
            prefix_counts[prefix] += 1
            folder_prefix_counts[(sub_dir, prefix)] += 1
            normalized_candidates.append((sub_dir, prefix, group))
        for sub_dir, prefix, group in normalized_candidates:
            opts = {"prefix": prefix, "data_groupby": group}
            if sub_dir:
                opts["sub_dir"] = sub_dir
            choice_streams = discover_mpas(case_dir, {"riverlake": opts})
            if not choice_streams:
                continue
            choice_case = _build_native_case(root, case_dir, label, depth, choice_streams)
            base_label = f"{sub_dir}/{prefix}" if prefix_counts[prefix] > 1 and sub_dir else prefix
            choice_label = f"{base_label} ({group})" if folder_prefix_counts[(sub_dir, prefix)] > 1 else base_label
            if choice_label in routing_choices:
                continue
            routing_choices[choice_label] = {
                "data_type": choice_case.data_type,
                "model": choice_case.model,
                "tim_res": choice_case.tim_res,
                "data_groupby": choice_case.data_groupby,
                "years": choice_case.years,
                "variables": choice_case.variables,
                "variable_overrides": choice_case.variable_overrides,
                "streams": choice_case.streams,
                "mpas": choice_case.mpas,
                "provenance": {**choice_case.provenance, "routing_prefix": prefix},
                "unresolved": [],
            }
        if not routing_choices:
            raise
        return SimulationCase(
            label=label,
            root_dir=case_dir,
            source_root=root,
            depth=depth,
            model="MPAS",
            unresolved=["ambiguous_routing"],
            routing_choices=routing_choices,
            provenance={"model": "MPAS", "unresolved_detail": str(exc)},
        )
    if not streams:
        return None
    return _build_native_case(root, case_dir, label, depth, streams)


def _year_bounds(info, year, project, cadence, *, shift=timedelta(0)):
    """Return an optional sub-year (start, end) window for partial-year/forecast MPAS inputs."""
    date_range = getattr(project, "date_range", None)
    yr_start, yr_end = datetime(year, 1, 1), datetime(year + 1, 1, 1)
    if date_range and len(date_range) == 2:
        from openbench.data._processing_transforms import effective_date_bounds

        eff_start, eff_end = effective_date_bounds(year, year, date_range)
        if eff_start is None or eff_end is None:
            return None
        win_start = eff_start.to_pydatetime().replace(microsecond=0)
        # MPAS uses an exclusive end, including for a clipped full calendar year.
        win_end = eff_end.to_pydatetime()
        if win_end.microsecond == 999999:
            win_end += timedelta(microseconds=1)
        win_end = win_end.replace(microsecond=0)
        if win_end <= win_start or (cadence in _HOURS and win_end - win_start < timedelta(hours=_HOURS[cadence])):
            raise ValueError(f"MPAS window {win_start}..{win_end} contains no complete {cadence} interval")
        if win_start == yr_start and win_end == yr_end:
            return None
        return win_start, win_end

    if cadence == "Month" or getattr(project, "time_alignment", "intersection") == "strict":
        return None
    first_t, last_t = info.get("first_time"), info.get("last_time")
    if first_t is None or last_t is None:
        return None
    first_t, last_t = first_t + shift, last_t + shift
    if first_t <= yr_start and last_t >= yr_end:
        return None
    win_start = max(first_t, yr_start)
    win_end = min(last_t, yr_end)
    target_h = _HOURS.get(cadence)
    if target_h is None or win_end <= win_start:
        return None
    # Keep complete project-clock bins, even when the first snapshot shifts into a bin.
    step = timedelta(hours=target_h)
    win_start += (yr_start - win_start) % step
    aligned_end = win_end - (win_end - yr_start) % step
    if aligned_end <= win_start:
        return None
    if win_start == yr_start and aligned_end == yr_end:
        return None
    return win_start, aligned_end


def _year_files(info, year, *, bounds=None):
    start, end = bounds if bounds is not None else (datetime(year, 1, 1), datetime(year + 1, 1, 1))
    if info.get("multi_record"):
        if info["first_time"] > start or info["last_time"] < end:
            raise ValueError(f"Incomplete MPAS coverage of {year} ({start}..{end})")
        anchors = []
        for path in info["files"]:
            anchor = filename_time(path, info)
            if anchor is None:
                return info["files"]
            anchors.append(anchor)
        from bisect import bisect_left, bisect_right

        return info["files"][max(0, bisect_right(anchors, start) - 1) : bisect_left(anchors, end) + 1]

    step = timedelta(hours=_HOURS[info["tim_res"]])
    paths = []
    expected = start
    for path in info["files"]:
        if not path.name[len(info["prefix"]) :].startswith((str(start.year), str(end.year))):
            continue
        date = filename_time(path, info)
        if date is None or date > end:
            break
        if date < start:
            continue
        if date != expected:
            raise ValueError(f"Expected {expected:%Y-%m-%d_%H.%M.%S} for complete MPAS coverage of {year}")
        paths.append(path)
        expected += step
    if expected <= end:
        raise ValueError(f"Expected {expected:%Y-%m-%d_%H.%M.%S} for complete MPAS coverage of {year}")
    return paths


def _requested_streams(entry, variables):
    """Unbound atmospheric variables can come from either snapshot stream."""
    selected = set()
    for var in variables:
        stream = (entry.variables or {}).get(var, {}).get("stream")
        if var in WIND_FIELDS:
            if stream and stream.lower() != "history":
                raise ValueError(f"MPAS {var} must use history")
            selected.add("history")
        elif stream:
            selected.add(stream.lower())
        elif var == "Streamflow":
            selected.add("riverlake")
        elif var in FIELDS:
            selected.update(("diag", "history"))
        else:
            raise ValueError(f"No supported MPAS stream for {var} in {entry.root_dir}")
    return selected


def _fingerprint(paths, settings):
    key = sha256(repr(settings).encode())
    for path in paths:
        stat = path.stat()
        key.update(repr((str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)).encode())
    return key.hexdigest()


def prepare_entry(
    entry, project, variables, *, mode="run", force=False, warnings=None, station_vars=None, allocation_vars=()
):
    """Validate a native case. Only actual runs materialize aggregated stream files."""
    if mode not in {"quick", "deep", "run"}:
        raise ValueError(f"Unknown preparation mode {mode!r}")
    first, last = evaluation_years(project)
    root = Path(entry.root_dir).resolve()
    opts = entry.mpas
    cadence = project.tim_res
    if cadence not in {*_HOURS, "Month"}:
        raise ValueError("Native MPAS needs project.tim_res Hour, 3Hour, 6Hour, Day or Month")
    level_wind = bool(set(variables).intersection(WIND_FIELDS))
    if level_wind and "wind_level" not in opts:
        raise ValueError("MPAS model-level winds require an explicit mpas.wind_level")
    streams = discover_mpas(root, entry.streams, _requested_streams(entry, variables))
    available = _mapping(streams, level_wind=level_wind)
    grouped = defaultdict(list)
    project_zone = float(getattr(project, "timezone", None) or 0)
    source_zones: dict[str, float] = {}
    for var in variables:
        if var not in available:
            raise ValueError(f"No supported MPAS stream for {var} in {root}")
        fields = (entry.variables or {}).get(var, {})
        stream = fields.get("stream", available[var]["stream"]).lower()
        if stream not in streams or var not in _mapping({stream: streams[stream]}, level_wind=level_wind):
            raise ValueError(f"Missing operands for {var} in MPAS stream {stream}")
        expected = {**streams[stream], **available[var], "stream": stream}
        zone = float(fields.get("timezone") or 0)
        if source_zones.setdefault(stream, zone) != zone:
            raise ValueError(f"MPAS variables in stream {stream} must share a timezone")
        for key, value in fields.items():
            if key == "timezone" or (stream == "riverlake" and key == "time_position"):
                continue
            if key in {"stream", "data_groupby"} and str(value).lower() == expected[key].lower():
                continue
            if key not in expected or value != expected[key]:
                raise ValueError(f"MPAS {var}: {key}={value!r} does not match {stream} in {root}")
        layout = (station_vars or {}).get(var, "grid") if stream != "riverlake" else "river"
        if stream != "riverlake" and var in allocation_vars:
            raise ValueError(f"{var}: CaMA allocation requires a routing grid, not atmospheric cells")
        grouped[stream, layout].append(var)
    target = None
    grid_key = project.grid_res
    mesh_path = root / opts["mesh_file"]
    base = Path(project.output_dir).resolve() / ".openbench-mpas"
    wind_args = {}
    if level_wind:
        from netCDF4 import Dataset
        from openbench.util._nc_paths import open_nc_header

        with open_nc_header(Dataset, mesh_path) as nc:
            wind = WindStencil(nc, opts["wind_level"])
        wind_args["wind"] = wind

    if any(name != "riverlake" for name, _ in grouped):
        mesh = MpasMesh.from_file(mesh_path, land_only=opts["land_only"])
        if not mesh.valid.any():
            raise ValueError("No valid MPAS cells in the selected mesh")
    if any(layout in {"grid", "mixed"} for _, layout in grouped):
        if not project.grid_res:
            raise ValueError("Native MPAS grid comparisons need an explicit project.grid_res")
        method = opts.get("remap", "auto")
        if method == "auto":
            method = "conservative" if mesh.has_polygons else "nearest"
            if method == "nearest":
                note = "MPAS mesh has no polygon geometry. Using non-conservative nearest-cell sampling."
                if warnings is not None:
                    warnings.append(note)
                elif mode == "run":
                    logger.warning(note)
        if method == "conservative":
            if not mesh.has_polygons:
                raise ValueError("MPAS conservative remapping requires cell vertices and connectivity")
            if mode != "quick":
                from openbench.data.unstructured import OVERLAP_VERSION

                target = mesh.conservative_target(project.grid_res, base / "weights" if mode == "run" else None)
                grid_key = (project.grid_res, OVERLAP_VERSION)
        else:
            target = mesh.target(project.grid_res)
            if not (target[2] >= 0).any():
                raise ValueError("No valid MPAS cells for the target grid")
            if mode == "run":
                # A change in nearest-cell support can change values on the same mesh.
                grid_key = (project.grid_res, sha256(target[2]).hexdigest())
    bindings = {}
    yearly_streams = {}
    yearly_bounds: dict[str, dict[int, tuple[datetime, datetime]]] = {}
    snapshot_bounds: dict[str, dict[int, tuple[datetime, datetime]]] = {}
    pending: dict[tuple[str, int], dict[str, tuple[Path, list[str]]]] = defaultdict(dict)
    for (stream, layout), selected in grouped.items():
        native = layout == "native"
        info = streams[stream]
        river = stream == "riverlake"
        radiation = {"Surface_Net_SW_Radiation", "Surface_Downward_LW_Radiation"}.intersection(selected)
        if info["tim_res"] == "Day" and radiation:
            message = (
                f"MPAS {stream}: {', '.join(sorted(radiation))} uses fixed-time daily snapshots. "
                "These samples cannot resolve the diurnal cycle. Verify time averaging before scoring."
            )
            if warnings is not None:
                warnings.append(message)
            elif mode == "run":
                logger.warning(message)
        source = info["tim_res"]
        if cadence != "Month" and (source not in _HOURS or _HOURS[cadence] % _HOURS[source]):
            raise ValueError(f"Cannot aggregate MPAS {stream} {source} to {cadence}. Select a coarser target.")
        if source not in _HOURS and not (river and source == "Month"):
            raise ValueError(f"Unsupported MPAS cadence {info['tim_res']}")
        shift = timedelta(hours=project_zone - source_zones[stream]) if source.endswith("Hour") else timedelta(0)
        stream_bounds = {
            y: b
            for y in range(first, last + 1)
            if (b := _year_bounds(info, y, project, cadence, shift=shift)) is not None
        }
        yearly_bounds[stream] = stream_bounds
        if not river and stream not in yearly_streams:
            # Read both boundary snapshots in their native clock, aggregate in project time.
            raw_bounds = stream_bounds
            if shift:
                raw_bounds = {}
                for y in range(first, last + 1):
                    left, right = stream_bounds.get(y, (datetime(y, 1, 1), datetime(y + 1, 1, 1)))
                    raw_bounds[y] = left - shift, right - shift
                snapshot_bounds[stream] = raw_bounds
            yearly_streams[stream] = {
                y: _year_files(info, y, bounds=raw_bounds[y]) if y in raw_bounds else _year_files(info, y)
                for y in range(first, last + 1)
            }
            if mode != "deep" and level_wind and stream == "history":
                with open_nc_header(Dataset, yearly_streams[stream][first][0]) as nc:
                    wind.validate(nc)
            if mode == "deep":
                from openbench.data.mpas_monthly import validate_headers

                # All output layouts read the same snapshots and cell IDs.
                fields = [var for (name, _), group in grouped.items() if name == stream for var in group]
                extra_kw = {"bounds_by_year": raw_bounds} if raw_bounds else {}
                validate_headers(yearly_streams[stream], mesh, fields, source, **extra_kw, **wind_args)
        by_year = yearly_streams.get(stream, {})
        if river:
            flow = (entry.variables or {}).get("Streamflow", {})
            position = flow.get("time_position", info.get("time_position", "auto"))
            files = info["files"]
            if info["data_groupby"] != "Single":
                offset = len(info["prefix"])
                selected_years = {str(year) for year in range(first, last + 1)}
                if shift:
                    selected_years.add(str(first - 1 if shift > timedelta(0) else last + 1))
                files = [p for p in files if p.name[offset : offset + 4] in selected_years]
                # A small eastward shift can still leave a January end label in December.
                if position in {"auto", "end"} and (
                    not shift or timedelta(0) < shift < timedelta(hours=_HOURS[source])
                ):
                    following = next((p for p in info["files"] if p.name[offset : offset + 4] == str(last + 1)), None)
                    if following and filename_time(following, info) == datetime(last + 1, 1, 1):
                        files.append(following)
                available_years = {p.name[offset : offset + 4] for p in files}
                required_first, required_last = first, last
                if shift and stream_bounds:
                    # A short local window can lie entirely in a neighboring source year.
                    start = (stream_bounds[first][0] if first in stream_bounds else datetime(first, 1, 1)) - shift
                    end = (stream_bounds[last][1] if last in stream_bounds else datetime(last + 1, 1, 1)) - shift
                    if str(start.year) not in available_years:
                        # The first eligible tick can be filed by its January end label.
                        step = timedelta(hours=_HOURS[source])
                        start += (datetime(start.year, 1, 1) - start) % step
                        if position in {"auto", "end"}:
                            start += step
                    required_first = start.year
                    required_last = max(required_first, (end - timedelta(microseconds=1)).year)
                required = {str(year) for year in range(required_first, required_last + 1)}
                if not required.issubset(available_years):
                    raise ValueError(f"Incomplete UnitCat file coverage for {required_first}-{required_last}")
            if "Streamflow" in allocation_vars:
                from openbench.data.mpas_river import check_cama_grid

                check_cama_grid(files[0])
        if mode == "quick":
            continue
        if mode == "deep":
            if river:
                from openbench.data.mpas_river import prepare_river

                extra_kw = {"bounds_by_year": stream_bounds} if stream_bounds else {}
                prepare_river(
                    files,
                    first,
                    last,
                    None,
                    cadence,
                    source_res=source,
                    time_position=position,
                    shift=shift,
                    **extra_kw,
                )
            continue
        inputs = files if river else [mesh_path, *(p for paths in by_year.values() for p in paths)]
        bounds_key = tuple((y, b[0].isoformat(), b[1].isoformat()) for y, b in sorted(stream_bounds.items()))
        if river:
            version = ("mpas-river-v7" if stream_bounds else "mpas-river-v5" if shift else "mpas-river-v4", position)
        else:
            version = "mpas-v4" if cadence == "Month" and stream_bounds else "mpas-v3"
        key = _fingerprint(
            inputs,
            (
                (version, shift) if shift else version,
                stream,
                layout if layout in {"mixed", "native"} else False,
                cadence,
                source,
                sorted(selected),
                first,
                last,
                bounds_key,
                sorted(opts.items()),
                None if native or river else grid_key,
            ),
        )
        folder = base / key
        folder.mkdir(parents=True, exist_ok=True)
        resolution = project.grid_res
        if river:
            from openbench.data.mpas_river import prepare_river

            from netCDF4 import Dataset
            from openbench.util._nc_paths import open_nc_header

            years = [folder / f"riverlake_{year}.nc" for year in range(first, last + 1)]
            if not force and all(path.is_file() for path in years):
                with open_nc_header(Dataset, years[0]) as nc:
                    resolution = abs(float(nc["lat"][1] - nc["lat"][0]))
            else:
                extra_kw = {"bounds_by_year": stream_bounds} if stream_bounds else {}
                resolution = prepare_river(
                    files,
                    first,
                    last,
                    folder,
                    cadence,
                    source_res=source,
                    time_position=position,
                    shift=shift,
                    **extra_kw,
                )
        prefix = (layout + "_" if layout in {"native", "mixed"} else "") + stream + "_"
        for year in by_year:
            path = folder / f"{prefix}{year}.nc"
            if force or not path.is_file():
                pending[stream, year][layout] = (path, selected)
        for var in selected:
            bindings[var] = {
                "sub_dir": key,
                "prefix": prefix,
                **({"native_cells": layout} if layout in {"native", "mixed"} else {}),
                **({"timezone": project_zone} if project_zone and cadence.endswith("Hour") else {}),
                "tim_res": cadence,
                "grid_res": resolution,
                "varname": "f_discharge" if river else available[var]["varname"],
                "varunit": available[var]["varunit"],
            }

    # Read the union of uncached fields once per stream-year, with separate cache files per layout.
    for (stream, year), outputs in pending.items():
        paths = yearly_streams[stream][year]
        source = streams[stream]["tim_res"]
        fields = [var for _, names in outputs.values() for var in names]
        logger.info("MPAS %s %s: integrating %d snapshots", stream, year, len(paths))
        with ExitStack() as stack:
            writers = []
            for layout, (path, names) in outputs.items():
                writer = field_writer(
                    path,
                    year,
                    mesh,
                    None if layout == "native" else target,
                    keep_native=layout == "mixed",
                    tim_res=cadence,
                    wind_level=opts.get("wind_level"),
                )
                writers.append((stack.enter_context(writer), names))
            year_bounds = yearly_bounds.get(stream, {}).get(year)
            bounds_kw = {"bounds": year_bounds} if year_bounds is not None else {}
            if stream in snapshot_bounds:
                bounds_kw["source_bounds"] = snapshot_bounds[stream][year]
            blocks = iter_cells(
                paths,
                mesh,
                year,
                source,
                fields,
                opts["signed_udrunoff"],
                target_res=cadence,
                **bounds_kw,
                **wind_args,
            )
            for times, data in blocks:
                for append, names in writers:
                    append(times, {name: data[name] for name in names})

    if mode in {"quick", "deep"}:
        return entry
    return replace(
        entry,
        root_dir=str(base),
        # Writers label full months on the 15th and shorter periods at their
        # centre. The original case clock no longer describes these files.
        time_position="center",
        tim_res=cadence,
        grid_res=project.grid_res,
        data_groupby="Year",
        data_type="grid",
        prefix="",
        suffix="",
        variables=bindings,
        streams=None,
        mpas=None,
    )
