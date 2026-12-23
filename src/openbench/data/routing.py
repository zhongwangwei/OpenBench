"""Native routing streams and station allocation grids for scanning and evaluation."""

import re

from openbench.util.names import TODAYS_EARTH, TODAYS_EARTH_ALIASES

CAMA_MODELS = {"cama", "cama-flood", "cama_flood", "camaflood"}
COLM_INFLOW_NOTE = (
    "Verify the CoLM qresv_in definition before comparing with total inflow. "
    "Some versions add local runoff directly to storage or omit upstream reservoir releases from qresv_in."
)
ROUTING_MODELS = {"colm", "colm2024", *CAMA_MODELS}
ROUTING_PATTERN = r"(?:^|_)hist_(?:unitcat(?:_setgrid)?|cama)(?:_|$)"


# Native station allocations only. Regular grid comparisons do not need an allocation.
# Values are minimum upstream areas in km² keyed by grid spacing in arcminutes.
ALLOCATION_MIN_AREAS = {1: 100.0, 3: 150.0, 5: 350.0, 6: 500.0, 15: 3000.0}


RESERVOIR_STATION_MATCHED_ITEMS = frozenset({"dam_inflow", "dam_outflow", "dam_water_storage"})

# Evaluation items whose station references are matched to the river network.
STATION_MATCHED_ITEMS = frozenset(
    {
        *RESERVOIR_STATION_MATCHED_ITEMS,
        "streamflow",
        "discharge_for_sediment",
        "suspended_sediment_concentration",
        "suspended_sediment_load",
    }
)


def is_station_matched_item(name) -> bool:
    """Whether an evaluation item uses the built-in station matching."""
    return str(name).casefold() in STATION_MATCHED_ITEMS


def allocation_minutes(degrees: float | str) -> int:
    """Match the four-decimal grid spacing used by existing CaMA station files."""
    try:
        value = float(degrees)
    except (TypeError, ValueError):
        value = float("nan")
    for minutes in ALLOCATION_MIN_AREAS:
        if abs(value - round(minutes / 60, 4)) < 0.001:
            return minutes
    supported = ", ".join(map(str, ALLOCATION_MIN_AREAS))
    raise ValueError(f"Unsupported CaMA station matching resolution: {degrees}. Expected {supported} arcminutes.")


def allocation_variables(cfg, references):
    """A station reference can require a native allocation alongside other targets."""
    from openbench.data.simulation_inputs import reference_targets

    return reference_targets(cfg, references).allocations


def validate_station_geometry(processor, datasource, geometry):
    """A cell centre alone cannot identify a river outlet or a reservoir."""
    if geometry == "rectilinear":
        return
    if getattr(processor, "station_matching_method", None) == "cama_allocation":
        raise ValueError("CaMA allocation requires a regular geographic lattice")
    if datasource == "sim" and is_station_matched_item(getattr(processor, "item", None)):
        raise ValueError("Routing stations require native outlet assignments, not nearest cell centres")


def validate_allocation_axes(lat, lon, source, resolution=None):
    """Check the native global lattice before using a CaMA station allocation."""
    import numpy as np

    lat, lon = (np.asarray(np.ma.asarray(a, dtype=float).filled(np.nan)) for a in (lat, lon))
    if any(a.ndim != 1 or a.size < 2 or not np.isfinite(a).all() for a in (lat, lon)):
        raise ValueError(f"CaMA allocation requires two finite 1-D grid axes in {source}")
    if np.max(np.abs(lat)) > 90 or np.ptp(lon) >= 360:
        raise ValueError(f"CaMA allocation requires valid latitudes and unique longitudes in {source}")
    minutes = allocation_minutes(abs(lat[1] - lat[0]) if resolution is None else resolution)
    step = minutes / 60
    for name, axis, offset in (("latitude", lat, 90), ("longitude", lon, 180)):
        indices = (axis + offset) / step - 0.5
        direction = 1 if axis[-1] > axis[0] else -1
        regular = np.allclose(np.diff(indices), direction, atol=0.002, rtol=0)
        delta = np.abs(indices - np.rint(indices))
        if not regular or np.any(delta > 0.002):
            message = f"Cell centers do not match the CaMA {minutes:02d}min grid in {source} ({name})"
            if regular and np.allclose(delta, 0.5, atol=0.002, rtol=0):
                message += f": offset by half a cell ({step / 2:g}°). Verify the native grid and outlet mapping."
            raise ValueError(message)


def validate_allocation_product(product_id, source):
    """Identical GLB025 cell centres can represent different river reaches."""
    from pathlib import Path

    from openbench.data.coordinates import te_grid_step

    if te_grid_step(product_id) == 0.25 or te_grid_step(Path(str(source)).name) == 0.25:
        raise ValueError(
            f"TE-Global GLB025 in {source} cannot use generic CaMA allocation. "
            "Set station_mapping.file to verified TE outlets (reference,ID,outlet_lon,outlet_lat)."
        )


def validate_allocation_grid(variables, dims, source, resolution):
    """Use the selected field's dimensions, even if the file contains other grids."""
    from openbench.data.coordinates import find_lat_name, find_lon_name

    lat, lon = find_lat_name(dims), find_lon_name(dims)
    if any(not key or key not in variables or variables[key].ndim != 1 for key in (lat, lon)):
        raise ValueError(f"CaMA allocation requires a regular latitude/longitude grid in {source}")
    y, x = variables[lat][:], variables[lon][:]
    validate_allocation_axes(y, x, source, resolution)


def allocation_label(spacing) -> str:
    """Annotate known native grids without requiring a station match during preview."""
    try:
        minutes = allocation_minutes(str(spacing).removesuffix("°"))
    except ValueError:
        return ""
    return f" · {minutes}′"


def simulation_model_name(name: str) -> str:
    """Normalize simulation names while retaining the distinct legacy CaMaFlood profile."""
    if name.casefold() in TODAYS_EARTH_ALIASES or name.casefold() == TODAYS_EARTH.casefold():
        return TODAYS_EARTH
    if name.casefold() in {"colm", "colm2024"}:
        return "CoLM"
    return "CaMa-Flood" if name.casefold() in {"cama", "cama-flood", "cama_flood"} else name


def is_routing_prefix(prefix: str | None) -> bool:
    return bool(re.search(ROUTING_PATTERN, prefix or "", re.IGNORECASE))


def is_colm_history(name: str) -> bool:
    return bool(re.search(r"(?:^|_)hist(?:_|$)", name, re.IGNORECASE))


def routing_variable(model, mapping) -> bool:
    key = str(model).casefold()
    if mapping is None or key not in ROUTING_MODELS:
        return False
    if key in CAMA_MODELS:
        return getattr(mapping, "varname", None) != "f_rnof"
    return any(tag in ("_cama_", "_unitcat_") for tag in getattr(mapping, "prefix_fallback", None) or ())


def routing_label(spacing: str | None, prefix: str = "") -> str:
    source = " · CoLM-CaMa-Flood" if "hist_cama_" in prefix.lower() else ""
    return f"River & Lake Routing (native grid {spacing or 'auto'}){source}"


def colm_routing_preview(metadata, prefix, overrides):
    """Use the same per-variable layout as the exported simulation, without opening files."""
    if metadata.get("mpas") or metadata.get("data_type") == "stn":
        return []
    layouts = {}
    if is_routing_prefix(prefix):
        layouts[prefix] = metadata
    for fields in (overrides or {}).values():
        if isinstance(fields, dict) and is_routing_prefix(fields.get("prefix")):
            layouts[fields["prefix"]] = {**metadata, **fields}
    lines = []
    if "ambiguous_routing" in (metadata.get("unresolved") or ()):
        lines.append("Multiple River & Lake Routing sources. Choose a source for this case.")
    for name, layout in layouts.items():
        spacing = layout.get("grid_res")
        label = routing_label(f"{spacing:g}°" if isinstance(spacing, (float, int)) else None, name)
        label += allocation_label(spacing)
        lines.append(
            f"{label}: time={layout.get('tim_res') or '?'} groupby={layout.get('data_groupby') or '?'} ({name}*)"
        )
    return lines


def legacy_routing_layout(directory, prefix):
    """Recover the native layout for an older case-wide CoLM history prefix."""
    from pathlib import Path
    from openbench.data.sim_scanner import (
        _infer_file_grouping_for_files,
        _quick_header,
        _stream_files,
    )

    if not directory or (prefix and not is_colm_history(prefix)):
        return {}
    root = Path(directory)
    if not root.is_dir():
        return {}
    groups = _stream_files(root)
    histories = [key for key in groups if key[0].startswith(prefix) and is_colm_history(key[0])]
    if not histories and not is_colm_history(prefix):
        return {}
    native = [key for key in histories if is_routing_prefix(key[0])]
    cases = {re.split(r"(?:^|_)hist(?:_|$)", name, maxsplit=1, flags=re.IGNORECASE)[0] for name, _ in histories}
    if len(native) == 1 and len(cases) == 1:
        name, suffix = native[0]
        files = groups[native[0]]
        header = _quick_header(files[0], sample_spacing=True)
        layout = {"prefix": name, "suffix": suffix, "data_groupby": _infer_file_grouping_for_files(files)[0]}
        if spacing := header.get("detected_grid_res"):
            layout["grid_res"] = spacing
        if cadence := header.get("sampled_tim_res"):
            layout["tim_res"] = cadence
        return layout
    # Never guess between multiple experiments, or fill a missing year from land.
    return {
        "prefix": (prefix or "hist_").rstrip("_") + "_unitcat_",
        "routing_error": "Expected one dedicated River & Lake Routing stream. Set the hist_unitcat, hist_unitcat_setgrid "
        "or hist_cama prefix for this variable. Main history may contain interpolated values.",
    }
