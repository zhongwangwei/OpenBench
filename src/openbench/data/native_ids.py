"""Explicit station to native river reach IDs, lake IDs or exact outlet cells. Array positions are file-local."""

import csv

import numpy as np

from openbench.data.coordinates import native_field_dims
from openbench.util.names import get_xarray_key_case_insensitive


def read_mapping(spec, references):
    path = spec["file"]
    id_var = spec.get("id_var")
    columns = ("reference", "ID", "native_id") if id_var else ("reference", "ID", "outlet_lon", "outlet_lat")
    by_reference: dict[str, dict[str, str]] = {name: {} for name in references}
    if not by_reference:
        raise ValueError("station_mapping needs at least one resolved station reference")
    if str(path).lower().endswith(".nc"):
        if id_var != "feature_id" or len(by_reference) != 1:
            raise ValueError(f"{path}: RouteLink requires id_var feature_id and one station reference")
        return {"id_var": id_var, "by_reference": {next(iter(by_reference)): _route_links(path)}}
    try:
        with open(path, encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream, strict=True)
            if sorted(rows.fieldnames or []) != sorted(columns):
                raise ValueError(f"{path}: expected CSV columns {','.join(columns)}")
            for row in rows:
                if None in row or not all(v and v.strip() for v in row.values()):
                    raise ValueError(f"{path}:{rows.line_num}: invalid or missing station mapping")
                name, site = row["reference"].strip(), row["ID"].strip()
                if name not in by_reference:
                    continue
                if site in by_reference[name]:
                    raise ValueError(f"{path}:{rows.line_num}: duplicate station {name}/{site}")
                if id_var:
                    target = row["native_id"].strip()
                else:
                    try:
                        lon, lat = float(row["outlet_lon"]), float(row["outlet_lat"])
                        if not (-180 <= lon <= 360 and -90 <= lat <= 90):
                            raise ValueError
                    except ValueError as exc:
                        raise ValueError(f"{path}:{rows.line_num}: invalid outlet coordinates") from exc
                    target = f"{lon},{lat}"
                by_reference[name][site] = target
    except (OSError, csv.Error) as exc:
        raise ValueError(f"Cannot read station_mapping {path}: {exc}") from exc
    for name, ids in by_reference.items():
        if not ids:
            raise ValueError(f"{path}: missing station_mapping for {name}")
    return {"id_var": id_var, "by_reference": by_reference}


def _labels(values, id_var):
    if np.ma.is_masked(values):
        raise ValueError(f"Missing values in {id_var}")
    if values.dtype.kind == "f":
        if not (
            np.isfinite(values) & (values == np.trunc(values)) & (abs(values) < 2 ** (np.finfo(values.dtype).nmant + 1))
        ).all():
            raise ValueError(f"Expected exact integer IDs in {id_var}")
        values = values.astype(np.int64)
    return np.char.strip(np.asarray(values).astype(str))


def _native_positions(variables, field_dims, id_var, targets=None):
    if id_var not in variables or len(field_dims) != 2 or "time" not in field_dims:
        raise ValueError(f"Expected {id_var} and a time series on one native ID axis")
    axis = next(d for d in field_dims if d != "time")
    ids = variables[id_var]
    if (getattr(ids, "dims", None) or getattr(ids, "dimensions", ())) != (axis,):
        raise ValueError(f"{id_var} must be one-dimensional on {axis}")
    values = np.asanyarray(ids[:])
    # Search a verified sorted integer axis without building a string dictionary
    # for every reach in every hourly file. Reordered axes still use exact labels.
    if targets is not None and values.dtype.kind in "iu" and not np.ma.is_masked(values):
        data = np.asarray(values)
        if (data[1:] > data[:-1]).all():
            try:
                keys = np.asarray(targets, dtype=data.dtype)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"{id_var}: missing native ID ({exc})") from exc
            return axis, {
                label: int(i)
                for label, i in zip(targets, data.searchsorted(keys), strict=True)
                if i < len(data) and str(data[i]) == label
            }
    labels = _labels(values, id_var)
    positions = {label: i for i, label in enumerate(labels)}
    if len(positions) != len(labels) or "" in positions:
        raise ValueError(f"Blank or duplicate native ID in {id_var}")
    return axis, positions


def target_indices(variables, field_dims, id_var, targets):
    """Check only the ID axis and its validity mask, in both preflight and execution."""
    axis, positions = _native_positions(variables, field_dims, id_var, targets)
    try:
        indices = [positions[target] for target in targets]
    except KeyError as exc:
        raise ValueError(f"{id_var}: missing native ID {exc.args[0]}") from exc
    valid = variables.get("valid")
    if valid is not None and (getattr(valid, "dims", None) or getattr(valid, "dimensions", ())) == (axis,):
        mask = np.ma.asarray(valid[:])[indices]
        if np.ma.is_masked(mask) or not (mask == 1).all():
            raise ValueError(f"{id_var}: invalid mapped target in valid mask")
    return axis, indices


def _route_links(path):
    """WRF-Hydro RouteLink uses blank-padded gauge strings and unordered link IDs."""
    import xarray as xr

    from openbench.util._nc_paths import open_nc_dataset

    try:
        with open_nc_dataset(xr.open_dataset, path, decode_times=False) as ds:
            link, gages = ds.get("link"), ds.get("gages")
            if link is None or gages is None or link.ndim != 1 or link.dims != gages.dims:
                raise ValueError(f"{path}: expected RouteLink link and gages on one reach axis")
            if gages.dtype.kind not in "OSU":
                raise ValueError(f"{path}: expected text station IDs in RouteLink gages")
            links = link.values
            if links.dtype.kind not in "iuf" or not np.isfinite(links).all() or np.unique(links).size != links.size:
                raise ValueError(f"{path}: missing, nonnumeric or duplicate RouteLink link ID")
            sites = np.char.strip(gages.fillna("").values.astype(str))
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Cannot read RouteLink {path}: {exc}") from exc
    keep = sites != ""
    if not keep.any():
        raise ValueError(f"{path}: no mapped RouteLink gages")
    pairs = dict(zip(sites[keep].tolist(), _labels(links[keep], "link").tolist(), strict=True))
    if len(pairs) != keep.sum():
        raise ValueError(f"{path}: duplicate station in RouteLink gages")
    return pairs


def _reference_pairs(ds, path, matching, key, positions, item):
    from openbench.data.station_matcher import _unique_station_ids, station_id_field

    station = ds[station_id_field(ds, matching.station_id_var, path, item.casefold() == "streamflow")]
    if station.ndim != 1 or bool(station.isnull().any()):
        raise ValueError(f"{path}: expected one-dimensional station IDs without missing values")
    source = get_xarray_key_case_insensitive(ds, "data_source_name")
    if source and ds[source].dims != station.dims:
        raise ValueError(f"{path}: data_source_name must use the station dimension")
    sites = _unique_station_ids(station.values, ds[source].values if source else None, require_stable=True)
    if any(not site.strip() for site in sites):
        raise ValueError(f"{path}: blank station ID")
    if key is None:
        # RouteLink indexes gauges directly, without a second identifier in the observations.
        pairs = {site: positions[site] for site in sites if site in positions}
        if not pairs:
            raise ValueError(f"{path}: no shared station IDs with RouteLink gages")
        return pairs, len(sites)
    if key not in ds or ds[key].dims != station.dims:
        raise ValueError(f"{path}: expected {key} on the station dimension")
    keep = ds[key].notnull().values
    if key.casefold() == "resops_grand_id":
        status = "resops_grand_match_status"
        if status not in ds or ds[status].dims != station.dims:
            raise ValueError(f"{path}: expected {status} on the station dimension")
        keep &= ds[status].values.astype(str) == "matched"
    labels = _labels(ds[key].values[keep], key)
    if len(set(labels)) != len(labels) or "" in labels:
        raise ValueError(f"{path}: blank or duplicate ID in {key}")
    pairs = {
        site: str(label)
        for site, label in zip(np.asarray(sites)[keep].tolist(), labels, strict=True)
        if label in positions
    }
    if not pairs:
        raise ValueError(f"{path}: no shared native IDs for {key}")
    return pairs, len(sites)


def read_reference_pairs(source, directory, matching, key, positions, item, info, id_var):
    import xarray as xr

    from openbench.data.station_matcher import resolve_station_dataset
    from openbench.util._nc_paths import open_nc_dataset
    from openbench.util.exceptions import DataProcessingError

    path = resolve_station_dataset(directory, matching.dataset_file)
    if path is None:
        raise ValueError(f"{source}: cannot find {matching.dataset_file} in {directory}")
    try:
        with open_nc_dataset(xr.open_dataset, path, decode_times=False) as ds:
            pairs, total = _reference_pairs(ds, path, matching, key, positions, item)
    except (OSError, RuntimeError, DataProcessingError) as exc:
        raise ValueError(f"{source}: cannot read {path}: {exc}") from exc
    if info is not None:
        label = f"{key} to {id_var}" if key else "RouteLink gages to link"
        info.append(f"{item} / {source}: {len(pairs)}/{total} station IDs matched ({label})")
    return pairs


def match_netcdf_ids(layout, years, item, sources, info):
    """Join once on the first selected ID axis. Each file independently validates and locates those IDs."""
    import xarray as xr

    from openbench.data.file_lookup import select_data_files
    from openbench.util._nc_paths import open_nc_dataset
    from openbench.util.exceptions import DataProcessingError

    spec = layout["inline_vars"]["station_mapping"]
    id_var, ref_key = spec["id_var"], spec["reference_id_var"]
    field = layout["inline_vars"]["varname"]
    grouping = layout["data_groupby"]
    if not years:
        raise ValueError(f"{item}: no years available for station_mapping")
    year = None if grouping.casefold() == "single" else min(years)
    files, _ = select_data_files(
        layout["dir"],
        layout["prefix"],
        layout["suffix"] or "",
        year,
        prefix_fallback=layout["prefix_fallback"],
        data_groupby=grouping,
        stream=layout.get("stream"),
        candidate_varnames=[field],
    )
    if not files:
        raise ValueError(f"{item}: no simulation file for station_mapping in {layout['dir']}")
    by_reference = {}
    try:
        with open_nc_dataset(xr.open_dataset, files[0], decode_times=False) as ds:
            name = get_xarray_key_case_insensitive(ds, field)
            if not name:
                raise ValueError(f"{files[0]}: missing mapped field {field}")
            _, positions = _native_positions(ds.variables, native_field_dims(ds.variables, name), id_var)
        for source, (directory, matching) in sources.items():
            by_reference[source] = read_reference_pairs(
                source, directory, matching, ref_key, positions, item, info, id_var
            )
    except (OSError, RuntimeError, DataProcessingError) as exc:
        raise ValueError(f"{item}: cannot read station_mapping: {exc}") from exc
    return {"id_var": id_var, "by_reference": by_reference}


def outlet_indices(dataset, field, labels):
    """Resolve paired centres from the header only, in either axis order."""
    from openbench.data.coordinates import cell_degrees, horizontal_pair, te_center_offset

    variables = dataset.variables
    var = variables[field]
    dims = var.dims if hasattr(var, "dims") else var.dimensions
    lat, lon = horizontal_pair(dims) or (None, None)
    if (
        "time" not in dims
        or not lat
        or not lon
        or any(d not in ("time", lat, lon) and n != 1 for d, n in zip(dims, var.shape, strict=True))
    ):
        raise ValueError("Expected a time series on a rectilinear outlet grid")
    axes = {}
    for key, direction in ((lat, "north"), (lon, "east")):
        axis = variables.get(key)
        if axis is None or (getattr(axis, "dims", None) or getattr(axis, "dimensions", ())) != (key,):
            raise ValueError(f"Expected a one-dimensional outlet axis {key}")
        units = axis.attrs.get("units", "") if hasattr(axis, "attrs") else getattr(axis, "units", "")
        axes[key] = cell_degrees(key, np.ma.asarray(axis[:], dtype=float).filled(np.nan), units, direction)
    attrs = dataset.attrs if hasattr(dataset, "attrs") else dataset.__dict__
    offset = te_center_offset(attrs.get("id"), attrs.get("grid_interval"), axes[lat], axes[lon])
    x, y = np.array([label.split(",") for label in labels], dtype=float).T
    indices = {}
    for key, targets in ((lat, y), (lon, x)):
        values = axes[key] + offset
        if not np.isfinite(values).all() or np.any(abs(values) > (90 if key == lat else 360)):
            raise ValueError(f"Invalid outlet axis {key}")
        if key == lon:
            values, targets = values % 360, targets % 360
        # Allow rounding of decimal coordinates, never a nearest-cell fallback.
        order = values.argsort()
        ordered = values[order]
        if key == lon:
            ordered = np.concatenate([ordered - 360.0, ordered, ordered + 360.0])
            order = np.concatenate([order, order, order])
        left = ordered.searchsorted(targets - 1e-6)
        right = ordered.searchsorted(targets + 1e-6, side="right")
        if np.any(right - left != 1):
            bad = labels[np.flatnonzero(right - left != 1)[0]]
            raise ValueError(f"Expected exactly one outlet cell centre for {bad} on {key}")
        indices[key] = order[left]
    return indices


def select_targets(ds, name, mapping):
    """Normalize each file before combining it with any other storage order."""
    field = get_xarray_key_case_insensitive(ds, name)
    if field is None:
        raise ValueError(f"Missing mapped variable {name}")
    from openbench.data.field_metadata import FieldMetadata

    labels = sorted(set(mapping["ids"].values()))
    aux = (FieldMetadata(ds).bounds_name, "history_window_end_minutes", "history_window_seconds")
    subset = ds[[field, *(k for k in aux if k in ds)]]
    if mapping["id_var"] is None:
        import xarray as xr

        pairs = outlet_indices(ds, field, labels)
        indexers = {key: xr.Variable("_ob_target", values) for key, values in pairs.items()}
        other = [dim for dim in ds[field].dims if dim != "time" and dim not in pairs]
        subset = subset.squeeze(dim=other, drop=True).isel(indexers).drop_vars(list(pairs))
        return subset.assign_coords(_ob_target=labels)
    axis, indices = target_indices(ds.variables, native_field_dims(ds.variables, field), mapping["id_var"], labels)
    # Discard auxiliary spatial coordinates, which may vary with storage order.
    subset = subset.drop_vars([n for n, v in subset.coords.items() if axis in v.dims])
    subset = subset.isel({axis: indices}).rename_dims({axis: "_ob_target"})
    if "time" not in subset[field].dims:
        # Subset first. Expanding the full vector can materialize millions of reaches.
        subset[field] = subset[field].expand_dims(time=ds.time)
    return subset.assign_coords(_ob_target=labels)


def save_targets(processor, ds):
    from openbench.util.netcdf import batch_directory_sync

    ids = processor.native_station_ids["ids"]
    positions = ds.indexes["_ob_target"]
    if not positions.is_unique:
        raise ValueError("Duplicate native targets after combining files")
    size = max(1, 2**25 // (8 * max(1, ds.sizes["time"])))
    batches: dict[int, list] = {}
    for i, site in enumerate(processor.station_list["ID"]):
        label = ids[str(site).strip()]
        index = positions.get_loc(label)
        batches.setdefault(index // size, []).append((i, index, label))
    with batch_directory_sync():
        for block, stations in batches.items():
            start = block * size
            batch = ds.isel(_ob_target=slice(start, start + size)).load(scheduler="synchronous")
            for i, index, label in stations:
                point = batch.isel(_ob_target=index - start, drop=True)
                if processor.native_station_ids["id_var"] is None:
                    lon, lat = map(float, label.split(","))
                    point = point.assign_attrs(outlet_lon=lon, outlet_lat=lat)
                else:
                    point = point.assign_attrs(native_id=label)
                processor._save_station_point(point, processor.station_list.iloc[i], "sim")
