"""Variable selection and data-file lookup helpers for dataset processing."""

from __future__ import annotations

from copy import copy
from functools import partial
import glob
import logging
import os
import sys
from typing import Callable, Iterable, List, TypedDict

import xarray as xr

from openbench.data._processing_utils import regional_grid, regional_grid_masks
from openbench.data.time_utils import decode_nonstandard_time
from openbench.data.file_lookup import compute_input_files, filter_files_by_date_range, select_data_files
from openbench.util.converttype import Convert_Type
from openbench.util.names import get_mapping_key_case_insensitive, get_xarray_key_case_insensitive
from openbench.data.compute import (
    ComputeError,
    MissingComputeVariable,
    compute_dependency_names,
    compute_inputs_known,
    compute_required_inputs,
    ComputeIntegrityError,
)

from openbench.util._nc_paths import NETCDF_IO_LOCK, open_nc_dataset, open_nc_mfdataset

try:
    from openbench.util.dataset_loader import (
        cached_glob,
        open_dataset as open_dataset_chunked,
        open_mfdataset as open_mfdataset_chunked,
    )
except ImportError:  # pragma: no cover - mirrors processing.py fallback
    cached_glob = lambda pattern, **kwargs: sorted(glob.glob(pattern))
    open_dataset_chunked = partial(open_nc_dataset, xr.open_dataset)
    open_mfdataset_chunked = partial(open_nc_mfdataset, xr.open_mfdataset)


def _processing_attr(name, fallback):
    processing = sys.modules.get("openbench.data.processing")
    return getattr(processing, name, fallback) if processing is not None else fallback


def _xr():
    return _processing_attr("xr", xr)


def _convert_type():
    return _processing_attr("Convert_Type", Convert_Type)


def _can_skip_spatial_chunks(processor, field, chunks):
    """Test the remapping halo against the selected field's stored tiles."""
    import numpy as np

    if not field.encoding.get("chunksizes") or not {"lat", "lon"} <= set(field.dims):
        return False

    lat, lon = (field[axis].values.astype("float32", copy=False) for axis in ("lat", "lon"))
    if lon.size and lon.max() > 180:
        lon = (lon + 180) % 360 - 180
    masks = regional_grid_masks(processor, lat, lon)
    for axis, inside in zip(("lat", "lon"), masks, strict=True):
        width = chunks.get(axis, inside.size)
        if width < inside.size and not np.logical_or.reduceat(inside, np.arange(0, inside.size, width)).all():
            return True
    return False


def _open_monthly_field(path, *, field, **options):
    """Decode just a direct rectilinear field and its clock in wide history files."""
    from openbench.data.wrf import is_wrf_grid

    store = xr.backends.NetCDF4DataStore.open(path, lock=NETCDF_IO_LOCK)
    try:
        nc = store.ds
        variables = nc.variables
        axes = ("time", "lat", "lon")
        # Unknown coordinates and layouts need the full dataset for discovery.
        if (
            field not in variables
            or variables[field].dimensions != axes
            or not all(k in variables and variables[k].dimensions == (k,) for k in axes)
            or is_wrf_grid(nc)
            or "coordinates" in nc.ncattrs()
            or any("coordinates" in variables[k].ncattrs() for k in (*axes, field))
        ):
            ds = xr.open_dataset(store, **options)
            ds.encoding.setdefault("source", str(path))
            return ds
        names = [field, *axes, "time_bnds", "time_bounds", "history_window_end_minutes", "history_window_seconds"]
        bound = getattr(variables["time"], "bounds", None)
        if bound:
            names.append(bound)
        raw = xr.Dataset(
            {k: store.open_store_variable(k, variables[k]) for k in dict.fromkeys(names) if k in variables},
            attrs=store.get_attrs(),
        )
        options.pop("cache", None)  # Only open_dataset accepts the backend cache option.
        ds = xr.decode_cf(raw, **options)
        ds.encoding["source"] = str(path)
        ds.set_close(store.close)
        return ds
    except BaseException:
        store.close()
        raise


class _FieldOptions(TypedDict, total=False):
    decode_timedelta: bool
    decode_times: bool
    cache: bool
    group: str
    engine: str
    backend_kwargs: dict[str, object]


def open_field_dataset(
    path,
    *,
    cama_format=None,
    cama_allow_partial=False,
    native_points=None,
    group=None,
    chunked=False,
    force_chunking=False,
    cache=None,
    required=None,
    alternatives=(),
    years=None,
    item=None,
    native_selection=None,
    monthly_field=None,
    mesh_file=None,
    expand_vars: Iterable[str] | None = None,
    filter_by_keys: dict | None = None,
    drop_scalar_number: bool = True,
):
    """Open one file or a coordinate-combined NetCDF list, preserving auxiliary coordinates. The caller owns the handle."""
    if cama_format:
        from openbench.data.cama import open_native

        if group is not None or cama_format not in ("bin", "nc") or not str(path).endswith(f".{cama_format}"):
            raise ValueError(f"Expected one native CaMa-Flood {cama_format} file, got {path}")
        if native_selection is not None:
            raise ValueError("CaMa-Flood station sampling requires paired grid indices")
        return open_native(path, points=native_points, allow_partial=cama_allow_partial)
    if native_points is not None:
        raise ValueError("CaMa-Flood station sampling requires a native format")

    options: _FieldOptions = {"decode_timedelta": False}
    if cache is not None:
        options["cache"] = cache
    if group is not None:
        options["group"] = group
    coverage = None
    opener: Callable
    if isinstance(path, list):
        from openbench.data.coordinates import with_cell_coordinates
        from openbench.data.time_coverage import ComputeTimeCoverage
        from openbench.data.wrf import is_wrf_grid, normalize_clock, with_mass_coordinates

        def open_collection(paths, **kwargs):
            nonlocal coverage
            # A failed decode may already have seen some files. Start each pass fresh.
            coverage = ComputeTimeCoverage(required, years) if required or alternatives else None
            layouts: set[tuple[str, ...]] = set()

            def preprocess(dataset):
                from openbench.data.coordinates import normalize_ecmwf_cds_coords

                dataset = normalize_ecmwf_cds_coords(dataset, drop_scalar_number=drop_scalar_number)
                # Annual files can repeat identical numeric offsets with different origins.
                # Decode while the individual source filename and time units still exist.
                if kwargs.get("decode_times") is False and "time" in dataset.coords:
                    calendar = str(dataset.time.attrs.get("calendar", "standard")).strip().lower()
                    if calendar in {"standard", "gregorian", "proleptic_gregorian"}:
                        dataset = decode_nonstandard_time(dataset, source_path=dataset.encoding.get("source"))
                if is_wrf_grid(dataset):
                    dataset = with_mass_coordinates(normalize_clock(dataset))
                else:
                    from openbench.data.colm_unstructured import expand_elmindex_to_wrf_grid, is_elmindex_dataset

                    if is_elmindex_dataset(dataset):
                        if not mesh_file:
                            raise ValueError(
                                "Unstructured CoLM (element/elmindex) data requires simulation.<label>.mesh_file "
                                "pointing to the coupled CWRF wrfout file"
                            )
                        dataset = expand_elmindex_to_wrf_grid(dataset, mesh_file, variables=expand_vars)
                if native_selection:
                    dataset = native_selection(dataset)
                dataset = with_cell_coordinates(dataset, layouts=layouts)
                if alternatives:
                    # Only compare shards supplying alternative physical fields.
                    # A static mesh or an unrelated diagnostic can have its own axis.
                    fields = {
                        name
                        for name, field in dataset.data_vars.items()
                        if name.casefold() in alternatives and "time" in field.dims
                    }
                    if fields:
                        coverage.add(fields, fields, dataset.indexes.get("time"))
                    return dataset
                return coverage.observe(dataset) if coverage else dataset

            # Expose changed cell coordinates to the fixed-grid checks after combining time slices.
            kwargs.update(join="outer", coords="different", compat="no_conflicts")
            return open_mfdataset_chunked(paths, combine="by_coords", preprocess=preprocess, **kwargs)

        opener = open_collection
    elif monthly_field is not None:
        opener = partial(open_nc_dataset, _open_monthly_field, field=monthly_field)
    elif not chunked:
        opener = partial(open_nc_dataset, _xr().open_dataset)
    elif force_chunking:
        # Each shard is read separately. Let xarray plan bounded chunks from
        # the same open handle, avoiding a second metadata open per file.
        opener = partial(open_nc_dataset, _xr().open_dataset, chunks="auto")
    else:
        opener = open_dataset_chunked
    from openbench.data.coordinates import is_grib_name

    is_grib = any(is_grib_name(p) for p in path) if isinstance(path, list) else is_grib_name(path)
    if is_grib:
        try:
            import cfgrib  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Reading GRIB/GRIB2 files requires optional dependencies: pip install 'colm-openbench[grib]'"
            ) from exc
        options["engine"] = "cfgrib"
        if filter_by_keys:
            options["backend_kwargs"] = {"filter_by_keys": dict(filter_by_keys)}
        if not isinstance(path, list):
            opener = partial(open_nc_dataset, _xr().open_dataset)
    try:
        dataset = opener(path, **options)
    except (ValueError, OSError):
        options["decode_times"] = False
        dataset = opener(path, **options)
    try:
        from openbench.data.coordinates import normalize_ecmwf_cds_coords

        dataset = normalize_ecmwf_cds_coords(dataset, drop_scalar_number=drop_scalar_number)
        if options.get("decode_times") is False:
            source = path[0] if isinstance(path, list) and path else path
            dataset = decode_nonstandard_time(dataset, source_path=str(source))
        if not isinstance(path, list):
            from openbench.data.colm_unstructured import expand_elmindex_to_wrf_grid, is_elmindex_dataset

            if is_elmindex_dataset(dataset):
                if not mesh_file:
                    raise ValueError(
                        "Unstructured CoLM (element/elmindex) data requires simulation.<label>.mesh_file "
                        "pointing to the coupled CWRF wrfout file"
                    )
                dataset = expand_elmindex_to_wrf_grid(dataset, mesh_file, variables=expand_vars)
        if native_selection and not isinstance(path, list):
            selected = native_selection(dataset)
            if selected is not dataset:
                selected.set_close(dataset.close)
                dataset = selected
        if alternatives and coverage and len(coverage.fields) > 1:
            # Independent fields aligned by xarray may have acquired synthetic
            # NaNs. Never evaluate one as if it covered the entire time axis.
            for name in alternatives.values():
                actual = get_xarray_key_case_insensitive(dataset, name)
                if actual in coverage.fields:
                    coverage.required = {actual}
                    break
        if coverage and (issue := coverage.mismatch()):
            window = f" ({years[0]}–{years[-1]})" if years else ""
            raise ComputeIntegrityError(f"{item or 'compute'}{window}: {issue}")
        return dataset
    except Exception:
        dataset.close()
        raise


def _in_declared_unit(data, unit, declared, item):
    """Normalize a native fallback before concatenating it with primary fields."""
    from openbench.data.unit import UnitProcessing

    source = UnitProcessing.lookup_key(unit, item)
    target = UnitProcessing.lookup_key(declared, item)
    if not source or not target or source == target:
        return data
    base = UnitProcessing.base_unit(source)
    if not base or base != UnitProcessing.base_unit(target):
        raise ValueError(f"{item}: cannot combine {unit!r} and {declared!r} without an explicit conversion")
    converted, _ = UnitProcessing.convert_unit(data, source)
    if target != base:
        # Unit table conversions are affine. Preserve per-step calendar factors
        # when inverting the declared scale, without allocating a full grid.
        zero = xr.zeros_like(data.time, dtype=float) if "time" in data.dims else 0.0
        offset, _ = UnitProcessing.convert_unit(zero, target)
        one, _ = UnitProcessing.convert_unit(zero + 1, target)
        converted = (converted - offset) / (one - offset)
    return converted.rename(data.name).assign_attrs({**data.attrs, "units": declared})


class SelectionMixin:
    """Variable extraction plus prefix/fallback file discovery."""

    # Supplied by the assembled dataset processor.
    apply_custom_filter: Callable
    item: str
    sim_grid_res: float | None

    def _fallback_field(self, ds, datasource, requested):
        """Return the selected field, its expression and resulting unit for this file."""
        from openbench.data.registry.manager import get_registry

        source = getattr(self, f"{datasource}_source", "")
        unit = getattr(self, f"{datasource}_varunit", "")
        item = getattr(self, "item", "")
        profile = get_registry().get_model(getattr(self, f"{source}_model", source))
        key = get_mapping_key_case_insensitive(profile.variables, item) if profile else None
        mapping = profile.variables[key] if key else None
        candidates = list(getattr(self, f"{source}_fallbacks", None) or [])
        if mapping:
            fallbacks = mapping.fallbacks or []
            # The adapter may have selected a fallback from the first header.
            # A later file can contain only the original primary field.
            if isinstance(mapping.varname, str) and any(
                fb.varname.casefold() == requested.casefold() for fb in fallbacks
            ):
                candidates.insert(0, {"varname": mapping.varname, "varunit": mapping.varunit})
            candidates.extend(fallbacks)
        for candidate in candidates:
            fb = candidate if isinstance(candidate, dict) else candidate.to_dict()
            name = fb.get("varname")
            actual = get_xarray_key_case_insensitive(ds, name) if name else None
            if actual is not None:
                expression = fb.get("convert")
                native = fb.get("varunit")
                return actual, expression, (unit or native) if expression else (native or unit)
        # A standard item already represents the derived quantity.
        standard = get_xarray_key_case_insensitive(ds, item) if item else None
        if standard is not None:
            return standard, None, unit
        raise KeyError(f"Variable '{requested}' not in dataset. Available: {list(ds.variables)}")

    def _direct_monthly_field(self, datasource, varname):
        from openbench.data.custom import has_variable_filter
        from openbench.data._processing_transforms import ProcessingTransformMixin

        store = getattr(xr.backends, "NetCDF4DataStore", None)
        source = getattr(self, f"{datasource}_source", "")
        model = getattr(self, f"{source}_model", source)
        if (
            len(varname) != 1
            or not isinstance(model, str)
            or not hasattr(store, "open_store_variable")
            or not hasattr(store, "open")
            or getattr(self.apply_custom_filter, "__func__", None) is not ProcessingTransformMixin.apply_custom_filter
            or getattr(self, f"_fb_convert_{datasource}", None)
            or self._compute_expressions_for_file_lookup(datasource)
            or has_variable_filter(model)
        ):
            return None
        return varname[0]

    def _elmindex_expand_vars(self, varname: List[str], datasource: str) -> set[str] | None:
        """Return all variable names needed when expanding an unstructured CoLM file."""
        from openbench.data._processing_transforms import ProcessingTransformMixin
        from openbench.data.custom import has_variable_filter
        from openbench.data.registry.manager import get_registry

        source = getattr(self, f"{datasource}_source", "")
        model = getattr(self, f"{source}_model", source)
        if getattr(self.apply_custom_filter, "__func__", None) is not ProcessingTransformMixin.apply_custom_filter:
            return None
        if isinstance(model, str) and has_variable_filter(model):
            return None

        needed: set[str] = set()
        for name in varname or []:
            if name:
                needed.add(str(name))
        item = getattr(self, "item", "")
        if item:
            needed.add(str(item))
        for name in self._candidate_varnames_for_file_lookup(varname, datasource):
            if name:
                needed.add(str(name))

        for expr in self._compute_expressions_for_file_lookup(datasource):
            if not compute_inputs_known(expr):
                return None
            needed.update(compute_dependency_names(expr))

        fb_exprs: list[str] = []
        active_fb = getattr(self, f"_fb_convert_{datasource}", None)
        if active_fb:
            fb_exprs.append(str(active_fb))
        for fb in getattr(self, f"{source}_fallbacks", None) or []:
            conv = fb.get("convert") if isinstance(fb, dict) else getattr(fb, "convert", None)
            if conv:
                fb_exprs.append(str(conv))
        profile = get_registry().get_model(model) if isinstance(model, str) else None
        key = get_mapping_key_case_insensitive(profile.variables, item) if profile and item else None
        mapping = profile.variables[key] if profile is not None and key else None
        if mapping and mapping.fallbacks:
            for fb in mapping.fallbacks:
                if getattr(fb, "convert", None):
                    fb_exprs.append(str(fb.convert))

        for expr in fb_exprs:
            if not compute_inputs_known(expr):
                return None
            needed.update(compute_dependency_names(expr))

        return needed or None

    def select_var(
        self,
        syear: int,
        eyear: int,
        tim_res: str,
        VarFile,
        varname: List[str],
        datasource: str,
        *,
        load: bool = True,
        return_source: bool = False,
        force_chunking: bool = False,
        monthly_limit: int = 0,
    ) -> xr.DataArray | tuple[xr.DataArray, xr.Dataset]:
        if not load and not return_source:
            raise ValueError("select_var(load=False) requires return_source=True so the caller can close the dataset")
        # Track the original file-backed dataset separately from the derived
        # `ds` so we can close the source handle before returning. Without
        # this, every call leaks an open NetCDF/HDF5 handle — which under
        # joblib.Parallel turns into HDF5 lock errors on the next call.
        src_ds = None
        declared_unit = getattr(self, f"{datasource}_varunit", "")
        ds = None
        try:
            cama_format = (
                getattr(self, f"{getattr(self, 'sim_source', '')}_cama_format", None) if datasource == "sim" else None
            )
            required: set[str] = set()
            selection: Callable | None = None
            native_ids = getattr(self, "native_station_ids", None)
            allocating = (
                datasource == "sim"
                and getattr(self, "sim_data_type", None) == "grid"
                and getattr(self, "station_matching_method", None) == "cama_allocation"
            )
            if datasource == "sim" and native_ids:
                from openbench.data.native_ids import select_targets

                selection = partial(select_targets, name=varname[0], mapping=native_ids)
            elif allocating and not cama_format:
                from openbench.data.routing import validate_allocation_product

                def check_product(dataset):
                    # A multi-file merge retains only the first file's global attributes.
                    validate_allocation_product(dataset.attrs.get("id"), dataset.encoding.get("source", VarFile))
                    return dataset

                selection = check_product
            elif datasource == "sim" and not cama_format:
                from openbench.data.coordinates import te_cell_centers

                selection = te_cell_centers

            alternatives: dict[str, str] = {}
            if isinstance(VarFile, list) and len(VarFile) > 1 and not cama_format and datasource != "stat":
                expressions = self._compute_expressions_for_file_lookup(datasource)
                for expression in expressions:
                    required.update(compute_required_inputs(expression)[0])
                if not expressions and not native_ids:
                    names = self._candidate_varnames_for_file_lookup(varname, datasource)
                    if len(names) > 1:
                        names.append(getattr(self, "item", ""))
                        for name in names:
                            if name:
                                alternatives.setdefault(name.casefold(), name)

            # Inspect decoded sizes on the same handle. Small monthly fields
            # need no Dask graph for the other variables in the history file.
            mesh_file = (
                getattr(self, f"{getattr(self, 'sim_source', '')}_mesh_file", None) if datasource == "sim" else None
            )
            inspect_size = monthly_limit > 0 and not (native_ids or cama_format or isinstance(VarFile, list))
            src_name = getattr(self, f"{datasource}_source", "")
            filter_by_keys = getattr(self, f"{src_name}_filter_by_keys", None)
            if filter_by_keys is None:
                filter_by_keys = getattr(self, f"{datasource}_filter_by_keys", None)
            regional = (
                not load
                and not (
                    inspect_size or native_ids or cama_format or allocating or mesh_file or isinstance(VarFile, list)
                )
                and regional_grid(self, datasource)
                and str(VarFile).lower().endswith(".nc")
                and self._direct_monthly_field(datasource, varname) is not None
            )
            src_ds = open_field_dataset(
                VarFile,
                cama_format=cama_format,
                cama_allow_partial=bool(getattr(self, "date_range", None)),
                chunked=not load and not (inspect_size or regional),
                cache=False if regional else None,
                force_chunking=force_chunking,
                required=required,
                alternatives=alternatives,
                years=range(syear, eyear + 1) if required or alternatives else None,
                item=getattr(self, "item", datasource),
                native_selection=selection,
                monthly_field=self._direct_monthly_field(datasource, varname)
                if inspect_size and not allocating and str(VarFile).lower().endswith(".nc")
                else None,
                mesh_file=mesh_file,
                expand_vars=self._elmindex_expand_vars(varname, datasource) if mesh_file else None,
                filter_by_keys=filter_by_keys,
            )
            ds = src_ds
            if regional:
                from openbench.util.dataset_loader import CHUNK_SIZE_THRESHOLD, _merged_native_time_chunks

                chunks = {}
                if {"lat", "lon"} <= ds.indexes.keys():
                    from dask import config
                    from dask.utils import parse_bytes

                    # Preserve spatial tiles so a later regional slice can skip whole reads.
                    chunks = _merged_native_time_chunks(
                        ds, max_bytes=parse_bytes(config.get("array.chunk-size")), regional=True
                    )
                field = ds.data_vars.get(get_xarray_key_case_insensitive(ds, varname[0]))
                if (
                    force_chunking
                    or os.path.getsize(VarFile) >= CHUNK_SIZE_THRESHOLD
                    or (field.nbytes if field is not None else ds.nbytes) >= CHUNK_SIZE_THRESHOLD
                    or (chunks and field is not None and _can_skip_spatial_chunks(self, field, chunks))
                ):
                    ds = ds.chunk(chunks or "auto")
            elif inspect_size and any(v.nbytes > monthly_limit for v in ds.variables.values()):
                ds = ds.chunk("auto")
            from openbench.data.wrf import is_wrf_grid

            wrf = is_wrf_grid(ds)
            if wrf:
                from openbench.data.wrf import mass_grid, normalize_clock

                ds = mass_grid(normalize_clock(ds), self._candidate_varnames_for_file_lookup(varname, datasource))
                wrf_source = ds
            else:
                from openbench.data.coordinates import horizontal_pair, with_cell_coordinates

                pair = horizontal_pair(ds.variables)
                if pair and all(ds[name].ndim >= 2 for name in pair):
                    ds = ds.set_coords(list(pair))
                elif pair and not isinstance(VarFile, list):
                    ds = with_cell_coordinates(ds)
        except Exception as e:
            logging.error(f"Failed to open dataset: {VarFile}")
            logging.error(f"Error: {str(e)}")
            if src_ds is not None:
                src_ds.close()
            raise

        # NOTE: This block can raise ValueError/KeyError when the requested
        # variable is missing AND no fallback resolves. We intentionally do
        # NOT swallow that exception — but we MUST close `src_ds` so the
        # underlying file handle isn't leaked across call sites (joblib
        # workers re-opening the same NC file then hit HDF5 lock errors).
        try:
            full_ds = ds
            # Compute and user filters may replace the active name, unit or
            # expression. Keep their changes local to this file, including on errors.
            reader = copy(self)
            setattr(reader, f"{datasource}_varname", list(varname))
            try:
                selected = reader.apply_custom_filter(datasource, ds, varname)
            except (KeyError, MissingComputeVariable) as error:
                if not varname:
                    raise ValueError("Variable name list cannot be empty") from error
                target = get_xarray_key_case_insensitive(ds, varname[0])
                if target is None:
                    target, fb_convert, unit = self._fallback_field(ds, datasource, varname[0])
                    logging.warning("Variable '%s' not found, using fallback '%s'", varname[0], target)
                else:
                    unit = declared_unit
                    fb_convert = getattr(self, f"_fb_convert_{datasource}", None)
                if self._may_be_compute_input(datasource, error, target):
                    raise
                selected = ds[target]
            else:
                fb_convert = getattr(reader, f"_fb_convert_{datasource}", None)
                unit = getattr(reader, f"{datasource}_varunit", declared_unit)
            ds = _convert_type().convert_nc(selected)
            if not fb_convert and unit and declared_unit and unit != declared_unit:
                ds = _in_declared_unit(ds, unit, declared_unit, self.item)
            pressure_level = getattr(self, f"{getattr(self, f'{datasource}_source', '')}_pressure_level", None)
            if pressure_level is None:
                pressure_level = getattr(self, f"{datasource}_pressure_level", None)
            if pressure_level is not None:
                from openbench.data.coordinates import select_pressure_level

                ds = select_pressure_level(ds, pressure_level)

            if wrf:
                for level in ("bottom_top", "bottom_top_stag", "soil_layers_stag"):
                    if ds.sizes.get(level, 0) > 1:
                        raise ValueError(f"WRF {ds.name}: explicitly select a {level} level in compute")

            if allocating:
                from openbench.data.routing import validate_allocation_grid

                validate_allocation_grid(ds.coords, ds.dims, VarFile, self.sim_grid_res)
                from openbench.data.cama_pairs import SSC, active, with_discharge

                if str(self.item).casefold() == SSC and active(self, datasource):
                    ds = with_discharge(ds, full_ds)

            # The chosen DataArray cannot carry a two-dimensional CF bounds variable.
            if datasource != "stat" and "time" in ds.coords:
                from openbench.data.time_position import get_time_position, read_time_bounds, with_hourly_midpoints

                position = get_time_position(self, datasource, ds, tim_res)
                bounds = (
                    read_time_bounds(src_ds, cell_methods=ds.attrs.get("cell_methods", ""))
                    if position == "auto"
                    else None
                )
                starts = None
                if bounds is not None:
                    starts = bounds[0]
                    ds = with_hourly_midpoints(ds, bounds, tim_res)
                if wrf and position == "end":
                    from openbench.data.wrf import DIAGNOSTIC_MEANS, diagnostic_starts, diagnostic_valid_mask

                    if str(ds.name).upper() in DIAGNOSTIC_MEANS:
                        valid = diagnostic_valid_mask(wrf_source)
                        if valid is not None and not valid.all():
                            ds = ds.isel(time=valid)
                            starts = diagnostic_starts(wrf_source.isel(time=valid), ds.time.values)
                        else:
                            starts = diagnostic_starts(wrf_source, ds.time.values)
                if starts is not None:
                    ds = ds.assign_coords(_ob_interval_start=("time", starts))
        except Exception as error:
            if isinstance(error, ComputeError):
                error.args = (f"{VarFile} ({syear}–{eyear}): {error}", *error.args[1:])
            # Bubble up after closing the file handle.
            if src_ds is not None:
                try:
                    src_ds.close()
                except Exception:
                    pass
            raise

        # Apply fallback conversion expressions. The expression can reference 'value' (current variable) and any other
        # variable in the NC file by name (e.g., 'f_assim', 'f_respc').
        # NOTE: This must be outside the except block so it runs even when the
        # primary varname is found without error (adapter-resolved fallbacks).
        if fb_convert:
            try:
                from openbench.data.compute import convert_fallback

                converted = convert_fallback(fb_convert, ds, full_ds, load=load)
                if load:
                    ds.values = converted
                else:
                    ds.data = converted
                if declared_unit:
                    ds.attrs["units"] = declared_unit
                logging.info("Applied fallback conversion: %s", fb_convert)
                # The expression yields a DERIVED quantity (e.g. NEE from
                # f_respc and f_assim), but `ds` still carries the source
                # variable's name and long_name (e.g. "respiration
                # (plant+soil)"), which then mislabels the derived field in
                # output files and plots. Relabel to the evaluation item,
                # mirroring the compute path (which sets result.name = item).
                fb_item = getattr(self, "item", "")
                if fb_item and hasattr(ds, "attrs"):
                    try:
                        ds.name = fb_item
                    except Exception:
                        pass
                    for _stale_attr in ("long_name", "standard_name", "original_name"):
                        ds.attrs.pop(_stale_attr, None)
                    ds.attrs["long_name"] = fb_item.replace("_", " ")
            except Exception as e:
                if src_ds is not None:
                    src_ds.close()
                raise RuntimeError(
                    f"Fallback conversion {fb_convert!r} failed; refusing to continue with unconverted units"
                ) from e

        if load:
            # Materialise data into memory so we can close the source file
            # handle. Returning a lazy, file-backed Dataset would cause every
            # caller (preprocess_*_files, Mod_Statistics.process_*) to hold an
            # open NetCDF descriptor for the lifetime of the result.
            try:
                if hasattr(ds, "load"):
                    ds = ds.load()
            except Exception as e:
                raise RuntimeError(
                    f"Failed to materialize selected variable from {VarFile}; "
                    "refusing to return a lazy file-backed object"
                ) from e
            finally:
                if src_ds is not None:
                    try:
                        src_ds.close()
                    except Exception:
                        pass

        return (ds, src_ds) if return_source else ds

    def _candidate_varnames_for_file_lookup(self, varname: List[str] | None, datasource: str) -> list[str]:
        """Return concrete variables that can satisfy this item in a candidate file."""
        candidates: list[str] = []
        for name in varname or []:
            if name:
                candidates.append(str(name))

        try:
            candidates.extend(self._compute_dependency_varnames_for_file_lookup(datasource))
            source = getattr(self, f"{datasource}_source", "")
            for fb in getattr(self, f"{source}_fallbacks", None) or []:
                fb_var = fb.get("varname") if isinstance(fb, dict) else getattr(fb, "varname", "")
                if fb_var:
                    candidates.append(str(fb_var))
            model = getattr(self, f"{source}_model", source)
            from openbench.data.registry.manager import get_registry

            profile = get_registry().get_model(model)
            item = getattr(self, "item", "")
            profile_key = get_mapping_key_case_insensitive(profile.variables, item) if profile else None
            if profile and profile_key is not None:
                mapping = profile.variables[profile_key]
                raw_varname = mapping.varname
                if isinstance(raw_varname, str):
                    if raw_varname:
                        candidates.append(raw_varname)
                elif raw_varname:
                    candidates.extend(str(name) for name in raw_varname if name)
                for fallback in mapping.fallbacks or []:
                    if fallback.varname:
                        candidates.append(fallback.varname)
        except Exception as exc:
            logging.debug("Variable-aware prefix fallback lookup skipped: %s", exc)

        return list(dict.fromkeys(candidates))

    def _compute_expressions_for_file_lookup(self, datasource: str) -> list[str]:
        """Return only the expression selected by ``_try_compute_from_profile``."""
        source = getattr(self, f"{datasource}_source", "")
        expression = getattr(self, f"{datasource}_compute", "") or (
            getattr(self, f"{source}_compute", "") if source else ""
        )
        if expression:
            return [str(expression)]
        try:
            model = getattr(self, f"{source}_model", source)
            from openbench.data.registry.manager import get_registry

            registry = get_registry()
            item = getattr(self, "item", "")
            for lookup in ("get_model", "get_reference"):
                profile = getattr(registry, lookup)(model)
                profile_key = get_mapping_key_case_insensitive(profile.variables, item) if profile else None
                if profile and profile_key is not None and profile.variables[profile_key].compute:
                    return [str(profile.variables[profile_key].compute)]
        except Exception as exc:
            logging.debug("Compute dependency lookup skipped: %s", exc)
        return []

    def _compute_dependency_varnames_for_file_lookup(self, datasource: str) -> list[str]:
        deps = []
        for expr in self._compute_expressions_for_file_lookup(datasource):
            deps.extend(compute_dependency_names(expr))
        return list(dict.fromkeys(deps))

    def _may_be_compute_input(self, datasource: str, error: BaseException, name: str) -> bool:
        """Whether ``name`` may be an input of the failed compute or of the compute that applies.

        Whatever made the derivation fail, one of its inputs read raw is not the
        derived quantity, so it must never stand in as a fallback. An expression
        whose inputs cannot be listed (``ds[key]``) may read any variable. Only
        the expression that applies counts (an inline compute replaces the
        profile's, as in ``_try_compute_from_profile``), so an overridden
        expression does not block an independent raw variable.
        """
        may_read = getattr(error, "may_read", None)
        if may_read is not None and may_read(name):
            return True
        try:
            expressions = self._compute_expressions_for_file_lookup(datasource)
        except Exception as exc:
            logging.debug("Could not read compute inputs for the fallback check: %s", exc)
            expressions = []
        if not expressions:
            return False
        expression = expressions[0]
        return not compute_inputs_known(expression) or name.casefold() in {
            dependency.casefold() for dependency in compute_dependency_names(expression)
        }

    def _find_compute_dependency_files(self, dirx: str, year: int | None, datasource: str) -> list[str]:
        deps = self._compute_dependency_varnames_for_file_lookup(datasource)
        # Shared with ``openbench check``; the candidates follow the lookup's
        # branch rule, so inputs of one compute never come from two branches.
        selected = compute_input_files(dirx, year, deps)
        if selected:
            logging.info(
                "Using %d files containing compute dependencies%s", len(selected), f" for year {year}" if year else ""
            )
        return selected

    def _select_files(self, dirx, prefix, suffix, year, datasource, varname):
        source = getattr(self, f"{datasource}_source", "") or (
            getattr(self, "sim_source", "") or getattr(self, "ref_source", "")
        )
        if datasource == "sim" and (fmt := getattr(self, f"{source}_cama_format", None)):
            path = os.path.join(dirx, f"{prefix}{year}.{fmt}")
            return ([path] if os.path.isfile(path) else []), False
        grouping = getattr(self, f"{datasource}_data_groupby", None) or "year"
        files, used_compute = select_data_files(
            dirx,
            prefix,
            suffix,
            year,
            prefix_fallback=getattr(self, f"{source}_prefix_fallback", None),
            stream=getattr(self, f"{source}_stream", None) if datasource == "sim" else None,
            data_groupby=grouping,
            candidate_varnames=self._candidate_varnames_for_file_lookup(varname, datasource),
            dependencies=self._compute_dependency_varnames_for_file_lookup(datasource),
            **getattr(self, "_year_lookup", {}).get(year, {}),
        )
        date_range = getattr(self, "date_range", None)
        if date_range and str(grouping).strip().lower() != "single" and files:
            files = filter_files_by_date_range(files, date_range, data_groupby=grouping)
        return files, used_compute

    def _find_single_file(
        self,
        dirx: str,
        prefix: str,
        suffix: str,
        datasource: str = "sim",
        varname: List[str] | None = None,
    ) -> str | list[str]:
        files, used_compute = self._select_files(dirx, prefix, suffix, None, datasource, varname)
        if files:
            return files if used_compute else files[0]
        raise FileNotFoundError(f"Data file not found: {os.path.join(dirx, f'{prefix}{suffix}.nc[4]')}")

    def _find_data_files(
        self,
        dirx: str,
        prefix: str,
        year: int,
        suffix: str,
        datasource: str = "sim",
        varname: List[str] | None = None,
    ) -> list:
        return self._select_files(dirx, prefix, suffix, year, datasource, varname)[0]
