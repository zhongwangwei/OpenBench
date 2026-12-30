"""Pooled forecast-verification comparisons (deterministic and ensemble)."""

from __future__ import annotations

import gc
import importlib
import logging
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from openbench.core._comparison_helpers import _write_csv_atomic
from openbench.core._metric_blocks import finite_ensemble_mean
from openbench.data.coordinates import (
    COORDINATE_MAP,
    coordinate_roundoff,
    physical_spatial_coord,
    snap_spatial_coords,
    spatial_axis,
)
from openbench.data.time_utils import _UNIT_MAP
from openbench.util._nc_paths import open_nc_dataset
from openbench.util.converttype import Convert_Type
from openbench.util.names import select_data_array

_ENS_DIMS = ("member", "number", "ensemble", "ens")
_FSS_WINDOWS = (1, 3, 5, 7, 9, 13, 17, 25, 33, 49, 65)
_FIG_EXTS = frozenset({"png", "jpg", "jpeg", "pdf", "svg", "eps", "tif", "tiff"})
_FIG_EXT_PATTERN = "|".join(sorted(_FIG_EXTS))
_SINGLE_FIG_COMPARISONS = frozenset({"Performance_Diagram", "Threshold_Skill", "Rank_Histogram"})
_MULTI_THR_FIG_COMPARISONS = frozenset({"FSS_Scale", "Reliability_Diagram", "ROC_Curve"})


_LEAD_DIMS = frozenset({"step", "lead", "lead_time", "forecast_period", "prediction_timedelta"})
_TIME_LIKE_DIMS = _LEAD_DIMS | {"init_time", "forecast_reference_time"}


def _is_datetime_coord(coord: xr.DataArray) -> bool:
    if np.issubdtype(coord.dtype, np.datetime64):
        return True
    if coord.dtype == object and coord.size:
        first = coord.values.ravel()[0]
        return hasattr(first, "year") and hasattr(first, "month")
    return False


def _is_init_time_coord(name: str, coord: xr.DataArray) -> bool:
    std_name = str(coord.attrs.get("standard_name", "")).strip().lower()
    return std_name == "forecast_reference_time" or name in {"init_time", "forecast_reference_time"}


def _is_valid_time_coord(name: str, coord: xr.DataArray) -> bool:
    std_name = str(coord.attrs.get("standard_name", "")).strip().lower()
    return name == "valid_time" or std_name == "time"


def _valid_from_init(da: xr.DataArray, init: xr.DataArray) -> xr.DataArray | None:
    """Derive valid labels only for an unambiguous, decoded initialization and lead."""
    steps = [
        c for name, c in da.coords.items() if name in _LEAD_DIMS or c.attrs.get("standard_name") == "forecast_period"
    ]
    if not steps:
        return None
    if len(steps) != 1 or not _is_datetime_coord(init):
        raise ValueError("Cannot determine valid time from forecast reference time")
    step = steps[0]
    if len(set(init.dims) | set(step.dims)) > 1:
        raise ValueError("Uncollapsed multi-dimensional forecast time")
    # open_nc_dataset leaves numeric durations encoded to protect physical fields.
    unit = None
    if step.dtype.kind != "m":
        raw_unit = str(step.attrs.get("units") or "").strip()
        if not raw_unit:
            raise ValueError("Cannot determine forecast time without lead units")
        unit = _UNIT_MAP.get(raw_unit.lower(), raw_unit)
    offsets = pd.to_timedelta(np.atleast_1d(step.values), unit=unit)
    if offsets.isna().any():
        raise ValueError("Missing forecast time offset")
    values = offsets.to_pytimedelta() if init.dtype.kind == "O" else offsets.to_numpy()
    valid = init.values + values.reshape(step.shape)
    return da.assign_coords(valid_time=(init.dims or step.dims, valid))


def _normalize_forecast_time(da: xr.DataArray) -> xr.DataArray:
    dim = next((d for d in da.dims if COORDINATE_MAP.get(d, d) == "time"), None)
    times = []
    inits = []
    for name, c in da.coords.items():
        if _is_init_time_coord(name, c):
            inits.append(c)
        elif COORDINATE_MAP.get(name, name) == "time" or _is_valid_time_coord(name, c):
            if c.ndim > 1:
                raise ValueError(f"Uncollapsed multi-dimensional time coordinate {name!r}: dims={c.dims}")
            if c.ndim and (c.dims[0] in _ENS_DIMS or COORDINATE_MAP.get(c.dims[0], c.dims[0]) in ("lat", "lon")):
                continue
            times.append(c)

    dates = [c for c in times if _is_datetime_coord(c)]
    if dates or inits:
        # Even a coordinate named valid_time can be a positional index.
        times = dates
    if len(inits) > 1:
        raise ValueError("Ambiguous forecast reference time")
    derived = _valid_from_init(da, inits[0]) if inits else None
    if times:

        def priority(c):
            # A scalar CF time still outranks a positional dimension index.
            return (c.name == "valid_time", _is_valid_time_coord(c.name, c), _is_datetime_coord(c), c.ndim)

        coord = max(times, key=priority)
        if any(
            c is not coord and priority(c) == priority(coord) and not c.variable.equals(coord.variable) for c in times
        ):
            raise ValueError("Ambiguous valid time coordinates")
        if derived is not None:
            expected = derived["valid_time"]
            if not np.array_equal(np.atleast_1d(coord.values), np.atleast_1d(expected.values)):
                raise ValueError("Inconsistent valid time and forecast initialization plus lead")
    elif inits:
        if derived is None:
            raise ValueError("Cannot determine valid time from forecast reference time")
        da = derived
        coord = da["valid_time"]
    else:
        return da.rename({dim: "time"}) if dim is not None and dim != "time" else da

    if not coord.ndim:
        # Scalar labels must participate in the inner join rather than broadcast.
        axes = [d for d in da.dims if d == dim or d in _TIME_LIKE_DIMS]
        if any(da.sizes[d] != 1 for d in axes):
            raise ValueError("A scalar valid time cannot label multiple time steps")
        if axes:
            da = da.squeeze(dim=axes, drop=True)
        return da.drop_vars([coord.name, "time"], errors="ignore").expand_dims(time=coord.values.reshape(1))
    src = coord.dims[0]
    if dim is not None and dim != src:
        raise ValueError(f"Incompatible time dimensions {dim!r} and {src!r}")
    if coord.name != src:
        da = da.assign_coords({src: coord.variable}).drop_vars(coord.name)
    if src != "time":
        da = da.drop_vars("time", errors="ignore").rename({src: "time"})
    return da


def _normalize_forecast_coords(da: xr.DataArray) -> xr.DataArray:
    """Use physical axis labels in preference to positional x/y or index coordinates."""
    da = _normalize_forecast_time(da)
    for canonical in ("lat", "lon"):
        dim = next((d for d in da.dims if COORDINATE_MAP.get(d, d) == canonical), None)
        coord = physical_spatial_coord(da, canonical)
        if coord is not None and coord.name not in da.dims:
            aux = coord.name
            if coord.ndim == 2 and dim in coord.dims and coord.size:
                # A rectilinear mesh is sometimes stored as two repeated 2-D fields.
                values = coord.transpose(dim, ...).values
                if np.array_equal(values, np.broadcast_to(values[:, :1], values.shape), equal_nan=True):
                    coord = xr.DataArray(values[:, 0], dims=dim, attrs=coord.attrs)
            if coord.ndim != 1:
                # Keep genuine curvilinear axes intact for pairwise validation below.
                continue
            src = coord.dims[0]
            shared_axes = {
                spatial_axis(c)
                for name, c in da.coords.items()
                if name != src and c.dims == (src,) and spatial_axis(c) in ("lat", "lon")
            }
            if len(shared_axes) > 1:
                continue
            if src in _ENS_DIMS or src == "time" or (dim is not None and src != dim):
                raise ValueError(f"Incompatible spatial coordinate {aux!r} on {src!r}")
            # Remove both checked aliases and superseded positional coordinates.
            aliases = [name for name, c in da.coords.items() if name not in da.dims and spatial_axis(c) == canonical]
            da = da.drop_vars(aliases).assign_coords({src: coord.variable})
            dim = src
        if dim is not None and dim != canonical:
            da = da.rename({dim: canonical})
    return da


def _align_forecast_pair(
    s: xr.DataArray,
    o: xr.DataArray,
    *,
    ref_label: str = "reference",
    sim_label: str = "simulation",
) -> tuple[xr.DataArray, xr.DataArray]:
    """Normalize coordinates, snap ULP-equivalent float grid labels, and inner-align."""
    if _ens_dim(o) is not None:
        raise ValueError(f"Reference {ref_label} must not have an ensemble dimension")
    s = _normalize_forecast_coords(s)
    o = _normalize_forecast_coords(o)

    if (
        ("time" in s.dims) != ("time" in o.dims)
        or ("time" in s.coords) != ("time" in o.coords)
        or ("time" in s.coords and _is_datetime_coord(s["time"]) != _is_datetime_coord(o["time"]))
    ):
        raise ValueError(f"Incompatible time coordinates between {ref_label} and {sim_label}")

    for d in _TIME_LIKE_DIMS:
        if (d in s.dims) != (d in o.dims):
            raise ValueError(
                f"Incompatible forecast time/step dimensions between {ref_label} and {sim_label}: {o.dims}, {s.dims}"
            )

    for d in ("lat", "lon"):
        if (d in s.dims) != (d in o.dims):
            raise ValueError(f"Incompatible spatial dimensions between {ref_label} and {sim_label}: {o.dims}, {s.dims}")
        if d in s.dims:
            s_phys = physical_spatial_coord(s, d)
            o_phys = physical_spatial_coord(o, d)
            s_1d = s_phys is not None and s_phys.ndim == 1 and s_phys.dims == (d,)
            o_1d = o_phys is not None and o_phys.ndim == 1 and o_phys.dims == (d,)
            if s_1d != o_1d:
                raise ValueError(
                    f"Incompatible spatial dimensions between {ref_label} and {sim_label}: {o.dims}, {s.dims}"
                )

    s, o = snap_spatial_coords(s, o)

    s, o = xr.align(s, o, join="inner", copy=False)
    shared_dims = [d for d in o.dims if d in s.dims]
    if not shared_dims or s.size == 0 or o.size == 0:
        raise ValueError(
            f"No overlapping coordinates between {ref_label} and {sim_label} "
            f"(aligned sizes: ref={dict(o.sizes)}, sim={dict(s.sizes)})"
        )
    for axis in ("lat", "lon"):
        left = physical_spatial_coord(s, axis)
        right = physical_spatial_coord(o, axis)
        if left is None and right is None:
            continue
        if left is None or right is None:
            raise ValueError(f"Incompatible spatial coordinates for {axis} between {ref_label} and {sim_label}")
        if left.name == right.name == axis and left.dims == right.dims == (axis,):
            continue
        if set(left.dims) != set(right.dims):
            raise ValueError(f"Incompatible spatial coordinates for {axis} between {ref_label} and {sim_label}")
        a, b = left.values, right.transpose(*left.dims).values
        a_f = a.astype(np.float64)
        b_f = b.astype(np.float64)
        tol = coordinate_roundoff(a) + coordinate_roundoff(b)
        both_nan = np.isnan(a_f) & np.isnan(b_f)
        if not np.all(both_nan | (np.abs(a_f - b_f) <= tol)):
            raise ValueError(f"Different spatial coordinates for {axis} between {ref_label} and {sim_label}")
    ens = _ens_dim(s)
    if ens is not None:
        s = _squeeze_singleton_extra_dims(s, o, ens)
        o = _squeeze_singleton_extra_dims(o, s, ens)
    return s, o


def _squeeze_singleton_extra_dims(s: xr.DataArray, o: xr.DataArray, ens: str) -> xr.DataArray:
    """Drop unshared length-1 dimensions (e.g. singleton height) before ensemble transpose."""
    drop_dims = [d for d in s.dims if d not in o.dims and d != ens and int(s.sizes[d]) == 1]
    return s.squeeze(dim=drop_dims, drop=True) if drop_dims else s


def _as_list(value):
    return value if isinstance(value, list) else [value]


def _ens_dim(da: xr.DataArray) -> str | None:
    return next((d for d in da.dims if d in _ENS_DIMS), None)


def _threshold_tag_bare(thr: float) -> str:
    from openbench.core.evaluation import _threshold_tag

    return _threshold_tag(thr).lstrip("_")


def _thresholds(handler) -> list[float]:
    raw = getattr(handler, "forecast_threshold", None)
    if raw is None:
        return [0.1]
    if isinstance(raw, (list, tuple)):
        vals = [float(v) for v in raw] if raw else [0.1]
    else:
        vals = [float(raw)]
    return sorted(set(vals))


def _configured_windows(handler) -> list[int]:
    raw = getattr(handler, "fss_window", None)
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [int(v) for v in raw]
    return [int(raw)]


def _sim_sources(sim_nml: dict, item: str) -> list[str]:
    return [str(s) for s in _as_list(sim_nml["general"][f"{item}_sim_source"])]


def _ref_sources(ref_nml: dict, item: str) -> list[str]:
    return [str(r) for r in _as_list(ref_nml["general"][f"{item}_ref_source"])]


def _is_station_pair(item: str, ref_source: str, sim_source: str, ref_nml: dict, sim_nml: dict) -> bool:
    ref_type = str(ref_nml[item].get(f"{ref_source}_data_type", "")).lower()
    sim_type = str(sim_nml[item].get(f"{sim_source}_data_type", "")).lower()
    return ref_type == "stn" or sim_type == "stn"


def _load_pair(
    handler,
    casedir: str,
    item: str,
    ref_source: str,
    sim_source: str,
    ref_nml: dict,
    sim_nml: dict,
    *,
    require_ensemble: bool = False,
) -> tuple[xr.DataArray, xr.DataArray] | None:
    sim_varname = sim_nml[item][f"{sim_source}_varname"]
    sim_path = os.path.join(casedir, "data", f"{item}_sim_{sim_source}_{sim_varname}.nc")
    with open_nc_dataset(xr.open_dataset, sim_path) as ds_sim:
        sim = select_data_array(ds_sim, sim_varname, item)
        if require_ensemble and _ens_dim(sim) is None:
            return None
        s = Convert_Type.convert_nc(sim, preserve_coords=True).load()

    ref_varname = ref_nml[item][f"{ref_source}_varname"]
    if hasattr(handler, "_ref_data_path"):
        ref_path = handler._ref_data_path(casedir, item, ref_source, ref_varname, sim_source)
    else:
        ref_path = os.path.join(casedir, "data", f"{item}_ref_{ref_source}_{ref_varname}.nc")
    with open_nc_dataset(xr.open_dataset, ref_path) as ds_ref:
        o = Convert_Type.convert_nc(select_data_array(ds_ref, ref_varname, item), preserve_coords=True).load()

    s, o = _align_forecast_pair(s, o, ref_label=ref_path, sim_label=sim_path)
    # Check before any renderer can replace or remove previous outputs. A
    # partial ensemble is valid here even if a rank histogram later skips it.
    if not (np.isfinite(s) & np.isfinite(o)).any():
        raise ValueError(f"no paired finite samples between {ref_path} and {sim_path}")
    ens = _ens_dim(s)
    if ens is not None and set(o.dims).issubset(s.dims):
        extra = [d for d in s.dims if d not in o.dims and d != ens]
        s = s.transpose(*o.dims, *extra, ens)
    elif tuple(s.dims) != tuple(o.dims) and set(s.dims) == set(o.dims):
        s = s.transpose(*o.dims)
    return s, o


def _deterministic(s: xr.DataArray) -> xr.DataArray:
    ens = _ens_dim(s)
    if ens is None:
        return s
    return finite_ensemble_mean(s, ens)


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


def _contingency(s_det: xr.DataArray, o: xr.DataArray, thr: float) -> dict[str, float | int]:
    s_det, o = xr.broadcast(s_det, o)
    s_vals = s_det.values
    o_vals = o.values
    valid = np.isfinite(s_vals) & np.isfinite(o_vals)
    fy = (s_vals >= thr) & valid
    oy = (o_vals >= thr) & valid
    hits = int((fy & oy).sum())
    misses = int(((~fy) & oy).sum())
    false_alarms = int((fy & (~oy)).sum())
    correct_negatives = int(((~fy) & (~oy) & valid).sum())
    total = hits + misses + false_alarms + correct_negatives

    pod = _ratio(hits, hits + misses)
    sr = _ratio(hits, hits + false_alarms)
    far = _ratio(false_alarms, hits + false_alarms)
    csi = _ratio(hits, hits + misses + false_alarms)
    fbi = _ratio(hits + false_alarms, hits + misses)
    if total > 0:
        hits_random = (hits + misses) * (hits + false_alarms) / total
        ets = _ratio(hits - hits_random, hits + misses + false_alarms - hits_random)
    else:
        ets = float("nan")
    hss_num = 2.0 * (hits * correct_negatives - false_alarms * misses)
    hss_den = (hits + misses) * (misses + correct_negatives) + (hits + false_alarms) * (
        false_alarms + correct_negatives
    )
    hss = _ratio(hss_num, hss_den)

    return {
        "Hits": hits,
        "Misses": misses,
        "False_Alarms": false_alarms,
        "Correct_Negatives": correct_negatives,
        "POD": pod,
        "SR": sr,
        "FAR": far,
        "CSI": csi,
        "FBI": fbi,
        "ETS": ets,
        "HSS": hss,
    }


def _fss_scale_integral(
    s_det: xr.DataArray, o: xr.DataArray, thr: float, windows: list[int]
) -> tuple[float, dict[int, float]]:
    """Compute base rate and pooled FSS across ``windows`` in O(N) per window via 2D prefix sums."""
    s_det, o = xr.broadcast(s_det, o)
    other_dims = [d for d in s_det.dims if d not in ("lat", "lon")]
    target_order = (*other_dims, "lat", "lon")
    ny = int(s_det.sizes["lat"])
    nx = int(s_det.sizes["lon"])
    if s_det.size == 0 or ny == 0 or nx == 0:
        return float("nan"), {w: float("nan") for w in windows}
    s_2d = np.asarray(s_det.transpose(*target_order).values).reshape(-1, ny, nx)
    o_2d = np.asarray(o.transpose(*target_order).values).reshape(-1, ny, nx)
    n_frames = s_2d.shape[0]
    if n_frames == 0:
        return float("nan"), {w: float("nan") for w in windows}

    p_dtype = np.int32 if ny * nx < 2_000_000_000 else np.int64
    batch = max(1, min(n_frames, 2_000_000 // max(1, ny * nx)))
    need_prefix = any(w > 1 for w in windows)
    ys = np.arange(ny)
    xs = np.arange(nx)
    win_bounds: list[tuple[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]] = []
    for w in windows:
        if w <= 1:
            win_bounds.append((w, None))
        else:
            left = w // 2
            right = w - 1 - left
            y0 = np.clip(ys - left, 0, ny)
            y1 = np.clip(ys + right + 1, 0, ny)
            x0 = np.clip(xs - left, 0, nx)
            x1 = np.clip(xs + right + 1, 0, nx)
            win_bounds.append((w, (y0, y1, x0, x1)))

    nums = {w: 0.0 for w in windows}
    dens = {w: 0.0 for w in windows}
    valid_count = 0
    bo_sum = 0

    for start in range(0, n_frames, batch):
        stop = min(start + batch, n_frames)
        sb = s_2d[start:stop]
        ob = o_2d[start:stop]
        vb = np.isfinite(sb) & np.isfinite(ob)
        bs_b = (sb >= thr) & vb
        bo_b = (ob >= thr) & vb
        valid_count += int(np.count_nonzero(vb))
        bo_sum += int(np.count_nonzero(bo_b))

        if need_prefix:
            b = stop - start
            ps = np.zeros((b, ny + 1, nx + 1), dtype=p_dtype)
            po = np.zeros((b, ny + 1, nx + 1), dtype=p_dtype)
            pc = np.zeros((b, ny + 1, nx + 1), dtype=p_dtype)
            np.cumsum(bs_b, axis=1, dtype=p_dtype, out=ps[:, 1:, 1:])
            np.cumsum(ps[:, 1:, 1:], axis=2, out=ps[:, 1:, 1:])
            np.cumsum(bo_b, axis=1, dtype=p_dtype, out=po[:, 1:, 1:])
            np.cumsum(po[:, 1:, 1:], axis=2, out=po[:, 1:, 1:])
            np.cumsum(vb, axis=1, dtype=p_dtype, out=pc[:, 1:, 1:])
            np.cumsum(pc[:, 1:, 1:], axis=2, out=pc[:, 1:, 1:])

        for w, bnd in win_bounds:
            if bnd is None:
                nums[w] += float(np.count_nonzero(bs_b ^ bo_b))
                dens[w] += float(np.count_nonzero(bs_b) + np.count_nonzero(bo_b))
            else:
                y0, y1, x0, x1 = bnd
                cnt = (
                    pc[:, y1[:, None], x1[None, :]]
                    - pc[:, y0[:, None], x1[None, :]]
                    - pc[:, y1[:, None], x0[None, :]]
                    + pc[:, y0[:, None], x0[None, :]]
                )
                ss = (
                    ps[:, y1[:, None], x1[None, :]]
                    - ps[:, y0[:, None], x1[None, :]]
                    - ps[:, y1[:, None], x0[None, :]]
                    + ps[:, y0[:, None], x0[None, :]]
                )
                so = (
                    po[:, y1[:, None], x1[None, :]]
                    - po[:, y0[:, None], x1[None, :]]
                    - po[:, y1[:, None], x0[None, :]]
                    + po[:, y0[:, None], x0[None, :]]
                )
                inv_c = 1.0 / np.where(vb, cnt, 1)
                fs = ss * inv_c
                fo = so * inv_c
                diff = fs - fo
                nums[w] += float(np.sum(diff * diff, where=vb))
                dens[w] += float(np.sum(fs * fs + fo * fo, where=vb))

    base_rate = float(bo_sum / valid_count) if valid_count > 0 else float("nan")
    fss_by_win = {w: _ratio(dens[w] - nums[w], dens[w]) if dens[w] > 0 else float("nan") for w in windows}
    return base_rate, fss_by_win


def _prob_and_obs(s: xr.DataArray, o: xr.DataArray, ens: str, thr: float) -> tuple[np.ndarray, np.ndarray, int]:
    m = int(s.sizes[ens])
    s_fin = np.isfinite(s)
    m_cnt = s_fin.sum(dim=ens)
    valid = np.isfinite(o) & (m_cnt > 0)
    prob = ((s >= thr) & s_fin).sum(dim=ens).astype("float64") / m_cnt.where(m_cnt > 0)
    obs = (o >= thr).astype("float64")
    prob, obs, valid = xr.broadcast(prob, obs, valid)
    v = valid.values
    return prob.values[v], obs.values[v], m


def _comparison_callable(name: str):
    comparison = sys.modules.get("openbench.core.comparison")
    if comparison is None:
        comparison = importlib.import_module("openbench.core.comparison")
    if hasattr(comparison, name):
        return getattr(comparison, name)
    raise AttributeError(f"openbench.core.comparison.{name} is not available")


def _owned_forecast_artifacts(name: str, dir_path: str, item: str, ref_source: str) -> tuple[list[Path], list[Path]]:
    """Return literal owned ``(csv_paths, figure_paths)`` without globbing metacharacters."""
    root = Path(dir_path)
    if not root.is_dir():
        return [], []
    stem = f"{name}_{item}_{ref_source}"
    csv_name = f"{stem}.csv"
    stem_lower = stem.lower()
    match_exact_fig = name not in _MULTI_THR_FIG_COMPARISONS
    match_thr_fig = name not in _SINGLE_FIG_COMPARISONS
    thr_fig_re = re.compile(
        rf"^{re.escape(stem)}_thr(?:neg|m)?\d+(?:p\d+)?(?:e(?:neg|m|\+|-)?\d+)?(?:_\d+)?\.(?:{_FIG_EXT_PATTERN})$",
        re.IGNORECASE,
    )
    csvs: list[Path] = []
    figs: list[Path] = []
    for entry in root.iterdir():
        if not entry.is_file():
            continue
        fname = entry.name
        if fname == csv_name:
            csvs.append(entry)
            continue
        if match_exact_fig:
            fl = fname.lower()
            if "." in fl:
                base, ext = fl.rsplit(".", 1)
                if base == stem_lower and ext in _FIG_EXTS:
                    figs.append(entry)
                    continue
        if match_thr_fig and thr_fig_re.match(fname):
            figs.append(entry)
    return csvs, figs


def _unlink_paths(paths: list[Path]) -> None:
    for path in paths:
        try:
            path.unlink()
        except FileNotFoundError:
            continue


def _emit(
    name: str,
    dir_path: str,
    item: str,
    ref_source: str,
    rows: list[dict],
    option,
    *,
    protected_paths: set[Path] | None = None,
) -> list[Path]:
    protected = protected_paths or set()
    csvs, existing_figs = _owned_forecast_artifacts(name, dir_path, item, ref_source)
    if not rows:
        _unlink_paths([p for p in (csvs + existing_figs) if p.resolve() not in protected])
        return []
    os.makedirs(dir_path, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = os.path.join(dir_path, f"{name}_{item}_{ref_source}.csv")
    _write_csv_atomic(df, csv_path, index=False)
    written = _comparison_callable(f"make_scenarios_comparison_{name}")(csv_path, item, ref_source, option)
    if isinstance(written, (str, os.PathLike)):
        written_paths = [written]
    else:
        written_paths = list(written or [])
    keep = {Path(p).resolve() for p in written_paths} | protected
    stale_figs = [p for p in existing_figs if p.resolve() not in keep]
    _unlink_paths(stale_figs)
    return [Path(csv_path), *(Path(p) for p in written_paths)]


class ForecastVerificationComparisonMixin:
    def scenarios_Performance_Diagram_comparison(
        self, casedir, sim_nml, ref_nml, evaluation_items, scores, metrics, option
    ):
        try:
            name = "Performance_Diagram"
            dir_path = os.path.join(casedir, "comparisons", name)
            thrs = _thresholds(self)

            for item in evaluation_items:
                sims = _sim_sources(sim_nml, item)
                protected_paths: set[Path] = set()
                for ref in _ref_sources(ref_nml, item):
                    rows: list[dict] = []
                    load_errors: list[str] = []
                    for sim in sims:
                        if _is_station_pair(item, ref, sim, ref_nml, sim_nml):
                            logging.info("Skipping %s for station pair %s/%s/%s", name, item, ref, sim)
                            continue
                        try:
                            s, o = _load_pair(self, casedir, item, ref, sim, ref_nml, sim_nml)
                        except (FileNotFoundError, OSError, KeyError, ValueError) as exc:
                            load_errors.append(f"{item}/{ref}/{sim}: {exc}")
                            continue
                        try:
                            s_det = _deterministic(s)
                            if not (np.isfinite(s_det) & np.isfinite(o)).any():
                                raise ValueError(
                                    f"no paired finite samples after ensemble aggregation for {item}/{ref}/{sim}"
                                )
                            for thr in thrs:
                                row = {
                                    "Model": sim,
                                    "Threshold": thr,
                                    "Threshold_Tag": _threshold_tag_bare(thr),
                                }
                                row.update(_contingency(s_det, o, thr))
                                rows.append(row)
                        except (KeyError, ValueError) as exc:
                            load_errors.append(f"{item}/{ref}/{sim}: {exc}")
                    if load_errors:
                        raise RuntimeError(f"{name} failed to load preprocessed inputs: " + "; ".join(load_errors))
                    emitted = _emit(name, dir_path, item, ref, rows, option, protected_paths=protected_paths)
                    protected_paths.update(p.resolve() for p in emitted)
        finally:
            gc.collect()

    def scenarios_Threshold_Skill_comparison(
        self, casedir, sim_nml, ref_nml, evaluation_items, scores, metrics, option
    ):
        try:
            name = "Threshold_Skill"
            dir_path = os.path.join(casedir, "comparisons", name)
            base_thrs = _thresholds(self)

            for item in evaluation_items:
                sims = _sim_sources(sim_nml, item)
                protected_paths: set[Path] = set()
                for ref in _ref_sources(ref_nml, item):
                    loaded: list[tuple[str, xr.DataArray, xr.DataArray]] = []
                    load_errors: list[str] = []
                    for sim in sims:
                        if _is_station_pair(item, ref, sim, ref_nml, sim_nml):
                            logging.info("Skipping %s for station pair %s/%s/%s", name, item, ref, sim)
                            continue
                        try:
                            s, o = _load_pair(self, casedir, item, ref, sim, ref_nml, sim_nml)
                        except (FileNotFoundError, OSError, KeyError, ValueError) as exc:
                            load_errors.append(f"{item}/{ref}/{sim}: {exc}")
                            continue
                        try:
                            s_det = _deterministic(s)
                            if not (np.isfinite(s_det) & np.isfinite(o)).any():
                                raise ValueError(
                                    f"no paired finite samples after ensemble aggregation for {item}/{ref}/{sim}"
                                )
                            loaded.append((sim, s_det, o))
                        except (KeyError, ValueError) as exc:
                            load_errors.append(f"{item}/{ref}/{sim}: {exc}")
                    if load_errors:
                        raise RuntimeError(f"{name} failed to load preprocessed inputs: " + "; ".join(load_errors))
                    if not loaded:
                        emitted = _emit(name, dir_path, item, ref, [], option, protected_paths=protected_paths)
                        protected_paths.update(p.resolve() for p in emitted)
                        continue

                    thrs = list(base_thrs)
                    if len(thrs) < 3:
                        ref_vals = loaded[0][2].values
                        pos = ref_vals[np.isfinite(ref_vals) & (ref_vals > 0)]
                        if pos.size > 0:
                            pcts = np.percentile(pos, [50, 75, 90, 95])
                            extra = [float(f"{v:.3g}") for v in pcts if v > 0]
                            thrs = sorted(set(thrs + extra))

                    rows: list[dict] = []
                    for sim, s_det, o in loaded:
                        for thr in thrs:
                            row = {
                                "Model": sim,
                                "Threshold": thr,
                                "Threshold_Tag": _threshold_tag_bare(thr),
                            }
                            row.update(_contingency(s_det, o, thr))
                            rows.append(row)
                    emitted = _emit(name, dir_path, item, ref, rows, option, protected_paths=protected_paths)
                    protected_paths.update(p.resolve() for p in emitted)
        finally:
            gc.collect()

    def scenarios_FSS_Scale_comparison(self, casedir, sim_nml, ref_nml, evaluation_items, scores, metrics, option):
        try:
            name = "FSS_Scale"
            dir_path = os.path.join(casedir, "comparisons", name)
            thrs = _thresholds(self)
            configured = [w for w in _configured_windows(self) if w >= 1 and (w == 1 or w % 2 == 1)]

            for item in evaluation_items:
                sims = _sim_sources(sim_nml, item)
                protected_paths: set[Path] = set()
                for ref in _ref_sources(ref_nml, item):
                    rows: list[dict] = []
                    load_errors: list[str] = []
                    for sim in sims:
                        if _is_station_pair(item, ref, sim, ref_nml, sim_nml):
                            logging.info("Skipping %s for station pair %s/%s/%s", name, item, ref, sim)
                            continue
                        try:
                            s, o = _load_pair(self, casedir, item, ref, sim, ref_nml, sim_nml)
                        except (FileNotFoundError, OSError, KeyError, ValueError) as exc:
                            load_errors.append(f"{item}/{ref}/{sim}: {exc}")
                            continue
                        try:
                            if "lat" not in s.dims or "lon" not in s.dims:
                                load_errors.append(
                                    f"{item}/{ref}/{sim}: {name} requires 1-D lat and lon dimensions, got dims={s.dims}"
                                )
                                continue
                            s_det = _deterministic(s)
                            if not (np.isfinite(s_det) & np.isfinite(o)).any():
                                raise ValueError(
                                    f"no paired finite samples after ensemble aggregation for {item}/{ref}/{sim}"
                                )
                            max_win = min(int(s_det.sizes["lat"]), int(s_det.sizes["lon"]))
                            default_wins = [
                                w for w in _FSS_WINDOWS if w == 1 or (w > 1 and w % 2 == 1 and w <= max_win)
                            ]
                            oversized = [w for w in configured if w > max_win]
                            if oversized:
                                logging.warning(
                                    "%s retaining explicit fss_window %s larger than grid %dx%d for %s/%s/%s",
                                    name,
                                    oversized,
                                    int(s_det.sizes["lat"]),
                                    int(s_det.sizes["lon"]),
                                    item,
                                    ref,
                                    sim,
                                )
                            windows = sorted(set(default_wins) | set(configured))
                            if 1 not in windows:
                                windows = [1, *windows]
                            for thr in thrs:
                                tag = _threshold_tag_bare(thr)
                                base_rate, fss_by_win = _fss_scale_integral(s_det, o, thr, windows)
                                fss_useful = 0.5 + 0.5 * base_rate if np.isfinite(base_rate) else float("nan")
                                for w in windows:
                                    rows.append(
                                        {
                                            "Model": sim,
                                            "Threshold": thr,
                                            "Threshold_Tag": tag,
                                            "Window": w,
                                            "FSS": fss_by_win[w],
                                            "Base_Rate": base_rate,
                                            "FSS_Useful": fss_useful,
                                        }
                                    )
                        except (KeyError, ValueError) as exc:
                            load_errors.append(f"{item}/{ref}/{sim}: {exc}")
                    if load_errors:
                        raise RuntimeError(f"{name} failed to load preprocessed inputs: " + "; ".join(load_errors))
                    emitted = _emit(name, dir_path, item, ref, rows, option, protected_paths=protected_paths)
                    protected_paths.update(p.resolve() for p in emitted)
        finally:
            gc.collect()

    def scenarios_Reliability_Diagram_comparison(
        self, casedir, sim_nml, ref_nml, evaluation_items, scores, metrics, option
    ):
        try:
            name = "Reliability_Diagram"
            dir_path = os.path.join(casedir, "comparisons", name)
            thrs = _thresholds(self)
            edges = np.arange(11, dtype=float) / 10.0

            for item in evaluation_items:
                sims = _sim_sources(sim_nml, item)
                protected_paths: set[Path] = set()
                for ref in _ref_sources(ref_nml, item):
                    rows: list[dict] = []
                    load_errors: list[str] = []
                    for sim in sims:
                        if _is_station_pair(item, ref, sim, ref_nml, sim_nml):
                            logging.info("Skipping %s for station pair %s/%s/%s", name, item, ref, sim)
                            continue
                        try:
                            pair = _load_pair(self, casedir, item, ref, sim, ref_nml, sim_nml, require_ensemble=True)
                        except (FileNotFoundError, OSError, KeyError, ValueError) as exc:
                            load_errors.append(f"{item}/{ref}/{sim}: {exc}")
                            continue
                        try:
                            if pair is None:
                                logging.warning("Skipping %s for deterministic sim %s/%s/%s", name, item, ref, sim)
                                continue
                            s, o = pair
                            ens = _ens_dim(s)
                            for thr in thrs:
                                tag = _threshold_tag_bare(thr)
                                probs, obs, m = _prob_and_obs(s, o, ens, thr)
                                clim = float(obs.mean()) if obs.size > 0 else float("nan")
                                idx = (
                                    np.clip(np.floor(probs * 10.0 + 1e-12).astype(int), 0, 9)
                                    if probs.size
                                    else np.array([], dtype=int)
                                )
                                for b in range(10):
                                    mask = idx == b
                                    count = int(mask.sum())
                                    fp = float(probs[mask].mean()) if count > 0 else float("nan")
                                    of = float(obs[mask].mean()) if count > 0 else float("nan")
                                    rows.append(
                                        {
                                            "Model": sim,
                                            "Threshold": thr,
                                            "Threshold_Tag": tag,
                                            "Members": m,
                                            "Bin_Lower": float(edges[b]),
                                            "Bin_Upper": float(edges[b + 1]),
                                            "Forecast_Probability": fp,
                                            "Observed_Frequency": of,
                                            "Count": count,
                                            "Climatology": clim,
                                        }
                                    )
                        except (KeyError, ValueError) as exc:
                            load_errors.append(f"{item}/{ref}/{sim}: {exc}")
                    if load_errors:
                        raise RuntimeError(f"{name} failed to load preprocessed inputs: " + "; ".join(load_errors))
                    emitted = _emit(name, dir_path, item, ref, rows, option, protected_paths=protected_paths)
                    protected_paths.update(p.resolve() for p in emitted)
        finally:
            gc.collect()

    def scenarios_Rank_Histogram_comparison(self, casedir, sim_nml, ref_nml, evaluation_items, scores, metrics, option):
        try:
            name = "Rank_Histogram"
            dir_path = os.path.join(casedir, "comparisons", name)

            for item in evaluation_items:
                sims = _sim_sources(sim_nml, item)
                protected_paths: set[Path] = set()
                for ref in _ref_sources(ref_nml, item):
                    rows: list[dict] = []
                    load_errors: list[str] = []
                    for sim in sims:
                        if _is_station_pair(item, ref, sim, ref_nml, sim_nml):
                            logging.info("Skipping %s for station pair %s/%s/%s", name, item, ref, sim)
                            continue
                        try:
                            pair = _load_pair(self, casedir, item, ref, sim, ref_nml, sim_nml, require_ensemble=True)
                        except (FileNotFoundError, OSError, KeyError, ValueError) as exc:
                            load_errors.append(f"{item}/{ref}/{sim}: {exc}")
                            continue
                        try:
                            if pair is None:
                                logging.warning("Skipping %s for deterministic sim %s/%s/%s", name, item, ref, sim)
                                continue
                            s, o = pair
                            ens = _ens_dim(s)
                            m = int(s.sizes[ens])
                            ens_vals = s.transpose(*o.dims, ens).values.reshape(-1, m)
                            obs_vals = o.values.ravel()
                            finite_obs = np.isfinite(obs_vals)
                            ens_fin = np.isfinite(ens_vals)
                            all_ens_fin = ens_fin.all(axis=1)
                            valid = finite_obs & all_ens_fin
                            cand_partial = finite_obs & (~all_ens_fin)
                            dropped_partial = int(ens_fin[cand_partial].any(axis=1).sum()) if cand_partial.any() else 0
                            if dropped_partial > 0:
                                logging.warning(
                                    "%s excluded %d sample(s) with partial missing ensemble members for %s/%s/%s "
                                    "(rank histogram requires all %d members finite)",
                                    name,
                                    dropped_partial,
                                    item,
                                    ref,
                                    sim,
                                    m,
                                )
                            ens_v = ens_vals[valid]
                            obs_v = obs_vals[valid]
                            if obs_v.size == 0:
                                continue
                            below = (ens_v < obs_v[:, None]).sum(axis=1)
                            ties = (ens_v == obs_v[:, None]).sum(axis=1)
                            rng = np.random.default_rng(0)
                            rank = below + rng.integers(0, ties + 1)
                            counts = np.bincount(rank, minlength=m + 1)
                            total = int(counts.sum())
                            expected = 1.0 / float(m + 1)
                            for r in range(m + 1):
                                c = int(counts[r])
                                rows.append(
                                    {
                                        "Model": sim,
                                        "Rank": r,
                                        "Count": c,
                                        "Frequency": _ratio(c, total),
                                        "Expected": expected,
                                        "Members": m,
                                    }
                                )
                        except (KeyError, ValueError) as exc:
                            load_errors.append(f"{item}/{ref}/{sim}: {exc}")
                    if load_errors:
                        raise RuntimeError(f"{name} failed to load preprocessed inputs: " + "; ".join(load_errors))
                    emitted = _emit(name, dir_path, item, ref, rows, option, protected_paths=protected_paths)
                    protected_paths.update(p.resolve() for p in emitted)
        finally:
            gc.collect()

    def scenarios_ROC_Curve_comparison(self, casedir, sim_nml, ref_nml, evaluation_items, scores, metrics, option):
        try:
            name = "ROC_Curve"
            dir_path = os.path.join(casedir, "comparisons", name)
            thrs = _thresholds(self)
            trapz = getattr(np, "trapezoid", None) or np.trapz

            for item in evaluation_items:
                sims = _sim_sources(sim_nml, item)
                protected_paths: set[Path] = set()
                for ref in _ref_sources(ref_nml, item):
                    rows: list[dict] = []
                    load_errors: list[str] = []
                    for sim in sims:
                        if _is_station_pair(item, ref, sim, ref_nml, sim_nml):
                            logging.info("Skipping %s for station pair %s/%s/%s", name, item, ref, sim)
                            continue
                        try:
                            pair = _load_pair(self, casedir, item, ref, sim, ref_nml, sim_nml, require_ensemble=True)
                        except (FileNotFoundError, OSError, KeyError, ValueError) as exc:
                            load_errors.append(f"{item}/{ref}/{sim}: {exc}")
                            continue
                        try:
                            if pair is None:
                                logging.warning("Skipping %s for deterministic sim %s/%s/%s", name, item, ref, sim)
                                continue
                            s, o = pair
                            ens = _ens_dim(s)
                            for thr in thrs:
                                tag = _threshold_tag_bare(thr)
                                probs, obs, m = _prob_and_obs(s, o, ens, thr)
                                oy = obs >= 0.5
                                n_pos = int(oy.sum())
                                n_neg = int((~oy).sum())
                                if n_pos == 0 or n_neg == 0:
                                    logging.warning(
                                        "ROC_Curve skipped %s/%s/%s at thr=%g: degenerate observations "
                                        "(pos=%d, neg=%d)",
                                        item,
                                        ref,
                                        sim,
                                        thr,
                                        n_pos,
                                        n_neg,
                                    )
                                    continue
                                fin_probs = probs[np.isfinite(probs)]
                                unique_pos = np.sort(np.unique(fin_probs[fin_probs > 0.0]))
                                pts: list[tuple[float, float, float]] = []
                                for p_val in unique_pos:
                                    p_k = float(p_val)
                                    warn = probs >= p_k - 1e-12
                                    hits = int((warn & oy).sum())
                                    misses = int(((~warn) & oy).sum())
                                    fa = int((warn & (~oy)).sum())
                                    cn = int(((~warn) & (~oy)).sum())
                                    pod = _ratio(hits, hits + misses)
                                    pofd = _ratio(fa, fa + cn)
                                    pts.append((p_k, pod, pofd))
                                if (fin_probs == 0.0).any():
                                    pts.append((0.0, 1.0, 1.0))

                                curve_pts = [
                                    (0.0, 0.0),
                                    *((pofd, pod) for _, pod, pofd in pts if np.isfinite(pofd) and np.isfinite(pod)),
                                    (1.0, 1.0),
                                ]
                                finite_pts = sorted(curve_pts, key=lambda pair: (pair[0], pair[1]))
                                if len(finite_pts) >= 2:
                                    xs = [p[0] for p in finite_pts]
                                    ys = [p[1] for p in finite_pts]
                                    auc = float(trapz(ys, xs))
                                else:
                                    auc = float("nan")
                                for p_k, pod, pofd in pts:
                                    rows.append(
                                        {
                                            "Model": sim,
                                            "Threshold": thr,
                                            "Threshold_Tag": tag,
                                            "Members": m,
                                            "Probability_Threshold": p_k,
                                            "POD": pod,
                                            "POFD": pofd,
                                            "AUC": auc,
                                        }
                                    )
                        except (KeyError, ValueError) as exc:
                            load_errors.append(f"{item}/{ref}/{sim}: {exc}")
                    if load_errors:
                        raise RuntimeError(f"{name} failed to load preprocessed inputs: " + "; ".join(load_errors))
                    emitted = _emit(name, dir_path, item, ref, rows, option, protected_paths=protected_paths)
                    protected_paths.update(p.resolve() for p in emitted)
        finally:
            gc.collect()
