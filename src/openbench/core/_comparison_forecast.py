"""Pooled forecast-verification comparisons (deterministic and ensemble)."""

from __future__ import annotations

import gc
import glob
import logging
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

from openbench.core._comparison_helpers import _write_csv_atomic
from openbench.util._nc_paths import open_nc_dataset
from openbench.util.converttype import Convert_Type
from openbench.util.names import select_data_array

_ENS_DIMS = ("member", "number", "ensemble", "ens")
_FSS_WINDOWS = (1, 3, 5, 7, 9, 13, 17, 25, 33, 49, 65)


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
) -> tuple[xr.DataArray, xr.DataArray]:
    ref_varname = ref_nml[item][f"{ref_source}_varname"]
    sim_varname = sim_nml[item][f"{sim_source}_varname"]
    if hasattr(handler, "_ref_data_path"):
        ref_path = handler._ref_data_path(casedir, item, ref_source, ref_varname, sim_source)
    else:
        ref_path = os.path.join(casedir, "data", f"{item}_ref_{ref_source}_{ref_varname}.nc")
    sim_path = os.path.join(casedir, "data", f"{item}_sim_{sim_source}_{sim_varname}.nc")

    with open_nc_dataset(xr.open_dataset, ref_path) as ds_ref:
        o = Convert_Type.convert_nc(select_data_array(ds_ref.load(), ref_varname, item))
    with open_nc_dataset(xr.open_dataset, sim_path) as ds_sim:
        s = Convert_Type.convert_nc(select_data_array(ds_sim.load(), sim_varname, item))

    s, o = xr.align(s, o, join="inner")
    ens = _ens_dim(s)
    if ens is not None and set(o.dims).issubset(s.dims):
        extra = [d for d in s.dims if d not in o.dims and d != ens]
        s = s.transpose(*o.dims, *extra, ens)
    elif tuple(s.dims) != tuple(o.dims) and set(s.dims) == set(o.dims):
        s = s.transpose(*o.dims)
    return s.astype("float64"), o.astype("float64")


def _deterministic(s: xr.DataArray) -> xr.DataArray:
    ens = _ens_dim(s)
    return s.mean(dim=ens, skipna=True) if ens is not None else s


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
    if comparison is not None and hasattr(comparison, name):
        return getattr(comparison, name)
    raise AttributeError(f"openbench.core.comparison.{name} is not available")


def _remove_matching_files(dir_path: str, pattern: str) -> None:
    if not os.path.isdir(dir_path):
        return
    for match in glob.glob(os.path.join(dir_path, pattern)):
        if os.path.isfile(match):
            try:
                os.remove(match)
            except OSError as exc:
                logging.warning("Could not remove stale forecast output %s: %s", match, exc)


def _cleanup_stale_outputs(name: str, dir_path: str, item: str, ref_source: str) -> None:
    stem = f"{glob.escape(name)}_{glob.escape(item)}_{glob.escape(ref_source)}"
    _remove_matching_files(dir_path, f"{stem}.*")
    _remove_matching_files(dir_path, f"{stem}_thr*.*")


def _emit(name: str, dir_path: str, item: str, ref_source: str, rows: list[dict], option) -> None:
    if not rows:
        _cleanup_stale_outputs(name, dir_path, item, ref_source)
        return
    os.makedirs(dir_path, exist_ok=True)
    stem = f"{glob.escape(name)}_{glob.escape(item)}_{glob.escape(ref_source)}"
    _remove_matching_files(dir_path, f"{stem}_thr*.*")
    df = pd.DataFrame(rows)
    csv_path = os.path.join(dir_path, f"{name}_{item}_{ref_source}.csv")
    _write_csv_atomic(df, csv_path, index=False)
    _comparison_callable(f"make_scenarios_comparison_{name}")(csv_path, item, ref_source, option)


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
                for ref in _ref_sources(ref_nml, item):
                    rows: list[dict] = []
                    io_errors: list[str] = []
                    for sim in sims:
                        if _is_station_pair(item, ref, sim, ref_nml, sim_nml):
                            logging.info("Skipping %s for station pair %s/%s/%s", name, item, ref, sim)
                            continue
                        try:
                            s, o = _load_pair(self, casedir, item, ref, sim, ref_nml, sim_nml)
                            s_det = _deterministic(s)
                            for thr in thrs:
                                row = {
                                    "Model": sim,
                                    "Threshold": thr,
                                    "Threshold_Tag": _threshold_tag_bare(thr),
                                }
                                row.update(_contingency(s_det, o, thr))
                                rows.append(row)
                        except (FileNotFoundError, OSError) as exc:
                            io_errors.append(f"{item}/{ref}/{sim}: {exc}")
                        except (KeyError, ValueError) as exc:
                            logging.warning("%s skipped %s/%s/%s: %s", name, item, ref, sim, exc)
                    if io_errors:
                        raise FileNotFoundError(
                            f"{name} missing or unreadable preprocessed inputs: " + "; ".join(io_errors)
                        )
                    _emit(name, dir_path, item, ref, rows, option)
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
                for ref in _ref_sources(ref_nml, item):
                    loaded: list[tuple[str, xr.DataArray, xr.DataArray]] = []
                    io_errors: list[str] = []
                    for sim in sims:
                        if _is_station_pair(item, ref, sim, ref_nml, sim_nml):
                            logging.info("Skipping %s for station pair %s/%s/%s", name, item, ref, sim)
                            continue
                        try:
                            s, o = _load_pair(self, casedir, item, ref, sim, ref_nml, sim_nml)
                            loaded.append((sim, _deterministic(s), o))
                        except (FileNotFoundError, OSError) as exc:
                            io_errors.append(f"{item}/{ref}/{sim}: {exc}")
                        except (KeyError, ValueError) as exc:
                            logging.warning("%s skipped %s/%s/%s: %s", name, item, ref, sim, exc)
                    if io_errors:
                        raise FileNotFoundError(
                            f"{name} missing or unreadable preprocessed inputs: " + "; ".join(io_errors)
                        )
                    if not loaded:
                        _emit(name, dir_path, item, ref, [], option)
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
                    _emit(name, dir_path, item, ref, rows, option)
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
                for ref in _ref_sources(ref_nml, item):
                    rows: list[dict] = []
                    io_errors: list[str] = []
                    for sim in sims:
                        if _is_station_pair(item, ref, sim, ref_nml, sim_nml):
                            logging.info("Skipping %s for station pair %s/%s/%s", name, item, ref, sim)
                            continue
                        try:
                            s, o = _load_pair(self, casedir, item, ref, sim, ref_nml, sim_nml)
                            if "lat" not in s.dims or "lon" not in s.dims:
                                logging.info("Skipping %s for %s/%s/%s: missing lat/lon dims", name, item, ref, sim)
                                continue
                            s_det = _deterministic(s)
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
                        except (FileNotFoundError, OSError) as exc:
                            io_errors.append(f"{item}/{ref}/{sim}: {exc}")
                        except (KeyError, ValueError) as exc:
                            logging.warning("%s skipped %s/%s/%s: %s", name, item, ref, sim, exc)
                    if io_errors:
                        raise FileNotFoundError(
                            f"{name} missing or unreadable preprocessed inputs: " + "; ".join(io_errors)
                        )
                    _emit(name, dir_path, item, ref, rows, option)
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
                for ref in _ref_sources(ref_nml, item):
                    rows: list[dict] = []
                    io_errors: list[str] = []
                    for sim in sims:
                        if _is_station_pair(item, ref, sim, ref_nml, sim_nml):
                            logging.info("Skipping %s for station pair %s/%s/%s", name, item, ref, sim)
                            continue
                        try:
                            s, o = _load_pair(self, casedir, item, ref, sim, ref_nml, sim_nml)
                            ens = _ens_dim(s)
                            if ens is None:
                                logging.warning("Skipping %s for deterministic sim %s/%s/%s", name, item, ref, sim)
                                continue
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
                        except (FileNotFoundError, OSError) as exc:
                            io_errors.append(f"{item}/{ref}/{sim}: {exc}")
                        except (KeyError, ValueError) as exc:
                            logging.warning("%s skipped %s/%s/%s: %s", name, item, ref, sim, exc)
                    if io_errors:
                        raise FileNotFoundError(
                            f"{name} missing or unreadable preprocessed inputs: " + "; ".join(io_errors)
                        )
                    _emit(name, dir_path, item, ref, rows, option)
        finally:
            gc.collect()

    def scenarios_Rank_Histogram_comparison(self, casedir, sim_nml, ref_nml, evaluation_items, scores, metrics, option):
        try:
            name = "Rank_Histogram"
            dir_path = os.path.join(casedir, "comparisons", name)

            for item in evaluation_items:
                sims = _sim_sources(sim_nml, item)
                for ref in _ref_sources(ref_nml, item):
                    rows: list[dict] = []
                    io_errors: list[str] = []
                    for sim in sims:
                        if _is_station_pair(item, ref, sim, ref_nml, sim_nml):
                            logging.info("Skipping %s for station pair %s/%s/%s", name, item, ref, sim)
                            continue
                        try:
                            s, o = _load_pair(self, casedir, item, ref, sim, ref_nml, sim_nml)
                            ens = _ens_dim(s)
                            if ens is None:
                                logging.warning("Skipping %s for deterministic sim %s/%s/%s", name, item, ref, sim)
                                continue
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
                        except (FileNotFoundError, OSError) as exc:
                            io_errors.append(f"{item}/{ref}/{sim}: {exc}")
                        except (KeyError, ValueError) as exc:
                            logging.warning("%s skipped %s/%s/%s: %s", name, item, ref, sim, exc)
                    if io_errors:
                        raise FileNotFoundError(
                            f"{name} missing or unreadable preprocessed inputs: " + "; ".join(io_errors)
                        )
                    _emit(name, dir_path, item, ref, rows, option)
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
                for ref in _ref_sources(ref_nml, item):
                    rows: list[dict] = []
                    io_errors: list[str] = []
                    for sim in sims:
                        if _is_station_pair(item, ref, sim, ref_nml, sim_nml):
                            logging.info("Skipping %s for station pair %s/%s/%s", name, item, ref, sim)
                            continue
                        try:
                            s, o = _load_pair(self, casedir, item, ref, sim, ref_nml, sim_nml)
                            ens = _ens_dim(s)
                            if ens is None:
                                logging.warning("Skipping %s for deterministic sim %s/%s/%s", name, item, ref, sim)
                                continue
                            for thr in thrs:
                                tag = _threshold_tag_bare(thr)
                                probs, obs, m = _prob_and_obs(s, o, ens, thr)
                                oy = obs >= 0.5
                                n_pos = int(oy.sum())
                                n_neg = int((~oy).sum())
                                if obs.size == 0 or n_pos == 0 or n_neg == 0:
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
                        except (FileNotFoundError, OSError) as exc:
                            io_errors.append(f"{item}/{ref}/{sim}: {exc}")
                        except (KeyError, ValueError) as exc:
                            logging.warning("%s skipped %s/%s/%s: %s", name, item, ref, sim, exc)
                    if io_errors:
                        raise FileNotFoundError(
                            f"{name} missing or unreadable preprocessed inputs: " + "; ".join(io_errors)
                        )
                    _emit(name, dir_path, item, ref, rows, option)
        finally:
            gc.collect()
