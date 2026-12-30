"""Skill vs. Lead Time comparison for multi-lead rolling forecasts."""

from __future__ import annotations

import gc
import os
import re
import sys

import numpy as np
import pandas as pd
import xarray as xr

from openbench.core._comparison_helpers import (
    _grid_score_mean,
    _station_evaluation_frame,
    _write_csv_atomic,
)
from openbench.core.registry import result_unit_kind
from openbench.data.unit import UnitProcessing
from openbench.util._nc_paths import open_nc_dataset
from openbench.util.converttype import Convert_Type
from openbench.util.names import select_data_array

_LEAD_WINDOW_RE = re.compile(r"^(?P<base>.+?)_(?P<start>\d+(?:p\d+)?)h_(?P<end>\d+(?:p\d+)?)h$", re.IGNORECASE)
_LEAD_HOUR_RE = re.compile(r"^(?P<base>.+?)_(?P<lead>\d+(?:p\d+)?)h$", re.IGNORECASE)

FORECAST_COMPARISON_ITEMS = frozenset(
    {
        "Lead_Time_Skill",
        "Performance_Diagram",
        "Threshold_Skill",
        "FSS_Scale",
        "Reliability_Diagram",
        "Rank_Histogram",
        "ROC_Curve",
    }
)


def _as_list(value):
    return value if isinstance(value, list) else [value]


def _parse_hour_token(token: str) -> float:
    return float(str(token).lower().replace("p", "."))


def parse_lead_label(label: str) -> tuple[str, float, str] | None:
    """Parse ``<model>_<start>h_<end>h`` or ``<model>_<lead>h`` into ``(base, lead_hours, display)``."""
    text = str(label)
    if match := _LEAD_WINDOW_RE.match(text):
        start_h = _parse_hour_token(match.group("start"))
        end_h = _parse_hour_token(match.group("end"))
        return match.group("base"), 0.5 * (start_h + end_h), f"{start_h:g}-{end_h:g}h"
    if match := _LEAD_HOUR_RE.match(text):
        lead_h = _parse_hour_token(match.group("lead"))
        return match.group("base"), lead_h, f"{lead_h:g}h"
    return None


def _grid_metric_mean(
    handler,
    casedir: str,
    item: str,
    ref_source: str,
    sim_source: str,
    ref_varname: str,
    metric: str,
    *,
    mass_weight_cache: dict[str, xr.DataArray] | None = None,
    result_attrs: dict | None = None,
) -> float:
    path = os.path.join(casedir, "metrics", f"{item}_ref_{ref_source}_sim_{sim_source}_{metric}.nc")
    with open_nc_dataset(xr.open_dataset, path) as ds_file:
        ds = Convert_Type.convert_nc(ds_file.load())
    weight = getattr(handler, "weight", "none").lower()
    da = ds[metric]
    if result_attrs is not None:
        result_attrs.update(da.attrs)
    if weight == "area" and "lat" in da.coords:
        weights = np.cos(np.deg2rad(da.lat))
        return float(da.weighted(weights).mean(skipna=True).values)
    if weight == "mass":
        ref_path = handler._ref_data_path(casedir, item, ref_source, ref_varname, sim_source)
        flux_weights = mass_weight_cache.get(ref_path) if mass_weight_cache is not None else None
        if flux_weights is None:
            with open_nc_dataset(xr.open_dataset, ref_path) as o_file:
                o = Convert_Type.convert_nc(select_data_array(o_file, ref_varname, item).load())
            flux_weights = np.abs(o.mean("time"))
            if mass_weight_cache is not None:
                mass_weight_cache[ref_path] = flux_weights
        area_weights = np.cos(np.deg2rad(ds.lat))
        combined_weights = area_weights * flux_weights
        normalized_weights = combined_weights / combined_weights.sum()
        return float(da.weighted(normalized_weights.fillna(0)).mean(skipna=True).values)
    return float(da.mean(skipna=True).values)


def _lead_unit(metric, grid_unit, ref_unit, item):
    kind = result_unit_kind(metric)
    if kind not in {"input", "squared"}:
        return kind if kind in {"%", "d"} else ""
    if grid_unit:
        return grid_unit
    if not ref_unit or str(ref_unit).strip().lower() in {"unknown", "none", "unitless", "-", "1"}:
        return ""
    unit = UnitProcessing.display_unit(ref_unit, item)
    return f"({unit})^2" if kind == "squared" else unit


def _comparison_callable(name: str):
    comparison = sys.modules.get("openbench.core.comparison")
    if comparison is not None and hasattr(comparison, name):
        return getattr(comparison, name)
    raise AttributeError(f"openbench.core.comparison.{name} is not available")


class LeadTimeSkillComparisonMixin:
    def scenarios_Lead_Time_Skill_comparison(
        self, casedir, sim_nml, ref_nml, evaluation_items, scores, metrics, option
    ):
        try:
            dir_path = os.path.join(casedir, "comparisons", "Lead_Time_Skill")
            os.makedirs(dir_path, exist_ok=True)
            targets = [("metric", name) for name in (metrics or ())] + [("score", name) for name in (scores or ())]
            if not targets:
                raise ValueError("Lead_Time_Skill comparison requires at least one metric or score")

            for evaluation_item in evaluation_items:
                sim_sources = _as_list(sim_nml["general"][f"{evaluation_item}_sim_source"])
                ref_sources = _as_list(ref_nml["general"][f"{evaluation_item}_ref_source"])
                parsed = [(s, parse_lead_label(s)) for s in sim_sources]
                lead_sources = [(s, info) for s, info in parsed if info is not None]
                if not lead_sources:
                    continue

                for ref_source in ref_sources:
                    ref_data_type = ref_nml[evaluation_item][f"{ref_source}_data_type"]
                    ref_varname = ref_nml[evaluation_item][f"{ref_source}_varname"]
                    ref_unit = ref_nml[evaluation_item].get(f"{ref_source}_varunit")
                    mass_weight_cache: dict[str, xr.DataArray] = {}
                    rows = []
                    for sim_source, (base_model, lead_h, lead_label) in lead_sources:
                        sim_data_type = sim_nml[evaluation_item][f"{sim_source}_data_type"]
                        is_stn = ref_data_type == "stn" or sim_data_type == "stn"
                        for kind, name in targets:
                            attrs: dict = {}
                            try:
                                if is_stn:
                                    try:
                                        frame = _station_evaluation_frame(
                                            casedir,
                                            evaluation_item,
                                            ref_source,
                                            sim_source,
                                            kind="scores" if kind == "score" else "metrics",
                                        )
                                    except ValueError:
                                        frame = _station_evaluation_frame(
                                            casedir,
                                            evaluation_item,
                                            ref_source,
                                            sim_source,
                                            kind="scores" if kind == "score" else "metrics",
                                            use_common=False,
                                        )
                                    val = float(frame[name].mean(skipna=True)) if name in frame.columns else np.nan
                                elif kind == "score":
                                    val = float(
                                        _grid_score_mean(
                                            self,
                                            casedir,
                                            evaluation_item,
                                            ref_source,
                                            sim_source,
                                            ref_varname,
                                            name,
                                            mass_weight_cache=mass_weight_cache,
                                        )
                                    )
                                else:
                                    val = _grid_metric_mean(
                                        self,
                                        casedir,
                                        evaluation_item,
                                        ref_source,
                                        sim_source,
                                        ref_varname,
                                        name,
                                        mass_weight_cache=mass_weight_cache,
                                        result_attrs=attrs,
                                    )
                            except (FileNotFoundError, KeyError, OSError):
                                val = np.nan
                            rows.append(
                                {
                                    "Model": base_model,
                                    "Sim_Source": sim_source,
                                    "Lead_Hours": lead_h,
                                    "Lead_Label": lead_label,
                                    "Metric": name,
                                    "Kind": kind,
                                    "Value": val,
                                    "Unit": _lead_unit(name, attrs.get("units"), ref_unit, evaluation_item),
                                }
                            )
                    if not rows:
                        continue
                    df = pd.DataFrame(rows).sort_values(["Metric", "Model", "Lead_Hours"])
                    csv_path = os.path.join(dir_path, f"Lead_Time_Skill_{evaluation_item}_{ref_source}.csv")
                    _write_csv_atomic(df, csv_path, index=False)
                    _comparison_callable("make_scenarios_comparison_Lead_Time_Skill")(
                        csv_path, evaluation_item, ref_source, option
                    )
        finally:
            gc.collect()
