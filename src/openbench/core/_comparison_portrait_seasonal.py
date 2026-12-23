"""Portrait Plot seasonal comparison scenario."""

from __future__ import annotations

import gc
import logging
import os
import sys

import numpy as np
import xarray as xr
from joblib import delayed

from openbench.core._comparison_helpers import (
    _apply_pairwise_valid_mask,
    _atomic_text_writer,
    _finite_reduced_value,
    _load_station_pair,
    _station_evaluation_frame,
)
from openbench.core._comparison_stations import ensure_redraw_group
from openbench.data.station_missing import StationDataUnavailable
from openbench.core._comparison_portrait_calculations import (
    process_portrait_metric,
    process_portrait_score,
)
from openbench.core.registry import metrics_for_variable
from openbench.util.converttype import Convert_Type
from openbench.util.names import select_data_array

from openbench.util._nc_paths import open_nc_dataset


_ANNUAL_CYCLE_SCORES = {"nPhaseScore", "nSeasonalityScore"}


def _has_finite_pair(s, o) -> bool:
    return bool(np.isfinite(np.asarray(s)).any() and np.isfinite(np.asarray(o)).any())


def _select_season_pair(s, o, season: str):
    s_season = s.sel(time=s["time.season"] == season)
    o_season = o.sel(time=o["time.season"] == season)
    if s_season.sizes.get("time", 0) == 0 or o_season.sizes.get("time", 0) == 0:
        raise StationDataUnavailable(f"No {season} station data")
    s_season, o_season = _apply_pairwise_valid_mask(s_season, o_season)
    if not _has_finite_pair(s_season, o_season):
        raise StationDataUnavailable(f"No valid {season} station pairs")
    return s_season, o_season


def _nan_or_reduced(values, *, reducer, plot, item, ref_source, sim_source, variable):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).any():
        return np.nan
    return _finite_reduced_value(
        values,
        reducer=reducer,
        plot=plot,
        item=item,
        ref_source=ref_source,
        sim_source=sim_source,
        variable=variable,
    )


def _format_portrait_value(value):
    return "nan" if not np.isfinite(value) else f"{value:.2f}"


def _comparison_callable(name: str):
    """Resolve monkeypatch-friendly callables from openbench.core.comparison."""
    comparison = sys.modules.get("openbench.core.comparison")
    if comparison is not None and hasattr(comparison, name):
        return getattr(comparison, name)
    raise AttributeError(f"openbench.core.comparison.{name} is not available")


def _station_portrait_values(
    handler, basedir, item, ref_source, sim_source, ref_nml, sim_nml, metrics, selected_metrics, scores
):
    """Load each station once and retain the original statistic-major table order."""
    ref_varname = ref_nml[item][f"{ref_source}_varname"] or item
    sim_varname = sim_nml[item][f"{sim_source}_varname"] or item
    stations = _station_evaluation_frame(
        basedir, item, ref_source, sim_source, kind="metrics" if selected_metrics else "scores"
    )
    seasons = ("DJF", "MAM", "JJA", "SON")
    columns = [(name, process_portrait_metric if name in selected_metrics else None) for name in metrics]
    columns.extend((name, process_portrait_score) for name in scores)
    for name, calculate in columns:
        if calculate is not None and not hasattr(handler, name):
            kind = "metric" if calculate is process_portrait_metric else "score"
            raise ValueError(f"No such {kind}: {name}")

    def process_station(row):
        try:
            s, o = _load_station_pair(
                handler,
                basedir,
                item,
                ref_source,
                sim_source,
                row,
                ref_varname,
                sim_varname,
                ref_nml=ref_nml,
                sim_nml=sim_nml,
            )
        except StationDataUnavailable as exc:
            logging.debug("Station %s has no seasonal data: %s", row["ID"], exc)
            return np.nan

        values = np.full((len(columns), len(seasons)), np.nan)
        for j, season in enumerate(seasons):
            try:
                sim, obs = _select_season_pair(s, o, season)
            except StationDataUnavailable as exc:
                logging.debug("Station %s has no %s data: %s", row["ID"], season, exc)
                continue
            for i, (name, calculate) in enumerate(columns):
                if calculate is None:
                    continue
                try:
                    values[i, j] = calculate(
                        handler, basedir, item, ref_source, sim_source, name, sim, obs, allow_empty=True
                    )
                except StationDataUnavailable as exc:
                    logging.debug("Station %s has no %s/%s value: %s", row["ID"], name, season, exc)
        return values

    ensure_redraw_group(basedir, item, ref_source)
    results = handler._run_parallel_or_serial(
        (delayed(process_station)(row) for _, row in stations.iterrows()), item=item
    )
    table = np.empty((len(results), len(columns), len(seasons)))
    for index, result in enumerate(results):
        # One missing station marks every statistic and season unavailable.
        table[index] = result
    for i, (name, calculate) in enumerate(columns):
        if calculate is None:
            yield from ("N/A",) * len(seasons)
            continue
        is_metric = calculate is process_portrait_metric
        for j, season in enumerate(seasons):
            values = table[:, i, j]
            if is_metric:
                finite = values[np.isfinite(values)]
                if finite.size > 2:
                    low, high = np.percentile(finite, [5, 95])
                    values = np.where((values >= low) & (values <= high), values, np.nan)
            value = _nan_or_reduced(
                values,
                reducer="median" if is_metric else "mean",
                plot="Portrait Plot seasonal",
                item=item,
                ref_source=ref_source,
                sim_source=sim_source,
                variable=f"{name}_{season}",
            )
            yield _format_portrait_value(value)


class PortraitSeasonalComparisonMixin:
    def scenarios_Portrait_Plot_seasonal_comparison(
        self, basedir, sim_nml, ref_nml, evaluation_items, scores, metrics, option
    ):
        try:
            annual_cycle_scores = [score for score in scores if score in _ANNUAL_CYCLE_SCORES]
            if annual_cycle_scores:
                logging.warning(
                    "Portrait Plot seasonal: annual-cycle score(s) %s require all 12 months and are undefined "
                    "for three-month DJF/MAM/JJA/SON subsets; affected cells are written as N/A and shown in "
                    "grey, not as zero scores.",
                    ", ".join(annual_cycle_scores),
                )
            dir_path = os.path.join(basedir, "comparisons", "Portrait_Plot_seasonal")
            os.makedirs(dir_path, exist_ok=True)

            output_file_path = os.path.join(dir_path, "Portrait_Plot_seasonal.csv")
            with _atomic_text_writer(output_file_path) as output_file:
                output_file.write("Item\t")
                output_file.write("Reference\t")
                output_file.write("Simulation\t")

                for metric in metrics:
                    output_file.write(f"{metric}_DJF\t")
                    output_file.write(f"{metric}_MAM\t")
                    output_file.write(f"{metric}_JJA\t")
                    output_file.write(f"{metric}_SON\t")

                for score in scores:
                    output_file.write(f"{score}_DJF\t")
                    output_file.write(f"{score}_MAM\t")
                    output_file.write(f"{score}_JJA\t")
                    output_file.write(f"{score}_SON\t")

                output_file.write("\n")

                for evaluation_item in evaluation_items:
                    selected_metrics = metrics_for_variable(evaluation_item, metrics)
                    if not selected_metrics and not scores:
                        continue
                    logging.info(f"now processing the evaluation item: {evaluation_item}")
                    sim_sources = sim_nml["general"][f"{evaluation_item}_sim_source"]
                    ref_sources = ref_nml["general"][f"{evaluation_item}_ref_source"]
                    if isinstance(sim_sources, str):
                        sim_sources = [sim_sources]
                    if isinstance(ref_sources, str):
                        ref_sources = [ref_sources]

                    for ref_source in ref_sources:
                        for i, sim_source in enumerate(sim_sources):
                            try:
                                output_file.write(f"{evaluation_item}\t")
                                output_file.write(f"{ref_source}\t")
                                output_file.write(f"{sim_source}\t")
                                ref_data_type = ref_nml[f"{evaluation_item}"][f"{ref_source}_data_type"]
                                sim_data_type = sim_nml[f"{evaluation_item}"][f"{sim_source}_data_type"]

                                if ref_data_type == "stn" or sim_data_type == "stn":
                                    for value in _station_portrait_values(
                                        self,
                                        basedir,
                                        evaluation_item,
                                        ref_source,
                                        sim_source,
                                        ref_nml,
                                        sim_nml,
                                        metrics,
                                        selected_metrics,
                                        scores,
                                    ):
                                        output_file.write(f"{value}\t")
                                else:
                                    ref_varname = ref_nml[f"{evaluation_item}"][f"{ref_source}_varname"]
                                    sim_varname = sim_nml[f"{evaluation_item}"][f"{sim_source}_varname"]
                                    if sim_varname is None or sim_varname == "":
                                        sim_varname = evaluation_item
                                    if ref_varname is None or ref_varname == "":
                                        ref_varname = evaluation_item

                                    ref_path = self._ref_data_path(
                                        basedir, evaluation_item, ref_source, ref_varname, sim_source
                                    )
                                    sim_path = os.path.join(
                                        basedir,
                                        "data",
                                        f"{evaluation_item}_sim_{sim_source}_{sim_varname}.nc",
                                    )

                                    with open_nc_dataset(xr.open_dataset, ref_path) as ref_ds:
                                        o = select_data_array(ref_ds, ref_varname).load()
                                    with open_nc_dataset(xr.open_dataset, sim_path) as sim_ds:
                                        s = select_data_array(sim_ds, sim_varname).load()
                                    o = Convert_Type.convert_nc(o)
                                    s = Convert_Type.convert_nc(s)

                                    o = o.where(np.isfinite(o), np.nan)
                                    s = s.where(np.isfinite(s), np.nan)
                                    # Align time axes safely. The previous code did an unconditional
                                    # s["time"] = o["time"], which (a) raises when lengths differ and
                                    # (b) silently pairs values against wrong timestamps when lengths
                                    # match but coords are offset. Use inner-join intersect instead.
                                    if s.sizes.get("time") != o.sizes.get("time") or not np.array_equal(
                                        s["time"].values, o["time"].values
                                    ):
                                        s, o = xr.align(s, o, join="inner")

                                    s, o = _apply_pairwise_valid_mask(s, o)

                                    s_DJF = s.sel(time=s["time.season"] == "DJF")
                                    o_DJF = o.sel(time=o["time.season"] == "DJF")
                                    s_MAM = s.sel(time=s["time.season"] == "MAM")
                                    o_MAM = o.sel(time=o["time.season"] == "MAM")
                                    s_JJA = s.sel(time=s["time.season"] == "JJA")
                                    o_JJA = o.sel(time=o["time.season"] == "JJA")
                                    s_SON = s.sel(time=s["time.season"] == "SON")
                                    o_SON = o.sel(time=o["time.season"] == "SON")

                                    for metric in metrics:
                                        if metric not in selected_metrics:
                                            output_file.write("N/A\t" * 4)
                                            continue
                                        if hasattr(self, metric):
                                            k = process_portrait_metric(
                                                self,
                                                basedir,
                                                evaluation_item,
                                                ref_source,
                                                sim_source,
                                                metric,
                                                s_DJF,
                                                o_DJF,
                                                vkey="_DJF",
                                            )
                                            kk_str = f"{k:.2f}" if not np.isnan(k) else "N/A"
                                            output_file.write(f"{kk_str}\t")

                                            k = process_portrait_metric(
                                                self,
                                                basedir,
                                                evaluation_item,
                                                ref_source,
                                                sim_source,
                                                metric,
                                                s_MAM,
                                                o_MAM,
                                                vkey="_MAM",
                                            )
                                            kk_str = f"{k:.2f}" if not np.isnan(k) else "N/A"
                                            output_file.write(f"{kk_str}\t")

                                            k = process_portrait_metric(
                                                self,
                                                basedir,
                                                evaluation_item,
                                                ref_source,
                                                sim_source,
                                                metric,
                                                s_JJA,
                                                o_JJA,
                                                vkey="_JJA",
                                            )
                                            kk_str = f"{k:.2f}" if not np.isnan(k) else "N/A"
                                            output_file.write(f"{kk_str}\t")

                                            k = process_portrait_metric(
                                                self,
                                                basedir,
                                                evaluation_item,
                                                ref_source,
                                                sim_source,
                                                metric,
                                                s_SON,
                                                o_SON,
                                                vkey="_SON",
                                            )
                                            kk_str = f"{k:.2f}" if not np.isnan(k) else "N/A"
                                            output_file.write(f"{kk_str}\t")
                                        else:
                                            raise ValueError(f"No such metric: {metric}")

                                    for score in scores:
                                        if hasattr(self, score):
                                            k = process_portrait_score(
                                                self,
                                                basedir,
                                                evaluation_item,
                                                ref_source,
                                                sim_source,
                                                score,
                                                s_DJF,
                                                o_DJF,
                                                vkey="_DJF",
                                                allow_empty=True,
                                            )
                                            kk_str = f"{k:.2f}" if not np.isnan(k) else "N/A"
                                            output_file.write(f"{kk_str}\t")

                                            k = process_portrait_score(
                                                self,
                                                basedir,
                                                evaluation_item,
                                                ref_source,
                                                sim_source,
                                                score,
                                                s_MAM,
                                                o_MAM,
                                                vkey="_MAM",
                                                allow_empty=True,
                                            )
                                            kk_str = f"{k:.2f}" if not np.isnan(k) else "N/A"
                                            output_file.write(f"{kk_str}\t")

                                            k = process_portrait_score(
                                                self,
                                                basedir,
                                                evaluation_item,
                                                ref_source,
                                                sim_source,
                                                score,
                                                s_JJA,
                                                o_JJA,
                                                vkey="_JJA",
                                                allow_empty=True,
                                            )
                                            kk_str = f"{k:.2f}" if not np.isnan(k) else "N/A"
                                            output_file.write(f"{kk_str}\t")

                                            k = process_portrait_score(
                                                self,
                                                basedir,
                                                evaluation_item,
                                                ref_source,
                                                sim_source,
                                                score,
                                                s_SON,
                                                o_SON,
                                                vkey="_SON",
                                                allow_empty=True,
                                            )
                                            kk_str = f"{k:.2f}" if not np.isnan(k) else "N/A"
                                            output_file.write(f"{kk_str}\t")
                                        else:
                                            raise ValueError(f"No such score: {score}")
                                output_file.write("\n")
                            finally:
                                pass  # Memory cleanup handled at method level

            _comparison_callable("make_scenarios_comparison_Portrait_Plot_seasonal")(
                output_file_path, self.casedir, evaluation_items, scores, metrics, option
            )
        finally:
            gc.collect()
