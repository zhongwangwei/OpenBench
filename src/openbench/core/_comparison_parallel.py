"""Parallel Coordinates comparison scenario."""

from __future__ import annotations

import gc
import logging
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

from openbench.core._comparison_helpers import _finite_reduced_value, _station_evaluation_frame, _write_csv_atomic
from openbench.core.registry import metrics_for_variable
from openbench.util.converttype import Convert_Type
from openbench.util.names import select_data_array
from openbench.util.netcdf import write_file_atomic as _write_file_atomic

from openbench.util._nc_paths import open_nc_dataset


def _comparison_callable(name: str):
    """Resolve monkeypatch-friendly callables from openbench.core.comparison."""
    comparison = sys.modules.get("openbench.core.comparison")
    if comparison is not None and hasattr(comparison, name):
        return getattr(comparison, name)
    raise AttributeError(f"openbench.core.comparison.{name} is not available")


class ParallelCoordinatesComparisonMixin:
    def scenarios_Parallel_Coordinates_comparison(
        self, basedir, sim_nml, ref_nml, evaluation_items, scores, metrics, option
    ):
        try:
            dir_path = os.path.join(basedir, "comparisons", "Parallel_Coordinates")
            os.makedirs(dir_path, exist_ok=True)

            output_file_path = os.path.join(dir_path, "Parallel_Coordinates_evaluations.csv")

            def _write_evaluations_csv(tmp_output_file_path):
                with open(tmp_output_file_path, "w", encoding="utf-8") as output_file:
                    output_file.write("Item\t")
                    output_file.write("Reference\t")
                    output_file.write("Simulation\t")
                    for score in scores:
                        output_file.write(f"{score}\t")
                    for metric in metrics:
                        output_file.write(f"{metric}\t")
                    output_file.write("\n")

                    for evaluation_item in evaluation_items:
                        selected_metrics = metrics_for_variable(evaluation_item, metrics)
                        if not selected_metrics and not scores:
                            continue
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
                                        ref_varname = ref_nml[f"{evaluation_item}"][f"{ref_source}_varname"]
                                        sim_varname = sim_nml[f"{evaluation_item}"][f"{sim_source}_varname"]
                                        if sim_varname is None or sim_varname == "":
                                            sim_varname = evaluation_item
                                        if ref_varname is None or ref_varname == "":
                                            ref_varname = evaluation_item

                                        score_df = (
                                            _station_evaluation_frame(
                                                basedir, evaluation_item, ref_source, sim_source, kind="scores"
                                            )
                                            if scores
                                            else None
                                        )
                                        metric_df = (
                                            _station_evaluation_frame(
                                                basedir, evaluation_item, ref_source, sim_source, kind="metrics"
                                            )
                                            if selected_metrics
                                            else None
                                        )

                                        for score in scores:
                                            kk = _finite_reduced_value(
                                                score_df[score].values,
                                                reducer="mean",
                                                plot="Parallel Coordinates",
                                                item=evaluation_item,
                                                ref_source=ref_source,
                                                sim_source=sim_source,
                                                variable=score,
                                            )
                                            kk_str = f"{kk:.2f}"
                                            output_file.write(f"{kk_str}\t")

                                        for metric in metrics:
                                            if metric not in selected_metrics:
                                                output_file.write("N/A\t")
                                                continue
                                            metric_values = metric_df[metric].replace([np.inf, -np.inf], np.nan)
                                            finite_count = np.isfinite(metric_values).sum()
                                            if finite_count > 2:
                                                q_low, q_high = metric_values.quantile([0.05, 0.95])
                                                metric_values = metric_values.where(
                                                    (metric_values >= q_low) & (metric_values <= q_high), np.nan
                                                )

                                            kk = _finite_reduced_value(
                                                metric_values.values,
                                                reducer="median",
                                                plot="Parallel Coordinates",
                                                item=evaluation_item,
                                                ref_source=ref_source,
                                                sim_source=sim_source,
                                                variable=metric,
                                            )
                                            kk_str = f"{kk:.2f}"
                                            output_file.write(f"{kk_str}\t")

                                        output_file.write("\n")
                                    else:
                                        # Only mass weighting needs the source flux. Reduce it once
                                        # while the file is open, retaining just the 2-D weight field.
                                        mass_weights = None
                                        if scores and self.weight.lower() == "mass":
                                            ref_varname = (
                                                ref_nml[evaluation_item].get(f"{ref_source}_varname") or evaluation_item
                                            )
                                            ref_path = self._ref_data_path(
                                                basedir, evaluation_item, ref_source, ref_varname, sim_source
                                            )
                                            with open_nc_dataset(xr.open_dataset, ref_path, chunks="auto") as ref_ds:
                                                ref = Convert_Type.convert_nc(select_data_array(ref_ds, ref_varname))
                                                mass_weights = np.abs(ref.mean("time")).load()
                                                mass_weights = (mass_weights * np.cos(np.deg2rad(ref.lat))).fillna(0)

                                        for score in scores:
                                            score_path = os.path.join(
                                                self.casedir,
                                                "scores",
                                                f"{evaluation_item}_ref_{ref_source}_sim_{sim_source}_{score}.nc",
                                            )
                                            with open_nc_dataset(xr.open_dataset, score_path) as ds_file:
                                                ds = Convert_Type.convert_nc(ds_file.load())

                                            if self.weight.lower() == "area":
                                                weights = np.cos(np.deg2rad(ds[score].lat))
                                                kk = (
                                                    ds[score]
                                                    .where(np.isfinite(ds[score]), np.nan)
                                                    .weighted(weights)
                                                    .mean(skipna=True)
                                                    .values
                                                )
                                            elif mass_weights is not None:
                                                kk = (
                                                    ds[score]
                                                    .where(np.isfinite(ds[score]), np.nan)
                                                    .weighted(mass_weights)
                                                    .mean(skipna=True)
                                                    .values
                                                )
                                            else:
                                                kk = ds[score].mean(skipna=True).values

                                            kk = _finite_reduced_value(
                                                [kk],
                                                reducer="mean",
                                                plot="Parallel Coordinates",
                                                item=evaluation_item,
                                                ref_source=ref_source,
                                                sim_source=sim_source,
                                                variable=score,
                                            )
                                            kk_str = f"{kk:.2f}"
                                            output_file.write(f"{kk_str}\t")

                                        for metric in metrics:
                                            if metric not in selected_metrics:
                                                output_file.write("N/A\t")
                                                continue
                                            metric_path = os.path.join(
                                                self.casedir,
                                                "metrics",
                                                f"{evaluation_item}_ref_{ref_source}_sim_{sim_source}_{metric}.nc",
                                            )
                                            with open_nc_dataset(xr.open_dataset, metric_path) as ds_file:
                                                ds = Convert_Type.convert_nc(ds_file.load())
                                            ds = ds.where(np.isfinite(ds), np.nan)
                                            q_value = ds[metric].quantile([0.05, 0.95], dim=["lat", "lon"], skipna=True)
                                            ds = ds.where((ds >= q_value[0]) & (ds <= q_value[1]), np.nan)
                                            kk = _finite_reduced_value(
                                                [ds[metric].median(skipna=True).values],
                                                reducer="median",
                                                plot="Parallel Coordinates",
                                                item=evaluation_item,
                                                ref_source=ref_source,
                                                sim_source=sim_source,
                                                variable=metric,
                                            )
                                            kk_str = f"{kk:.2f}"
                                            output_file.write(f"{kk_str}\t")

                                        output_file.write("\n")
                                finally:
                                    pass  # Memory cleanup handled at method level

            _write_file_atomic(output_file_path, _write_evaluations_csv, suffix=".tmp.csv")

            # Drop only value columns that are entirely missing. Dropping columns
            # with *any* NaN silently removed a metric for every item/simulation
            # when just one row could not produce it.
            df = pd.read_csv(output_file_path, sep="	", header=0)
            all_missing_value_columns = [
                column for column in [*scores, *metrics] if column in df.columns and df[column].isna().all()
            ]
            if all_missing_value_columns:
                logging.warning(
                    "Dropping Parallel Coordinates columns with no finite values: %s",
                    ", ".join(all_missing_value_columns),
                )
                df = df.drop(columns=all_missing_value_columns)
            # If scores or metrics were dropped, then remove the corresponding entries.
            scores = [score for score in scores if score in df.columns]
            metrics = [metric for metric in metrics if metric in df.columns]

            output_file_path1 = os.path.join(dir_path, "Parallel_Coordinates_evaluations_remove_nan.csv")
            _write_csv_atomic(df, output_file_path1, sep="\t", index=False)

            _comparison_callable("make_scenarios_comparison_parallel_coordinates")(
                output_file_path1, self.casedir, evaluation_items, scores, metrics, option
            )
        finally:
            gc.collect()  # Final cleanup for the entire method
