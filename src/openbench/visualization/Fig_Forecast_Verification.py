"""Forecast verification comparison figures."""

from __future__ import annotations

import logging
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from openbench.visualization._figure_io import save_figure
from openbench.visualization._rc_isolation import with_isolated_rc

_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
_FBI_LINES = (0.3, 0.5, 0.8, 1.0, 1.3, 1.5, 2.0, 3.0, 5.0)
_THRESHOLD_METRICS = ("ETS", "CSI", "HSS", "POD", "FAR", "FBI")
_ZERO_LINES = frozenset({"ETS", "HSS"})
_ONE_LINES = frozenset({"FBI"})


_ALLOWED_MISSING_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})


def _read_verification_csv(csv_path: str) -> pd.DataFrame:
    """Read verification CSV keeping ``Model`` / ``Threshold_Tag`` as raw strings and rejecting corrupt numbers."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    for col in df.columns:
        if col in ("Model", "Threshold_Tag"):
            continue
        raw = df[col].astype(str)
        stripped = raw.str.strip()
        is_missing = stripped.str.lower().isin(_ALLOWED_MISSING_TOKENS)
        numeric = pd.to_numeric(stripped.mask(is_missing, np.nan), errors="coerce")
        bad = (~is_missing) & (~np.isfinite(numeric.to_numpy(dtype=float)))
        if bad.any():
            bad_pos = int(np.flatnonzero(bad.to_numpy())[0])
            bad_val = raw.iloc[bad_pos]
            raise ValueError(f"Invalid numeric value {bad_val!r} in {csv_path} column {col!r} at row {bad_pos + 2}")
        df[col] = numeric
    return df


def _apply_options(option: dict | None) -> tuple[str, int]:
    opts = {key: value for key, value in (option or {}).items() if value is not None}
    if opts.get("font_family"):
        matplotlib.rcParams["font.family"] = opts["font_family"]
    if opts.get("font_size") is not None:
        matplotlib.rcParams["font.size"] = float(opts["font_size"])
    fmt = str(opts.get("saving_format", "jpg")).lstrip(".")
    dpi = int(opts.get("dpi", 300))
    return fmt, dpi


def _figure_size(width: float, height: float) -> tuple[float, float]:
    # These templates have no size options and are laid out for 12-point text.
    scale = max(1.0, matplotlib.rcParams["font.size"] / 12)
    return width * scale, height * scale


def _model_colors(models: list[str]) -> dict[str, tuple]:
    cmap = matplotlib.colormaps["tab10"]
    return {m: cmap(i % 10) for i, m in enumerate(models)}


def _threshold_groups(df: pd.DataFrame) -> list[tuple[float, str, str, pd.DataFrame]]:
    """Group by numeric Threshold and disambiguate colliding Threshold_Tag or %g labels."""
    raw_groups = [(float(thr), tdf) for thr, tdf in df.groupby("Threshold", sort=True)]
    tag_counts: dict[str, int] = {}
    label_counts: dict[str, int] = {}
    for thr, tdf in raw_groups:
        tag = str(tdf["Threshold_Tag"].iloc[0])
        lbl = f"{thr:g}"
        tag_counts[tag] = tag_counts.get(tag, 0) + 1
        label_counts[lbl] = label_counts.get(lbl, 0) + 1
    candidates: list[tuple[float, str, str, pd.DataFrame]] = []
    high_tag_counts: dict[str, int] = {}
    high_lbl_counts: dict[str, int] = {}
    for thr, tdf in raw_groups:
        tag = str(tdf["Threshold_Tag"].iloc[0])
        lbl = f"{thr:g}"
        if tag_counts[tag] > 1:
            tag = f"thr{thr:.17g}".replace("-", "neg").replace(".", "p")
        if label_counts[lbl] > 1:
            lbl = f"{thr:.17g}"
        high_tag_counts[tag] = high_tag_counts.get(tag, 0) + 1
        high_lbl_counts[lbl] = high_lbl_counts.get(lbl, 0) + 1
        candidates.append((thr, tag, lbl, tdf))
    seen_tags: dict[str, int] = {}
    seen_lbls: dict[str, int] = {}
    result: list[tuple[float, str, str, pd.DataFrame]] = []
    for thr, tag, lbl, tdf in candidates:
        if high_tag_counts[tag] > 1:
            idx = seen_tags.get(tag, 0) + 1
            seen_tags[tag] = idx
            tag = f"{tag}_{idx}"
        if high_lbl_counts[lbl] > 1:
            idx = seen_lbls.get(lbl, 0) + 1
            seen_lbls[lbl] = idx
            lbl = f"{lbl} (#{idx})"
        result.append((thr, tag, lbl, tdf))
    return result


@with_isolated_rc
def make_scenarios_comparison_Performance_Diagram(
    csv_path: str, item: str, ref_source: str, option: dict | None = None
) -> list[str]:
    """Roebber Performance Diagram (SR vs POD with CSI contours and FBI bias lines)."""
    df = _read_verification_csv(csv_path)
    if df.empty:
        return []
    if not (np.isfinite(df["SR"].to_numpy(dtype=float)) & np.isfinite(df["POD"].to_numpy(dtype=float))).any():
        logging.warning("Skipping Performance_Diagram for %s/%s: no finite SR/POD values", item, ref_source)
        return []
    fmt, dpi = _apply_options(option)
    out_dir = os.path.dirname(csv_path)

    fig, ax = plt.subplots(figsize=_figure_size(7.0, 6.5))
    sr_grid = np.linspace(0.005, 1.0, 200)
    pod_grid = np.linspace(0.005, 1.0, 200)
    xx, yy = np.meshgrid(sr_grid, pod_grid)
    csi_field = 1.0 / (1.0 / xx + 1.0 / yy - 1.0)
    levels = np.arange(0.1, 1.0, 0.1)
    cf = ax.contourf(xx, yy, csi_field, levels=np.arange(0.0, 1.01, 0.1), cmap="Greys", alpha=0.22)
    cs = ax.contour(xx, yy, csi_field, levels=levels, colors="#555555", linewidths=0.7)
    ax.clabel(cs, inline=True, fontsize="small", fmt="%.1f")
    _ = cf

    for bias in _FBI_LINES:
        x_end = min(1.0, 1.0 / bias)
        y_end = min(1.0, bias)
        ax.plot([0.0, x_end], [0.0, y_end], linestyle="--", color="#777777", linewidth=0.8, alpha=0.75)
        ax.text(
            x_end,
            y_end + 0.012 if y_end >= 1.0 else y_end,
            f" {bias:g}",
            fontsize="x-small",
            color="#444444",
            va="bottom" if y_end >= 1.0 else "center",
            ha="center" if y_end >= 1.0 else "left",
            clip_on=False,
        )

    models = sorted(df["Model"].astype(str).unique())
    thresholds = sorted(df["Threshold"].unique())
    colors = _model_colors(models)
    thr_markers = {t: _MARKERS[i % len(_MARKERS)] for i, t in enumerate(thresholds)}

    for _, row in df.iterrows():
        sr_val = row["SR"]
        pod_val = row["POD"]
        if not (np.isfinite(sr_val) and np.isfinite(pod_val)):
            continue
        model = str(row["Model"])
        thr = row["Threshold"]
        ax.scatter(
            sr_val,
            pod_val,
            color=colors[model],
            marker=thr_markers[thr],
            s=85,
            edgecolor="black",
            linewidth=0.6,
            zorder=5,
            clip_on=False,
        )

    model_handles = [
        plt.Line2D(
            [0], [0], marker="o", color="w", label=m, markerfacecolor=colors[m], markeredgecolor="black", markersize=8
        )
        for m in models
    ]
    thr_handles = [
        plt.Line2D(
            [0],
            [0],
            marker=thr_markers[t],
            color="w",
            label="≥ " + str(float(t)).removesuffix(".0"),
            markerfacecolor="#666666",
            markeredgecolor="black",
            markersize=7.5,
        )
        for t in thresholds
    ]
    leg1 = ax.legend(handles=model_handles, title="Model", loc="lower left", frameon=True, fontsize="small")
    ax.add_artist(leg1)
    ax.legend(handles=thr_handles, title="Threshold", loc="upper left", frameon=True, fontsize="small")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Success Ratio (1 − FAR)")
    ax.set_ylabel("Probability of Detection (POD)")
    ax.set_title(f"{item} vs. {ref_source} — Performance Diagram", pad=1.8 * matplotlib.rcParams["font.size"])
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"Performance_Diagram_{item}_{ref_source}.{fmt}")
    save_figure(fig, out_path, dpi=dpi)
    plt.close(fig)
    return [out_path]


@with_isolated_rc
def make_scenarios_comparison_Threshold_Skill(
    csv_path: str, item: str, ref_source: str, option: dict | None = None
) -> list[str]:
    """2x3 multi-threshold skill curves (ETS, CSI, HSS, POD, FAR, FBI)."""
    df = _read_verification_csv(csv_path)
    if df.empty:
        return []
    if not any(np.isfinite(df[m].to_numpy(dtype=float)).any() for m in _THRESHOLD_METRICS if m in df.columns):
        logging.warning("Skipping Threshold_Skill for %s/%s: no finite metric values", item, ref_source)
        return []
    fmt, dpi = _apply_options(option)
    out_dir = os.path.dirname(csv_path)
    models = sorted(df["Model"].astype(str).unique())
    colors = _model_colors(models)

    thrs = df["Threshold"].to_numpy(dtype=float)
    pos_thrs = thrs[np.isfinite(thrs) & (thrs > 0)]
    use_log = bool(
        pos_thrs.size == np.isfinite(thrs).sum() and pos_thrs.size > 0 and pos_thrs.max() / pos_thrs.min() >= 10.0
    )

    fig, axes = plt.subplots(2, 3, figsize=_figure_size(12.5, 7.2), sharex=True)
    for ax, metric in zip(axes.ravel(), _THRESHOLD_METRICS, strict=True):
        for model in models:
            mdf = df[df["Model"].astype(str) == model].sort_values("Threshold")
            ax.plot(
                mdf["Threshold"],
                mdf[metric],
                marker="o",
                linewidth=1.8,
                markersize=5,
                color=colors[model],
                label=model,
            )
        if metric in _ZERO_LINES:
            ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
        elif metric in _ONE_LINES:
            ax.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
        if use_log:
            ax.set_xscale("log")
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.grid(True, linestyle=":", alpha=0.5)
    for ax in axes[1]:
        ax.set_xlabel("Threshold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    bottom = 0.0
    for columns in range(min(len(labels), 5), 0, -1):
        legend = fig.legend(handles, labels, loc="lower center", ncol=columns, frameon=False)
        box = legend.get_window_extent().transformed(fig.transFigure.inverted())
        if box.width <= 0.98 or columns == 1:
            bottom = box.y1
            break
        legend.remove()
    fig.suptitle(f"{item} vs. {ref_source} — Multi-Threshold Skill", y=0.98)
    fig.tight_layout(rect=(0.0, bottom, 1.0, 0.94))
    out_path = os.path.join(out_dir, f"Threshold_Skill_{item}_{ref_source}.{fmt}")
    save_figure(fig, out_path, dpi=dpi)
    plt.close(fig)
    return [out_path]


@with_isolated_rc
def make_scenarios_comparison_FSS_Scale(
    csv_path: str, item: str, ref_source: str, option: dict | None = None
) -> list[str]:
    """FSS vs neighborhood window scale curves, one figure per threshold tag."""
    df = _read_verification_csv(csv_path)
    if df.empty:
        return []
    fmt, dpi = _apply_options(option)
    out_dir = os.path.dirname(csv_path)
    written: list[str] = []

    for _thr_val, tag, thr_label, tdf in _threshold_groups(df):
        if not np.isfinite(tdf["FSS"].to_numpy(dtype=float)).any():
            logging.warning("Skipping FSS_Scale for %s/%s (%s): no finite FSS values", item, ref_source, tag)
            continue
        models = sorted(tdf["Model"].astype(str).unique())
        colors = _model_colors(models)
        useful = tdf["FSS_Useful"].dropna()
        fig, ax = plt.subplots(figsize=_figure_size(7.5, 4.8))
        for model in models:
            mdf = tdf[tdf["Model"].astype(str) == model].sort_values("Window")
            ax.plot(
                mdf["Window"],
                mdf["FSS"],
                clip_on=False,
                zorder=3,
                marker="o",
                linewidth=2.0,
                markersize=5.5,
                color=colors[model],
                label=model,
            )
        if not useful.empty and np.isfinite(useful.iloc[0]):
            ax.axhline(
                float(useful.iloc[0]),
                color="#444444",
                linestyle="--",
                linewidth=1.1,
                label="useful skill (0.5 + f₀/2)",
            )
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("Neighborhood Window (grid cells)")
        ax.set_ylabel("Fractions Skill Score (FSS)")
        ax.set_title(f"{item} vs. {ref_source} — FSS vs. Scale (≥ {thr_label})")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(frameon=False)
        fig.tight_layout()
        out_path = os.path.join(out_dir, f"FSS_Scale_{item}_{ref_source}_{tag}.{fmt}")
        save_figure(fig, out_path, dpi=dpi)
        plt.close(fig)
        written.append(out_path)
    return written


@with_isolated_rc
def make_scenarios_comparison_Reliability_Diagram(
    csv_path: str, item: str, ref_source: str, option: dict | None = None
) -> list[str]:
    """Reliability diagram with sharpness histogram, one figure per threshold tag."""
    df = _read_verification_csv(csv_path)
    if df.empty:
        return []
    fmt, dpi = _apply_options(option)
    out_dir = os.path.dirname(csv_path)
    written: list[str] = []

    for _thr_val, tag, thr_label, tdf in _threshold_groups(df):
        if not (
            np.isfinite(tdf["Forecast_Probability"].to_numpy(dtype=float))
            & np.isfinite(tdf["Observed_Frequency"].to_numpy(dtype=float))
        ).any():
            logging.warning(
                "Skipping Reliability_Diagram for %s/%s (%s): no finite probability/frequency values",
                item,
                ref_source,
                tag,
            )
            continue
        models = sorted(tdf["Model"].astype(str).unique())
        colors = _model_colors(models)
        clim_series = tdf["Climatology"].dropna()
        clim = float(clim_series.iloc[0]) if not clim_series.empty else float("nan")

        fig = plt.figure(figsize=_figure_size(7.0, 6.8), constrained_layout=True)
        gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.14)
        ax_top = fig.add_subplot(gs[0])
        ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

        ax_top.plot([0.0, 1.0], [0.0, 1.0], color="#444444", linestyle="--", linewidth=1.0, label="Perfect reliability")
        if np.isfinite(clim):
            ax_top.axhline(clim, color="#888888", linestyle=":", linewidth=1.0, label=f"Climatology ({clim:.2f})")
            xs = np.array([0.0, 1.0])
            ax_top.plot(xs, 0.5 * (xs + clim), color="#888888", linestyle="-.", linewidth=0.9, label="No skill")

        for model in models:
            mdf = tdf[tdf["Model"].astype(str) == model].sort_values("Bin_Lower")
            valid = mdf.dropna(subset=["Forecast_Probability", "Observed_Frequency"])
            if not valid.empty:
                ax_top.plot(
                    valid["Forecast_Probability"],
                    valid["Observed_Frequency"],
                    clip_on=False,
                    zorder=3,
                    marker="o",
                    linewidth=2.0,
                    markersize=5.5,
                    color=colors[model],
                    label=model,
                )

        ax_top.set_xlim(0.0, 1.0)
        ax_top.set_ylim(0.0, 1.0)
        ax_top.set_ylabel("Observed Frequency")
        ax_top.set_title(f"{item} vs. {ref_source} — Reliability Diagram (≥ {thr_label})")
        ax_top.grid(True, linestyle=":", alpha=0.5)
        ax_top.legend(frameon=False, fontsize="small", loc="upper left")
        ax_top.tick_params(labelbottom=False)

        n_models = max(len(models), 1)
        max_count = 0
        for i, model in enumerate(models):
            mdf = tdf[tdf["Model"].astype(str) == model].dropna(subset=["Count"]).sort_values("Bin_Lower")
            if mdf.empty:
                continue
            centers = 0.5 * (mdf["Bin_Lower"].to_numpy(dtype=float) + mdf["Bin_Upper"].to_numpy(dtype=float))
            width = 0.08 / n_models
            offset = (i - 0.5 * (n_models - 1)) * width
            counts = mdf["Count"].to_numpy(dtype=float)
            max_count = max(max_count, int(counts.max()))
            ax_bot.bar(centers + offset, counts, width=width * 0.9, color=colors[model], alpha=0.8, label=model)
        if max_count > 0:
            ax_bot.set_yscale("log")
        ax_bot.set_xlabel("Forecast Probability")
        ax_bot.set_ylabel("Count")
        ax_bot.grid(True, linestyle=":", alpha=0.5, axis="y")

        out_path = os.path.join(out_dir, f"Reliability_Diagram_{item}_{ref_source}_{tag}.{fmt}")
        save_figure(fig, out_path, dpi=dpi)
        plt.close(fig)
        written.append(out_path)
    return written


@with_isolated_rc
def make_scenarios_comparison_Rank_Histogram(
    csv_path: str, item: str, ref_source: str, option: dict | None = None
) -> list[str]:
    """Talagrand rank histogram, one subplot per ensemble model."""
    df = _read_verification_csv(csv_path)
    if df.empty:
        return []
    if not np.isfinite(df["Frequency"].to_numpy(dtype=float)).any():
        logging.warning("Skipping Rank_Histogram for %s/%s: no finite Frequency values", item, ref_source)
        return []
    fmt, dpi = _apply_options(option)
    out_dir = os.path.dirname(csv_path)
    models = sorted(df["Model"].astype(str).unique())
    colors = _model_colors(models)

    n = len(models)
    ncols = 2 if n == 4 else min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=_figure_size(4.6 * ncols, 3.8 * nrows), squeeze=False)
    for ax, model in zip(axes.ravel(), models, strict=False):
        mdf = df[df["Model"].astype(str) == model].sort_values("Rank")
        expected = float(mdf["Expected"].iloc[0])
        ax.bar(mdf["Rank"], mdf["Frequency"], color=colors[model], edgecolor="black", linewidth=0.5, alpha=0.85)
        ranks = mdf["Rank"].to_numpy()
        # Keep both endpoint ranks and thin labels only, never the bars.
        tick_space = max(2, ax.xaxis.get_tick_space())
        if len(ranks) > 2 * tick_space:
            ranks = ranks[np.linspace(0, len(ranks) - 1, min(6, tick_space), dtype=int)]
        ax.set_xticks(ranks)
        ax.axhline(expected, color="#444444", linestyle="--", linewidth=1.1, label=f"Uniform ({expected:.3f})")
        ax.set_xlabel("Rank")
        ax.set_ylabel("Frequency")
        ax.set_title(model)
        ax.legend(frameon=False, fontsize="small")
        ax.grid(True, linestyle=":", alpha=0.4, axis="y")
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)

    fig.suptitle(f"{item} vs. {ref_source} — Rank Histogram", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path = os.path.join(out_dir, f"Rank_Histogram_{item}_{ref_source}.{fmt}")
    save_figure(fig, out_path, dpi=dpi)
    plt.close(fig)
    return [out_path]


@with_isolated_rc
def make_scenarios_comparison_ROC_Curve(
    csv_path: str, item: str, ref_source: str, option: dict | None = None
) -> list[str]:
    """ROC curve with AUC legend, one figure per threshold tag."""
    df = _read_verification_csv(csv_path)
    if df.empty:
        return []
    fmt, dpi = _apply_options(option)
    out_dir = os.path.dirname(csv_path)
    written: list[str] = []

    for _thr_val, tag, thr_label, tdf in _threshold_groups(df):
        auc_by_model = tdf.groupby("Model")["AUC"].first().dropna()
        tdf = tdf[tdf["Model"].isin(auc_by_model.index)].dropna(subset=["POFD", "POD"])
        if tdf.empty:
            logging.warning("Skipping ROC_Curve for %s/%s (%s): no finite AUC/curve values", item, ref_source, tag)
            continue
        models = sorted(tdf["Model"].astype(str).unique())
        colors = _model_colors(models)

        fig, ax = plt.subplots(figsize=_figure_size(6.4, 6.0))
        ax.plot([0.0, 1.0], [0.0, 1.0], color="#666666", linestyle="--", linewidth=1.0, label="No skill")
        for model in models:
            mdf = tdf[tdf["Model"] == model].sort_values(["POFD", "POD"])
            auc = float(auc_by_model[model])
            pts_xy = list(zip(mdf["POFD"].to_numpy(dtype=float), mdf["POD"].to_numpy(dtype=float), strict=True))
            if not any(abs(x) < 1e-12 and abs(y) < 1e-12 for x, y in pts_xy):
                pts_xy.insert(0, (0.0, 0.0))
            if not any(abs(x - 1.0) < 1e-12 and abs(y - 1.0) < 1e-12 for x, y in pts_xy):
                pts_xy.append((1.0, 1.0))
            xs = [p[0] for p in pts_xy]
            ys = [p[1] for p in pts_xy]
            ax.plot(
                xs,
                ys,
                clip_on=False,
                zorder=3,
                marker="o",
                linewidth=2.0,
                markersize=4.5,
                color=colors[model],
                label=f"{model} (AUC={auc:.3f})",
            )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("POFD (False Alarm Rate)")
        ax.set_ylabel("POD (Hit Rate)")
        ax.set_title(f"{item} vs. {ref_source} — ROC Curve (≥ {thr_label})")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        out_path = os.path.join(out_dir, f"ROC_Curve_{item}_{ref_source}_{tag}.{fmt}")
        save_figure(fig, out_path, dpi=dpi)
        plt.close(fig)
        written.append(out_path)
    return written
