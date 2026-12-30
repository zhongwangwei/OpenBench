"""Skill vs. Lead Time multi-model comparison figure."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from openbench.visualization._figure_io import save_figure
from openbench.visualization._rc_isolation import with_isolated_rc
from openbench.visualization.Fig_toolbox import convert_unit

_ZERO_REF_METRICS = frozenset({"bias", "ETS", "HSS", "ACC", "BSS", "Persistence_SS", "NSE", "KGE", "KGESS"})
_ONE_REF_METRICS = frozenset({"FBI", "Spread_Skill_Ratio"})


def _lead_ticks(ax, valid):
    # Keep the numeric spacing, including window midpoints, even for irregular leads.
    labels = {}
    for hour, rows in valid.groupby("Lead_Hours", sort=True):
        names = rows["Lead_Label"].dropna().unique() if "Lead_Label" in rows else ()
        labels[hour] = "\n".join(map(str, names)) or f"{hour:g}"
    ticks = list(labels)
    ax.set_xticks(ticks, list(labels.values()))
    ax.figure.tight_layout()
    if len(ticks) < 3:
        return

    # Reserve both endpoints and measure the available space after layout.
    boxes = [label.get_window_extent() for label in ax.get_xticklabels()]
    gap = 4 * ax.figure.dpi / 72
    keep = [0]
    for i, box in enumerate(boxes[1:-1], 1):
        if boxes[keep[-1]].x1 + gap <= box.x0 and box.x1 + gap <= boxes[-1].x0:
            keep.append(i)
    keep.append(len(ticks) - 1)
    if len(keep) < len(ticks):
        ax.set_xticks([ticks[i] for i in keep], [labels[ticks[i]] for i in keep])


@with_isolated_rc
def make_scenarios_comparison_Lead_Time_Skill(csv_path: str, item: str, ref_source: str, option: dict | None = None):
    """Plot multi-model skill decay curves versus forecast lead time from a Lead_Time_Skill CSV."""
    opts = {key: value for key, value in (option or {}).items() if value is not None}
    df = pd.read_csv(csv_path)
    if df.empty:
        return []
    out_dir = os.path.dirname(csv_path)
    fmt = str(opts.get("saving_format", "jpg")).lstrip(".")
    dpi = int(opts.get("dpi", 300))
    plt.rc("font", family=opts.get("font_family", "DejaVu Sans"), size=opts.get("font_size", 12))
    written: list[str] = []

    for metric, group in df.groupby("Metric", sort=True):
        valid = group[np.isfinite(group["Value"])]
        if valid.empty:
            continue
        fig, ax = plt.subplots(figsize=(opts.get("x_wise", 7.5), opts.get("y_wise", 4.5)))
        for model, mdf in valid.groupby("Model", sort=True):
            mdf = mdf.sort_values("Lead_Hours")
            ax.plot(
                mdf["Lead_Hours"],
                mdf["Value"],
                marker="o",
                linewidth=opts.get("linewidth", 2.0),
                markersize=opts.get("markersize", 6),
                label=str(model),
            )
        if metric in _ZERO_REF_METRICS:
            ax.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)
        elif metric in _ONE_REF_METRICS:
            ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xlabel("Lead Time (hours)")
        name = str(metric).replace("_", " ")
        units = valid["Unit"].dropna().unique() if "Unit" in valid else []
        ax.set_ylabel(f"{name} ({convert_unit(units[0])})" if len(units) == 1 else name)
        ax.set_title(
            opts.get("title") or f"{item} vs. {ref_source} — {name} by Lead Time", fontsize=opts.get("titlesize", 14)
        )
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(frameon=False)
        _lead_ticks(ax, valid)
        out_path = os.path.join(out_dir, f"Lead_Time_Skill_{item}_{ref_source}_{metric}.{fmt}")
        save_figure(fig, out_path, dpi=dpi)
        plt.close(fig)
        written.append(out_path)
    return written
