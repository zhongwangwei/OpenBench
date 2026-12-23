"""Skill vs. Lead Time multi-model comparison figure."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from openbench.visualization._figure_io import save_figure
from openbench.visualization._rc_isolation import with_isolated_rc

_ZERO_REF_METRICS = frozenset({"bias", "ETS", "HSS", "ACC", "BSS", "Persistence_SS", "NSE", "KGE", "KGESS"})
_ONE_REF_METRICS = frozenset({"FBI", "Spread_Skill_Ratio"})


@with_isolated_rc
def make_scenarios_comparison_Lead_Time_Skill(csv_path: str, item: str, ref_source: str, option: dict | None = None):
    """Plot multi-model skill decay curves versus forecast lead time from a Lead_Time_Skill CSV."""
    opts = option or {}
    df = pd.read_csv(csv_path)
    if df.empty:
        return []
    out_dir = os.path.dirname(csv_path)
    fmt = str(opts.get("saving_format", "jpg")).lstrip(".")
    dpi = int(opts.get("dpi", 300))
    written: list[str] = []

    for metric, group in df.groupby("Metric", sort=True):
        valid = group[np.isfinite(group["Value"])]
        if valid.empty:
            continue
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for model, mdf in valid.groupby("Model", sort=True):
            mdf = mdf.sort_values("Lead_Hours")
            ax.plot(mdf["Lead_Hours"], mdf["Value"], marker="o", linewidth=2.0, markersize=6, label=str(model))
        if metric in _ZERO_REF_METRICS:
            ax.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)
        elif metric in _ONE_REF_METRICS:
            ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xlabel("Lead Time (hours)")
        ax.set_ylabel(str(metric))
        ax.set_title(f"{item} vs. {ref_source} — {metric} by Lead Time")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(frameon=False)
        fig.tight_layout()
        out_path = os.path.join(out_dir, f"Lead_Time_Skill_{item}_{ref_source}_{metric}.{fmt}")
        save_figure(fig, out_path, dpi=dpi)
        plt.close(fig)
        written.append(out_path)
    return written
