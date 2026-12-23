from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from openbench.visualization import Fig_Basic_Plot as plots


@pytest.mark.parametrize("reference_coords", [True, False])
def test_station_maps_read_only_plot_columns_and_filter_each_field(tmp_path, monkeypatch, reference_coords):
    folder = tmp_path / "metrics"
    folder.mkdir()
    frame = pd.DataFrame(
        {
            "ID": list("abcd"),
            "sim_lon": [1, 2, 3, 4],
            "sim_lat": [5, 6, 7, 8],
            "ref_lon": [11, 12, 13, 14],
            "bias": [1.5, -999, 3, np.nan],
            "correlation": [np.inf, 0, 100000, -0.5],
            "Overall_Score": [0.75, np.nan, -np.inf, 0.5],
            "unrelated": ["unused"] * 4,
        }
    )
    if reference_coords:
        frame["ref_lat"] = frame.sim_lat + 10
    frame.to_csv(folder / "Runoff_stn_Ref_Sim_evaluations.csv", index=False)
    renderer = SimpleNamespace(
        casedir=str(tmp_path),
        item="Runoff",
        ref_source="Ref",
        sim_source="Sim",
        metrics=["bias", "correlation"],
        scores=["Overall_Score", "nSpatialScore"],
        fig_nml={"make_geo_plot_index": {}, "make_stn_plot_index": {"cmap": "viridis", "vmin_max_on": False}},
    )
    columns, maps = [], {}
    read = pd.read_csv

    def track(*args, **kwargs):
        df = read(*args, **kwargs)
        columns.append(set(df))
        return df

    def capture(_, x, y, values, cmap, norm, name, section, ticks, options):
        maps[name] = (x.tolist(), y.tolist(), values.tolist())

    monkeypatch.setattr(plots.pd, "read_csv", track)
    monkeypatch.setattr(plots, "plot_stn_map", capture)
    plots.make_plot_index_stn(renderer)
    offset = 10 if reference_coords else 0
    assert maps == {
        "bias": ([1 + offset, 3 + offset], [5 + offset, 7 + offset], [1.5, 3]),
        "correlation": ([2 + offset, 4 + offset], [6 + offset, 8 + offset], [0, -0.5]),
        "Overall_Score": ([1 + offset, 4 + offset], [5 + offset, 8 + offset], [0.75, 0.5]),
    }
    assert len(columns) == 1 and "unrelated" not in columns[0]
