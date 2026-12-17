"""Grid maps must use the same converted values for colour limits and rendering."""

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr


@pytest.mark.parametrize(
    "name,custom,expected,needs_quantiles",
    [
        ("bias", False, (-2, 4), True),
        ("RMSE", False, (0, 4), True),
        ("LNSE", False, (-2, 1), True),
        ("correlation", False, (-1, 1), False),
        ("bias", True, (-5, 5), False),
        ("Overall_Score", False, (0, 1), False),
    ],
)
def test_grid_map_reads_one_field_once(tmp_path, monkeypatch, name, custom, expected, needs_quantiles):
    pytest.importorskip("cartopy")
    import openbench.visualization.Fig_Basic_Plot as basic

    score = name == "Overall_Score"
    folder = tmp_path / ("scores" if score else "metrics")
    folder.mkdir()
    path = folder / f"Runoff_ref_A_sim_B_{name}.nc"
    source = xr.DataArray(
        [[-1.8, 1.3], [np.nan, 3.9]], coords={"lat": [2.5, 3.5], "lon": [0.5, 1.5]}, dims=("lat", "lon"), name=name
    )
    source.to_netcdf(path)
    option = dict(
        vmin_max_on=custom, vmin=-5, vmax=5, cmap="viridis", font="DejaVu Sans", labelsize=10, xtick=8, ytick=8
    )
    renderer = SimpleNamespace(
        ref_varname="q",
        metrics=[] if score else [name],
        scores=[name] if score else [],
        fig_nml={"make_geo_plot_index": option},
        casedir=str(tmp_path),
        item="Runoff",
        ref_source="A",
        sim_source="B",
    )
    opened = []
    quantiles = []
    open_dataset, quantile = xr.open_dataset, xr.DataArray.quantile

    def count_open(filename, *args, **kwargs):
        opened.append(filename)
        return open_dataset(filename, *args, **kwargs)

    def count_quantile(data, *args, **kwargs):
        quantiles.append(data.name)
        return quantile(data, *args, **kwargs)

    def inspect_render_input(field, options):
        xr.testing.assert_identical(field, basic.Convert_Type.convert_nc(source))
        assert field.dtype == np.float32
        assert (options["vmin"], options["vmax"]) == expected
        raise RuntimeError("rendering stopped")

    monkeypatch.setattr(xr, "open_dataset", count_open)
    monkeypatch.setattr(xr.DataArray, "quantile", count_quantile)
    monkeypatch.setattr(basic, "downsample_for_plot", inspect_render_input)
    with pytest.raises(RuntimeError, match="rendering stopped"):
        basic.make_plot_index_grid(renderer)

    assert opened == [str(path)]
    assert quantiles == ([name] if needs_quantiles else [])
