import math
from openbench.visualization._rc_isolation import with_isolated_rc  # noqa: E402
from openbench.visualization._figure_io import save_figure
from openbench.util.filenames import filename_component

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib import colors, rcParams

from openbench.util.converttype import Convert_Type
from openbench.visualization._geo_axes import add_rivers, configure_geo_axis

from openbench.util._nc_paths import open_nc_dataset


def get_index(vmin, vmax, colormap):
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        raise ValueError(f"Non-finite colorbar limits: vmin={vmin}, vmax={vmax}")
    if vmax < vmin:
        vmin, vmax = vmax, vmin
    if vmax == vmin:
        vmin, vmax = float(vmin) - 0.5, float(vmax) + 0.5

    def get_ticks(vmin, vmax):
        span = vmax - vmin
        if 2 >= span > 1:
            colorbar_ticks = 0.2
        elif 5 >= span > 2:
            colorbar_ticks = 0.5
        elif 10 >= span > 5:
            colorbar_ticks = 1
        elif 100 >= span > 10:
            colorbar_ticks = 5
        elif 200 >= span > 100:
            colorbar_ticks = 20
        elif 500 >= span > 200:
            colorbar_ticks = 50
        elif 1000 >= span > 500:
            colorbar_ticks = 100
        elif 2000 >= span > 1000:
            colorbar_ticks = 200
        elif span > 2000:
            colorbar_ticks = 10 ** math.floor(math.log10(span)) / 2
        elif span < 0.2:
            colorbar_ticks = 10 ** math.floor(math.log10(span)) / 2
        else:
            colorbar_ticks = 0.10
        return colorbar_ticks

    colorbar_ticks = get_ticks(vmin, vmax)
    ticks = matplotlib.ticker.MultipleLocator(base=colorbar_ticks)
    mticks = ticks.tick_values(vmin=vmin, vmax=vmax)
    decimals = max(2, -math.floor(math.log10(colorbar_ticks)) + 1)
    tol = 1e-12 * max(1.0, abs(float(vmin)), abs(float(vmax)))
    rounded: list[float] = []
    for tick in mticks:
        val = round(float(tick), decimals)
        if vmin - tol <= val <= vmax + tol and (not rounded or val > rounded[-1]):
            rounded.append(val)
    mticks = rounded

    cmap = matplotlib.colormaps.get_cmap(colormap)
    bnd = np.arange(vmin, vmax + colorbar_ticks / 2, colorbar_ticks / 2)
    if len(bnd) < 2:
        bnd = np.linspace(vmin, vmax, 11)
    elif len(bnd) > cmap.N:
        bnd = np.linspace(vmin, vmax, min(21, cmap.N))
    if len(mticks) < 2 or len(mticks) > 15:
        mticks = [round(float(t), decimals) for t in np.linspace(vmin, vmax, 6)]
    norm = colors.BoundaryNorm(bnd, cmap.N)
    return mticks, norm, bnd


@with_isolated_rc
def map(file, method_name, data_sources, ilon, ilat, data, title, main_nml, option):
    option = option.copy()
    font = {"family": option["font"]}
    matplotlib.rc("font", **font)

    params = {
        "axes.labelsize": option["labelsize"],
        "grid.linewidth": 0.2,
        "font.size": option["labelsize"],
        "xtick.labelsize": option["xtick"],
        "xtick.direction": "out",
        "ytick.labelsize": option["ytick"],
        "ytick.direction": "out",
        "savefig.bbox": "tight",
        "axes.unicode_minus": False,
        "text.usetex": False,
    }
    rcParams.update(params)

    fig = plt.figure(figsize=(option["x_wise"], option["y_wise"]))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

    if not option["cmap"]:
        option["cmap"] = "coolwarm"
    mticks, norm, bnd = get_index(option["vmin"], option["vmax"], option["cmap"])

    extent = (ilon[0], ilon[-1], ilat[0], ilat[-1])

    origin = "lower" if ilat[0] < ilat[-1] else "upper"

    if option["show_method"] == "interpolate":
        lon, lat = np.meshgrid(ilon, ilat)
        if "intercepts" in title:
            cs = ax.contourf(lon, lat, data, cmap=option["cmap"], extend=option["extend"])
        else:
            cs = ax.contourf(lon, lat, data, levels=bnd, cmap=option["cmap"], norm=norm, extend=option["extend"])
    else:
        if "intercepts" in title:
            cs = ax.imshow(data, cmap=option["cmap"], extent=extent, origin=origin)
        else:
            cs = ax.imshow(
                data, cmap=option["cmap"], vmin=option["vmin"], vmax=option["vmax"], extent=extent, origin=origin
            )
        # cs = ax.imshow(data, cmap=option['cmap'], vmin=option['vmin'], vmax=option['vmax'], extent=extent, origin=origin)

    coastline = cfeature.NaturalEarthFeature("physical", "coastline", "50m", edgecolor="0.6", facecolor="none")
    ax.add_feature(cfeature.LAND, facecolor="0.9")
    ax.add_feature(coastline, linewidth=0.6)
    ax.add_feature(cfeature.LAKES, alpha=1, facecolor="white", edgecolor="white")
    add_rivers(ax, option)
    configure_geo_axis(
        ax,
        option,
        (main_nml["min_lon"], main_nml["max_lon"], main_nml["min_lat"], main_nml["max_lat"]),
        gridline_kwargs={"linestyle": ":", "linewidth": 0.5, "color": "grey", "alpha": 0.8},
        basin_mask=main_nml.get("basin_mask"),
    )
    ax.set_adjustable("datalim")
    ax.set_aspect("equal", adjustable="box")

    if option["title"] is None:
        option["title"] = f"Mann-Kendall Test Results ({title})"
    ax.set_xlabel(option["xticklabel"], fontsize=option["xtick"] + 1, labelpad=20)
    ax.set_ylabel(option["yticklabel"], fontsize=option["ytick"] + 1, labelpad=40)
    ax.set_title(option["title"], fontsize=option["title_size"])

    if not option["colorbar_position_set"]:
        pos = ax.get_position()  # .bounds
        left, right, bottom, width, height = pos.x0, pos.x1, pos.y0, pos.width, pos.height
        if option["colorbar_position"] == "horizontal":
            if len(option["xticklabel"]) == 0:
                cbaxes = fig.add_axes([left + width / 6, bottom - 0.12, width / 3 * 2, 0.04])
            else:
                cbaxes = fig.add_axes([left + width / 6, bottom - 0.17, width / 3 * 2, 0.04])
        else:
            cbaxes = fig.add_axes([right + 0.05, bottom, 0.03, height])
    else:
        cbaxes = fig.add_axes(
            [option["colorbar_left"], option["colorbar_bottom"], option["colorbar_width"], option["colorbar_height"]]
        )

    cb = fig.colorbar(
        cs,
        cax=cbaxes,
        ticks=mticks,
        spacing="uniform",
        label=option["colorbar_label"],
        orientation=option["colorbar_position"],
    )
    cb.solids.set_edgecolor("face")
    file2 = file[:-3]
    save_figure(
        fig,
        f"{file2}_{filename_component(title)}.{option['saving_format']}",
        format=f"{option['saving_format']}",
        dpi=option["dpi"],
    )
    plt.close(fig)


def make_Partial_Least_Squares_Regression(
    file, method_name, data_sources, main_nml, statistic_nml, option
):  # outpath, source
    option = option.copy()

    info = {
        "best_n_components": "both",
        "coefficients": "both",
        "intercepts": "both",
        "p_values": "neither",
        "r_squared": "neither",
        "anomaly": "both",
    }
    nX = statistic_nml[f"{data_sources[0]}_nX"]
    with open_nc_dataset(xr.open_dataset, f"{file}") as _ds:
        ds = _ds.load()
    ds = Convert_Type.convert_nc(ds)
    ilat = ds.lat.values
    ilon = ds.lon.values

    for var in ds.data_vars:
        if var not in ["best_n_components", "r_squared"]:
            for x in range(nX):
                data = ds[var][x]
                fvar = f"{var}_X{x + 1}"

                option["extend"] = info[var]
                if var == "p_values":
                    option["vmin"], option["vmax"] = 0, 1
                else:
                    option["vmin"], option["vmax"] = (
                        math.floor(data.min(skipna=True).values),
                        math.ceil(data.max(skipna=True).values),
                    )
                map(file, method_name, data_sources, ilon, ilat, data, fvar, main_nml, option)
        else:
            data = ds[var]
            fvar = var

            option["extend"] = info[var]
            if var == "r_squared":
                option["vmin"], option["vmax"] = 0, 1
            else:
                option["vmin"], option["vmax"] = (
                    math.floor(data.min(skipna=True).values),
                    math.ceil(data.max(skipna=True).values),
                )
            map(file, method_name, data_sources, ilon, ilat, data, fvar, main_nml, option)
