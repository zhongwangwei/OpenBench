"""Probe a few MPAS snapshots with python -m tests.test_dynamic_edge_scalar FILE ... [--field NAME]."""

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data.coordinates import edge_scalar_issue, with_cell_coordinates
from openbench.data.mpas_discovery import read_xtime
from openbench.util._nc_paths import open_nc_dataset, open_nc_header
from tests.test_horizontal_geometry import processor
from tests.test_mesh_edges import edges


def _snapshots(tmp_path):
    ds = edges().rename(time="Time")
    ds["bdyMaskEdge"] = ("nEdges", [1, 0, 0, 0])
    ds["u"] = ds.T_2M.assign_attrs(long_name="Horizontal normal velocity at edges")
    ds["multilevel"] = ds.T_2M.expand_dims(nVertLevels=2)
    ds["xtime"] = ("Time", ["2001-01-01_00:00:00", "2001-01-02_00:00:00"])
    paths = [tmp_path / f"history.2001-01-0{i + 1}.nc" for i in range(2)]
    for i, path in enumerate(paths):
        ds.isel(Time=[i]).to_netcdf(path)
    return paths


def test_dynamic_scalar_series_and_remapping(tmp_path):
    paths = _snapshots(tmp_path)
    field = _verify(paths, "T_2M")
    np.testing.assert_array_equal(field.valid, [False, False, True, True])
    result = processor().remap_data(field.to_dataset())
    assert result.attrs["openbench_regrid_backend"] == "nearest_edge"
    np.testing.assert_array_equal(result.T_2M[:, 0, 2], [np.nan, 7])
    assert result.T_2M[:, 0, 0].isnull().all()


def test_probe_does_not_promote_ambiguous_fields_or_changed_ids(tmp_path):
    paths = _snapshots(tmp_path)
    for name in ("u", "multilevel"):
        with pytest.raises(ValueError, match="edge"):
            _verify(paths, name)
    with netCDF4.Dataset(paths[1], "a") as nc:
        nc["indexToEdgeID"][0] += 1
    with pytest.raises(ValueError, match="indexToEdgeID"):
        _verify(paths, "T_2M")


def test_mpas_normal_wind_after_level_selection_without_attributes(tmp_path):
    data = edges().rename(T_2M="u")
    data.u.attrs.clear()
    selected = data.expand_dims(nVertLevels=2).isel(nVertLevels=0, drop=True)
    with pytest.raises(ValueError, match="directional edge"):
        processor().check_coordinate(with_cell_coordinates(selected).u)
    selected.rename(time="Time").to_netcdf(tmp_path / "history.nc")
    with netCDF4.Dataset(tmp_path / "history.nc") as nc:
        assert "directional edge" in dict(_inventory(nc))["u"]
    generic = selected.rename(nEdges="edge")
    processor().check_coordinate(with_cell_coordinates(generic).u)


def _inventory(nc):
    for name, var in nc.variables.items():
        if not {"Time", "nEdges"}.issubset(var.dimensions):
            continue
        reason = edge_scalar_issue(var, "nEdges")
        if not reason and (var.ndim != 2 or getattr(var.dtype, "kind", None) not in {"i", "u", "f"}):
            reason = "expected one numeric scalar per edge and time"
        yield name, reason


def _verify(paths, name):
    parts = []
    layouts = set()
    for path in paths:
        with open_nc_header(netCDF4.Dataset, path) as nc:
            reason = dict(_inventory(nc)).get(name, "not a time-dependent edge field")
            if reason:
                raise ValueError(f"{name}: {reason}")
            dates = read_xtime(nc, path)
        with open_nc_dataset(xr.open_dataset, path, decode_times=False) as ds:
            raw = with_cell_coordinates(ds, layouts=layouts)[name]
            for key in ("indexToEdgeID", "latEdge", "lonEdge"):
                if key not in raw.coords:
                    raise ValueError(f"Missing edge metadata: {key}")
            parts.append(raw.transpose("Time", "nEdges").rename(Time="time").assign_coords(time=dates).load())

    raw = xr.concat(parts, dim="time", coords="minimal", compat="equals", join="exact")
    clock = raw.indexes["time"]
    if len(clock) < 2 or not clock.is_unique or not clock.is_monotonic_increasing:
        raise ValueError("Expected at least two distinct increasing timestamps")
    proc = processor()
    field = proc.check_coordinate(raw)
    proc.station_list = pd.DataFrame({"ref_lat": field.lat.values, "ref_lon": field.lon.values})
    points, _ = proc._subset_grid_for_station_extraction(field.to_dataset(), "sim")
    keep = np.ones(raw.sizes["nEdges"], dtype=bool)
    if "valid" in raw.coords:
        keep &= raw.valid.values == 1
    if "bdyMaskEdge" in raw.coords:
        keep &= raw.bdyMaskEdge.values == 0
    np.testing.assert_array_equal(points.indexToEdgeID, raw.indexToEdgeID.values[keep])
    np.testing.assert_array_equal(points.time, raw.time)
    np.testing.assert_array_equal(points[name], raw.values[:, keep])
    if not (points[name].max("time") > points[name].min("time")).any():
        raise ValueError("No changing edge scalar values to verify")
    print(f"{name}: {len(clock)} timestamps, {keep.sum()}/{len(keep)} edges, {points[name].size} values checked")
    return field


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--field", help="Explicitly choose a verified physical scalar. Otherwise only list candidates.")
    args = parser.parse_args()
    if args.field:
        _verify(args.paths, args.field)
    else:
        for source in args.paths:
            with open_nc_header(netCDF4.Dataset, source) as dataset:
                entries = [f"{key}: {reason or 'review physical meaning'}" for key, reason in _inventory(dataset)]
                print(source, entries or "no time-dependent edge fields")
