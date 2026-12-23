"""Selected model levels are reconstructed using MPAS's own Cartesian weights."""

import numpy as np
import pytest
import xarray as xr

from openbench.data.mpas_wind import reconstruct_wind


@pytest.fixture
def fields():
    mesh = xr.Dataset(
        {
            "latCell": ("nCells", [0.0, np.pi / 4, 0.0], {"units": "rad"}),
            "lonCell": ("nCells", [0.0, np.pi / 2, 0.0], {"units": "rad"}),
            "latEdge": ("nEdges", [0.0, 0.0, 0.0, 0.0], {"units": "rad"}),
            "lonEdge": ("nEdges", [0.0, 1.0, 2.0, 3.0], {"units": "rad"}),
            "indexToCellID": ("nCells", [1, 2, 3]),
            "indexToEdgeID": ("nEdges", [42, 43, 44, 45]),
            "edgesOnCell": (("nCells", "maxEdges"), [[1, 2, 3, 0], [2, 1, 3, 0], [0, 0, 0, 0]]),
            "nEdgesOnCell": ("nCells", [3, 3, 0]),
            "bdyMaskCell": ("nCells", [0, 0, 1]),
            "coeffs_reconstruct": (
                ("nCells", "maxEdges", "R3"),
                np.tile(np.vstack([np.eye(3), [np.nan] * 3]), (3, 1, 1)),
            ),
        }
    )
    history = mesh.drop_vars(["bdyMaskCell", "coeffs_reconstruct"]).copy(deep=True)
    history["u"] = (
        ("Time", "nEdges", "nVertLevels"),
        np.array([[[0, 2], [0, 5], [0, 7], [0, np.nan]], [[0, 2], [0, np.nan], [0, 7], [0, 1]]]),
        {"units": "m s-1"},
    )
    return history.assign_coords(Time=[6, 12]), mesh


def test_reconstruct_at_explicit_model_level(fields):
    ds = reconstruct_wind(*fields, level=1)
    np.testing.assert_allclose(ds.uReconstructZonal, [[5, -5, np.nan], [np.nan] * 3])
    np.testing.assert_allclose(ds.uReconstructMeridional, [[7, 5 / np.sqrt(2), np.nan], [np.nan] * 3])
    np.testing.assert_array_equal(ds.Time, [6, 12])
    np.testing.assert_array_equal(ds.indexToCellID, [1, 2, 3])
    assert ds.uReconstructZonal.attrs["units"] == "m s-1"
    assert ds.attrs["level_index"] == 1


@pytest.mark.parametrize("key", ["indexToCellID", "indexToEdgeID", "latCell", "lonEdge", "edgesOnCell", "nEdgesOnCell"])
def test_mismatch(fields, key):
    history, mesh = fields
    history[key].values.flat[0] += 1
    with pytest.raises(ValueError, match=key):
        reconstruct_wind(history, mesh, level=0)


@pytest.mark.parametrize("level", [-1, 2, True, 0.2])
def test_bad_level(fields, level):
    with pytest.raises(ValueError, match="level"):
        reconstruct_wind(*fields, level=level)


def test_invalid_weight_or_edge(fields):
    history, mesh = fields
    mesh.coeffs_reconstruct.values[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="coeffs"):
        reconstruct_wind(history, mesh, level=0)
    mesh.coeffs_reconstruct.values[0, 0, 0] = 1.0
    history.edgesOnCell.values[0, 0] = mesh.edgesOnCell.values[0, 0] = 0
    with pytest.raises(ValueError, match="edgesOnCell"):
        reconstruct_wind(history, mesh, level=0)


def test_duplicate_active_edge_is_not_counted_twice(fields):
    history, mesh = fields
    history.edgesOnCell.values[0, 0] = mesh.edgesOnCell.values[0, 0] = 2
    with pytest.raises(ValueError, match="edgesOnCell"):
        reconstruct_wind(history, mesh, level=0)


def test_integer_normal_velocity_and_timestamp(fields):
    history, mesh = fields
    history["u"] = history.u.fillna(0).astype("i2")
    history["xtime"] = ("Time", ["2004-01-01_06:00:00", "2004-01-01_12:00:00"])
    result = reconstruct_wind(history, mesh, level=1)
    np.testing.assert_array_equal(result.xtime, history.xtime)
    np.testing.assert_allclose(result.uReconstructZonal[0], [5, -5, np.nan])


@pytest.mark.parametrize("level", [-1, True, 1.2, None])
def test_yaml_rejects_invalid_wind_level(level):
    from openbench.config.loader import ConfigError, _build_simulation

    with pytest.raises(ConfigError, match="wind_level"):
        _build_simulation(
            {"test": {"model": "MPAS", "root_dir": "/tmp", "mpas": {"mesh_file": "mesh.nc", "wind_level": level}}}
        )


def test_wind_native_pipeline(tmp_path, fields):
    from types import SimpleNamespace

    from openbench.config.loader import _build_simulation
    from openbench.data.mpas import prepare_entry, scan_native

    history, mesh = fields
    mesh["areaCell"] = ("nCells", [1.0, 1.0, 1.0])
    mesh.to_netcdf(tmp_path / "mesh.init.nc")
    clock = np.arange("2001-01-01", "2002-01-02", dtype="datetime64[D]")
    history = history.isel(Time=[0] * len(clock)).drop_vars("Time")
    history["xtime"] = ("Time", [str(d) + "_00:00:00" for d in clock])
    history["u"].values[1::2, :, 1] *= -1
    for key, value in [("u10", 3.0), ("v10", 4.0)]:
        history[key] = (("Time", "nCells"), np.full((len(clock), 3), value), {"units": "m s-1"})
    history.to_netcdf(tmp_path / "history.2001.nc")
    project = SimpleNamespace(tim_res="Month", grid_res=None, years=[2001, 2001], output_dir=tmp_path / "out")
    east, north, speed = "Model_Level_Eastward_Wind", "Model_Level_Northward_Wind", "Model_Level_Wind_Speed"
    names = [east, north, speed, "Surface_Wind_Speed"]
    native = dict.fromkeys(names, "native")

    def prepare(mode, **kw):
        opts = {"mesh_file": "mesh.init.nc", "land_only": False, **kw}
        entry = _build_simulation({"test": {"model": "MPAS", "root_dir": str(tmp_path), "mpas": opts}})["test"]
        return prepare_entry(entry, project, names, mode=mode, station_vars=native)

    scanned = scan_native(tmp_path, tmp_path, "test", 0)
    assert "Surface_Wind_Speed" in scanned.variables and speed not in scanned.variables
    for mode in ("quick", "deep", "run"):
        with pytest.raises(ValueError, match="wind_level"):
            prepare(mode)
        with pytest.raises(ValueError, match="level"):
            prepare(mode, wind_level=2)
    prepare("quick", wind_level=1)
    prepare("deep", wind_level=1)
    assert not project.output_dir.exists()
    entry = prepare("run", wind_level=1)
    folder = project.output_dir / ".openbench-mpas" / entry.variables[speed]["sub_dir"]
    with xr.open_dataset(folder / "native_history_2001.nc") as result:
        for name in [east, north]:
            np.testing.assert_allclose(result[name][:, :2], 0, atol=1e-6)
        np.testing.assert_allclose(result[speed][:, 0], np.hypot(5, 7))
        np.testing.assert_allclose(result["Surface_Wind_Speed"][:, :2], 5)
        assert np.isnan(result[speed][:, 2]).all()
        assert result[speed].attrs["level_index"] == 1
    other = prepare("run", wind_level=0)
    assert other.variables[speed]["sub_dir"] != entry.variables[speed]["sub_dir"]


def test_masked_edge_padding_is_not_an_active_link(tmp_path, fields):
    from netCDF4 import Dataset

    from openbench.data.mpas_wind import WindStencil

    history, mesh = fields
    file = tmp_path / "edges.nc"
    mesh.to_netcdf(file, encoding={"edgesOnCell": {"_FillValue": 0}, "nEdgesOnCell": {"_FillValue": 0}})
    history.edgesOnCell.values[:, -1] = 99
    with Dataset(file) as source, xr.open_dataset(file) as decoded:
        for grid in (source, decoded):
            stencil = WindStencil(grid, 1)
            stencil.validate(history)
            bad = history.copy(deep=True)
            bad.edgesOnCell.values[0, 0] = 0
            with pytest.raises(ValueError, match="edgesOnCell"):
                stencil.validate(bad)
    with Dataset(file, "r+") as source:
        source["edgesOnCell"][0, 0] = 0
        with pytest.raises(ValueError, match="edgesOnCell"):
            WindStencil(source, 1)
