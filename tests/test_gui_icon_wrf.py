"""Native grid cases must retain their own clock and geometry through GUI YAML."""

import numpy as np
import pytest
import xarray as xr
import yaml

from tests.conftest import require_qt_widgets

require_qt_widgets()

from openbench.config.adapter import simulation_file_layout  # noqa: E402
from openbench.config.loader import _build_simulation  # noqa: E402
from openbench.gui.config_manager import ConfigManager  # noqa: E402
from openbench.gui.controller import WizardController  # noqa: E402
from openbench.gui.pages.page_sim_data import PageSimData, _scan_local_cases  # noqa: E402


@pytest.mark.parametrize(
    "model,step,prefix", [("ICON", 1, "icon_d2_"), ("WRF", 3, "wrfout_d01_"), ("CWRF", 3, "wrfout_d01_")]
)
def test_native_scan_yaml_roundtrip(qapp, tmp_path, model, step, prefix):
    hours = (["time"], np.arange(4) * step, {"units": "hours since 2001-01-01"})
    if model == "ICON":
        ds = xr.Dataset(
            {"T_2M": (("time", "ncells"), np.ones((4, 3)))},
            coords={
                "time": hours,
                "clat": ("ncells", [0.1, 0.2, 0.3], {"units": "radian"}),
                "clon": ("ncells", [1.0, 1.1, 1.2], {"units": "radian"}),
            },
        )
    else:
        dims = ("south_north", "west_east")
        y, x = np.indices((3, 4))
        ds = xr.Dataset(
            {
                "XLAT": (dims, y + x * 0.1),
                "XLONG": (dims, x + y * 0.1),
                "T2": (("Time", *dims), np.ones((4, 3, 4))),
                "XTIME": ("Time", hours[1], hours[2]),
            },
            attrs={"DX": 9000, "DY": 9000},
        )
        if model == "CWRF":
            ds = ds.drop_vars(["XLAT", "XLONG"]).rename(T2="T2M")
            ds["Q2M"] = ds["AT2M"] = ds.T2M
            ds.attrs.update(MAP_PROJ=1, CEN_LAT=35, CEN_LON=110, STAND_LON=110, TRUELAT1=30, TRUELAT2=60)
    ds.to_netcdf(tmp_path / f"{prefix}20010101.nc")
    [(label, root, pattern)], metadata = _scan_local_cases(str(tmp_path))
    meta = metadata[label]
    assert meta["model"] == model
    manager = ConfigManager()
    controller = WizardController()
    name = "Surface_Air_Temperature"
    controller._config["evaluation_items"] = {name: True}
    page = PageSimData(controller)
    assert model in page._model_names
    page._add_case_row(
        label,
        root,
        pattern,
        checked=True,
        model_name=model,
        scan_metadata=meta,
        files=meta["files"],
        variable_overrides=meta["variable_overrides"],
    )
    for _ in range(2):
        assert page._cases[0]["model_combo"].currentData() == model
        assert name in page._get_available_variables()
        page.save_to_config()
        cfg = yaml.safe_load(manager.generate_config_yaml(controller.config))
        entry = _build_simulation(cfg["simulation"])[label]
        assert entry.model == model and entry.grid_res is None
        assert entry.prefix == prefix and not entry.suffix
        assert entry.data_type == "grid" and entry.data_groupby == meta["data_groupby"]
        assert entry.tim_res == ("Hour" if step == 1 else "3Hour")
        layout = simulation_file_layout(entry, page._registry().get_model(model), name)
        assert layout["profile_var"].varname == {"ICON": "T_2M", "WRF": "T2", "CWRF": "T2M"}[model]
        controller._config = manager.unified_to_gui_config(cfg)
        page._grid_res_input.setText("0.5")
        page._prefix_input.setText("previous_")
        page._suffix_input.setText("_old")
        page._data_type_combo.setCurrentIndex(2)
        page._tim_res_combo.setCurrentIndex(1)
        page._data_groupby_combo.setCurrentIndex(1)
        page.load_from_config()


@pytest.mark.parametrize("mesh", ["../网格/icon.nc", "/grids/icon.nc", r"D:\grids\icon.nc"])
def test_external_mesh_survives_gui_edit_and_remote_export(qapp, mesh):
    manager = ConfigManager()
    controller = WizardController()
    controller._config = manager.unified_to_gui_config(
        {
            "project": {"name": "test"},
            "evaluation": {"variables": ["Surface_Air_Temperature"]},
            "simulation": {
                "regional": {"model": "ICON", "root_dir": "/sim", "mesh_file": mesh},
                "other": {"model": "WRF", "root_dir": "/other"},
            },
        }
    )
    page = PageSimData(controller)
    for _ in range(2):
        page.load_from_config()
        page._cases[0]["prefix_input"].setText("weather_")
        page.save_to_config()
        cases = yaml.safe_load(manager.generate_config_yaml(controller.config))["simulation"]
        assert cases["regional"]["mesh_file"] == mesh
        assert cases["regional"]["prefix"] == "weather_"
        assert "mesh_file" not in cases["other"]
    remote = manager.generate_config_yaml(controller.config, path_transform=lambda p: f"/remote/{p}")
    expected = mesh if mesh.startswith("..") else f"/remote/{mesh}"
    assert yaml.safe_load(remote)["simulation"]["regional"]["mesh_file"] == expected
