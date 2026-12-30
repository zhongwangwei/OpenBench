from types import SimpleNamespace

from tests.conftest import require_qt_widgets

require_qt_widgets()

from openbench.gui.main_window import MainWindow  # noqa: E402
from openbench.gui.pages.page_ref_data import PageRefData  # noqa: E402


class _FakeController:
    def __init__(self, config):
        self.config = config
        self.updated = []

    def update_section(self, name, value):
        self.config[name] = value
        self.updated.append((name, value))


def test_reference_resolution_picker_allows_lower_frequency_variants(monkeypatch):
    """Users must be able to choose LowRes/Monthly even when MidRes/Daily exists."""

    refs = {
        "ERA5LAND_LowRes": SimpleNamespace(
            name="ERA5LAND_LowRes",
            data_type="grid",
            tim_res="Month",
            grid_res=0.25,
            variables={},
        ),
        "ERA5LAND_MidRes": SimpleNamespace(
            name="ERA5LAND_MidRes",
            data_type="grid",
            tim_res="Day",
            grid_res=0.25,
            variables={},
        ),
    }

    class FakeRegistry:
        def get_reference(self, name):
            return refs.get(name)

    captured = {}

    class FakeResolutionPickerDialog:
        def __init__(self, base_name, variants, compatible=None, parent=None, *, variable=None):
            captured["variable"] = variable
            captured["base_name"] = base_name
            captured["variants"] = variants
            captured["compatible"] = compatible

        def exec(self):
            return True

        def selected_resolution(self):
            return "LowRes"

    monkeypatch.setattr("openbench.data.registry.manager.get_registry", lambda: FakeRegistry())
    monkeypatch.setattr(
        "openbench.gui.dialogs.data_discovery.ResolutionPickerDialog",
        FakeResolutionPickerDialog,
    )

    page = PageRefData.__new__(PageRefData)

    selected = page._pick_resolution(
        {"group": "ERA5LAND", "variants": ["ERA5LAND_LowRes", "ERA5LAND_MidRes"]},
        "Surface_Air_Temperature",
    )

    assert selected == "ERA5LAND_LowRes"
    assert captured["base_name"] == "ERA5LAND"
    assert captured["variable"] == "Surface_Air_Temperature"
    assert set(captured["variants"]) == {"LowRes", "MidRes"}
    assert captured["compatible"] is None


def test_available_simulation_variables_do_not_expand_user_evaluation_selection():
    controller = _FakeController(
        {
            "evaluation_items": {
                "Surface_Air_Temperature": True,
                "Precipitation": True,
            }
        }
    )
    window = MainWindow.__new__(MainWindow)
    window.controller = controller

    window._on_available_variables_changed(
        [
            "Surface_Air_Temperature",
            "Precipitation",
            "Latent_Heat",
            "Sensible_Heat",
        ]
    )

    assert window._available_variables == [
        "Surface_Air_Temperature",
        "Precipitation",
        "Latent_Heat",
        "Sensible_Heat",
    ]
    assert controller.config["evaluation_items"] == {
        "Surface_Air_Temperature": True,
        "Precipitation": True,
    }
    assert controller.updated == []


def test_sim_data_does_not_create_variable_mappings_when_evaluation_selection_is_empty():
    from openbench.gui.pages import page_sim_data
    from tests.gui_fakes import FakeLineEdit as FakeText

    controller = _FakeController({"evaluation_items": {}, "sim_data": {"general": {}}})
    page = SimpleNamespace(
        controller=controller,
        get_selected_cases=lambda: [{"label": "CaseA", "model": "CoLM2024", "nc_dir": "/sim", "prefix": "hist_"}],
        _prefix_input=FakeText(""),
        _data_type_combo=FakeText("grid"),
        _grid_res_input=FakeText("0.5"),
        _tim_res_combo=FakeText("Month"),
        _data_groupby_combo=FakeText("Month"),
        _suffix_input=FakeText(".nc"),
        _root_input=FakeText("/sim"),
        _get_available_variables=lambda: {"Runoff", "Latent_Heat"},
    )

    page_sim_data.PageSimData.save_to_config(page)

    assert controller.config["sim_data"]["general"] == {}


def test_evaluation_menu_uses_supported_water_variable_names():
    from openbench.gui.pages.page_evaluation import EVALUATION_ITEMS

    water = EVALUATION_ITEMS["Water Cycle"]

    assert "Baseflow" in water
    assert "Open_Water_Evaporation" in water
    assert "Canopy_Transpiration" in water
    assert "Total_Runoff" in water
    assert "Transpiration" not in water
    assert "Runoff" not in water
    assert "Water_Evaporation" not in water


def test_evaluation_menu_hides_unsupported_crop_doy_items():
    from openbench.gui.pages.page_evaluation import EVALUATION_ITEMS

    human_activities = EVALUATION_ITEMS["Human Activities"]

    assert "Crop_Yield_Corn" in human_activities
    assert "Crop_Yield_Maize" not in human_activities
    assert "Total_Irrigation_Amount" in human_activities
    assert not any(item.endswith("_DOY_Wheat") or item.endswith("_DOY_Corn") for item in human_activities)


def test_evaluation_load_migrates_legacy_water_evaporation_selection(qapp):
    from openbench.gui.pages.page_evaluation import PageEvaluation
    from openbench.gui.widgets import CheckboxGroup

    controller = _FakeController({"evaluation_items": {"Water_Evaporation": True}})
    page = PageEvaluation.__new__(PageEvaluation)
    page.controller = controller
    page.checkbox_group = CheckboxGroup({"Water Cycle": ["Open_Water_Evaporation"]})

    page.load_from_config()

    assert page.checkbox_group.get_selection()["Open_Water_Evaporation"] is True
