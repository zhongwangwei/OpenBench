"""Simulation validation follows the same stream and native names as runtime."""

from types import SimpleNamespace

import pytest

from tests.conftest import require_qt_widgets

require_qt_widgets()
from openbench.gui.data_validator import FilePathGenerator  # noqa: E402
from openbench.gui.pages import page_sim_data as page  # noqa: E402


def validate(monkeypatch, case, selected):
    messages = []
    monkeypatch.setattr(page.QMessageBox, "warning", lambda *args: messages.append(args[-1]))
    monkeypatch.setattr(page.QMessageBox, "information", lambda *_: None)
    widget = SimpleNamespace(
        controller=SimpleNamespace(storage=object(), config={"evaluation_items": selected}),
        get_selected_cases=lambda: [case],
    )
    page.PageSimData._validate_data(widget)
    return messages


@pytest.mark.parametrize(
    "name,prefix,suffix,model,item",
    [
        ("201202290000.CHRTOUT_DOMAIN1", "", ".CHRTOUT_DOMAIN1", "WRF-Hydro", "Streamflow"),
        ("wrfout_d01_2000-07-01_00.00.00", "wrfout_d01_", "", "WRF", "Surface_Air_Temperature"),
    ],
)
def test_native_names(monkeypatch, tmp_path, name, prefix, suffix, model, item):
    path = tmp_path / name
    path.touch()
    (tmp_path / ("._" + name)).touch()
    (tmp_path / (name + ".tmp")).touch()
    case = {"nc_dir": str(tmp_path), "model": model, "label": "case", "prefix": prefix, "suffix": suffix}
    assert validate(monkeypatch, case, {item: True}) == []
    for pattern, group in [(prefix, "Day"), (name, "Single")]:
        gen = FilePathGenerator(str(tmp_path), "", pattern, suffix if group == "Day" else "", group, 2000, 2012)
        assert gen.get_sample_paths() == [str(path)]
    path.unlink()
    assert validate(monkeypatch, case, {item: True})


def test_selected_stream_and_variable_directories(tmp_path, monkeypatch):
    case = {
        "nc_dir": str(tmp_path),
        "model": "custom",
        "label": "test",
        "streams": {"river": {"sub_dir": "channel", "prefix": "flow_"}},
        "variables": {
            "Streamflow": {"stream": "river"},
            "Latent_Heat": {"sub_dir": "land", "prefix": "heat_"},
            "Albedo": {"prefix": "missing_"},
        },
    }
    for name in ["channel/flow_2001.nc", "land/heat_2001.nc", "history/heat_2001.nc"]:
        path = tmp_path / name
        path.parent.mkdir()
        path.touch()
    selected = {"Streamflow": True, "Latent_Heat": True, "Albedo": False}
    assert validate(monkeypatch, case, selected) == []
    (tmp_path / "land/heat_2001.nc").unlink()
    assert "Latent_Heat" in validate(monkeypatch, case, selected)[0]


def test_remote_native_listing_filters_sidecars(monkeypatch):
    def execute(ssh, cmd, timeout):
        assert "wrfout_" in cmd and "CHRTOUT_DOMAIN" in cmd
        return (
            "/d/wrfout_d01_2000-07-01_00:00:00\n/d/._test.nc\n/d/test.CHRTOUT_DOMAIN1\n/d/201202290000.CHRTOUT_DOMAIN1\n",
            "",
            0,
        )

    monkeypatch.setattr(page, "execute_responsive", execute)
    assert sorted(page._remote_list_nc_files(None, "/d")) == [
        "/d/201202290000.CHRTOUT_DOMAIN1",
        "/d/wrfout_d01_2000-07-01_00:00:00",
    ]


def test_legacy_history_fallback_and_single_exact_name(tmp_path, monkeypatch):
    history = tmp_path / "history"
    history.mkdir()
    case = {"nc_dir": str(tmp_path), "model": "custom", "label": "test", "prefix": "summary", "data_groupby": "Single"}
    (history / "summary_2001.nc").touch()
    assert validate(monkeypatch, case, {"Albedo": True})
    (history / "summary.nc4").touch()
    assert not validate(monkeypatch, case, {"Albedo": True})
