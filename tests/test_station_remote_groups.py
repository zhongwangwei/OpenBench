"""Older remote scanners can return several products in one station group."""

from tests.conftest import require_qt_widgets

require_qt_widgets()


def test_remote_station_products_split_by_file(monkeypatch):
    from openbench.gui.pages._scan_worker import scan_reference_datasets_remote

    def group(name, fields):
        variant = dict(
            name=name,
            data_type="stn",
            resolution="Station",
            category="Energy",
            root_dir="/remote/Station",
            variables=dict.fromkeys(fields, ""),
            file_globs=dict.fromkeys(fields, ["*.nc"]),
            nc_inspections={v: {"varname": v} for v in fields},
            file_count=len(fields),
            remote_fulllist="/remote/shared.csv",
            remote_fulllist_error="old list",
        )
        return {"base_name": name, "variants": {"Station": variant}}

    payload = [
        group("OBRefGen_GEBA_monthly", ["Net_Radiation", "Surface_Net_LW_Radiation"]),
        group("OBRefGen_FLUXNET_CH4_ANN_monthly", ["Methane", "Wetland_Methane_Emission"]),
        group("Custom", ["A", "B"]),
    ]
    monkeypatch.setattr("openbench.gui.remote_python.run_remote_python_json", lambda *args, **kwargs: payload)
    groups = scan_reference_datasets_remote(object(), "/remote")
    expected = {
        "OpenBench_Net_Radiation_Monthly": {"Net_Radiation"},
        "OpenBench_Surface_Net_LW_Radiation_Monthly": {"Surface_Net_LW_Radiation"},
        "OpenBench_Wetland_Methane_Emission_Monthly": {"Methane", "Wetland_Methane_Emission"},
    }
    assert [g.base_name for g in groups] == [*expected, "Custom"]
    for g in groups[:-1]:
        v = g.variants["Station"]
        assert v.registry_name == g.base_name
        assert set(v.variables) == set(v.nc_inspections) == expected[g.base_name]
        assert v.file_globs == dict.fromkeys(v.variables, [g.base_name + "_full.nc"])
        assert v.file_count == 1
        assert not v.remote_fulllist and not v.remote_fulllist_error
    custom = groups[-1].variants["Station"]
    assert custom.file_count == 2 and custom.remote_fulllist == "/remote/shared.csv"
