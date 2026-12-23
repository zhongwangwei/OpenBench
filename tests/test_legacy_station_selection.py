"""Legacy station metadata must never change which physical quantity is evaluated."""

from types import SimpleNamespace

import pandas as pd
import pytest
import xarray as xr

from openbench.core.evaluation import Evaluation_stn
from openbench.data.processing import StationDatasetProcessing
from openbench.data.station_missing import StationDataUnavailable


def _info(tmp_path):
    return SimpleNamespace(
        sim_grid_res=0.25,
        ref_dir=tmp_path,
        casedir=tmp_path,
        sim_source="run",
        sim_syear=2001,
        sim_eyear=2001,
        syear=2001,
        eyear=2001,
        min_year=1,
        min_lat=-90,
        max_lat=90,
        min_lon=-180,
        max_lon=180,
        compare_tim_res="D",
        debug_mode=False,
    )


@pytest.mark.parametrize(
    "source,field",
    [
        ("ResOpsUS", "elevation"),
        ("GEBA", "Rn"),
        ("CH4_FluxnetANN", "FCH4"),
        ("LAI_Yuan2011", "lai"),
        ("HydroWeb", "wse"),
    ],
)
@pytest.mark.parametrize("scoring", [True, False])
def test_missing_station_field_never_uses_first_column(tmp_path, monkeypatch, source, field, scoring):
    monkeypatch.setenv("OPENBENCH_CUSTOM_DIR", str(tmp_path))
    obj = object.__new__(Evaluation_stn if scoring else StationDatasetProcessing)
    obj.ref_source, obj.ref_varname, obj.item = source, [field], "MissingField"
    obj._try_compute_from_profile = lambda *args: None
    for order in (["inflow", "storage"], ["storage", "inflow"], ["inflow"]):
        ds = xr.Dataset(
            {name: ("time", [1.0, 2.0]) for name in order}, coords={"time": pd.date_range("2001-01-01", periods=2)}
        )
        # Raw data gaps are skippable. A missing field in a prepared scoring file is an error.
        with pytest.raises(KeyError if scoring else StationDataUnavailable, match=field):
            if scoring:
                obj._load_station_dataset(ds, "ref")
            else:
                obj.process_single_station_data(ds, 2001, 2001, "ref")


def test_station_scoring_respects_user_filter_and_rejects_unselected_dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_CUSTOM_DIR", str(tmp_path))
    obj = object.__new__(Evaluation_stn)
    obj.ref_source, obj.ref_varname = "ResOpsUS", ["elevation"]
    ds = xr.Dataset({"inflow": ("time", [1.0]), "height": ("time", [10.0])})
    script = tmp_path / "ResOpsUS_filter.py"
    script.write_text("def filter_ResOpsUS(info, ds): return info, ds['height']\n")
    assert obj._load_station_dataset(ds, "ref").elevation.item() == 10.0
    script.write_text("def filter_ResOpsUS(info, ds): return info, ds\n")
    with pytest.raises(StationDataUnavailable, match="elevation"):
        obj._load_station_dataset(ds, "ref")


def test_merged_source_with_legacy_name_uses_its_own_station_index(tmp_path, monkeypatch):
    from openbench.config.runtime_info import GeneralInfoReader

    monkeypatch.setenv("OPENBENCH_CUSTOM_DIR", str(tmp_path))
    reader = object.__new__(GeneralInfoReader)
    reader.ref_source = "GEBA"
    reader.ref_prefix = "OpenBench_Net_Radiation_Monthly_full"
    reader.ref_data_type = "stn"
    reader.item = "Net_Radiation"
    assert reader._get_custom_filter() is None
    (tmp_path / "GEBA_filter.py").write_text("def filter_GEBA(info): return 42\n")
    assert reader._get_custom_filter()(reader) == 42


@pytest.mark.parametrize("stage", ["import", "select"])
def test_station_selection_does_not_ignore_failed_user_filter(tmp_path, monkeypatch, stage):
    from openbench.config.runtime_info import GeneralInfoReader

    reader = object.__new__(GeneralInfoReader)
    reader.__dict__.update(
        vars(_info(tmp_path)),
        ref_source="Test",
        item="Latent_Heat",
        ref_fulllist="selection.csv",
    )
    reader.stn_list = pd.DataFrame({"ID": ["unverified"]})
    reader._apply_default_filter = lambda: pytest.fail("used an unverified station list")
    monkeypatch.setenv("OPENBENCH_CUSTOM_DIR", str(tmp_path))
    statement = "raise ValueError('station selection failed')"
    (tmp_path / "Test_filter.py").write_text(statement if stage == "import" else "def filter_Test(info): " + statement)
    with pytest.raises(ValueError, match="station selection failed"):
        reader._filter_stations()


def test_broken_station_hook_does_not_default_to_the_whole_table(tmp_path, monkeypatch):
    from openbench.config.runtime_info import GeneralInfoReader

    monkeypatch.setenv("OPENBENCH_CUSTOM_DIR", str(tmp_path))
    (tmp_path / "Legacy_filter.py").write_text("def filter_wrong(info): pass\n")
    reader = object.__new__(GeneralInfoReader)
    reader.ref_source = "Legacy"
    reader.ref_fulllist = "all.csv"
    with pytest.raises(AttributeError, match="Legacy"):
        reader._get_custom_filter()
