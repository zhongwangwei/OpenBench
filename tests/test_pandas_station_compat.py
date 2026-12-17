"""Station tables retain their text IDs, column aliases and gap annotations."""

from types import SimpleNamespace

import pandas as pd
import pytest

pytestmark = [
    pytest.mark.filterwarnings("error:The inplace keyword in DataFrame"),
    pytest.mark.filterwarnings("error:'str' is not supported as a fill value"),
]


def test_station_status_with_all_reasons_empty(tmp_path):
    from openbench.core._comparison_helpers import _station_evaluation_frame

    (tmp_path / "metrics").mkdir()
    status_dir = tmp_path / "data" / "stn_Ref_Sim"
    status_dir.mkdir(parents=True)
    (tmp_path / "metrics/Q_stn_Ref_Sim_evaluations.csv").write_text("ID,bias\n001,2\n", encoding="utf-8")
    (status_dir / "Q_evaluation_status.csv").write_text("ID,status,reason\n001,ok,\n", encoding="utf-8")

    result = _station_evaluation_frame(tmp_path, "Q", "Ref", "Sim")
    assert result.loc[0, ["ID", "reason", "bias"]].tolist() == ["001", "", 2.0]


def test_station_columns_preserve_id_and_year_fallbacks():
    from openbench.config.runtime_info import GeneralInfoReader
    from openbench.data._processing_config import ProcessingConfigMixin

    original = pd.DataFrame({"ID": ["001"], "dir": ["a.nc"], "use_syear": [2001], "use_eyear": [2003]})
    normalized = ProcessingConfigMixin._normalize_station_fulllist(original, "sim")
    assert normalized.loc[0, ["ID", "sim_dir", "sim_syear", "sim_eyear"]].tolist() == ["001", "a.nc", 2001, 2003]
    assert "dir" in original and "sim_dir" not in original

    reader = GeneralInfoReader.__new__(GeneralInfoReader)
    reader.ref_data_type, reader.sim_data_type = "stn", "grid"
    reader.ref_stn_list = original.rename(columns={"dir": "DIR"})
    reader.sim_stn_list = reader.ref_stn_list.copy()
    reader.stn_list = reader.ref_stn_list.rename(columns={"ID": "site_id"}).assign(LON=3, LAT=5)
    reader._rename_station_columns()
    assert reader.ref_stn_list.loc[0, "ref_dir"] == reader.sim_stn_list.loc[0, "sim_dir"] == "a.nc"
    assert reader.stn_list.loc[0, ["ID", "lon", "lat", "ref_syear", "ref_eyear"]].tolist() == ["001", 3, 5, 2001, 2003]


def test_resops_filter_keeps_id_and_overlap(tmp_path):
    from openbench.data.custom.ResOpsUS_filter import filter_ResOpsUS

    directory = tmp_path / "list"
    directory.mkdir()
    (directory / "ResOpsUS_reservoir_matched_15min.csv").write_text(
        "ID,SYEAR,EYEAR,LON,LAT,DIR,Flag\n001,2000,2003,-90,40,site.nc,True\n", encoding="utf-8"
    )
    info = SimpleNamespace(
        sim_grid_res=0.25,
        ref_dir=tmp_path,
        sim_syear=2001,
        sim_eyear=2005,
        syear=2000,
        eyear=2002,
        min_year=1,
        min_lat=-90,
        max_lat=90,
        min_lon=-180,
        max_lon=180,
    )
    filter_ResOpsUS(info)
    assert info.stn_list.loc[0, ["ID", "ref_dir", "use_syear", "use_eyear"]].tolist() == ["001", "site.nc", 2001, 2002]
