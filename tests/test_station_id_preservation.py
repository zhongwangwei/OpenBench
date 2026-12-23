"""Station IDs are labels, not numbers, even when every ID contains digits."""

import pandas as pd
import pytest
import xarray as xr


def _fulllist(path, nc_name):
    pd.DataFrame(
        {
            "ID": ["0000000009463", "0000000009464"],
            "LON": [10.0, 11.0],
            "LAT": [20.0, 21.0],
            "SYEAR": [2000, 2000],
            "EYEAR": [2000, 2000],
            "DIR": [nc_name, nc_name],
        }
    ).to_csv(path, index=False)


def test_station_fulllist_keeps_leading_zero_ids_through_merge_and_selection(tmp_path):
    from openbench.data.processing import StationDatasetProcessing

    nc = tmp_path / "stations.nc"
    xr.Dataset(
        {"wse": (("time", "station"), [[1.0, 2.0]])},
        coords={"time": pd.date_range("2000-01-01", periods=1), "station": ["0000000009463", "0000000009464"]},
    ).to_netcdf(nc)
    sim_list, ref_list = tmp_path / "sim.csv", tmp_path / "ref.csv"
    _fulllist(sim_list, nc.name)
    _fulllist(ref_list, nc.name)

    proc = StationDatasetProcessing.__new__(StationDatasetProcessing)
    proc.ref_data_type = proc.sim_data_type = "stn"
    proc.ref_source, proc.sim_source = "Ref", "Sim"
    proc.ref_fulllist, proc.sim_fulllist = str(ref_list), str(sim_list)
    proc.ref_dir = proc.sim_dir = str(tmp_path)
    proc.ref_varname = proc.sim_varname = "wse"
    proc.casedir = str(tmp_path / "case")
    proc.setup_output_directories()

    assert proc.station_list["ID"].tolist() == ["0000000009463", "0000000009464"]
    with xr.open_dataset(nc) as ds:
        selected = proc._select_merged_station_data(ds, proc.station_list.iloc[1], "ref")
        assert selected["wse"].item() == 2.0


def test_runtime_station_fulllist_keeps_leading_zero_ids(tmp_path):
    from openbench.config.runtime_info import GeneralInfoReader

    sim_list, ref_list = tmp_path / "sim.csv", tmp_path / "ref.csv"
    _fulllist(sim_list, "stations.nc")
    _fulllist(ref_list, "stations.nc")
    reader = GeneralInfoReader.__new__(GeneralInfoReader)
    reader.ref_data_type = reader.sim_data_type = "stn"
    reader.ref_fulllist, reader.sim_fulllist = str(ref_list), str(sim_list)
    reader.ref_dir = reader.sim_dir = str(tmp_path)

    reader._read_and_merge_station_lists()

    assert reader.stn_list["ID"].tolist() == ["0000000009463", "0000000009464"]


def test_default_filter_applies_bounds_to_normalized_reference_coordinates():
    from openbench.config.runtime_info import GeneralInfoReader

    reader = GeneralInfoReader.__new__(GeneralInfoReader)
    reader.ref_data_type = "stn"
    reader.sim_data_type = "grid"
    reader.syear = reader.sim_syear = 2001
    reader.eyear = reader.sim_eyear = 2002
    reader.min_year = 1
    reader.min_lon, reader.max_lon = -81.0, -35.0
    reader.min_lat, reader.max_lat = -22.0, 11.0
    reader.stn_list = pd.DataFrame(
        {
            "ID": ["amazon", "europe"],
            "ref_syear": [1948, 1948],
            "ref_eyear": [2025, 2025],
            "ref_lon": [-60.0, 10.0],
            "ref_lat": [-3.0, 48.0],
        }
    )

    reader._apply_default_filter()

    assert reader.stn_list["ID"].tolist() == ["amazon"]


def test_station_evaluation_keeps_leading_zero_ids(tmp_path, monkeypatch):
    from openbench.core.evaluation import Evaluation_stn

    station_list = tmp_path / "stn_Ref_Sim_list.txt"
    pd.DataFrame(
        {
            "ID": ["0000000009463", "0000000009464"],
            "sim_lon": [10.0, 11.0],
            "sim_lat": [20.0, 21.0],
            "use_syear": [2000, 2000],
            "use_eyear": [2000, 2000],
        }
    ).to_csv(station_list, index=False)
    evaluator = Evaluation_stn.__new__(Evaluation_stn)
    evaluator.casedir = str(tmp_path)
    evaluator.item, evaluator.ref_source, evaluator.sim_source = "Water_Surface_Elevation", "Ref", "Sim"
    evaluator.ref_fulllist = str(station_list)
    evaluator.num_cores = 1
    evaluator.output_manager = None
    evaluator.metrics, evaluator.scores = ["bias"], []
    seen_ids = []

    def evaluate(stations, index):
        seen_ids.append(stations.iloc[index]["ID"])
        return {"bias": 0.0}

    evaluator.make_evaluation_parallel = evaluate
    monkeypatch.setattr("openbench.core.evaluation.make_plot_index_stn", lambda *_: None)
    evaluator.make_evaluation_P()

    assert seen_ids == ["0000000009463", "0000000009464"]


def test_station_sidecar_metadata_matches_leading_zero_id(tmp_path):
    from openbench.data.station_scanner import _load_station_metadata, _station_metadata_row

    (tmp_path / "station_case.csv").write_text("ID,LON,LAT\n0000000009463,16.1374,10.7639\n", encoding="utf-8")

    metadata = _load_station_metadata(tmp_path)
    row = _station_metadata_row(metadata, "0000000009463", tmp_path / "station.nc")

    assert row is not None
    assert row["ID"] == "0000000009463"
    assert row["LON"] == 16.1374
    assert row["LAT"] == 10.7639


def test_station_id_key_ignores_zero_padding_only_for_digit_ids():
    from openbench.util.station_ids import station_id_key

    assert station_id_key("0000000009463") == station_id_key(9463) == station_id_key(" 9463 ") == "9463"
    assert station_id_key("000") == "0"
    assert station_id_key("US-Ha1") == "US-Ha1"
    assert station_id_key("0A12") == "0A12"


def _merged_processor(tmp_path, sim_ids, ref_ids, station_coord):
    from openbench.data.processing import StationDatasetProcessing

    nc = tmp_path / "stations.nc"
    xr.Dataset(
        {"wse": (("time", "station"), [[1.0, 2.0]])},
        coords={"time": pd.date_range("2000-01-01", periods=1), "station": station_coord},
    ).to_netcdf(nc)
    sim_list, ref_list = tmp_path / "sim.csv", tmp_path / "ref.csv"
    for path, ids in ((sim_list, sim_ids), (ref_list, ref_ids)):
        pd.DataFrame(
            {
                "ID": ids,
                "LON": [10.0, 11.0],
                "LAT": [20.0, 21.0],
                "SYEAR": [2000, 2000],
                "EYEAR": [2000, 2000],
                "DIR": [nc.name, nc.name],
            }
        ).to_csv(path, index=False)

    proc = StationDatasetProcessing.__new__(StationDatasetProcessing)
    proc.ref_data_type = proc.sim_data_type = "stn"
    proc.ref_source, proc.sim_source = "Ref", "Sim"
    proc.ref_fulllist, proc.sim_fulllist = str(ref_list), str(sim_list)
    proc.ref_dir = proc.sim_dir = str(tmp_path)
    proc.ref_varname = proc.sim_varname = "wse"
    proc.casedir = str(tmp_path / "case")
    proc.setup_output_directories()
    return proc, nc


def test_padded_station_ids_select_integer_station_coordinates(tmp_path):
    proc, nc = _merged_processor(
        tmp_path,
        ["0000000009463", "0000000009464"],
        ["0000000009463", "0000000009464"],
        station_coord=[9463, 9464],
    )

    assert proc.station_list["ID"].tolist() == ["0000000009463", "0000000009464"]
    with xr.open_dataset(nc) as ds:
        assert proc._select_merged_station_data(ds, proc.station_list.iloc[1], "ref")["wse"].item() == 2.0


@pytest.mark.parametrize("id_name", ["station_id", "source_station_id"])
def test_merged_station_selection_recognizes_n_stations_dimension(tmp_path, id_name):
    from openbench.data.processing import StationDatasetProcessing

    proc = StationDatasetProcessing.__new__(StationDatasetProcessing)
    proc.ref_varname = "ssc"
    dataset = xr.Dataset(
        {"ssc": (("n_stations", "time"), [[1.0], [2.0]])},
        coords={
            id_name: ("n_stations", ["amazon-a", "amazon-b"]),
            "n_stations": [0, 1],
            "lon": ("n_stations", [-60.0, -61.0]),
            "time": pd.date_range("2001-01-01", periods=1),
        },
    )

    selected = proc._select_merged_station_data(dataset, pd.Series({"ID": "amazon-b"}), "ref")

    assert selected["ssc"].item() == 2.0
    assert "n_stations" not in selected.dims


def test_station_id_precedes_source_station_id_during_selection():
    from openbench.data.processing import StationDatasetProcessing

    proc = StationDatasetProcessing.__new__(StationDatasetProcessing)
    proc.ref_varname = "temperature"
    dataset = xr.Dataset(
        {"temperature": (("station", "time"), [[1.0], [2.0]])},
        coords={
            "station": [0, 1],
            "station_id": ("station", ["source-b", "canonical-b"]),
            "source_station_id": ("station", ["source-a", "source-b"]),
            "time": pd.date_range("2001-01-01", periods=1),
        },
    )

    selected = proc._select_merged_station_data(dataset, pd.Series({"ID": "source-b"}), "ref")

    assert selected["temperature"].item() == 1.0


def test_station_read_decodes_vlen_metadata_only_after_selecting_one_station(tmp_path, monkeypatch):
    import numpy as np
    from xarray.coding.variables import ObjectVLenStringCoder

    from openbench.data.processing import StationDatasetProcessing

    path = tmp_path / "stations.nc"
    xr.Dataset(
        {
            "temperature": (("station", "time"), [[1.0, np.nan], [2.0, np.nan]]),
            "station_metadata": ("station", ["short", "long provenance " * 100], {"long_name": "station metadata"}),
        },
        coords={
            "station": [0, 1],
            "source_station_id": ("station", ["0001", "0002"]),
            "time": pd.date_range("2001-01-01", periods=2),
        },
    ).to_netcdf(
        path,
        encoding={"temperature": {"dtype": "int16", "scale_factor": 0.1, "add_offset": 10, "_FillValue": -9999}},
    )
    metadata_sizes = []
    original_decode = ObjectVLenStringCoder.decode

    def decode_one_station(self, variable, name=None):
        if variable.attrs.get("long_name") == "station metadata":
            metadata_sizes.append(variable.size)
            assert variable.size == 1, "VLEN provenance must be sliced before padding"
        return original_decode(self, variable, name=name)

    monkeypatch.setattr(ObjectVLenStringCoder, "decode", decode_one_station)
    processor = StationDatasetProcessing.__new__(StationDatasetProcessing)
    processor.ref_varname = "temperature"
    captured = []
    processor.process_single_station_data = lambda data, *args: data.load()
    processor.save_station_data = lambda data, *args: captured.append(data.copy(deep=True))
    stations = pd.DataFrame([{"ID": "0002", "ref_dir": str(path), "use_syear": 2001, "use_eyear": 2001}])

    assert processor._make_stn_parallel(stations, "ref", 0) == {"ok": True, "station": "0002"}
    assert metadata_sizes == [1]
    selected = captured[0]
    assert "station" not in selected.dims
    assert selected.temperature.values[0] == pytest.approx(2.0)
    assert np.isnan(selected.temperature.values[1])
    expected_time = pd.date_range("2001-01-01", periods=2)
    np.testing.assert_array_equal(
        np.asarray(selected.time.values, dtype="datetime64[ns]"),
        np.asarray(expected_time.values, dtype="datetime64[ns]"),
    )
    assert selected.station_metadata.item() == "long provenance " * 100


@pytest.mark.parametrize("processing_fails", [False, True])
def test_station_raw_store_closes_after_processing(tmp_path, monkeypatch, processing_fails):
    from openbench.data.processing import StationDatasetProcessing

    path = tmp_path / "station.nc"
    xr.Dataset({"temperature": ("time", [1.0])}, coords={"time": pd.date_range("2001-01-01", periods=1)}).to_netcdf(
        path
    )
    closed = []
    original_close = xr.backends.NetCDF4DataStore.close

    def track_close(store):
        original_close(store)
        closed.append(True)

    def process(data, *args):
        if processing_fails:
            raise RuntimeError("processing failed")
        return data

    monkeypatch.setattr(xr.backends.NetCDF4DataStore, "close", track_close)
    processor = StationDatasetProcessing.__new__(StationDatasetProcessing)
    processor.ref_varname = "temperature"
    processor.process_single_station_data = process
    processor.save_station_data = lambda *args: None
    stations = pd.DataFrame([{"ID": "A", "ref_dir": str(path), "use_syear": 2001, "use_eyear": 2001}])
    if processing_fails:
        with pytest.raises(RuntimeError, match="processing failed"):
            processor._make_stn_parallel(stations, "ref", 0)
    else:
        assert processor._make_stn_parallel(stations, "ref", 0)["ok"]
    assert closed


def test_station_fulllists_merge_padded_and_unpadded_ids(tmp_path):
    proc, nc = _merged_processor(
        tmp_path,
        ["9463", "9464"],
        ["0000000009463", "0000000009464"],
        station_coord=["0000000009463", "0000000009464"],
    )

    # The merged list keeps the simulation spelling, as a plain merge on ID did.
    assert proc.station_list["ID"].tolist() == ["9463", "9464"]
    assert "ID_refdup" not in proc.station_list.columns
    with xr.open_dataset(nc) as ds:
        assert proc._select_merged_station_data(ds, proc.station_list.iloc[0], "ref")["wse"].item() == 1.0


def test_runtime_station_lists_match_padded_and_unpadded_ids_by_id(tmp_path, caplog):
    from openbench.config.runtime_info import GeneralInfoReader

    sim_list, ref_list = tmp_path / "sim.csv", tmp_path / "ref.csv"
    _fulllist(sim_list, "stations.nc")
    pd.DataFrame(
        {
            "ID": ["9463", "9464"],
            "LON": [50.0, 51.0],  # far apart: only an ID match can pair these
            "LAT": [-20.0, -21.0],
            "SYEAR": [2000, 2000],
            "EYEAR": [2000, 2000],
            "DIR": ["stations.nc", "stations.nc"],
        }
    ).to_csv(ref_list, index=False)
    reader = GeneralInfoReader.__new__(GeneralInfoReader)
    reader.ref_data_type = reader.sim_data_type = "stn"
    reader.ref_fulllist, reader.sim_fulllist = str(ref_list), str(sim_list)
    reader.ref_dir = reader.sim_dir = str(tmp_path)

    with caplog.at_level("WARNING"):
        reader._read_and_merge_station_lists()

    assert reader.stn_list["ID"].tolist() == ["0000000009463", "0000000009464"]
    assert "Attempting spatial matching" not in caplog.text


def test_station_sidecar_metadata_keeps_zeros_for_any_id_column_case(tmp_path):
    from openbench.data.station_scanner import _load_station_metadata, _station_metadata_row

    (tmp_path / "station_case.csv").write_text("Id,LON,LAT\n0000000009463,16.1374,10.7639\n", encoding="utf-8")

    metadata = _load_station_metadata(tmp_path)
    assert metadata["Id"].tolist() == ["0000000009463"]
    row = _station_metadata_row(metadata, "9463", tmp_path / "station.nc")
    assert row is not None
    assert row["LAT"] == 10.7639


def test_literal_na_station_ids_survive_csv_without_changing_numeric_gaps(tmp_path):
    from openbench.util.station_ids import read_station_csv

    path = tmp_path / "ids.csv"
    path.write_text("ID,site_id,lon\nNA,NULL,NA\n001,NaN,15\n")
    frame = read_station_csv(path)
    assert frame.ID.tolist() == ["NA", "001"]
    assert frame.site_id.tolist() == ["NULL", "NaN"]
    assert frame.lon.isna().tolist() == [True, False]


def test_read_station_csv_accepts_keep_default_na_and_scalar_na_values(tmp_path):
    import numpy as np

    from openbench.util.station_ids import read_station_csv

    path = tmp_path / "ids.csv"
    path.write_text("ID,lon,lat\nNA,-999,10\n001,15,NA\n")

    default_on = read_station_csv(path, keep_default_na=True, na_values=-999)
    assert default_on.ID.tolist() == ["NA", "001"]
    assert default_on.lon.isna().tolist() == [True, False]
    assert default_on.lat.isna().tolist() == [False, True]

    dict_none = read_station_csv(path, na_values={"lon": None})
    assert dict_none.ID.tolist() == ["NA", "001"]
    assert dict_none.lat.isna().tolist() == [False, True]

    default_off = read_station_csv(path, keep_default_na=False)
    assert default_off.lat.tolist() == ["10", "NA"]

    array_na = read_station_csv(path, na_values=np.array(["-999"]))
    assert array_na.ID.tolist() == ["NA", "001"]
    assert array_na.lon.isna().tolist() == [True, False]

    index_na = read_station_csv(path, na_values={"lon": pd.Index(["-999"])})
    assert index_na.ID.tolist() == ["NA", "001"]
    assert index_na.lon.isna().tolist() == [True, False]

    first_row = read_station_csv(path, nrows=1)
    assert first_row.ID.tolist() == ["NA"]

    int_off = read_station_csv(path, keep_default_na=0)
    assert int_off.lat.tolist() == ["10", "NA"]


def test_missing_id_cannot_select_all_stations(tmp_path):
    from tests.test_station_gap_classification import _processor

    ds = xr.Dataset({"flow": (("station", "time"), [[1.0], [2.0]])}, coords={"station": ["A", "B"]})
    with pytest.raises(ValueError, match="station ID"):
        _processor(tmp_path)._select_merged_station_data(ds, pd.Series({"ID": "  "}), "ref")
