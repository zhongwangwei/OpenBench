"""Tests for station simulation directory scanning."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr


def test_scan_station_sim_dir_keeps_flat_station_files_without_coordinates(tmp_path: Path):
    from openbench.data.station_scanner import scan_station_sim_dir

    path = tmp_path / "sim_AT-Neu_2004-2005.nc"
    ds = xr.Dataset(
        {"f_fevpa": (["time"], np.zeros(731, dtype=np.float32))},
        coords={"time": pd.date_range("2004-01-01", periods=731, freq="D")},
    )
    ds.to_netcdf(path)

    df = scan_station_sim_dir(str(tmp_path))

    assert list(df["ID"]) == ["AT-Neu"]
    assert df.loc[0, "use_syear"] == 2004
    assert df.loc[0, "use_eyear"] == 2005
    assert df.loc[0, "sim_dir"] == str(path)
    assert pd.isna(df.loc[0, "sim_lon"])
    assert pd.isna(df.loc[0, "sim_lat"])


def test_scan_station_sim_dir_rejects_unitless_numeric_time_as_year_range(tmp_path: Path):
    from openbench.data.station_scanner import scan_station_sim_dir

    path = tmp_path / "US-AAA.nc"
    ds = xr.Dataset(
        {"QFLX_EVAP_TOT": (["time"], np.zeros(12, dtype=np.float32))},
        coords={"time": np.arange(12), "lat": 40.0, "lon": -100.0},
    )
    ds.to_netcdf(path)

    with pytest.raises(FileNotFoundError, match="No valid station NC files"):
        scan_station_sim_dir(str(tmp_path))


def test_scan_station_sim_dir_skips_duplicate_child_symlink(tmp_path: Path):
    from openbench.data.station_scanner import scan_station_sim_dir

    case_dir = tmp_path / "US-AAA"
    path = case_dir / "US-AAA.nc"
    ds = xr.Dataset(
        {"QFLX_EVAP_TOT": (["time"], np.zeros(12, dtype=np.float32))},
        coords={"time": pd.date_range("2000-01-01", periods=12, freq="MS"), "lat": 40.0, "lon": -100.0},
    )
    path.parent.mkdir()
    ds.to_netcdf(path)
    try:
        (tmp_path / "US-AAA-alias").symlink_to(case_dir, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is not permitted on this platform")

    df = scan_station_sim_dir(str(tmp_path))

    assert list(df["ID"]) == ["US-AAA"]


def test_scan_station_sim_dir_uses_parent_station_case_metadata(tmp_path: Path):
    from openbench.data.station_scanner import scan_station_sim_dir

    root = tmp_path / "Initial_test"
    stn_dir = root / "stn"
    stn_dir.mkdir(parents=True)
    path = stn_dir / "sim_US-ARM_2004-2005.nc"
    ds = xr.Dataset(
        {"f_lfevpa": (["time", "patch"], np.zeros((731, 1), dtype=np.float32))},
        coords={"time": pd.date_range("2004-01-01", periods=731, freq="D")},
    )
    ds.to_netcdf(path)
    (root / "station_case.csv").write_text(
        "scenario,ID,SYEAR,EYEAR,LON,LAT,DIR\ncase,US-ARM,2004,2005,-97.4888,36.6058,stn/sim_US-ARM_2004-2005.nc\n"
    )

    df = scan_station_sim_dir(str(stn_dir))

    assert list(df["ID"]) == ["US-ARM"]
    assert df.loc[0, "sim_lon"] == -97.4888
    assert df.loc[0, "sim_lat"] == 36.6058
    assert df.loc[0, "use_syear"] == 2004
    assert df.loc[0, "use_eyear"] == 2005


def test_scan_station_sim_dir_ignores_static_auxiliary_child_dirs(tmp_path: Path):
    from openbench.data.station_scanner import scan_station_sim_dir

    history = tmp_path / "history"
    history.mkdir()
    for month in range(1, 3):
        ds = xr.Dataset(
            {"f_qintr": (["time"], np.full(1, month, dtype=np.float32))},
            coords={
                "time": pd.date_range(f"2004-{month:02d}-01", periods=1, freq="MS"),
                "lon": 10.0,
                "lat": 40.0,
            },
        )
        ds.to_netcdf(history / f"case_hist_2004-{month:02d}.nc")

    landdata = tmp_path / "landdata"
    landdata.mkdir()
    xr.Dataset(
        {"landmask": (["patch"], np.ones(1, dtype=np.float32))},
        coords={"patch": [0]},
    ).to_netcdf(landdata / "case_landdata.nc")

    df, dropped = scan_station_sim_dir(str(tmp_path), output_dir=str(tmp_path / "merged"), return_dropped=True)

    assert dropped == []
    assert list(df["ID"]) == ["history"]
    assert df.loc[0, "use_syear"] == 2004
    assert df.loc[0, "use_eyear"] == 2004


def test_extract_station_data_honors_configured_num_cores(tmp_path, monkeypatch):
    import openbench.data.processing as processing
    from openbench.data.processing import GridDatasetProcessing

    output = tmp_path / "flat.nc"
    xr.Dataset(
        {"value": (["time", "lat", "lon"], np.zeros((1, 1, 1), dtype=np.float32))},
        coords={"time": [0], "lat": [1.0], "lon": [2.0]},
    ).to_netcdf(output)

    calls = []

    class FakeParallel:
        def __init__(self, n_jobs):
            calls.append(n_jobs)

        def __call__(self, tasks):
            return [func(*args, **kwargs) for func, args, kwargs in tasks]

    def fake_delayed(func):
        def wrapper(*args, **kwargs):
            return (func, args, kwargs)

        return wrapper

    proc = GridDatasetProcessing.__new__(GridDatasetProcessing)
    proc.num_cores = 1
    proc.station_list = pd.DataFrame({"ID": ["US-ARM"]})
    proc.get_output_filename = lambda params: str(output)
    proc._extract_stn_parallel = lambda *args, **kwargs: None

    monkeypatch.setattr(processing, "Parallel", FakeParallel)
    monkeypatch.setattr(processing, "delayed", fake_delayed)

    proc.extract_station_data({"datasource": "ref"})

    assert calls == [1]


def test_extract_station_data_loads_flat_dataset_before_parallel(tmp_path, monkeypatch):
    """Station extraction should detach from the flat NC before passing data to workers."""
    from openbench.data.processing import GridDatasetProcessing

    output = tmp_path / "flat.nc"
    xr.Dataset(
        {"value": (("time", "lat", "lon"), np.ones((1, 1, 1), dtype=np.float32))},
        coords={"time": pd.date_range("2000-01-01", periods=1), "lat": [1.0], "lon": [2.0]},
    ).to_netcdf(output)

    proc = GridDatasetProcessing.__new__(GridDatasetProcessing)
    proc.num_cores = 1
    proc.station_list = pd.DataFrame({"ID": ["US-ARM"]})
    proc.get_output_filename = lambda params: str(output)
    proc._extract_stn_parallel = lambda *args, **kwargs: None

    original_load = xr.Dataset.load
    calls = {"load": 0}

    def spy_load(self, **kwargs):
        calls["load"] += 1
        return original_load(self, **kwargs)

    monkeypatch.setattr(xr.Dataset, "load", spy_load)

    proc.extract_station_data({"datasource": "ref"})

    assert calls["load"] >= 1
    assert not output.exists()


def test_process_station_data_honors_configured_num_cores(monkeypatch):
    import openbench.data.processing as processing
    from openbench.data.processing import StationDatasetProcessing

    calls = []

    class FakeParallel:
        def __init__(self, n_jobs):
            calls.append(n_jobs)

        def __call__(self, tasks):
            list(tasks)
            return []

    def fake_delayed(func):
        def wrapper(*args, **kwargs):
            return (func, args, kwargs)

        return wrapper

    proc = StationDatasetProcessing.__new__(StationDatasetProcessing)
    proc.num_cores = 1
    proc.station_list = pd.DataFrame(
        {"ID": ["US-ARM"], "use_syear": [2004], "use_eyear": [2005], "sim_dir": ["unused.nc"]}
    )
    proc._make_stn_parallel = lambda *args, **kwargs: {"ok": True, "station": "US-ARM"}

    monkeypatch.setattr(processing, "Parallel", FakeParallel)
    monkeypatch.setattr(processing, "delayed", fake_delayed)

    proc.process_station_data({"datasource": "sim"})

    assert calls == [1]


def test_setup_output_directories_writes_canonical_station_list_from_sim_fulllist(tmp_path: Path):
    from openbench.data.processing import BaseDatasetProcessing

    fulllist = tmp_path / "sim_stations.csv"
    pd.DataFrame(
        [
            {
                "ID": "US-ARM",
                "sim_lon": -97.4888,
                "sim_lat": 36.6058,
                "use_syear": 2004,
                "use_eyear": 2005,
                "sim_dir": "sim_US-ARM_2004-2005.nc",
            }
        ]
    ).to_csv(fulllist, index=False)

    proc = BaseDatasetProcessing.__new__(BaseDatasetProcessing)
    proc.ref_data_type = "grid"
    proc.sim_data_type = "stn"
    proc.ref_source = "FLUXCOM_LowRes"
    proc.sim_source = "stn"
    proc.ref_fulllist = ""
    proc.sim_fulllist = str(fulllist)
    proc.sim_dir = str(tmp_path)
    proc.casedir = str(tmp_path / "case")

    proc.setup_output_directories()

    canonical = tmp_path / "case" / "stn_FLUXCOM_LowRes_stn_list.txt"
    assert canonical.exists()
    saved = pd.read_csv(canonical)
    assert list(saved["ID"]) == ["US-ARM"]
    assert proc.ref_fulllist == str(canonical)


def test_station_evaluation_runs_sequential_when_num_cores_is_one(tmp_path, monkeypatch):
    import openbench.core.evaluation as evaluation
    from openbench.core.evaluation import Evaluation_stn

    stnlist = tmp_path / "stn_FLUXCOM_LowRes_stn_list.txt"
    pd.DataFrame(
        [
            {
                "ID": "US-ARM",
                "sim_lon": -97.4888,
                "sim_lat": 36.6058,
                "use_syear": 2004,
                "use_eyear": 2005,
            }
        ]
    ).to_csv(stnlist, index=False)

    ev = Evaluation_stn.__new__(Evaluation_stn)
    ev.casedir = str(tmp_path)
    ev.item = "Latent_Heat"
    ev.ref_source = "FLUXCOM_LowRes"
    ev.sim_source = "stn"
    ev.ref_fulllist = str(stnlist)
    ev.num_cores = 1
    ev.output_manager = None
    ev.make_evaluation_parallel = lambda station_list, i: {
        "KGESS": 1.0,
        "RMSE": 0.0,
        "correlation": 1.0,
        "bias": 0.0,
        "Overall_Score": 1.0,
    }

    def fail_parallel(*args, **kwargs):
        raise PermissionError("parallel path should not be used for one core")

    monkeypatch.setattr(evaluation, "parallel_map", fail_parallel)
    monkeypatch.setattr(evaluation, "make_plot_index_stn", lambda self: None)

    ev.make_evaluation_P()

    metrics = tmp_path / "metrics" / "Latent_Heat_stn_FLUXCOM_LowRes_stn_evaluations.csv"
    assert metrics.exists()
    saved = pd.read_csv(metrics)
    assert list(saved["ID"]) == ["US-ARM"]


def test_station_taylor_comparison_runs_sequential_when_num_cores_is_one(tmp_path, monkeypatch):
    import openbench.core.comparison as comparison
    from openbench.core.comparison import ComparisonProcessing

    casedir = tmp_path
    metrics_dir = casedir / "metrics"
    data_dir = casedir / "data" / "stn_FLUXCOM_LowRes_stn"
    metrics_dir.mkdir()
    data_dir.mkdir(parents=True)

    pd.DataFrame(
        [
            {
                "ID": "US-ARM",
                "sim_lon": -97.4888,
                "sim_lat": 36.6058,
                "use_syear": 2004,
                "use_eyear": 2005,
                "bias": 0.0,
                "RMSE": 0.0,
                "correlation": 1.0,
                "Overall_Score": 1.0,
            }
        ]
    ).to_csv(metrics_dir / "Latent_Heat_stn_FLUXCOM_LowRes_stn_evaluations.csv", index=False)

    time = pd.date_range("2004-01-01", periods=2, freq="D")
    xr.Dataset({"f_lfevpa": ("time", np.array([1.0, 2.0], dtype=np.float32))}, coords={"time": time}).to_netcdf(
        data_dir / "Latent_Heat_sim_US-ARM_2004_2005.nc"
    )
    xr.Dataset({"le": ("time", np.array([1.0, 2.0], dtype=np.float32))}, coords={"time": time}).to_netcdf(
        data_dir / "Latent_Heat_ref_US-ARM_2004_2005.nc"
    )

    cp = ComparisonProcessing(
        {
            "general": {
                "basedir": str(tmp_path),
                "basename": "case",
                "compare_grid_res": 0.5,
                "compare_tim_res": "Day",
                "num_cores": 1,
                "weight": "none",
            }
        },
        scores=[],
        metrics=[],
    )

    def fail_parallel(*args, **kwargs):
        raise PermissionError("parallel path should not be used for one core")

    monkeypatch.setattr(comparison, "Parallel", fail_parallel)
    monkeypatch.setattr(comparison, "make_scenarios_comparison_Taylor_Diagram", lambda *args, **kwargs: None)

    cp.scenarios_Taylor_Diagram_comparison(
        str(casedir),
        {
            "general": {"Latent_Heat_sim_source": ["stn"]},
            "Latent_Heat": {"stn_data_type": "stn", "stn_varname": "f_lfevpa"},
        },
        {
            "general": {"Latent_Heat_ref_source": "FLUXCOM_LowRes"},
            "Latent_Heat": {"FLUXCOM_LowRes_data_type": "grid", "FLUXCOM_LowRes_varname": "le"},
        },
        ["Latent_Heat"],
        [],
        [],
        {},
    )

    summary_path = casedir / "comparisons" / "Taylor_Diagram" / "taylor_diagram__Latent_Heat__FLUXCOM_LowRes.csv"
    summary = pd.read_csv(summary_path)
    assert summary.shape == (1, 8)
    assert "Unnamed: 7" not in summary.columns


def test_merge_site_uses_atomic_netcdf_write():
    source = Path("src/openbench/data/station_scanner.py").read_text(encoding="utf-8")

    assert ".to_netcdf(" not in source


def test_nested_multi_station_merge_loads_before_atomic_write(tmp_path: Path, monkeypatch):
    import openbench.data.station_scanner as scanner

    root = tmp_path / "raw"
    site = root / "US-AAA"
    site.mkdir(parents=True)
    for month in (1, 2):
        xr.Dataset(
            {"QFLX_EVAP_TOT": ("time", np.array([float(month)], dtype=np.float32))},
            coords={"time": pd.to_datetime([f"2000-{month:02d}-01"]), "lat": 40.0, "lon": -100.0},
        ).to_netcdf(site / f"part_{month}.nc")

    original_write = scanner._write_netcdf_atomic
    original_open_mfdataset = scanner._open_mfdataset_chunked
    mfdataset_closed = {"value": False}
    seen_writes = []

    class TrackingContext:
        def __init__(self, context):
            self._context = context
            self._dataset = None

        def __enter__(self):
            self._dataset = self._context.__enter__()
            return self._dataset

        def __exit__(self, exc_type, exc, tb):
            mfdataset_closed["value"] = True
            return self._context.__exit__(exc_type, exc, tb)

    def spy_open_mfdataset(*args, **kwargs):
        return TrackingContext(original_open_mfdataset(*args, **kwargs))

    def spy_write(data, output_path, *args, **kwargs):
        assert mfdataset_closed["value"]
        seen_writes.append(Path(output_path))
        for array in data.data_vars.values():
            assert getattr(array, "chunks", None) is None
            assert "dask" not in type(array.data).__module__.lower()
        return original_write(data, output_path, *args, **kwargs)

    monkeypatch.setattr(scanner, "_open_mfdataset_chunked", spy_open_mfdataset)
    monkeypatch.setattr(scanner, "_write_netcdf_atomic", spy_write)

    df = scanner.scan_station_sim_dir(str(root), output_dir=str(tmp_path / "merged"), num_workers=1)

    assert len(seen_writes) == 1
    assert Path(df.loc[0, "sim_dir"]).exists()


def test_scan_station_sim_dir_parses_compact_year_range(tmp_path: Path):
    from openbench.data.station_scanner import scan_station_sim_dir

    path = tmp_path / "DE-Tha_20002010.nc"
    ds = xr.Dataset(
        {"Q": (["time"], np.zeros(11, dtype=np.float32))},
        coords={"time": pd.date_range("2000-01-01", periods=11, freq="YS"), "lat": 1.0, "lon": 2.0},
    )
    ds.to_netcdf(path)

    df = scan_station_sim_dir(str(tmp_path))

    assert df.loc[0, "ID"] == "DE-Tha"
    assert df.loc[0, "use_syear"] == 2000
    assert df.loc[0, "use_eyear"] == 2010


def test_scan_station_sim_dir_loads_common_station_sidecar_names(tmp_path: Path):
    from openbench.data.station_scanner import scan_station_sim_dir

    path = tmp_path / "US-ABC.nc"
    ds = xr.Dataset(
        {"Q": (["time"], np.zeros(2, dtype=np.float32))},
        coords={"time": pd.date_range("2001-01-01", periods=2, freq="YS")},
    )
    ds.to_netcdf(path)
    (tmp_path / "stations.csv").write_text("ID,LON,LAT,SYEAR,EYEAR\nUS-ABC,10,20,1999,2005\n", encoding="utf-8")

    df = scan_station_sim_dir(str(tmp_path))

    assert df.loc[0, "sim_lon"] == 10
    assert df.loc[0, "sim_lat"] == 20
    # The sidecar requests a wider range than this file contains.
    assert df.loc[0, "use_syear"] == 2001
    assert df.loc[0, "use_eyear"] == 2002


def test_nested_multi_station_rescan_rebuilds_stale_merged_year_range(tmp_path: Path):
    from openbench.data.station_scanner import scan_station_sim_dir

    root = tmp_path / "raw"
    site = root / "US-AAA"
    merge_dir = tmp_path / "merged"
    site.mkdir(parents=True)
    merge_dir.mkdir()

    def write_part(name: str, start: str):
        path = site / name
        ds = xr.Dataset(
            {"QFLX_EVAP_TOT": ("time", np.array([1.0], dtype=np.float32))},
            coords={"time": pd.to_datetime([start]), "lat": 40.0, "lon": -100.0},
        )
        ds.to_netcdf(path)
        return path

    write_part("part_2000_a.nc", "2000-01-01")
    write_part("part_2000_b.nc", "2000-02-01")
    first = scan_station_sim_dir(str(root), output_dir=str(merge_dir))
    assert first.loc[0, "use_eyear"] == 2000
    assert Path(first.loc[0, "sim_dir"]).name == "sim_US-AAA_2000_2000.nc"

    write_part("part_2001.nc", "2001-01-01")
    second = scan_station_sim_dir(str(root), output_dir=str(merge_dir))

    assert second.loc[0, "use_syear"] == 2000
    assert second.loc[0, "use_eyear"] == 2001
    assert Path(second.loc[0, "sim_dir"]).name == "sim_US-AAA_2000_2001.nc"


def test_setup_output_directories_merges_ref_and_sim_fulllists_for_station_pairs(tmp_path):
    from openbench.data.processing import BaseDatasetProcessing

    sim_file = tmp_path / "sim.nc"
    ref_file = tmp_path / "ref.nc"
    sim_file.touch()
    ref_file.touch()
    sim_list = tmp_path / "sim.csv"
    ref_list = tmp_path / "ref.csv"
    pd.DataFrame(
        [{"ID": "A", "sim_dir": sim_file.name, "sim_lon": 1, "sim_lat": 2, "use_syear": 2000, "use_eyear": 2005}]
    ).to_csv(sim_list, index=False)
    pd.DataFrame(
        [{"ID": "A", "ref_dir": str(ref_file), "ref_lon": 1, "ref_lat": 2, "use_syear": 2002, "use_eyear": 2004}]
    ).to_csv(ref_list, index=False)

    proc = BaseDatasetProcessing.__new__(BaseDatasetProcessing)
    proc.ref_data_type = "stn"
    proc.sim_data_type = "stn"
    proc.ref_source = "Ref"
    proc.sim_source = "Sim"
    proc.ref_fulllist = str(ref_list)
    proc.sim_fulllist = str(sim_list)
    proc.casedir = str(tmp_path / "case")

    proc.setup_output_directories()

    row = proc.station_list.iloc[0]
    assert row["ID"] == "A"
    assert row["sim_dir"] == str(sim_file)
    assert row["ref_dir"] == str(ref_file)
    assert int(row["use_syear"]) == 2002
    assert int(row["use_eyear"]) == 2004


def test_station_list_spatial_fallback_wraps_dateline():
    from openbench.config.runtime_info import GeneralInfoReader

    sim = pd.DataFrame([{"ID": "sim", "sim_lat": 70.0, "sim_lon": 179.999}])
    ref = pd.DataFrame([{"ID": "ref", "ref_lat": 70.0, "ref_lon": -180.001}])

    matched = GeneralInfoReader._match_station_lists(sim, ref)

    assert len(matched) == 1
    assert matched.iloc[0]["ref_lon"] == -180.001


def test_setup_output_directories_reuses_already_merged_station_fulllist(tmp_path):
    from openbench.data.processing import BaseDatasetProcessing

    combined = tmp_path / "combined.csv"
    pd.DataFrame([{"ID": "A", "sim_dir": "sim.nc", "ref_dir": "ref.nc", "use_syear": 2002, "use_eyear": 2004}]).to_csv(
        combined, index=False
    )

    proc = BaseDatasetProcessing.__new__(BaseDatasetProcessing)
    proc.ref_data_type = proc.sim_data_type = "stn"
    proc.ref_source, proc.sim_source = "Ref", "Sim"
    proc.ref_fulllist = str(combined)
    proc.sim_fulllist = str(tmp_path / "original_sim.csv")
    proc.casedir = str(tmp_path / "case")

    proc.setup_output_directories()

    assert list(proc.station_list.columns) == ["ID", "sim_dir", "ref_dir", "use_syear", "use_eyear"]


@pytest.mark.parametrize("all_failed", [False, True])
def test_process_station_data_retains_successful_stations(tmp_path, caplog, all_failed):
    from openbench.data.processing import StationDatasetProcessing

    proc = StationDatasetProcessing.__new__(StationDatasetProcessing)
    proc.num_cores = 1
    proc.station_list = pd.DataFrame(
        {"ID": ["A", "B"], "use_syear": [2000, 2000], "use_eyear": [2000, 2000], "sim_dir": ["a.nc", "b.nc"]}
    )
    proc._make_stn_parallel = lambda station_list, datasource, i: {
        "ok": i == 0 and not all_failed,
        "station": station_list.iloc[i]["ID"],
        "error": "missing variable Qg",
    }

    if all_failed:
        with pytest.raises(RuntimeError, match="2/2 sim station"):
            StationDatasetProcessing.process_station_data(proc, {"datasource": "sim"})
    else:
        StationDatasetProcessing.process_station_data(proc, {"datasource": "sim"})
        assert "partial success" in caplog.text
        assert "B" in caplog.text and "missing variable Qg" in caplog.text


def test_station_evaluation_retains_successful_station_alignment(tmp_path, monkeypatch, caplog):
    import openbench.core.evaluation as evaluation
    from openbench.core.evaluation import Evaluation_stn

    stnlist = tmp_path / "stn_Ref_Sim_list.txt"
    pd.DataFrame(
        [
            {"ID": "A", "sim_lon": 0, "sim_lat": 0, "use_syear": 2000, "use_eyear": 2000},
            {"ID": "B", "sim_lon": 0, "sim_lat": 0, "use_syear": 2000, "use_eyear": 2000},
        ]
    ).to_csv(stnlist, index=False)

    ev = Evaluation_stn.__new__(Evaluation_stn)
    ev.casedir = str(tmp_path)
    ev.item = "Runoff"
    ev.ref_source = "Ref"
    ev.sim_source = "Sim"
    ev.ref_fulllist = str(stnlist)
    ev.num_cores = 1
    ev.output_manager = None
    ev.metrics = ["bias"]
    ev.scores = []
    ev.make_evaluation_parallel = lambda station_list, i: (
        {"_skip_reason": "no shared finite sim/ref pairs"} if i == 0 else {"bias": 2.5}
    )
    monkeypatch.setattr(evaluation, "make_plot_index_stn", lambda self: None)

    ev.make_evaluation_P()
    saved = pd.read_csv(tmp_path / "metrics" / "Runoff_stn_Ref_Sim_evaluations.csv")
    assert saved["ID"].tolist() == ["B"]
    assert saved["bias"].tolist() == [2.5]
    assert ev.station_summary == {
        "total": 2,
        "succeeded": 1,
        "skipped": [{"station": "A", "reason": "no shared finite sim/ref pairs"}],
    }
    assert "partial success" in caplog.text


def test_station_evaluation_hard_fails_when_all_results_are_nonfinite(tmp_path, monkeypatch):
    import openbench.core.evaluation as evaluation
    from openbench.core.evaluation import Evaluation_stn

    stnlist = tmp_path / "stn_Ref_Sim_list.txt"
    pd.DataFrame([{"ID": "A", "sim_lon": 0, "sim_lat": 0, "use_syear": 2000, "use_eyear": 2000}]).to_csv(
        stnlist, index=False
    )
    ev = Evaluation_stn.__new__(Evaluation_stn)
    ev.casedir, ev.item, ev.ref_source, ev.sim_source = str(tmp_path), "Runoff", "Ref", "Sim"
    ev.ref_fulllist, ev.num_cores, ev.output_manager = str(stnlist), 1, None
    ev.metrics, ev.scores = ["bias"], []
    ev.make_evaluation_parallel = lambda station_list, i: {"bias": np.inf}
    monkeypatch.setattr(evaluation, "make_plot_index_stn", lambda self: None)

    with pytest.raises(RuntimeError, match="no finite"):
        ev.make_evaluation_P()


def test_station_parallel_uses_non_loky_processes(tmp_path, monkeypatch):
    import openbench.core.evaluation as evaluation
    from openbench.core.evaluation import Evaluation_stn

    stnlist = tmp_path / "stn_Ref_Sim_list.txt"
    pd.DataFrame(
        [
            {"ID": "A", "sim_lon": 0, "sim_lat": 0, "use_syear": 2000, "use_eyear": 2000},
            {"ID": "B", "sim_lon": 1, "sim_lat": 1, "use_syear": 2000, "use_eyear": 2000},
        ]
    ).to_csv(stnlist, index=False)

    ev = Evaluation_stn.__new__(Evaluation_stn)
    ev.casedir, ev.item, ev.ref_source, ev.sim_source = str(tmp_path), "Runoff", "Ref", "Sim"
    ev.ref_fulllist, ev.num_cores, ev.output_manager = str(stnlist), 2, None
    ev.metrics, ev.scores = ["bias"], []
    seen_ids = []

    def fake_eval(station_list, i):
        seen_ids.append(station_list["ID"][i])
        return {
            "KGESS": 1.0,
            "RMSE": 0.0,
            "correlation": 1.0,
            "bias": 0.0,
        }

    parallel_kwargs = {}

    def fake_parallel_map(func, items, **kwargs):
        parallel_kwargs.update(kwargs)
        return [func(i) for i in items]

    ev.make_evaluation_parallel = fake_eval
    monkeypatch.setattr(evaluation, "_HAS_PARALLEL_ENGINE", True)
    monkeypatch.setattr(evaluation, "parallel_map", fake_parallel_map)
    monkeypatch.setattr(evaluation, "make_plot_index_stn", lambda self: None)

    ev.make_evaluation_P()

    assert seen_ids == ["A", "B"]
    assert parallel_kwargs["backend"] == "concurrent"
    saved = pd.read_csv(tmp_path / "metrics" / "Runoff_stn_Ref_Sim_evaluations.csv")
    assert list(saved["ID"]) == ["A", "B"]


def test_runtime_auto_station_list_rejects_dropped_sites(tmp_path, monkeypatch):
    from openbench.data._processing_config import ProcessingConfigMixin

    proc = ProcessingConfigMixin()
    proc.casedir = str(tmp_path / "case")
    proc.sim_source, proc.ref_source = "sim", "ref"
    proc.sim_data_type, proc.ref_data_type = "stn", "grid"
    proc.sim_dir = str(tmp_path)

    def partial(*args, return_dropped=False, **kwargs):
        valid = pd.DataFrame({"ID": ["ok"]})
        return (valid, ["site_bad"]) if return_dropped else valid

    monkeypatch.setattr("openbench.data.station_scanner.scan_station_sim_dir", partial)
    with pytest.raises(RuntimeError, match="site_bad"):
        proc.setup_output_directories()
    assert not (tmp_path / "case/stn_ref_sim_list.txt").exists()


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_station_metadata_reads_each_single_site_at_most_once(tmp_path, monkeypatch, nested, cached):
    from openbench.data import station_scanner as scanner

    files = {}
    for name in ("US-AAA", "US-BBB"):
        path = tmp_path / name / "history" / f"{name}.nc" if nested else tmp_path / f"{name}.nc"
        path.parent.mkdir(parents=True, exist_ok=True)
        ds = xr.Dataset(coords={"time": pd.date_range("2001-01-01", periods=2, freq="YS"), "lon": 8.0, "lat": 42.0})
        ds.to_netcdf(path)
        if cached:
            files[path] = scanner.station_metadata(ds)

    opened = []
    original = xr.open_dataset

    def track(path, *args, **kwargs):
        opened.append(Path(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(xr, "open_dataset", track)
    progress = []
    df = scanner.scan_station_sim_dir(str(tmp_path), metadata_by_path=files, progress=progress.append)
    assert list(df.ID) == ["US-AAA", "US-BBB"]
    assert list(df.sim_lat) == [42, 42]
    assert list(df.sim_lon) == [8, 8]
    assert list(df.use_syear) == [2001, 2001]
    assert list(df.use_eyear) == [2002, 2002]
    assert opened == ([] if cached else list(map(Path, df.sim_dir)))
    assert "1/2" in progress[0] and "2/2" in progress[-1]


def test_station_metadata_preserves_year_priority_and_independent_fallbacks(tmp_path, monkeypatch):
    from openbench.data import station_scanner as scanner

    paths = [tmp_path / f for f in ("0003.nc", "US-ABC_2004-2005.nc", "US-DEF.nc", "US-XXX.nc")]
    for path in paths:
        path.touch()
    no_coords = scanner.station_metadata(xr.Dataset(coords={"time": pd.date_range("2011", periods=2, freq="YS")}))
    numeric = scanner.station_metadata(xr.Dataset(coords={"time": [1, 2], "lon": 51.0, "lat": 8.0}))
    assert no_coords == scanner.StationMetadata(None, (2011, 2012))
    assert numeric == scanner.StationMetadata((51.0, 8.0), None)
    (tmp_path / "stations.csv").write_text(
        "ID,LON,LAT,SYEAR,EYEAR\n3,9,7,1997,1999\n0003,2,5,1980,1981\nUS-ABC,2,5,1980,1981\nUS-DEF,4,9,1982,1983\n"
    )
    monkeypatch.setattr(xr, "open_dataset", lambda *a, **kw: pytest.fail("Unexpected reopen"))
    cached = dict(zip(paths, (no_coords, no_coords, numeric, numeric)))
    df, dropped = scanner.scan_station_sim_dir(str(tmp_path), metadata_by_path=cached, return_dropped=True)
    # 3 and 0003 are ambiguous; never borrow the first alias's location.
    # US-ABC has no overlap. US-DEF lacks measured years, so it uses the table.
    assert list(df.ID) == ["0003", "US-DEF"]
    assert list(df.use_syear) == [2011, 1982]
    assert list(df.use_eyear) == [2012, 1983]
    assert pd.isna(df.iloc[0].sim_lon)
    assert df.iloc[1].sim_lon == 51
    assert dropped == ["US-ABC_2004-2005", "US-XXX"]


@pytest.mark.parametrize("shape", [(), (1, 2)])
def test_station_year_bounds_require_one_dimensional_dates(shape):
    from openbench.data.station_scanner import _year_bounds

    with pytest.raises(ValueError, match="one-dimensional"):
        _year_bounds(np.full(shape, np.datetime64("2003-02-01")))


def test_station_merge_reuses_probes_and_reports_progress_in_parent(tmp_path, monkeypatch):
    import pickle
    from concurrent.futures import Future

    import openbench.data.station_scanner as scanner

    known = {}
    for name in ("US-AAA", "US-BBB"):
        site = tmp_path / name
        site.mkdir()
        for year in (2000, 2001):
            path = site / f"{year}.nc"
            xr.Dataset(
                {"Q": ("time", [1.0])},
                coords={"time": pd.to_datetime([f"{year}-01-01"]), "lat": 40.0, "lon": -100.0},
            ).to_netcdf(path)
            known[path] = scanner.StationMetadata((-100.0, 40.0), (year, year))

    class SynchronousPool:
        def __init__(self, max_workers, *, mp_context):
            assert max_workers == 2
            assert mp_context.get_start_method() == "spawn"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, *args):
            # Exercise the process boundary. The local callback cannot be pickled.
            fn, payload = pickle.loads(pickle.dumps((function, args)))
            future = Future()
            future.set_result(fn(*payload))
            return future

    monkeypatch.setattr(scanner, "ProcessPoolExecutor", SynchronousPool)
    monkeypatch.setattr(scanner, "_read_metadata", lambda *args: pytest.fail("Station probe repeated"))
    progress = []
    df = scanner.scan_station_sim_dir(
        str(tmp_path),
        output_dir=str(tmp_path / "merged"),
        metadata_by_path=known,
        num_workers=2,
        progress=lambda msg: progress.append(msg),
    )
    assert sorted(df.ID) == ["US-AAA", "US-BBB"]
    assert all(Path(path).is_file() for path in df.sim_dir)
    assert list(df.use_syear) == [2000, 2000]
    assert list(df.use_eyear) == [2001, 2001]
    assert len(progress) == 2 and "2/2" in progress[-1]
