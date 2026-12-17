import numpy as np
import pandas as pd
import xarray as xr


def _processor(tmp_path):
    import openbench.core.comparison as comparison_module

    processor = comparison_module.ComparisonProcessing(
        {
            "general": {
                "basename": "case",
                "basedir": str(tmp_path),
                "compare_grid_res": 0.5,
                "compare_tim_res": "Month",
                "weight": "none",
                "num_cores": 1,
            }
        },
        [],
        [],
    )
    return processor, comparison_module


def _nmls():
    return (
        {
            "general": {"Runoff_sim_source": ["SimA"]},
            "Runoff": {"SimA_data_type": "stn", "SimA_varname": "runoff_sim"},
        },
        {
            "general": {"Runoff_ref_source": "RefA"},
            "Runoff": {"RefA_data_type": "stn", "RefA_varname": "runoff_ref"},
        },
    )


def _write_station_inputs(tmp_path):
    metrics_dir = tmp_path / "metrics"
    data_dir = tmp_path / "data" / "stn_RefA_SimA"
    metrics_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    rows = pd.DataFrame(
        [
            {
                "ID": "A",
                "use_syear": 2000,
                "use_eyear": 2000,
                "bias": -999.0,
                "RMSE": -999.0,
                "correlation": -999.0,
                "SMPI": -999.0,
            },
            {
                "ID": "B",
                "use_syear": 2000,
                "use_eyear": 2000,
                "bias": -999.0,
                "RMSE": -999.0,
                "correlation": -999.0,
                "SMPI": -999.0,
            },
        ]
    )
    rows.to_csv(metrics_dir / "Runoff_stn_RefA_SimA_evaluations.csv", index=False)
    pd.DataFrame(
        [
            {"ID": "A", "status": "ok", "reason": ""},
            {"ID": "B", "status": "unavailable", "reason": "known missing variable"},
        ]
    ).to_csv(data_dir / "Runoff_evaluation_status.csv", index=False)

    times = pd.date_range("2000-01-01", periods=4, freq="MS")
    for station, offset in (("A", 0.0), ("B", 1000.0)):
        # B intentionally has stale numeric files; status sidecar must win.
        xr.Dataset({"runoff_ref": ("time", [1.0, 2.0, 1.0, 2.0])}, coords={"time": times}).to_netcdf(
            data_dir / f"Runoff_ref_{station}_2000_2000.nc"
        )
        xr.Dataset({"runoff_sim": ("time", np.array([2.0, 3.0, 2.0, 3.0]) + offset)}, coords={"time": times}).to_netcdf(
            data_dir / f"Runoff_sim_{station}_2000_2000.nc"
        )


def test_target_taylor_smpi_station_outputs_preserve_unavailable_status(tmp_path, monkeypatch):
    processor, comparison_module = _processor(tmp_path)
    sim_nml, ref_nml = _nmls()
    _write_station_inputs(tmp_path)

    monkeypatch.setattr(comparison_module, "make_scenarios_comparison_Target_Diagram", lambda *a, **k: None)
    monkeypatch.setattr(comparison_module, "make_scenarios_comparison_Taylor_Diagram", lambda *a, **k: None)
    monkeypatch.setattr(
        comparison_module, "make_scenarios_comparison_Single_Model_Performance_Index", lambda *a, **k: None
    )

    processor.scenarios_Target_Diagram_comparison(str(tmp_path), sim_nml, ref_nml, ["Runoff"], [], [], {})
    processor.scenarios_Taylor_Diagram_comparison(str(tmp_path), sim_nml, ref_nml, ["Runoff"], [], [], {})
    processor.scenarios_Single_Model_Performance_Index_comparison(
        str(tmp_path), sim_nml, ref_nml, ["Runoff"], [], [], {}
    )

    outputs = [
        tmp_path / "comparisons" / "Target_Diagram" / "target_diagram_Runoff_stn_RefA_SimA.csv",
        tmp_path / "comparisons" / "Taylor_Diagram" / "taylor_diagram_Runoff_stn_RefA_SimA.csv",
        tmp_path / "comparisons" / "Single_Model_Performance_Index" / "SMPI_Runoff_stn_RefA_SimA.csv",
    ]
    for path in outputs:
        frame = pd.read_csv(path)
        assert not frame.columns.duplicated().any()
        assert -999.0 not in frame.select_dtypes(include=["number"]).to_numpy()
        unavailable = frame.loc[frame["ID"] == "B"].iloc[0]
        assert unavailable["status"] == "unavailable"
        assert unavailable["reason"] == "known missing variable"
        numeric_cols = [col for col in frame.columns if col not in {"ID", "use_syear", "use_eyear", "status", "reason"}]
        assert unavailable[numeric_cols].isna().all()
        available = frame.loc[frame["ID"] == "A"].iloc[0]
        assert available["status"] == "ok"
        assert np.isfinite(available[numeric_cols].astype(float)).any()

    target_summary = pd.read_csv(
        next((tmp_path / "comparisons" / "Target_Diagram").glob("target_diagram*Runoff*RefA.csv")), sep="\t"
    )
    assert np.isfinite(target_summary.filter(like="SimA_").iloc[0].dropna().astype(float)).all()

    taylor_summary = pd.read_csv(
        next((tmp_path / "comparisons" / "Taylor_Diagram").glob("taylor_diagram*Runoff*RefA.csv"))
    )
    assert np.isfinite(taylor_summary.filter(like="SimA_").iloc[0].astype(float)).all()

    smpi_summary = pd.read_csv(
        tmp_path / "comparisons" / "Single_Model_Performance_Index" / "SMPI_comparison.csv", sep="\t"
    )
    assert np.isfinite(smpi_summary[["SMPI", "Lower_CI", "Upper_CI"]].iloc[0].astype(float)).all()


def test_smpi_station_computed_all_undefined_is_unavailable(tmp_path, monkeypatch):
    processor, comparison_module = _processor(tmp_path)
    sim_nml, ref_nml = _nmls()

    metrics_dir = tmp_path / "metrics"
    data_dir = tmp_path / "data" / "stn_RefA_SimA"
    metrics_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    pd.DataFrame([{"ID": "C", "use_syear": 2000, "use_eyear": 2000, "SMPI": -999.0}]).to_csv(
        metrics_dir / "Runoff_stn_RefA_SimA_evaluations.csv", index=False
    )
    times = pd.date_range("2000-01-01", periods=4, freq="MS")
    xr.Dataset({"runoff_ref": ("time", [1.0, 1.0, 1.0, 1.0])}, coords={"time": times}).to_netcdf(
        data_dir / "Runoff_ref_C_2000_2000.nc"
    )
    xr.Dataset({"runoff_sim": ("time", [2.0, 2.0, 2.0, 2.0])}, coords={"time": times}).to_netcdf(
        data_dir / "Runoff_sim_C_2000_2000.nc"
    )
    monkeypatch.setattr(
        comparison_module, "make_scenarios_comparison_Single_Model_Performance_Index", lambda *a, **k: None
    )

    processor.scenarios_Single_Model_Performance_Index_comparison(
        str(tmp_path), sim_nml, ref_nml, ["Runoff"], [], [], {}
    )

    frame = pd.read_csv(tmp_path / "comparisons" / "Single_Model_Performance_Index" / "SMPI_Runoff_stn_RefA_SimA.csv")
    row = frame.iloc[0]
    assert row["status"] == "unavailable"
    assert row["reason"] == "computed SMPI metrics are undefined"
    assert row[["SMPI", "Lower_CI", "Upper_CI"]].isna().all()
    assert -999.0 not in frame.select_dtypes(include=["number"]).to_numpy()


def test_station_diagram_unknown_missing_file_remains_fatal(tmp_path, monkeypatch):
    methods = [
        ("scenarios_Target_Diagram_comparison", "make_scenarios_comparison_Target_Diagram"),
        ("scenarios_Taylor_Diagram_comparison", "make_scenarios_comparison_Taylor_Diagram"),
        (
            "scenarios_Single_Model_Performance_Index_comparison",
            "make_scenarios_comparison_Single_Model_Performance_Index",
        ),
    ]
    for method_name, renderer_name in methods:
        case_dir = tmp_path / method_name
        processor, comparison_module = _processor(case_dir)
        sim_nml, ref_nml = _nmls()
        (case_dir / "metrics").mkdir(parents=True)
        (case_dir / "data" / "stn_RefA_SimA").mkdir(parents=True)
        pd.DataFrame([{"ID": "A", "use_syear": 2000, "use_eyear": 2000}]).to_csv(
            case_dir / "metrics" / "Runoff_stn_RefA_SimA_evaluations.csv", index=False
        )
        monkeypatch.setattr(comparison_module, renderer_name, lambda *a, **k: None)

        try:
            getattr(processor, method_name)(str(case_dir), sim_nml, ref_nml, ["Runoff"], [], [], {})
        except FileNotFoundError:
            continue
        raise AssertionError(f"{method_name} hid an unrecorded station file gap")


def _run_station_taylor(tmp_path, monkeypatch):
    processor, comparison_module = _processor(tmp_path)
    sim_nml, ref_nml = _nmls()
    monkeypatch.setattr(comparison_module, "make_scenarios_comparison_Taylor_Diagram", lambda *a, **k: None)
    processor.scenarios_Taylor_Diagram_comparison(str(tmp_path), sim_nml, ref_nml, ["Runoff"], [], [], {})
    folder = tmp_path / "comparisons" / "Taylor_Diagram"
    return (
        pd.read_csv(folder / "taylor_diagram_Runoff_stn_RefA_SimA.csv").set_index("ID"),
        pd.read_csv(folder / "taylor_diagram__Runoff__RefA.csv").iloc[0],
    )


def test_station_taylor_uses_only_complete_stations_for_all_four_means(tmp_path, monkeypatch):
    _write_station_inputs(tmp_path)
    data = tmp_path / "data" / "stn_RefA_SimA"
    (data / "Runoff_evaluation_status.csv").unlink()
    times = pd.date_range("2000-01-01", periods=4, freq="MS")
    xr.Dataset({"runoff_ref": ("time", np.zeros(4))}, coords={"time": times}).to_netcdf(
        data / "Runoff_ref_B_2000_2000.nc"
    )
    xr.Dataset({"runoff_sim": ("time", [0.0, 8.0, 0.0, 8.0])}, coords={"time": times}).to_netcdf(
        data / "Runoff_sim_B_2000_2000.nc"
    )
    rows, summary = _run_station_taylor(tmp_path, monkeypatch)
    assert rows.loc["A", "status"] == "ok"
    assert rows.loc["B", "status"] == "partial"
    assert "correlation" in rows.loc["B", "reason"]
    assert rows.loc["B", "std_s"] == 4.0
    assert rows.loc["B", "std_o"] == 0.0
    np.testing.assert_allclose(
        summary[["SimA_std", "SimA_std_ref", "SimA_COR", "SimA_RMS_mean", "Reference_std"]].astype(float),
        [0.5, 0.5, 1.0, 0.0, 0.5],
        atol=1.0e-6,
    )


def test_station_taylor_has_no_summary_when_every_station_incomplete(tmp_path, monkeypatch):
    _write_station_inputs(tmp_path)
    data = tmp_path / "data" / "stn_RefA_SimA"
    xr.Dataset({"runoff_ref": ("time", [1.0])}, coords={"time": [pd.Timestamp("2000-01-01")]}).to_netcdf(
        data / "Runoff_ref_A_2000_2000.nc"
    )
    rows, summary = _run_station_taylor(tmp_path, monkeypatch)
    assert rows.loc["A", "status"] == "partial"
    assert rows.loc["B", "status"] == "unavailable"
    assert summary.filter(like="SimA_").isna().all()
    assert pd.isna(summary["Reference_std"])


def test_station_taylor_preserves_pair_specific_reference_std(tmp_path, monkeypatch):
    import openbench.core._comparison_taylor as taylor

    processor, comparison_module = _processor(tmp_path)
    sim_nml, ref_nml = _nmls()
    sim_nml["general"]["Runoff_sim_source"].append("SimB")
    sim_nml["Runoff"].update(SimB_data_type="stn", SimB_varname="runoff_sim")
    monkeypatch.setattr(comparison_module, "make_scenarios_comparison_Taylor_Diagram", lambda *args: None)
    monkeypatch.setattr(taylor, "_station_evaluation_frame", lambda *a, **kw: pd.DataFrame({"ID": ["site"]}))

    def pair(handler, basedir, item, ref, sim, *args, **kwargs):
        data = xr.DataArray([1.0, 3.0, 1.0, 3.0], dims="time")
        return data, data * (2 if sim == "SimB" else 1)

    monkeypatch.setattr(taylor, "_load_station_pair", pair)
    processor.scenarios_Taylor_Diagram_comparison(str(tmp_path), sim_nml, ref_nml, ["Runoff"], [], [], {})
    folder = tmp_path / "comparisons" / "Taylor_Diagram"
    summary = pd.read_csv(folder / "taylor_diagram__Runoff__RefA.csv").iloc[0]
    assert summary["Reference_std"] == summary["SimA_std_ref"] == 1.0
    assert summary["SimB_std_ref"] == 2.0
    assert summary["SimB_RMS_mean"] == 1.0
    assert summary["SimB_RMS"] == 0.0  # Diagram geometry still uses the shared reference point.


def _run_target_smpi(tmp_path, monkeypatch, station_ids):
    processor, module = _processor(tmp_path)
    for name in ("Target_Diagram", "Single_Model_Performance_Index"):
        monkeypatch.setattr(module, "make_scenarios_comparison_" + name, lambda *args, **kwargs: None)
    (tmp_path / "metrics").mkdir()
    pd.DataFrame({"ID": station_ids}).to_csv(tmp_path / "metrics/Runoff_stn_RefA_SimA_evaluations.csv", index=False)
    return processor


def test_empty_station_target_and_smpi_write_headers_and_missing_summary(tmp_path, monkeypatch):
    processor = _run_target_smpi(tmp_path, monkeypatch, [])
    for name, stem, summary, columns in (
        ("Target_Diagram", "target_diagram", "target_diagram__Runoff__RefA", ["bias", "rmse", "CRMSD"]),
        ("Single_Model_Performance_Index", "SMPI", "SMPI_comparison", ["SMPI", "Lower_CI", "Upper_CI"]),
    ):
        getattr(processor, f"scenarios_{name}_comparison")(str(tmp_path), *_nmls(), ["Runoff"], [], [], {})
        folder = tmp_path / "comparisons" / name
        frame = pd.read_csv(folder / f"{stem}_Runoff_stn_RefA_SimA.csv")
        assert frame.empty and set(["ID", "status", "reason", *columns]).issubset(frame)
        values = pd.read_csv(folder / f"{summary}.csv", sep="\t").iloc[0]
        assert values.drop(labels=["Item", "Reference", "Simulation"], errors="ignore").isna().all()


def test_partial_station_target_and_smpi_keep_values_and_exclude_missing_inputs(tmp_path, monkeypatch):
    from openbench.core import _comparison_smpi as smpi
    from openbench.core import _comparison_target as target

    processor = _run_target_smpi(tmp_path, monkeypatch, ["A", "B"])

    def pair(*args, **kwargs):
        base = xr.DataArray([1.0, 2.0], dims=["time"])
        return base + (1 if args[5].ID == "A" else 9), base

    monkeypatch.setattr(target, "_load_station_pair", pair)
    monkeypatch.setattr(smpi, "_load_station_pair", pair)
    monkeypatch.setattr(processor, "ubRMSE", lambda s, o: 0.0 if s[0] < 5 else np.nan)
    monkeypatch.setattr(smpi, "bootstrap_means", lambda s, *_: [1.0, 2.0] if s[0] < 5 else [])
    processor.scenarios_Target_Diagram_comparison(str(tmp_path), *_nmls(), ["Runoff"], [], [], {})
    processor.scenarios_Single_Model_Performance_Index_comparison(str(tmp_path), *_nmls(), ["Runoff"], [], [], {})

    folder = tmp_path / "comparisons" / "Target_Diagram"
    details = pd.read_csv(folder / "target_diagram_Runoff_stn_RefA_SimA.csv").set_index("ID")
    assert details.loc["B", "status"] == "partial"
    assert "CRMSD" in details.loc["B", "reason"]
    assert details.loc["B", "bias"] == 9
    summary = pd.read_csv(folder / "target_diagram__Runoff__RefA.csv", sep="\t").iloc[0]
    assert summary["SimA_bias"] == 1
    folder = tmp_path / "comparisons" / "Single_Model_Performance_Index"
    details = pd.read_csv(folder / "SMPI_Runoff_stn_RefA_SimA.csv").set_index("ID")
    assert details.loc["B", "status"] == "partial"
    assert "Lower_CI" in details.loc["B", "reason"]
    assert details.loc["B", "SMPI"] > details.loc["A", "SMPI"]
    summary = pd.read_csv(folder / "SMPI_comparison.csv", sep="\t").iloc[0]
    for name in ("SMPI", "Lower_CI", "Upper_CI"):
        np.testing.assert_allclose(summary[name], details.loc["A", name], atol=1e-4)


def test_taylor_station_summary_preserves_double_precision():
    from openbench.core._comparison_taylor import _station_taylor_results

    rows = pd.DataFrame({"ID": ["A", "B"]})
    results = [dict(std_s=value, std_o=1, CRMSD=2, correlation=1) for value in (1.0, 1.00000002)]
    _, summary = _station_taylor_results(rows, results)
    assert summary.std_sim == np.mean([1.0, 1.00000002])


def test_target_excludes_partial_station_with_undefined_rmse(tmp_path, monkeypatch):
    from openbench.core import _comparison_target as target

    processor = _run_target_smpi(tmp_path, monkeypatch, ["A", "B"])

    def pair(*args, **kwargs):
        base = xr.DataArray([1.0, 2.0], dims=["time"])
        return base + (1 if args[5].ID == "A" else 9), base

    monkeypatch.setattr(target, "_load_station_pair", pair)
    monkeypatch.setattr(processor, "RMSE", lambda s, o: 1.0 if s[0] < 5 else np.nan)
    processor.scenarios_Target_Diagram_comparison(str(tmp_path), *_nmls(), ["Runoff"], [], [], {})
    folder = tmp_path / "comparisons" / "Target_Diagram"
    summary = pd.read_csv(folder / "target_diagram__Runoff__RefA.csv", sep="\t").iloc[0]
    assert summary["SimA_bias"] == 1
