"""Custom Python filters belong to users. Built-in sources use the registry."""

from importlib.resources import files

import pytest

from openbench.data.custom import variable_filter


def test_package_contains_no_station_filters():
    assert not [p.name for p in files("openbench.data.custom").iterdir() if p.name.endswith("_filter.py")]


@pytest.mark.parametrize("source", ["CH4_FluxnetANN", "GEBA", "HydroWeb", "LAI_Yuan2011", "ResOpsUS"])
def test_old_source_names_only_load_explicit_user_extensions(tmp_path, monkeypatch, source):
    monkeypatch.setenv("OPENBENCH_CUSTOM_DIR", str(tmp_path))
    assert variable_filter(source) == (None, None)
    (tmp_path / f"{source}_filter.py").write_text(f"def filter_{source}(info): return info\n")
    _, select = variable_filter(source)
    assert select("user") == "user"


def test_user_station_filter_runs_before_direct_lookup_with_aux_vars(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    import xarray as xr

    from openbench.data.processing import StationDatasetProcessing

    monkeypatch.setenv("OPENBENCH_CUSTOM_DIR", str(tmp_path))
    (tmp_path / "MyGauge_filter.py").write_text(
        "def filter_MyGauge(info, ds):\n    return info, ds['q'].where(ds['qc'] == 1)\n"
    )
    times = pd.date_range("2001-01-01", periods=3, freq="D")
    ds = xr.Dataset(
        {"q": ("time", [1.0, 2.0, 3.0], {"units": "m3 s-1"}), "qc": ("time", [1, 0, 1])},
        coords={"time": times},
    )
    path = tmp_path / "obs.nc"
    ds.to_netcdf(path)

    proc = object.__new__(StationDatasetProcessing)
    proc.__dict__.update(
        sim_source="sim",
        ref_source="ref",
        ref_model="MyGauge",
        item="Streamflow",
        ref_varname=["q"],
        ref_varunit="m3 s-1",
        ref_tim_res="Day",
        compare_tim_res="1D",
        ref_time_position="start",
        ref_data_type="stn",
        sim_data_type="grid",
    )
    decoded = proc._decode_station_data(xr.open_dataset(path), "ref")
    assert "qc" in decoded.data_vars
    out = proc.process_single_station_data(decoded, 2001, 2001, "ref")
    np.testing.assert_allclose(out.values[:3], [1.0, np.nan, 3.0])
