"""Lite uses the same filenames as the consolidated product's distribution fallback."""

from pathlib import Path

import pandas as pd
import pytest
import xarray as xr
import yaml

from openbench.config.runtime_info import GeneralInfoReader
from openbench.data.registry import manager, scanner
from openbench.util.exceptions import DataProcessingError


@pytest.mark.parametrize("period,frequency,years", [("Daily", "D", [1942, 2025]), ("Monthly", "MS", [1943, 2026])])
def test_lite_scan_and_station_outputs_are_independent(tmp_path, monkeypatch, period, frequency, years):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    base = tmp_path / "Station/Water/StreamFlow"
    full = f"OpenBench_Streamflow_{period}"
    lite = f"OpenBench_Streamflow_Lite_{period}"
    filename = f"{full}_dist.nc"
    folders = {full: base / period, lite: base / "Lite/Reference/Station/Water/StreamFlow" / period}
    for value, folder in enumerate(folders.values(), 1):
        folder.mkdir(parents=True)
        xr.Dataset(
            {
                "discharge": (("station", "time"), [[value, value]], {"units": "m3 s-1"}),
                "lon": ("station", [10.0]),
                "lat": ("station", [20.0]),
                "upstream_area": ("station", [50000.0]),
                "cama_lon_15min": ("station", [10.0]),
                "cama_lat_15min": ("station", [20.0]),
                "cama_alloc_err_15min": ("station", [0.0]),
            },
            coords={"station": [101], "time": pd.date_range("2000-01-01", periods=2, freq=frequency)},
        ).to_netcdf(folder / filename)

    groups = {g.base_name: g for g in scanner.scan_reference_directory(tmp_path, max_workers=1)}
    assert groups.keys() == folders.keys()
    catalog = tmp_path / "catalog.yaml"
    scanner.register_scanned_dataset(groups[lite].variants["Station"], catalog_path=catalog)
    entry = yaml.safe_load(catalog.read_text())[lite]
    ref = manager.get_registry().get_reference(lite)
    scanned_root = Path(entry["root_dir"].replace("${OPENBENCH_REF_ROOT}", str(tmp_path)))
    assert scanned_root == Path(ref.root_dir) == folders[lite]
    assert entry["years"] == list(ref.years) == years
    assert entry["station_matching"]["dataset_file"] == ref.station_matching.dataset_file == filename
    assert entry["variables"]["Streamflow"]["prefix"] == ref.variables["Streamflow"].prefix == filename[:-3]

    readers = []
    for source, folder in folders.items():
        reader = GeneralInfoReader.__new__(GeneralInfoReader)
        reader.__dict__.update(
            item="Streamflow",
            ref_source=source,
            ref_dir=str(folder),
            ref_varname="discharge",
            casedir=str(tmp_path / "case"),
            sim_grid_res=0.25,
            sim_source="SimA",
            sim_syear=2000,
            sim_eyear=2000,
            syear=2000,
            eyear=2000,
            min_year=0,
            min_lon=-180,
            max_lon=180,
            min_lat=-90,
            max_lat=90,
        )
        reader._filter_stations()
        readers.append(reader)
    assert readers[0].ref_fulllist != readers[1].ref_fulllist
    for value, reader in enumerate(readers, 1):
        with xr.open_dataset(reader.stn_list.ref_dir.iloc[0]) as ds:
            assert ds.discharge.values.tolist() == [value, value]

    readers[1].streamflow_max_hii = 5
    with pytest.raises(DataProcessingError, match="requires a per-station HII"):
        readers[1]._filter_stations()

    # Lite v2 retains v1's filename and supplies both spellings of the same index.
    path = folders[lite] / filename
    with xr.open_dataset(path) as original:
        revision = original.isel(station=[0, 0, 0]).load().assign_coords(station=[101, 102, 103])
    for field in ("HII", "hii"):
        revision[field] = ("station", [2.0, 2.1, float("nan")])
    revision.to_netcdf(path)
    for limit, expected in [(2, ["101"]), (None, ["101", "102", "103"])]:
        readers[1].streamflow_max_hii = limit
        readers[1]._filter_stations()
        assert readers[1].stn_list.ID.astype(str).tolist() == expected
