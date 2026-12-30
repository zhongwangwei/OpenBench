"""Native calendars and history windows must survive partial-year selection."""

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data import cama
from openbench.data.mpas import prepare_entry
from tests.test_cama_native import _output, _processor
from tests.test_mpas_river import _shifted_river


@pytest.mark.parametrize("fmt", ["nc", "bin"])
@pytest.mark.parametrize("hours", [6, 24])
def test_partial_gregorian_leap_year_preserves_february_29(tmp_path, fmt, hours):
    path = _output(tmp_path / "model", fmt, False, hours=hours)
    if fmt == "nc":
        with netCDF4.Dataset(path, "r+") as ds:
            ds["time"].calendar = "standard"
    else:
        nml = path.parent / "input_cmf.nam"
        nml.write_text(nml.read_text().replace(".FALSE.", ".TRUE."))
    layout = cama.inspect_file(path, allow_partial=True)
    expected = pd.date_range("2000-01-01", "2000-12-31", freq=f"{hours}h", inclusive="left")
    assert layout.time().equals(expected + pd.Timedelta(hours=hours / 2))


@pytest.mark.parametrize("kind", ["grid", "stn"])
def test_partial_leap_year_strict_march_values(tmp_path, kind):
    path = _output(tmp_path / "model", "nc", False)
    with netCDF4.Dataset(path, "r+") as ds:
        ds["time"].calendar = "standard"
    processor = _processor(tmp_path, path, kind, strict=True)
    processor.date_range = ["2000-03-01", "2000-03-02"]
    processor.prepare_source("sim")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as ds:
        np.testing.assert_array_equal(ds.outflw.sel(lat=30.625, lon=114.625), [10060, 10061])


def test_cama_missing_shifted_source_year_reports_missing_file(tmp_path):
    path = _output(tmp_path / "model", "nc", True, hours=6)
    processor = _processor(tmp_path, path, "stn", frequency="6Hour")
    processor.compare_tzone = 8
    processor.date_range = ["2000-01-01 00:00", "2000-01-01 06:00"]
    with pytest.raises(FileNotFoundError, match=r"CaMa-Flood.*1999"):
        processor.prepare_source("sim")


def test_mpas_rejects_disjoint_project_dates_in_all_modes(tmp_path):
    entry, project = _shifted_river(tmp_path, 0, "start", [2001])
    project.date_range = ["2002-01-01", "2002-03-31"]
    for mode in ("quick", "deep", "run"):
        with pytest.raises(ValueError, match=r"date_range.*years"):
            prepare_entry(entry, project, ["Streamflow"], mode=mode)
    assert not project.output_dir.exists()


@pytest.mark.parametrize(
    "target,start,end",
    [
        ("Day", "2001-06-01", "2001-06-01"),
        ("Day", "2001-06-01 02:00", "2001-06-02 02:00"),
        ("Month", "2001-06-01", "2001-06-15"),
        ("Month", "2001-06-15", "2001-06-30"),
    ],
)
def test_clipping_cannot_hide_shifted_river_crossing_target_boundary(tmp_path, target, start, end):
    entry, project = _shifted_river(tmp_path, 2, "auto", [2001])
    project.tim_res = target
    project.date_range = [start, end]
    for mode in ("deep", "run"):
        with pytest.raises(ValueError, match="crosses a target"):
            prepare_entry(entry, project, ["Streamflow"], mode=mode)
    assert not list(project.output_dir.rglob("riverlake_2001.nc"))


def test_shifted_river_allows_clipping_inside_one_natural_month(tmp_path):
    entry, project = _shifted_river(tmp_path, 2, "auto", [2001])
    project.tim_res = "Month"
    project.date_range = ["2001-06-15", "2001-06-15"]
    prepare_entry(entry, project, ["Streamflow"], mode="deep")
    prepare_entry(entry, project, ["Streamflow"])
    with xr.open_dataset(next(project.output_dir.rglob("riverlake_2001.nc"))) as ds:
        # Four hours come from the window labelled June 16 00:00 UTC.
        assert ds.f_discharge.values[0, 0, 0] == pytest.approx(15 + 4 / 24)
