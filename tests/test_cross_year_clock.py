"""Yearly I/O must not change the origin or contents of multi-day comparison bins."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data._processing_config import USE_NEW_FREQ_ALIASES
from tests.test_cama_native import _output, _processor
from tests.test_yearly_grid_io import _processor as grid_processor


def _two_native_years(tmp_path):
    path = _output(tmp_path / "model", "bin", True)
    second = _output(tmp_path / "second", "bin", False)
    (np.fromfile(second, dtype="<f4") + 366).astype("<f4").tofile(path.parent / "outflw2001.bin")
    return path


def test_native_station_bins_only_use_each_sites_requested_years(tmp_path):
    proc = _processor(tmp_path, _two_native_years(tmp_path), "stn")
    proc.maxyear = proc.sim_eyear = proc.use_eyear = proc.eyear = 2001
    proc.date_range = ["2000-12-28", "2001-01-09"]
    proc.compare_tim_res = "8D"
    proc.station_list = pd.concat(
        [proc.station_list, proc.station_list.assign(ID="later", use_syear=2001, use_eyear=2001)], ignore_index=True
    )
    proc.prepare_source("sim")
    for station, labels, values in [
        ("near", ["2000-12-28"], [10363.5]),
        ("later", ["2001-01-01", "2001-01-09"], [10369.5, 10374]),
    ]:
        with xr.open_dataset(next((tmp_path / "data").rglob(f"*_{station}_*.nc"))) as result:
            np.testing.assert_array_equal(result.indexes["time"], pd.to_datetime(labels))
            np.testing.assert_allclose(result.outflw.values.ravel(), values)


@pytest.mark.parametrize(
    ("freq", "workers", "end"),
    [
        ("8D", 2, "2001-01-09"),
        ("7D", 1, "2001-01-02"),
        ("3ME" if USE_NEW_FREQ_ALIASES else "3M", 1, "2001-02-16"),
        ("72h", 1, "2001-01-09"),
    ],
)
def test_native_grid_and_station_use_the_same_continuous_bins(tmp_path, freq, workers, end):
    path = _two_native_years(tmp_path)
    dates = pd.date_range("2000-12-28", end, freq="D")
    expected = pd.Series(10362 + np.arange(len(dates)), index=dates).resample(freq).mean()
    for kind in ("stn", "grid"):
        root = tmp_path / kind
        root.mkdir()
        proc = _processor(root, path, kind)
        proc.maxyear = proc.sim_eyear = proc.use_eyear = proc.eyear = 2001
        if kind == "stn":
            proc.station_list.loc[:, "use_eyear"] = 2001
        else:
            proc.num_cores = workers
        proc.compare_tim_res = freq
        proc.date_range = ["2000-12-28", end]
        proc.prepare_source("sim")
        with xr.open_dataset(next((root / "data").rglob("*.nc"))) as ds:
            actual = ds.outflw.sel(lat=30.625, lon=114.625)
            np.testing.assert_array_equal(actual.indexes["time"], expected.index)
            np.testing.assert_allclose(actual.values, expected.values, rtol=0, atol=1e-3)


@pytest.mark.parametrize(
    ("freq", "start", "end"),
    [
        ("2YE" if USE_NEW_FREQ_ALIASES else "2Y", "2000-12-30", "2001-01-10"),
        ("3ME" if USE_NEW_FREQ_ALIASES else "3M", "2000-11-28", "2001-12-31"),
        ("3ME" if USE_NEW_FREQ_ALIASES else "3M", "2000-11-28", "2000-12-31"),
    ],
)
@pytest.mark.parametrize("kind", ["grid", "stn", "mixed"])
def test_right_labels_outside_requested_years_keep_their_samples(tmp_path, freq, start, end, kind):
    path = _two_native_years(tmp_path)
    last = pd.Timestamp(end).year
    proc = _processor(tmp_path, path, "grid" if kind == "grid" else "stn")
    proc.maxyear = proc.sim_eyear = proc.use_eyear = proc.eyear = last
    proc.date_range = [start, end]
    proc.compare_tim_res = freq
    if kind != "grid":
        proc.station_list.loc[:, "use_eyear"] = last
        if kind == "mixed":
            other = proc.station_list.assign(ID="other", use_syear=last)
            proc.station_list = pd.concat([proc.station_list, other], ignore_index=True)
    proc.prepare_source("sim")
    dates = pd.date_range("2000-01-01", end)
    samples = pd.Series(10000 + np.arange(len(dates)), index=dates).loc[start:]
    files = list((tmp_path / "data").rglob("*.nc"))
    assert len(files) == (2 if kind == "mixed" else 1)
    for file in files:
        expected = (samples.loc[str(last) :] if "_other_" in file.name else samples).resample(freq).mean()
        with xr.open_dataset(file) as result:
            actual = result.outflw.sel(lat=30.625, lon=114.625)
            np.testing.assert_array_equal(actual.indexes["time"], expected.index)
            np.testing.assert_allclose(actual.values, expected.values, rtol=0, atol=1e-3)
    assert not list((tmp_path / "scratch").glob("*.nc"))


@pytest.mark.parametrize(
    ("groupby", "freq", "end"),
    [
        ("single", "8D", 2002),
        ("year", "8D", 2002),
        ("month", "8D", 2002),
        ("year", "1W", 2002),
        ("year", "2YE" if USE_NEW_FREQ_ALIASES else "2Y", 2002),
        ("year", "2YE" if USE_NEW_FREQ_ALIASES else "2Y", 2003),
    ],
)
def test_cross_year_bins_sum_raw_hourly_amounts(tmp_path, groupby, freq, end):
    (tmp_path / "scratch").mkdir()
    (tmp_path / "data").mkdir()
    proc = grid_processor(tmp_path)
    proc.item = "Precipitation"
    proc.sim_varunit = "mm"
    proc.compare_tim_res = freq
    proc.maxyear = end
    proc.date_range = ["2001-12-30", f"{end}-01-10"]
    proc.get_optimal_cores = lambda size: 1
    dates = pd.date_range("2001-01-01", f"{end}-12-31 18:00", freq="6h") + pd.Timedelta(hours=3)
    data = np.ones((len(dates), 2, 2), dtype="f4")
    data[dates.year == 2002] = 2
    data[:, 1, 1] = np.nan
    ds = xr.Dataset(
        {"q": (("time", "lat", "lon"), data, {"units": "mm"})},
        coords={"time": dates, "lat": [0.5, 1.5], "lon": [0.5, 1.5]},
    )
    if groupby == "single":
        ds.to_netcdf(tmp_path / "data_.nc")
    else:
        for year in range(2001, end + 1):
            ds.sel(time=str(year)).to_netcdf(tmp_path / f"data_{year}.nc")
    params = dict(
        data_dir=str(tmp_path),
        datasource="sim",
        prefix="data_",
        suffix="",
        varname=["q"],
        varunit="mm",
        tim_res="6h",
        data_groupby=groupby,
        syear=2001,
        eyear=end,
    )
    proc.process_grid_data(params)
    expected = pd.Series(data[:, 0, 0], index=dates).loc[slice(*proc.date_range)].resample(freq).sum()
    with xr.open_dataset(proc.get_output_filename(params)) as result:
        np.testing.assert_array_equal(result.indexes["time"], expected.index)
        np.testing.assert_allclose(result.q[:, 0, 0], expected.values)
        assert result.q[:, 1, 1].isnull().all()
    assert not list((tmp_path / "scratch").glob("*.nc"))
