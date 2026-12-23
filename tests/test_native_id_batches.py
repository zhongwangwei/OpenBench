"""High-frequency native IDs must be resolved independently before releasing each batch."""

from contextlib import ExitStack

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data import _processing_yearly as yearly
from openbench.data.processing import DatasetProcessing
from tests.test_native_ids import _reach_snapshot


@pytest.mark.parametrize("budget,broken", [(10**6, False), (1, False), (10, False), (1, True)])
def test_hourly_native_selection_bounds_open_sources(tmp_path, monkeypatch, budget, broken):
    monkeypatch.setattr(yearly, "_NATIVE_BATCH_FILES", 2)
    monkeypatch.setattr(yearly, "_REDUCED_YEAR_MEMORY", budget)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    proc = DatasetProcessing.__new__(DatasetProcessing)
    proc.__dict__.update(
        item="Streamflow",
        sim_source="river",
        sim_data_type="grid",
        sim_varname=["streamflow"],
        casedir=str(tmp_path),
        native_station_ids={"id_var": "feature_id", "ids": {"site": "901"}},
    )
    paths = []
    for hour in (4, 1, 0, 3, 2):
        ds = _reach_snapshot(hour)
        if hour == 4:
            ds.streamflow.encoding = {"scale_factor": 0.5, "dtype": "int32", "_FillValue": -1}
        if hour == 2:
            ds.streamflow.loc[dict(feature_id=901)] = 3.125
        if hour == 3:
            ds.streamflow.loc[dict(feature_id=901)] = np.nan
        if broken and hour == 3:
            ds = ds.sel(feature_id=[902, 903])
        path = tmp_path / f"20120229{hour:02d}00.CHRTOUT_DOMAIN1"
        ds.to_netcdf(path)
        paths.append(str(path))

    active = set()
    select = proc.select_var

    def tracked(*args, **kwargs):
        data, source = select(*args, **kwargs)
        path = args[3]
        active.add(path)
        close = source._close

        def release():
            active.remove(path)
            close()

        source.set_close(release)
        assert len(active) <= 2
        return data, source

    proc.select_var = tracked
    with ExitStack() as stack:
        args = (paths, 2012, "Hour", ["streamflow"], "sim", stack)
        if broken:
            with pytest.raises(ValueError, match="missing native ID"):
                proc._combine_files(*args)
        else:
            data = proc._combine_files(*args)
            assert not active
            assert bool(data.chunks) == (budget < data.nbytes)
            assert data.indexes["time"].equals(pd.date_range("2012-02-29", periods=5, freq="h"))
            yearly._write_netcdf_atomic(data, tmp_path / "out.nc", compression=False)
            with xr.open_dataset(tmp_path / "out.nc") as result:
                np.testing.assert_equal(result.streamflow.sel(_ob_target="901").values, [1, 2, 3.125, np.nan, 5])
    assert not active
    assert not list(scratch.iterdir())
