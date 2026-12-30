import numpy as np
import xarray as xr

from openbench.util.converttype import Convert_Type


def test_convert_nc_preserves_float64_time_coordinate_precision():
    data = xr.DataArray(
        np.array([1.0, 2.0], dtype="float64"),
        dims=("time",),
        coords={"time": np.array([1_700_000_000.123456, 1_700_000_001.123456], dtype="float64")},
        name="var",
    )

    out = Convert_Type.convert_nc(data)

    assert out.dtype == np.float32
    assert out.coords["time"].dtype == np.float64
    np.testing.assert_array_equal(out.coords["time"].values, data.coords["time"].values)


def test_numeric_time_bounds_survive_conversion_as_fields_or_coordinates():
    from openbench.data.time_position import read_time_bounds

    labels = np.array(["2020-01-01T01", "2020-01-01T02"], dtype="datetime64[ns]")
    ends = labels.astype("datetime64[s]").astype(float)
    raw = xr.Dataset({"q": ("time", [1.0, 2.0])}, coords={"time": labels})
    raw.time.encoding["units"] = "seconds since 1970-01-01"
    raw["time_bnds"] = (("time", "nv"), np.column_stack([ends - 3600, ends]))
    np.testing.assert_array_equal(Convert_Type.convert_nc(raw.time_bnds), raw.time_bnds)
    named = raw.rename(time_bnds="clock_limits").set_coords("clock_limits")
    named.time.encoding["bounds"] = "clock_limits"
    history = raw.drop_vars("time_bnds")
    history["history_window_end_minutes"] = ("time", (labels - np.datetime64("1900-01-01")) / np.timedelta64(1, "m"))
    history["history_window_seconds"] = ("time", [3600.0, 3600.0])
    for ds in (raw, named, history):
        result = Convert_Type.convert_nc(ds)
        assert result.q.dtype == np.float32
        starts, stops = read_time_bounds(result)
        np.testing.assert_array_equal(starts, labels - np.timedelta64(1, "h"))
        np.testing.assert_array_equal(stops, labels)
