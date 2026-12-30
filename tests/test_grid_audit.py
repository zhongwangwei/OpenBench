"""Read-only grid audit must count decoded cells, not chunks or packed codes."""

import numpy as np
import pytest
from netCDF4 import Dataset

from openbench.data import grid_audit


def test_audit_packed_grid_tiled_across_space_and_time(tmp_path, monkeypatch):
    monkeypatch.setattr(grid_audit, "_BLOCK_CELLS", 4)
    path = tmp_path / "数据.nc"
    with Dataset(path, "w") as ds:
        for name, size in (("lat", 2), ("time", 3), ("lon", 3)):
            ds.createDimension(name, size)
            ds.createVariable(name, "i4", name)[:] = range(size)
        ds["time"].units = "days since 2000-02-28"
        ds["time"].calendar = "360_day"
        ds["time"][:] = [0, 2, 3]
        ds["lat"][:] = [1, 0]
        v = ds.createVariable("frac", "i2", ("lat", "time", "lon"), fill_value=-999)
        v[:] = -999
        v[1, 0, 2] = 8
        v[0, 2, :] = [1, -1, 11]
        v.scale_factor = 0.1
        v.units = "fraction"
    with Dataset(path) as ds:
        result = grid_audit.audit_field(ds, ds["frac"], "Inundation_Fraction", "fraction", 1, "Day")
    assert result["valid"] == 4
    assert result["minimum"] == pytest.approx(-0.1)
    assert result["maximum"] == pytest.approx(1.1)
    assert result["out_of_range"] == 2
    assert result["empty_times"] == ["2000-02-30T00:00:00"]
    assert any("gap" in w for w in result["warnings"])


def test_fully_zero_grid_is_distinct_from_masked_and_partly_zero_tiles(tmp_path, monkeypatch):
    monkeypatch.setattr(grid_audit, "_BLOCK_CELLS", 2)
    with Dataset(tmp_path / "daily.nc", "w") as ds:
        for name, n in (("lat", 2), ("time", 4), ("lon", 3)):
            ds.createDimension(name, n)
            ds.createVariable(name, "i4", name)[:] = range(n)
        ds["time"].units = "days since 2000-01-01"
        field = ds.createVariable("Rn", "f4", ("lat", "time", "lon"), fill_value=-999)
        field.units = "W m-2"
        field[:, :3, :] = 0
        field[1, 1, 2] = 1
        field[1, 2, 2] = -999
        result = grid_audit.audit_field(ds, field, "Net_Radiation", "W m-2", 1, "Day")
        assert result["all_zero_times"] == ["2000-01-01T00:00:00"]
        assert result["empty_times"] == ["2000-01-04T00:00:00"]
        assert result["valid"] == 17
        assert any("all-zero" in issue for issue in result["warnings"])
        quick = grid_audit.audit_field(ds, field, "Net_Radiation", "W m-2", 1, "Day", zeros_only=True)
        assert quick["all_zero_times"] == result["all_zero_times"]
        assert quick["slices_checked"] == 4
        assert "valid" not in quick and "empty_times" not in quick


def test_zero_check_uses_decoded_year_window_and_rejects_masked_zero(tmp_path):
    with Dataset(tmp_path / "packed.nc", "w") as ds:
        for name, n in (("lat", 2), ("lon", 3), ("time", 5)):
            ds.createDimension(name, n)
            ds.createVariable(name, "i4", name)[:] = range(n)
        ds["time"].units = "days since 2000-12-31"
        field = ds.createVariable("q", "i2", ("lat", "lon", "time"), fill_value=0)
        field[:] = 2
        field[1, 2, 2] = 0
        field[1, 2, 3] = 3
        field.scale_factor = 0.5
        field.add_offset = -1.0
        args = ds, field, "Streamflow", None, None, "Day"
        full = grid_audit.audit_field(*args, year=2001)
        fast = grid_audit.audit_field(*args, year=2001, zeros_only=True)
        assert fast["all_zero_times"] == full["all_zero_times"] == ["2001-01-01T00:00:00", "2001-01-04T00:00:00"]


def test_zero_check_stops_after_disproving_all_slices():
    class Field:
        shape = (3, 720, 1440)
        size = 3 * 720 * 1440
        ndim = 3

        def chunking(self):
            return "contiguous"

        def __getitem__(self, key):
            assert key == (slice(0, 3), slice(0, 1), slice(0, 1))
            return np.array([1, np.nan, np.inf])[:, None, None]

    assert not grid_audit._zero_planes(Field(), 0, [(0, 3), (0, 720), (0, 1440)]).any()


def test_fixed_mask_reuses_decoded_tiles_and_filters_by_year(tmp_path, monkeypatch):
    monkeypatch.setattr(grid_audit, "_BLOCK_CELLS", 5)
    reads = []

    class Tracked:
        def __getattr__(self, name):
            return getattr(field, name)

        def __getitem__(self, key):
            reads.append(key)
            return field[key]

    with Dataset(tmp_path / "packed.nc", "w") as ds:
        for name, size in (("lat", 2), ("lon", 3), ("time", 4)):
            ds.createDimension(name, size)
            ds.createVariable(name, "i4", name)[:] = range(size)
        ds["time"].units = "days since 2000-12-31"
        field = ds.createVariable("q", "i2", ("lat", "lon", "time"), fill_value=-999)
        field.units = "K"
        field[:] = 10
        field[1, 2, :2] = -999
        field.scale_factor = 0.5
        field.add_offset = 270.0
        args = ds, Tracked(), "Temperature", "K", 1, "Day"
        plain = grid_audit.audit_field(*args, year=2001)
        baseline = reads.copy()
        reads.clear()
        row = grid_audit.audit_field(*args, year=2001, fixed_mask=True)
        assert reads == baseline and len(reads) > 1
        (checked,) = grid_audit.compare_masks([row])
        assert checked["mask_mismatch_times"] == ["2001-01-01T00:00:00"]
        assert checked["mask_reference_cells"] == 6
        assert checked["valid"] == plain["valid"] == 17
        assert checked["minimum"] == plain["minimum"] == 275
        assert not plain["warnings"] and "mask_mismatch_times" not in plain


@pytest.mark.filterwarnings("ignore:WARNING:UserWarning")
def test_text_validity_bounds_are_reported_without_masking_observations(tmp_path):
    with Dataset(tmp_path / "radiation.nc", "w") as ds:
        for name in ("lat", "lon"):
            ds.createDimension(name, 2)
            ds.createVariable(name, "f4", name)[:] = [0, 1]
        field = ds.createVariable("Rn", "f4", ("lat", "lon"))
        field.units = "W m-2"
        field[:] = [[-10, 0], [100, 200]]
        field.valid_min = "  0.0"
        field.valid_max = "  500.0"
        # Isolate OpenBench diagnostics from version-dependent backend warnings.
        field.set_auto_mask(False)
        args = ds, field, "Net_Radiation", "W m-2", 1, "Month"
        for zeros_only in (True, False):
            row = grid_audit.audit_field(*args, zeros_only=zeros_only)
            assert any("valid_min" in s and "valid_max" in s and "text" in s for s in row["warnings"])
        assert row["valid"] == 4 and row["minimum"] == -10
        field.valid_min = np.float32(-10)
        field.valid_max = np.float32(500)
        assert not any("valid_min" in s for s in grid_audit.audit_field(*args)["warnings"])


def test_single_file_year_and_unordered_coordinates(tmp_path):
    path = tmp_path / "sample.nc"
    with Dataset(path, "w") as ds:
        for name, coords in (("lat", [0, 1, 0]), ("lon", [1, 2]), ("time", [0, 1, 2])):
            ds.createDimension(name, len(coords))
            ds.createVariable(name, "i4", name)[:] = coords
        ds["time"].units = "days since 2000-12-31"
        v = ds.createVariable("t", "f4", ("time", "lat", "lon"))
        v.units = "K"
        v[:] = 275
        v[0] = -999
        v[1, 0, 0] = np.inf
        v[2] = np.nan
    with Dataset(path) as ds:
        result = grid_audit.audit_field(ds, ds["t"], "Surface_Air_Temperature", "degC", 1, "Day", year=2001)
        with pytest.raises(ValueError, match="2002"):
            grid_audit.audit_field(ds, ds["t"], "Surface_Air_Temperature", "degC", 1, "Day", year=2002)
    assert result["valid"] == 5
    assert result["minimum"] == 275
    assert result["out_of_range"] == 0
    assert result["infinities"] == 1
    assert result["empty_times"] == ["2001-01-02T00:00:00"]
    assert any("lat" in w for w in result["warnings"])
    assert any("unit" in w for w in result["warnings"])


def test_degree_axes_with_projection_metadata(tmp_path):
    with Dataset(tmp_path / "flux.nc", "w") as ds:
        for name, axis, units in (("lon", "x", "degrees_east"), ("lat", "y", "degrees_north")):
            ds.createDimension(name, 2)
            coord = ds.createVariable(name, "f8", name)
            coord.standard_name = f"projection_{axis}_coordinate"
            coord.units = units
            coord[:] = [0, 1]
        field = ds.createVariable("gpp", "f4", ("lat", "lon"))
        field[:] = 1
        field.units = "gC m-2 day-1"
        row = grid_audit.audit_field(ds, field, "Gross_Primary_Productivity", field.units, 1, "Day")
        assert not any("coordinate" in w for w in row["warnings"])
        ds["lon"].units = "m"
        row = grid_audit.audit_field(ds, field, "Gross_Primary_Productivity", field.units, 1, "Day")
        assert any("lon coordinate" in w for w in row["warnings"])


@pytest.mark.parametrize("clock", ["time", "valid_time"])
def test_time_gap_between_scalar_dated_grid_files(tmp_path, clock):
    tail: list = []
    for day in (1, 3):
        path = tmp_path / f"q_{day}.nc"
        with Dataset(path, "w") as ds:
            t = ds.createVariable(clock, "i4")
            t.units = "days since 2001-01-01"
            t.assignValue(day - 1)
            for name in ["lat", "lon"]:
                ds.createDimension(name, 2)
                ds.createVariable(name, "f4", name)[:] = [1, 2]
            v = ds.createVariable("rain", "f4", ("lat", "lon"))
            v.units = "mm"
            v[:] = 0
        with Dataset(path) as ds:
            with pytest.raises(ValueError, match="no dates in 2002"):
                grid_audit.audit_field(ds, ds["rain"], "Precipitation", "mm", 1, "Day", year=2002, file_year=2002)
            row = grid_audit.audit_field(ds, ds["rain"], "Precipitation", "mm", 1, "Day", time_tail=tail)
            quick = grid_audit.audit_field(ds, ds["rain"], "Precipitation", "mm", 1, "Day", zeros_only=True)
        assert row["valid"] == 4
        assert quick["slices_checked"] == 1 and quick["all_zero_times"] == row["all_zero_times"]
        assert row["all_zero_times"] == [f"2001-01-{day:02d}T00:00:00"]
        assert any("time gap" in warning for warning in row["warnings"]) == (day == 3)


def test_audit_uses_only_the_fields_own_time_coordinates(tmp_path):
    with Dataset(tmp_path / "labels.nc", "w") as ds:
        ds.createDimension("time", 2)
        for name, year in (("time", 2000), ("valid_time", 2001), ("stamp", 2002)):
            coord = ds.createVariable(name, "i4", "time")
            coord.standard_name = "time"
            coord.units = f"days since {year}-01-01"
            coord[:] = [0, 1]
        field = ds.createVariable("rain", "f4", "time")
        field[:] = [1, 2]
        row = grid_audit.audit_field(ds, field, "Precipitation", "mm", None, "Day", year=2000)
        assert row["valid"] == 2
        field[:] = 0
        quick = grid_audit.audit_field(ds, field, "Precipitation", "mm", None, "Day", zeros_only=True)
        assert quick["all_zero_times"] == []
        field.coordinates = "valid_time stamp"
        with pytest.raises(ValueError, match="ambiguous time"):
            grid_audit.audit_field(ds, field, "Precipitation", "mm", None, "Day", year=2000)
        ds.createDimension("step", 2)
        ds.createVariable("valid_dates", "i4", ("time", "step")).standard_name = "time"
        forecast = ds.createVariable("forecast", "f4", ("time", "step"))
        forecast.coordinates = "valid_dates"
        with pytest.raises(ValueError, match="invalid time coordinate valid_dates"):
            grid_audit.audit_field(ds, forecast, "Precipitation", "mm", None, "Day", year=2000)


def test_audit_rejects_ambiguous_or_unrelated_unlinked_dates(tmp_path):
    with Dataset(tmp_path / "unlinked.nc", "w") as ds:
        ds.createDimension("time", 2)
        clock = ds.createVariable("valid_time", "i4", "time")
        clock.units = "days since 2000-01-01"
        clock[:] = [0, 1]
        field = ds.createVariable("rain", "f4", "time")
        field[:] = [1, 2]
        other = ds.createVariable("snow", "f4", "time")
        other.coordinates = "valid_time"
        with pytest.raises(ValueError, match="without decoded dates"):
            grid_audit.audit_field(ds, field, "Precipitation", "mm", None, "Day", year=2000)
        other.delncattr("coordinates")
        row = grid_audit.audit_field(ds, field, "Precipitation", "mm", None, "Day", year=2000)
        assert row["valid"] == 2 and row["first_time"].startswith("2000-01-01")
        stamp = ds.createVariable("stamp", "i4", "time")
        stamp.standard_name = "time"
        stamp.units = "days since 2001-01-01"
        stamp[:] = [0, 1]
        with pytest.raises(ValueError, match="ambiguous time"):
            grid_audit.audit_field(ds, field, "Precipitation", "mm", None, "Day", year=2000)


def test_nonstandard_months_and_fully_masked_field(tmp_path):
    with Dataset(tmp_path / "monthly.nc", "w") as ds:
        ds.createDimension("time", 3)
        clock = ds.createVariable("time", "i4", "time")
        clock.units = "months since 2000-01-01"
        clock[:] = [0, 1, 1]
        field = ds.createVariable("t", "f4", "time", fill_value=-999)
        field.units = "K"
        result = grid_audit.audit_field(ds, field, "Temperature", "K", None, "Month")
        assert result["valid"] == 0
        assert result["minimum"] is result["maximum"] is None
        assert len(result["empty_times"]) == 3
        assert any("duplicate" in issue for issue in result["warnings"])
