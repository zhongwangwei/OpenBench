"""CaMa-Flood v4 regular grids use right edges and Fortran (nx,ny) records."""

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openbench.data import cama
from openbench.data.processing import DatasetProcessing
from openbench.runner.hashing import input_file_signature


def _output(root, fmt, leap, hours=24):
    root.mkdir()
    count = (365 + leap) * 24 // hours
    data = np.broadcast_to(np.arange(count, dtype="<f4")[:, None, None], (count, 3, 4)).copy()
    data[:, 1, 2] += 10000
    data[:, 2, 3] = 1e20
    if fmt == "bin":
        path = root / "outflw2000.bin"
        data.tofile(path)
        (root / "input_cmf.nam").write_text(
            f"&NRUNVER\n LLEAPYR=.{str(leap).upper()}.\n/\n"
            "&NDIMTIME\n CDIMINFO='./diminfo_local.txt'\n/\n"
            f"&NOUTPUT\n IFRQ_OUT={hours}\n/\n"
        )
        (root / "diminfo_local.txt").write_text("4\n3\n10\n4\n3\n1\ninpmat.bin\n114\n115\n31\n30.25\n")
        (root / "mapdata.txt").write_text(" NX 4\n NY 3\n")
    else:
        path = root / "o_outflw2000.nc"
        with netCDF4.Dataset(path, "w") as nc:
            for key, values in (("lat", [30.875, 30.625, 30.375]), ("lon", [114.125, 114.375, 114.625, 114.875])):
                nc.createDimension(key, len(values))
                nc.createVariable(key, "f4", (key,))[:] = values
            nc.createDimension("time", None)
            clock = nc.createVariable("time", "f8", ("time",))
            clock.units = "seconds since 2000-01-01 00:00"
            clock[:] = np.arange(1, count + 1) * hours * 3600
            field = nc.createVariable("outflw", "f4", ("time", "lat", "lon"), fill_value=1e20)
            field.units = "m3/s"
            field[:] = data
    return path


def test_runtime_and_resolution_ignore_unselected_native_years(tmp_path, monkeypatch):
    from openbench.cli.check import _simulation_findings
    from openbench.config.adapter import build_legacy_namelists
    from openbench.config.resolver import derive_target_resolution_context
    from openbench.config.schema import (
        EvaluationConfig,
        OpenBenchConfig,
        ProjectConfig,
        ReferenceConfig,
        SimulationEntry,
    )
    from openbench.data.registry.manager import get_registry

    root = tmp_path / "sim"
    _output(root, "nc", True)
    (root / "o_outflw1999.nc").write_bytes(b"unrelated older run")
    inspected = []
    inspect = cama.inspect_file

    def record(path, **kwargs):
        inspected.append(path.name)
        return inspect(path, **kwargs)

    monkeypatch.setattr(cama, "inspect_file", record)
    cfg = OpenBenchConfig(
        ProjectConfig("region", str(tmp_path / "out"), [2000, 2000]),
        EvaluationConfig(["Streamflow"]),
        ReferenceConfig(sources={"Streamflow": "OpenBench_Streamflow_Daily"}),
        {"flow": SimulationEntry("CaMa-Flood", str(root))},
    )
    context = derive_target_resolution_context(cfg, get_registry())
    _, _, sim = build_legacy_namelists(cfg)
    assert context.grid_res == 0.25
    assert sim["Streamflow"]["flow_cama_format"] == "nc"
    assert set(inspected) == {"o_outflw2000.nc"}

    # A station reference can narrow a wider project window.
    cfg.project.years = [1999, 2000]
    cfg.project.tim_res, cfg.project.grid_res = "Day", 0.25
    cfg.reference.overrides = {"OpenBench_Streamflow_Daily": {"years": [2000, 2000]}}
    inspected.clear()
    build_legacy_namelists(cfg)
    assert set(inspected) == {"o_outflw2000.nc"}

    # Neither resolution inference nor validation should open 1999 or require 2001.
    cfg.reference.overrides = {}
    cfg.project.years = [1999, 2001]
    cfg.project.date_range = ["2000-01-01", "2000-03-31"]
    cfg.project.tim_res = cfg.project.grid_res = None
    inspected.clear()
    main, _, sim = build_legacy_namelists(cfg)
    assert (main["general"]["syear"], main["general"]["eyear"]) == (2000, 2000)
    assert sim["Streamflow"]["flow_cama_format"] == "nc"
    findings = _simulation_findings(cfg, get_registry(), comparison_only=False, mode="deep")
    assert not findings["flow"]["errors"]
    assert set(inspected) == {"o_outflw2000.nc"}
    assert cfg.project.years == [1999, 2001]

    # A native file covering just the requested quarter is also valid at preflight.
    quarter = _output(tmp_path / "partial", "bin", True)
    with quarter.open("r+b") as stream:
        stream.truncate(91 * 3 * 4 * 4)
    cfg.simulation["flow"].root_dir = str(quarter.parent)
    assert build_legacy_namelists(cfg)[2]["Streamflow"]["flow_cama_format"] == "bin"
    assert not _simulation_findings(cfg, get_registry(), comparison_only=False, mode="deep")["flow"]["errors"]


def _processor(tmp_path, path, typ, frequency="Day", strict=False):
    table = tmp_path / "sites.csv"
    pd.DataFrame(
        [("near", 30.625, 114.625, 2000, 2000)], columns=["ID", "ref_lat", "ref_lon", "use_syear", "use_eyear"]
    ).to_csv(table, index=False)
    return DatasetProcessing(
        dict(
            item="Streamflow",
            casedir=str(tmp_path),
            ref_source="OBS",
            sim_source="flow",
            ref_varname="q",
            sim_varname="outflw",
            ref_data_type=typ,
            sim_data_type="grid",
            ref_fulllist=str(table),
            sim_dir=str(path.parent),
            sim_prefix=path.stem[:-4],
            sim_suffix="",
            sim_data_groupby="Year",
            sim_tim_res=frequency,
            compare_tim_res=frequency,
            sim_varunit="m3 s-1",
            sim_syear=2000,
            sim_eyear=2000,
            use_syear=2000,
            use_eyear=2000,
            compare_grid_res=0.25,
            sim_grid_res=0.25,
            num_cores=1,
            flow_model="CaMa",
            flow_cama_format=path.suffix[1:],
            min_lat=30.25,
            max_lat=31,
            min_lon=114,
            max_lon=115,
            time_alignment="strict" if strict else "intersection",
        )
    )


@pytest.mark.parametrize("fmt", ["bin", "nc"])
@pytest.mark.parametrize("leap", [True, False])
@pytest.mark.parametrize("typ", ["grid", "stn"])
def test_native_calendar_aligns_exactly_with_daily_observations(tmp_path, fmt, leap, typ):
    path = _output(tmp_path / "model", fmt, leap)
    proc = _processor(tmp_path, path, typ)
    proc.prepare_source("sim")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as result:
        obs = xr.DataArray(np.arange(366), dims="time", coords={"time": pd.date_range("2000-01-01", "2000-12-31")})
        sim, _ = xr.align(result.outflw.sel(lat=30.625, lon=114.625), obs, join="exact")
        expected = np.arange(365 + leap, dtype=float) + 10000
        if not leap:
            expected = np.insert(expected, 59, np.nan)
        np.testing.assert_array_equal(sim, expected)
        if typ == "grid":
            assert result.outflw.sel(lat=30.375, lon=114.875).isnull().all()


@pytest.mark.parametrize("fmt", ["bin", "nc"])
@pytest.mark.parametrize("typ", ["grid", "stn"])
def test_native_date_range_excludes_other_years_before_preprocessing(tmp_path, fmt, typ):
    path = _output(tmp_path / "model", fmt, True)
    proc = _processor(tmp_path, path, typ)
    proc.minyear = proc.sim_syear = 1999
    proc.maxyear = proc.sim_eyear = 2001
    proc.date_range = ["2000-01-01", "2000-03-31"]
    proc.prepare_source("sim")
    assert (proc.minyear, proc.maxyear) == (1999, 2001)
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as result:
        assert result.indexes["time"].equals(pd.date_range("2000-01-01", "2000-03-31"))


@pytest.mark.parametrize("fmt,typ", [("bin", "stn"), ("nc", "grid")])
@pytest.mark.parametrize("strict", [False, True])
def test_native_midnight_end_needs_no_next_year_file(tmp_path, fmt, typ, strict):
    path = _output(tmp_path / "model", fmt, True)
    proc = _processor(tmp_path, path, typ, strict=strict)
    proc.maxyear = proc.sim_eyear = 2001
    proc.date_range = ["2000-06-01", "2001-01-01 00:00:00"]
    proc.compare_tim_res = "1ME"
    proc.prepare_source("sim")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as result:
        assert result.indexes["time"].equals(pd.date_range("2000-06-30", periods=7, freq="ME"))


@pytest.mark.parametrize("typ", ["grid", "stn"])
def test_native_skips_only_years_without_samples(tmp_path, typ):
    path = _output(tmp_path / "model", "bin", True)
    _output(tmp_path / "other", "bin", False).rename(path.parent / "outflw2001.bin")
    proc = _processor(tmp_path, path, typ)
    proc.maxyear = proc.sim_eyear = 2001
    if typ == "stn":
        proc.station_list.loc[:, "use_eyear"] = 2001
    proc.date_range = ["2000-12-31 18:00", "2001-01-02"]
    proc.prepare_source("sim")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as result:
        assert result.indexes["time"].equals(pd.date_range("2001-01-01", periods=2))


@pytest.mark.parametrize("typ", ["grid", "stn"])
def test_native_subday_without_samples_reports_window(tmp_path, typ):
    path = _output(tmp_path / "model", "bin", True)
    proc = _processor(tmp_path, path, typ)
    proc.date_range = ["2000-03-01 00:00:00", "2000-03-01 06:00:00"]
    with pytest.raises(ValueError, match="No .*samples.*date_range.*2000-03-01"):
        proc.prepare_source("sim")
    assert not list((tmp_path / "data").rglob("*.nc"))


@pytest.mark.parametrize("strict", [False, True])
def test_native_station_clips_days_before_monthly_mean(tmp_path, strict):
    path = _output(tmp_path / "model", "bin", True)
    proc = _processor(tmp_path, path, "stn", strict=strict)
    proc.date_range = ["2000-03-01", "2000-03-15"]
    proc.compare_tim_res = "1ME"
    proc.prepare_source("sim")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as result:
        assert result.indexes["time"].equals(pd.DatetimeIndex(["2000-03-31"]))
        assert result.outflw.item() == 10000 + np.arange(60, 75).mean()


def test_native_strict_date_range_still_rejects_missing_day_inside_window(tmp_path):
    path = _output(tmp_path / "model", "bin", False)
    proc = _processor(tmp_path, path, "stn", strict=True)
    proc.date_range = ["2000-02-28", "2000-03-01"]
    with pytest.raises(ValueError, match="missing=.*2000-02-29"):
        proc.prepare_source("sim")


@pytest.mark.parametrize("fmt", ["bin", "nc"])
def test_subdaily_skip_and_strict_coverage(tmp_path, fmt):
    path = _output(tmp_path / "model", fmt, False, 6)
    proc = _processor(tmp_path, path, "stn", "6Hour")
    proc.prepare_source("sim")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as result:
        assert result.sizes["time"] == 366 * 4
        assert result.outflw.sel(time="2000-02-29").isnull().all()
        assert result.outflw.sel(time="2000-03-01")[0].item() == 10000 + 59 * 4
    proc.time_alignment = "strict"
    with pytest.raises(ValueError, match="strict time alignment"):
        proc.prepare_source("sim")


def test_binary_grid_lazy_and_cache_includes_metadata(tmp_path, monkeypatch):
    path = _output(tmp_path / "model", "bin", True)
    section = {"s_dir": str(path.parent), "s_prefix": "outflw", "s_cama_format": "bin"}
    files = str(input_file_signature(section, "s"))
    for name in ("outflw2000.bin", "input_cmf.nam", "mapdata.txt", "diminfo_local.txt"):
        assert name in files
    with monkeypatch.context() as patch:
        patch.setattr(cama._BinaryGrid, "__getitem__", lambda *_: pytest.fail("eager grid read"))
        with cama.open_native(path) as ds:
            assert ds.outflw.chunks
    with pytest.raises(FileNotFoundError, match="2001"):
        cama.binding(path.parent, "Streamflow", "", {}, [2000, 2001])
    with pytest.raises(ValueError, match="no native"):
        cama.binding(path.parent, "Dam_Outflow", "", {})
    path.write_bytes(bytes(365 * 3 * 4 * 4))
    with pytest.raises(ValueError, match="do not cover"):
        cama.inspect_file(path)


def test_bad_netcdf_clock_fails_deep_validation(tmp_path):
    path = _output(tmp_path / "model", "nc", True)
    with netCDF4.Dataset(path, "r+") as nc:
        nc["time"][10] = 12 * 86400
    with pytest.raises(ValueError, match="interval"):
        cama.binding(path.parent, "Streamflow", "", {}, [2000], deep=True)


@pytest.mark.parametrize("fmt", ["nc", "bin"])
def test_allocation_is_independent_of_native_format(tmp_path, fmt):
    path = _output(tmp_path / "model", fmt, True)
    if fmt == "nc":
        with netCDF4.Dataset(path, "a") as nc:
            nc["lon"][:] = nc["lon"][:] + 0.125
    else:
        dim = path.parent / "diminfo_local.txt"
        dim.write_text(dim.read_text().replace("114\n115\n", "114.125\n115.125\n"))
    proc = _processor(tmp_path, path, "stn")
    assert cama.binding(path.parent, "Streamflow", "", {}, [2000])
    with pytest.raises(ValueError, match="CaMA"):
        cama.binding(path.parent, "Streamflow", "", {}, [2000], allocation=True)
    proc.station_matching_method = "cama_allocation"
    with pytest.raises(ValueError, match="CaMA"):
        proc.prepare_source("sim")
    proc.station_matching_method = "direct"
    with cama.open_native(path, processor=proc) as ds:
        assert "outflw" in ds


@pytest.mark.parametrize("fmt", ["nc", "bin"])
def test_reader_exposes_independent_intervals_across_missing_leap_day(tmp_path, fmt):
    from openbench.data.time_position import interval_starts

    path = _output(tmp_path / "case", fmt, False, 6)
    with cama.open_native(path) as ds:
        starts = interval_starts(ds)
        assert starts is not None
        assert starts[59 * 4] == np.datetime64("2000-03-01")
        bounds = ds[ds.time.attrs["bounds"]].values
        assert bounds[59 * 4 - 1, 1] == np.datetime64("2000-02-29")
        assert bounds[-1, 1] == np.datetime64("2001-01-01")
        assert ds.outflw.attrs["units"] == "m3 s-1"
        assert ds.outflw.chunks


@pytest.mark.parametrize("change", ["grid", "interval"])
def test_station_reader_rechecks_each_year_before_writing(tmp_path, change):
    path = _output(tmp_path / "case", "nc", False)
    second = _output(tmp_path / "other", "nc", False, 6 if change == "interval" else 24)
    with netCDF4.Dataset(second, "a") as ds:
        ds["time"].units = "seconds since 2001-01-01 00:00"
        if change == "grid":
            ds["lon"][:] = ds["lon"][:] + 0.25
    second.rename(path.parent / "o_outflw2001.nc")
    proc = _processor(tmp_path, path, "stn")
    proc.maxyear = 2001
    with pytest.raises(ValueError, match="grid or output interval changed"):
        proc.prepare_source("sim")
    assert not list((tmp_path / "data").rglob("*.nc"))


@pytest.mark.parametrize("fmt", ["nc", "bin"])
def test_native_station_locations_are_resolved_once_per_batch(tmp_path, monkeypatch, fmt):
    path = _output(tmp_path / "case", fmt, False)
    other = _output(tmp_path / "other", fmt, False)
    if fmt == "nc":
        with netCDF4.Dataset(other, "a") as ds:
            ds["time"].units = "seconds since 2001-01-01 00:00"
    other.rename(path.parent / path.name.replace("2000", "2001"))
    proc = _processor(tmp_path, path, "stn")
    proc.maxyear = 2001
    proc.station_list.loc[:, "use_eyear"] = 2001
    calls = []
    locate = proc._station_grid_indices

    def indices(dataset, *args):
        calls.append(dataset.sizes["lat"])
        return locate(dataset, *args)

    monkeypatch.setattr(proc, "_station_grid_indices", indices)
    proc.prepare_source("sim")
    assert calls == [3]
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as result:
        assert result.sizes["time"] == 731
        assert result.outflw.sel(time="2001-01-01").item() == 10000


@pytest.mark.parametrize("fmt", ["nc", "bin"])
def test_native_metadata_and_mask_match_before_and_after_station_sampling(tmp_path, fmt):
    from openbench.data._processing_selection import open_field_dataset
    from openbench.data.field_metadata import FieldMetadata

    path = _output(tmp_path / "case", fmt, True)
    proc = _processor(tmp_path, path, "stn")
    proc.station_list.loc[:, ["ref_lat", "ref_lon"]] = [30.375, 114.875]
    with open_field_dataset(path, cama_format=fmt) as grid, cama.open_native(path, processor=proc) as points:
        assert FieldMetadata(grid.outflw).geometry == "rectilinear"
        assert FieldMetadata(points.outflw).geometry == "station"
        assert FieldMetadata(points.outflw).station_axes() is None
        assert FieldMetadata(points.outflw).units == FieldMetadata(grid.outflw).units == "m3 s-1"
        assert np.isnan(grid.outflw.isel(time=0, lat=2, lon=3).compute().item())
        assert np.isnan(points.outflw.values).all()


def test_native_allocation_batches_reuse_one_lookup_and_keep_row_positions(tmp_path, monkeypatch):
    path = _output(tmp_path / "case", "bin", False)
    proc = _processor(tmp_path, path, "stn")
    proc.station_list = pd.concat([proc.station_list] * 1027, ignore_index=True)
    proc.station_list.loc[[1, 1024], "ref_lon"] = np.nan
    proc.station_list.loc[[1, 1024], "sim_lon"] = np.nan
    calls, seen = [], []
    locate = DatasetProcessing._station_grid_indices

    def count(self, *args):
        calls.append(len(self.station_list))
        return locate(self, *args)

    def capture(self, source, grid, axes, start):
        seen.append((len(self.station_list), grid.sizes["_station_point"], grid._station_point.values[0]))

    monkeypatch.setattr(DatasetProcessing, "_station_grid_indices", count)
    monkeypatch.setattr(DatasetProcessing, "_extract_station_batch", capture)
    proc.prepare_source("sim")
    assert seen == [(1024, 1023, 0), (3, 2, 1)]
    assert calls == [1027]


@pytest.mark.parametrize("fmt", ["nc", "bin"])
def test_station_reader_reuses_verified_native_layout(tmp_path, monkeypatch, fmt):
    from openbench.data import _processing_selection as selection

    path = _output(tmp_path / "case", fmt, False)
    proc = _processor(tmp_path, path, "stn")
    inspections, reads = [], []
    inspect = cama.inspect_file
    open_field = selection.open_field_dataset

    def checked(source, **kwargs):
        inspections.append(source)
        return inspect(source, **kwargs)

    def record(source, **kwargs):
        ds = open_field(source, **kwargs)
        reads.append((source, ds.outflw.dims))
        return ds

    monkeypatch.setattr(cama, "inspect_file", checked)
    monkeypatch.setattr(selection, "open_field_dataset", record)
    proc.prepare_source("sim")
    assert inspections == [path]
    assert reads == [(path, ("time", "_station_point"))]


@pytest.mark.parametrize("mode", ["Climatology-month", "Climatology-year"])
def test_native_cama_station_climatology_skips_resample(tmp_path, mode):
    path = _output(tmp_path / "model", "nc", True)
    proc = _processor(tmp_path, path, "stn", "Day")
    proc.compare_tim_res = mode
    proc.prepare_source("sim")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as result:
        assert result.sizes["time"] == 366
        assert result.outflw.sel(lat=30.625, lon=114.625).values[0] == 10000.0


def test_native_cama_station_cross_year_8day_matches_concat_then_resample(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    series = []
    for year, leap in ((2000, True), (2001, False)):
        count = 365 + leap
        data = np.broadcast_to(np.arange(count, dtype="<f4")[:, None, None], (count, 3, 4)).copy()
        data[:, 1, 2] += 10000 + (year - 2000) * 500
        data[:, 2, 3] = 1e20
        path = root / f"o_outflw{year}.nc"
        with netCDF4.Dataset(path, "w") as nc:
            for key, values in (("lat", [30.875, 30.625, 30.375]), ("lon", [114.125, 114.375, 114.625, 114.875])):
                nc.createDimension(key, len(values))
                nc.createVariable(key, "f4", (key,))[:] = values
            nc.createDimension("time", None)
            clock = nc.createVariable("time", "f8", ("time",))
            clock.units = f"seconds since {year}-01-01 00:00"
            clock[:] = np.arange(1, count + 1) * 24 * 3600
            field = nc.createVariable("outflw", "f4", ("time", "lat", "lon"), fill_value=1e20)
            field.units = "m3/s"
            field[:] = data
        series.append(
            xr.DataArray(
                data[:, 1, 2].astype(float),
                dims="time",
                coords={"time": pd.date_range(f"{year}-01-01", periods=count, freq="D") + pd.Timedelta(hours=12)},
            )
        )
    table = tmp_path / "sites.csv"
    pd.DataFrame(
        [("near", 30.625, 114.625, 2000, 2001)], columns=["ID", "ref_lat", "ref_lon", "use_syear", "use_eyear"]
    ).to_csv(table, index=False)
    proc = DatasetProcessing(
        dict(
            item="Streamflow",
            casedir=str(tmp_path),
            ref_source="OBS",
            sim_source="flow",
            ref_varname="q",
            sim_varname="outflw",
            ref_data_type="stn",
            sim_data_type="grid",
            ref_fulllist=str(table),
            sim_dir=str(root),
            sim_prefix="o_outflw",
            sim_suffix="",
            sim_data_groupby="Year",
            sim_tim_res="Day",
            compare_tim_res="8Day",
            sim_varunit="m3 s-1",
            sim_syear=2000,
            sim_eyear=2001,
            use_syear=2000,
            use_eyear=2001,
            compare_grid_res=0.25,
            sim_grid_res=0.25,
            num_cores=1,
            flow_model="CaMa",
            flow_cama_format="nc",
            min_lat=30.25,
            max_lat=31,
            min_lon=114,
            max_lon=115,
            time_alignment="intersection",
        )
    )
    proc.prepare_source("sim")
    expected = proc._resample_to_compare_resolution(xr.concat(series, dim="time"), "expected")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as result:
        actual = result.outflw.sel(lat=30.625, lon=114.625)
        assert actual.indexes["time"].is_unique
        np.testing.assert_array_equal(actual.indexes["time"], expected.indexes["time"])
        np.testing.assert_allclose(actual.values, expected.values)


def test_comparison_only_binding_context_skips_missing_cama_year_probe(tmp_path):
    from openbench.config.adapter import build_runner_bindings, comparison_only_binding_context
    from openbench.config.loader import ConfigError
    from openbench.config.schema import (
        EvaluationConfig,
        OpenBenchConfig,
        ProjectConfig,
        ReferenceConfig,
        SimulationEntry,
    )

    root = tmp_path / "sim"
    _output(root, "nc", True)
    cfg = OpenBenchConfig(
        ProjectConfig("region", str(tmp_path / "out"), [2000, 2001], tim_res="Day", grid_res=0.25),
        EvaluationConfig(["Streamflow"]),
        ReferenceConfig(sources={"Streamflow": "OpenBench_Streamflow_Daily"}),
        {"flow": SimulationEntry("CaMa-Flood", str(root))},
    )
    with pytest.raises(ConfigError, match="o_outflw2001"):
        build_runner_bindings(cfg)
    with comparison_only_binding_context(True):
        bindings = build_runner_bindings(cfg)
    assert bindings.namelists.simulation["Streamflow"]["flow_varname"] == "outflw"


def test_comparison_only_preflight_cli_and_dump_skip_missing_cama_year(tmp_path, monkeypatch):
    import yaml
    from click.testing import CliRunner

    from openbench.cli.check import check
    from openbench.cli.run import _dump_debug_config, run
    from openbench.config.schema import (
        ComparisonConfig,
        EvaluationConfig,
        OpenBenchConfig,
        ProjectConfig,
        ReferenceConfig,
        SimulationEntry,
    )
    from openbench.data.registry import manager as registry_manager
    from openbench.runner.local import comparison_only_preflight_errors

    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(registry_manager, "_REGISTRY_CACHE", None)
    ref_root = tmp_path / "ref"
    ref_root.mkdir()
    sites_csv = ref_root / "sites.csv"
    sites_csv.write_text("ID,ref_lat,ref_lon,use_syear,use_eyear\n001,30.625,114.625,2000,2001\n", encoding="utf-8")
    ref_catalog = tmp_path / "home" / ".openbench" / "references" / "reference_catalog.yaml"
    ref_catalog.parent.mkdir(parents=True)
    ref_catalog.write_text(
        yaml.safe_dump(
            {
                "CustomStn": {
                    "data_type": "stn",
                    "tim_res": "Day",
                    "root_dir": str(ref_root),
                    "fulllist": str(sites_csv),
                    "variables": {"Streamflow": {"varname": "q", "varunit": "m3 s-1"}},
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    metrics_dir = tmp_path / "out" / "region" / "metrics"
    metrics_dir.mkdir(parents=True)
    pd.DataFrame([dict(ID="001", use_syear=2000, use_eyear=2001, RMSE=0.0, status="ok")]).to_csv(
        metrics_dir / "Streamflow_stn_CustomStn_flow_evaluations.csv", index=False
    )

    root = tmp_path / "sim"
    _output(root, "nc", True)
    cfg = OpenBenchConfig(
        ProjectConfig("region", str(tmp_path / "out"), [2000, 2001], tim_res="Day", grid_res=0.25),
        EvaluationConfig(["Streamflow"]),
        ReferenceConfig(sources={"Streamflow": "CustomStn"}),
        {"flow": SimulationEntry("CaMa-Flood", str(root))},
        metrics=["RMSE"],
        scores=[],
        comparison=ComparisonConfig(enabled=True),
    )
    errors = comparison_only_preflight_errors(cfg)
    assert errors == []

    cfg_path = tmp_path / "case.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "project": {
                    "name": "region",
                    "output_dir": str(tmp_path / "out"),
                    "years": [2000, 2001],
                    "tim_res": "Day",
                    "grid_res": 0.25,
                },
                "evaluation": {"variables": ["Streamflow"]},
                "reference": {"Streamflow": "CustomStn"},
                "simulation": {"flow": {"model": "CaMa-Flood", "root_dir": str(root)}},
                "metrics": ["RMSE"],
                "scores": [],
                "comparison": {"enabled": True},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    runner = CliRunner()
    res_check = runner.invoke(check, [str(cfg_path), "--comparison-only"])
    assert res_check.exit_code == 0, res_check.output
    assert "Missing CaMa-Flood file" not in res_check.output
    assert "o_outflw2001" not in res_check.output

    res_dry = runner.invoke(run, [str(cfg_path), "--dry-run", "--comparison-only"])
    assert res_dry.exit_code == 0, res_dry.output
    assert "Missing CaMa-Flood file" not in res_dry.output
    assert "o_outflw2001" not in res_dry.output

    _dump_debug_config(cfg, comparison_only=True)
    assert (tmp_path / "out" / "region" / "debug" / "runner_config.yaml").is_file()


@pytest.mark.parametrize("fmt", ["nc", "bin"])
def test_native_two_outlets_sum_before_aggregation(tmp_path, fmt):
    path = _output(tmp_path / "model", fmt, True)
    proc = _processor(tmp_path, path, "stn")
    proc.station_matching_method = "cama_allocation"
    proc.station_list["cama_second_lat"] = 30.875
    proc.station_list["cama_second_lon"] = 114.375
    with cama.open_native(path, processor=proc) as ds:
        np.testing.assert_array_equal(ds.outflw.values.ravel(), 10000 + np.arange(366) * 2)
    proc.prepare_source("sim")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as result:
        np.testing.assert_array_equal(result.outflw.values.ravel(), 10000 + np.arange(366) * 2)


def test_multi_regular_preserves_positions_and_missing_pairs(tmp_path):
    path = _output(tmp_path / "model", "nc", True)
    p = _processor(tmp_path, path, "stn")
    p.station_matching_method = "cama_allocation"
    p.station_list = pd.concat([p.station_list] * 4, ignore_index=True)
    p.station_list["cama_second_lat"] = [np.nan, np.nan, 30.875, 30.375]
    p.station_list["cama_second_lon"] = [np.nan, np.nan, 114.375, 114.875]
    p.station_list.loc[1, ["ref_lat", "ref_lon"]] = np.nan
    with cama.open_native(path) as grid:
        sample, _ = p._subset_grid_for_station_extraction(grid, "sim")
        np.testing.assert_array_equal(sample._station_point, [0, 2, 3])
        np.testing.assert_allclose(sample.outflw.isel(time=1), [10001, 10002, np.nan])
        p.cama_allocation_mode = "single"
        sample, _ = p._subset_grid_for_station_extraction(grid, "sim")
        np.testing.assert_allclose(sample.outflw.isel(time=1), [10001, 10001, 10001])


def test_multi_ssc_weights_and_invalid_flux(tmp_path):
    from openbench.data.cama_pairs import with_discharge

    path = _output(tmp_path / "model", "nc", True)
    p = _processor(tmp_path, path, "stn")
    p.station_matching_method = "cama_allocation"
    p.item = "Suspended_Sediment_Concentration"
    p.station_list["cama_second_lat"] = 30.875
    p.station_list["cama_second_lon"] = 114.375
    ds = xr.Dataset(
        {
            "ssc": (("time", "lat", "lon"), np.tile([[1.0, 2.0], [6.0, 9.0]], (4, 1, 1))),
            "f_discharge": (("time", "lat", "lon"), np.tile([[3.0, 1.0], [1.0, 1.0]], (4, 1, 1)), {"units": "m^3/s"}),
        },
        coords={"lat": [30.875, 30.625], "lon": [114.375, 114.625], "time": np.arange(4)},
    )
    ds.f_discharge.values[1, :, :] = 0.0
    ds.f_discharge.values[2, 0, 0] = -1.0
    ds.f_discharge.values[3, 0, 0] = np.nan
    field = with_discharge(ds.ssc, ds)
    result, _ = p._subset_grid_for_station_extraction(field.to_dataset(), "sim")
    np.testing.assert_allclose(result.ssc.values.ravel(), [3.0, np.nan, np.nan, np.nan])
    with pytest.raises(ValueError, match="f_discharge"):
        p._subset_grid_for_station_extraction(ds[["ssc"]], "sim")


@pytest.mark.parametrize(
    ("item", "name", "unit", "expected"),
    [
        ("Suspended_Sediment_Concentration", "ssc", "kg m-3", 3000.0),
        ("Suspended_Sediment_Load", "ssl", "kg s-1", 864.0),
        ("Discharge_For_Sediment", "discharge", "m3 s-1", 10.0),
    ],
)
def test_regular_cama_pair_through_yearly_files(tmp_path, item, name, unit, expected):
    path = tmp_path / "hydro2000.nc"
    ds = xr.Dataset(
        {
            name: (("time", "lat", "lon"), np.tile([[1.0, 2.0], [6.0, 9.0]], (366, 1, 1)), {"units": unit}),
            "f_discharge": (("time", "lat", "lon"), np.tile([[3.0, 1.0], [1.0, 1.0]], (366, 1, 1)), {"units": "m^3/s"}),
        },
        coords={"lat": [30.875, 30.625], "lon": [114.375, 114.625], "time": pd.date_range("2000-01-01", periods=366)},
    )
    ds.to_netcdf(path)
    p = _processor(tmp_path, path, "stn")
    p.flow_cama_format = None
    p.flow_model = "custom"
    p.station_matching_method = "cama_allocation"
    p.item = item
    p.sim_varname = [name]
    p.sim_varunit = unit
    p.station_list["cama_second_lat"] = 30.875
    p.station_list["cama_second_lon"] = 114.375
    p.prepare_source("sim")
    with xr.open_dataset(next((tmp_path / "data").rglob("*.nc"))) as out:
        assert "_cama_discharge" not in out
        np.testing.assert_allclose(out[name].values.ravel(), expected)
