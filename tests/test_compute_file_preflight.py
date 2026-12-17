"""Preflight follows runtime selection, including unusable named files."""

from pathlib import Path

import pytest
import xarray as xr

from openbench.cli.check import data_file_findings


def _write(path, **variables):
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({name: ("time", [value]) for name, value in variables.items()}).to_netcdf(path)


@pytest.mark.parametrize("groupby", ["Year", "Single"])
def test_unusable_named_file_does_not_hide_compute_branch_conflict(tmp_path, groupby):
    prefix = "runoff_" if groupby == "Year" else "runoff_all"
    _write(tmp_path / ("runoff_2001.nc" if groupby == "Year" else "runoff_all.nc"), unrelated=0)
    for branch in ("0p25", "0p5"):
        _write(tmp_path / branch / "input_2001.nc", rain=1, snow=2)
    errors, _ = data_file_findings(
        "Simulation",
        str(tmp_path),
        prefix=prefix,
        suffix="",
        data_groupby=groupby,
        years=[2001],
        compute="ds['rain'] + ds['snow']",
    )
    assert len(errors) == 1 and "several folders" in errors[0]


@pytest.mark.parametrize("prefix", ["runoff_", "input_"])
def test_same_named_complementary_compute_inputs_are_allowed(tmp_path, prefix):
    _write(tmp_path / "rain" / "input_2001.nc", rain=1)
    _write(tmp_path / "snow" / "input_2001.nc", snow=2)
    assert data_file_findings(
        "Reference",
        str(tmp_path),
        prefix=prefix,
        suffix="",
        data_groupby="Year",
        years=[2001],
        compute="ds['rain'] + ds['snow']",
    ) == ([], [])


def test_compute_preflight_reuses_one_inventory_across_years(tmp_path, monkeypatch):
    from openbench.data import file_lookup

    for year in (2001, 2002, 2003):
        _write(tmp_path / f"input_{year}.nc", rain=1, snow=2)
    original = file_lookup.netcdf_inventory
    calls = []

    def counted(directory):
        calls.append(directory)
        return original(directory)

    monkeypatch.setattr(file_lookup, "netcdf_inventory", counted)
    assert data_file_findings(
        "Reference",
        str(tmp_path),
        prefix="runoff_",
        suffix="",
        data_groupby="Year",
        years=[2001, 2002, 2003],
        compute="ds['rain'] + ds['snow']",
    ) == ([], [])
    assert calls == [str(tmp_path)]


@pytest.mark.parametrize("groupby", ["Year", "Month", "Day"])
@pytest.mark.parametrize("command", ["check", "dry-run"])
@pytest.mark.parametrize("complementary", [False, True])
def test_cli_and_runtime_agree_on_compute_branches(tmp_path, monkeypatch, command, complementary, groupby):
    from click.testing import CliRunner

    from openbench.cli.main import cli
    from openbench.data.processing import DatasetProcessing
    from tests.test_cli_check_preflight import (
        _base_config,
        _install_registry,
        _model,
        _ref,
        _Registry,
        _var,
        _write_config,
    )

    root = tmp_path / "sim"
    _write(root / "runoff_2001.nc", unrelated=0)
    _write(root / "rain" / "input_2001.nc", rain=1)
    _write(root / "snow" / "input_2001.nc", **({"snow": 2} if complementary else {"rain": 100, "snow": 100}))
    ref_root = tmp_path / "ref"
    ref_root.mkdir()
    (ref_root / "2001.nc").touch()
    mapping = _var("runoff")
    mapping.prefix = "runoff_"
    mapping.compute = "ds['rain'] + ds['snow']"
    _install_registry(
        monkeypatch,
        _Registry(
            {"DemoRef": _ref("DemoRef", str(ref_root))},
            {"KnownModel": _model(variables={"Runoff": mapping})},
        ),
    )
    cfg = _base_config(tmp_path, project={"years": [2001, 2001]})
    cfg["simulation"]["CaseA"]["data_groupby"] = groupby
    config = _write_config(tmp_path, cfg)
    args = ["check", str(config)] if command == "check" else ["run", str(config), "--dry-run"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == (0 if complementary and groupby == "Year" else 1), result.output
    if groupby != "Year":
        assert "each file" in result.output
    assert ("same names in several folders" in result.output) == (not complementary)

    processor = object.__new__(DatasetProcessing)
    processor.__dict__.update(item="Total_Runoff", sim_source="Sim", Sim_model="KnownModel")
    selected = processor._find_data_files(str(root), "runoff_", 2001, "", "sim", ["runoff"])
    assert {path.relative_to(root).as_posix() for path in map(Path, selected)} == {
        "rain/input_2001.nc",
        "snow/input_2001.nc",
    }
    if complementary:
        from openbench.data.compute import execute_compute

        frames = []
        for path in selected:
            with xr.open_dataset(path) as ds:
                frames.append(ds.load())
        assert execute_compute(xr.merge(frames), mapping.compute, "Runoff").values.tolist() == [3]


def test_inventory_is_shared_within_check_and_released_afterwards(tmp_path, monkeypatch):
    from openbench.cli import check as check_module
    from openbench.data import file_lookup

    _write(tmp_path / "input_2001.nc", rain=1, snow=2)
    original = file_lookup.netcdf_inventory
    calls = []

    def counted(directory):
        calls.append(directory)
        return original(directory)

    monkeypatch.setattr(file_lookup, "netcdf_inventory", counted)
    kwargs = dict(prefix="runoff_", suffix="", data_groupby="Year", years=[2001], compute="ds['rain'] + ds['snow']")
    with check_module._reference_resolution_cache():
        assert data_file_findings("Reference", str(tmp_path), **kwargs) == ([], [])
        assert data_file_findings("Simulation", str(tmp_path), **kwargs) == ([], [])
    assert calls == [str(tmp_path)]
    assert check_module._FILE_INVENTORIES is None
    (tmp_path / "input_2001.nc").unlink()
    with check_module._reference_resolution_cache():
        assert data_file_findings("Reference", str(tmp_path), **kwargs)[1]
    assert calls == [str(tmp_path), str(tmp_path)]


@pytest.mark.parametrize("expression", ["ds['rain'] + ds['snow']", "ds.get('rain') + ds.get('snow')"])
@pytest.mark.parametrize("groupby", ["Month", "Day"])
@pytest.mark.parametrize("prefix", ["input_", "runoff_"])
def test_per_file_compute_rejects_split_inputs(tmp_path, groupby, prefix, expression):
    _write(tmp_path / "rain" / "input_200101.nc", rain=1)
    _write(tmp_path / "snow" / "input_200101.nc", snow=2)
    errors, _ = data_file_findings(
        "Simulation",
        str(tmp_path),
        prefix=prefix,
        suffix="",
        data_groupby=groupby,
        years=[2001],
        compute=expression,
        candidate_varnames=["runoff"],
    )
    assert errors and "each file" in errors[0]
    assert "snow" in errors[0] and "rain" in errors[0]


@pytest.mark.parametrize(
    "expression,variables",
    [
        ("ds['rain'] + ds['snow']", {"rain": 1, "snow": 2}),
        ("ds['rain'] + ds['snow']", {"runoff": 3}),
        ("ds['rain'] + ds['snow']", {"Total_Runoff": 3}),
        ("ds.sum_prefix('rain_', 2)", {"rain_1": 1, "rain_2": 2}),
        ("ds['rain'] if 0 > 1 > ds['snow'] else ds['rain']", {"rain": 1}),
        ("ds['rain'] if 'rain' in ds else ds['snow']", {"rain": 1}),
        ("ds.get('snow', default=ds['rain'])", {"rain": 1}),
    ],
)
def test_per_file_compute_keeps_complete_optional_and_raw_inputs(tmp_path, expression, variables):
    _write(tmp_path / "input_200101.nc", **variables)
    assert data_file_findings(
        "Simulation",
        str(tmp_path),
        prefix="input_",
        suffix="",
        data_groupby="Month",
        years=[2001],
        compute=expression,
        candidate_varnames=["runoff"],
        standard_varname="Total_Runoff",
    ) == ([], [])


@pytest.mark.parametrize(
    "expression,variables,primary",
    [
        ("ds['rain'] + ds['snow']", {"rain": 1, "Total_Runoff": 3}, "rain"),
        ("ds.sum_prefix('rain_', 2)", {"rain_1": 1, "Total_Runoff": 3}, "runoff"),
    ],
)
def test_per_file_compute_cannot_use_unreachable_or_forbidden_raw_fallback(tmp_path, expression, variables, primary):
    _write(tmp_path / "input_200101.nc", **variables)
    errors, _ = data_file_findings(
        "Simulation",
        str(tmp_path),
        prefix="input_",
        suffix="",
        data_groupby="Month",
        years=[2001],
        compute=expression,
        candidate_varnames=[primary],
        standard_varname="Total_Runoff",
    )
    assert errors and "each file" in errors[0]


def test_month_compute_check_reads_only_the_first_and_last_file(tmp_path, monkeypatch):
    import xarray as xr

    from openbench.cli.check import data_file_findings
    from openbench.data import file_lookup

    for month in range(1, 13):
        _write(tmp_path / f"runoff_2001-{month:02d}.nc", rain=1, snow=1)
    file_lookup._variable_names.cache_clear()
    reads = []
    real = xr.open_dataset
    monkeypatch.setattr(xr, "open_dataset", lambda path, *a, **k: reads.append(str(path)) or real(path, *a, **k))

    errors, _warnings = data_file_findings(
        "Simulation",
        str(tmp_path),
        prefix="runoff_",
        suffix="",
        data_groupby="Month",
        years=[2001],
        compute="ds['rain'] + ds['snow']",
        candidate_varnames=["runoff"],
    )

    assert not errors
    assert sorted(set(reads)) == [str(tmp_path / "runoff_2001-01.nc"), str(tmp_path / "runoff_2001-12.nc")]


def _time_files(root, parts):
    files = []
    for i, (field, offsets) in enumerate(parts, 1):
        path = root / f"q_2001_{i:02}.nc"
        ds = xr.Dataset()
        if offsets is None:
            ds[field] = 2.0
        else:
            ds["time"] = ("time", offsets, {"units": "days since 2001-01-01"})
            ds[field] = ("time", [1.0 if field.lower() == "rain" else 2.0] * len(offsets))
        ds.to_netcdf(path)
        files.append(str(path))
    return files


def _time_check(root, grouping, mode, expression="ds['rain'] + ds['snow']"):
    return data_file_findings(
        "Simulation",
        str(root),
        prefix="q_",
        suffix="",
        data_groupby=grouping,
        years=[2001],
        compute=expression,
        candidate_varnames=["ro"],
        standard_varname="Total_Runoff",
        mode=mode,
    )


def _time_run(files, expression="ds['rain'] + ds['snow']", *, single=False):
    from openbench.data.processing import BaseDatasetProcessing

    processor = object.__new__(BaseDatasetProcessing)
    processor.__dict__.update(
        item="Total_Runoff",
        sim_source="CaseA",
        ref_source="Ref",
        CaseA_compute=expression,
        sim_data_type="grid",
        sim_varunit="mm day-1",
        sim_varname=["ro"],
    )
    if single:
        files = processor._find_single_file(str(Path(files[0]).parent), "q_", "", "sim", ["ro"])
    return processor.select_var(2001, 2001, "Day", files, ["ro"], "sim")


def _encoded_pair(root, first, second, *, joint=False):
    files = []
    for i, (units, calendar, values) in enumerate((first, second)):
        path = root / f"q_2001_{i + 1:02}.nc"
        attrs = {"units": units, "calendar": calendar}
        ds = xr.Dataset(coords={"time": ("time", values, attrs)})
        if joint or i == 0:
            ds["rain"] = ("time", [1.0] * len(values))
        if joint or i == 1:
            ds["snow"] = ("time", [2.0] * len(values))
        ds.to_netcdf(path)
        files.append(str(path))
    return files


@pytest.mark.parametrize("grouping", ["Year", "Single"])
@pytest.mark.parametrize(
    "first,second",
    [
        (("days since 2001-01-01", "standard", [0, 31]), ("days since 2001-01-01", "noleap", [0, 31])),
        (("days since 1500-01-01", "standard", [0, 1]), ("days since 1500-01-01", "proleptic_gregorian", [0, 1])),
        (("days since 2001-01-01", "standard", [0, 1]), ("days since 2001-01-01", "360_day", [0, 1])),
        (("days since 2001-01-01", "noleap", [0, 31]), ("days since 2001-01-01", "360_day", [0, 31])),
        (("days since 2001-01-01", "standard", [0, 31]), ("YYYYMMDD", "standard", [20010101, 20010201])),
        (("days", "standard", [0, 31]), ("hours", "standard", [0, 31])),
        (("M", "standard", [0, 31]), ("m", "standard", [0, 31])),
    ],
)
def test_compute_rejects_incompatible_time_encodings(tmp_path, grouping, first, second):
    from openbench.data.compute import ComputeIntegrityError

    files = _encoded_pair(tmp_path, first, second)
    for mode in ("quick", None):
        errors, warnings = _time_check(tmp_path, grouping, mode)
        assert not errors and any("incompatible time" in warning for warning in warnings)
    errors, _ = _time_check(tmp_path, grouping, "deep")
    assert any("incompatible time" in error for error in errors)
    with pytest.raises(ComputeIntegrityError, match="incompatible time"):
        _time_run(files, single=grouping == "Single")


def test_compute_checks_time_encoding_even_for_complete_shards(tmp_path):
    from openbench.data.compute import ComputeIntegrityError

    files = _encoded_pair(tmp_path, ("days", "standard", [0, 1]), ("hours", "standard", [2, 3]), joint=True)
    assert _time_check(tmp_path, "Year", "quick")[1]
    assert _time_check(tmp_path, "Year", "deep")[0]
    with pytest.raises(ComputeIntegrityError, match="incompatible time"):
        _time_run(files)


def test_later_historical_shard_prevents_mixing_gregorian_calendars(tmp_path):
    from openbench.data.compute import ComputeIntegrityError

    files = _encoded_pair(
        tmp_path,
        ("days since 2001-01-01", "standard", [0, 1]),
        ("days since 2001-01-01", "proleptic_gregorian", [2, 3]),
        joint=True,
    )
    path = tmp_path / "q_2001_03.nc"
    attrs = {"units": "days since 1582-10-15", "calendar": "standard"}
    ds = xr.Dataset(
        {"rain": ("time", [1.0, 1.0]), "snow": ("time", [2.0, 2.0])}, coords={"time": ("time", [-1, 0], attrs)}
    )
    ds.to_netcdf(path)
    assert any("incompatible time" in issue for issue in _time_check(tmp_path, "Year", "quick")[1])
    assert any("incompatible time" in issue for issue in _time_check(tmp_path, "Year", "deep")[0])
    with pytest.raises(ComputeIntegrityError, match="incompatible time"):
        _time_run([*files, str(path)])


@pytest.mark.parametrize(
    "first,second",
    [
        (("days since 2001-01-01", "gregorian", [0, 1]), ("hours since 2000-12-31", "standard", [24, 48])),
        (("days since 2001-01-01", "365_day", [0, 1]), ("hours since 2001-01-01", "noleap", [0, 24])),
        (("YYYYMMDD", "standard", [20010101, 20010201]), ("YYYYMMDD", "standard", [20010101, 20010201])),
        (("", "standard", [0, 1]), ("", "standard", [0, 1])),
    ],
)
def test_compute_preserves_compatible_time_encodings(tmp_path, first, second):
    files = _encoded_pair(tmp_path, first, second)
    for mode in ("quick", "deep", None):
        assert _time_check(tmp_path, "Year", mode) == ([], [])
    assert _time_run(files).values.tolist() == [3.0, 3.0]


@pytest.mark.parametrize("grouping", ["Year", "Single"])
@pytest.mark.parametrize(
    "first,second",
    [
        (("days since 2001-01-01", "standard", [0, 1]), ("days since 2001-01-01", "proleptic_gregorian", [0, 1])),
        (("hours since 2000-12-31", "proleptic_gregorian", [24, 48]), ("days since 2001-01-01", "gregorian", [0, 1])),
        (("days", "standard", [0, 1]), ("days", "360_day", [0, 1])),
        (("days", "standard", [0, 1]), ("Days", "standard", [0, 1])),
        (("days", "standard", [0, 1]), ("day", "standard", [0, 1])),
        (("Days", "standard", [0, 1]), ("DAY", "standard", [0, 1])),
        (("weeks", "standard", [0, 1]), ("Week", "standard", [0, 1])),
        (("hours", "standard", [0, 1]), ("HOURS", "360_day", [0, 1])),
    ],
)
def test_compute_accepts_equivalent_dates_and_calendar_free_offsets(tmp_path, grouping, first, second):
    files = _encoded_pair(tmp_path, first, second)
    for mode in ("quick", "deep", None):
        assert _time_check(tmp_path, grouping, mode) == ([], [])
    assert _time_run(files, single=grouping == "Single").values.tolist() == [3.0, 3.0]


@pytest.mark.parametrize("units,other", [("days", "360_day"), ("days since 2001-01-01", "proleptic_gregorian")])
def test_compatible_encodings_still_require_the_same_interior_times(tmp_path, units, other):
    from openbench.data.compute import ComputeIntegrityError

    files = _encoded_pair(tmp_path, (units, "standard", [0, 1, 3]), (units, other, [0, 2, 3]))
    assert _time_check(tmp_path, "Year", "quick") == ([], [])
    errors, _ = _time_check(tmp_path, "Year", "deep")
    assert any("different time coverage" in error for error in errors)
    with pytest.raises(ComputeIntegrityError, match="different time coverage"):
        _time_run(files)


def test_compute_compares_non_cf_time_values(tmp_path):
    from openbench.data.compute import ComputeIntegrityError

    files = _encoded_pair(tmp_path, ("days", "standard", [0, 1]), ("days", "standard", [2, 3]))
    assert _time_check(tmp_path, "Year", "quick")[1]
    assert _time_check(tmp_path, "Year", "deep")[0]
    with pytest.raises(ComputeIntegrityError, match="different time coverage"):
        _time_run(files)


@pytest.mark.parametrize("mode", [None, "quick"])
def test_raw_time_preflight_stays_bounded(tmp_path, monkeypatch, mode):
    import netCDF4

    from openbench.cli._check_headers import header_cache

    for year in range(2001, 2006):
        for part in range(12):
            field = "rain" if part % 2 == 0 else "snow"
            ds = xr.Dataset({field: ("time", [1.0, 2.0])}, coords={"time": ("time", [0, 1], {"units": "days"})})
            ds.to_netcdf(tmp_path / f"q_{year}_{part:02}.nc")
    opened = []
    backend = netCDF4.Dataset

    def counted(path, *args, **kwargs):
        opened.append(path)
        return backend(path, *args, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", counted)
    with header_cache():
        errors, warnings = data_file_findings(
            "Simulation",
            str(tmp_path),
            prefix="q_",
            suffix="",
            data_groupby="Year",
            years=list(range(2001, 2006)),
            compute="ds['rain'] + ds['snow']",
            mode=mode,
        )
    assert not errors and not warnings
    assert 0 < len(opened) <= 9


@pytest.mark.parametrize("grouping", ["Year", "Single"])
@pytest.mark.parametrize("rain,snow", [([0, 31], [59, 90]), ([0, 31, 59], [31, 59]), ([0, 31, 59], [0, 30, 59])])
def test_compute_rejects_time_gaps_before_outer_join(tmp_path, grouping, rain, snow):
    from openbench.data.compute import ComputeIntegrityError

    files = _time_files(tmp_path, [("rain", rain), ("snow", snow)])
    errors, _ = _time_check(tmp_path, grouping, "deep")
    assert errors and "time" in errors[0] and "snow" in errors[0]
    with pytest.raises(ComputeIntegrityError, match="time"):
        _time_run(files, single=grouping == "Single")


@pytest.mark.parametrize("grouping", ["Year", "Single"])
@pytest.mark.parametrize("snow", [[[0, 31, 59]], [[0, 31], [59]], [None]])
def test_compute_accepts_equivalent_coverage_and_static_fields(tmp_path, grouping, snow):
    files = _time_files(tmp_path, [("Rain", [0, 31, 59]), *(("snow", part) for part in snow)])
    assert _time_check(tmp_path, grouping, "deep") == ([], [])
    assert _time_check(tmp_path, grouping, "quick") == ([], [])
    assert _time_run(files, single=grouping == "Single").values.tolist() == [3.0] * 3


def test_compute_quick_only_warns_on_sampled_time_extent(tmp_path, monkeypatch):
    import netCDF4

    from openbench.cli._check_headers import header_cache

    _time_files(tmp_path, [("rain", [0, 31]), ("snow", [59, 90])])
    opened = []
    backend = netCDF4.Dataset

    def counted(path, *args, **kwargs):
        opened.append(path)
        return backend(path, *args, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", counted)
    with header_cache():
        errors, warnings = _time_check(tmp_path, "Year", "quick")
    assert not errors and any("--deep" in w and "time" in w for w in warnings)
    assert len(opened) == 2


def test_compute_time_check_preserves_raw_fallback_and_optional_branches(tmp_path):
    files = _time_files(tmp_path, [("rain", [0, 31]), ("ro", [0, 31, 59])])
    assert _time_check(tmp_path, "Year", "deep") == ([], [])
    assert _time_run(files).values.tolist() == [2.0] * 3
    expr = "ds['ro'] if 'ro' in ds else ds['rain']"
    assert _time_check(tmp_path, "Year", "deep", expr) == ([], [])
    assert _time_run(files, expr).values.tolist() == [2.0] * 3


@pytest.mark.parametrize("calendar", ["standard", "360_day", "noleap"])
@pytest.mark.parametrize("gap", [False, True])
def test_compute_alignment_uses_decoded_dates_across_units(tmp_path, calendar, gap):
    import netCDF4

    from openbench.data.compute import ComputeIntegrityError

    files = _time_files(tmp_path, [("rain", [0, 1, 2]), ("snow", [0, 12 if gap else 24, 48])])
    for i, path in enumerate(files):
        with netCDF4.Dataset(path, "r+") as ds:
            ds["time"].calendar = calendar
            if i:
                ds["time"].units = "hours since 2001-01-01"
    assert _time_check(tmp_path, "Year", "quick") == ([], [])
    assert bool(_time_check(tmp_path, "Year", "deep")[0]) == gap
    if gap:
        with pytest.raises(ComputeIntegrityError, match="time"):
            _time_run(files)
    else:
        assert _time_run(files).values.tolist() == [3.0] * 3


@pytest.mark.parametrize("calendar", ["standard", "360_day"])
def test_compute_single_ignores_difference_outside_requested_period(tmp_path, calendar):
    import netCDF4

    files = _time_files(tmp_path, [("rain", [-1, 0, 31]), ("snow", [0, 31])])
    for path in files:
        with netCDF4.Dataset(path, "r+") as ds:
            ds["time"].calendar = calendar
    assert _time_check(tmp_path, "Single", "deep") == ([], [])
    assert _time_check(tmp_path, "Single", "quick") == ([], [])
    assert _time_run(files, single=True).sel(time="2001").values.tolist() == [3.0, 3.0]


def test_compute_uses_only_selected_operands_and_never_substitutes_raw_for_time_gap(tmp_path):
    from openbench.data.compute import ComputeIntegrityError

    files = _time_files(tmp_path, [("rain", [0, 31]), ("snow", [0, 59]), ("ro", [0, 31, 59])])
    errors, _ = _time_check(tmp_path, "Year", "deep")
    assert errors and "snow" in errors[0]
    with pytest.raises(ComputeIntegrityError, match="time"):
        _time_run(files)


def test_cli_flags_compute_gap_despite_complete_year_after_alignment(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from openbench.cli.main import cli
    from tests.test_cli_check_preflight import (
        _base_config,
        _install_registry,
        _model,
        _ref,
        _Registry,
        _var,
        _write_config,
    )

    simulation = tmp_path / "sim"
    simulation.mkdir()
    _time_files(simulation, [("rain", [0, 31, 59, 90, 120, 151]), ("snow", [181, 212, 243, 273, 304, 334])])
    _write(tmp_path / "ref/2001.nc", ro=3)
    mapping = _var("ro")
    mapping.prefix = "q_"
    mapping.compute = "ds['rain'] + ds['snow']"
    _install_registry(
        monkeypatch,
        _Registry(
            {"DemoRef": _ref("DemoRef", str(tmp_path / "ref"))}, {"KnownModel": _model(variables={"Runoff": mapping})}
        ),
    )
    cfg = _base_config(tmp_path, project={"years": [2001, 2001]})
    cfg["simulation"]["CaseA"]["data_groupby"] = "Year"
    config = _write_config(tmp_path, cfg)
    for flags, expected in (([], 0), (["--deep"], 1)):
        result = CliRunner().invoke(cli, ["check", str(config), *flags])
        assert result.exit_code == expected, result.output
        assert "different time coverage" in result.output and "snow" in result.output


@pytest.mark.parametrize("grouping", ["Year", "Single"])
def test_compute_does_not_pool_case_variants_of_the_same_operand(tmp_path, grouping):
    from openbench.data.compute import ComputeIntegrityError

    files = _time_files(tmp_path, [("rain", [0]), ("Rain", [1]), ("snow", [0, 1])])
    errors, _ = _time_check(tmp_path, grouping, "deep")
    assert errors and "rain" in errors[0]
    with pytest.raises(ComputeIntegrityError, match="rain"):
        _time_run(files, single=grouping == "Single")


@pytest.mark.parametrize("expression", ["ds['rain'] + ds['snow']", "ds['rain'] * 2"])
def test_compute_detects_dates_only_contributed_by_auxiliary_file(tmp_path, expression):
    from openbench.data.compute import ComputeIntegrityError

    files = _time_files(tmp_path, [("rain", [0, 1]), ("snow", [0, 1]), ("aux", [2])])
    assert _time_check(tmp_path, "Year", "deep", expression)[0]
    with pytest.raises(ComputeIntegrityError, match="time"):
        _time_run(files, expression)
    # The single-file fallback selects only files containing a dependency.
    assert _time_check(tmp_path, "Single", "deep", expression) == ([], [])
    assert _time_run(files, expression, single=True).sizes["time"] == 2


def test_compute_prefers_exact_variable_with_full_coverage(tmp_path):
    files = _time_files(tmp_path, [("Rain", [0, 1]), ("rain", [0]), ("snow", [0, 1])])
    expression = "ds['Rain'] + ds['snow']"
    assert _time_check(tmp_path, "Year", "deep", expression) == ([], [])
    assert _time_run(files, expression).values.tolist() == [3.0, 3.0]
