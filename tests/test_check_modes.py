"""Fast checks keep filename coverage, deep checks inspect unsampled inputs."""

from pathlib import Path

import netCDF4
import pytest
from click.testing import CliRunner

from openbench.cli.check import data_file_findings
from openbench.cli.main import cli
from tests.test_cli_check_preflight import _base_config, _install_registry, _model, _ref, _Registry, _var, _write_config

RUNOFF = "ds['rain'] + ds['snow']"


def _write(path, *fields, units="mm day-1"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", 1)
        for name in fields:
            nc.createVariable(name, "f4", ("time",)).units = units


def _config(tmp_path, monkeypatch, *, compute=None, years=(2001, 2008), prefix="q_"):
    reference, simulation = tmp_path / "ref", tmp_path / "sim"
    ref = _ref("DemoRef", str(reference))
    mapping = _var()
    mapping.compute = compute
    mapping.prefix = prefix
    model = _model(variables={"Runoff": mapping})
    _install_registry(monkeypatch, _Registry({"DemoRef": ref}, {"KnownModel": model}))
    for year in range(years[0], years[1] + 1):
        _write(reference / f"{year}.nc", "ro")
        for month in range(1, 5):
            _write(simulation / f"{prefix}{year}{month:02}.nc", *(["rain", "snow"] if compute else ["ro"]))
    cfg = _base_config(tmp_path, project={"years": list(years)})
    cfg["simulation"]["CaseA"]["data_groupby"] = "Month"
    return _write_config(tmp_path, cfg)


def _check(path, *args):
    return CliRunner().invoke(cli, ["check", str(path), *args])


@pytest.mark.parametrize("compute,prefix", [(None, "q_"), (RUNOFF, "q_"), (RUNOFF, "")])
def test_check_header_budget_deep_reopens_and_quick_reuses_only_unchanged_files(tmp_path, monkeypatch, compute, prefix):
    path = _config(tmp_path, monkeypatch, compute=compute, prefix=prefix)
    opens = []
    original = netCDF4.Dataset

    def observed(file, *args, **kw):
        opens.append(Path(file))
        return original(file, *args, **kw)

    monkeypatch.setattr(netCDF4, "Dataset", observed)
    monkeypatch.setattr("xarray.open_dataset", lambda *a, **kw: pytest.fail("unexpected full dataset open"))
    result = _check(path)
    assert result.exit_code == 0, result.output
    assert "Quick check" in result.output and "--deep" in result.output
    assert 0 < len(opens) == len(set(opens)) <= 9
    sampled = set(opens)
    opens.clear()
    result = _check(path, "--deep")
    assert result.exit_code == 0, result.output
    assert "Deep check" in result.output
    assert len(opens) == len(set(opens)) == 40
    opens.clear()
    result = _check(path)
    assert result.exit_code == 0 and set(opens) < sampled
    changed = min(f for f in sampled if f.parent.name == "ref")
    replacement = tmp_path / "replacement.nc"
    replacement.write_bytes(b"invalid")
    replacement.replace(changed)
    opens.clear()
    result = _check(path)
    assert changed in opens and result.exit_code == 0
    assert "could not read NetCDF headers" in result.output and changed.name in result.output


@pytest.mark.parametrize("compute", [None, RUNOFF])
def test_deep_catches_wrong_interior_field(tmp_path, monkeypatch, compute):
    path = _config(tmp_path, monkeypatch, compute=compute)
    bad = tmp_path / "sim/q_200302.nc"
    _write(bad, "rain" if compute else "wrong")
    assert _check(path).exit_code == 0
    result = _check(path, "--deep")
    assert result.exit_code == 1 and bad.name in result.output, result.output


@pytest.mark.parametrize("compute", [None, RUNOFF])
@pytest.mark.parametrize("flags", [[], ["--deep"]])
def test_all_required_years_checked_even_when_headers_are_sampled(tmp_path, monkeypatch, compute, flags):
    path = _config(tmp_path, monkeypatch, compute=compute)
    for file in (tmp_path / "sim").glob("*2003*.nc"):
        file.unlink()
    result = _check(path, *flags)
    assert result.exit_code == 1, result.output
    assert "2003" in result.output


def _compute_check(root, mode):
    return data_file_findings(
        "Simulation",
        str(root),
        prefix="q_",
        suffix="",
        data_groupby="Month",
        years=[2001],
        candidate_varnames=["ro"],
        standard_varname="Total_Runoff",
        compute=RUNOFF,
        mode=mode,
    )


def test_quick_does_not_reject_a_valid_unsampled_fallback(tmp_path):
    for prefix in ("a", "b", "c", "q"):
        fields = ("rain", "snow") if prefix == "b" else ("other",)
        _write(tmp_path / f"{prefix}_2001.nc", *fields)
    errors, warnings = _compute_check(tmp_path, "quick")
    assert not errors and any("--deep" in warning for warning in warnings)
    assert _compute_check(tmp_path, "deep") == ([], [])


def test_quick_does_not_warn_about_normal_unsampled_compute_years(tmp_path, monkeypatch):
    path = _config(tmp_path, monkeypatch, compute=RUNOFF)
    for file in (tmp_path / "sim").glob("q_*.nc"):
        file.rename(file.with_name(file.name.replace("q_", "other_")))
    result = _check(path)
    assert result.exit_code == 0, result.output
    assert result.output.count("--deep") == 1
    assert "2002–2007" not in result.output
    assert "⚠" not in result.output
    for file in (tmp_path / "sim").glob("other_2003*.nc"):
        file.unlink()
    result = _check(path)
    assert result.exit_code == 1 and "2003" in result.output


def test_deep_rejects_provably_missing_dependency(tmp_path):
    _write(tmp_path / "other_2001.nc", "rain")
    errors, _ = _compute_check(tmp_path, "deep")
    assert errors and "snow" in errors[0]


@pytest.mark.parametrize("flags", [[], ["--deep"]])
def test_computed_binding_allows_fallback_when_primary_is_out_of_range(tmp_path, monkeypatch, flags):
    path = _config(tmp_path, monkeypatch, compute=RUNOFF, years=(2001, 2001))
    root = tmp_path / "sim"
    for file in root.glob("q_*.nc"):
        file.rename(root / file.name.replace("q_", "alternative_"))
    _write(root / "q_1999.nc", "rain", "snow")
    result = _check(path, *flags)
    assert result.exit_code == 0, result.output


def test_units_checked_per_case_even_with_shared_headers(tmp_path, monkeypatch):
    path = _config(tmp_path, monkeypatch, years=(2001, 2001))
    data = _base_config(tmp_path, project={"years": [2001, 2001]})
    data["simulation"]["CaseB"] = dict(data["simulation"]["CaseA"], variables={"Runoff": {"varunit": "K"}})
    _write_config(tmp_path, data)
    result = _check(path)
    assert result.exit_code == 0, result.output
    assert result.output.count("differ from varunit 'K'") == 1, result.output


@pytest.mark.parametrize("mode", ["quick", "deep"])
def test_planned_zenodo_files_never_opened(tmp_path, monkeypatch, mode):
    from openbench.cli import _check_headers

    pending = str(tmp_path / "q_2001.nc")
    monkeypatch.setattr(_check_headers, "read_header", lambda *_: pytest.fail("tried to inspect pending file"))
    assert data_file_findings(
        "Reference",
        str(tmp_path),
        prefix="q_",
        suffix="",
        data_groupby="Year",
        years=[2001],
        inventory=[pending],
        planned_files=(pending,),
        mode=mode,
        candidate_varnames=["ro"],
    ) == ([], [])


def test_deep_checks_unsampled_units_and_preserves_fallback_units(tmp_path, monkeypatch):
    from openbench.cli._check_headers import declared_units

    path = _config(tmp_path, monkeypatch)
    bad = tmp_path / "sim/q_200302.nc"
    _write(bad, "ro", units="K")
    assert "differ from varunit" not in _check(path).output
    result = _check(path, "--deep")
    assert result.exit_code == 0 and "units 'K' differ from varunit 'mm day-1'" in result.output
    mapping = _var("runoff")
    mapping.fallbacks = [{"varname": "Ro", "varunit": "K", "convert": "ds['Ro'] - 273.15"}]
    assert declared_units(mapping) == {"runoff": "mm day-1", "ro": "K"}


def test_quick_warns_but_deep_rejects_unreadable_header(tmp_path, monkeypatch):
    path = _config(tmp_path, monkeypatch, years=(2001, 2001))
    (tmp_path / "ref" / "2001.nc").write_bytes(b"invalid")
    quick, deep = _check(path), _check(path, "--deep")
    assert quick.exit_code == 0 and deep.exit_code == 1
    for result in (quick, deep):
        assert "could not read NetCDF headers" in result.output and "2001.nc" in result.output


def test_corrected_station_fields_are_bounded_in_quick_and_exhaustive_in_deep(tmp_path, monkeypatch):
    from openbench.cli.check import _corrected_wse_field_errors

    lines = ["ID,DIR"]
    for n in range(8):
        path = tmp_path / f"site_{n}.nc"
        _write(path, "raw" if n == 6 else "corrected")
        lines.append(f"{n},{path}")
    (tmp_path / "sites.csv").write_text("\n".join(lines) + "\n")
    mapping = _var("corrected", fulllist="sites.csv")
    ref = _ref("Stations", str(tmp_path), data_type="stn", var_map=mapping)
    args = (ref, mapping, tmp_path, tmp_path, None)
    seen = []
    original = netCDF4.Dataset

    def opened(name, *a, **kw):
        seen.append(name)
        return original(name, *a, **kw)

    monkeypatch.setattr(netCDF4, "Dataset", opened)
    assert not _corrected_wse_field_errors(*args, mode="quick")
    assert len(seen) == 3
    errors = _corrected_wse_field_errors(*args, mode="deep")
    assert errors and "site_6.nc" in errors[0]


@pytest.mark.parametrize("unreadable,compute", [(True, None), (False, None), (False, RUNOFF)])
def test_cross_drive_diagnostic_shows_the_full_path(monkeypatch, unreadable, compute):
    import ntpath
    from types import SimpleNamespace

    from openbench.cli import _check_headers

    path = "D:/sim/q_2001.nc"
    header = None if unreadable else _check_headers.Header(units={"other": "K"}, years=None)
    monkeypatch.setattr(_check_headers, "os", SimpleNamespace(path=ntpath))
    monkeypatch.setattr(_check_headers, "read_header", lambda *_: header)
    errors, _ = _check_headers.check_fields(
        "Simulation",
        "C:/case",
        "Month",
        {2001: [path]},
        mode="deep",
        compute=compute,
        dependencies=["rain", "snow"] if compute else [],
        fallback_order=["ro"],
        standard="Total_Runoff",
        units={},
        pending=set(),
    )
    assert len(errors) == 1 and path in errors[0]


@pytest.mark.parametrize("duplicate_selected", [False, True])
def test_quick_confirms_prefix_selection_before_rejecting_duplicate_year(tmp_path, duplicate_selected):
    from openbench.data.file_lookup import select_data_files

    for year in (2001, 2002, 2003):
        _write(tmp_path / "b" / f"q_alt_{year}.nc", "other" if year == 2002 and duplicate_selected else "ro")
    for folder in ("a", "c"):
        _write(tmp_path / folder / "q_2002.nc", "ro" if duplicate_selected else "other")
    options = {"prefix_fallback": ["_alt_"], "candidate_varnames": ["ro"]}
    files, _ = select_data_files(str(tmp_path), "q_", "", 2002, **options)
    assert len(files) == (2 if duplicate_selected else 1)
    for mode in ("quick", "deep"):
        errors, warnings = data_file_findings(
            "Reference",
            str(tmp_path),
            prefix="q_",
            suffix="",
            data_groupby="Year",
            years=[2001, 2002, 2003],
            mode=mode,
            **options,
        )
        assert not warnings
        assert bool(errors) == duplicate_selected
        if errors:
            assert "same names" in errors[0] and "2002" in errors[0]


@pytest.mark.parametrize("mode", ["quick", "deep"])
def test_standard_name_uses_primary_variable_units(tmp_path, mode):
    from openbench.cli._check_headers import declared_units

    _write(tmp_path / "q_2001.nc", "Net_Ecosystem_Exchange", units="g m-2 s-1")
    errors, warnings = data_file_findings(
        "Simulation",
        str(tmp_path),
        prefix="q_",
        suffix="",
        data_groupby="Year",
        years=[2001],
        candidate_varnames=["NEE"],
        standard_varname="Net_Ecosystem_Exchange",
        mode=mode,
        units=declared_units(_var("NEE", varunit="mumolco2 m-2 s-1")),
    )
    assert not errors
    assert len(warnings) == 1 and "differ from varunit 'mumolco2 m-2 s-1'" in warnings[0]


@pytest.mark.parametrize(
    "values,units,calendar,expect_error",
    [
        ([0, 1, 3], "days since 2001-01-01", "standard", False),
        ([0, 24, 72], "hours since 2001-01-01", "gregorian", False),
        ([24, 48, 96], "hours since 2000-12-31", "standard", False),
        ([0, 1, 3], "days since 2001-01-01", "360_day", True),
        ([0, 2, 3], "days since 2001-01-01", "standard", True),
        ([4, 5, 6], "days since 2001-01-01", "standard", True),
    ],
)
def test_deep_distinguishes_complementary_year_fields_from_time_shards(tmp_path, values, units, calendar, expect_error):
    for part, field, times in [(1, "ro", [0, 1, 3]), (2, "aux", values)]:
        with netCDF4.Dataset(tmp_path / f"q_2001_{part:02}.nc", "w") as nc:
            nc.createDimension("time", len(times))
            axis = nc.createVariable("time", "i4", ("time",))
            axis.units = "days since 2001-01-01" if part == 1 else units
            axis.calendar = "standard" if part == 1 else calendar
            axis[:] = times
            nc.createVariable(field, "f4", ("time",))
    errors, _ = data_file_findings(
        "Reference",
        str(tmp_path),
        prefix="q_",
        suffix="",
        data_groupby="Year",
        years=[2001],
        candidate_varnames=["ro"],
        mode="deep",
    )
    assert bool(errors) == expect_error
    if errors:
        assert "q_2001_02.nc" in errors[0]


def test_deep_single_checks_only_the_selected_file(tmp_path):
    _write(tmp_path / "q.nc", "ro")
    _write(tmp_path / "q.nc4", "other")
    assert data_file_findings(
        "Reference",
        str(tmp_path),
        prefix="q",
        suffix="",
        data_groupby="Single",
        years=[2001],
        candidate_varnames=["ro"],
        mode="deep",
    ) == ([], [])


def test_check_accepts_unselected_duplicate_reference_branches(tmp_path, monkeypatch):
    reference = tmp_path / "ref"
    for year in range(2001, 2004):
        _write(reference / "b" / f"q_alt_{year}.nc", "ro")
        _write(tmp_path / "sim" / f"{year}.nc", "ro")
    for branch in ("a", "c"):
        _write(reference / branch / "q_2002.nc", "other")
    mapping = _var()
    mapping.prefix = "q_"
    mapping.prefix_fallback = ["_alt_"]
    ref = _ref("DemoRef", str(reference), var_map=mapping)
    model = _model(variables={"Runoff": _var()})
    _install_registry(monkeypatch, _Registry({"DemoRef": ref}, {"KnownModel": model}))
    path = _write_config(tmp_path, _base_config(tmp_path, project={"years": [2001, 2003]}))
    for flags in ((), ("--deep",)):
        result = _check(path, *flags)
        assert result.exit_code == 0, result.output
        assert "Config valid" in result.output and "same names" not in result.output


def test_quick_limits_ambiguous_fallback_probes(tmp_path, monkeypatch):
    from openbench.cli._check_headers import header_cache

    years = list(range(2000, 2020))
    for year in years:
        _write(tmp_path / "b" / f"q_alt_{year}.nc", "ro")
        for branch in ("a", "c"):
            _write(tmp_path / branch / f"q_{year}.nc", "other")

    original = netCDF4.Dataset
    opens = []

    def observed(name, *args, **kwargs):
        opens.append(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", observed)
    with header_cache():
        errors, warnings = data_file_findings(
            "Reference",
            str(tmp_path),
            prefix="q_",
            suffix="",
            data_groupby="Year",
            years=years,
            candidate_varnames=["ro"],
            prefix_fallback=["_alt_"],
            mode="quick",
        )
    assert not errors and any("--deep" in warning for warning in warnings)
    assert len(opens) <= 5


@pytest.mark.parametrize("mode", ["quick", "deep"])
def test_month_filename_gaps_warn_by_default_and_fail_in_strict_alignment(tmp_path, mode):
    for month in range(1, 12):
        if month != 4:
            _write(tmp_path / f"q_2001{month:02}.nc", "ro")
    options = dict(prefix="q_", suffix="", data_groupby="Month", years=[2001], mode=mode)
    errors, warnings = data_file_findings("Simulation", str(tmp_path), **options)
    assert not errors and "2001-04" in warnings[0] and "2001-12" in warnings[0]
    assert data_file_findings("Simulation", str(tmp_path), **options, strict=True) == (warnings, [])


def test_station_check_detects_damaged_listed_files_without_opening_every_header(tmp_path, monkeypatch):
    from openbench.cli.check import _fulllist_path_findings

    paths = [tmp_path / f"s{i}.nc" for i in range(10)]
    for path in paths:
        _write(path, "temp")
    paths[3].write_bytes(b"")
    table = tmp_path / "stations.csv"
    table.write_text("ID,DIR\n" + "".join(f"{path.stem},{path.name}\n" for path in paths))
    original = netCDF4.Dataset
    opened = []

    def observe(path, *args, **kwargs):
        opened.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", observe)
    errors, warnings = _fulllist_path_findings(str(table), "station list", mode="quick")
    assert not errors and "s3.nc" in warnings[0] and "empty file" in warnings[0]
    assert len(opened) == 3
    errors, warnings = _fulllist_path_findings(str(table), "station list", mode="deep")
    assert not warnings and "s3.nc" in errors[0]
