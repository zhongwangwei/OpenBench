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


def _config(tmp_path, monkeypatch, *, compute=None, years=(2001, 2008)):
    reference, simulation = tmp_path / "ref", tmp_path / "sim"
    ref = _ref("DemoRef", str(reference))
    mapping = _var()
    mapping.compute = compute
    mapping.prefix = "q_"
    model = _model(variables={"Runoff": mapping})
    _install_registry(monkeypatch, _Registry({"DemoRef": ref}, {"KnownModel": model}))
    for year in range(years[0], years[1] + 1):
        _write(reference / f"{year}.nc", "ro")
        for month in range(1, 5):
            _write(simulation / f"q_{year}{month:02}.nc", *(["rain", "snow"] if compute else ["ro"]))
    cfg = _base_config(tmp_path, project={"years": list(years)})
    cfg["simulation"]["CaseA"]["data_groupby"] = "Month"
    return _write_config(tmp_path, cfg)


def _check(path, *args):
    return CliRunner().invoke(cli, ["check", str(path), *args])


@pytest.mark.parametrize("compute", [None, RUNOFF])
def test_check_header_budget_deep_cache_and_no_cross_command_cache(tmp_path, monkeypatch, compute):
    path = _config(tmp_path, monkeypatch, compute=compute)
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
    opens.clear()
    result = _check(path, "--deep")
    assert result.exit_code == 0, result.output
    assert "Deep check" in result.output
    assert len(opens) == len(set(opens)) == 40
    opens.clear()
    result = _check(path)
    assert result.exit_code == 0 and opens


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
