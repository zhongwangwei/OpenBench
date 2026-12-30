"""Read-only grid auditing through the public reference CLI."""

import json
from pathlib import Path

import netCDF4
import pytest
import yaml
from click.testing import CliRunner

from openbench.cli.main import cli
from openbench.data.registry import manager

PRODUCT = "FLUXCOM-X-BASE_0p25_Monthly_LowRes"
VARIABLE = "Evapotranspiration"


@pytest.fixture
def grid(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    folder = tmp_path / "Grid/LowRes/Water/Evapotranspiration/FLUXCOM-X-BASE"
    folder.mkdir(parents=True)
    path = folder / "ET_2021_025_monthly.nc"
    with netCDF4.Dataset(path, "w") as ds:
        for axis, values in (("time", [0, 31]), ("lat", [0, 0.25]), ("lon", [1, 1.25])):
            ds.createDimension(axis, len(values))
            ds.createVariable(axis, "f8", (axis,))[:] = values
        ds["time"].units = "days since 2021-01-01"
        field = ds.createVariable("ET", "f4", ("time", "lat", "lon"), fill_value=-999)
        field.units = "mm hr-1"
        field[0] = [[1, 2], [3, 4]]
    (folder / "ET_2021_050_monthly.nc").write_bytes(b"unrelated resolution")
    return path


def audit(report, year=2021):
    return CliRunner().invoke(
        cli, ["ref", "audit", PRODUCT, "--variable", VARIABLE, "--year", str(year), "-o", str(report)]
    )


def test_audit_selects_registered_product_and_leaves_sources_untouched(grid, tmp_path):
    (grid.parent / "ET_2020_025_monthly.nc").write_bytes(b"unselected year")
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in grid.parent.iterdir()}
    report = tmp_path / "results.jsonl"
    result = audit(report)
    assert result.exit_code == 0, (result.output, result.exception)
    row = json.loads(report.read_text(encoding="utf-8"))
    assert (row["dataset"], row["variable"], row["field"]) == (PRODUCT, VARIABLE, "ET")
    assert Path(row["path"]).samefile(grid)
    assert (row["valid"], row["minimum"], row["maximum"]) == (4, 1, 4)
    assert [t[:10] for t in row["empty_times"]] == ["2021-02-01"]
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in grid.parent.iterdir()} == before


def test_audit_reports_missing_registered_year(grid, tmp_path):
    report = tmp_path / "missing.jsonl"
    result = audit(report, year=2020)
    assert result.exit_code == 1, (result.output, result.exception)
    row = json.loads(report.read_text(encoding="utf-8"))
    assert row["error"] and "2020" in str(row)
    assert (row["dataset"], row["variable"]) == (PRODUCT, VARIABLE)


def test_audit_year_partition_filters_dates_inside_file(grid, tmp_path):
    with netCDF4.Dataset(grid, "r+") as ds:
        ds["time"].units = "days since 2020-12-01"
        ds["ET"][1] = 0.5
    report = tmp_path / "selected.jsonl"
    assert audit(report).exit_code == 0
    row = json.loads(report.read_text())
    assert row["first_time"] == row["last_time"] == "2021-01-01T00:00:00"
    assert (row["valid"], row["maximum"]) == (4, 0.5)

    with netCDF4.Dataset(grid, "r+") as ds:
        ds["time"].units = "days since 2020-01-01"
    report = tmp_path / "mislabelled.jsonl"
    assert audit(report).exit_code == 1
    assert "no dates in 2021" in json.loads(report.read_text())["error"]


def test_audit_year_partition_allows_only_static_undated_grids(grid, tmp_path):
    with netCDF4.Dataset(grid, "r+") as ds:
        ds["time"].delncattr("units")
    report = tmp_path / "undecoded.jsonl"
    assert audit(report).exit_code == 1
    assert "without decoded dates" in json.loads(report.read_text())["error"]

    with netCDF4.Dataset(grid, "w") as ds:
        for axis in ("lat", "lon"):
            ds.createDimension(axis, 2)
            ds.createVariable(axis, "f8", axis)[:] = [0, 0.25]
        ds.createVariable("ET", "f4", ("lat", "lon"))[:] = 1
    report = tmp_path / "static.jsonl"
    assert audit(report).exit_code == 0
    row = json.loads(report.read_text())
    assert row["valid"] == 4
    assert any("file year 2021" in warning for warning in row["warnings"])


@pytest.mark.parametrize("dim,clock", [("t", "time"), ("time", "valid_time")])
@pytest.mark.parametrize("linked", [True, False])
def test_audit_single_file_year_uses_auxiliary_dates(tmp_path, monkeypatch, dim, clock, linked):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    folder = tmp_path / "Grid/LowRes/Anth/Urban/MODIS_LST"
    folder.mkdir(parents=True)
    with netCDF4.Dataset(folder / "MODIS_LST_2003-2020.nc", "w") as ds:
        for name, values in ((dim, [0, 31, 60]), ("lat", [0, 0.5]), ("lon", [1, 1.5])):
            ds.createDimension(name, len(values))
            ds.createVariable(name, "f8", name)[:] = values
        if linked:
            ds[dim].units = "days since 2004-01-01"
        else:
            ds[dim][:] = [0, 1, 2]
        dates = ds.createVariable(clock, "i4", dim)
        dates.standard_name = "time"
        dates.units = "days since 2003-12-01"
        dates[:] = [0, 31, 62]
        field = ds.createVariable("LST_N", "f4", (dim, "lat", "lon"))
        if linked:
            field.coordinates = clock
        field.units = "degC"
        field[0], field[1], field[2] = 41, 3, 4
    report = tmp_path / "year.jsonl"
    result = CliRunner().invoke(cli, ["ref", "audit", "MODIS_LST_Night_LowRes", "--year", "2004", "-o", str(report)])
    assert result.exit_code == 0, result.output
    row = json.loads(report.read_text(encoding="utf-8"))
    assert (row["valid"], row["maximum"]) == (8, 4)
    assert row["first_time"].startswith("2004-01-01")
    assert row["last_time"].startswith("2004-02-01")


def test_zero_only_reports_dates_without_implying_full_quality_checks(grid, tmp_path):
    with netCDF4.Dataset(grid, "r+") as ds:
        ds["ET"][0] = 0
    report = tmp_path / "zeros.jsonl"
    result = CliRunner().invoke(
        cli, ["ref", "audit", PRODUCT, "--variable", VARIABLE, "--year", "2021", "--zeros-only", "-o", str(report)]
    )
    assert result.exit_code == 0, result.output
    row = json.loads(report.read_text(encoding="utf-8"))
    assert row["mode"] == "zeros-only" and row["slices_checked"] == 2
    assert row["all_zero_times"] == ["2021-01-01T00:00:00"]
    assert "all-zero" in result.output and "empty slices" not in result.output
    assert "minimum" not in row and "infinities" not in row


def test_audit_cannot_overwrite_existing_report(grid, tmp_path):
    report = tmp_path / "existing.jsonl"
    report.write_bytes(b"previous report")
    result = audit(report)
    assert result.exit_code != 0 and "existing.jsonl" in result.output
    assert report.read_bytes() == b"previous report"


def test_report_cannot_create_a_missing_grid_file(grid):
    missing = grid.parent / "ET_2020_025_monthly.nc"
    result = audit(missing)
    assert result.exit_code == 2 and not missing.exists()


def test_single_file_checks_daily_gaps_only_in_registered_years(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBENCH_REF_ROOT", str(tmp_path))
    folder = tmp_path / "Grid/MidRes/Water/Inundation_Fraction/SWAMPS_v3.2"
    folder.mkdir(parents=True)
    with netCDF4.Dataset(folder / "SWAMPS_v3.2_regridded_0.25deg_zip1.nc", "w") as ds:
        for axis, values in (("time", [-31, -16, 0, 1, 3]), ("lat", [1, 1.25]), ("lon", [0, 0.25])):
            ds.createDimension(axis, len(values))
            ds.createVariable(axis, "f8", (axis,))[:] = values
        ds["time"].units = "days since 2000-01-01"
        field = ds.createVariable("fw", "f4", ("time", "lat", "lon"))
        field.units = "percent"
        field[:] = 20
    report = tmp_path / "swamps.jsonl"
    result = CliRunner().invoke(cli, ["ref", "audit", "SWAMPS_v3.2_MidRes", "-o", str(report)])
    assert result.exit_code == 0, result.output
    row = json.loads(report.read_text(encoding="utf-8"))
    assert "1999" not in result.output and "2000-01-02" in result.output
    assert row["valid"] == 20


def test_audit_menu_only_offers_grids(monkeypatch):
    from openbench.cli import _ref_audit

    calls = []
    monkeypatch.setattr(_ref_audit, "run_audit", lambda *args: calls.append(args))
    result = CliRunner().invoke(cli, ["ref"], input=f"9\n{PRODUCT}\n")
    assert result.exit_code == 0, result.output
    assert "FLUXNET_PLUMBER2" not in result.output
    assert calls == [(PRODUCT, False, None, None, None, False, False)]


def test_fixed_mask_compares_positions_across_files_and_honors_selection(grid, tmp_path, monkeypatch):
    from openbench.data import grid_audit

    monkeypatch.setattr(grid_audit, "_BLOCK_CELLS", 3)
    with netCDF4.Dataset(grid, "r+") as ds:
        ds["ET"][:] = [[1, -999], [2, 0]]
    other = grid.with_name("ET_2020_025_monthly.nc")
    with netCDF4.Dataset(other, "w") as ds:
        for axis, values in (("time", [0, 31]), ("lat", [0, 0.25]), ("lon", [1, 1.25])):
            ds.createDimension(axis, len(values))
            ds.createVariable(axis, "f8", axis)[:] = values
        ds["time"].units = "days since 2020-01-01"
        field = ds.createVariable("ET", "f4", ("lat", "time", "lon"), chunksizes=(1, 1, 1))
        field.units = "mm hr-1"
        field[:, 0, :] = [[float("nan"), 1], [2, 3]]
        field[:, 1, :] = [[2, float("nan")], [3, 4]]
    monkeypatch.setattr(manager, "REGISTRY_DIR", tmp_path)
    catalog = {
        "Example": dict(
            data_type="grid",
            root_dir=str(grid.parent),
            tim_res="Month",
            years=[2020, 2021],
            variables={VARIABLE: dict(varname="ET", prefix="ET_", suffix="_025_monthly", varunit="mm hr-1")},
        )
    }
    (tmp_path / "reference_catalog.yaml").write_text(yaml.safe_dump(catalog), encoding="utf-8")
    args = ["ref", "audit", "Example", "--fixed-mask"]
    result = CliRunner().invoke(cli, [*args, "-o", str(tmp_path / "all.jsonl")])
    assert result.exit_code == 0, result.output
    first, second = [json.loads(line) for line in (tmp_path / "all.jsonl").read_text().splitlines()]
    assert first["mask_mismatch_times"] == ["2020-01-01T00:00:00"]
    assert second["mask_mismatch_times"] == []
    assert first["mask_reference_cells"] == second["mask_reference_cells"] == 3
    assert "mask mismatch" in result.output
    result = CliRunner().invoke(cli, [*args, "--year", "2020", "-o", str(tmp_path / "tie.jsonl")])
    assert result.exit_code == 0 and "no majority" in result.output
    assert json.loads((tmp_path / "tie.jsonl").read_text())["mask_mismatch_times"] is None


def test_fixed_mask_does_not_treat_empty_slices_as_a_reference(grid, tmp_path):
    args = ["ref", "audit", PRODUCT, "--variable", VARIABLE, "--year", "2021", "--fixed-mask"]
    result = CliRunner().invoke(cli, [*args, "-o", str(tmp_path / "mask.jsonl")])
    assert result.exit_code == 0 and "not enough" in result.output, result.output
    row = json.loads((tmp_path / "mask.jsonl").read_text())
    assert row["mask_mismatch_times"] is None and len(row["empty_times"]) == 1
    result = CliRunner().invoke(cli, [*args, "--zeros-only"])
    assert result.exit_code == 2 and "--zeros-only" in result.output


@pytest.mark.parametrize("options", [[], ["--fixed-mask"]])
def test_audit_keeps_readable_files_on_later_inventory_error(grid, tmp_path, monkeypatch, options):
    from openbench.cli import _ref_audit

    def files(*args):
        yield 2021, str(grid)
        raise OSError("directory unavailable")

    monkeypatch.setattr(_ref_audit, "_files", files)
    report = tmp_path / "partial.jsonl"
    args = ["ref", "audit", PRODUCT, "--variable", VARIABLE, *options, "-o", str(report)]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 1, result.output
    good, bad = [json.loads(line) for line in report.read_text().splitlines()]
    assert good["valid"] == 4 and bad["error"] == "directory unavailable"


def test_audit_all_keeps_good_results_and_skips_stations(grid, tmp_path, monkeypatch):
    monkeypatch.setattr(manager, "REGISTRY_DIR", tmp_path)
    data = {
        "data_type": "grid",
        "root_dir": str(grid.parent),
        "tim_res": "Month",
        "years": [2021, 2021],
        "variables": {VARIABLE: {"varname": "ET", "prefix": "ET_", "suffix": "_025_monthly", "varunit": "mm hr-1"}},
    }
    entries = {
        "Broken": {**data, "years": [2019, 2019]},
        "Grid": data,
        "Station": {**data, "data_type": "stn"},
    }
    (tmp_path / "reference_catalog.yaml").write_text(yaml.safe_dump(entries), encoding="utf-8")
    report = tmp_path / "all.jsonl"
    result = CliRunner().invoke(cli, ["ref", "audit", "--all", "-o", str(report)])
    assert result.exit_code == 1, (result.output, result.exception)
    rows = [json.loads(line) for line in report.read_text(encoding="utf-8").splitlines()]
    assert sorted(row["dataset"] for row in rows) == ["Broken", "Grid"]
    by_name = {row["dataset"]: row for row in rows}
    assert by_name["Broken"]["error"] and by_name["Grid"]["valid"] == 4


@pytest.mark.parametrize(
    "args,hint",
    [
        ([], "--all"),
        (["--all", PRODUCT], "--all"),
        (["FLUXNET_PLUMBER2"], "grid"),
        ([PRODUCT, "--variable", "Unknown"], "Unknown"),
    ],
)
def test_audit_requires_one_explicit_grid_scope(args, hint):
    result = CliRunner().invoke(cli, ["ref", "audit", *args])
    assert result.exit_code == 2 and hint in result.output


def test_grid_type_case_consistent_in_named_all_and_menu(grid, tmp_path, monkeypatch):
    from openbench.cli import _menu

    monkeypatch.setattr(manager, "REGISTRY_DIR", tmp_path)
    entry = dict(
        data_type="Grid",
        root_dir=str(grid.parent),
        tim_res="Month",
        years=[2021, 2021],
        variables={VARIABLE: dict(varname="ET", prefix="ET_", suffix="_025_monthly", varunit="mm hr-1")},
    )
    (tmp_path / "reference_catalog.yaml").write_text(yaml.safe_dump({"Example": entry}), encoding="utf-8")
    for selector in ("Example", "--all"):
        report = tmp_path / f"{selector}.jsonl"
        result = CliRunner().invoke(cli, ["ref", "audit", selector, "--year", "2021", "-o", str(report)])
        assert result.exit_code == 0, result.output
        assert json.loads(report.read_text())["dataset"] == "Example"
    monkeypatch.setattr(_menu, "choose_name", lambda names, label: names)
    assert _menu._query_name("grid") == ["Example"]


@pytest.mark.parametrize("calendar", ["none", "no_leap"])
def test_invalid_calendar_cannot_silently_select_gregorian_year(grid, tmp_path, calendar):
    with netCDF4.Dataset(grid, "r+") as ds:
        ds["time"].units = "days since 2020-01-01"
        ds["time"].calendar = calendar
        ds["time"][:] = [365, 366]
        ds["ET"][1] = 5
    report = tmp_path / "invalid.jsonl"
    assert audit(report).exit_code == 1
    assert calendar in json.loads(report.read_text())["error"]
