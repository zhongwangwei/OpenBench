"""Default CLI station discovery should be cheap even before confirmation."""

from pathlib import Path

import netCDF4
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from openbench.cli.main import cli
from tests.test_sim_scanner import _write_station_nc


def _setup(tmp_path, monkeypatch, nested=False):
    root = tmp_path / "case"
    paths = []
    for i in range(7):
        site = f"US-A{i}"
        path = (root / site / "history" if nested else root) / f"{site}.nc"
        _write_station_nc(path, site_id=site, lon=80 + i, start=f"200{i}-01-01", periods=24)
        paths.append(path)
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    opened = []
    # Count actual opens, including repeat probes by native and xarray readers.
    native = netCDF4.Dataset

    class Tracker(type):
        def __instancecheck__(cls, obj):
            return isinstance(obj, native)

    class Dataset(metaclass=Tracker):
        def __new__(cls, path, *args, **kwargs):
            opened.append(Path(path))
            return native(path, *args, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", Dataset)

    def scan(*extra, cancel=False):
        opened.clear()
        args = [
            "sim",
            "scan",
            str(root),
            "--model",
            "CoLM2024",
            "--output",
            "sim.yaml",
            "--report",
            "report.yaml",
            *extra,
        ]
        result = CliRunner().invoke(cli, args + ([] if cancel else ["--auto"]), input="n\n" if cancel else None)
        assert result.exit_code == 0, (result.output, result.exception)
        if not cancel:
            case = yaml.safe_load(Path("report.yaml").read_text())["cases"][0]
            return case, pd.read_csv(case["fulllist"]).sort_values("ID").reset_index(drop=True)

    return paths, opened, scan


@pytest.mark.parametrize("nested", [False, True])
def test_station_review_and_repeat_sample_only_unchanged_files(tmp_path, monkeypatch, nested):
    paths, opened, scan = _setup(tmp_path, monkeypatch, nested)
    scan(cancel=True)
    assert 0 < len(opened) <= 3
    assert not list(tmp_path.glob("*.yaml"))
    assert not list((tmp_path / "home").rglob("*.json"))
    before, df = scan()
    assert before["years"] == [2000, 2007] and before["station_count"] == 7
    assert set(paths) == set(opened)
    assert list(df.use_syear) == list(range(2000, 2007))
    again, df2 = scan()
    assert len(opened) <= 3 and again == before
    pd.testing.assert_frame_equal(df, df2)
    _write_station_nc(paths[2], site_id="US-A2", lon=6, start="2010-01-01", periods=24)
    case, changed = scan()
    assert paths[2] in opened and len(opened) <= 4
    assert changed.sim_lon[2] == 6 and changed.use_syear[2] == 2010
    assert case["years"] == [2000, 2011]
    deep, full = scan("--deep")
    assert set(opened) == set(paths)
    pd.testing.assert_frame_equal(full, changed)
    assert deep == case


def test_station_sidecar_never_substitutes_for_first_source_validation(tmp_path, monkeypatch):
    paths, opened, scan = _setup(tmp_path, monkeypatch)
    table = tmp_path / "case" / "stations.csv"

    def write(exclude=()):
        table.write_text(
            "ID,LON,LAT,SYEAR,EYEAR\n"
            + "".join(f"US-A{i},{80 + i},40,200{i},200{i + 1}\n" for i in range(7) if i not in exclude)
        )

    write()
    table.write_text(table.read_text().replace("US-A2,82", "US-A2,100"))
    case, rows = scan()
    assert set(opened) == set(paths)
    assert list(rows.sim_lon) == list(range(80, 87))
    assert case["years"] == [2000, 2007]
    assert case["provenance"]["time_coverage"] == "station-materialized"
    assert case["time_count"] == 24
    write([2])
    _, full = scan()
    assert len(opened) <= 3
    pd.testing.assert_frame_equal(rows, full)
    _, deep = scan("--deep")
    assert set(opened) == set(paths)
    pd.testing.assert_frame_equal(rows, deep)


@pytest.mark.parametrize("position", [0, 3, 6])
def test_broken_station_sample_does_not_split_collection(tmp_path, monkeypatch, position):
    paths, _, _ = _setup(tmp_path, monkeypatch, nested=True)
    paths[position].write_bytes(b"")
    result = CliRunner().invoke(
        cli, ["sim", "scan", "case", "--auto", "--model", "CoLM2024", "--output", "s.yaml", "--report", "r.yaml"]
    )
    assert result.exit_code != 0 and not Path("s.yaml").exists()
    (case,) = yaml.safe_load(Path("r.yaml").read_text())["cases"]
    assert case["station_dropped_sites"] == [f"US-A{position}"]
    assert case["station_count"] == 6


@pytest.mark.parametrize("bad", ["grid", "empty"])
def test_sidecar_cannot_mask_bad_station_file(tmp_path, monkeypatch, bad):
    from tests.test_sim_scanner import _write_grid_nc

    paths, _, _ = _setup(tmp_path, monkeypatch)
    if bad == "grid":
        _write_grid_nc(paths[2])
    else:
        paths[2].write_bytes(b"")
    Path("case/stations.csv").write_text(
        "ID,LON,LAT,SYEAR,EYEAR\n" + "".join(f"US-A{i},{80 + i},40,200{i},200{i + 1}\n" for i in range(7))
    )
    result = CliRunner().invoke(
        cli, ["sim", "scan", "case", "--auto", "--model", "CoLM2024", "--output", "s.yaml", "--report", "r.yaml"]
    )
    assert result.exit_code != 0 and not Path("s.yaml").exists()
    if bad == "grid":
        assert "grid" in result.output
    else:
        assert yaml.safe_load(Path("r.yaml").read_text())["cases"][0]["station_dropped_sites"] == ["US-A2"]


@pytest.mark.parametrize("position", [0, 3, 6])
def test_sampled_grid_among_named_sites_blocks_publication(tmp_path, monkeypatch, position):
    from tests.test_sim_scanner import _write_grid_nc

    paths, _, _ = _setup(tmp_path, monkeypatch, nested=True)
    _write_grid_nc(paths[position])
    result = CliRunner().invoke(cli, ["sim", "scan", "case", "--auto", "--model", "CoLM2024", "--output", "s.yaml"])
    assert result.exit_code != 0 and not Path("s.yaml").exists()
    assert "grid" in result.output


@pytest.mark.parametrize("flags", [[], ["--deep"]])
def test_excluded_station_stays_out_of_csv_and_coverage(tmp_path, monkeypatch, flags):
    paths, opened, scan = _setup(tmp_path, monkeypatch, nested=True)
    case, rows = scan("--exclude", "US-A6", *flags)
    assert case["years"] == [2000, 2006]
    assert case["station_count"] == 6 and "US-A6" not in set(rows.ID)
    assert paths[-1] not in opened


def test_auxiliary_grid_is_skipped_only_when_static(tmp_path):
    from openbench.data._station_header import MixedStationLayout
    from openbench.data.station_scanner import scan_station_sim_dir
    from tests.test_sim_scanner import _write_grid_nc, _write_static_grid_nc

    _write_station_nc(tmp_path / "US-AAA/history/flux.nc")
    grid = tmp_path / "domain/grid.nc"
    _write_static_grid_nc(grid)
    assert list(scan_station_sim_dir(str(tmp_path)).ID) == ["US-AAA"]
    _write_grid_nc(grid)
    with pytest.raises(MixedStationLayout):
        scan_station_sim_dir(str(tmp_path))


def test_case_artifacts_are_unique_after_normalization(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENBENCH_HOME", str(tmp_path / "home"))
    labels = ["站 点", "站_点", "Case A", "case_a", "Ｃａｓｅ＿Ａ"]
    for i, label in enumerate(labels):
        _write_station_nc(Path("cases") / label / f"US-A{i}.nc", site_id=f"US-A{i}")
    result = CliRunner().invoke(cli, ["sim", "scan", "cases", "--model", "CoLM2024", "--auto", "--report", "r.yaml"])
    assert result.exit_code == 0, result.output
    cases = yaml.safe_load(Path("r.yaml").read_text(encoding="utf-8"))["cases"]
    assert len({case["fulllist"].casefold() for case in cases}) == len(labels)
    for case in cases:
        assert list(pd.read_csv(case["fulllist"]).ID) == [f"US-A{labels.index(case['label'])}"]


def test_station_cache_corruption_and_read_only_home_are_harmless(tmp_path, monkeypatch):
    paths, opened, scan = _setup(tmp_path, monkeypatch)
    before, _ = scan()
    (index,) = list((tmp_path / "home").rglob("*.json"))
    index.write_text("{")
    assert scan()[0] == before and set(opened) == set(paths)
    file = tmp_path / "not-a-directory"
    file.touch()
    monkeypatch.setenv("OPENBENCH_HOME", str(file))
    assert scan()[0] == before


def test_unsampled_grid_is_never_published_as_a_single_station(tmp_path, monkeypatch):
    from tests.test_sim_scanner import _write_grid_nc

    paths, _, _ = _setup(tmp_path, monkeypatch, nested=True)
    _write_grid_nc(paths[2])
    result = CliRunner().invoke(
        cli, ["sim", "scan", str(tmp_path / "case"), "--auto", "--model", "CoLM2024", "--output", "sim.yaml"]
    )
    assert result.exit_code != 0
    assert "grid" in result.output.lower() and "--deep" in result.output
    assert not Path("sim.yaml").exists()


def test_samples_cannot_turn_monthly_station_collection_into_climatology(tmp_path, monkeypatch):
    paths, _, scan = _setup(tmp_path, monkeypatch)
    for i in (0, 3, 6):
        _write_station_nc(paths[i], site_id=paths[i].stem, periods=1)
    case, _ = scan()
    assert case["time_count"] == 24
    assert case["temporal_kind"] is None
    assert case["tim_res"] == scan("--deep")[0]["tim_res"]


@pytest.mark.parametrize("issue", ["wrong_path", "bad_coords", "stale"])
def test_conflicting_or_stale_table_cannot_replace_file_metadata(tmp_path, monkeypatch, issue):
    import os

    paths, opened, scan = _setup(tmp_path, monkeypatch)
    table = tmp_path / "case" / "stations.csv"
    folder = "/other/" if issue == "wrong_path" else ""
    x = 180 if issue == "bad_coords" else 80
    table.write_text(
        "ID,LON,LAT,SYEAR,EYEAR,sim_dir\n"
        + "".join(f"US-A{i},{x + i},40,1900,1901,{folder}US-A{i}.nc\n" for i in range(7))
    )
    if issue == "stale":
        os.utime(table, (10, 10))
    _, rows = scan()
    assert set(paths) == set(opened)
    assert list(rows.sim_lon) == list(range(80, 87))
    if issue != "bad_coords":
        assert list(rows.use_syear) == list(range(2000, 2007))
