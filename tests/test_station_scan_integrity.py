"""An unreadable station must not disappear during nested layout discovery."""

import pytest

from openbench.data.sim_scanner import SimulationCase, SimulationScanResult, materialize_station_cases
from openbench.data.station_scanner import scan_station_sim_dir
from tests.test_sim_scanner import _write_static_grid_nc, _write_station_nc


@pytest.mark.parametrize("stream", ["history", ""])
@pytest.mark.parametrize("bad_year", [2019, 2021])
def test_nested_unreadable_station_is_reported_even_when_another_year_is_valid(tmp_path, stream, bad_year):
    root = tmp_path / "stations"
    for site in ("US-GOOD", "US-BAD"):
        _write_station_nc(root / site / stream / "2020.nc", site_id=site, start="2020-01-01")
    (root / "US-BAD" / stream / f"{bad_year}.nc").write_bytes(b"not NetCDF")
    _write_static_grid_nc(root / "landdata" / "landmask.nc")
    _write_static_grid_nc(root / "domain" / "grid.nc")

    df, dropped = scan_station_sim_dir(
        str(root), output_dir=str(tmp_path / "merged"), num_workers=1, return_dropped=True
    )
    assert df["ID"].tolist() == ["US-GOOD"]
    assert dropped == ["US-BAD"]


def test_nested_corrupt_first_year_cannot_replace_the_existing_station_list(tmp_path):
    root = tmp_path / "stations"
    for site in ("US-GOOD", "US-BAD"):
        _write_station_nc(root / site / "history" / "2020.nc", site_id=site, start="2020-01-01")
    (root / "US-BAD/history/2019.nc").write_bytes(b"not NetCDF")
    csv = tmp_path / "lists/demo/demo_stations.csv"
    csv.parent.mkdir(parents=True)
    original = "ID\nUS-GOOD\nUS-BAD\n"
    csv.write_text(original)
    case = SimulationCase(label="demo", root_dir=root, model="CoLM", depth=0, station_layout="nested_multi")
    result = SimulationScanResult(roots=[root], cases=[case])
    materialize_station_cases(result, tmp_path / "lists", num_workers=1)
    assert csv.read_text() == original
    assert case.fulllist is None and case.station_dropped_sites == ["US-BAD"]
    assert result.unresolved == [case] and "station_partial" in case.unresolved
