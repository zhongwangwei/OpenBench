"""Preview and validation share immutable metadata only for unchanged files."""

from contextlib import contextmanager

import netCDF4
import pytest

from openbench.cli._check_headers import header_cache, read_header
from openbench.data import merged_station_index
from openbench.data.station_header_cache import station_header
from tests.test_merged_reference_checks import _product
from tests.test_sim_scanner import _write_grid_nc


def _write(path, name):
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("station", 2)
        ds.createDimension("time", 3)
        ds.createDimension("site", 2)
        ds.createVariable("station_id", "i4", ("station",))[:] = [1, 2]
        ds.createVariable("site_id", "i4", ("site",))[:] = [1, 1]
        time = ds.createVariable("time", "i4", ("time",))
        time.units = "days since 2000-01-01"
        time[:] = [0, 366, 731]
        ds.createVariable(name, "f4", ("station", "time")).cell_methods = "time: point"
        ds.createVariable("LE", "f4", ("time", "station"))
        ds.createVariable("Bad", "f4", ("site", "time"))


def test_preview_then_quick_check_reuses_fields_until_replacement(tmp_path, monkeypatch):
    from openbench.cli.check import reference_data_findings

    product = _product(tmp_path)
    path = tmp_path / (product[1].prefix + ".nc")
    replacement = tmp_path / "new.nc"
    _write(path, "Net_Radiation")
    _write(replacement, "Other")
    original = netCDF4.Dataset
    opens = []

    def track(*args, **kwargs):
        opens.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", track)
    header = station_header(path)
    assert header.years == (2000, 2002)
    assert header.timed == {"net_radiation", "le", "bad"}
    assert header.cell_methods["net_radiation"] == "time: point"
    assert not reference_data_findings(*product, mode="quick")[0]
    assert len(opens) == 1
    replacement.replace(path)
    assert reference_data_findings(*product, mode="quick")[0]
    assert len(opens) == 2


def test_id_validation_shared_across_fields_but_respects_axes(tmp_path, monkeypatch):
    path = tmp_path / "sites.nc"
    _write(path, "H")
    original = merged_station_index.open_raw_station_dataset
    opens = []

    @contextmanager
    def track(filename):
        opens.append(filename)
        with original(filename) as ds:
            yield ds

    monkeypatch.setattr(merged_station_index, "open_raw_station_dataset", track)
    check = merged_station_index.checked_station_fields
    assert "h" in check(path, ["H", "Bad"])
    assert "le" in check(path, ["LE"])
    with pytest.raises(ValueError, match="duplicate station IDs"):
        check(path, ["H", "Bad"], all_candidates=True)
    assert len(opens) == 1


def test_check_invalidates_header_inside_one_command(tmp_path):
    path = tmp_path / "test.nc"
    _write(path, "H")
    with header_cache():
        assert "H" in read_header(path, "quick").fields
        replacement = tmp_path / "new.nc"
        _write(replacement, "G")
        replacement.replace(path)
        assert "G" in read_header(path, "quick").fields


def test_repeated_quick_scan_reuses_only_unchanged_header(tmp_path, monkeypatch):
    from openbench.data.sim_scanner import scan_simulation_roots

    root = tmp_path / "Case"
    path = root / "q_2001.nc"
    _write_grid_nc(path, "H")
    replacement = tmp_path / "q.nc"
    _write_grid_nc(replacement, "G")
    original = netCDF4.Dataset
    opens = []

    def track(*args, **kwargs):
        opens.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", track)

    def preview():
        return scan_simulation_roots([root], quick=True, model_name="CoLM").cases[0]

    preview().variable_metadata[0]["name"] = "unrelated"
    assert preview().variables == ["H"]
    assert len(opens) == 1
    replacement.replace(path)
    assert preview().variables == ["G"]
    assert len(opens) == 2


@pytest.mark.parametrize("mode", ["quick", "deep"])
def test_check_applies_merged_file_years_to_project(tmp_path, monkeypatch, mode):
    from types import SimpleNamespace

    from openbench.cli import check

    product = _product(tmp_path)
    product[0].years = None
    path = tmp_path / (product[1].prefix + ".nc")
    _write(path, "Net_Radiation")
    monkeypatch.setattr(check, "_effective_reference", lambda *_: product)
    ref = SimpleNamespace(status="ok", ref_ds=product[0], var_name="Net_Radiation")
    cfg = SimpleNamespace(project=SimpleNamespace(years=[2003, 2005]))
    errors, _, _ = check._reference_data_findings(cfg, ref, mode=mode)
    assert "No overlapping years" in str(errors)
    cfg.project.years = [2001, 2005]
    errors, warnings, _ = check._reference_data_findings(cfg, ref, mode=mode)
    assert not errors and "Partial" in str(warnings)
