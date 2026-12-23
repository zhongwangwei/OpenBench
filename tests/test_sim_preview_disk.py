"""Quick simulation previews survive process-local cache eviction."""

import pytest

from openbench.data import sim_scanner as scanner
from tests.test_sim_scanner import _write_grid_nc


def test_quick_scan_reuses_disk_preview_until_file_replaced(tmp_path, monkeypatch):
    root = tmp_path / "Case"
    path = root / "q_2001.nc"
    _write_grid_nc(path, "H")
    original = scanner._read_quick_header
    reads = []

    def track(path, sample_spacing, cache):
        reads.append(path)
        return original(path, sample_spacing, cache)

    monkeypatch.setattr(scanner, "_read_quick_header", track)

    def preview():
        scanner._cached_preview.cache_clear()
        return scanner.scan_simulation_roots([root], quick=True, model_name="CoLM").cases[0]

    first = preview()
    second = preview()
    assert second.variables == ["H"]
    assert second.variable_metadata == first.variable_metadata
    assert second.grid_res == first.grid_res == 0.5
    assert reads == [path]

    replacement = tmp_path / "replacement.nc"
    _write_grid_nc(replacement, "G")
    replacement.replace(path)
    assert preview().variables == ["G"]
    assert reads == [path, path]


def test_spacing_is_part_of_disk_preview_key(tmp_path):
    path = tmp_path / "q_2001.nc"
    _write_grid_nc(path)
    stamp = scanner._file_stamp(path)
    basic = scanner._cached_preview(path, False, stamp)
    spaced = scanner._cached_preview(path, True, stamp)
    assert "detected_grid_res" not in basic
    assert spaced["detected_grid_res"] == 0.5


@pytest.mark.parametrize(
    "options,name",
    [
        ({"quick": False}, "q.nc"),
        ({"quick": True, "sample_files": True}, "q.nc"),
        ({"quick": True}, "mergetime.nc"),
        ({"quick": True}, "case.clm2.h0.2001-01.nc"),
    ],
)
def test_context_dependent_headers_bypass_preview_cache(tmp_path, monkeypatch, options, name):
    path = tmp_path / name
    _write_grid_nc(path)
    monkeypatch.setattr(scanner, "_cached_preview", lambda *_: pytest.fail("unexpected preview cache lookup"))
    token = scanner._SCAN_CACHE.set(options)
    try:
        assert scanner._quick_header(path, sample_spacing=True)["detected_data_type"] == "grid"
    finally:
        scanner._SCAN_CACHE.reset(token)
