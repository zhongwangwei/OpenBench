"""Protect shared grids only before an extraction that can consume them."""

from pathlib import Path

import pytest

from openbench.data import processing
from openbench.runner import preprocessing


@pytest.mark.parametrize("alignment,mask", [("intersection", False), ("intersection", True), ("per_pair", True)])
@pytest.mark.parametrize("layout", ["grid", "annual", "consume_flat"])
def test_backup_only_for_extraction_that_consumes_flat_grid(tmp_path, monkeypatch, alignment, mask, layout):
    data = tmp_path / "data"
    data.mkdir()
    files = {kind: data / f"Q_{kind}_Grid{kind}_q.nc" for kind in ("ref", "sim")}
    events = []

    class Processor(processing.DatasetProcessing):
        if layout == "consume_flat":
            station_extraction_uses_yearly_files = False

        def __init__(self, info):
            self.station = "stn" in (info["ref_data_type"], info["sim_data_type"])
            self.info = info

        def prepare_source(self, kind):
            if self.info[f"{kind}_data_type"] == "stn":
                return
            if self.station:
                if layout == "consume_flat":
                    events.append(("consume", kind))
                    files[kind].unlink()
                else:
                    assert files[kind].read_bytes() == kind.encode()
            else:
                files[kind].write_bytes(kind.encode())

    original = preprocessing.shutil.copy2

    def record_copy(src, dst):
        if str(dst).endswith(".tmp.bak"):
            events.append(("backup", Path(src).read_text()))
        return original(src, dst)

    def build_info(task):
        return {
            **task,
            "casedir": str(tmp_path),
            "ref_varname": "q",
            "sim_varname": "q",
            "ref_data_type": "stn" if task["ref_source"] == "Stations" else "grid",
            "sim_data_type": "stn" if task["sim_source"] == "Stations" else "grid",
        }

    monkeypatch.setattr(processing, "DatasetProcessing", Processor)
    monkeypatch.setattr(preprocessing.shutil, "copy2", record_copy)
    grid = {"var_name": "Q", "ref_source": "Gridref", "sim_source": "Gridsim"}
    tasks = [grid]
    if layout != "grid":
        tasks.extend([{**grid, "sim_source": "Stations"}, {**grid, "ref_source": "Stations"}])

    errors = preprocessing.preprocess_variable(
        "Q",
        tasks,
        unified_mask=mask,
        time_alignment=alignment,
        build_bridge_runtime_info_fn=build_info,
        make_phase_error_fn=lambda phase, message, **kw: {"phase": phase, "message": message},
        clone_or_link_ref_for_pair_fn=original,
        apply_unified_mask_fn=lambda *args, **kwargs: None,
    )
    assert not errors
    expected = [("backup", "ref"), ("consume", "ref"), ("backup", "sim"), ("consume", "sim")]
    assert events == (expected if layout == "consume_flat" else [])
    assert all(path.read_bytes() == kind.encode() for kind, path in files.items())
    assert not list(data.glob("*.bak"))
