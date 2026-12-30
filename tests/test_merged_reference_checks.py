"""Preflight for station products never needs a sidecar or observation values."""

from types import SimpleNamespace

import netCDF4
import pytest

from openbench.cli import check
from tests.conftest import require_qt_widgets

NAME = "OpenBench_Net_Radiation_Monthly"


def _product(tmp_path):
    mapping = SimpleNamespace(prefix=NAME + "_full", suffix="", varname="Net_Radiation", fulllist=None)
    ref = SimpleNamespace(
        name=NAME,
        data_type="stn",
        data_groupby="single",
        years=[2001, 2002],
        timezone=0,
        root_dir=str(tmp_path),
        fulllist=None,
    )
    return ref, mapping, str(tmp_path), str(tmp_path)


def _write(path, field):
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("station", 1)
        ds.createDimension("time", 1)
        ds.createVariable("station_id", "i4", ("station",))
        ds.createVariable(field, "f4", ("station", "time"))


@pytest.mark.parametrize("mode", [None, "quick", "deep"])
def test_check_and_dry_run_need_the_exact_product_and_field(tmp_path, mode):
    product = _product(tmp_path)
    _write(tmp_path / "other.nc", "Net_Radiation")
    expected = tmp_path / (NAME + "_full.nc")
    assert str(expected) in "\n".join(check.reference_data_findings(*product, mode=mode)[0])
    _write(expected, "Other")
    assert "Net_Radiation" in "\n".join(check.reference_data_findings(*product, mode=mode)[0])
    _write(expected, "Net_Radiation")
    assert check.reference_data_findings(*product, mode=mode)[:2] == ([], [])


def test_deep_check_rejects_ambiguous_station_ids_without_reading_observations(tmp_path, monkeypatch):
    from openbench.data import merged_station_index

    product = _product(tmp_path)
    path = tmp_path / (NAME + "_full.nc")
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("station", 3)
        ds.createDimension("time", 1)
        ids = ds.createVariable("station_id", str, ("station",))
        ids[0], ids[1], ids[2] = "001", "2", "1"
        ds.createVariable("Net_Radiation", "f4", ("station", "time"))
    monkeypatch.setattr(merged_station_index, "_valid_years", lambda *a: pytest.fail("read observations"))
    assert not check.reference_data_findings(*product, mode="quick")[0]
    errors = check.reference_data_findings(*product, mode="deep")[0]
    assert len(errors) == 1 and "duplicate station IDs" in errors[0] and str(path) in errors[0]


def test_check_skips_csv_warning_only_for_standard_products(tmp_path, monkeypatch):
    product = _product(tmp_path)
    ref, mapping, *_ = product
    cfg = SimpleNamespace(project=SimpleNamespace(years=[2001, 2002]))
    resolved = SimpleNamespace(status="ok", ref_ds=ref, resolved_name=NAME)
    monkeypatch.setattr(check, "_effective_reference", lambda *_: product)
    assert check._reference_metadata_findings(cfg, resolved, None) == ([], [])
    mapping.fulllist = str(tmp_path / "custom.csv")
    assert "custom.csv" in str(check._reference_metadata_findings(cfg, resolved, None)[0])
    mapping.fulllist = None
    ref.name = resolved.resolved_name = "Private"
    assert check._reference_metadata_findings(cfg, resolved, None) == ([], [])
    mapping.prefix = "site_"
    assert "no fulllist" in str(check._reference_metadata_findings(cfg, resolved, None)[1])


def test_gui_product_inspection_uses_header_only(tmp_path, monkeypatch):
    require_qt_widgets()
    import xarray as xr

    from openbench.gui.data_validator import DataValidator

    _write(tmp_path / (NAME + "_full.nc"), "Net_Radiation")
    monkeypatch.setattr(xr, "open_dataset", lambda *a, **kw: pytest.fail("avoid decoding ancillary fields"))
    data = dict(
        data_type="stn", data_groupby="single", root_dir=str(tmp_path), prefix=NAME + "_full", varname="Net_Radiation"
    )
    assert DataValidator().validate_source("Net_Radiation", NAME, data, {}).is_valid
    (tmp_path / (NAME + "_full.nc")).rename(tmp_path / (NAME + "_full.nc4"))
    assert not DataValidator().validate_source("Net_Radiation", NAME, data, {}).is_valid


def test_remote_gui_product_inspection_reads_only_variable_names(tmp_path, monkeypatch, capsys):
    import json

    require_qt_widgets()
    from openbench.gui import remote_python
    from openbench.gui.data_validator import RemoteNetCDFValidator

    path = tmp_path / "field's copy.nc"
    _write(path, "Net_Radiation")

    def run_script(ssh, script, **kwargs):
        assert "xarray" not in script
        exec(script, {})
        return json.loads(capsys.readouterr().out)

    monkeypatch.setattr(remote_python, "run_remote_python_json", run_script)
    result = RemoteNetCDFValidator(None).inspect_station_fields(str(path))
    assert result == {"success": True, "variables": ["station_id", "Net_Radiation"]}
